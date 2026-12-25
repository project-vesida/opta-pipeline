"""Lens distortion that is measured once, saved, and used again.

:func:`opta_pipeline.astrometry.fit_wcs_sip` refits the radial distortion in
every frame.  With few matched stars that fit is noisy, and the noise shows up
at the frame edge, where few stars test it.  The distortion itself belongs to
the lens and changes slowly, so it can be measured on one rich star field and
kept:

1. ``fit_lens_calibration(matches, frame_shape, max_residual_arcsec)``:
   radial distortion and optical centre from one star-rich frame.
2. ``LensCalibration.save`` / ``LensCalibration.load``: YAML file.
3. ``fit_wcs_sip(..., lens=calibration)`` or the config key
   ``astrometry.lens_calibration``: only the six linear plate parameters are
   then fitted per frame.

A calibration holds for one lens, focus setting and frame geometry.  A
different crop or binning needs its own.

Temperature and focus creep make a kept calibration wrong with time, and the
``accuracy_flag`` of a frame sees that late.  Two functions work on star
matches collected from frames of a night:

* ``check_lens_calibration`` tells whether the calibration still fits and how
  large the error at the frame corners is.
* ``update_lens_calibration`` refits it over all these frames.

Nothing here runs by itself in the pipeline; replacing a calibration is a
decision of the caller.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from operator import index
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.stats import f as f_distribution

from opta_pipeline.astrometry import (
    _MIN_SIP_STARS,
    _SIP_FTEST_P,
    StarMatch,
    WCSSolution,
    _radec_to_tangent,
    _undistort_radial,
    fit_wcs,
    fit_wcs_sip,
    pixels_to_radec,
)

__all__ = [
    "LensCalibration",
    "LensStatus",
    "check_lens_calibration",
    "fit_lens_calibration",
    "update_lens_calibration",
]

#: Version of the file layout written by :meth:`LensCalibration.save`.
FORMAT_VERSION = 1

# Lower limits, not good values: below them the polynomial is extrapolated in
# the corners.  At 0.1 px centroid noise 100 stars keep the calibration's own
# corner error below the 10″ budget; at 0.3 px that takes about 400, see
# test_calibration_from_400_noisy_stars_meets_the_budget.
_MIN_CALIBRATION_STARS = 100
_MIN_STARS_PER_CORNER = 2

# Passes of "drop outliers, fit again"; the kept set normally repeats after two.
_MAX_PRUNE_PASSES = 5

# A frame takes part in the drift check from this many matches on: enough at
# 0.1 px centroid noise for the 2-D cubic model (20 parameters) to see a moved
# optical centre.
_MIN_CHECK_STARS = 130

# Newest frames that must all show drift.  The F-test accepts noise in about
# one frame of a thousand; three in a row are not noise.
_DRIFT_FRAMES = 3

# Points per axis of the grid on which an updated distortion is compared with
# the stored one; any grid that is fine against a fifth-order polynomial does.
_PULL_GRID = 9


@dataclass(frozen=True)
class LensCalibration:
    """Radial distortion of one lens at one focus setting and frame geometry.

    The undistortion is the one of
    :class:`~opta_pipeline.astrometry.WCSSolution`: with ``rn`` the distance
    from ``(cx, cy)`` divided by the frame half-diagonal, a measured offset
    from the centre is multiplied by ``1 + a1·rn² + a2·rn⁴``.

    Attributes
    ----------
    frame_shape : tuple[int, int]
        ``(height, width)`` of the frames the calibration belongs to.
    a1, a2 : float
        Radial undistortion coefficients (``sip_a1``, ``sip_a2``).
    cx, cy : float
        Optical centre in pixels; need not be the frame centre.
    n_stars : int
        Stars used in the fit.
    rms_arcsec : float
        2-D radial RMS residual of the fit (as ``WCSSolution.rms_arcsec``).
    node_id : str | None
        Station the lens belongs to.
    utc_mjd : float | None
        Time of the calibration frame.
    temp_c : float | None
        Temperature at the calibration frame, degrees Celsius.
    """

    frame_shape: tuple[int, int]
    a1: float
    a2: float
    cx: float
    cy: float
    n_stars: int
    rms_arcsec: float
    node_id: str | None = None
    utc_mjd: float | None = None
    temp_c: float | None = None

    def __post_init__(self) -> None:
        if len(self.frame_shape) != 2 or min(self.frame_shape) <= 0:
            raise ValueError(
                f"frame_shape must be (height, width), got {self.frame_shape}"
            )
        # Plain numbers only: safe_dump refuses NumPy scalars, and PyYAML reads
        # JSON-style exponents such as 1e-05 as text.  index() refuses
        # fractions.
        height, width = self.frame_shape
        object.__setattr__(self, "frame_shape", (index(height), index(width)))
        object.__setattr__(self, "n_stars", index(self.n_stars))
        for key in ("a1", "a2", "cx", "cy", "rms_arcsec", "utc_mjd", "temp_c"):
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(self, key, float(value))
        values = (self.a1, self.a2, self.cx, self.cy, self.rms_arcsec)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("lens calibration contains a non-finite value")

    @property
    def r_half(self) -> float:
        """Frame half-diagonal (px) that normalises the radius."""
        h, w = self.frame_shape
        return math.hypot(w / 2.0, h / 2.0)

    def undistort(self, x: float, y: float) -> tuple[float, float]:
        """Map a measured pixel to where a distortion-free lens images it."""
        return _undistort_radial(
            x, y, self.a1, self.a2, self.cx, self.cy, self.r_half
        )

    def undistort_matches(self, matches: list[StarMatch]) -> list[StarMatch]:
        """The matches with undistorted pixel positions."""
        undistorted = []
        for m in matches:
            x, y = self.undistort(m.x_px, m.y_px)
            undistorted.append(replace(m, x_px=x, y_px=y))
        return undistorted

    def save(self, path: str | Path) -> None:
        """Write the calibration as YAML."""
        data = {"format_version": FORMAT_VERSION, **asdict(self)}
        data["frame_shape"] = list(self.frame_shape)
        # Text first: an error here must not leave an emptied file behind.
        text = yaml.safe_dump(data, sort_keys=False)
        Path(path).write_text(text, encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LensCalibration:
        """Read a file written by :meth:`save`; JSON with the same keys works.

        Raises
        ------
        ValueError
            If the file has another format version, lacks a key, has an
            unknown key, or holds a value that is not a number (a whole
            number for ``frame_shape`` and ``n_stars``).
        """
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        try:
            return cls._from_dict(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} is not a lens calibration: {exc}") from exc

    @classmethod
    def _from_dict(cls, raw: Any) -> LensCalibration:
        """Build a calibration from the parsed file."""
        if not isinstance(raw, dict):
            raise ValueError("expected a mapping")
        data = dict(raw)
        version = data.pop("format_version", None)
        if version != FORMAT_VERSION:
            raise ValueError(
                f"format_version is {version!r}, this version reads {FORMAT_VERSION}"
            )
        height, width = data.pop("frame_shape", ())
        return cls(frame_shape=(height, width), **data)


def _check_coverage(stars: np.ndarray, frame_shape: tuple[int, int]) -> None:
    """Raise ``ValueError`` unless the stars pin the distortion at the edge."""
    x, y = stars[:2]
    if len(x) < _MIN_CALIBRATION_STARS:
        raise ValueError(
            f"a lens calibration needs at least {_MIN_CALIBRATION_STARS} matched "
            f"stars, got {len(x)}"
        )
    h, w = frame_shape
    left, right = x < w / 4.0, x > w * 3.0 / 4.0
    top, bottom = y < h / 4.0, y > h * 3.0 / 4.0
    per_corner = [
        int(np.sum(side & end)) for side in (left, right) for end in (top, bottom)
    ]
    if min(per_corner) < _MIN_STARS_PER_CORNER:
        raise ValueError(
            "a lens calibration needs stars in all four corners of the frame, "
            f"got {per_corner}"
        )


#: Extra residuals (arcsec) for a parameter vector.
_Pull = Callable[[np.ndarray], np.ndarray]


def _star_array(matches: list[StarMatch]) -> np.ndarray:
    """Rows x, y, RA, Dec; one column per match."""
    rows = [(m.x_px, m.y_px, m.ra_deg, m.dec_deg) for m in matches]
    return np.array(rows, dtype=float).reshape(-1, 4).T


def _plate(wcs: WCSSolution) -> list[float]:
    """The six linear parameters of a solution, in the order of the fit."""
    return [wcs.crval1, wcs.crval2, wcs.cd1_1, wcs.cd1_2, wcs.cd2_1, wcs.cd2_2]


def _residuals(
    p: np.ndarray, stars: np.ndarray, frame_shape: tuple[int, int]
) -> np.ndarray:
    """Per-axis plate residuals in arcsec: all ξ, then all η.

    *p* is ``a1, a2, cx, cy`` followed by CRVAL and the CD matrix; *stars* has
    the rows x, y, RA, Dec.
    """
    a1, a2, cx, cy, cv1, cv2, c11, c12, c21, c22 = p
    h, w = frame_shape
    x, y, ra, dec = stars
    xu, yu = _undistort_radial(
        x, y, a1, a2, cx, cy, math.hypot(w / 2.0, h / 2.0)
    )
    dx, dy = xu - w / 2.0, yu - h / 2.0
    xi, eta = _radec_to_tangent(ra, dec, cv1, cv2)
    return 3600.0 * np.concatenate(
        [xi - (c11 * dx + c12 * dy), eta - (c21 * dx + c22 * dy)]
    )


def _per_frame_residuals(
    p: np.ndarray, frames: list[np.ndarray], frame_shape: tuple[int, int]
) -> list[np.ndarray]:
    """:func:`_residuals` of frames that share one distortion.

    *p* is ``a1, a2, cx, cy`` and then six plate parameters per frame.
    """
    return [
        _residuals(np.concatenate([p[:4], plate]), stars, frame_shape)
        for plate, stars in zip(p[4:].reshape(-1, 6), frames, strict=True)
    ]


def _fit_pruned(
    p: np.ndarray,
    frames: list[np.ndarray],
    frame_shape: tuple[int, int],
    max_residual_arcsec: float,
    pull: _Pull | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit all parameters without the mismatches; returns (p, kept stars)."""

    def objective(q: np.ndarray, used: list[np.ndarray]) -> np.ndarray:
        blocks = _per_frame_residuals(q, used, frame_shape)
        return np.concatenate(blocks + ([pull(q)] if pull else []))

    # Mismatches must not decide which stars are mismatches: a robust fit to
    # all of them comes first.
    p = least_squares(
        objective,
        p,
        args=(frames,),
        x_scale="jac",
        loss="soft_l1",
        f_scale=max_residual_arcsec,
    ).x
    kept = frames
    previous = None
    for _ in range(_MAX_PRUNE_PASSES):
        good = [
            np.hypot(*res.reshape(2, -1)) <= max_residual_arcsec
            for res in _per_frame_residuals(p, frames, frame_shape)
        ]
        if previous is not None and np.array_equal(
            np.concatenate(previous), np.concatenate(good)
        ):
            break
        previous = good
        kept = [stars[:, ok] for stars, ok in zip(frames, good, strict=True)]
        _check_coverage(np.hstack(kept), frame_shape)
        p = least_squares(objective, p, args=(kept,), method="lm", x_scale="jac").x
    return p, kept


def fit_lens_calibration(
    matches: list[StarMatch],
    frame_shape: tuple[int, int],
    max_residual_arcsec: float,
    *,
    node_id: str | None = None,
    utc_mjd: float | None = None,
    temp_c: float | None = None,
) -> LensCalibration:
    """Measure the radial distortion and the optical centre on one frame.

    Unlike :func:`~opta_pipeline.astrometry.fit_wcs_sip`, which keeps the
    distortion centred on the frame, this fit also moves the centre.  The two
    extra parameters are kept only if the F-test used there accepts them, so a
    lens without measurable distortion or offset stays centred.

    Parameters
    ----------
    matches : list[StarMatch]
        Matched stars of one frame, at least 100, some of them in every
        corner.  Every later frame inherits the error of this fit, so 400 or
        more are better.
    frame_shape : tuple[int, int]
        ``(height, width)`` of the frame.
    max_residual_arcsec : float
        Matches further off than this are dropped as mismatches; normally
        ``config.astrometry.max_residual_arcsec``.
    node_id, utc_mjd, temp_c
        Stored with the result.

    Raises
    ------
    ValueError
        If too few stars remain, or a corner of the frame has none.
    """
    stars = _star_array(matches)
    _check_coverage(stars, frame_shape)
    seed = fit_wcs_sip(matches, frame_shape, max_residual_arcsec)
    h, w = frame_shape
    centre = np.array([w / 2.0, h / 2.0])
    p0 = np.array([seed.sip_a1, seed.sip_a2, *centre, *_plate(seed)])
    p, [stars] = _fit_pruned(p0, [stars], frame_shape, max_residual_arcsec)
    n_stars = stars.shape[1]
    sse = float(np.sum(_residuals(p, stars, frame_shape) ** 2))

    def with_fixed_centre(q: np.ndarray) -> np.ndarray:
        return np.concatenate([q[:2], centre, q[2:]])

    centred = least_squares(
        lambda q: _residuals(with_fixed_centre(q), stars, frame_shape),
        np.delete(p, [2, 3]),
        method="lm",
        x_scale="jac",
    )
    sse_centred = float(np.sum(centred.fun**2))
    dof = 2 * n_stars - len(p)
    f_crit = float(f_distribution.ppf(1.0 - _SIP_FTEST_P, 2, dof))
    if (sse_centred - sse) / 2.0 <= f_crit * sse / dof:
        p, sse = with_fixed_centre(centred.x), sse_centred

    a1, a2, cx, cy = (float(v) for v in p[:4])
    return LensCalibration(
        frame_shape=(int(h), int(w)),
        a1=a1,
        a2=a2,
        cx=cx,
        cy=cy,
        n_stars=n_stars,
        rms_arcsec=math.sqrt(sse / n_stars),
        node_id=node_id,
        utc_mjd=utc_mjd,
        temp_c=temp_c,
    )


@dataclass(frozen=True)
class LensStatus:
    """Result of :func:`check_lens_calibration`.

    Attributes
    ----------
    state : str
        ``"ok"``: no drift in the newest frames.  ``"drifting"``: the newest
        three frames all show an error at the corners, still within the
        budget.  ``"stale"``: that error is over the budget.  ``"unknown"``:
        fewer than three frames could be judged.
    corner_error_arcsec : float
        Error at the worst frame corner when frames are solved with this
        calibration, median of the newest three frames.  A frame without
        measurable drift counts as 0.
    frame_errors_arcsec : tuple[float, ...]
        The same per checked frame, in the order given.
    """

    state: Literal["ok", "drifting", "stale", "unknown"]
    corner_error_arcsec: float
    frame_errors_arcsec: tuple[float, ...]


def _without_mismatches(
    lens: LensCalibration, matches: list[StarMatch], max_residual_arcsec: float
) -> list[StarMatch]:
    """The matches that agree with each other, whatever the lens does now.

    The F-test in ``fit_wcs_sip`` runs before its fine outlier rejection, so a
    single mismatch can outweigh the drift of all other stars there.

    Raises ``ValueError`` if the rest does not meet the conditions of
    :func:`fit_lens_calibration`.
    """
    seed = fit_wcs_sip(matches, lens.frame_shape, max_residual_arcsec, lens=lens)
    p0 = np.array([lens.a1, lens.a2, lens.cx, lens.cy, *_plate(seed)])
    _, [kept] = _fit_pruned(
        p0, [_star_array(matches)], lens.frame_shape, max_residual_arcsec
    )
    return [StarMatch(*star) for star in kept.T.tolist()]


def _corner_error_arcsec(
    lens: LensCalibration, matches: list[StarMatch], max_residual_arcsec: float
) -> float:
    """Corner error that *lens* leaves in one frame; 0 if none is measurable.

    With the right calibration, undistorted pixels need only a linear plate
    solution.  ``fit_wcs_sip`` adds distortion terms to it only if its F-test
    accepts them, so terms accepted here are error of the calibration.
    """
    undistorted = lens.undistort_matches(matches)
    full = fit_wcs_sip(
        undistorted, lens.frame_shape, max_residual_arcsec, allow_2d_cubic=True
    )
    if not (full.sip_a1 or full.sip_a2 or full.sip_a):
        return 0.0
    linear = fit_wcs(undistorted, lens.frame_shape, max_residual_arcsec)
    h, w = lens.frame_shape
    errors = []
    for corner in ((0.0, 0.0), (w, 0.0), (0.0, h), (w, h)):
        x, y = lens.undistort(*corner)
        xi, eta = _radec_to_tangent(
            *pixels_to_radec(linear, x, y), *pixels_to_radec(full, x, y)
        )
        errors.append(3600.0 * math.hypot(float(xi), float(eta)))
    return max(errors)


def check_lens_calibration(
    lens: LensCalibration,
    frames: Sequence[list[StarMatch]],
    max_residual_arcsec: float,
    accuracy_budget_arcsec: float = 10.0,
) -> LensStatus:
    """Tell whether a kept calibration still describes the lens.

    ``WCSSolution.accuracy_flag`` compares the RMS over all stars with the
    budget and misses an error that sits in the corners.  This check looks
    for distortion that the calibration leaves behind.

    Atmospheric refraction low in the sky bends the field in a way that no lens
    calibration covers, and the check reports it as drift.  Use frames taken
    high up, for the calibration as well.

    Parameters
    ----------
    lens : LensCalibration
        The calibration in use.
    frames : Sequence[list[StarMatch]]
        Star matches per frame (measured pixels), oldest first.  Mismatches
        are dropped first.  Frames with fewer than 130 matches are left out,
        and so are frames that then do not meet the conditions of
        :func:`fit_lens_calibration`.  At 0.3 px centroid noise give 400
        matches per frame; with 130 a centre moved by 5 px is mostly missed.
        Take them minutes apart, so that they do not share the same centroid
        errors.
    max_residual_arcsec : float
        Normally ``config.astrometry.max_residual_arcsec``.
    accuracy_budget_arcsec : float
        Corner error from which on the calibration is ``"stale"``; default is
        OpTA.NOD.ACC as in ``fit_wcs_sip``.
    """
    errors = []
    for matches in frames:
        if len(matches) < _MIN_CHECK_STARS:
            continue
        try:
            good = _without_mismatches(lens, matches, max_residual_arcsec)
        except ValueError:  # too few left to judge the corners
            continue
        errors.append(_corner_error_arcsec(lens, good, max_residual_arcsec))
    newest = errors[-_DRIFT_FRAMES:]
    if len(newest) < _DRIFT_FRAMES:
        return LensStatus("unknown", 0.0, tuple(errors))
    corner = float(np.median(newest))
    if min(newest) == 0.0:
        return LensStatus("ok", corner, tuple(errors))
    state = "stale" if corner > accuracy_budget_arcsec else "drifting"
    return LensStatus(state, corner, tuple(errors))


def _pull_towards(
    lens: LensCalibration, prior_stars: float, arcsec_per_px: float
) -> _Pull:
    """Residuals that count *lens* like a frame with *prior_stars* stars.

    Such a frame would have fitted its own plate solution, so only the change
    of the distortion that a linear plate solution cannot absorb counts.
    """
    h, w = lens.frame_shape
    # Cell centres: evenly spread, as the stars of such a frame would be.
    cells = (np.arange(_PULL_GRID) + 0.5) / _PULL_GRID
    x, y = np.meshgrid(w * cells, h * cells)
    x, y = x.ravel(), y.ravel()
    old = np.array(
        _undistort_radial(x, y, lens.a1, lens.a2, lens.cx, lens.cy, lens.r_half)
    )
    plate, _ = np.linalg.qr(np.column_stack([np.ones_like(x), x - w / 2, y - h / 2]))
    weight = arcsec_per_px * math.sqrt(prior_stars / len(x))

    def pull(p: np.ndarray) -> np.ndarray:
        a1, a2, cx, cy = p[:4]
        new = np.array(_undistort_radial(x, y, a1, a2, cx, cy, lens.r_half))
        change = new - old
        return weight * (change - (change @ plate) @ plate.T).ravel()

    return pull


def update_lens_calibration(
    lens: LensCalibration,
    frames: Sequence[list[StarMatch]],
    max_residual_arcsec: float,
    *,
    prior_stars: float = _MIN_CALIBRATION_STARS,
    utc_mjd: float | None = None,
    temp_c: float | None = None,
) -> LensCalibration:
    """Refit a calibration over several frames, pulled towards its old values.

    Coefficients and optical centre are shared by all frames; every frame has
    its own plate solution.  *lens* itself is not changed.

    Parameters
    ----------
    lens : LensCalibration
        The calibration to start from.
    frames : Sequence[list[StarMatch]]
        Star matches per frame (measured pixels).  Frames with fewer than 8
        are left out.  Together they must meet the conditions of
        :func:`fit_lens_calibration`.
    max_residual_arcsec : float
        Normally ``config.astrometry.max_residual_arcsec``.
    prior_stars : float
        Weight of the old values: they count like this many further stars.
        0 ignores them.
    utc_mjd, temp_c
        Stored with the result.

    Raises
    ------
    ValueError
        If too few stars remain, or a corner of the frame has none.
    """
    usable = [matches for matches in frames if len(matches) >= _MIN_SIP_STARS]
    stars = [_star_array(matches) for matches in usable]
    _check_coverage(np.hstack([np.empty((4, 0)), *stars]), lens.frame_shape)
    seeds = [
        fit_wcs_sip(matches, lens.frame_shape, max_residual_arcsec, lens=lens)
        for matches in usable
    ]
    p0 = np.concatenate(
        [[lens.a1, lens.a2, lens.cx, lens.cy], *(_plate(seed) for seed in seeds)]
    )
    first = seeds[0]
    det = first.cd1_1 * first.cd2_2 - first.cd1_2 * first.cd2_1
    pull = _pull_towards(lens, prior_stars, 3600.0 * math.sqrt(abs(det)))
    p, kept = _fit_pruned(p0, stars, lens.frame_shape, max_residual_arcsec, pull)
    res = np.concatenate(_per_frame_residuals(p, kept, lens.frame_shape))
    n_stars = len(res) // 2
    a1, a2, cx, cy = (float(v) for v in p[:4])
    return replace(
        lens,
        a1=a1,
        a2=a2,
        cx=cx,
        cy=cy,
        n_stars=n_stars,
        rms_arcsec=math.sqrt(float(np.sum(res**2)) / n_stars),
        utc_mjd=utc_mjd,
        temp_c=temp_c,
    )
