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
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from operator import index
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.stats import f as f_distribution

from opta_pipeline.astrometry import (
    _SIP_FTEST_P,
    StarMatch,
    _radec_to_tangent,
    _undistort_radial,
    fit_wcs_sip,
)

__all__ = ["LensCalibration", "fit_lens_calibration"]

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


def _fit_pruned(
    p: np.ndarray,
    stars: np.ndarray,
    frame_shape: tuple[int, int],
    max_residual_arcsec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all ten parameters without the mismatches; returns (p, kept stars)."""
    # Mismatches must not decide which stars are mismatches: a robust fit to
    # all of them comes first.
    p = least_squares(
        _residuals,
        p,
        args=(stars, frame_shape),
        x_scale="jac",
        loss="soft_l1",
        f_scale=max_residual_arcsec,
    ).x
    kept = np.zeros(stars.shape[1], dtype=bool)
    for _ in range(_MAX_PRUNE_PASSES):
        res = _residuals(p, stars, frame_shape).reshape(2, -1)
        previous, kept = kept, np.hypot(*res) <= max_residual_arcsec
        if np.array_equal(previous, kept):
            break
        _check_coverage(stars[:, kept], frame_shape)
        p = least_squares(
            _residuals,
            p,
            args=(stars[:, kept], frame_shape),
            method="lm",
            x_scale="jac",
        ).x
    return p, stars[:, kept]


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
    rows = [(m.x_px, m.y_px, m.ra_deg, m.dec_deg) for m in matches]
    stars = np.array(rows, dtype=float).reshape(-1, 4).T
    _check_coverage(stars, frame_shape)
    seed = fit_wcs_sip(matches, frame_shape, max_residual_arcsec)
    h, w = frame_shape
    centre = np.array([w / 2.0, h / 2.0])
    p0 = np.array(
        [seed.sip_a1, seed.sip_a2, *centre, seed.crval1, seed.crval2,
         seed.cd1_1, seed.cd1_2, seed.cd2_1, seed.cd2_2]
    )
    p, stars = _fit_pruned(p0, stars, frame_shape, max_residual_arcsec)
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
