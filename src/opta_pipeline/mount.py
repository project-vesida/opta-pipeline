"""Pointing of a fixed mount: solve blind once, then follow the rotation of the Earth.

The sky turns over a fixed camera in a way that is known exactly, so the plate
solution of one frame predicts the plate solution of the next one.
:class:`PointingTracker` makes use of this:

1. **Propagate.** The last solution is rotated by the rotation of the Earth
   between the two frames (:func:`propagate_wcs`).  No station position is
   needed.
2. **Re-centre.** The catalog is projected with the predicted solution and every
   star is paired with the nearest detection.  A rigid rotation takes out what
   the mount moved.
3. **Fit.** A frame that shows as many stars as the good frames before it gets a
   new full plate fit.  When clouds hide stars, lens distortion and scale stay
   as the last good frame measured them, and only the rigid rotation is applied,
   if the stars show that the mount has moved at all.

When the pairs do not agree, the lock is lost and the caller falls back to the
blind solve.  A blind solution is accepted as a new lock only after it has been
checked against all detections (:meth:`PointingTracker.lock`).

The tracker is opt-in: pass one instance per camera as ``pointing_tracker`` to
the entry points in :mod:`opta_pipeline.pipeline`.  It keeps state between calls
and is not thread-safe.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import erfa
import numpy as np
from scipy.spatial import KDTree
from scipy.stats import f as f_distribution

from opta_pipeline.astrometry import (
    StarMatch,
    WCSSolution,
    _check_accuracy,
    _radec_to_tangent,
    _tangent_to_radec,
    _undistort,
)
from opta_pipeline.catalog import CatalogBackend, _unit_vectors
from opta_pipeline.detect import Detection
from opta_pipeline.match import PointingHint

__all__ = [
    "FrameStars",
    "PointingTracker",
    "propagate_wcs",
]

_MJD_ZERO_JD = 2400000.5
#: TT - UTC in seconds (TAI - UTC = 37 s since 2017).  It only sets the epoch of
#: precession and nutation, so a leap second changes micro-arcseconds.
_TT_MINUS_UTC_S = 37.0 + 32.184
_SECONDS_PER_DAY = 86400.0

#: Search radius around a predicted star.  Limits the jump of the mount between
#: two frames that is followed without a new blind solve.
_SEARCH_RADIUS_PX = 6.0
#: Final pairing radius, once the movement of the mount is taken out.
_PAIR_RADIUS_PX = 2.0
#: Fewest pairs that count as a lock (the minimum of ``match_catalog``).
_MIN_PAIRS = 5
#: Share of the detections (or of the catalog stars, if fewer) that must pair.
_MIN_PAIRED_FRACTION = 0.3
#: The same for a new lock from a blind solve, which has to prove itself.
_MIN_PAIRED_FRACTION_NEW_LOCK = 0.5
#: A full plate fit needs this share of the completeness (pairs per catalog star
#: in the frame) of the best frame since the lock.  Stars left in one part of the
#: frame would give a lens distortion that is wrong by minutes of arc elsewhere.
_FULL_FIT_COMPLETENESS = 0.9
#: A plate solution fitted on fewer stars cannot be checked by its residuals.
#: Frames that keep it are flagged, however well their own stars agree.
_MIN_CHECKED_STARS = 8
#: With many pairs a thinner frame (moonlight, haze) is good enough as well.
_FULL_FIT_COMPLETENESS_RICH = 0.5
_RICH_PAIRS = 100
#: Significance at which a frame without full fit counts as moved (F-test of the
#: three angles).  Below it the propagated solution is better than the stars.
_MOVED_FTEST_P = 1e-3
#: The catalog is cut to this many times the detections (brightest first), so
#: that a catalog deeper than the image does not pair with false detections.
_CATALOG_PER_DETECTION = 2
_MIN_CATALOG_STARS = 50
#: A new lock is refitted until the pairs grow by less than this share.
_LOCK_GROWTH = 0.01
_MAX_LOCK_PASSES = 8
#: Stars cached around the frame, and the motion after which they are read again.
_CONE_MARGIN_DEG = 1.5
_CONE_REUSE_DEG = 0.5
#: A hint closer to the predicted pointing than this share of its search radius
#: finds the same stars, so a second blind solve from it is left out.
_SAME_HINT_FRACTION = 0.1


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------


def _earth_rotation(mjd_utc: float) -> np.ndarray:
    """Rotation matrix from ICRS to the rotating Earth (UT1 = UTC, no polar motion).

    What is left out is constant over a night and cancels in :func:`propagate_wcs`.
    """
    celestial = erfa.c2i00b(_MJD_ZERO_JD, mjd_utc + _TT_MINUS_UTC_S / _SECONDS_PER_DAY)
    return erfa.rz(erfa.era00(_MJD_ZERO_JD, mjd_utc), celestial)


def _tangent_basis(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Unit vectors (rows) to the east, to the north, and to the point itself."""
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    sin_a, cos_a = math.sin(ra), math.cos(ra)
    sin_d, cos_d = math.sin(dec), math.cos(dec)
    return np.array(
        [
            [-sin_a, cos_a, 0.0],
            [-sin_d * cos_a, -sin_d * sin_a, cos_d],
            [cos_d * cos_a, cos_d * sin_a, sin_d],
        ]
    )


def _rotate_wcs(wcs: WCSSolution, rotation: np.ndarray) -> WCSSolution:
    """Turn the field of view on the sky; scale and distortion stay."""
    turned = _tangent_basis(wcs.crval1, wcs.crval2) @ rotation.T
    x, y, z = (float(v) for v in turned[2])
    ra = math.degrees(math.atan2(y, x)) % 360.0
    dec = math.degrees(math.atan2(z, math.hypot(x, y)))
    # Old east/north, turned, in terms of the east/north of the new centre.
    axes = _tangent_basis(ra, dec)[:2] @ turned[:2].T
    cd = axes @ np.array([[wcs.cd1_1, wcs.cd1_2], [wcs.cd2_1, wcs.cd2_2]])
    return replace(
        wcs,
        crval1=ra,
        crval2=dec,
        cd1_1=float(cd[0, 0]),
        cd1_2=float(cd[0, 1]),
        cd2_1=float(cd[1, 0]),
        cd2_2=float(cd[1, 1]),
    )


def propagate_wcs(wcs: WCSSolution, mjd_from: float, mjd_to: float) -> WCSSolution:
    """Predict the plate solution of a fixed camera at another time.

    Rotates the solution about the pole of date by the Earth rotation angle
    between the two UTC epochs, forwards or backwards.  Adding the sidereal rate
    to the right ascension instead would be wrong by the distance between the
    pole of date and the J2000 pole, and would leave the roll unchanged.
    Annual aberration is not modelled: it changes slowly and the re-centring
    takes it out.
    """
    rotation = _earth_rotation(mjd_to).T @ _earth_rotation(mjd_from)
    return _rotate_wcs(wcs, rotation)


# ---------------------------------------------------------------------------
# Projection of many stars at once
# ---------------------------------------------------------------------------


def _undistort_xy(wcs: WCSSolution, xy: np.ndarray) -> np.ndarray:
    """:func:`~opta_pipeline.astrometry._undistort` for an (N, 2) array."""
    x, y = _undistort(wcs, xy[:, 0], xy[:, 1])  # type: ignore[arg-type]
    return np.column_stack([x, y])


def _sky_to_pixels(wcs: WCSSolution, sky: np.ndarray) -> np.ndarray:
    """:func:`~opta_pipeline.astrometry.radec_to_pixels` for (N, 2) RA/Dec."""
    xi, eta = _radec_to_tangent(sky[:, 0], sky[:, 1], wcs.crval1, wcs.crval2)
    cd = np.array([[wcs.cd1_1, wcs.cd1_2], [wcs.cd2_1, wcs.cd2_2]])
    ideal = np.linalg.solve(cd, np.stack([xi, eta])).T + [wcs.crpix1, wcs.crpix2]
    # Fixed point of the undistortion; contracts by the local distortion slope.
    # Stars far outside the frame may diverge; they end up as inf or nan.
    xy = ideal
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(30):
            step = ideal - _undistort_xy(wcs, xy)
            xy = xy + step
            if not np.any(np.abs(step) > 1e-9):
                break
    return xy


def _pixels_to_vectors(wcs: WCSSolution, xy: np.ndarray) -> np.ndarray:
    """Unit vectors on the sky for (N, 2) pixel positions."""
    d = _undistort_xy(wcs, xy) - [wcs.crpix1, wcs.crpix2]
    xi = wcs.cd1_1 * d[:, 0] + wcs.cd1_2 * d[:, 1]
    eta = wcs.cd2_1 * d[:, 0] + wcs.cd2_2 * d[:, 1]
    return _unit_vectors(*_tangent_to_radec(xi, eta, wcs.crval1, wcs.crval2))


def _pixel_scale_deg(wcs: WCSSolution) -> float:
    return math.sqrt(abs(wcs.cd1_1 * wcs.cd2_2 - wcs.cd1_2 * wcs.cd2_1))


# ---------------------------------------------------------------------------
# Re-centring
# ---------------------------------------------------------------------------


def _pairs(
    predicted_xy: np.ndarray, detections: KDTree, radius_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest detection of every star, each detection used once.

    Returns the parallel indices ``(star, detection)``.
    """
    dist, det = detections.query(predicted_xy, distance_upper_bound=radius_px)
    dist, det = np.asarray(dist), np.asarray(det)
    star = np.flatnonzero(np.isfinite(dist))
    star = star[np.argsort(dist[star], kind="stable")]
    _, first = np.unique(det[star], return_index=True)
    star = star[first]
    return star, det[star]


def _pairs_after_shift(
    predicted_xy: np.ndarray, detections: KDTree
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs within the search radius after taking out the common shift."""
    shift = np.zeros(2)
    for _ in range(2):
        star, det = _pairs(predicted_xy + shift, detections, _SEARCH_RADIUS_PX)
        if len(star) < _MIN_PAIRS:
            break
        shift = np.median(detections.data[det] - predicted_xy[star], axis=0)
    return _pairs(predicted_xy + shift, detections, _SEARCH_RADIUS_PX)


def _rigid_correction(
    wcs: WCSSolution, xy: np.ndarray, sky: np.ndarray
) -> WCSSolution:
    """Turn ``wcs`` so that the detections fall on their catalog stars.

    Three angles only (Wahba's problem, solved by SVD), so a handful of stars is
    enough and distortion and scale are untouched.
    """
    target = _unit_vectors(sky[:, 0], sky[:, 1])
    u, _, vt = np.linalg.svd(target.T @ _pixels_to_vectors(wcs, xy))
    proper = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    return _rotate_wcs(wcs, u @ proper @ vt)


def _residuals_arcsec(
    wcs: WCSSolution, xy: np.ndarray, sky: np.ndarray
) -> np.ndarray:
    """Distance on the sky between detections and their catalog stars."""
    gap = _pixels_to_vectors(wcs, xy) - _unit_vectors(sky[:, 0], sky[:, 1])
    return np.degrees(np.linalg.norm(gap, axis=1)) * 3600.0


def _moved(before: np.ndarray, after: np.ndarray) -> bool:
    """Whether three angles lower the residuals by more than noise would."""
    dof = 2 * len(after) - 3
    ssr = float(np.sum(after**2))
    gain = float(np.sum(before**2)) - ssr
    return gain / 3.0 > float(f_distribution.isf(_MOVED_FTEST_P, 3, dof)) * ssr / dof


def _in_frame(xy: np.ndarray, frame_shape: tuple[int, int]) -> np.ndarray:
    h, w = frame_shape
    return (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)


def _star_matches(xy: np.ndarray, sky: np.ndarray) -> list[StarMatch]:
    return [StarMatch(*row) for row in np.column_stack([xy, sky]).tolist()]


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameStars:
    """One frame as the tracker sees it.

    Attributes
    ----------
    xy : np.ndarray
        Detected stars, (N, 2) pixels.
    utc_mjd : float
        Mid-exposure time.
    shape : tuple[int, int]
        Frame ``(height, width)``.
    backend : CatalogBackend
        Reference catalog.
    mag_limit : float
        Faintest catalog star to use.
    fit : callable
        Full plate fit of the pipeline, ``list[StarMatch] -> WCSSolution``.
    max_residual_arcsec : float
        Largest RMS residual that is accepted as a lock.
    accuracy_budget_arcsec : float
        Budget for ``WCSSolution.accuracy_flag``.  The flag is reported and does
        not decide on the lock: at the centroid noise the configuration allows
        for, it also fires on good solutions.
    """

    xy: np.ndarray
    utc_mjd: float
    shape: tuple[int, int]
    backend: CatalogBackend
    mag_limit: float
    fit: Callable[[list[StarMatch]], WCSSolution]
    max_residual_arcsec: float
    accuracy_budget_arcsec: float

    @staticmethod
    def positions(stars: Sequence[Detection]) -> np.ndarray:
        """Pixel positions of ``stars`` in the form of :attr:`xy`."""
        return np.array([[d.x, d.y] for d in stars], dtype=np.float64)


@dataclass(frozen=True)
class _Cone:
    """Catalog stars around a pointing, brightest first."""

    centre: np.ndarray
    sky: np.ndarray
    backend: CatalogBackend
    mag_limit: float


@dataclass(frozen=True)
class _Lock:
    """The last accepted solution."""

    wcs: WCSSolution
    utc_mjd: float
    #: Pairs and completeness of the best frame since the blind solve.
    pairs: int
    completeness: float


Solution = tuple[WCSSolution, list[StarMatch]]


class PointingTracker:
    """Follows the pointing of one fixed camera from frame to frame.

    Pass one instance per camera as ``pointing_tracker`` to ``run_pipeline``,
    ``PipelineStream`` or the other entry points and keep it for the whole
    night.  Frames may come in any order; times are taken from ``utc_mjd``.

    Attributes
    ----------
    lock_state : str
        ``"unlocked"`` before the first solution, ``"locked"`` when the last
        frame was solved through the tracker, ``"lost"`` when it was not.
    """

    def __init__(self) -> None:
        self.lock_state: Literal["unlocked", "locked", "lost"] = "unlocked"
        self._lock: _Lock | None = None
        self._cone: _Cone | None = None

    def predict(self, utc_mjd: float) -> WCSSolution | None:
        """Plate solution expected at ``utc_mjd``, or None before the first lock."""
        if self._lock is None:
            return None
        return propagate_wcs(self._lock.wcs, self._lock.utc_mjd, utc_mjd)

    def hints(self, pointing: PointingHint, utc_mjd: float) -> list[PointingHint]:
        """Starting points for a blind solve, best first.

        A fixed mount turns away from a hint given in RA/Dec by 15 degrees per
        hour, so after a lost lock ``pointing`` moved to where the camera should
        look at ``utc_mjd`` comes before ``pointing`` itself.  ``pointing`` is
        left out when it is nearly the same.  Otherwise a frame that cannot be
        solved at all (cloud) costs two blind solves instead of one.
        """
        wcs = self.predict(utc_mjd)
        if wcs is None:
            return [pointing]
        moved = replace(
            pointing,
            ra_deg=wcs.crval1,
            dec_deg=wcs.crval2,
            pixel_scale_arcsec=_pixel_scale_deg(wcs) * 3600.0,
        )
        gap = _tangent_basis(wcs.crval1, wcs.crval2)[2] - (
            _tangent_basis(pointing.ra_deg, pointing.dec_deg)[2]
        )
        same = _SAME_HINT_FRACTION * math.radians(pointing.radius_deg)
        return [moved] if np.linalg.norm(gap) < same else [moved, pointing]

    def recentre(self, frame: FrameStars) -> Solution | None:
        """Solve a frame from the last lock.

        Returns the plate solution and all catalog stars in the frame (for the
        star mask), or None when there is no lock or it does not hold.
        """
        lock, predicted = self._lock, self.predict(frame.utc_mjd)
        if lock is None or predicted is None:
            return None
        self.lock_state = "lost"
        if len(frame.xy) < _MIN_PAIRS:
            return None
        all_sky, all_xy = self._stars_in_frame(predicted, frame)
        limit = _catalog_limit(max(len(frame.xy), lock.pairs))
        sky = all_sky[:limit]
        detections = KDTree(frame.xy)
        star, det = _pairs_after_shift(all_xy[:limit], detections)
        wcs = predicted
        for _ in range(2):
            if len(star) < _MIN_PAIRS:
                return None
            wcs = _rigid_correction(wcs, frame.xy[det], sky[star])
            star, det = _pairs(_sky_to_pixels(wcs, sky), detections, _PAIR_RADIUS_PX)
        if not _enough(len(star), sky, frame, _MIN_PAIRED_FRACTION):
            return None

        xy, sky = frame.xy[det], sky[star]
        matches = _star_matches(xy, sky)
        completeness = len(matches) / len(all_sky)
        needed = (
            _FULL_FIT_COMPLETENESS_RICH
            if len(matches) >= _RICH_PAIRS
            else _FULL_FIT_COMPLETENESS
        )
        if completeness >= needed * lock.completeness:
            wcs = frame.fit(matches)
        else:
            before = _residuals_arcsec(predicted, xy, sky)
            after = _residuals_arcsec(wcs, xy, sky)
            if not _moved(before, after):
                wcs, after = predicted, before
            wcs = replace(
                wcs,
                rms_arcsec=float(np.sqrt(np.mean(after**2))),
                n_stars=len(matches),
                accuracy_flag=False,
            )
            wcs = _check_accuracy(
                wcs, matches, frame.shape, frame.accuracy_budget_arcsec
            )
            if lock.pairs < _MIN_CHECKED_STARS:
                wcs = replace(wcs, accuracy_flag=True)
        return self._accept(
            wcs,
            frame,
            max(lock.pairs, len(matches)),
            max(lock.completeness, completeness),
        )

    def lock(self, wcs: WCSSolution, frame: FrameStars) -> Solution | None:
        """Check a blind solution against all detections and keep it if it holds.

        The blind solve matches a few bright stars.  Through a lens with barrel
        distortion that solution is good in the middle of the frame only, so it
        is refitted on the stars that pair until no more are won.  Returns the
        same as :meth:`recentre`; None means that the solution did not hold and
        that the state is unchanged.
        """
        if len(frame.xy) < _MIN_PAIRS:
            return None
        detections = KDTree(frame.xy)
        limit = _catalog_limit(len(frame.xy))
        pairs = 0
        for _ in range(_MAX_LOCK_PASSES):
            sky, xy = self._stars_in_frame(wcs, frame)
            star, det = _pairs(xy[:limit], detections, _SEARCH_RADIUS_PX)
            if len(star) < _MIN_PAIRS or len(star) <= pairs * (1.0 + _LOCK_GROWTH):
                break
            pairs = len(star)
            wcs = frame.fit(_star_matches(frame.xy[det], sky[star]))
        sky, xy = self._stars_in_frame(wcs, frame)
        star, det = _pairs(xy[:limit], detections, _PAIR_RADIUS_PX)
        if not _enough(len(star), sky[:limit], frame, _MIN_PAIRED_FRACTION_NEW_LOCK):
            return None
        wcs = frame.fit(_star_matches(frame.xy[det], sky[star]))
        return self._accept(wcs, frame, len(star), len(star) / len(sky))

    def _accept(
        self, wcs: WCSSolution, frame: FrameStars, pairs: int, completeness: float
    ) -> Solution | None:
        """Store a solution and return it with the catalog stars in the frame."""
        if wcs.rms_arcsec > frame.max_residual_arcsec:
            return None
        self._lock = _Lock(wcs, frame.utc_mjd, pairs, completeness)
        self.lock_state = "locked"
        sky, xy = self._stars_in_frame(wcs, frame)
        return wcs, _star_matches(xy, sky)

    def _stars_in_frame(
        self, wcs: WCSSolution, frame: FrameStars
    ) -> tuple[np.ndarray, np.ndarray]:
        """RA/Dec and pixels of the catalog stars in the frame, brightest first."""
        sky = self._stars_around(wcs, frame)
        xy = _sky_to_pixels(wcs, sky)
        keep = _in_frame(xy, frame.shape)
        return sky[keep], xy[keep]

    def _stars_around(self, wcs: WCSSolution, frame: FrameStars) -> np.ndarray:
        """Catalog stars around the frame, read again only after some motion."""
        centre = _tangent_basis(wcs.crval1, wcs.crval2)[2]
        cone = self._cone
        if (
            cone is None
            or cone.backend is not frame.backend
            or cone.mag_limit != frame.mag_limit
            or np.linalg.norm(cone.centre - centre) > math.radians(_CONE_REUSE_DEG)
        ):
            radius_px = math.hypot(*frame.shape) / 2.0
            stars = frame.backend.cone_search(
                wcs.crval1,
                wcs.crval2,
                _pixel_scale_deg(wcs) * radius_px + _CONE_MARGIN_DEG,
                mag_limit=frame.mag_limit,
            )
            stars = sorted(stars, key=lambda s: s.magnitude)
            sky = np.array([[s.ra_deg, s.dec_deg] for s in stars], dtype=np.float64)
            cone = _Cone(centre, sky.reshape(-1, 2), frame.backend, frame.mag_limit)
            self._cone = cone
        return cone.sky


def _catalog_limit(n_detections: int) -> int:
    return max(_MIN_CATALOG_STARS, _CATALOG_PER_DETECTION * n_detections)


def _enough(
    n_pairs: int, sky: np.ndarray, frame: FrameStars, fraction: float
) -> bool:
    """Whether enough of the detections (or catalog stars, if fewer) paired."""
    return n_pairs >= max(_MIN_PAIRS, fraction * min(len(sky), len(frame.xy)))
