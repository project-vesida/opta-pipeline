"""Fixed-mount pointing: propagation, re-centring, cloud, knock, first lock, drift.

Runs without opta-model: the detections are projected catalog stars plus centroid
noise and false detections, on the 25 mm lens geometry (23.93 arcsec/px).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

import erfa
import numpy as np
import pytest

import opta_pipeline.pipeline as pipeline_mod
from opta_pipeline.astrometry import (
    StarMatch,
    WCSSolution,
    fit_wcs,
    pixels_to_radec,
    radec_to_pixels,
)
from opta_pipeline.catalog import GaiaDR3Catalog
from opta_pipeline.config import PipelineConfig
from opta_pipeline.detect import Detection
from opta_pipeline.match import PointingHint
from opta_pipeline.mount import (
    PointingTracker,
    _Drift,
    _pixels_to_vectors,
    _sky_to_pixels,
    propagate_wcs,
)
from opta_pipeline.pipeline import FrameContext, _solve_frame_wcs

SCALE = 23.93
MJD0 = 60000.0
CONFIG = PipelineConfig.default()
DETECTION_LIMIT_MAG = 9.5
FALSE_SNR = 4.0  # real stars start at 8
BUDGET_ARCSEC = 10.0  # OpTA.NOD.ACC


def _wcs(
    shape: tuple[int, int], ra: float = 135.0, dec: float = 45.0, barrel: float = 0.0
) -> WCSSolution:
    """True plate solution; ``barrel`` is the undistortion at the corner."""
    h, w = shape
    roll, s = math.radians(11.0), SCALE / 3600.0
    c, d = s * math.cos(roll), s * math.sin(roll)
    return WCSSolution(
        *(w / 2.0, h / 2.0, ra, dec, c, -d, d, c, 0.0, 0),
        sip_a1=barrel,
        sip_cx=w / 2.0,
        sip_cy=h / 2.0,
        sip_rhalf=math.hypot(w, h) / 2.0,
    )


def _max_error_arcsec(wcs: WCSSolution, truth: WCSSolution) -> float:
    """Largest sky error over a grid of the frame, corners included."""
    x, y = np.meshgrid(
        np.linspace(0.0, 2.0 * truth.crpix1, 9), np.linspace(0.0, 2.0 * truth.crpix2, 7)
    )
    xy = np.column_stack([x.ravel(), y.ravel()])
    gap = _pixels_to_vectors(wcs, xy) - _pixels_to_vectors(truth, xy)
    return float(np.degrees(np.linalg.norm(gap, axis=1).max()) * 3600.0)


# ---------------------------------------------------------------------------
# Propagation and projection
# ---------------------------------------------------------------------------


STATION = (46.95, 7.44)


def _earth_fixed_grid(mjd: float, az: float, el: float) -> list[StarMatch]:
    """ICRS positions of pixels that are fixed in azimuth and elevation (ERFA)."""
    matches = []
    for x in np.linspace(0.0, 3840.0, 7):
        for y in np.linspace(0.0, 2160.0, 5):
            # Tangent plane around (az, el); azimuth runs clockwise, hence -az.
            local = replace(_wcs((2160, 3840)), crval1=-az, crval2=el)
            lon, alt = pixels_to_radec(local, x, y)
            ra, dec = erfa.atoc13(
                "A",
                math.radians(-lon),
                math.radians(90.0 - alt),
                *(2400000.5, mjd, 0.0),  # UTC, UT1 - UTC
                *(math.radians(STATION[1]), math.radians(STATION[0]), 540.0),
                *(0.0, 0.0, 0.0, 0.0, 0.0, 0.6),  # no polar motion, no refraction
            )
            matches.append(
                StarMatch(x, y, math.degrees(float(ra)), math.degrees(float(dec)))
            )
    return matches


@pytest.mark.parametrize("az,el", [(180.0, 45.0), (90.0, 30.0), (0.0, 60.0)])
@pytest.mark.parametrize("seconds", [5.0, 60.0, -60.0])
def test_propagation_agrees_with_erfa(az: float, el: float, seconds: float) -> None:
    later = MJD0 + seconds / 86400.0

    def fit(mjd: float) -> WCSSolution:
        return fit_wcs(_earth_fixed_grid(mjd, az, el), (2160, 3840), 1e9)

    predicted = propagate_wcs(fit(MJD0), MJD0, later)
    assert _max_error_arcsec(predicted, fit(later)) < 0.2
    # Without propagation the sky has moved by 15 arcsec per second.
    assert _max_error_arcsec(fit(MJD0), fit(later)) > 5.0 * abs(seconds)


@pytest.mark.parametrize(
    "lens",
    [
        {},
        {"sip_a1": 0.03, "sip_a2": -0.004},
        {
            "sip_a": (1e-4, -2e-4, 3e-4, 0.03, 1e-3, 0.029, -1e-3),
            "sip_b": (2e-4, 1e-4, -1e-4, 1e-3, 0.03, -2e-3, 0.031),
        },
    ],
    ids=["linear", "radial", "cubic"],
)
def test_array_projection_equals_the_scalar_one(lens: dict) -> None:
    wcs = replace(_wcs((2160, 3840), ra=0.5), **lens)
    rng = np.random.default_rng(0)
    xy = rng.uniform([0.0, 0.0], [3840.0, 2160.0], (200, 2))
    sky = np.array([pixels_to_radec(wcs, x, y) for x, y in xy])
    scalar = np.array([radec_to_pixels(wcs, ra, dec) for ra, dec in sky])
    np.testing.assert_allclose(_sky_to_pixels(wcs, sky), scalar, atol=1e-6)
    ra, dec = np.radians(sky).T
    vectors = [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    np.testing.assert_allclose(
        _pixels_to_vectors(wcs, xy), np.column_stack(vectors), atol=1e-12
    )


# ---------------------------------------------------------------------------
# Tracker, through the solve step of the pipeline
# ---------------------------------------------------------------------------


def _sky(faintest: float, seed: int = 5) -> GaiaDR3Catalog:
    """Uniform stars, 2.9 per square degree to magnitude 9, 10^0.46 more per mag."""
    north = math.sin(math.radians(75.0))
    area = 120.0 * math.degrees(north)  # declination 0 to 75
    n = int(2.9 * 10 ** (0.46 * (faintest - 9.0)) * area)
    rng = np.random.default_rng(seed)
    dec = np.degrees(np.arcsin(rng.uniform(0.0, north, n)))
    return GaiaDR3Catalog(
        135.0 + rng.uniform(-60.0, 60.0, n),
        dec,
        faintest + np.log10(rng.uniform(1e-9, 1.0, n)) / 0.46,
    )


@dataclass
class _Camera:
    """A fixed camera under a sky; ``truth`` is its plate solution at time 0."""

    truth: WCSSolution
    shape: tuple[int, int]
    sky: GaiaDR3Catalog
    noise_px: float = 0.1
    mag_limit: float = DETECTION_LIMIT_MAG

    def at(self, seconds: float) -> WCSSolution:
        return propagate_wcs(self.truth, MJD0, MJD0 + seconds / 86400.0)

    def knocked(self, dx: float, dy: float) -> _Camera:
        """The same camera after a jump by (dx, dy) pixels."""
        w = self.truth
        ra, dec = pixels_to_radec(w, w.crpix1 + dx, w.crpix2 + dy)
        return replace(self, truth=replace(w, crval1=ra, crval2=dec))

    def detections(self, seconds: float, seed: int) -> list[Detection]:
        """All stars to the detection limit, with noise, and 5 % false ones."""
        h, w = self.shape
        truth, rng = self.at(seconds), np.random.default_rng(seed)
        stars = self.sky.cone_search(
            truth.crval1, truth.crval2, 16.0, DETECTION_LIMIT_MAG
        )
        xy = _sky_to_pixels(truth, np.array([[s.ra_deg, s.dec_deg] for s in stars]))
        above_limit = np.array([DETECTION_LIMIT_MAG - s.magnitude for s in stars])
        snr = 8.0 * 10 ** (0.4 * above_limit)
        keep = (xy > 0.0).all(axis=1) & (xy < [w, h]).all(axis=1)
        xy, snr = xy[keep], snr[keep]
        xy = xy + rng.normal(0.0, self.noise_px, xy.shape)
        false = rng.uniform([0.0, 0.0], [w, h], (len(xy) // 20, 2))
        xy = np.vstack([xy, false])
        snr = np.append(snr, np.full(len(false), FALSE_SNR))
        return [
            Detection(
                x=float(x),
                y=float(y),
                snr=float(s),
                elongation=1.1,
                fwhm_px=2.0,
                n_pixels=9,
                angle_deg=0.0,
                flux_e=100.0,
                is_streak=False,
            )
            for (x, y), s in zip(xy, snr)
        ]

    def solve(
        self,
        tracker: PointingTracker | None,
        seconds: float,
        detections: list[Detection] | None = None,
        hint_seconds: float | None = None,
    ) -> WCSSolution | None:
        """Solve a frame with a hint that was right at ``hint_seconds``."""
        if detections is None:
            detections = self.detections(seconds, seed=round(seconds * 25))
        near = self.at(seconds if hint_seconds is None else hint_seconds)
        radius = math.hypot(*self.shape) / 2.0 * SCALE / 3600.0 + 1.0
        hint = PointingHint(
            (near.crval1 + 0.05) % 360.0,
            near.crval2 - 0.03,
            SCALE * 1.01,
            radius,
            self.mag_limit,
        )
        ctx = FrameContext(
            utc_mjd=MJD0 + seconds / 86400.0, frame_id=0, node_id="N", pointing=hint
        )
        wcs, _ = _solve_frame_wcs(
            detections, ctx, CONFIG, self.shape, self.sky, tracker
        )
        return wcs


HD = (1080, 1920)


@pytest.fixture(name="blind_solves")
def blind_solves_fixture(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Grows by one entry per triangle match."""
    calls: list[int] = []
    real = pipeline_mod.match_catalog

    def _counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "match_catalog", _counted)
    return calls


@pytest.fixture(name="locked", scope="module")
def locked_fixture() -> tuple[_Camera, PointingTracker]:
    """A camera with 0.5 % barrel and a tracker locked at time 0.

    Copy the tracker before use (its state is replaced, never changed in place).
    """
    camera = _Camera(_wcs(HD, barrel=0.005), HD, _sky(10.0))
    tracker = PointingTracker()
    wcs = camera.solve(tracker, 0.0)
    assert wcs is not None and tracker.lock_state == "locked"
    assert _max_error_arcsec(wcs, camera.truth) < 3.0
    return camera, tracker


def test_one_blind_solve_serves_the_whole_night(
    locked: tuple[_Camera, PointingTracker], blind_solves: list[int]
) -> None:
    """Gaps, going back in time, and a hint that is hours old."""
    camera, tracker = locked[0], copy.copy(locked[1])
    for seconds in (0.04, 5.0, 65.0, 665.0, 5.0, 4265.0):
        wcs = camera.solve(tracker, seconds, hint_seconds=0.0)
        assert wcs is not None and tracker.lock_state == "locked"
        assert _max_error_arcsec(wcs, camera.at(seconds)) < 3.0
        assert wcs.n_stars > 400
    assert not blind_solves


def test_mask_stars_are_the_catalog_in_the_frame(
    locked: tuple[_Camera, PointingTracker],
) -> None:
    camera, tracker = locked[0], copy.copy(locked[1])
    ctx = FrameContext(
        utc_mjd=MJD0 + 1.0 / 86400.0,
        frame_id=0,
        node_id="N",
        pointing=PointingHint(135.0, 45.0, SCALE, 9.0, camera.mag_limit),
    )
    wcs, got = _solve_frame_wcs(
        camera.detections(1.0, 1), ctx, CONFIG, HD, camera.sky, tracker
    )
    assert wcs is not None
    want = pipeline_mod._project_in_frame(camera.sky, wcs, HD, camera.mag_limit)

    def rows(matches: list[StarMatch]) -> np.ndarray:
        return np.array(sorted((m.ra_deg, m.dec_deg, m.x_px, m.y_px) for m in matches))

    np.testing.assert_allclose(rows(got), rows(want), atol=1e-6)


@pytest.mark.parametrize("n_stars", [5, 10, 16])
def test_thin_cloud_keeps_the_lens_of_the_good_frame(
    locked: tuple[_Camera, PointingTracker], n_stars: int
) -> None:
    """A refit on a few stars would be wrong by more than the budget at the edge."""
    camera, start = locked
    for seed in range(10):
        tracker = copy.copy(start)
        found = [d for d in camera.detections(1.0, seed) if d.snr > FALSE_SNR]
        pick = np.random.default_rng(seed).choice(len(found), n_stars, replace=False)
        wcs = camera.solve(tracker, 1.0, [found[i] for i in pick])
        assert wcs is not None and tracker.lock_state == "locked"
        assert _max_error_arcsec(wcs, camera.at(1.0)) < 5.0


def test_cloud_with_a_hole_keeps_the_lens_of_the_good_frame(
    blind_solves: list[int],
) -> None:
    """Hundreds of stars, all in the middle, say nothing about the lens outside."""
    shape = (2160, 3840)
    camera = _Camera(_wcs(shape, barrel=0.03), shape, _sky(10.0))
    tracker = PointingTracker()
    camera.solve(tracker, 0.0)
    hole = [
        d
        for d in camera.detections(1.0, 1)
        if math.hypot(d.x - 1920.0, d.y - 1080.0) < 600.0
    ]
    assert len(hole) > 150
    wcs = camera.solve(tracker, 1.0, hole)
    assert wcs is not None and len(blind_solves) == 1
    assert _max_error_arcsec(wcs, camera.at(1.0)) < 5.0


def test_cloud_without_stars_keeps_the_state(
    locked: tuple[_Camera, PointingTracker], blind_solves: list[int]
) -> None:
    camera, tracker = locked[0], copy.copy(locked[1])
    assert camera.solve(tracker, 1.0, []) is None
    assert tracker.lock_state == "lost"
    assert camera.solve(tracker, 2.0) is not None
    assert tracker.lock_state == "locked" and not blind_solves


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lock_on_a_handful_of_stars_stays_flagged(seed: int) -> None:
    """Later frames that keep the plate solution of six stars inherit its doubt."""
    camera = _Camera(_wcs(HD, barrel=0.005), HD, _sky(10.0))
    tracker = PointingTracker()
    found = sorted(camera.detections(0.0, seed), key=lambda d: -d.snr)[:6]
    camera.solve(tracker, 0.0, found)
    assert tracker.lock_state == "locked"
    found = sorted(camera.detections(1.0, seed + 500), key=lambda d: -d.snr)[:5]
    wcs = camera.solve(tracker, 1.0, found)
    assert wcs is not None and tracker.lock_state == "locked"
    assert _max_error_arcsec(wcs, camera.at(1.0)) > BUDGET_ARCSEC
    assert wcs.accuracy_flag


@pytest.mark.parametrize("hint_seconds,solves", [(1.0, 1), (7200.0, 2)])
def test_covered_frame_costs_a_second_solve_only_for_another_hint(
    locked: tuple[_Camera, PointingTracker],
    blind_solves: list[int],
    hint_seconds: float,
    solves: int,
) -> None:
    """A good hint of the caller is the predicted pointing; one solve is enough."""
    camera, tracker = locked[0], copy.copy(locked[1])
    false = [d for d in camera.detections(1.0, 1) if d.snr == FALSE_SNR]
    assert len(false) >= 10
    camera.solve(tracker, 1.0, false, hint_seconds=hint_seconds)
    assert tracker.lock_state == "lost"
    assert len(blind_solves) == solves


def test_small_shift_is_followed(
    locked: tuple[_Camera, PointingTracker], blind_solves: list[int]
) -> None:
    """A jump of 5 px (120 arcsec): the full frame and 30 stars both follow it."""
    camera, start = locked
    knocked = camera.knocked(4.0, 3.0)
    found = knocked.detections(1.0, 3)
    few = [found[i] for i in np.random.default_rng(0).choice(len(found), 30, False)]
    for detections in (found, few):
        wcs = knocked.solve(copy.copy(start), 1.0, detections)
        assert wcs is not None and not blind_solves
        assert _max_error_arcsec(wcs, knocked.at(1.0)) < 5.0


def test_knock_after_hours_is_solved_blind_with_a_hint_from_the_tracker(
    locked: tuple[_Camera, PointingTracker], blind_solves: list[int]
) -> None:
    """The hint of the caller is two hours old; alone it leads to the wrong stars."""
    camera, tracker = locked[0], copy.copy(locked[1])
    knocked = camera.knocked(60.0, 20.0)
    wcs = knocked.solve(tracker, 7200.0, hint_seconds=0.0)
    assert wcs is not None and tracker.lock_state == "locked"
    assert len(blind_solves) == 1
    assert _max_error_arcsec(wcs, knocked.at(7200.0)) < BUDGET_ARCSEC
    alone = knocked.solve(None, 7200.0, hint_seconds=0.0)
    assert alone is None or _max_error_arcsec(alone, knocked.at(7200.0)) > 3600.0


def test_lock_holds_at_the_centroid_noise_of_the_budget(
    blind_solves: list[int],
) -> None:
    """0.3 px per axis (config.CENTROIDING_FRACTION_PX), where accuracy_flag is
    set on good solutions."""
    camera = _Camera(_wcs(HD, barrel=0.005), HD, _sky(10.0), noise_px=0.3)
    tracker = PointingTracker()
    for i in range(8):
        wcs = camera.solve(tracker, float(i))
        assert wcs is not None
        assert _max_error_arcsec(wcs, camera.at(float(i))) < BUDGET_ARCSEC
    assert len(blind_solves) == 1


def test_lock_with_a_catalog_deeper_than_the_image(blind_solves: list[int]) -> None:
    """Magnitude 12 (default of PointingHint) against detections to 9.5."""
    camera = _Camera(_wcs(HD), HD, _sky(12.0), mag_limit=12.0)
    tracker = PointingTracker()
    for i in range(3):
        wcs = camera.solve(tracker, float(i))
        assert wcs is not None and tracker.lock_state == "locked"
        assert _max_error_arcsec(wcs, camera.at(float(i))) < 3.0
    assert len(blind_solves) == 1


@pytest.mark.parametrize("barrel,seed", [(0.03, 2), (0.05, 8), (0.05, 11)])
def test_first_lock_through_barrel_distortion(barrel: float, seed: int) -> None:
    """The blind solve alone is far off at the corners of the full sensor."""
    shape = (2160, 3840)
    camera = _Camera(_wcs(shape, barrel=barrel), shape, _sky(10.0, seed))
    blind = camera.solve(None, 0.0)
    assert blind is not None
    assert _max_error_arcsec(blind, camera.truth) > BUDGET_ARCSEC
    tracker = PointingTracker()
    wcs = camera.solve(tracker, 0.0)
    assert wcs is not None and tracker.lock_state == "locked"
    assert _max_error_arcsec(wcs, camera.truth) < BUDGET_ARCSEC


def test_solution_on_the_wrong_sky_is_not_locked(
    locked: tuple[_Camera, PointingTracker], monkeypatch: pytest.MonkeyPatch
) -> None:
    camera = locked[0]
    wrong = _wcs(HD, ra=138.0)
    monkeypatch.setattr(pipeline_mod, "_blind_solve", lambda *_args: wrong)
    tracker = PointingTracker()
    # The answer is the one without a tracker, but it is not used further.
    assert camera.solve(tracker, 0.0) is wrong
    assert tracker.lock_state == "unlocked" and tracker.predict(MJD0) is None


# ---------------------------------------------------------------------------
# Drift and status
# ---------------------------------------------------------------------------


def _night(creep_arcsec: float) -> _Drift:
    """Eight hours of solutions, one in ten minutes, elevation rising steadily."""
    drift: _Drift | None = None
    for i in range(49):
        mjd = MJD0 + i / 144.0
        el = 45.0 + creep_arcsec * i / 48.0 / 3600.0
        wcs = fit_wcs(_earth_fixed_grid(mjd, 170.0, el), (2160, 3840), 1e9)
        axes = _Drift.measure(wcs, mjd)
        drift = _Drift(axes, axes, mjd, mjd) if drift is None else drift.add(axes, mjd)
    assert drift is not None
    return drift


def test_rigid_mount_does_not_drift_over_a_night() -> None:
    """Truth from ERFA.  Without the aberration term this mount "drifts" 32 arcsec."""
    assert _night(creep_arcsec=0.0).boresight_arcsec() < 1.0


def test_creeping_mount_is_measured() -> None:
    drift = _night(creep_arcsec=60.0)
    assert drift.boresight_arcsec() == pytest.approx(60.0, abs=1.0)
    az, el, roll = drift.local_angles(STATION)
    # ERFA has the station on the ellipsoid and UT1 = UTC, as the tracker.
    assert az == pytest.approx(170.0, abs=1.0 / 3600.0)
    assert el == pytest.approx(45.0 + 60.0 / 3600.0, abs=1.0 / 3600.0)
    # _wcs: +y is turned by 11 degrees; its x axis runs against the azimuth.
    assert roll == pytest.approx(11.0, abs=0.01)


def test_drift_is_averaged_and_uses_every_frame_once() -> None:
    rng = np.random.default_rng(0)
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    drift = _Drift(axes, axes, MJD0, MJD0)
    noise = np.radians(5.0 / 3600.0)
    for i in range(1, 3001):  # two minutes at 25 fps, 5 arcsec noise per axis
        noisy = axes + rng.normal(0.0, noise, axes.shape)
        drift = drift.add(noisy, MJD0 + i / 25.0 / 86400.0)
    assert drift.boresight_arcsec() < 1.0
    assert drift.add(axes + 1.0, MJD0 + 100.0 / 86400.0) is drift


def test_status_follows_lock_cloud_and_knock(
    locked: tuple[_Camera, PointingTracker],
) -> None:
    camera, sky_only = locked[0], PointingTracker()
    assert sky_only.status().lock_state == "unlocked"
    assert sky_only.status().drift_arcsec is None

    tracker = PointingTracker(station=STATION)
    for seconds in (0.0, 30.0, 60.0, 90.0):
        camera.solve(tracker, seconds)
    status = tracker.status()
    assert status.lock_state == "locked" and status.age_s == 0.0
    assert status.ra_deg == pytest.approx(camera.at(90.0).crval1, abs=1e-3)
    assert status.drift_arcsec is not None and status.drift_arcsec < 2.0
    assert not status.drift_flag and not status.accuracy_flag
    assert None not in (status.az_deg, status.el_deg, status.roll_deg)

    camera.solve(tracker, 100.0, [])
    status = tracker.status()
    assert status.lock_state == "lost" and status.age_s == pytest.approx(10.0)
    assert status.ra_deg == pytest.approx(camera.at(100.0).crval1, abs=1e-3)

    knocked = camera.knocked(4.0, 3.0)  # 5 px, 120 arcsec
    for seconds in (110.0, 1000.0):
        knocked.solve(tracker, seconds)
    status = tracker.status()
    assert status.lock_state == "locked" and status.drift_flag
    assert status.drift_arcsec == pytest.approx(5.0 * SCALE, abs=3.0)


@pytest.mark.parametrize("shape,seen", [((300, 400), 0.7), (HD, 0.45)])
def test_drift_is_measured_in_haze(shape: tuple[int, int], seen: float) -> None:
    """The mount jumps by 5 px while only a random share of the stars is seen."""
    camera = _Camera(_wcs(shape), shape, _sky(10.0))
    tracker = PointingTracker()
    for seconds in (0.0, 20.0, 40.0, 60.0, 80.0):
        camera.solve(tracker, seconds)
    knocked = camera.knocked(4.0, 3.0)
    for i in range(20):
        seconds = 100.0 + 30.0 * i
        found = knocked.detections(seconds, i)
        kept = np.random.default_rng(i).random(len(found)) < seen
        knocked.solve(tracker, seconds, [d for d, k in zip(found, kept) if k])
        assert tracker.lock_state == "locked"
    status = tracker.status()
    assert status.drift_arcsec == pytest.approx(5.0 * SCALE, abs=3.0)
    assert status.drift_flag


def test_drift_reference_waits_for_enough_stars() -> None:
    """A night that starts through cloud, with 6 stars for the first minute.

    With a reference from those plate fits, this rigid mount "drifts" 15 arcsec.
    """
    camera = _Camera(_wcs(HD, barrel=0.005), HD, _sky(10.0, 4))
    tracker = PointingTracker(station=STATION)
    for seconds in (0.0, 30.0, 60.0):
        found = camera.detections(seconds, 28 + int(seconds))
        camera.solve(tracker, seconds, sorted(found, key=lambda d: -d.snr)[:6])
    status = tracker.status()
    assert status.lock_state == "locked" and status.ra_deg is not None
    assert status.drift_arcsec is None and status.az_deg is None
    for seconds in range(70, 1300, 60):
        camera.solve(tracker, float(seconds))
    status = tracker.status()
    assert status.drift_arcsec is not None and status.drift_arcsec < 2.0
    assert not status.drift_flag
