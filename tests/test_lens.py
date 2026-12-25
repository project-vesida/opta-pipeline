"""Kept lens calibration (opta_pipeline.lens) and its use in the plate solve.

Simulated star matches at full frame size (3840×2160, the config's plate
scale) with 3 % barrel distortion and 0.1 px centroid noise per axis, unless a
test says otherwise.  The error is measured at the four frame corners against
the true pointing.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from opta_pipeline.astrometry import (
    StarMatch,
    WCSSolution,
    fit_wcs_sip,
    pixels_to_radec,
    radec_to_pixels,
)
from opta_pipeline.config import (
    CENTROIDING_FRACTION_PX,
    DEFAULTS_PATH,
    PipelineConfig,
)
from opta_pipeline.lens import (
    LensCalibration,
    check_lens_calibration,
    fit_lens_calibration,
    update_lens_calibration,
)
from opta_pipeline.pipeline import _fit_wcs_for

_CONFIG = PipelineConfig.default()
_MAX_RESIDUAL = _CONFIG.astrometry.max_residual_arcsec
_BUDGET_ARCSEC = 10.0  # OpTA.NOD.ACC

_H, _W = _SHAPE = (2160, 3840)
_CENTRE = (_W / 2.0, _H / 2.0)
with open(DEFAULTS_PATH, encoding="utf-8") as _fh:
    _SCALE = yaml.safe_load(_fh)["hardware"]["pixel_scale_arcsec"] / 3600.0
_TRUE = WCSSolution(
    crpix1=_CENTRE[0], crpix2=_CENTRE[1], crval1=135.0, crval2=45.0,
    cd1_1=_SCALE, cd1_2=0.0, cd2_1=0.0, cd2_2=_SCALE, rms_arcsec=0.0, n_stars=0,
)
_BARREL = -0.03


def _image(
    x: float, y: float, centre: tuple[float, float] = _CENTRE, k1: float = _BARREL
) -> tuple[float, float]:
    """Where the simulated lens images the ideal pixel (x, y)."""
    dx, dy = x - centre[0], y - centre[1]
    f = 1.0 + k1 * (dx * dx + dy * dy) / math.hypot(*_CENTRE) ** 2
    return centre[0] + dx * f, centre[1] + dy * f


def _matches(
    n: int,
    seed: int,
    centre: tuple[float, float] = _CENTRE,
    k1: float = _BARREL,
    noise: float = 0.1,
    zoom: float = 1.0,
) -> list[StarMatch]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = rng.uniform(0, _W), rng.uniform(0, _H)
        ra, dec = pixels_to_radec(_TRUE, x, y)
        x = _CENTRE[0] + zoom * (x - _CENTRE[0])
        y = _CENTRE[1] + zoom * (y - _CENTRE[1])
        xm, ym = _image(x, y, centre, k1)
        out.append(
            StarMatch(xm + rng.normal(0, noise), ym + rng.normal(0, noise), ra, dec)
        )
    return out


def _corner_error_arcsec(
    wcs: WCSSolution, centre: tuple[float, float] = _CENTRE, k1: float = _BARREL
) -> float:
    errors = []
    for x in (0.0, float(_W)):
        for y in (0.0, float(_H)):
            ra0, dec0 = pixels_to_radec(_TRUE, x, y)
            ra, dec = pixels_to_radec(wcs, *_image(x, y, centre, k1))
            d_ra = (ra - ra0) * math.cos(math.radians(dec0))
            errors.append(math.hypot(d_ra, dec - dec0) * 3600.0)
    return max(errors)


@pytest.fixture(scope="module", name="lens")
def lens_fixture() -> LensCalibration:
    return fit_lens_calibration(
        _matches(1000, seed=0),
        _SHAPE,
        _MAX_RESIDUAL,
        node_id="NODE-01",
        utc_mjd=61000.25,
        temp_c=-3.5,
    )


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------


def test_moved_optical_centre_is_found() -> None:
    centre = (_CENTRE[0] + 10.0, _CENTRE[1] - 10.0)
    lens = fit_lens_calibration(_matches(1000, 1, centre), _SHAPE, _MAX_RESIDUAL)
    assert lens.cx == pytest.approx(centre[0], abs=1.0)
    assert lens.cy == pytest.approx(centre[1], abs=1.0)
    # The per-frame fit keeps the centre fixed and misses the budget.
    frame = _matches(1000, 2, centre)
    fitted = fit_wcs_sip(frame, _SHAPE, _MAX_RESIDUAL)
    kept = fit_wcs_sip(frame, _SHAPE, _MAX_RESIDUAL, lens=lens)
    assert _corner_error_arcsec(fitted, centre) > _BUDGET_ARCSEC
    assert _corner_error_arcsec(kept, centre) < 0.5 * _BUDGET_ARCSEC


def test_lens_without_distortion_stays_centred() -> None:
    lens = fit_lens_calibration(_matches(300, 3, k1=0.0), _SHAPE, _MAX_RESIDUAL)
    assert (lens.cx, lens.cy) == _CENTRE
    assert abs(lens.a1) < 1e-3


def test_mismatches_are_dropped() -> None:
    matches = _matches(400, seed=4)
    shifted = [dataclasses.replace(m, x_px=m.x_px + 15.0) for m in matches[:20]]
    lens = fit_lens_calibration(shifted + matches[20:], _SHAPE, _MAX_RESIDUAL)
    assert lens.n_stars == 380
    wcs = fit_wcs_sip(matches, _SHAPE, _MAX_RESIDUAL, lens=lens)
    assert _corner_error_arcsec(wcs) < 0.5 * _BUDGET_ARCSEC


def test_calibration_from_400_noisy_stars_meets_the_budget() -> None:
    """The number of stars docs/interfaces.md recommends, at the budgeted noise."""
    exact = _matches(1000, 100, noise=0.0)
    for seed in range(20):
        noisy = _matches(400, seed, noise=CENTROIDING_FRACTION_PX)
        lens = fit_lens_calibration(noisy, _SHAPE, _MAX_RESIDUAL)
        wcs = fit_wcs_sip(exact, _SHAPE, _MAX_RESIDUAL, lens=lens)
        assert _corner_error_arcsec(wcs) < _BUDGET_ARCSEC


def test_calibration_refuses_poor_star_fields() -> None:
    for n in (0, 99):
        with pytest.raises(ValueError, match="at least 100"):
            fit_lens_calibration(_matches(n, 5), _SHAPE, _MAX_RESIDUAL)
    one_corner_empty = [
        m for m in _matches(400, 6) if m.x_px < 0.75 * _W or m.y_px < 0.75 * _H
    ]
    with pytest.raises(ValueError, match="four corners"):
        fit_lens_calibration(one_corner_empty, _SHAPE, _MAX_RESIDUAL)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------


def test_save_load_round_trip(lens: LensCalibration, tmp_path: Path) -> None:
    lens.save(tmp_path / "lens.yaml")
    assert LensCalibration.load(tmp_path / "lens.yaml") == lens


def test_numpy_numbers_can_be_saved(lens: LensCalibration, tmp_path: Path) -> None:
    path = tmp_path / "lens.yaml"
    warm = dataclasses.replace(
        lens,
        frame_shape=tuple(np.array(_SHAPE)),
        n_stars=np.int64(1000),
        utc_mjd=np.float64(61000.5),
        temp_c=np.float32(3.5),
    )
    warm.save(path)
    assert LensCalibration.load(path) == warm


def test_failed_save_keeps_the_old_file(lens: LensCalibration, tmp_path: Path) -> None:
    path = tmp_path / "lens.yaml"
    lens.save(path)
    with pytest.raises(yaml.YAMLError):
        dataclasses.replace(lens, node_id=np.str_("NODE-02")).save(path)
    assert LensCalibration.load(path) == lens


def test_load_accepts_json(lens: LensCalibration, tmp_path: Path) -> None:
    small = dataclasses.replace(lens, a2=1e-05)
    path = tmp_path / "lens.json"
    path.write_text(json.dumps({"format_version": 1, **dataclasses.asdict(small)}))
    assert "1e-05" in path.read_text()  # PyYAML alone reads this as text
    assert LensCalibration.load(path) == small


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 2},
        {"a1": None},
        {"a1": float("nan")},
        {"frame_shape": [2160]},
        {"frame_shape": [2160.7, 3840]},
        {"n_stars": "abc"},
        {"unknown": 1},
    ],
)
def test_load_refuses_bad_files(
    lens: LensCalibration, tmp_path: Path, change: dict[str, object]
) -> None:
    path = tmp_path / "lens.yaml"
    lens.save(path)
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **change}))
    with pytest.raises(ValueError, match="is not a lens calibration"):
        LensCalibration.load(path)


# ---------------------------------------------------------------------------
# Using it
# ---------------------------------------------------------------------------


def test_ten_star_frames_meet_the_budget(lens: LensCalibration) -> None:
    """A fresh fit is silently out of budget in a third of these frames."""

    def silent_misses(kept: LensCalibration | None) -> int:
        n = 0
        for seed in range(1, 41):
            wcs = fit_wcs_sip(_matches(10, seed), _SHAPE, _MAX_RESIDUAL, lens=kept)
            n += _corner_error_arcsec(wcs) > _BUDGET_ARCSEC and not wcs.accuracy_flag
        return n

    assert silent_misses(None) >= 10
    assert silent_misses(lens) <= 2


@pytest.mark.parametrize("n", range(3, 8))
def test_too_few_stars_are_flagged(lens: LensCalibration, n: int) -> None:
    wcs = fit_wcs_sip(_matches(n, seed=n), _SHAPE, _MAX_RESIDUAL, lens=lens)
    assert wcs.accuracy_flag


def test_solution_carries_the_calibration(lens: LensCalibration) -> None:
    wcs = fit_wcs_sip(_matches(50, seed=7), _SHAPE, _MAX_RESIDUAL, lens=lens)
    assert not wcs.accuracy_flag
    assert (wcs.sip_a1, wcs.sip_a2) == (lens.a1, lens.a2)
    assert (wcs.sip_cx, wcs.sip_cy) == (lens.cx, lens.cy)
    x, y = radec_to_pixels(wcs, *pixels_to_radec(wcs, 30.0, 2100.0))
    assert (x, y) == pytest.approx((30.0, 2100.0), abs=1e-3)


def test_other_frame_shape_is_refused(lens: LensCalibration) -> None:
    with pytest.raises(ValueError, match="frames of shape"):
        fit_wcs_sip(_matches(20, 8), (1080, 1920), _MAX_RESIDUAL, lens=lens)


# ---------------------------------------------------------------------------
# Config key
# ---------------------------------------------------------------------------


def _config_with(tmp_path: Path, **astrometry: object) -> PipelineConfig:
    raw = yaml.safe_load(DEFAULTS_PATH.read_text(encoding="utf-8"))
    raw["astrometry"].update(astrometry)
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return PipelineConfig.from_yaml(path)


def test_config_loads_the_file_beside_it(
    lens: LensCalibration, tmp_path: Path
) -> None:
    lens.save(tmp_path / "lens.yaml")
    config = _config_with(tmp_path, lens_calibration="lens.yaml")
    assert config.astrometry.lens_calibration == lens
    wcs = _fit_wcs_for(_matches(10, seed=9), _SHAPE, config)
    assert wcs.sip_a1 == lens.a1


def test_no_calibration_is_the_default() -> None:
    assert _CONFIG.astrometry.lens_calibration is None
    matches = _matches(200, seed=10)
    assert _fit_wcs_for(matches, _SHAPE, _CONFIG) == fit_wcs_sip(
        matches, _SHAPE, _MAX_RESIDUAL
    )


def test_calibration_without_distortion_model_is_refused(
    lens: LensCalibration, tmp_path: Path
) -> None:
    lens.save(tmp_path / "lens.yaml")
    with pytest.raises(ValueError, match="sip_distortion"):
        _config_with(tmp_path, lens_calibration="lens.yaml", sip_distortion=False)


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

_OFF_CENTRE = (_CENTRE[0] + 5.0, _CENTRE[1] + 5.0)


def _frames(
    n_frames: int, n: int, centre: tuple[float, float] = _CENTRE, k1: float = _BARREL
) -> list[list[StarMatch]]:
    return [_matches(n, 100 + i, centre, k1) for i in range(n_frames)]


def test_unchanged_lens_stays_ok(lens: LensCalibration) -> None:
    status = check_lens_calibration(lens, _frames(20, 130), _MAX_RESIDUAL)
    assert status.state == "ok"
    assert len(status.frame_errors_arcsec) == 20
    assert sum(e > 0.0 for e in status.frame_errors_arcsec) <= 1


def test_focal_length_change_alone_is_no_drift(lens: LensCalibration) -> None:
    """The plate solution of each frame absorbs the scale."""
    frames = [_matches(400, seed, zoom=1.001) for seed in range(3)]
    assert check_lens_calibration(lens, frames, _MAX_RESIDUAL).state == "ok"


def test_small_change_is_drifting(lens: LensCalibration) -> None:
    frames = _frames(3, 400, k1=_BARREL + 0.0002)
    status = check_lens_calibration(lens, frames, _MAX_RESIDUAL)
    assert status.state == "drifting"
    assert 0.0 < status.corner_error_arcsec <= _BUDGET_ARCSEC


@pytest.mark.parametrize(
    ("centre", "k1"), [(_CENTRE, _BARREL + 0.0005), (_OFF_CENTRE, _BARREL)]
)
def test_stale_calibration_is_reported_and_repaired(
    lens: LensCalibration, centre: tuple[float, float], k1: float
) -> None:
    """Over budget at the corner although no frame carries accuracy_flag."""
    frames = _frames(3, 130, centre, k1)
    probe = _matches(1000, 99, centre, k1)
    before = fit_wcs_sip(probe, _SHAPE, _MAX_RESIDUAL, lens=lens)
    error = _corner_error_arcsec(before, centre, k1)
    assert error > _BUDGET_ARCSEC and not before.accuracy_flag

    status = check_lens_calibration(lens, frames, _MAX_RESIDUAL)
    assert status.state == "stale"
    assert status.corner_error_arcsec == pytest.approx(error, abs=6.0)

    updated = update_lens_calibration(lens, frames, _MAX_RESIDUAL, temp_c=20.0)
    after = fit_wcs_sip(probe, _SHAPE, _MAX_RESIDUAL, lens=updated)
    assert _corner_error_arcsec(after, centre, k1) < 0.7 * _BUDGET_ARCSEC
    assert (updated.node_id, updated.temp_c, updated.utc_mjd) == ("NODE-01", 20.0, None)
    assert updated.n_stars == pytest.approx(390, abs=4)


def test_400_matches_show_drift_at_the_budgeted_noise(lens: LensCalibration) -> None:
    """The number of matches docs/interfaces.md recommends for noisy centroids."""
    frames = [
        _matches(400, seed, _OFF_CENTRE, noise=CENTROIDING_FRACTION_PX)
        for seed in range(100, 103)
    ]
    assert check_lens_calibration(lens, frames, _MAX_RESIDUAL).state == "stale"


def _with_mismatches(
    matches: list[StarMatch], n: int, offset_px: float
) -> list[StarMatch]:
    """The first *n* stars paired wrongly, each off in another direction."""
    wrong = [
        dataclasses.replace(
            m,
            x_px=m.x_px + offset_px * math.cos(i),
            y_px=m.y_px + offset_px * math.sin(i),
        )
        for i, m in enumerate(matches[:n])
    ]
    return wrong + matches[n:]


@pytest.mark.parametrize(
    ("n_wrong", "offset_px"),
    [((1, 1, 1), 15.0), ((0, 0, 1), 15.0), ((10, 10, 10), 40.0)],
)
@pytest.mark.parametrize(
    ("centre", "k1", "state"),
    [
        (_CENTRE, _BARREL, "ok"),
        (_CENTRE, _BARREL + 0.0005, "stale"),
        (_CENTRE, _BARREL + 0.001, "stale"),
        (_OFF_CENTRE, _BARREL, "stale"),
    ],
)
def test_mismatches_do_not_change_the_verdict(
    lens: LensCalibration,
    centre: tuple[float, float],
    k1: float,
    state: str,
    n_wrong: tuple[int, ...],
    offset_px: float,
) -> None:
    frames = [
        _with_mismatches(matches, n, offset_px)
        for matches, n in zip(_frames(3, 130, centre, k1), n_wrong, strict=True)
    ]
    assert check_lens_calibration(lens, frames, _MAX_RESIDUAL).state == state


def test_unusable_newest_frame_does_not_hide_drift(lens: LensCalibration) -> None:
    """A frame of mostly wrong pairs is left out, not counted as free of drift."""
    frames = _frames(4, 130, k1=_BARREL + 0.0005)
    frames[3] = _with_mismatches(frames[3], 100, 200.0)
    status = check_lens_calibration(lens, frames, _MAX_RESIDUAL)
    assert (status.state, len(status.frame_errors_arcsec)) == ("stale", 3)


def test_drift_must_show_in_three_frames_in_a_row(lens: LensCalibration) -> None:
    good, bad = _frames(1, 400), _frames(3, 400, k1=_BARREL + 0.0005)
    state = [
        check_lens_calibration(lens, frames, _MAX_RESIDUAL).state
        for frames in (bad[:2], bad[:2] + good, good + bad)
    ]
    assert state == ["unknown", "ok", "stale"]


def test_frames_with_few_matches_are_not_judged(lens: LensCalibration) -> None:
    frames = _frames(5, 129, k1=_BARREL + 0.001)
    status = check_lens_calibration(lens, frames, _MAX_RESIDUAL)
    assert (status.state, status.frame_errors_arcsec) == ("unknown", ())


def test_low_elevation_refraction_shows_as_drift() -> None:
    """The documented limit: take the frames high in the sky."""

    def refracted(elevation: float, n: int, seed: int) -> list[StarMatch]:
        # Declination plays the elevation; stars appear higher than they are.
        pointing = dataclasses.replace(_TRUE, crval2=elevation)
        out = []
        for m in _matches(n, seed):
            ideal = radec_to_pixels(_TRUE, m.ra_deg, m.dec_deg)
            ra, seen = pixels_to_radec(pointing, *ideal)
            # Bennett (1982), arcminutes for an apparent elevation in degrees.
            lift = 1.0 / math.tan(math.radians(seen + 7.31 / (seen + 4.4))) / 60.0
            out.append(StarMatch(m.x_px, m.y_px, ra, seen - lift))
        return out

    lens = fit_lens_calibration(refracted(60.0, 1000, 0), _SHAPE, _MAX_RESIDUAL)
    high, low = (
        check_lens_calibration(
            lens, [refracted(e, 400, seed) for seed in (1, 2, 3)], _MAX_RESIDUAL
        )
        for e in (60.0, 30.0)
    )
    assert high.state == "ok"
    assert low.state != "ok"


def test_update_is_pulled_towards_the_old_values(lens: LensCalibration) -> None:
    """Heavier old values keep the coefficients closer to them."""
    frames = _frames(3, 130, k1=_BARREL + 0.0005)
    change = [
        abs(
            update_lens_calibration(
                lens, frames, _MAX_RESIDUAL, prior_stars=prior
            ).undistort(0.0, 0.0)[0]
            - lens.undistort(0.0, 0.0)[0]
        )
        for prior in (0.0, 400.0, 1e6)
    ]
    assert change[0] > 1.3 * change[1] > 10.0 * change[2]


def test_update_drops_mismatches(lens: LensCalibration) -> None:
    frames = _frames(3, 130)
    frames[0][:10] = [
        dataclasses.replace(m, y_px=m.y_px + 15.0) for m in frames[0][:10]
    ]
    assert update_lens_calibration(lens, frames, _MAX_RESIDUAL).n_stars <= 380


def test_update_refuses_poor_star_fields(lens: LensCalibration) -> None:
    for frames in ([], _frames(20, 7), _frames(9, 11)):
        with pytest.raises(ValueError, match="at least 100"):
            update_lens_calibration(lens, frames, _MAX_RESIDUAL)
