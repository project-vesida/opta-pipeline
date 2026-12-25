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
from opta_pipeline.lens import LensCalibration, fit_lens_calibration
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
) -> list[StarMatch]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = rng.uniform(0, _W), rng.uniform(0, _H)
        ra, dec = pixels_to_radec(_TRUE, x, y)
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
