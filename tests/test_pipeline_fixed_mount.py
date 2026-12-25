"""PointingTracker through the public entry points, on rendered frames.

A fixed camera sees the sky turn while a satellite crosses the frame.  Without a
tracker every solved frame costs a triangle match, with one only the first does.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from opta_model.hardware import VILTROX_85_F14_PRESET, compute_pixel_scale
from sensor_fixtures import SENSOR_SMALL, per_frame_only_config

import opta_pipeline.pipeline as pipeline_mod
from opta_pipeline.astrometry import WCSSolution
from opta_pipeline.config import PipelineConfig
from opta_pipeline.match import PointingHint
from opta_pipeline.mount import PointingTracker, propagate_wcs
from opta_pipeline.pipeline import (
    FrameContext,
    PipelineStream,
    run_pipeline,
    run_track_and_stack,
    run_windowed_track_and_stack,
)
from opta_pipeline.synth import SatelliteSpec, StarSpec, generate_frame
from opta_pipeline.synth.catalog import catalog_stars_in_fov

_SCALE = compute_pixel_scale(
    SENSOR_SMALL.pixel_size_um, VILTROX_85_F14_PRESET.focal_length_mm
)
_W, _H = SENSOR_SMALL.resolution_h, SENSOR_SMALL.resolution_v
_N = 8
Frames = list[tuple[np.ndarray, FrameContext]]


@pytest.fixture(name="frames", scope="module")
def frames_fixture() -> Frames:
    roll, s = math.radians(11.0), _SCALE / 3600.0
    c, d = s * math.cos(roll), s * math.sin(roll)
    start = WCSSolution(_W / 2.0, _H / 2.0, 135.0, 45.0, c, -d, d, c, 0.0, 0)
    out: Frames = []
    for i in range(_N):
        mjd = 60000.0 + i / SENSOR_SMALL.frame_rate_hz / 86400.0
        wcs = propagate_wcs(start, 60000.0, mjd)
        stars = catalog_stars_in_fov(wcs, _W, _H, mag_limit=11.5)
        frame = generate_frame(
            sensor=SENSOR_SMALL,
            optics=VILTROX_85_F14_PRESET,
            sky_mag_arcsec2=21.0,
            satellites=[
                SatelliteSpec(
                    magnitude=7.0,
                    angular_velocity_deg_s=1.2,
                    x_center=_W / 2.0 + 8.0 * (i - _N / 2.0),
                    y_center=_H / 2.0,
                )
            ],
            stars=StarSpec.from_catalog(wcs, stars),
            rng=np.random.default_rng(i),
        )
        hint = PointingHint(135.05, 44.97, _SCALE * 1.01, 0.9, 12.0)
        out.append((frame.data, FrameContext(mjd, i, "N", pointing=hint)))
    return out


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


def test_one_blind_solve_gives_the_same_tracklet(
    frames: Frames, blind_solves: list[int]
) -> None:
    config = per_frame_only_config()
    (without,) = run_pipeline(frames, config)
    assert len(blind_solves) == _N
    blind_solves.clear()

    (with_tracker,) = run_pipeline(frames, config, pointing_tracker=PointingTracker())
    assert len(blind_solves) == 1
    assert len(with_tracker.points) == len(without.points) >= _N - 1
    for a, b in zip(with_tracker.points, without.points):
        d_ra = (a.ra_deg - b.ra_deg) * math.cos(math.radians(b.dec_deg))
        assert math.hypot(d_ra, a.dec_deg - b.dec_deg) * 3600.0 < 2.0


def _stack_config() -> PipelineConfig:
    """Stacking with a token velocity grid: the solves are the subject here."""
    cfg = PipelineConfig.default()
    return replace(
        cfg,
        stacking=replace(
            cfg.stacking,
            coarse_to_fine=False,
            velocity_max_px_s=200.0,
            velocity_step_px_s=200.0,
            window_duration_s=_N / 2 / SENSOR_SMALL.frame_rate_hz,
        ),
    )


def _run_stream(frames: Frames, config: PipelineConfig, **kwargs) -> None:
    stream = PipelineStream(config, **kwargs)
    for raw, ctx in frames:
        stream.push(raw, ctx)
    stream.flush()


@pytest.mark.parametrize(
    "run",
    [run_pipeline, run_track_and_stack, run_windowed_track_and_stack, _run_stream],
)
def test_every_entry_point_hands_the_tracker_on(
    frames: Frames, blind_solves: list[int], run: Callable[..., object]
) -> None:
    run(frames, _stack_config(), pointing_tracker=PointingTracker())
    assert len(blind_solves) == 1


def test_status_follows_frames_without_a_streak(
    frames: Frames, blind_solves: list[int]
) -> None:
    """Ten minutes after a pass a clear frame, after twenty a covered one."""
    tracker = PointingTracker()
    stream = PipelineStream(per_frame_only_config(), pointing_tracker=tracker)
    for raw, ctx in frames:
        stream.push(raw, ctx)
    stream.flush()
    blind_solves.clear()

    ctx = frames[0][1]
    for minutes, state, age_s in ((10, "locked", 0.0), (20, "lost", 600.0)):
        mjd = ctx.utc_mjd + minutes / 1440.0
        wcs = tracker.predict(mjd)
        assert wcs is not None
        stars = catalog_stars_in_fov(wcs, _W, _H, mag_limit=11.5)
        sky = generate_frame(
            sensor=SENSOR_SMALL,
            optics=VILTROX_85_F14_PRESET,
            sky_mag_arcsec2=21.0,
            satellites=[],
            stars=StarSpec.from_catalog(wcs, stars) if state == "locked" else [],
            rng=np.random.default_rng(minutes),
        )
        stream.push(sky.data, replace(ctx, utc_mjd=mjd))
        status = tracker.status()
        assert status.lock_state == state
        assert status.age_s == pytest.approx(age_s, abs=1e-3)
    assert not stream.flush() and not blind_solves
