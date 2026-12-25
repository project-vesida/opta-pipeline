"""Predicted track-and-stack points are marked and carry the stack's own sigma.

On a frame where the target stays below ``stacking.refine_snr_min`` its
position is ``peak + velocity * t`` and not a measurement.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scene_fixtures import PSF_SIGMA_PX as PSF_SIGMA
from scene_fixtures import render_mover

from opta_pipeline.astrometry import StarMatch, WCSSolution, pixels_to_radec
from opta_pipeline.config import PipelineConfig
from opta_pipeline.likelihood import predicted_position_sigma_px
from opta_pipeline.pipeline import (
    FrameContext,
    StackedPipelineResult,
    VelocityPrior,
    run_track_and_stack,
)
from opta_pipeline.tdm import format_tdm
from opta_pipeline.tracklet import Tracklet, TrackletPoint

FPS = 25.0
PS = 23.926717  # arcsec/px


def _run(
    flux_e: float,
    vx: float,
    vy: float,
    *,
    seed: int,
    trail_s: float = 0.0,
    prior: VelocityPrior | None = None,
    n: int = 25,
) -> tuple[StackedPipelineResult, tuple[float, float], np.ndarray]:
    """One mover through the frame centre: (result, true centre, frame times)."""
    rng = np.random.default_rng(seed)
    t = (np.arange(n) - (n - 1) / 2.0) / FPS
    h, w = (int(max(100, abs(v) * (t[-1] - t[0]) + 60)) for v in (vy, vx))
    x0, y0 = w / 2.0 + rng.uniform(-3, 3), h / 2.0 + rng.uniform(-3, 3)
    wcs = WCSSolution(w / 2, h / 2, 135.0, 45.0, PS / 3600, 0, 0, PS / 3600, 0, 0)
    stars = [
        StarMatch(x, y, *pixels_to_radec(wcs, x, y))
        for x in (8, w / 2, w - 8)
        for y in (8, h - 8)
    ]
    frames = [
        (
            render_mover(
                (h, w), x0 + vx * ti, y0 + vy * ti, vx, vy, flux_e, trail_s, rng
            ),
            FrameContext(
                star_matches=stars,
                utc_mjd=60000.0 + (ti - t[0]) / 86400.0,
                frame_id=i,
                node_id="N",
            ),
        )
        for i, ti in enumerate(t)
    ]
    v_max = 1.2 * math.hypot(vx, vy)
    base = PipelineConfig.default()
    config = replace(
        base,
        stacking=replace(base.stacking, velocity_max_px_s=v_max),
        detection=replace(base.detection, mask_star_radius_px=0),
        astrometry=replace(base.astrometry, sip_distortion=False),
        rolling_shutter=replace(base.rolling_shutter, enabled=False),
    )
    return run_track_and_stack(frames, config, velocity_prior=prior), (x0, y0), t


@pytest.fixture(scope="module")
def faint() -> Tracklet:
    """Below 7 sigma on every frame."""
    (tracklet,) = _run(18.0, 17.3, 9.1, seed=3)[0].tracklets
    return tracklet


@pytest.fixture(scope="module")
def bright() -> Tracklet:
    """Above 7 sigma on every frame."""
    (tracklet,) = _run(400.0, 17.3, 9.1, seed=3)[0].tracklets
    return tracklet


def test_records_tell_predicted_from_measured(
    faint: Tracklet, bright: Tracklet
) -> None:
    assert [r["predicted"] for r in faint.to_records()] == [True] * 25
    assert [r["predicted"] for r in bright.to_records()] == [False] * 25


def test_tdm_says_how_many_points_are_predicted(
    faint: Tracklet, bright: Tracklet
) -> None:
    lines = format_tdm([faint], originator="X", participant_1="N").splitlines()
    start = lines.index("META_START")
    assert lines[start + 1] == "COMMENT VESIDA_PREDICTED_POINTS = 25"
    assert lines[start + 2].startswith("COMMENT Predicted points")
    text = format_tdm([bright], originator="X", participant_1="N")
    assert "predicted" not in text.lower()


def test_mixed_tracklet_counts_only_predicted_points() -> None:
    points = tuple(
        TrackletPoint(10.0 + i, 5.0, 60000.0 + i, 1.0, 1.0, predicted=i < 2)
        for i in range(5)
    )
    mixed = Tracklet(points, "STK-0001", "N", 0.0, 0.0, 0.0)
    assert [r["predicted"] for r in mixed.to_records()] == [True] * 2 + [False] * 3
    lines = format_tdm([mixed], originator="X", participant_1="N").splitlines()
    start = lines.index("META_START")
    assert lines[start + 1] == "COMMENT VESIDA_PREDICTED_POINTS = 2"
    # Comments come before the first keyword of the metadata section.
    assert lines[start + 3] == "TRACK_ID = STK-0001"


def test_sigma_of_predicted_points_grows_from_the_window_centre(
    faint: Tracklet, bright: Tracklet
) -> None:
    sigma = [p.sigma_ra_arcsec / PS for p in faint.points]
    assert min(sigma) == sigma[12]
    assert 0.29 < sigma[12] < 0.36
    assert 0.42 < sigma[0] < 0.60 and 0.42 < sigma[-1] < 0.60
    # Measured points keep the constant centroiding error.
    assert [p.sigma_ra_arcsec / PS for p in bright.points] == pytest.approx([0.3] * 25)


def test_prior_path_uses_the_map_snr_and_the_prior_step() -> None:
    prior = VelocityPrior(17.0, 9.0, half_width_px_s=12.0, step_px_s=6.0)
    result, _, t = _run(18.0, 17.3, 9.1, seed=3, prior=prior)
    (tracklet,) = result.tracklets
    (det,) = result.stacked_detections
    peak = float(result.stack_result.stacked[round(det.y), round(det.x)])
    stack = result.stack_result
    speed = math.hypot(stack.best_vx_px_s, stack.best_vy_px_s)
    t_span = float(t[-1] - t[0])
    expected = predicted_position_sigma_px(
        float(t[0]),
        t_rms_s=float(np.sqrt(np.mean(t**2))),
        t_span_s=t_span,
        stack_snr=peak,
        velocity_step_px_s=6.0,
        psf_sigma_px=PSF_SIGMA,
        trail_px=speed / FPS,
    )
    # The map's small pedestal is taken out in the pipeline, not here.
    assert tracklet.points[0].predicted
    assert tracklet.points[0].sigma_ra_arcsec / PS == pytest.approx(expected, rel=0.05)
    # 6 px/s is coarser than one PSF width over the window (2 px/s).
    assert expected > 0.85


def test_sigma_formula() -> None:
    def sigma(t_s: float, **kw: float) -> float:
        args = {
            "t_rms_s": 0.3, "t_span_s": 1.0, "stack_snr": 10.0,
            "velocity_step_px_s": 0.0, "psf_sigma_px": PSF_SIGMA, **kw,
        }
        return predicted_position_sigma_px(t_s, **args)

    centroid = math.sqrt(2.0) * PSF_SIGMA / 10.0
    assert sigma(0.0) == pytest.approx(math.sqrt(centroid**2 + 1.0 / 12.0))
    assert sigma(0.5) == pytest.approx(sigma(-0.5))
    assert sigma(0.5, stack_snr=7.0) > sigma(0.5)
    # A step finer than one PSF width over the window gains nothing.
    assert sigma(0.5, velocity_step_px_s=0.1) == sigma(0.5)
    assert sigma(0.5, velocity_step_px_s=4.0) > sigma(0.5)
    assert sigma(0.5, trail_px=6.0) ** 2 - sigma(0.5) ** 2 == pytest.approx(
        36.0 * (1.0 / 16.0 + 0.25) / 12.0
    )
    # One frame has no window.
    assert math.isfinite(sigma(0.0, t_rms_s=0.0, t_span_s=0.0))


@pytest.mark.parametrize(
    ("speed_px_s", "flux_e", "use_prior"),
    [(20.0, 10.0, False), (150.0, 14.0, True)],
)
def test_sigma_matches_the_scatter_at_the_window_ends(
    speed_px_s: float, flux_e: float, use_prior: bool
) -> None:
    """Faint movers with their trail in each exposure (0.8 and 6 px)."""
    step = 2.355 * PSF_SIGMA / (24 / FPS)
    errors: list[float] = []
    sigmas: list[float] = []
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        angle = math.radians(rng.uniform(20, 35))
        vx, vy = speed_px_s * math.cos(angle), speed_px_s * math.sin(angle)
        prior = VelocityPrior(
            vx + rng.uniform(-step, step) / 2.0,
            vy + rng.uniform(-step, step) / 2.0,
            half_width_px_s=2.0 * step,
            step_px_s=step,
        )
        result, (x0, y0), t = _run(
            flux_e,
            vx,
            vy,
            seed=seed,
            trail_s=1.0 / FPS,
            prior=prior if use_prior else None,
        )
        for frame in result.frame_detections:
            t_s = t[frame.frame_id]
            for d in frame.detections:
                if d.detection.predicted and abs(t_s) > 0.7 * t[-1]:
                    dx = d.detection.x - x0 - vx * t_s
                    dy = d.detection.y - y0 - vy * t_s
                    errors.append((dx * vx + dy * vy) / speed_px_s)
                    sigmas.append(d.sigma_ra_arcsec / PS)
    assert len(errors) > 100
    scatter = float(np.sqrt(np.mean(np.square(errors))))
    sigma = float(np.mean(sigmas))
    print(
        f"{speed_px_s:.0f} px/s: scatter along the track {scatter:.2f} px, "
        f"sigma {sigma:.2f} px, constant sigma 0.30 px"
    )
    assert scatter > 1.5 * 0.3  # the constant centroiding error is too small here
    assert 0.6 < scatter / sigma < 1.6
