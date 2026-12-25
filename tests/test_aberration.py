"""Annual aberration of the plate stars: the correction, and what the output says.

Reference numbers: Skyfield 1.54 with the JPL ephemeris DE421, not run here:

    earth.at(t).observe(Star(ra_hours=ra / 15, dec_degrees=dec))
         .apparent(deflectors=()).radec()
    earth.at(t).velocity.km_per_s
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from scene_fixtures import render_mover

from opta_pipeline.astrometry import (
    StarMatch,
    WCSSolution,
    correct_annual_aberration,
    pixels_to_radec,
)
from opta_pipeline.config import PipelineConfig
from opta_pipeline.pipeline import (
    FrameContext,
    PipelineStream,
    run_pipeline,
    run_track_and_stack,
    run_windowed_track_and_stack,
)
from opta_pipeline.tdm import format_tdm
from opta_pipeline.tracklet import (
    FrameDetections,
    Tracklet,
    TrackletPoint,
    link_detections,
)

Frames = list[tuple[np.ndarray, FrameContext]]

# Catalog place, UTC as MJD, apparent place seen from the centre of the Earth.
SKYFIELD = [
    # The three fields of issue #7.
    (100.0, 60.0, 61378.916666666664, 100.010324740, 59.998175445),  # 19.71 arcsec
    (190.0, 30.0, 61378.125, 189.997041841, 29.998050207),  # 11.59 arcsec
    (280.0, 40.0, 61577.958333333336, 280.007194134, 39.999353238),  # 19.98 arcsec
    # RA wrap, pole, and the largest shift of the set.
    (0.001, -5.0, 61306.0, 0.006222950, -4.997758140),  # 20.40 arcsec
    (45.0, -89.9, 61119.5, 42.849676370, -89.903741326),  # 19.08 arcsec
    (266.4, -29.0, 61392.0, 266.393392155, -28.999863365),  # 20.81 arcsec
]
ARCSEC = math.degrees(1.0) * 3600.0


def _unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array(
        [math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)]
    )


@pytest.mark.parametrize("row", SKYFIELD)
def test_correction_agrees_with_skyfield(row: tuple[float, ...]) -> None:
    ra, dec, mjd, ra_ref, dec_ref = row
    got = _unit(*correct_annual_aberration(ra, dec, mjd))
    assert np.linalg.norm(got - _unit(ra_ref, dec_ref)) * ARCSEC < 0.005
    # The wrong sign would be off by twice the shift.
    assert np.linalg.norm(_unit(ra, dec) - _unit(ra_ref, dec_ref)) * ARCSEC > 11.0


# ---------------------------------------------------------------------------
# All paths through the pipeline.  Stars land where aberration puts them: plain
# vector addition with Skyfield's velocity, no code shared with the pipeline.
# ---------------------------------------------------------------------------

MJD0 = 61378.916666666664
VELOCITY_C = np.array([-28.87228891, 8.17932854, 3.54605754]) / 299792.458
W, H, N, FPS, VX = 160, 120, 24, 25.0, 20.0
PS = 23.926717  # arcsec/px
#: Pixel -> true direction in GCRS axes.
TRUE = WCSSolution(W / 2, H / 2, 100.0, 60.0, PS / 3600, 0, 0, PS / 3600, 0, 0)


def _truth_x(utc_mjd: float) -> float:
    return W / 2 + VX * ((utc_mjd - MJD0) * 86400.0 - (N - 1) / 2 / FPS)


@pytest.fixture(scope="module")
def frames() -> Frames:
    stars = []
    for x in np.linspace(12, W - 12, 5):
        for y in np.linspace(12, H - 12, 4):
            catalog = _unit(*pixels_to_radec(TRUE, x, y)) - VELOCITY_C
            catalog /= np.linalg.norm(catalog)
            ra = math.degrees(math.atan2(catalog[1], catalog[0])) % 360.0
            stars.append(StarMatch(x, y, ra, math.degrees(math.asin(catalog[2]))))
    rng = np.random.default_rng(7)
    out = []
    for i in range(N):
        mjd = MJD0 + i / FPS / 86400.0
        image = render_mover(
            (H, W), _truth_x(mjd), H / 2, VX, 0.0, 5000.0, 1.0 / FPS, rng
        )
        ctx = FrameContext(star_matches=stars, utc_mjd=mjd, frame_id=i, node_id="N")
        out.append((image, ctx))
    return out


def _config(corrected: bool) -> PipelineConfig:
    base = PipelineConfig.default()
    return replace(
        base,
        astrometry=replace(base.astrometry, annual_aberration_correction=corrected),
        rolling_shutter=replace(base.rolling_shutter, enabled=False),
        # The mover is the only source in the image; take it whatever its shape.
        detection=replace(
            base.detection,
            min_streak_pixels=3,
            elongation_threshold=0.9,
            mask_star_radius_px=0,
        ),
        stacking=replace(
            base.stacking, velocity_max_px_s=40.0, window_duration_s=0.5
        ),
    )


def _per_frame(frames: Frames, config: PipelineConfig) -> list[Tracklet]:
    return run_pipeline(
        frames, replace(config, stacking=replace(config.stacking, enabled=False))
    )


def _stack(frames: Frames, config: PipelineConfig) -> list[Tracklet]:
    return list(run_track_and_stack(frames, config).tracklets)


def _windowed(frames: Frames, config: PipelineConfig) -> list[Tracklet]:
    return list(run_windowed_track_and_stack(frames, config).tracklets)


def _stream(frames: Frames, config: PipelineConfig) -> list[Tracklet]:
    stream = PipelineStream(config)
    for image, ctx in frames:
        stream.push(image, ctx)
    return stream.flush()


@pytest.mark.parametrize("path", [_per_frame, _stack, _windowed, _stream])
def test_every_path_corrects_and_says_so(
    frames: Frames, path: Callable[[Frames, PipelineConfig], list[Tracklet]]
) -> None:
    offsets = {}
    for corrected in (False, True):
        tracklets = path(frames, _config(corrected))
        assert tracklets
        kind = "TOPOCENTRIC_ASTROMETRIC" if corrected else "STAR_RELATIVE"
        for t in tracklets:
            assert {r["angle_kind"] for r in t.to_records()} == {kind}
        text = format_tdm(tracklets, originator="X", participant_1="N")
        assert text.count(f"COMMENT VESIDA_ANGLE_KIND = {kind}\n") == len(tracklets)
        longest = max(tracklets, key=lambda t: len(t.points))
        offsets[corrected] = ARCSEC * np.mean(
            [
                _unit(p.ra_deg, p.dec_deg)
                - _unit(*pixels_to_radec(TRUE, _truth_x(p.utc_mjd), H / 2))
                for p in longest.points
            ],
            axis=0,
        )
    size = {k: float(np.linalg.norm(v)) for k, v in offsets.items()}
    print(f"{path.__name__}: {size[False]:.2f} arcsec, corrected {size[True]:.2f}")
    assert size[True] < 0.5
    # As exported by default: 19.7 arcsec, against the velocity of the Earth.
    assert size[False] == pytest.approx(19.71, abs=0.5)
    assert offsets[False] @ VELOCITY_C < 0.0


# ---------------------------------------------------------------------------
# What the output says
# ---------------------------------------------------------------------------


def _tracklet(angle_kind: str | None) -> Tracklet:
    points = tuple(
        TrackletPoint(10.0 + i, 5.0, 60000.0 + i, 1.0, 1.0) for i in range(3)
    )
    return Tracklet(points, "TRK-0001", "N", 0.0, 0.0, 0.0, angle_kind=angle_kind)


def _metadata(angle_kind: str | None) -> list[str]:
    text = format_tdm([_tracklet(angle_kind)], originator="X", participant_1="N")
    lines = text.splitlines()
    return lines[lines.index("META_START") + 1 : lines.index("META_STOP")]


def test_tdm_of_corrected_positions() -> None:
    meta = _metadata("TOPOCENTRIC_ASTROMETRIC")
    assert meta[0] == "COMMENT VESIDA_ANGLE_KIND = TOPOCENTRIC_ASTROMETRIC"
    assert not meta[1].startswith("COMMENT")
    # Order of table 3-3 of CCSDS 503.0-B-2.
    assert meta[-3:] == [
        "REFERENCE_FRAME = EME2000",
        "CORRECTION_ABERRATION_YEARLY = 0.0056932",
        "CORRECTIONS_APPLIED = YES",
    ]


def test_tdm_of_uncorrected_positions_has_only_comments() -> None:
    meta = _metadata("STAR_RELATIVE")
    assert meta[0] == "COMMENT VESIDA_ANGLE_KIND = STAR_RELATIVE"
    assert meta[1].startswith("COMMENT Annual aberration is NOT corrected")
    assert meta[2:] == _metadata(None)
    assert not any("CORRECTION" in line for line in meta)


def test_not_stated_stays_not_stated() -> None:
    assert "angle_kind" not in _tracklet(None).to_records()[0]


@pytest.mark.parametrize("other", ["TOPOCENTRIC_ASTROMETRIC", None])
def test_linker_refuses_a_mix(other: str | None) -> None:
    frames = [
        FrameDetections((), 60000.0 + i, i, "N", angle_kind=kind)
        for i, kind in enumerate(("STAR_RELATIVE", other))
    ]
    with pytest.raises(ValueError, match=f"different angle_kind: .*{other}"):
        link_detections(frames)


def test_default_is_not_corrected() -> None:
    config = PipelineConfig.default()
    assert config.astrometry.annual_aberration_correction is False
