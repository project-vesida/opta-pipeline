#!/usr/bin/env python3
"""Time and accuracy per frame of a fixed mount: blind solve against PointingTracker.

Renders frames of a simulated sky one second apart, solves each of them blind and
through one tracker, and prints the time per step and the largest error on a grid
that reaches the corners of the frame.  Run it on the machine in question; the
numbers are only valid there.

Needs the synth extra:  pip install 'opta-pipeline[synth]'

    python examples/bench_fixed_mount.py                      # 400x300, 85 mm lens
    python examples/bench_fixed_mount.py --size 3840x2160     # 25 mm lens
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
import sys
import time
from dataclasses import replace

import numpy as np

try:
    from opta_model.hardware_catalog import build_node_from_profile
except ImportError:
    sys.exit("this example needs opta-model: pip install 'opta-pipeline[synth]'")

import opta_pipeline.pipeline as pipeline
from opta_pipeline.astrometry import WCSSolution, pixels_to_radec, radec_to_pixels
from opta_pipeline.calibrate import calibrate_frame
from opta_pipeline.catalog import GaiaDR3Catalog
from opta_pipeline.config import PipelineConfig
from opta_pipeline.detect import detect_sources
from opta_pipeline.match import PointingHint
from opta_pipeline.mount import PointingTracker, propagate_wcs
from opta_pipeline.synth import StarSpec, generate_frame
from opta_pipeline.synth.distortion import DistortionModel

MJD0 = 60000.0
SKY_MAG_ARCSEC2 = 21.0


def simulated_sky(faintest: float) -> GaiaDR3Catalog:
    """Uniform sky with 120,000 stars to magnitude 9, 10^0.46 more per magnitude."""
    n = int(120_000 * 10 ** (0.46 * (faintest - 9.0)))
    rng = np.random.default_rng(5)
    return GaiaDR3Catalog(
        rng.uniform(0.0, 360.0, n),
        np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))),
        faintest + np.log10(rng.uniform(1e-9, 1.0, n)) / 0.46,
    )


def largest_error_arcsec(
    solved: WCSSolution, truth: WCSSolution, lens: DistortionModel
) -> float:
    """Largest sky error over a 9x7 grid of the frame, corners included."""
    w, h = 2.0 * truth.crpix1, 2.0 * truth.crpix2
    worst = 0.0
    for x in np.linspace(0.0, w, 9):
        for y in np.linspace(0.0, h, 7):
            ra, dec = pixels_to_radec(truth, x, y)
            got_ra, got_dec = pixels_to_radec(
                solved, *lens.apply(x, y, (int(h), int(w)))
            )
            d_ra = (got_ra - ra + 180.0) % 360.0 - 180.0
            off = math.hypot(d_ra * math.cos(math.radians(dec)), got_dec - dec)
            worst = max(worst, off * 3600.0)
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="400x300", help="frame size, WxH")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument(
        "--barrel", type=float, default=0.0, help="distortion at the corner, e.g. -0.03"
    )
    parser.add_argument("--ra", type=float, default=135.0, help="pointing, degrees")
    args = parser.parse_args()
    logging.disable(logging.WARNING)  # accuracy warnings of single frames
    w, h = (int(v) for v in args.size.split("x"))
    shape = (h, w)
    wide = w > 400
    node = build_node_from_profile("selected_v3_roi" if wide else "pipeline_toy")
    sensor = replace(node.sensor, resolution_h=w, resolution_v=h)
    scale = node.pixel_scale_arcsec
    # Rendered stars go below the detection limit of either lens; the catalog
    # given to the solver ends about there.
    drawn_mag, hint_mag = (10.0, 9.5) if wide else (12.5, 12.0)
    sky = simulated_sky(drawn_mag)
    lens = DistortionModel(k1=args.barrel, center=(w / 2.0, h / 2.0))
    half_diagonal_deg = scale * math.hypot(w, h) / 2.0 / 3600.0
    radius = 1.05 * half_diagonal_deg + 0.2

    cd = scale / 3600.0
    roll = math.radians(11.0)
    c, s = cd * math.cos(roll), cd * math.sin(roll)
    start = WCSSolution(w / 2.0, h / 2.0, args.ra, 45.0, c, -s, s, c, 0.0, 0)
    config = PipelineConfig.default()
    tracker = PointingTracker()
    times: dict[str, list[float]] = {}
    errors: dict[str, list[float]] = {"blind": [], "tracker": []}
    stars_used: dict[str, list[int]] = {"blind": [], "tracker": []}
    detected = []

    for i in range(args.frames):
        mjd = MJD0 + i / 86400.0
        truth = propagate_wcs(start, MJD0, mjd)
        drawn = []
        for star in sky.cone_search(truth.crval1, truth.crval2, radius, drawn_mag):
            x, y = lens.apply(
                *radec_to_pixels(truth, star.ra_deg, star.dec_deg), shape
            )
            if 0.0 <= x < w and 0.0 <= y < h:
                drawn.append(StarSpec(magnitude=star.magnitude, x=x, y=y))
        raw = generate_frame(
            sensor=sensor,
            optics=node.optics,
            sky_mag_arcsec2=SKY_MAG_ARCSEC2,
            satellites=[],
            stars=drawn,
            rng=np.random.default_rng(i),
        ).data

        marks = [time.perf_counter()]
        cal = calibrate_frame(
            raw,
            subtract_background=True,
            background_box_size=config.calibration.background_box_size,
            background_filter_size=config.calibration.background_filter_size,
        )
        marks.append(time.perf_counter())
        found = detect_sources(
            cal.data,
            noise_rms=max(cal.background_rms, 1.0),
            snr_threshold=config.detection.snr_threshold,
            min_pixels=config.detection.min_streak_pixels,
            max_pixels=config.detection.max_streak_pixels,
            elongation_threshold=config.detection.elongation_threshold,
        )
        marks.append(time.perf_counter())
        ctx = pipeline.FrameContext(
            utc_mjd=mjd,
            frame_id=i,
            node_id="BENCH",
            pointing=PointingHint(
                truth.crval1 + 0.05,
                truth.crval2 - 0.03,
                scale * 1.01,
                radius + 0.5,
                hint_mag,
            ),
        )
        blind, _ = pipeline._solve_frame_wcs(found, ctx, config, shape, sky)
        marks.append(time.perf_counter())
        tracked, _ = pipeline._solve_frame_wcs(found, ctx, config, shape, sky, tracker)
        marks.append(time.perf_counter())

        steps = ["calibrate", "detect", "solve blind"]
        steps.append("first lock" if i == 0 else "solve with tracker")
        for step, begin, end in zip(steps, marks, marks[1:]):
            times.setdefault(step, []).append(1e3 * (end - begin))
        for name, wcs in (("blind", blind), ("tracker", tracked)):
            if wcs is not None:
                errors[name].append(largest_error_arcsec(wcs, truth, lens))
                stars_used[name].append(wcs.n_stars)
        detected.append(len(found))

    print(
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
        f" | {w}x{h}, barrel {args.barrel:+.3f}, {args.frames} frames, "
        f"{np.median(detected):.0f} detections"
    )
    for step, ms in times.items():
        print(f"  {step:20s} median {np.median(ms):7.1f} ms per frame")
    for name, err in errors.items():
        if err:
            print(
                f"  {name:20s} {len(err)}/{args.frames} solved, "
                f"{np.median(stars_used[name]):.0f} stars, largest error "
                f"median {np.median(err):.2f} worst {max(err):.2f} arcsec"
            )


if __name__ == "__main__":
    main()
