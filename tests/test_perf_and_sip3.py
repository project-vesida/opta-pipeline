"""Core tests for source extraction, vectorized background, float32, and cubic SIP."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.ndimage import correlate as ndimage_correlate

from opta_pipeline.astrometry import (
    StarMatch,
    WCSSolution,
    fit_wcs_sip,
    pixels_to_radec,
    radec_to_pixels,
)
from opta_pipeline.calibrate import calibrate_frame, estimate_background
from opta_pipeline.detect import detect_sources
from opta_pipeline.likelihood import (
    _correlate_psf,
    gaussian_psf_kernel,
    make_psi_phi,
    streak_psf_kernel,
    temporal_median_subtract,
)


def test_detect_sources_fast_and_accurate() -> None:
    rng = np.random.default_rng(123)
    h, w = 1080, 1920
    frame = rng.normal(0.0, 2.0, (h, w)).astype(np.float32)

    expected = [(210.25, 140.5, 400.0), (1450.75, 820.25, 250.0), (960.0, 540.0, 600.0)]
    yy, xx = np.mgrid[:11, :11]
    for xc, yc, peak in expected:
        x0, y0 = int(round(xc)) - 5, int(round(yc)) - 5
        dx = (xx + x0) - xc
        dy = (yy + y0) - yc
        frame[y0 : y0 + 11, x0 : x0 + 11] += (
            peak * np.exp(-(dx * dx + dy * dy) / (2.0 * 1.1 * 1.1))
        ).astype(np.float32)

    t0 = time.perf_counter()
    dets = detect_sources(frame, noise_rms=2.0, snr_threshold=5.0, min_pixels=4)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5
    assert len(dets) == 3
    for xc, yc, _ in expected:
        nearest = min(dets, key=lambda d: math.hypot(d.x - xc, d.y - yc))
        assert math.hypot(nearest.x - xc, nearest.y - yc) < 0.25


def test_estimate_background_gradient_and_remainder_strips() -> None:
    # Non-multiple of box_size=64 to exercise trailing remainder strips
    h, w = 290, 410
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    true_bg = 120.0 + 0.15 * xx + 0.25 * yy
    rng = np.random.default_rng(7)
    frame = true_bg + rng.normal(0.0, 1.5, (h, w)).astype(np.float32)
    # Add a few bright outliers that should be clipped out
    frame[100:103, 150:153] += 5000.0
    frame[280:283, 395:398] += 5000.0

    bg, rms = estimate_background(frame, box_size=64, filter_size=3)
    assert bg.dtype == np.float32
    assert np.max(np.abs(bg - true_bg)) < 1.5
    assert rms == pytest.approx(1.5, abs=0.25)


def test_correlate_psf_and_float32_pipeline_maps() -> None:
    rng = np.random.default_rng(42)
    img = rng.normal(0.0, 1.0, (128, 128)).astype(np.float32)
    kern_round = gaussian_psf_kernel(0.85)
    kern_streak = streak_psf_kernel(0.85, length_px=6.0, angle_rad=0.6)

    ref_round = ndimage_correlate(
        img, kern_round.astype(np.float32), mode="constant", cval=0.0
    )
    sep_round = _correlate_psf(img, kern_round)
    np.testing.assert_allclose(sep_round, ref_round, atol=1e-5, rtol=1e-5)

    ref_streak = ndimage_correlate(
        img, kern_streak.astype(np.float32), mode="constant", cval=0.0
    )
    sep_streak = _correlate_psf(img, kern_streak)
    np.testing.assert_allclose(sep_streak, ref_streak, atol=1e-5, rtol=1e-5)

    frames = [rng.normal(10.0, 2.0, (128, 128)).astype(np.float32) for _ in range(4)]
    sub, med = temporal_median_subtract(frames)
    assert med.dtype == np.float32
    assert all(s.dtype == np.float32 for s in sub)

    psi, phi = make_psi_phi(sub, 2.0, kern_round)
    assert all(p.dtype == np.float32 for p in psi)
    assert all(p.dtype == np.float32 for p in phi)


def test_fit_wcs_sip_2d_cubic_recovery_and_roundtrip() -> None:
    h, w = 1080, 1920
    cx, cy = w / 2.0, h / 2.0
    r_half = math.hypot(cx, cy)
    ps_deg = 24.0 / 3600.0
    true_wcs = WCSSolution(
        crpix1=cx,
        crpix2=cy,
        crval1=42.0,
        crval2=65.0,
        cd1_1=ps_deg,
        cd1_2=0.0,
        cd2_1=0.0,
        cd2_2=ps_deg,
        rms_arcsec=0.0,
        n_stars=0,
        sip_cx=cx,
        sip_cy=cy,
        sip_rhalf=r_half,
        sip_a=(0.0025, -0.0012, 0.0018, 0.006, 0.0005, 0.0055, -0.0004),
        sip_b=(-0.0015, 0.0020, -0.0022, -0.0003, 0.0058, 0.0004, 0.0062),
    )

    rng = np.random.default_rng(99)
    matches: list[StarMatch] = []
    for gx in np.linspace(60.0, w - 60.0, 7):
        for gy in np.linspace(60.0, h - 60.0, 6):
            ra, dec = pixels_to_radec(true_wcs, float(gx), float(gy))
            matches.append(
                StarMatch(x_px=float(gx), y_px=float(gy), ra_deg=ra, dec_deg=dec)
            )

    fitted = fit_wcs_sip(
        matches,
        (h, w),
        max_residual_arcsec=10.0,
        accuracy_budget_arcsec=10.0,
        allow_2d_cubic=True,
    )
    assert len(fitted.sip_a) == 7
    assert len(fitted.sip_b) == 7
    assert not fitted.accuracy_flag
    assert fitted.rms_arcsec < 0.2

    for px, py in [(80.0, 90.0), (1850.0, 1020.0), (960.0, 540.0), (300.0, 950.0)]:
        ra, dec = pixels_to_radec(fitted, px, py)
        rx, ry = radec_to_pixels(fitted, ra, dec)
        assert math.hypot(rx - px, ry - py) < 1e-6

    # Ensure pure linear fields are not overfitted with 2-D cubic terms
    lin_true = WCSSolution(
        crpix1=cx,
        crpix2=cy,
        crval1=180.0,
        crval2=45.0,
        cd1_1=ps_deg,
        cd1_2=0.0,
        cd2_1=0.0,
        cd2_2=ps_deg,
        rms_arcsec=0.0,
        n_stars=0,
    )
    lin_matches: list[StarMatch] = []
    for gx in np.linspace(60.0, w - 60.0, 7):
        for gy in np.linspace(60.0, h - 60.0, 6):
            ra, dec = pixels_to_radec(lin_true, float(gx), float(gy))
            lin_matches.append(
                StarMatch(
                    x_px=float(gx + rng.normal(0.0, 0.02)),
                    y_px=float(gy + rng.normal(0.0, 0.02)),
                    ra_deg=ra,
                    dec_deg=dec,
                )
            )
    lin_fit = fit_wcs_sip(
        lin_matches, (h, w), max_residual_arcsec=10.0, allow_2d_cubic=True
    )
    assert lin_fit.sip_a == ()
    assert lin_fit.sip_b == ()


@pytest.mark.parametrize("shape", [(1080, 1920), (2160, 3840)])
def test_estimate_background_4k_diagonal_gradient_exact(shape: tuple[int, int]) -> None:
    h, w = shape
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    grad = np.float32(0.5) * yy + np.float32(0.3) * xx
    bg, rms = estimate_background(grad, box_size=64, filter_size=3)
    assert bg.dtype == np.float32
    assert float(np.max(np.abs(grad - bg))) < 1e-3
    assert rms < 1e-3


def test_estimate_background_4k_noisy_with_stars_and_calibrate_frame() -> None:
    h, w = 2160, 3840
    rng = np.random.default_rng(2026)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    true_bg = np.float32(1000.0) + np.float32(0.05) * yy + np.float32(0.03) * xx
    frame = true_bg + rng.normal(0.0, 12.0, (h, w)).astype(np.float32)
    ys = rng.integers(10, h - 10, size=200)
    xs = rng.integers(10, w - 10, size=200)
    for sy, sx in zip(ys, xs, strict=True):
        frame[sy - 3 : sy + 4, sx - 3 : sx + 4] += 5000.0

    bg, rms = estimate_background(frame, box_size=64, filter_size=3)
    assert rms == pytest.approx(12.0, rel=0.05)
    assert float(np.max(np.abs(bg - true_bg))) < 5.0

    cal = calibrate_frame(frame, background_box_size=64, background_filter_size=3)
    np.testing.assert_allclose(cal.data, frame - cal.background, atol=1e-4, rtol=1e-6)
    assert cal.background_rms == pytest.approx(rms, rel=1e-5)
