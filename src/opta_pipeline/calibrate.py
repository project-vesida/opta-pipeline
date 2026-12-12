"""Calibration module for OpTA pipeline.

Applies standard CCD calibration steps to raw frames:
  1. Master dark creation (sigma-clipped median stack)
  2. Master flat creation (sigma-clipped median stack, normalised)
  3. Dark subtraction
  4. Flat-field correction
  5. Mesh-based background estimation and subtraction

All calibration steps are applied in electrons (or ADU at unity gain).

Usage
-----
    from opta_pipeline.calibrate import (
        make_master_dark,
        make_master_flat,
        calibrate_frame,
    )

    dark = make_master_dark(dark_frames)
    flat = make_master_flat(flat_frames)
    cal  = calibrate_frame(raw, master_dark=dark, master_flat=flat)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.stats import mad_std, sigma_clip
from scipy.ndimage import median_filter

__all__ = [
    "CalibratedFrame",
    "make_master_dark",
    "make_master_flat",
    "calibrate_frame",
    "estimate_background",
]

# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibratedFrame:
    """Output of calibrate_frame.

    Attributes
    ----------
    data : np.ndarray
        Calibrated science frame in electrons (float32).  Background has
        been subtracted if subtract_background=True was passed.
    background : np.ndarray
        Background model in electrons (float32, same shape as data).
        All zeros if background subtraction was not performed.
    background_rms : float
        Robust estimate of the per-pixel background noise (electrons).
        MAD-based (``astropy.stats.mad_std``) estimate of the
        background-subtracted residual.
    dark_subtracted : bool
    flat_corrected : bool
    background_subtracted : bool
    """

    data: np.ndarray = field(hash=False, compare=False)
    background: np.ndarray = field(hash=False, compare=False)
    background_rms: float
    dark_subtracted: bool
    flat_corrected: bool
    background_subtracted: bool


# ---------------------------------------------------------------------------
# Master frame creation
# ---------------------------------------------------------------------------


def _sigma_clip_median(
    stack: np.ndarray,
    sigma: float = 3.0,
    n_iter: int = 3,
) -> np.ndarray:
    """Compute a sigma-clipped median along axis 0 (the frame axis).

    Delegates to astropy.stats.sigma_clip so behaviour is consistent with
    astropy's implementation (WP-C1).  All-clipped pixels fall back to the
    unclipped median rather than NaN.

    Parameters
    ----------
    stack : np.ndarray
        Shape (n_frames, height, width).
    sigma : float
        Clipping threshold in units of the standard deviation.
    n_iter : int
        Maximum sigma-clipping iterations.

    Returns
    -------
    np.ndarray
        Master frame (height, width) float32.
    """
    arr = stack.astype(np.float32)
    clipped = sigma_clip(arr, sigma=sigma, maxiters=n_iter, axis=0)
    master = np.ma.median(clipped, axis=0)
    # Fall back to the unclipped median for fully-masked pixels.
    if np.ma.is_masked(master):
        fallback = np.nanmedian(arr, axis=0).astype(np.float32)
        fill_mask = np.ma.getmaskarray(master)
        result = np.where(fill_mask, fallback, np.ma.filled(master, 0.0))
    else:
        result = np.ma.filled(master, 0.0)
    return result.astype(np.float32)


def make_master_dark(
    dark_frames: list[np.ndarray],
    sigma: float = 3.0,
) -> np.ndarray:
    """Create a master dark frame from a list of raw dark exposures.

    Parameters
    ----------
    dark_frames : list[np.ndarray]
        Raw dark frames (same shape, exposure time, and gain).
        At least 3 frames required.
    sigma : float
        Sigma-clipping threshold.

    Returns
    -------
    np.ndarray
        Master dark frame (height, width) float32.

    Raises
    ------
    ValueError
        If fewer than 3 frames are provided.
    """
    if len(dark_frames) < 3:
        raise ValueError("At least 3 dark frames required for master dark")
    stack = np.stack([f.astype(np.float32) for f in dark_frames], axis=0)
    return _sigma_clip_median(stack, sigma=sigma)


def make_master_flat(
    flat_frames: list[np.ndarray],
    sigma: float = 3.0,
) -> np.ndarray:
    """Create a normalised master flat from a list of flat-field frames.

    The combined frame is normalised by its median so that pixels have
    values near 1.0 — the correction factor for each pixel.

    Parameters
    ----------
    flat_frames : list[np.ndarray]
        Raw flat-field frames (same shape).  At least 3 required.
    sigma : float
        Sigma-clipping threshold.

    Returns
    -------
    np.ndarray
        Normalised master flat (height, width) float32, median ≈ 1.0.
        Bad pixels (< 0.3 of median) are set to 1.0 (no correction).

    Raises
    ------
    ValueError
        If fewer than 3 frames are provided.
    """
    if len(flat_frames) < 3:
        raise ValueError("At least 3 flat frames required for master flat")
    stack = np.stack([f.astype(np.float32) for f in flat_frames], axis=0)
    combined = _sigma_clip_median(stack, sigma=sigma)
    med = float(np.median(combined))
    if med <= 0:
        raise ValueError("Master flat median is non-positive — check flat frames")
    normalised = combined / med
    # Protect against dead/hot pixels
    bad = (normalised < 0.3) | ~np.isfinite(normalised)
    normalised[bad] = 1.0
    return normalised


# ---------------------------------------------------------------------------
# Background estimation
# ---------------------------------------------------------------------------


def _box_edges(length: int, box_size: int) -> np.ndarray:
    """Ceil-partition ``[0, length)`` into boxes of *box_size* pixels.

    The trailing remainder (``length % box_size`` pixels) forms its own last
    box, so every pixel belongs to a sampled box — no strip of the frame is
    ever merely extrapolated.

    Returns the ``n_boxes + 1`` edge coordinates (last edge == *length*).
    """
    n_boxes = max(1, -(-length // box_size))  # ceil division
    edges = np.minimum(np.arange(n_boxes + 1) * box_size, length)
    return edges


def _interp_box_centres(
    bg_map: np.ndarray,
    centres: np.ndarray,
    length: int,
    axis: int,
) -> np.ndarray:
    """Linearly interpolate a mesh along *axis* from box centres to pixels.

    Box medians are statistics of the box *centre* — mapping them onto frame
    corners (as ``scipy.ndimage.zoom`` does) shifts the model by half a box.
    Between the outermost centres this is plain bilinear interpolation
    (SExtractor / photutils style); in the outer half-box margins the local
    gradient is extrapolated linearly, so a linear background (twilight
    gradient, smooth vignetting) is reproduced exactly out to the frame edge.
    """
    n = bg_map.shape[axis]
    pix = np.arange(length, dtype=np.float32)
    centres_f = np.asarray(centres, dtype=np.float32)
    if n == 1:
        idx0 = np.zeros(length, dtype=np.intp)
        idx1 = idx0
        t = np.zeros(length, dtype=np.float32)
    else:
        # Interval index such that centres[i0] <= p < centres[i1], clipped to
        # the outermost interval; t runs outside [0, 1] there (extrapolation).
        idx1 = np.clip(np.searchsorted(centres_f, pix), 1, n - 1)
        idx0 = idx1 - 1
        t = (pix - centres_f[idx0]) / (centres_f[idx1] - centres_f[idx0])
    lo = np.take(bg_map, idx0, axis=axis)
    hi = np.take(bg_map, idx1, axis=axis)
    shape = [1, 1]
    shape[axis] = length
    t = t.reshape(shape)
    return (lo + t * (hi - lo)).astype(np.float32, copy=False)


def _estimate_background_and_residual(
    frame: np.ndarray,
    box_size: int = 64,
    filter_size: int = 3,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute background model, MAD RMS, and residual ``frame - background``."""
    h, w = frame.shape
    f32 = frame.astype(np.float32, copy=False)
    edges_y = _box_edges(h, box_size)
    edges_x = _box_edges(w, box_size)
    n_boxes_y = len(edges_y) - 1
    n_boxes_x = len(edges_x) - 1

    bg_map = np.zeros((n_boxes_y, n_boxes_x), dtype=np.float32)

    fh = (h // box_size) * box_size
    fw = (w // box_size) * box_size
    ny_f = fh // box_size
    nx_f = fw // box_size
    if ny_f > 0 and nx_f > 0:
        if h * w >= 1_000_000 and box_size >= 32:
            # Mirror-symmetric subsampling about box center preserves linear gradients
            half = box_size // 2
            step = max(2, box_size // 16)
            left = np.arange(0, half, step, dtype=np.intp)
            right = (box_size - 1) - left[::-1]
            idx = (
                np.concatenate([left, np.array([half], dtype=np.intp), right])
                if (box_size % 2 == 1)
                else np.concatenate([left, right])
            )
            tiles = (
                f32[:fh, :fw]
                .reshape(ny_f, box_size, nx_f, box_size)[:, idx, :, :][:, :, :, idx]
                .transpose(0, 2, 1, 3)
                .reshape(ny_f, nx_f, -1)
            )
        else:
            tiles = (
                f32[:fh, :fw]
                .reshape(ny_f, box_size, nx_f, box_size)
                .transpose(0, 2, 1, 3)
                .reshape(ny_f, nx_f, box_size * box_size)
            )
        s = np.sort(tiles, axis=-1)
        m = s.shape[-1]
        med = (
            np.float32(0.5) * (s[..., m // 2 - 1] + s[..., m // 2])
            if (m % 2 == 0)
            else s[..., m // 2]
        )
        std = np.std(s, axis=-1)
        std = np.where(std < 1e-6, np.float32(1.0), std)
        lo_i = np.sum(s < (med - np.float32(3.0) * std)[..., None], axis=-1)
        hi_i = np.sum(s <= (med + np.float32(3.0) * std)[..., None], axis=-1)
        cnt = hi_i - lo_i
        r1 = np.clip(lo_i + np.maximum(cnt - 1, 0) // 2, 0, m - 1)
        r2 = np.clip(lo_i + np.maximum(cnt, 0) // 2, 0, m - 1)
        c_med = np.float32(0.5) * (
            np.take_along_axis(s, r1[..., None], axis=-1)[..., 0]
            + np.take_along_axis(s, r2[..., None], axis=-1)[..., 0]
        )
        bg_map[:ny_f, :nx_f] = np.where(cnt > 0, c_med, med).astype(
            np.float32, copy=False
        )

    for by in range(n_boxes_y):
        for bx in range(n_boxes_x):
            if by < ny_f and bx < nx_f:
                continue
            y0, y1 = edges_y[by], edges_y[by + 1]
            x0, x1 = edges_x[bx], edges_x[bx + 1]
            box = f32[y0:y1, x0:x1]
            # Sigma-clip: one pass
            med_b = float(np.median(box))
            std_b = float(np.std(box))
            if std_b < 1e-6:
                std_b = 1.0
            clipped_b = box[np.abs(box - med_b) < 3.0 * std_b]
            bg_map[by, bx] = (
                float(np.median(clipped_b)) if len(clipped_b) > 0 else med_b
            )

    if filter_size > 1:
        bg_map = median_filter(bg_map, size=(filter_size, 1), mode="nearest")
        bg_map = median_filter(bg_map, size=(1, filter_size), mode="nearest")

    centres_y = (edges_y[:-1] + edges_y[1:] - 1) / 2.0
    centres_x = (edges_x[:-1] + edges_x[1:] - 1) / 2.0

    bg0 = _interp_box_centres(bg_map, centres_y, h, axis=0)
    if n_boxes_x >= 2 and w == n_boxes_x * box_size and box_size % 2 == 0:
        half = box_size // 2
        background = np.empty((h, w), dtype=np.float32)
        lo = bg0[:, :-1]
        diff = bg0[:, 1:] - lo
        w_int = (np.arange(box_size, dtype=np.float32) + np.float32(0.5)) / np.float32(
            box_size
        )
        background[:, half : w - half] = (
            lo[:, :, None] + diff[:, :, None] * w_int[None, None, :]
        ).reshape(h, -1)
        w_left = (
            np.arange(half, dtype=np.float32) - np.float32(centres_x[0])
        ) / np.float32(box_size)
        background[:, :half] = lo[:, 0:1] + diff[:, 0:1] * w_left[None, :]
        w_right = (
            np.arange(w - half, w, dtype=np.float32) - np.float32(centres_x[-2])
        ) / np.float32(box_size)
        background[:, w - half :] = lo[:, -1:] + diff[:, -1:] * w_right[None, :]
    else:
        background = _interp_box_centres(bg0, centres_x, w, axis=1)
        background = background.astype(np.float32, copy=False)

    residual = f32 - background
    if h * w >= 1_000_000:
        sample = residual[::4, ::4]
        rmed = float(np.median(sample))
        background_rms = (
            float(np.median(np.abs(sample - np.float32(rmed)))) * 1.482602218505602
        )
    else:
        background_rms = float(mad_std(residual))

    return background, background_rms, residual


def estimate_background(
    frame: np.ndarray,
    box_size: int = 64,
    filter_size: int = 3,
) -> tuple[np.ndarray, float]:
    """Estimate a smooth 2-D background model from a science frame.

    Algorithm (SExtractor / photutils ``Background2D`` style):
      1. Ceil-partition the *full* frame into boxes of *box_size* pixels; the
         trailing ``h % box_size`` / ``w % box_size`` remainder strips form
         their own (smaller) last boxes, so every pixel is sampled.
      2. Compute the sigma-clipped median of each box (robust against
         sources).
      3. Median-filter the low-resolution map over *filter_size* boxes
         (separably, ``mode="nearest"``) to reject boxes contaminated by
         bright sources.  A separable median filter — unlike a mean filter —
         preserves linear gradients exactly, including at the map borders
         and corners.
      4. Interpolate box-centre values bilinearly onto pixel coordinates,
         extrapolating the local gradient linearly in the outer half-box
         margins.  (Corner-anchored ``zoom(order=1)`` would shift the whole
         model by half a box.)

    Parameters
    ----------
    frame : np.ndarray
        Input science frame (float).
    box_size : int
        Side length of each background estimation box in pixels.
    filter_size : int
        Width of the median smoothing filter in units of boxes.

    Returns
    -------
    background : np.ndarray
        Smooth background model, same shape as *frame*.
    background_rms : float
        MAD-based robust noise estimate of ``frame - background`` via
        ``astropy.stats.mad_std`` (consistency factor 1.4826 included).
        No sigma-clip bias correction is applied because no sigma clipping
        is involved: ``mad_std`` depends only on the central 50 % of the
        residual distribution and is unbiased on continuous Gaussian noise
        (measured +0.2 %, from the background model's fitted degrees of
        freedom).  Beware: on *integer-quantised* low-count data the MAD is
        biased by discreteness (measured −11 % at Poisson λ=25, +33 % at
        λ=5), which no clip-consistency factor fixes — see TODO.md
        (u* under-coverage item).
    """
    background, background_rms, _ = _estimate_background_and_residual(
        frame, box_size=box_size, filter_size=filter_size
    )
    return background, background_rms


# ---------------------------------------------------------------------------
# Full calibration pipeline
# ---------------------------------------------------------------------------


def calibrate_frame(
    raw: np.ndarray,
    master_dark: np.ndarray | None = None,
    master_flat: np.ndarray | None = None,
    subtract_background: bool = True,
    background_box_size: int = 64,
    background_filter_size: int = 3,
) -> CalibratedFrame:
    """Apply standard CCD calibration steps to a raw frame.

    Steps applied (each optional):
      1. Dark subtraction: ``science − dark``
      2. Flat correction: ``science / flat``
      3. Background estimation and subtraction (mesh-based)

    Parameters
    ----------
    raw : np.ndarray
        Raw science frame (integer or float ADU).
    master_dark : np.ndarray | None
        Master dark frame (same shape as raw).  If None, skipped.
    master_flat : np.ndarray | None
        Normalised master flat frame.  If None, skipped.
    subtract_background : bool
        Whether to estimate and subtract the residual background.  When False,
        ``background_rms`` is NaN (no noise estimate is produced).
    background_box_size : int
        Box size for background mesh estimation (pixels).
    background_filter_size : int
        Smoothing filter size in boxes.

    Returns
    -------
    CalibratedFrame
        Calibrated frame with metadata.
    """
    dark_sub = master_dark is not None
    flat_corr = master_flat is not None
    if dark_sub or flat_corr:
        cal = raw.astype(np.float32, copy=True)
        if master_dark is not None:
            cal -= master_dark.astype(np.float32, copy=False)
        if master_flat is not None:
            flat = master_flat.astype(np.float32, copy=False)
            nonzero = flat > 0.1
            cal[nonzero] /= flat[nonzero]
    else:
        cal = raw

    if subtract_background:
        background, bg_rms, cal = _estimate_background_and_residual(
            cal,
            background_box_size,
            background_filter_size,
        )
        bg_sub = True
    else:
        cal = cal.astype(np.float32, copy=(cal is raw))
        background = np.zeros_like(cal)
        bg_rms = float("nan")
        bg_sub = False

    return CalibratedFrame(
        data=cal,
        background=background,
        background_rms=float(bg_rms),
        dark_subtracted=dark_sub,
        flat_corrected=flat_corr,
        background_subtracted=bg_sub,
    )
