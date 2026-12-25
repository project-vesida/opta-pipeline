"""A moving point source rendered with numpy alone, so the core job can use it."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

PSF_SIGMA_PX = 0.849  # stacking.psf_sigma_px in pipeline_defaults.yaml


def render_mover(
    shape: tuple[int, int],
    x: float,
    y: float,
    vx: float,
    vy: float,
    flux_e: float,
    trail_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pixel-integrated Gaussian with its trail; 1 e- sky, 1 e- read noise."""
    h, w = shape
    width = math.sqrt(2.0) * PSF_SIGMA_PX
    n = max(1, math.ceil(2.0 * math.hypot(vx, vy) * trail_s))
    image = np.zeros(shape)
    for q in ((np.arange(n) + 0.5) / n - 0.5) * trail_s:
        cum_x = erf((np.arange(w + 1) - 0.5 - x - vx * q) / width)
        cum_y = erf((np.arange(h + 1) - 0.5 - y - vy * q) / width)
        image += np.outer(np.diff(cum_y), np.diff(cum_x)) / 4.0 / n
    return rng.poisson(flux_e * image + 1.0) + rng.normal(0.0, 1.0, shape)
