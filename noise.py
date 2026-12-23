"""Sensor noise model. All images are LINEAR light, float64, scaled to [0, 1].

y = g * Poisson(x / g) + Normal(0, sigma_r^2)

g        signal produced by one photoelectron, in image units
sigma_r  read-noise standard deviation, in image units
"""
import numpy as np


def srgb_to_linear(s):
    """Undo the sRGB gamma curve. Input and output are in [0, 1]."""
    s = np.asarray(s, dtype=np.float64)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def psnr(estimate, reference):
    """Peak signal-to-noise ratio in dB, for a peak value of 1."""
    return -10 * np.log10(np.mean((estimate - reference) ** 2))


def add_noise(x, g, sigma_r, rng):
    """Return one noisy exposure of the clean image x (same shape as x)."""
    photons = rng.poisson(x / g)                     # shot noise: a whole-number count
    read = rng.normal(0.0, sigma_r, size=x.shape)    # electronics noise, any light level
    return g * photons + read    # not clipped: clipping would brighten dark pixels


def make_burst(x, K, g, sigma_r, rng):
    """Return K independent noisy exposures of x, shape (K, *x.shape)."""
    return np.stack([add_noise(x, g, sigma_r, rng) for _ in range(K)])


def average(burst):
    """Merge a burst by naive averaging over frames."""
    return burst.mean(axis=0)
