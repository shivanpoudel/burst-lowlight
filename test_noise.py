"""Run with: python -m pytest test_noise.py -v"""
import numpy as np

from noise import add_noise, average, make_burst, psnr

G = 0.01
SIGMA_R = 0.02


def test_shapes():
    rng = np.random.default_rng(0)
    x = np.full((8, 9), 0.3)
    assert add_noise(x, G, SIGMA_R, rng).shape == (8, 9)
    assert make_burst(x, 5, G, SIGMA_R, rng).shape == (5, 8, 9)
    assert average(make_burst(x, 5, G, SIGMA_R, rng)).shape == (8, 9)


def test_unbiased_even_when_dark():
    """The mean must equal x, including where x is close to zero."""
    rng = np.random.default_rng(1)
    for level in (0.0, 0.002, 0.05, 0.5):
        y = add_noise(np.full((1000, 1000), level), G, SIGMA_R, rng)
        assert abs(y.mean() - level) < 5 * y.std() / 1000


def test_photon_transfer_curve():
    """Var(y) against x is a line: slope g, intercept sigma_r^2."""
    rng = np.random.default_rng(2)
    levels = np.linspace(0, 0.5, 11)
    variances = [add_noise(np.full((1000, 1000), v), G, SIGMA_R, rng).var()
                 for v in levels]
    slope, intercept = np.polyfit(levels, variances, 1)
    assert abs(slope / G - 1) < 0.02
    assert abs(intercept / SIGMA_R**2 - 1) < 0.05


def test_averaging_gain():
    """Averaging K static frames gains 10 log10(K) dB over one frame."""
    rng = np.random.default_rng(3)
    x = np.tile(np.linspace(0, 0.5, 512), (512, 1))
    burst = make_burst(x, 16, G, SIGMA_R, rng)
    base = psnr(burst[0], x)
    for K in (2, 4, 8, 16):
        gain = psnr(average(burst[:K]), x) - base
        assert abs(gain - 10 * np.log10(K)) < 0.1
