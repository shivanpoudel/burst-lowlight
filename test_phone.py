"""Run with: python -m pytest test_phone.py -v"""
import numpy as np

from noise import add_noise
from phone import bin_bayer, global_shift, measure_noise, window
from test_align import scene


def test_bayer_cells_become_rgb():
    mosaic = np.tile([[1.0, 2.0], [4.0, 5.0]], (3, 4))
    rgb = bin_bayer(mosaic, np.array([[0, 1], [1, 2]]))
    assert rgb.shape == (3, 4, 3)
    assert np.allclose(rgb, [1, 3, 5])      # the two greens, 2 and 4, are averaged


def test_finds_large_shifts():
    x = np.kron(scene(80), np.ones((8, 8, 1)))      # features about 8 pixels wide
    rng = np.random.default_rng(0)
    view = lambda r, c: add_noise(x[100 + r:540 + r, 100 + c:540 + c], 0.03, 0.03, rng)
    for shift in ((0, 0), (37, -52), (-90, 11)):
        assert tuple(global_shift(view(0, 0), view(*shift))) == shift


def test_measures_noise_level():
    rng = np.random.default_rng(1)
    x = np.tile(np.linspace(0, 0.7, 512)[:, None], (512, 1, 3))
    a, b = (add_noise(x, 0.01, 0.02, rng) for _ in range(2))
    g, sigma_r = measure_noise(a, b)
    assert abs(g / 0.01 - 1) < 0.1 and abs(sigma_r / 0.02 - 1) < 0.1


def test_window_repeats_the_border():
    x = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(window(x, -1, 0, 2, 4), x[[0, 0]])
