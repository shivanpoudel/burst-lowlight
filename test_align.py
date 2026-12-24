"""Run with: python -m pytest test_align.py -v"""
import numpy as np

from align import align_burst, estimate_shift, shift_back
from noise import add_noise, average, psnr

SHIFTS = [(0, 0), (3, -2), (-6, 6), (6, 5), (-1, -4)]


def scene(size=100):
    """Random blobs a few pixels wide, so the picture has structure to match."""
    x = np.random.default_rng(0).random((size, size, 3))
    for _ in range(3):
        x = (x + np.roll(x, 1, 0) + np.roll(x, 1, 1) + np.roll(x, (1, 1), (0, 1))) / 4
    return (x - x.min()) / (x.max() - x.min())


def view(x, dr, dc, margin=10):
    """What the camera sees after moving by (dr, dc)."""
    n = x.shape[0] - 2 * margin
    return x[margin + dr:margin + dr + n, margin + dc:margin + dc + n]


def test_finds_shift_without_noise():
    x = scene()
    for dr, dc in SHIFTS:
        assert tuple(estimate_shift(view(x, 0, 0), view(x, dr, dc))) == (dr, dc)


def test_finds_shift_with_heavy_noise():
    rng = np.random.default_rng(1)
    x = scene()
    for dr, dc in SHIFTS:
        a, b = (add_noise(view(x, *s), 0.05, 0.03, rng) for s in ((0, 0), (dr, dc)))
        assert tuple(estimate_shift(a, b)) == (dr, dc)


def test_shift_back_undoes_the_motion():
    x = scene()
    for dr, dc in SHIFTS:
        assert np.array_equal(shift_back(view(x, 0, 0), view(x, dr, dc), dr, dc),
                              view(x, 0, 0))


def test_averaging_works_after_alignment():
    """Four aligned frames should gain nearly 10 log10(4) = 6 dB over one."""
    rng = np.random.default_rng(2)
    x = scene()
    burst = np.stack([add_noise(view(x, *s), 0.02, 0.02, rng) for s in SHIFTS[:4]])
    clean = view(x, 0, 0)
    gain = psnr(average(align_burst(burst)), clean) - psnr(burst[0], clean)
    assert gain > 5
