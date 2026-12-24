"""Line up the frames of a burst before merging them.

Hand shake moves the whole picture by (dr, dc) pixels between frames:
    frame[i, j] shows the same point of the scene as reference[i + dr, j + dc]
"""
import numpy as np


def estimate_shift(reference, frame, max_shift=6):
    """Return the whole-pixel shift (dr, dc) of `frame` relative to `reference`.

    Both images are (H, W, 3), linear light, and noisy.

    Try every dr and dc from -max_shift to max_shift. For each pair, compare the
    pixels that should show the same scene point, using the mean squared difference.
    The pair with the smallest difference wins.
    """
    ref, img = reference.mean(-1), frame.mean(-1)    # grayscale, which also cuts noise
    H, W = ref.shape
    m = max_shift
    middle = ref[m:H - m, m:W - m]      # stays inside the frame for every shift

    best_error, best_shift = np.inf, (0, 0)
    for dr in range(-m, m + 1):
        for dc in range(-m, m + 1):
            # reference row r appears in the frame at row r - dr
            window = img[m - dr:H - m - dr, m - dc:W - m - dc]
            error = ((middle - window) ** 2).mean()
            if error < best_error:
                best_error, best_shift = error, (dr, dc)
    return best_shift


def shift_back(reference, frame, dr, dc):
    """Undo a shift. Edge pixels that `frame` never saw are filled from `reference`."""
    H, W = reference.shape[:2]
    out = reference.copy()
    out[max(dr, 0):H + min(dr, 0), max(dc, 0):W + min(dc, 0)] = \
        frame[max(-dr, 0):H + min(-dr, 0), max(-dc, 0):W + min(-dc, 0)]
    return out


def align_burst(burst, max_shift=6):
    """Align every frame of a (K, H, W, 3) burst to frame 0."""
    reference = burst[0]
    aligned = [reference]
    for frame in burst[1:]:
        dr, dc = estimate_shift(reference, frame, max_shift)
        aligned.append(shift_back(reference, frame, dr, dc))
    return np.stack(aligned)
