"""Turn clean crops into (noisy burst, noise level, clean target) training examples.

Darkness is not a separate setting. If a scene is `a` times darker and you multiply
the pixels by `a` to brighten them, g and sigma_r are multiplied by `a` too. So a
darker night is simply a larger g and a larger sigma_r on a normalized image.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from align import align_burst
from noise import add_noise, srgb_to_linear

STORED = 160
CROP = 128
MARGIN = (STORED - CROP) // 2
G_RANGE = (1e-3, 1e-1)         # 1000 down to 10 photoelectrons at white
SIGMA_RANGE = (1e-3, 5e-2)


def log_uniform(rng, low, high):
    """Every factor of ten between low and high is equally likely."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


class BurstDataset(Dataset):
    def __init__(self, path, K=4, max_shift=6, fixed=False, limit=None,
                 align=True):
        assert max_shift <= MARGIN
        self.path, self.K, self.max_shift, self.fixed = path, K, max_shift, fixed
        self.align = align
        size = np.memmap(path, np.uint8, "r").size // (STORED * STORED * 3)
        self.n = min(size, limit or size)
        # When limited, spread the picks over the whole file.
        self.index = np.linspace(0, size - 1, self.n).astype(int)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # fixed=True repeats the same noise every time, so validation scores compare.
        seed = i if self.fixed else int(torch.randint(2**62, (1,)))
        rng = np.random.default_rng(seed)

        shape = (STORED, STORED, 3)
        offset = int(self.index[i]) * int(np.prod(shape))
        clean = np.array(np.memmap(self.path, np.uint8, "r", offset, shape))
        if not self.fixed and rng.random() < 0.5:
            clean = clean[:, ::-1]
        clean = srgb_to_linear(clean / 255.0)

        g = log_uniform(rng, *G_RANGE)
        sigma_r = log_uniform(rng, *SIGMA_RANGE)

        # Hand shake: each frame is the same scene cropped at a shifted position.
        # Frame 0 is the reference and does not move.
        shifts = rng.integers(-self.max_shift, self.max_shift + 1, (self.K, 2))
        shifts[0] = 0
        frames = []
        for dr, dc in shifts:
            r, c = MARGIN + dr, MARGIN + dc
            frames.append(add_noise(clean[r:r + CROP, c:c + CROP], g, sigma_r, rng))
        target = clean[MARGIN:MARGIN + CROP, MARGIN:MARGIN + CROP]

        burst = np.stack(frames)                              # K, H, W, 3
        if self.align:
            burst = align_burst(burst, self.max_shift)
        burst = burst.transpose(0, 3, 1, 2).copy()            # K, 3, H, W
        target = target.transpose(2, 0, 1).copy()             # 3, H, W
        return (torch.tensor(burst, dtype=torch.float32),
                torch.tensor([g, sigma_r], dtype=torch.float32),
                torch.tensor(target, dtype=torch.float32))
