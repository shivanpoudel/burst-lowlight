"""A small U-Net that merges a noisy, shifted burst into one clean frame."""
import torch
import torch.nn as nn


def block(c_in, c_out):
    """Two 3x3 convolutions. Each output pixel depends only on nearby input pixels."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(),
    )


class BurstNet(nn.Module):
    def __init__(self, K=4, width=32):
        super().__init__()
        w = width
        self.K = K
        self.enc1 = block(3 * K + 3, w)     # K color frames + a 3-channel noise map
        self.enc2 = block(w, 2 * w)
        self.enc3 = block(2 * w, 4 * w)
        self.mid = block(4 * w, 4 * w)
        self.down = nn.MaxPool2d(2)         # halves height and width
        self.up = nn.Upsample(scale_factor=2, mode="nearest")   # doubles them
        self.dec3 = block(8 * w, 2 * w)
        self.dec2 = block(4 * w, w)
        self.dec1 = block(2 * w, w)
        self.out = nn.Conv2d(w, 3, 1)
        nn.init.zeros_(self.out.weight)     # the correction starts at exactly zero
        nn.init.zeros_(self.out.bias)

    def prepare_input(self, burst, noise):
        """Stack all frames as channels and append the expected noise at each pixel."""
        B, K, C, H, W = burst.shape
        g, sigma_r = noise[:, 0].view(B, 1, 1, 1), noise[:, 1].view(B, 1, 1, 1)
        std = torch.sqrt(g * burst[:, 0].clamp(min=0) + sigma_r**2)
        return torch.cat([burst.reshape(B, K * C, H, W), std], dim=1)

    def forward(self, burst, noise):
        """burst: (B, K, 3, H, W), noise: (B, 2). Return the clean image, (B, 3, H, W).

        Going down:  e1 = enc1(x), e2 = enc2(down(e1)), and so on to mid.
        Going up:    each dec block takes the upsampled features from below
                     concatenated (dim=1) with the encoder output of the same size.
        At the end:  self.out gives a CORRECTION. Add it to the reference frame,
                     burst[:, 0], instead of returning it directly.
        """
        x = self.prepare_input(burst, noise)
        e1 = self.enc1(x)                     # full size,    w channels
        e2 = self.enc2(self.down(e1))         # half size,    2w
        e3 = self.enc3(self.down(e2))         # quarter size, 4w
        m = self.mid(self.down(e3))           # eighth size,  4w

        d3 = self.dec3(torch.cat([self.up(m), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return burst[:, 0] + self.out(d1)
