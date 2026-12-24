"""Merge one validation burst with the trained network and save a labeled comparison.

python demo.py
python demo.py --index 40 --out runs/demo_40.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data import BurstDataset
from model import BurstNet
from train import psnr_each, to_srgb


def brighten(x, strength=3.0):
    """Fixed stand-in for stage 2: lifts shadows about 4x and keeps white at 1."""
    x = x.clamp(0, 1)
    return (1 + strength) * x / (1 + strength * x)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="runs/stage1/last.pt")
    p.add_argument("--val", default="data/val.bin")
    p.add_argument("--index", type=int, default=0, help="which validation crop")
    p.add_argument("--out", default="runs/demo.png")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = BurstNet().to(device)
    saved = torch.load(args.checkpoint, map_location=device)
    net.load_state_dict(saved["net"])
    net.eval()

    # fixed=True gives the same simulated noise and motion for an index every time.
    burst, noise, target = BurstDataset(
        args.val, fixed=True, align=saved.get("align", False))[args.index]
    burst, noise, target = (t[None].to(device) for t in (burst, noise, target))
    with torch.no_grad():
        merged = net(burst, noise)
    images = {"one frame": burst[:, 0], "average": burst.mean(1),
              "network": merged, "clean": target}

    scale, gap, header = 3, 6, 24
    size = target.shape[-1] * scale
    sheet = Image.new("RGB", (len(images) * (size + gap) - gap, size + header), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (name, image) in enumerate(images.items()):
        # PSNR is measured in linear light, before brightening.
        label = name if name == "clean" else f"{name}  {psnr_each(image, target).item():.2f} dB"
        a = to_srgb(brighten(image))[0].cpu().permute(1, 2, 0).numpy()
        tile = Image.fromarray((a * 255).round().astype(np.uint8))
        sheet.paste(tile.resize((size, size), Image.Resampling.NEAREST),
                    (i * (size + gap), header))
        draw.text((i * (size + gap) + 4, 6), label, fill="black")
        print(label)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    g, sigma_r = noise[0].tolist()
    print(f"g = {g:.4f}, sigma_r = {sigma_r:.4f}, saved {args.out}")
