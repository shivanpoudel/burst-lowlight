"""Train stage 1, the burst merger.

Quick check:  python train.py --steps 300
Real run:     python train.py --steps 60000
Continue:     python train.py --steps 60000 --resume
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data import BurstDataset
from model import BurstNet


def cycle(loader):
    while True:
        yield from loader


def psnr_each(estimate, target):
    """One PSNR value per image, in dB. Higher is better."""
    return -10 * torch.log10(((estimate - target) ** 2).mean((1, 2, 3)))


def to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


@torch.no_grad()
def validate(net, loader, device, picture=None):
    """Score one frame, the naive average, and the network on photos never trained on."""
    net.eval()
    scores = {"frame": [], "average": [], "network": [], "copies": []}
    for i, (burst, noise, target) in enumerate(loader):
        burst, noise, target = burst.to(device), noise.to(device), target.to(device)
        results = {"frame": burst[:, 0], "average": burst.mean(1),
                   "network": net(burst, noise)}
        # If copies of frame 0 score as well as the real burst, the extra frames
        # are being ignored.
        copies = net(burst[:, :1].expand_as(burst), noise)
        scores["copies"].append(psnr_each(copies, target).cpu())
        for name, image in results.items():
            scores[name].append(psnr_each(image, target).cpu())
        if picture and i == 0:   # columns: one frame, average, network, clean
            rows = [torch.cat([im[j] for im in (*results.values(), target)], dim=2)
                    for j in range(min(6, len(target)))]
            sheet = to_srgb(torch.cat(rows, dim=1)).cpu().permute(1, 2, 0).numpy()
            Image.fromarray((sheet * 255).round().astype(np.uint8)).save(picture)
    net.train()
    return {k: torch.cat(v).mean().item() for k, v in scores.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train.bin")
    p.add_argument("--val", default="data/val.bin")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--out", default="runs/stage1")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-align", action="store_true", help="skip frame alignment")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_data = BurstDataset(args.train, align=not args.no_align)
    val_data = BurstDataset(args.val, fixed=True, limit=256,
                            align=not args.no_align)
    train_loader = DataLoader(train_data, args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_data, args.batch)
    if len(train_loader) == 0:
        raise SystemExit("Fewer training crops than one batch.")

    last = out / "last.pt"
    if last.exists() and not args.resume:
        step = torch.load(last, map_location="cpu")["step"]
        if step >= 1000:    # a real run, not a quick check
            raise SystemExit(f"{last} already holds step {step}. Add --resume to "
                             "continue it, or use a new --out folder.")

    net = BurstNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    start = 0
    if args.resume:
        saved = torch.load(last, map_location=device)
        planned = saved.get("steps", args.steps)
        if planned != args.steps:    # the learning-rate schedule depends on it
            raise SystemExit(f"This run was started with --steps {planned}.")
        if saved.get("align", False) == args.no_align:
            raise SystemExit("This run used a different alignment setting; "
                             "add or remove --no-align.")
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        if start >= args.steps:
            raise SystemExit(f"Already at step {start}; nothing left to do.")
    torch.manual_seed(start)    # a resumed run draws new crops and noise, not repeats
    print(f"device {device}, {len(train_data)} training crops, "
          f"{sum(q.numel() for q in net.parameters()):,} parameters", flush=True)

    batches = cycle(train_loader)
    running, clock = [], None
    for step in range(start + 1, args.steps + 1):
        for group in optimizer.param_groups:    # shrink the step size smoothly
            group["lr"] = float(args.lr * 0.5 * (1 + np.cos(np.pi * step / args.steps)))
        burst, noise, target = (t.to(device) for t in next(batches))

        prediction = net(burst, noise)                  # forward pass
        loss = (prediction - target).abs().mean()       # how wrong it was
        optimizer.zero_grad()
        loss.backward()                                 # backpropagation
        optimizer.step()                                # adjust the parameters

        running.append(loss.item())
        done = step - start
        if done == 20:
            clock = time.time()                         # skip the slow warm-up
        if done == 120:
            per = (time.time() - clock) / 100
            left = per * (args.steps - step) / 3600
            print(f"{per:.3f} s per step, about {left:.1f} h left", flush=True)
        if step % 100 == 0:
            if not np.isfinite(running).all():
                raise SystemExit(f"Loss is not finite near step {step}. Stopped; "
                                 "the last checkpoint was not overwritten.")
            print(f"step {step}  loss {np.mean(running):.4f}", flush=True)
            running = []
        if step % args.val_every == 0 or step == args.steps:
            s = validate(net, val_loader, device, out / f"step_{step:06d}.png")
            print(f"step {step}  PSNR: one frame {s['frame']:.2f}, average "
                  f"{s['average']:.2f}, network {s['network']:.2f}, "
                  f"network on copies of frame 0 {s['copies']:.2f} dB", flush=True)
            # Write to a second file, then swap, so a crash cannot ruin last.pt.
            torch.save({"net": net.state_dict(), "step": step, "steps": args.steps,
                        "align": not args.no_align,
                        "optimizer": optimizer.state_dict()}, out / "last.tmp")
            (out / "last.tmp").replace(last)


if __name__ == "__main__":
    main()
