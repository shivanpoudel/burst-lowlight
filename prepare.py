"""Cut photo collections into small crops once, so training never waits on PNG files.

python prepare.py --out data/train --folders data/DIV2K_train_HR data/Flickr2K
python prepare.py --out data/val   --folders data/DIV2K_valid_HR
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 160  # 128-pixel training crop plus a 16-pixel margin on each side for motion


def crops(path):
    """Halve the resolution (this hides JPEG and sharpening artifacts), then tile."""
    im = Image.open(path).convert("RGB")
    im = im.resize((im.width // 2, im.height // 2), Image.Resampling.BOX)
    a = np.asarray(im)
    for r in range(0, a.shape[0] - SIZE + 1, SIZE):
        for c in range(0, a.shape[1] - SIZE + 1, SIZE):
            yield a[r:r + SIZE, c:c + SIZE]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--folders", nargs="+", required=True)
    args = p.parse_args()

    files = []
    for folder in args.folders:
        found = sorted(f for f in Path(folder).rglob("*")
                       if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
                       and not f.name.startswith("."))   # skip macOS "._" files
        print(f"{folder}: {len(found)} images")
        files += found
    if not files:
        raise SystemExit("No images found. Check the folder names.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(f"{args.out}.bin", "wb") as f:
        for i, path in enumerate(files):
            for crop in crops(path):
                f.write(crop.tobytes())
                n += 1
            if i % 100 == 0:
                print(f"{i}/{len(files)} images, {n} crops", flush=True)
    if n == 0:
        raise SystemExit("Every image was too small to crop.")
    print(f"Done: {n} crops, {n * SIZE * SIZE * 3 / 1e9:.2f} GB")
