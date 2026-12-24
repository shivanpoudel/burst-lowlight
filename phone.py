"""Merge a real burst of Bayer RAW (.DNG) phone photos with the trained network.

python phone.py --check data/phone/test                 is this really Bayer RAW?
python phone.py data/phone/propped      merge the first 4; any others become the reference
python phone.py data/phone/propped --reference data/phone/reference
python phone.py data/phone/handheld
"""
import argparse
import struct
from pathlib import Path

import numpy as np
import rawpy
import torch
from PIL import Image, ImageDraw

from align import estimate_shift
from data import CROP, G_RANGE, SIGMA_RANGE
from demo import brighten
from model import BurstNet
from train import to_srgb

K = 4
SRGB_TO_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                        [0.212671, 0.715160, 0.072169],
                        [0.019334, 0.119193, 0.950227]])


# ---------- reading files ----------

def dng_tags(path):
    """Read the few DNG tags that rawpy does not expose. A DNG is a TIFF file."""
    wanted = {271: "make", 272: "model", 33434: "exposure", 34855: "iso",
              51041: "noise", 50721: "matrix1", 50722: "matrix2",
              262: "layout", 259: "compression"}
    formats = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 7: "B", 9: "i", 10: "ii",
               11: "f", 12: "d", 13: "I"}
    data = Path(path).read_bytes()
    end = "<" if data[:2] == b"II" else ">"
    found, queue, seen = {}, [struct.unpack(end + "I", data[4:8])[0]], set()
    while queue:
        at = queue.pop(0)
        if at in seen or not 0 < at < len(data) - 2:
            continue
        seen.add(at)
        for i in range(struct.unpack_from(end + "H", data, at)[0]):
            entry = at + 2 + 12 * i
            tag, kind, count = struct.unpack_from(end + "HHI", data, entry)
            if kind not in formats or tag not in (*wanted, 330, 34665):
                continue
            code = f"{count}s" if kind == 2 else formats[kind] * count
            size = struct.calcsize(end + code)
            where = entry + 8 if size <= 4 else struct.unpack_from(
                end + "I", data, entry + 8)[0]
            values = struct.unpack_from(end + code, data, where)
            if tag in (330, 34665):              # pointers to further tag tables
                queue += values
            elif kind == 2:
                found.setdefault(wanted[tag], values[0].split(b"\0")[0].decode("latin1"))
            elif tag in (262, 259):              # one per embedded picture, so keep all
                found.setdefault(wanted[tag], []).append(values[0])
            else:
                if kind in (5, 10):              # stored as fractions
                    values = [n / (d or 1) for n, d in zip(values[::2], values[1::2])]
                found.setdefault(wanted[tag], values if len(values) > 1 else values[0])
    return found


def dng_files(folder):
    files = sorted(f for f in Path(folder).iterdir()
                   if f.suffix.lower() == ".dng" and not f.name.startswith("."))
    if not files:
        raise SystemExit(f"No .DNG files in {folder}")
    return files


def bin_bayer(mosaic, colors):
    """Turn each 2x2 Bayer cell into one RGB pixel, averaging its two greens.

    This halves the resolution, but unlike demosaicing it never mixes neighboring
    cells, so the noise stays independent from pixel to pixel, as in training.
    colors: 2x2 array saying which color (0 R, 1 G, 2 B) each position holds.
    """
    H, W = mosaic.shape[0] // 2 * 2, mosaic.shape[1] // 2 * 2
    planes = [[], [], []]
    for r in range(2):
        for c in range(2):
            planes[colors[r][c]].append(mosaic[r:H:2, c:W:2])
    return np.stack([np.mean(p, axis=0) for p in planes], axis=-1)


def load(path):
    """Return (linear camera RGB where 1 is sensor white, info)."""
    tags = dng_tags(path)
    if 32803 not in tags.get("layout", []):          # the TIFF code for a Bayer mosaic
        kind = "ProRAW" if 34892 in tags.get("layout", []) else "not RAW"
        raise SystemExit(f"{path} is {kind}, not Bayer RAW. "
                         "Use a camera app that saves Bayer RAW.")
    with rawpy.imread(str(path)) as raw:
        if raw.raw_type != rawpy.RawType.Flat or raw.raw_pattern is None \
                or raw.raw_pattern.shape != (2, 2):
            raise SystemExit(f"{path} does not have a plain 2x2 Bayer pattern.")
        mosaic = raw.raw_image_visible.astype(np.float64)
        index = raw.raw_colors_visible[:2, :2]       # 0 R, 1 G, 2 B, 3 second green
        black = np.array(raw.black_level_per_channel, float)
        for r in range(2):
            for c in range(2):
                b = black[index[r, c]]
                mosaic[r::2, c::2] = (mosaic[r::2, c::2] - b) / (raw.white_level - b)
        balance = np.array(raw.camera_whitebalance[:3], float)
        if not (balance > 0).all():
            balance = np.array(raw.daylight_whitebalance[:3], float)
        info = {"balance": balance / balance[1], "flip": raw.sizes.flip,
                "black": black, "white": raw.white_level, **tags}
        # XYZ to camera color; the second matrix is usually the daylight one.
        info["matrix"] = tags.get("matrix2", tags.get("matrix1"))
    return bin_bayer(mosaic, np.where(index == 3, 1, index)), info


# ---------- aligning ----------

def window(image, r, c, h, w):
    """image[r:r+h, c:c+w], repeating the border where that falls outside."""
    rows = np.clip(np.arange(r, r + h), 0, image.shape[0] - 1)
    cols = np.clip(np.arange(c, c + w), 0, image.shape[1] - 1)
    return image[rows[:, None], cols]


def shrink(image, f):
    H, W = image.shape[0] // f * f, image.shape[1] // f * f
    return image[:H, :W].reshape(H // f, f, W // f, f, 3).mean((1, 3))


def global_shift(reference, frame):
    """Whole-image shift, up to 128 pixels: search a small copy, then refine."""
    dr = dc = 0
    for f, reach in ((8, 16), (4, 2), (2, 2), (1, 2)):
        a, b = shrink(reference, f), shrink(frame, f)
        guess = round(dr / f), round(dc / f)
        moved = window(b, -guess[0], -guess[1], *a.shape[:2])
        step = estimate_shift(a, moved, reach)
        dr, dc = (guess[0] + step[0]) * f, (guess[1] + step[1]) * f
    return dr, dc


# ---------- noise level ----------

def measure_noise(reference, frame, tile=16):
    """Estimate (g, sigma_r) from two aligned frames: a photon transfer curve.

    The scene cancels in the difference, leaving twice the noise variance. Plotted
    against brightness that is a line with slope g and intercept sigma_r^2.
    Green is skipped because averaging two greens halved its variance.
    """
    H, W = (n // tile * tile for n in reference.shape[:2])
    def tiles(x):
        x = x[:H, :W, [0, 2]].reshape(H // tile, tile, W // tile, tile, 2)
        return x.transpose(0, 2, 4, 1, 3).reshape(-1, tile * tile)
    a, b = tiles(reference), tiles(frame)
    mean, var = (a + b).mean(1) / 2, (a - b).var(1) / 2
    keep = mean < 0.8                                   # ignore near-saturated tiles
    mean, var = mean[keep], var[keep]
    groups = np.array_split(np.argsort(mean), 20)       # medians resist moving edges
    x = np.array([np.median(mean[i]) for i in groups])
    y = np.array([np.median(var[i]) for i in groups])
    slope, intercept = np.polyfit(x, y, 1, w=1 / np.maximum(y, 1e-12))
    return max(slope, 1e-7), np.sqrt(max(intercept, 1e-12))


# ---------- merging ----------

def starts(length, step):
    return sorted({*range(0, max(length - CROP, 0), step), max(length - CROP, 0)})


@torch.no_grad()
def merge(frames, g, sigma_r, net, device, step=CROP // 2, batch=16):
    """Align and merge in overlapping training-sized tiles, blended smoothly.

    Each tile refines the whole-image shift by itself, so slight rotation, which
    looks like a different small shift in every tile, is handled too.
    Returns (aligned average, network result) and the area that every frame saw.
    """
    H, W = frames[0].shape[:2]
    if min(H, W) < CROP:
        raise SystemExit("Image too small.")
    shifts = [(0, 0)] + [global_shift(frames[0], f) for f in frames[1:]]
    print("whole-image shifts:", shifts)
    ramp = np.sin(np.pi * (np.arange(CROP) + 0.5) / CROP) ** 2 + 1e-3
    weight = (ramp[:, None] * ramp)[..., None]
    total = np.zeros((H, W, 1))
    sums = np.zeros((2, H, W, 3))
    noise = torch.tensor([[g, sigma_r]], dtype=torch.float32, device=device)

    corners = [(r, c) for r in starts(H, step) for c in starts(W, step)]
    for n in range(0, len(corners), batch):
        bursts = []
        for r, c in corners[n:n + batch]:
            burst = [frames[0][r:r + CROP, c:c + CROP]]
            for frame, (dr, dc) in zip(frames[1:], shifts[1:]):
                rough = window(frame, r - dr, c - dc, CROP, CROP)
                er, ec = estimate_shift(burst[0], rough)
                burst.append(window(frame, r - dr - er, c - dc - ec, CROP, CROP))
            bursts.append(np.stack(burst))
        x = torch.tensor(np.stack(bursts).transpose(0, 1, 4, 2, 3),
                         dtype=torch.float32).to(device)
        merged = net(x, noise.expand(len(x), 2)).cpu().numpy().transpose(0, 2, 3, 1)
        for (r, c), burst, tile in zip(corners[n:n + batch], bursts, merged):
            here = np.s_[r:r + CROP, c:c + CROP]
            sums[0][here] += weight * burst.mean(0)
            sums[1][here] += weight * tile
            total[here] += weight
    margin = CROP // 16              # allows for the small per-tile corrections
    top, left = (max(s[i] for s in shifts) + margin for i in (0, 1))
    bottom, right = (n + min(s[i] for s in shifts) - margin
                     for i, n in ((0, H), (1, W)))
    return sums / total, np.s_[top:bottom, left:right]


# ---------- display ----------

def camera_to_srgb(matrix):
    """Camera color to linear sRGB, for white-balanced input. Keeps white white."""
    if matrix is None:
        print("warning: no color matrix in the file, colors will be off")
        return np.eye(3)
    m = np.einsum("ij,jk", np.reshape(matrix, (3, 3)), SRGB_TO_XYZ)
    return np.linalg.inv(m / m.sum(1, keepdims=True))


def develop(image, info):
    """White balance, color, the fixed brightening curve, gamma, and rotation."""
    x = np.clip(image * info["balance"], 0, 1)
    x = np.einsum("hwc,rc->hwr", x, camera_to_srgb(info["matrix"]))
    a = to_srgb(brighten(torch.tensor(x))).numpy()
    a = np.rot90(a, {3: 2, 5: 1, 6: 3}.get(info["flip"], 0))
    return Image.fromarray((a * 255).round().astype(np.uint8))


def comparison(pictures, path, center, zoom=3, size=480):
    """Top row: whole picture. Bottom row: the same small area, enlarged."""
    first = next(iter(pictures.values()))
    small = (size, round(size * first.height / first.width))
    sheet = Image.new("RGB", (len(pictures) * (size + 6) - 6, small[1] + size + 30),
                      "white")
    draw = ImageDraw.Draw(sheet)
    n = size // zoom
    for i, (name, im) in enumerate(pictures.items()):
        left = i * (size + 6)
        r = min(max(int(center[0] * im.height) - n // 2, 0), im.height - n)
        c = min(max(int(center[1] * im.width) - n // 2, 0), im.width - n)
        draw.text((left + 4, 6), name, fill="black")
        sheet.paste(im.resize(small, Image.Resampling.LANCZOS), (left, 24))
        sheet.paste(im.crop((c, r, c + n, r + n)).resize(
            (size, size), Image.Resampling.NEAREST), (left, small[1] + 30))
    sheet.save(path)


def check(folder):
    for path in dng_files(folder):
        image, info = load(path)
        print(f"{path.name}: Bayer RAW, good. {info.get('make', '?')} "
              f"{info.get('model', '?')}, ISO {info.get('iso', '?')}, "
              f"{info.get('exposure', 0):.4g} s")
        print(f"  {image.shape[1]}x{image.shape[0]} after 2x2 binning, black "
              f"{info['black']}, white {info['white']}, median "
              f"{np.median(image):.4f}, 99.5th percentile "
              f"{np.percentile(image, 99.5):.4f}, noise tag {info.get('noise')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--check", action="store_true", help="only describe the files")
    p.add_argument("--reference", help="folder with one long exposure")
    p.add_argument("--checkpoint", default="runs/stage1_aligned/last.pt")
    p.add_argument("--center", type=float, nargs=2, default=(0.5, 0.5),
                   help="where to zoom in: down and across, each from 0 to 1")
    p.add_argument("--out", help="default: runs/phone/<folder name>")
    args = p.parse_args()
    if args.check:
        return check(args.folder)

    files = dng_files(args.folder)
    if len(files) < K:
        raise SystemExit(f"Need {K} frames, found {len(files)}.")
    print("using", [f.name for f in files[:K]])
    loaded = [load(f) for f in files[:K]]
    frames, info = [x for x, _ in loaded], loaded[0][1]
    for name in ("exposure", "iso"):
        if len({i.get(name) for _, i in loaded}) > 1:
            print(f"warning: {name} differs between frames; lock it in the app")

    # Noise level, in sensor units. The DNG NoiseProfile tag stores (g, sigma_r^2).
    dr, dc = global_shift(frames[0], frames[1])
    H, W = frames[0].shape[:2]
    measured = measure_noise(frames[0], window(frames[1], -dr, -dc, H, W))
    print("noise measured from the burst: g = %.3g, sigma_r = %.3g" % measured)
    g, sigma_r = measured
    if info.get("noise"):
        tag = np.array(info["noise"]).reshape(-1, 2).mean(0)
        g, sigma_r = float(tag[0]), float(np.sqrt(max(tag[1], 0)))
        print(f"noise from the file (used):    g = {g:.3g}, sigma_r = {sigma_r:.3g}")

    # Brighten so the scene fills [0, 1]. The noise scales by the same factor.
    # Blocks of 4x4 pixels are used so that noise is not mistaken for highlights.
    gain = 1 / max(np.percentile(shrink(np.mean(frames, axis=0), 4), 99.5), 1e-6)
    frames, g, sigma_r = [f * gain for f in frames], g * gain, sigma_r * gain
    print(f"brightened {gain:.1f}x: g = {g:.3g}, sigma_r = {sigma_r:.3g}")
    for name, value, (low, high) in (("g", g, G_RANGE), ("sigma_r", sigma_r, SIGMA_RANGE)):
        if not low <= value <= high:
            print(f"warning: {name} is outside the training range {low} to {high}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = BurstNet().to(device)
    net.load_state_dict(torch.load(args.checkpoint, map_location=device)["net"])
    net.eval()
    (average, network), seen = merge(frames, g, sigma_r, net, device)

    pictures = {"one frame": develop(frames[0][seen], info),
                "aligned average": develop(average[seen], info),
                "network": develop(network[seen], info)}
    if args.reference:
        image, ref_info = load(dng_files(args.reference)[0])
        image *= np.median(average) / np.median(image)     # match brightness
        ref_info["balance"] = info["balance"]
        pictures["long exposure"] = develop(image[seen], ref_info)
    elif len(files) > K:
        # Shots the network never saw. Averaging N of them collects the same light
        # as one exposure N times longer.
        extra = np.zeros_like(frames[0])
        for f in files[K:]:
            x = load(f)[0] * gain
            dr, dc = global_shift(frames[0], x)
            extra += window(x, -dr, -dc, H, W) / len(files[K:])
        pictures[f"average of {len(files) - K} other shots"] = develop(extra[seen], info)
    out = Path(args.out or f"runs/phone/{Path(args.folder).name}")
    out.mkdir(parents=True, exist_ok=True)
    for name, im in pictures.items():
        im.save(out / f"{name.replace(' ', '_')}.png")
    comparison(pictures, out / "comparison.png", args.center)
    print(f"saved {out}/comparison.png")


if __name__ == "__main__":
    main()
