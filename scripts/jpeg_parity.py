"""Pixel parity of face-core's image decoding against cv2.imdecode(IMREAD_COLOR).

Needs: pip install opencv-python-headless pillow numpy

    python scripts/jpeg_parity.py gen DIR       # write a JPEG corpus (subsampling, progressive,
                                                # grey, CMYK, restart markers, EXIF orientation)
    cargo run --release --example decode_dump --features libjpeg-turbo -- DIR/*.jpg > DIR/rust.tsv
    python scripts/jpeg_parity.py compare DIR [--exact]

`--exact` exits non-zero unless every file is bit-identical to OpenCV.
"""
import glob
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFile

ImageFile.MAXBLOCK = 1 << 26  # progressive JPEGs need the whole image in one buffer


def content(rng, w, h):
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), ((x + y) * 3) % 256], -1).astype(np.int32)
    img = np.clip(img + rng.integers(-40, 40, img.shape), 0, 255).astype(np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (20, 200, 90), -1)
    cv2.putText(img, "face", (5, h // 3), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (250, 30, 30), 2)
    return img


def gen(d):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7)
    for w, h in [(640, 480), (333, 257), (1281, 853), (97, 131)]:
        rgb = content(rng, w, h)
        pil = Image.fromarray(rgb)
        for q in (60, 92):
            for sub in (0, 1, 2):  # 4:4:4, 4:2:2, 4:2:0
                for prog in (False, True):
                    pil.save(f"{d}/c_{w}x{h}_q{q}_s{sub}_p{int(prog)}.jpg", quality=q, subsampling=sub, progressive=prog)
        pil.convert("L").save(f"{d}/gray_{w}x{h}.jpg", quality=90)
        pil.convert("CMYK").save(f"{d}/cmyk_{w}x{h}.jpg", quality=90)
        cv2.imwrite(f"{d}/rst_{w}x{h}.jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85, cv2.IMWRITE_JPEG_RST_INTERVAL, 3])
        for o in (3, 6, 8):
            exif = Image.Exif()
            exif[0x0112] = o
            pil.save(f"{d}/orient{o}_{w}x{h}.jpg", quality=88, exif=exif.tobytes())


def compare(d, exact):
    rust = {}
    for line in open(f"{d}/rust.tsv"):
        path, a, b = line.rstrip("\n").split("\t")
        rust[os.path.basename(path)] = (a, b)
    files = sorted(glob.glob(f"{d}/*.jpg"))
    worst, same = 0, 0
    for f in files:
        name = os.path.basename(f)
        ref = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        a, b = rust[name]
        if a == "ERROR":
            print(f"ERROR {name}: face-core {b}, OpenCV {'failed' if ref is None else ref.shape}")
            worst = 255
            continue
        got = np.fromfile(f + ".bgr", np.uint8).reshape(int(b), int(a), 3)
        if got.shape != ref.shape:
            print(f"SHAPE {name}: face-core {got.shape}, OpenCV {ref.shape}")
            worst = 255
            continue
        diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        worst = max(worst, int(diff.max()))
        if diff.max() == 0:
            same += 1
        else:
            print(f"DIFF {name}: max {diff.max()}, mean {diff.mean():.4f}")
    print(f"OpenCV {cv2.__version__}: {same}/{len(files)} bit-exact, worst difference {worst}")
    if exact and same != len(files):
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2])
    else:
        compare(sys.argv[2], "--exact" in sys.argv)
