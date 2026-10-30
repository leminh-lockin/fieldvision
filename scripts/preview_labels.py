"""Draw YOLO labels back onto random training images as a contact sheet.

Reads the written .txt label files (not the source CSVs), so it checks the full
round trip CSV -> YOLO -> pixels.

    python scripts/preview_labels.py [--data data/yolo] [--n 20] [--out data/yolo/preview.png]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from fv.labels import parse_yolo_lines

ROOT = Path(__file__).resolve().parents[1]


def draw(img_path: Path, lbl_path: Path) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    lines = lbl_path.read_text().splitlines() if lbl_path.exists() else []
    for _, x0, y0, x1, y1 in parse_yolo_lines(lines, w, h):
        cv2.rectangle(img, (round(x0), round(y0)), (round(x1), round(y1)), (0, 255, 255), 2)
    cv2.putText(
        img,
        f"{img_path.stem}  ({len(lines)} boxes)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2,
    )
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile", type=int, default=640, help="tile width in px")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    imgs = sorted((args.data / "images" / args.split).glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"no images in {args.data / 'images' / args.split}")
    picks = random.Random(args.seed).sample(imgs, min(args.n, len(imgs)))

    tiles = []
    for p in picks:
        im = draw(p, args.data / "labels" / args.split / f"{p.stem}.txt")
        th = round(im.shape[0] * args.tile / im.shape[1])
        tiles.append(cv2.resize(im, (args.tile, th), interpolation=cv2.INTER_AREA))
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % args.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + args.cols]) for i in range(0, len(tiles), args.cols)]
    sheet = np.vstack(rows)

    out = args.out or args.data / f"preview_{args.split}.png"
    cv2.imwrite(str(out), sheet)
    print(f"wrote {out} ({len(picks)} images, {sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
