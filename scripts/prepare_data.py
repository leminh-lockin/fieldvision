"""Convert NFL helmet labels to a single-class YOLO dataset, split by game.

python scripts/prepare_data.py [--raw data/raw] [--out data/yolo] [--every 6]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fv.prepare import format_report, prepare

ROOT = Path(__file__).resolve().parents[1]


def video_csv(raw: Path) -> Path:
    # Described as video_labels.csv, but Kaggle ships it as train_labels.csv.
    for name in ("video_labels.csv", "train_labels.csv"):
        if (raw / name).exists():
            return raw / name
    raise SystemExit(f"no video_labels.csv or train_labels.csv in {raw}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/nfl-impact-detection")
    ap.add_argument("--out", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--every", type=int, default=6, help="keep every Nth labelled video frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-images", action="store_true", help="skip image_labels.csv")
    ap.add_argument("--no-videos", action="store_true", help="skip video_labels.csv")
    args = ap.parse_args()

    report = prepare(
        image_csv=None if args.no_images else args.raw / "image_labels.csv",
        image_dir=args.raw / "images",
        video_csv=None if args.no_videos else video_csv(args.raw),
        video_dir=args.raw / "train",
        out=args.out,
        every=args.every,
        seed=args.seed,
    )
    print(format_report(report))
    print(f"\nwrote {args.out}/dataset.yaml, report.txt, report.json")


if __name__ == "__main__":
    main()
