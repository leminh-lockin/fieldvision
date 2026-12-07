#!/usr/bin/env python
"""Helmet detector training (spec 'Model 1'), on the training box, never on the Jetson."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="yolo26n.pt", help="yolo26n.pt | yolo26s.pt | ...")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true")
    a, rest = ap.parse_known_args()
    try:
        import albumentations  # noqa: F401
    except ImportError:
        print("note: albumentations not installed -> no motion-blur augmentation", file=sys.stderr)
    name = a.name or f"helmet_{Path(a.model).stem}_{a.imgsz}"
    cmd = [sys.executable, str(ROOT / "scripts/train_detector.py"), "--model", a.model,
           "--imgsz", str(a.imgsz), "--epochs", str(a.epochs), "--batch", str(a.batch),
           "--name", name, "--fraction", str(a.fraction),
           "--note", "spec Model 1: hsv_v brightness + scale aug, albumentations blur", *rest]
    if a.resume:
        cmd.append("--resume")
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
