#!/usr/bin/env python
"""Helmet detector training (spec 'Model 1'), on the training box, never on the Jetson.

  1. labels -> YOLO, single class `helmet`, split by GAME (no frame leakage):
       python scripts/prepare_data.py            (src/fv/prepare.py; NFL Impact Detection)
  2. train YOLO26n and YOLO26s at 640 (and 960 for small helmets), 100-150 epochs with
     motion-blur, scale and brightness augmentation:
       python training/train.py --model yolo26n.pt --imgsz 640 --epochs 150
       python training/train.py --model yolo26s.pt --imgsz 960 --epochs 120
  3. evaluate on held-out games (recall by helmet width):
       python scripts/evaluate_detector.py --weights runs/detect/<name>/weights/best.pt
  4. export ON THE JETSON: python training/export.py --weights best.pt --int8
Wraps scripts/train_detector.py (provenance, batch fallback, resume), adding the spec's
augmentation. Motion blur comes from Albumentations, which Ultralytics applies
automatically when it is installed (`pip install albumentations`).
Licence: Ultralytics is AGPL-3.0 unless you hold an Enterprise licence (spec 'Risks').
"""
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
