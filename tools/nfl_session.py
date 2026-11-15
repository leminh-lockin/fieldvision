#!/usr/bin/env python
"""Wrap an NFL Impact Detection video as a session (for replaying REAL footage through the
detector / tracker / contact / linear-trigger half of the pipeline). No tags exist in this
footage, so orientation is always unknown and the rotation triggers cannot fire.

  tools/nfl_session.py 57700_001264_Endzone --out data/sessions/nfl/57700_001264_Endzone
Writes session.json, cam0_frames.csv (59.94 fps stamps), impacts.csv (labelled impacts:
impact=1, confidence>1, visibility>0) and gt_boxes.csv (all labelled helmet boxes).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nfl-impact-detection"
FPS = 60000 / 1001
T0 = 5_000_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", help="e.g. 57700_001264_Endzone")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = RAW / "train" / f"{a.video}.mp4"
    link = out / "cam0.mp4"
    if not link.exists():
        link.symlink_to(src.resolve())
    import cv2

    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    t = [T0 + round(i / FPS * 1e9) for i in range(n)]
    pd.DataFrame({"frame": range(n), "t_capture_ns": t}).to_csv(out / "cam0_frames.csv", index=False)
    lab = pd.read_csv(RAW / "train_labels.csv")
    lab = lab[lab.video == f"{a.video}.mp4"].copy()
    lab["t_ns"] = [t[min(f - 1, n - 1)] for f in lab.frame]  # labels are 1-based
    lab.to_csv(out / "gt_boxes.csv", index=False)
    imp = lab[(lab.impact == 1) & (lab.confidence > 1) & (lab.visibility > 0)]
    pd.DataFrame({"helmet_id": 0, "t_ns": imp.t_ns, "label": imp.label}).to_csv(
        out / "impacts.csv", index=False)
    # broadcast camera: intrinsics unknown (only used by the pose stage, which finds no tags)
    cam = {"name": "cam0", "width": W, "height": H, "fps": FPS, "calibrated": False,
           "rms_px": None, "K": [[1500.0, 0, W / 2], [0, 1500.0, H / 2], [0, 0, 1]],
           "dist": [0, 0, 0, 0, 0]}
    meta = {"session_id": a.video, "source": "NFL 1st and Future - Impact Detection (Kaggle)",
            "cameras": {"cam0": {"video": "cam0.mp4", "frames": "cam0_frames.csv", "camera": cam}},
            "clock_anchor": {"mono_ns": T0, "wall_ns": 1_600_000_000_000_000_000}}
    (out / "session.json").write_text(json.dumps(meta, indent=2))
    print(f"{out}: {n} frames, {len(imp)} labelled impacts")


if __name__ == "__main__":
    main()
