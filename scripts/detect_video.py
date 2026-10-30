"""Run the helmet detector over a video: annotated MP4 + per-frame JSON.

    python scripts/detect_video.py VIDEO --weights runs/detect/<name>/weights/best.pt
        [--conf C] [--gt data/raw/nfl-impact-detection/train_labels.csv] [--out-dir DIR]

--conf defaults to the deployment confidence in the run's eval.json (from
evaluate_detector.py), else 0.25. Frames are numbered from 1, like the Kaggle labels.
With --gt, ground-truth boxes for this video (if present in the CSV) are drawn in green
and per-frame recall is added to the JSON; detections are drawn in yellow.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from fv.evaluate import match
from fv.labels import canonicalize

DET_COLOR = (0, 255, 255)  # yellow (BGR)
GT_COLOR = (0, 200, 0)  # green


def load_gt(csv_path: Path, video_name: str) -> dict[int, np.ndarray]:
    df = canonicalize(pd.read_csv(csv_path), ("video", "frame", "left", "top", "width", "height"))
    df = df[df["video"] == video_name]
    out = {}
    for f, g in df.groupby("frame"):
        x, y = g["left"].to_numpy(float), g["top"].to_numpy(float)
        out[int(f)] = np.stack([x, y, x + g["width"].to_numpy(), y + g["height"].to_numpy()], 1)
    return out


def default_conf(weights: Path) -> tuple[float, str]:
    ev = weights.resolve().parents[1] / "eval.json"
    if ev.exists():
        return float(json.loads(ev.read_text())["deploy_conf"]), str(ev)
    return 0.25, "fallback default"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--conf", type=float)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--gt", type=Path, help="label CSV with per-frame helmet boxes")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/video"))
    args = ap.parse_args()

    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    from ultralytics import YOLO

    conf, conf_src = (args.conf, "--conf") if args.conf is not None else default_conf(args.weights)
    model = YOLO(str(args.weights))
    gt = load_gt(args.gt, args.video.name) if args.gt else {}
    if args.gt and not gt:
        print(f"note: no ground truth for {args.video.name} in {args.gt}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    raw_mp4 = args.out_dir / f"{stem}.mp4v.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames, n_gt, n_tp, t0, idx = [], 0, 0, time.perf_counter(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        r = model.predict(
            frame,
            imgsz=args.imgsz,
            conf=conf,
            device=args.device,
            half=True,
            max_det=300,
            verbose=False,
        )[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        rec = {
            "frame": idx,
            "detections": [
                {
                    "x0": round(float(b[0]), 1),
                    "y0": round(float(b[1]), 1),
                    "x1": round(float(b[2]), 1),
                    "y1": round(float(b[3]), 1),
                    "conf": round(float(s), 4),
                }
                for b, s in zip(xyxy, scores, strict=True)
            ],
        }
        if idx in gt:
            g = gt[idx]
            tp = int((match(g, xyxy, scores, 0.5) >= 0).sum())
            rec["gt"], rec["gt_matched"] = len(g), tp
            n_gt, n_tp = n_gt + len(g), n_tp + tp
            for b in g.round().astype(int):
                cv2.rectangle(frame, tuple(b[:2]), tuple(b[2:]), GT_COLOR, 1)
        for b, s in zip(xyxy.round().astype(int), scores, strict=True):
            cv2.rectangle(frame, tuple(b[:2]), tuple(b[2:]), DET_COLOR, 2)
            cv2.putText(
                frame, f"{s:.2f}", (b[0], b[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, DET_COLOR, 1
            )
        hud = f"frame {idx}  helmets {len(xyxy)}  conf>={conf:.2f}"
        if idx in gt:
            hud += f"  GT {rec['gt']} matched {rec['gt_matched']}"
        cv2.putText(frame, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        writer.write(frame)
        frames.append(rec)
    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0

    # Re-encode to H.264 so the file plays in browsers / VS Code; keep mp4v if no ffmpeg.
    out_mp4 = args.out_dir / f"{stem}_det.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_mp4),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                str(out_mp4),
            ],
            check=True,
        )
        raw_mp4.unlink()
    else:
        raw_mp4.rename(out_mp4)

    summary = {
        "video": str(args.video.resolve()),
        "weights": str(args.weights.resolve()),
        "conf": conf,
        "conf_source": conf_src,
        "imgsz": args.imgsz,
        "fps": fps,
        "width": w,
        "height": h,
        "n_frames": idx,
        "processing_fps": idx / elapsed if elapsed else None,
        "gt_recall_iou0.5": n_tp / n_gt if n_gt else None,
        "gt_helmets": n_gt or None,
        "frames": frames,
    }
    out_json = args.out_dir / f"{stem}_det.json"
    out_json.write_text(json.dumps(summary))
    print(
        f"{idx} frames in {elapsed:.1f}s ({summary['processing_fps']:.1f} fps), conf={conf:.2f} "
        f"[{conf_src}]"
    )
    if n_gt:
        print(f"recall vs GT (IoU 0.5, all labelled frames): {n_tp}/{n_gt} = {n_tp / n_gt:.3f}")
    print(f"wrote {out_mp4}\nwrote {out_json}")


if __name__ == "__main__":
    main()
