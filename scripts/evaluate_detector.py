"""Evaluate a trained helmet detector on held-out games.

    python scripts/evaluate_detector.py runs/detect/<name>/weights/best.pt [--conf C]

1. Ultralytics val on the test split (games never used for training or for picking
   best.pt): mAP50, mAP50-95. The val split is reported too, labelled as such.
2. Own matching (greedy, IoU >= 0.5, one prediction per helmet) for recall at the
   deployment confidence, overall and by helmet box width in source pixels.
   The deployment confidence is chosen on the VAL games (max F2, recall weighted 2x)
   unless --conf is given, and then applied unchanged to the test games.
Writes eval.json and eval.md next to the weights' run directory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fv.evaluate import WIDTH_BUCKETS, Accumulator
from fv.labels import parse_yolo_lines

ROOT = Path(__file__).resolve().parents[1]
REPORT_CONFS = (0.1, 0.25, 0.4, 0.5)


def gt_boxes(label_path: Path, w: int, h: int) -> np.ndarray:
    lines = label_path.read_text().splitlines() if label_path.exists() else []
    return np.array([b[1:] for b in parse_yolo_lines(lines, w, h)], float).reshape(-1, 4)


def collect(model, data_dir: Path, split: str, imgsz: int, device, iou_thrs, batch: int = 16):
    imgs = sorted((data_dir / "images" / split).glob("*.jpg"))
    accs = {t: Accumulator(iou_thr=t) for t in iou_thrs}
    for i in range(0, len(imgs), batch):
        chunk = imgs[i : i + batch]
        results = model.predict(
            [str(p) for p in chunk],
            imgsz=imgsz,
            conf=0.01,
            device=device,
            half=True,
            max_det=300,
            verbose=False,
        )
        for p, r in zip(chunk, results, strict=True):
            with Image.open(p) as im:
                w, h = im.size
            gt = gt_boxes(data_dir / "labels" / split / f"{p.stem}.txt", w, h)
            pred = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            for acc in accs.values():
                acc.add(gt, pred, scores)
    return accs, len(imgs)


def fmt(x: float) -> str:
    return "  n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data/yolo/dataset.yaml")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, help="deployment confidence (default: pick on val)")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    run_dir = args.weights.resolve().parents[1]
    data_dir = args.data.parent
    out: dict = {"weights": str(args.weights.resolve()), "imgsz": args.imgsz}

    # 1. Ultralytics mAP on held-out games.
    out["map"] = {}
    for split in ("test", "val"):
        m = model.val(
            data=str(args.data),
            split=split,
            imgsz=args.imgsz,
            batch=8,
            device=args.device,
            project=str(run_dir),
            name=f"eval_{split}",
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        out["map"][split] = {
            "mAP50": float(m.box.map50),
            "mAP50-95": float(m.box.map),
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
        }

    # 2. Recall at deployment confidence, by width.
    iou_thrs = (0.5, 0.3)
    val_accs, n_val = collect(model, data_dir, "val", args.imgsz, args.device, iou_thrs)
    test_accs, n_test = collect(model, data_dir, "test", args.imgsz, args.device, iou_thrs)
    conf = args.conf if args.conf is not None else val_accs[0.5].best_conf(beta=2.0)
    out["deploy_conf"] = conf
    out["deploy_conf_source"] = "--conf" if args.conf is not None else "max F2 on val games"
    out["n_images"] = {"val": n_val, "test": n_test}
    out["test_at_deploy_conf"] = {f"iou{t}": test_accs[t].at(conf) for t in iou_thrs}
    out["val_at_deploy_conf"] = {f"iou{t}": val_accs[t].at(conf) for t in iou_thrs}
    out["test_conf_sweep_iou0.5"] = [test_accs[0.5].at(c) for c in sorted({*REPORT_CONFS, conf})]

    (run_dir / "eval.json").write_text(json.dumps(out, indent=2))
    text = render(out)
    (run_dir / "eval.md").write_text(text + "\n")
    print(text)
    print(f"\nwrote {run_dir / 'eval.json'} and eval.md")


def render(o: dict) -> str:
    L = [f"# Helmet detector evaluation\n\nweights: `{o['weights']}`  imgsz={o['imgsz']}\n"]
    L.append(
        f"images: test {o['n_images']['test']}, val {o['n_images']['val']} "
        "(held-out games; test never used for training or checkpoint selection)\n"
    )
    L.append(
        "## mAP (Ultralytics val)\n\n| split | mAP50 | mAP50-95 | P | R |\n|---|---|---|---|---|"
    )
    for s in ("test", "val"):
        m = o["map"][s]
        L.append(
            f"| {s} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f} | {m['precision']:.3f} | "
            f"{m['recall']:.3f} |"
        )
    c = o["deploy_conf"]
    L.append(f"\n## Recall at deployment confidence {c:.2f} ({o['deploy_conf_source']})\n")
    L.append(
        "| split | IoU | helmets | recall | precision | "
        + " | ".join(f"R {b[0]} px (n)" for b in WIDTH_BUCKETS)
        + " |"
    )
    L.append("|---" * (5 + len(WIDTH_BUCKETS)) + "|")
    for split in ("test", "val"):
        for k, r in o[f"{split}_at_deploy_conf"].items():
            cells = [
                f"{fmt(r['by_width'][b[0]]['recall'])} ({r['by_width'][b[0]]['n_gt']})"
                for b in WIDTH_BUCKETS
            ]
            L.append(
                f"| {split} | {k[3:]} | {r['n_gt']} | {fmt(r['recall'])} | "
                f"{fmt(r['precision'])} | " + " | ".join(cells) + " |"
            )
    L.append("\n## Test games, IoU 0.5, confidence sweep\n")
    L.append(
        "| conf | recall | precision | "
        + " | ".join(f"R {b[0]}" for b in WIDTH_BUCKETS)
        + " |\n"
        + "|---" * (3 + len(WIDTH_BUCKETS))
        + "|"
    )
    for r in o["test_conf_sweep_iou0.5"]:
        L.append(
            f"| {r['conf']:.2f} | {fmt(r['recall'])} | {fmt(r['precision'])} | "
            + " | ".join(fmt(r["by_width"][b[0]]["recall"]) for b in WIDTH_BUCKETS)
            + " |"
        )
    return "\n".join(L)


if __name__ == "__main__":
    main()
