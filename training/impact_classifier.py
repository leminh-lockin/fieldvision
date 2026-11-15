#!/usr/bin/env python
"""Optional impact classifier (spec 'Model 2'): a second opinion on kinematic candidates.

  build   clips of each helmet track from the NFL Impact Detection videos: 9 frames centred
          on the frame being classified, helmet box enlarged 1.5x, square, 96x96 gray.
          Positives = labelled impacts (impact=1, confidence>1, visibility>0: the
          competition's definition). Negatives = random non-impact windows of the same
          players, oversampled near impacts (+-5..30 frames) and near contacts (another
          helmet within 1.2 widths) so the model learns the hard cases.
          Split by GAME, never by frame.
  train   (2+1)D ResNet-18 (torchvision r2plus1d_18), gray replicated to 3 channels.
  export  TorchScript (.pt, prototype) and ONNX (.onnx -> TensorRT FP16 on the Jetson:
          trtexec --onnx=impact.onnx --fp16 --saveEngine=impact_fp16.engine)

It only confirms or downgrades candidates (classifier.T_positive / T_negative in
thresholds.yaml); it is never the only trigger.

  python training/impact_classifier.py build --out data/impact_clips
  python training/impact_classifier.py train --data data/impact_clips --out runs/impact
  python training/impact_classifier.py export --weights runs/impact/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nfl-impact-detection"
T, S = 9, 96


def crop(gray, box, size=S, enlarge=1.5):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * enlarge / 2
    x0, y0, x1, y1 = int(cx - s), int(cy - s), int(np.ceil(cx + s)), int(np.ceil(cy + s))
    H, W = gray.shape
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(gray[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def plan_samples(df: pd.DataFrame, neg_per_pos=3, seed=0):
    """(video, label, centre frame, y) rows."""
    rng = np.random.default_rng(seed)
    pos = df[(df.impact == 1) & (df.confidence > 1) & (df.visibility > 0)]
    rows = [(r.video, r.label, int(r.frame), 1) for r in pos.itertuples()]
    imp = {(r.video, r.label): [] for r in pos.itertuples()}
    for r in pos.itertuples():
        imp[(r.video, r.label)].append(int(r.frame))
    allimp = df[df.impact == 1]
    near_any = {(r.video, r.label): [] for r in allimp.itertuples()}
    for r in allimp.itertuples():
        near_any[(r.video, r.label)].append(int(r.frame))
    by_vl = {k: g for k, g in df.groupby(["video", "label"])}
    keys = list(by_vl)
    n_neg = len(rows) * neg_per_pos
    negs = []
    # 1/3 hard negatives near impacts, 1/3 near contacts, 1/3 random
    for kind in ("near_impact", "contact", "random"):
        tries = 0
        while len([n for n in negs if n[4] == kind]) < n_neg // 3 and tries < n_neg * 50:
            tries += 1
            k = keys[rng.integers(len(keys))]
            g = by_vl[k]
            frames = g.frame.to_numpy()
            if kind == "near_impact":
                if k not in imp:
                    continue
                f = rng.choice(imp[k]) + int(rng.choice([-1, 1]) * rng.integers(5, 31))
            else:
                f = int(rng.choice(frames))
            if f not in set(frames) or any(abs(f - x) <= 4 for x in near_any.get(k, [])):
                continue
            if kind == "contact":
                fr = df[(df.video == k[0]) & (df.frame == f)]
                me = fr[fr.label == k[1]]
                if me.empty:
                    continue
                m = me.iloc[0]
                c = np.array([m.left + m.width / 2, m.top + m.height / 2])
                oth = fr[fr.label != k[1]]
                d = np.hypot(oth.left + oth.width / 2 - c[0], oth.top + oth.height / 2 - c[1])
                if not (d <= 1.2 * m.width).any():
                    continue
            negs.append((k[0], k[1], f, 0, kind))
    return rows + [n[:4] for n in negs]


def build(a):
    df = pd.read_csv(RAW / "train_labels.csv")
    df["impact"] = df.impact.fillna(0)
    df["confidence"] = df.confidence.fillna(0)
    df["visibility"] = df.visibility.fillna(0)
    samples = plan_samples(df, a.neg_per_pos, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    games = sorted({v.split("_")[0] for v, *_ in samples})
    rng = np.random.default_rng(a.seed)
    val_games = set(rng.choice(games, max(1, int(len(games) * a.val_frac)), replace=False))
    boxes = {(r.video, r.label, int(r.frame)): (r.left, r.top, r.width, r.height)
             for r in df.itertuples()}
    by_video: dict[str, list] = {}
    for s in samples:
        by_video.setdefault(s[0], []).append(s)
    X = {"train": [], "val": []}
    Y = {"train": [], "val": []}
    for vi, (video, ss) in enumerate(sorted(by_video.items())):
        need = {f + d for _, _, f, _ in ss for d in range(-(T // 2), T // 2 + 1)}
        frames = {}
        cap = cv2.VideoCapture(str(RAW / "train" / video))
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            i += 1  # labels are 1-based
            if i in need:
                frames[i] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        split = "val" if video.split("_")[0] in val_games else "train"
        for _, label, f, y in ss:
            centre = boxes.get((video, label, f))
            if centre is None:
                continue
            clip = []
            for d in range(-(T // 2), T // 2 + 1):
                g = frames.get(f + d)
                if g is None:
                    break
                clip.append(crop(g, boxes.get((video, label, f + d), centre)))
            if len(clip) == T:
                X[split].append(np.stack(clip))
                Y[split].append(y)
        print(f"[{vi + 1}/{len(by_video)}] {video}: {len(ss)} samples", flush=True)
    for split in ("train", "val"):
        np.savez_compressed(out / f"{split}.npz", x=np.array(X[split], np.uint8),
                            y=np.array(Y[split], np.int64))
    meta = {"val_games": sorted(val_games), "n_train": len(Y["train"]),
            "n_val": len(Y["val"]), "pos_train": int(np.sum(Y["train"])),
            "pos_val": int(np.sum(Y["val"])), "T": T, "size": S}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


def make_model():
    import torch.nn as nn
    from torchvision.models.video import r2plus1d_18

    m = r2plus1d_18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def to_tensor(x):
    """uint8 (B, T, H, W) -> float (B, 3, T, H, W), normalised."""
    import torch

    x = torch.as_tensor(x).float().div_(255.0).sub_(0.45).div_(0.225)
    return x.unsqueeze(1).expand(-1, 3, -1, -1, -1).contiguous()


def train(a):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = np.load(Path(a.data) / "train.npz"), np.load(Path(a.data) / "val.npz")
    xt, yt, xv, yv = tr["x"], tr["y"], va["x"], va["y"]
    m = make_model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    pos_w = torch.tensor([(yt == 0).sum() / max((yt == 1).sum(), 1)], device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, rng = -1.0, np.random.default_rng(0)
    for ep in range(a.epochs):
        m.train()
        idx = rng.permutation(len(yt))
        tot = 0.0
        for i in range(0, len(idx), a.batch):
            b = idx[i:i + a.batch]
            x = xt[b]
            if rng.random() < 0.5:
                x = x[:, :, :, ::-1]  # horizontal flip
            x = to_tensor(np.ascontiguousarray(x)).to(dev)
            y = torch.as_tensor(yt[b], dtype=torch.float32, device=dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = lossf(m(x).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        sched.step()
        p = predict(m, xv, dev)
        ap = average_precision(yv, p)
        rec = float(((p >= 0.5) & (yv == 1)).sum() / max((yv == 1).sum(), 1))
        print(f"epoch {ep + 1}: loss {tot / len(yt):.4f}  val AP {ap:.3f}  recall@0.5 {rec:.3f}",
              flush=True)
        if ap > best:
            best = ap
            torch.save(m.state_dict(), out / "best.pt")
    (out / "metrics.json").write_text(json.dumps({"val_ap": best, "epochs": a.epochs}))


def predict(m, x, dev, bs=64):
    import torch

    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.sigmoid(m(to_tensor(x[i:i + bs]).to(dev))).squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def average_precision(y, p):
    o = np.argsort(-p)
    y = np.asarray(y)[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def export(a):
    import torch

    m = make_model()
    m.load_state_dict(torch.load(a.weights, map_location="cpu"))
    m.eval()
    x = torch.zeros(1, 3, T, S, S)
    w = Path(a.weights)
    torch.jit.trace(m, x).save(str(w.with_suffix(".ts.pt")))
    torch.onnx.export(m, x, str(w.with_suffix(".onnx")), input_names=["clip"],
                      output_names=["logit"], opset_version=17, dynamo=False)
    print(f"wrote {w.with_suffix('.ts.pt')} and {w.with_suffix('.onnx')}")


def load_classifier(path):
    """Callable: crops uint8 (9, 96, 96) -> impact probability. TorchScript (.ts.pt) or
    a state dict (.pt)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = str(path)
    if p.endswith(".ts.pt"):
        m = torch.jit.load(p, map_location=dev)
    else:
        m = make_model()
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m = m.to(dev)
    m.eval()

    def f(crops):
        with torch.no_grad():
            x = to_tensor(np.asarray(crops, np.uint8)[None]).to(dev)
            return float(torch.sigmoid(m(x)).squeeze())

    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(ROOT / "data/impact_clips"))
    b.add_argument("--neg-per-pos", type=int, default=3)
    b.add_argument("--val-frac", type=float, default=0.2)
    b.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(ROOT / "data/impact_clips"))
    t.add_argument("--out", default=str(ROOT / "runs/impact"))
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    e = sub.add_parser("export")
    e.add_argument("--weights", default=str(ROOT / "runs/impact/best.pt"))
    a = ap.parse_args()
    {"build": build, "train": train, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
