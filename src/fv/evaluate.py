"""Recall-first detector evaluation: greedy IoU matching, recall by helmet width."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Width buckets in pixels at the source resolution: [lo, hi).
WIDTH_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<20", 0, 20),
    ("20-40", 20, 40),
    ("40-80", 40, 80),
    (">80", 80, float("inf")),
    (">30", 30 + 1e-6, float("inf")),  # acceptance criterion: strictly wider than 30 px
)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (N,4) and b (M,4) -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Per-GT matched prediction score (-1 if unmatched); see `match_both`."""
    return match_both(gt, pred, scores, iou_thr)[0]


def match_both(
    gt: np.ndarray, pred: np.ndarray, scores: np.ndarray, iou_thr: float
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy, highest score first, one prediction per GT.

    Returns (per-GT matched score or -1, per-prediction matched flag). Because each
    prediction picks its best free GT in score order, the matching at any confidence
    threshold t is the prefix of predictions with score >= t: `matched_score >= t` is
    exactly the TP set at t, and a prediction's flag holds at every threshold it passes.
    """
    out = np.full(len(gt), -1.0)
    pred_tp = np.zeros(len(pred), bool)
    if len(gt) == 0 or len(pred) == 0:
        return out, pred_tp
    ious = iou_matrix(pred, gt)
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(out < 0, ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            out[j] = scores[i]
            pred_tp[i] = True
    return out, pred_tp


@dataclass
class Accumulator:
    """Collects per-GT matched scores and per-prediction TP flags over a dataset."""

    iou_thr: float = 0.5

    def __post_init__(self) -> None:
        self.gt_width: list[np.ndarray] = []
        self.gt_score: list[np.ndarray] = []
        self.pred_score: list[np.ndarray] = []
        self.pred_width: list[np.ndarray] = []
        self.pred_tp: list[np.ndarray] = []

    def add(self, gt: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> None:
        gt = np.asarray(gt, float).reshape(-1, 4)
        pred = np.asarray(pred, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        m, ptp = match_both(gt, pred, scores, self.iou_thr)
        # Labels store 6-decimal normalised coords, so a 20 px box decodes as 19.9994 px;
        # round so integer widths land in the intended bucket.
        self.gt_width.append(np.round(gt[:, 2] - gt[:, 0], 2))
        self.gt_score.append(m)
        self.pred_score.append(scores)
        self.pred_width.append(np.round(pred[:, 2] - pred[:, 0], 2))
        self.pred_tp.append(ptp)

    def _cat(self, xs: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(xs) if xs else np.zeros(0)

    def at(self, conf: float) -> dict:
        w, s = self._cat(self.gt_width), self._cat(self.gt_score)
        found = s >= conf
        n_pred = int((self._cat(self.pred_score) >= conf).sum())
        tp = int(found.sum())
        res = {
            "conf": conf,
            "n_gt": int(len(s)),
            "n_pred": n_pred,
            "tp": tp,
            "recall": tp / max(len(s), 1),
            "precision": tp / n_pred if n_pred else float("nan"),
            "by_width": {},
        }
        ps, pw = self._cat(self.pred_score), self._cat(self.pred_width)
        ptp = self._cat(self.pred_tp).astype(bool)
        keep = ps >= conf
        for name, lo, hi in WIDTH_BUCKETS:
            sel = (w >= lo) & (w < hi)
            n = int(sel.sum())
            psel = keep & (pw >= lo) & (pw < hi)
            npred = int(psel.sum())
            rec = float(found[sel].mean()) if n else float("nan")
            prec = float(ptp[psel].mean()) if npred else float("nan")
            f1 = 2 * prec * rec / (prec + rec) if n and npred and prec + rec > 0 else float("nan")
            res["by_width"][name] = {
                "n_gt": n,
                "recall": rec,
                "n_pred": npred,
                "precision": prec,  # by PREDICTED box width
                "f1": f1,
            }
        return res

    def best_conf(self, beta: float = 2.0, grid: np.ndarray | None = None) -> float:
        """Confidence maximising F-beta (beta=2 weights recall twice precision)."""
        grid = np.round(np.arange(0.05, 0.95, 0.01), 2) if grid is None else grid
        best, best_f = float(grid[0]), -1.0
        for c in grid:
            r = self.at(float(c))
            p, rc = r["precision"], r["recall"]
            if not np.isfinite(p) or p + rc == 0:
                continue
            f = (1 + beta**2) * p * rc / (beta**2 * p + rc)
            if f > best_f:
                best, best_f = float(c), f
        return best
