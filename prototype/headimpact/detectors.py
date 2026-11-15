"""Helmet detectors behind one interface: detect(gray_or_bgr, t_ns) -> (boxes xyxy, scores).

ultralytics  YOLO26n/s (.pt for prototyping, .engine = TensorRT on the Jetson; Ultralytics
             loads both). The NFL-trained helmet model of this repo works here too.
tags         no learned model: full-frame AprilTag detection, one box per helmet sized from
             the tag map. For the bench (one or two tagged helmets, clean background) and as a
             fallback while the detector is not yet validated on your footage.
oracle       ground-truth boxes from a synthetic session's truth.json (tests only).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import REPO, TagMap
from .tags import TagDetector


class UltralyticsDetector:
    def __init__(self, weights, imgsz=640, conf=0.1, half=True, device=None, **_ignored):
        from ultralytics import YOLO

        w = Path(weights)
        if not w.is_absolute():
            w = REPO / w
        self.model = YOLO(str(w))
        self.imgsz, self.conf, self.half = imgsz, conf, half
        if device is None:
            import torch

            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device

    def detect(self, img, t_ns=None):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, half=self.half,
                               device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


class TagSeedDetector:
    def __init__(self, tagmap: TagMap, tag_detector: TagDetector | None = None, **_ignored):
        self.tm = tagmap
        self.det = tag_detector or TagDetector(upsample_below_px=0)
        # helmet radius and tag size from the map: box half-width = tag_px * ratio
        r = max(np.linalg.norm(c, axis=1).max() for c in tagmap.corners.values())
        self.ratio = r / tagmap.tag_size_m

    def detect(self, img, t_ns=None):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        groups: dict[int, list] = {}
        for d in self.det.detect(gray):
            h = self.tm.helmet_of.get(d.tag_id)
            if h is not None:
                groups.setdefault(h, []).append(d)
        boxes, scores = [], []
        for ds in groups.values():
            pts = np.concatenate([d.corners for d in ds])
            side = max(np.linalg.norm(d.corners[0] - d.corners[2]) / np.sqrt(2) for d in ds)
            c = np.mean([d.center for d in ds], axis=0)
            half = side * self.ratio * 1.05
            x0, y0 = np.minimum(pts.min(0), c - half)
            x1, y1 = np.maximum(pts.max(0), c + half)
            boxes.append([x0, y0, x1, y1])
            scores.append(min(1.0, 0.5 + 0.1 * len(ds)))
        return np.array(boxes, float).reshape(-1, 4), np.array(scores, float)


class OracleDetector:
    def __init__(self, session_dir, jitter_px=0.0, seed=0, **_ignored):
        truth = json.loads((Path(session_dir) / "truth.json").read_text())
        self.by_t = {f["t_ns"]: [h["box"] for h in f["helmets"]] for f in truth["frames"]}
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter_px

    def detect(self, img, t_ns=None):
        b = np.array(self.by_t.get(int(t_ns), []), float).reshape(-1, 4)
        if self.jitter:
            b = b + self.rng.normal(0, self.jitter, b.shape)
        return b, np.full(len(b), 0.9)


def make_detector(cfg: dict, tagmap: TagMap, session_dir=None):
    backend = cfg.get("backend", "ultralytics")
    if backend in ("ultralytics", "tensorrt"):
        return UltralyticsDetector(**cfg)
    if backend == "tags":
        return TagSeedDetector(tagmap)
    if backend == "oracle":
        return OracleDetector(session_dir, **cfg)
    raise ValueError(f"unknown detector backend {backend}")
