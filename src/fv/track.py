"""Helmet tracking with Ultralytics' built-in ByteTrack, plus ID-continuity checks.

Tracking itself is `model.track(frame, persist=True, tracker=<ByteTrack yaml>)`; nothing
here reimplements association. The default config is configs/bytetrack_helmet.yaml (stock
ByteTrack, tuned settings and the comparison behind them). `track_buffer` is in FRAMES (30 by
default = 0.5 s at 60 fps): a track lost for longer than that comes back with a new ID.

`id_continuity` scores the tracker against identity labels (the Kaggle video labels name
each player's helmet, e.g. H23/V77, on every frame): ID switches, and whether the same
track ID resumes after a gap in which the tracker lost the helmet (occlusion or a missed
detection).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from fv.evaluate import iou_matrix

DEFAULT_TRACKER = str(Path(__file__).resolve().parents[2] / "configs/bytetrack_helmet.yaml")


@dataclass
class Track:
    id: int
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)  # xyxy pixels
    conf: list[float] = field(default_factory=list)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.asarray(self.frames), np.asarray(self.boxes, float), np.asarray(self.conf)


@dataclass
class VideoMeta:
    fps: float
    width: int
    height: int
    n_frames: int = 0


def iter_frames(path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_number, BGR image); frames numbered from 1 like the Kaggle labels."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            i += 1
            yield i, frame
    finally:
        cap.release()


def video_meta(path) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    meta = VideoMeta(
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return meta


def track_video(
    model,
    path,
    conf: float = 0.1,
    imgsz: int = 960,
    tracker: str = DEFAULT_TRACKER,
    device="0",
    half: bool = True,
) -> tuple[dict[int, Track], VideoMeta]:
    """Run ByteTrack over a video. Returns {track_id: Track} and video metadata.

    `conf` is the detector threshold BEFORE the tracker. It should be at or below
    ByteTrack's track_low_thresh (0.1) so its second, low-score association stage sees the
    weak detections of partly occluded helmets.
    """
    meta = video_meta(path)
    # A fresh tracker per video: persist=True would otherwise carry IDs across videos.
    if getattr(model, "predictor", None) is not None and hasattr(model.predictor, "trackers"):
        del model.predictor.trackers
    tracks: dict[int, Track] = {}
    n = 0
    for n, frame in iter_frames(path):
        r = model.track(
            frame,
            persist=True,
            tracker=tracker,
            conf=conf,
            imgsz=imgsz,
            device=device,
            half=half,
            verbose=False,
        )[0]
        if r.boxes is None or r.boxes.id is None:
            continue
        ids = r.boxes.id.int().cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        for tid, b, c in zip(ids, xyxy, cf, strict=True):
            t = tracks.setdefault(int(tid), Track(int(tid)))
            t.frames.append(n)
            t.boxes.append(b)
            t.conf.append(float(c))
    meta.n_frames = n
    return tracks, meta


def frame_index(tracks: dict[int, Track]) -> dict[int, list[tuple[int, np.ndarray]]]:
    """{frame: [(track_id, box), ...]}"""
    out: dict[int, list] = {}
    for t in tracks.values():
        for f, b in zip(t.frames, t.boxes, strict=True):
            out.setdefault(f, []).append((t.id, np.asarray(b)))
    return out


GAP_BUCKETS = ((1, 5), (6, 15), (16, 30), (31, 10**9))


def id_continuity(
    tracks: dict[int, Track],
    gt: dict[str, dict[int, np.ndarray]],
    iou_thr: float = 0.3,
) -> dict:
    """Score track IDs against identity labels.

    gt: {player_label: {frame: xyxy}}. For each labelled player and frame, the matched track
    is the best-IoU track box (>= iou_thr). Reports:
      - id_switches: matched track ID changes between consecutive matched frames
      - gaps: runs of labelled frames with no matching track, bounded by matches on both
        sides, bucketed by length; `survived` = same ID before and after the gap
    """
    by_frame = frame_index(tracks)
    switches = 0
    matched = total = 0
    gaps = {f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}": [0, 0] for lo, hi in GAP_BUCKETS}
    examples = []
    for label, frames in gt.items():
        seq = []
        for f in sorted(frames):
            total += 1
            cands = by_frame.get(f, [])
            tid = None
            if cands:
                ious = iou_matrix(frames[f][None, :], np.stack([b for _, b in cands]))[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    tid = cands[j][0]
                    matched += 1
            seq.append((f, tid))
        last_id, last_f, gap_start = None, None, None
        for f, tid in seq:
            if tid is None:
                if last_id is not None and gap_start is None:
                    gap_start = f
                continue
            if last_id is not None:
                if gap_start is not None:
                    length = f - last_f - 1
                    for (lo, hi), key in zip(GAP_BUCKETS, gaps, strict=True):
                        if lo <= length <= hi:
                            gaps[key][0] += 1
                            gaps[key][1] += int(tid == last_id)
                    if tid == last_id and length >= 5:
                        examples.append(
                            {
                                "label": label,
                                "track_id": tid,
                                "last_seen": last_f,
                                "resumed": f,
                                "gap_frames": length,
                            }
                        )
                elif tid != last_id:
                    switches += 1
                if gap_start is not None and tid != last_id:
                    switches += 1
            last_id, last_f, gap_start = tid, f, None
    return {
        "players": len(gt),
        "labelled_boxes": total,
        "matched_boxes": matched,
        "coverage": matched / total if total else float("nan"),
        "id_switches": switches,
        "gaps": {k: {"n": n, "same_id_after": s} for k, (n, s) in gaps.items()},
        "survived_gap_examples": sorted(examples, key=lambda e: -e["gap_frames"])[:10],
    }
