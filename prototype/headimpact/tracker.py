"""ByteTrack (Zhang et al. 2022), time-based, for helmets.

Same algorithm as the reference implementation (two-stage association: high-score
detections first, then low-score ones against the still-unmatched tracks; new tracks only
from high-score leftovers; lost tracks kept `track_buffer_s`), with two changes for this
pipeline:
- the Kalman filter steps by real time (capture timestamps), not frame count, so the
  detector can run every Nth frame;
- `predict(t)` returns boxes at any time WITHOUT changing state, so the pose path gets a box
  for every frame while the detector runs on a subset (frames are dropped only for the
  detector, never for pose).
The C++ runtime (runtime/track/bytetrack.cpp) ports this file; it assigns greedily by
descending IoU instead of the Hungarian solver (same result for separated helmets).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xyxy boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m):
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBox:
    """Constant-velocity Kalman filter on (cx, cy, a, h); noise scaled by box height."""

    std_pos = 1.0 / 20
    std_vel = 1.0 / 160

    def __init__(self, box, t):
        z = xyxy_to_xyah(box)
        self.x = np.concatenate([z, np.zeros(4)])
        h = z[3]
        v = 1.0 / self.REF_DT  # reference stds are per 30 fps frame; velocities are per second
        s = [2 * self.std_pos * h, 2 * self.std_pos * h, 1e-2, 2 * self.std_pos * h,
             10 * self.std_vel * h * v, 10 * self.std_vel * h * v, 1e-5, 10 * self.std_vel * h * v]
        self.P = np.diag(np.square(s))
        self.t = t

    REF_DT = 1 / 30  # ByteTrack's noise constants are per frame of 30 fps video

    def _FQ(self, dt, h):
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        k = dt / self.REF_DT  # random-walk variance grows linearly with elapsed time
        v = 1.0 / self.REF_DT
        q = [self.std_pos * h, self.std_pos * h, 1e-2, self.std_pos * h,
             self.std_vel * h * v, self.std_vel * h * v, 1e-5, self.std_vel * h * v]
        return F, np.diag(np.square(q)) * max(k, 1e-3)

    def predicted(self, t):
        dt = t - self.t
        F, Q = self._FQ(dt, self.x[3])
        return F @ self.x, F @ self.P @ F.T + Q

    def predict(self, t):
        self.x, self.P = self.predicted(t)
        self.t = t

    def update(self, box):
        z = xyxy_to_xyah(box)
        h = self.x[3]
        R = np.diag(np.square([self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h]))
        H = np.zeros((4, 8))
        H[:, :4] = np.eye(4)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(8) - K @ H) @ self.P


@dataclass
class STrack:
    track_id: int
    kf: KalmanBox
    score: float
    state: str = "tracked"  # tracked | lost | removed
    t_last: float = 0.0
    hits: int = 1
    activated: bool = False
    helmet_votes: dict = field(default_factory=dict)

    @property
    def box(self):
        return xyah_to_xyxy(self.kf.x)

    def box_at(self, t):
        return xyah_to_xyxy(self.kf.predicted(t)[0])

    @property
    def helmet_id(self):
        if not self.helmet_votes:
            return None
        hid, n = max(self.helmet_votes.items(), key=lambda kv: kv[1])
        return hid if n >= 2 or len(self.helmet_votes) == 1 else None


class ByteTracker:
    def __init__(
        self,
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        match_thresh=0.9,
        track_buffer_s=1.0,
        min_hits=1,
        **_ignored,
    ):
        self.high = track_high_thresh
        self.low = track_low_thresh
        self.new = new_track_thresh
        self.match = match_thresh
        self.buffer_s = track_buffer_s
        self.min_hits = min_hits
        self.tracks: list[STrack] = []
        self._next = 1
        self.t = None
        # (t, [(track_id, x, P, t_kf)]) after each update: the pose path may be BEHIND the
        # detector (threaded mode), and must predict from the state at or before its frame.
        self.history: deque = deque(maxlen=256)

    def _assign(self, tracks, boxes, thresh):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        cost = 1 - iou(np.array([tr.box for tr in tracks]), boxes)
        r, c = linear_sum_assignment(cost)
        m = [(i, j) for i, j in zip(r, c, strict=True) if cost[i, j] <= thresh]
        mi = {i for i, _ in m}
        mj = {j for _, j in m}
        return m, [i for i in range(len(tracks)) if i not in mi], \
            [j for j in range(len(boxes)) if j not in mj]

    def update(self, boxes: np.ndarray, scores: np.ndarray, t: float) -> list[STrack]:
        """One detector frame at time t (s). Returns active (confirmed) tracks."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        self.t = t
        for tr in self.tracks:
            tr.kf.predict(t)
        hi = scores >= self.high
        lo = (scores >= self.low) & ~hi
        pool = [tr for tr in self.tracks if tr.state in ("tracked", "lost")]
        m1, um_t, um_d = self._assign(pool, boxes[hi], self.match)
        hi_idx = np.flatnonzero(hi)
        for i, j in m1:
            self._hit(pool[i], boxes[hi_idx[j]], scores[hi_idx[j]], t)
        remain = [pool[i] for i in um_t if pool[i].state == "tracked"]
        lo_idx = np.flatnonzero(lo)
        m2, um_t2, _ = self._assign(remain, boxes[lo_idx], 0.5)
        for i, j in m2:
            self._hit(remain[i], boxes[lo_idx[j]], scores[lo_idx[j]], t)
        for i in um_t2:
            remain[i].state = "lost"
        for i in um_t:
            if pool[i].state == "lost" and t - pool[i].t_last > self.buffer_s:
                pool[i].state = "removed"
        for j in um_d:
            k = hi_idx[j]
            if scores[k] >= self.new:
                tr = STrack(self._next, KalmanBox(boxes[k], t), float(scores[k]), t_last=t)
                tr.activated = self.min_hits <= 1
                self._next += 1
                self.tracks.append(tr)
        self.tracks = [tr for tr in self.tracks if tr.state != "removed"]
        self.history.append((t, [(tr.track_id, tr.kf.x.copy(), tr.kf.P.copy(), tr.kf.t)
                                 for tr in self.active()]))
        return self.active()

    def _hit(self, tr, box, score, t):
        tr.kf.update(box)
        tr.score = float(score)
        tr.state = "tracked"
        tr.t_last = t
        tr.hits += 1
        if tr.hits >= self.min_hits:
            tr.activated = True

    def active(self):
        return [tr for tr in self.tracks if tr.state == "tracked" and tr.activated]

    def predict(self, t: float) -> list[tuple[int, np.ndarray]]:
        """Boxes of active tracks at time t, without changing the tracker: propagated from
        the latest detector update at or before t (never extrapolated backwards)."""
        if not self.history or self.history[-1][0] <= t:
            return [(tr.track_id, tr.box_at(t)) for tr in self.active()]
        snap = None
        for ts, s in reversed(self.history):
            if ts <= t:
                snap = s
                break
        if snap is None:
            snap = self.history[0][1]
        out = []
        for tid, x, P, tk in snap:
            kf = KalmanBox.__new__(KalmanBox)
            kf.x, kf.P, kf.t = x, P, tk
            out.append((tid, xyah_to_xyxy(kf.predicted(t)[0])))
        return out

    def get(self, track_id):
        for tr in self.tracks:
            if tr.track_id == track_id:
                return tr
        return None
