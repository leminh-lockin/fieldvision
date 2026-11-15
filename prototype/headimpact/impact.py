"""Per-track kinematics, candidate triggers and risk scoring.

Timeline per track (all on the capture clock, frame-indexed per camera):
  pose (per frame, may be unknown) -> fixed-lag smoother (lag ~250 ms) -> smoothed q
  -> omega_t = Log(q_t^-1 ⊗ q_t+1)/dt -> |omega|, delta-omega (30 ms after - 30 ms before)
  box centres -> linear spike: change of image velocity in helmet widths / s (line fits)
  other tracks' boxes -> proximity (overlap or centres within 1.2 widths)

Candidate triggers (any one opens a candidate; a candidate closes `post_window_s` later):
  rotation   max |omega| > T_omega or delta-omega > T_domega
  linear     dv > T_dv
  contact    proximity while dv > contact.T_dv
  lost       proximity while orientation unknown (never silently dropped: Medium)
  (a proximity onset with no trigger is still logged, as Low)
Null thresholds switch their trigger off.

Scoring (`score`) maps a closed candidate + optional classifier score to high/medium/low.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import quat
from .config import Thresholds
from .smoother import FixedLagSmoother


@dataclass
class Candidate:
    camera: str
    track_id: int
    helmet_id: int | None
    t_open_ns: int
    t_impact_ns: int
    t_decided_ns: int  # capture time of the frame on which the decision was made
    triggers: list[str]
    peak_omega: float | None
    delta_omega: float | None
    dv_widths_s: float | None
    contact: bool
    lost_orientation: bool
    orientation_quality: str  # e.g. "2_tags", "1_tag", "unknown"
    tag_ids: tuple[int, ...]
    other_track: int | None = None
    classifier_score: float | None = None
    level: str | None = None
    crops: list | None = field(default=None, repr=False)


@dataclass
class _Frame:
    k: int
    t_ns: int
    box: np.ndarray
    pose_valid: bool
    n_tags: int
    tag_ids: tuple
    prox: bool = False
    other: int | None = None
    q: np.ndarray | None = None  # smoothed
    w: np.ndarray | None = None  # omega over (k, k+1)
    smoothed: bool = False


def _fit_slope(t, y):
    tc = t - t.mean()
    d = (tc**2).sum()
    if d <= 0:
        return None
    return (tc[:, None] * (y - y.mean(0))).sum(0) / d


class TrackKinematics:
    def __init__(self, camera, track_id, fps, thr: Thresholds, kin: dict):
        self.camera, self.track_id, self.fps = camera, track_id, fps
        self.thr = thr
        self.sm = FixedLagSmoother(**{"lag_s": 0.25, **kin, "fps": fps})
        self.frames: dict[int, _Frame] = {}
        self.t2k: dict[int, int] = {}
        self.order: deque[int] = deque()
        self.eval_k: int | None = None  # next frame to evaluate
        self.n_d = max(1, round(thr.get("rotation.delta_window_s", 0.03) * fps))
        self.n_fit = max(2, round(thr.get("linear.fit_window_s", 0.05) * fps))
        self.n_ex = round(thr.get("linear.exclude_s", 0.01) * fps)
        self.n_win = max(1, round(thr.get("rotation.window_s", 0.1) * fps))
        self.n_post = max(1, round(thr.get("decision.post_window_s", 0.3) * fps))
        self.metrics: dict[int, dict] = {}
        self.open: dict | None = None
        self.helmet_id = None
        self.last_k = -1
        self.smoothed_k = -1
        self.keep = int(2.5 * fps)
        self.max_w = float(kin.get("max_omega_rad_s", 120.0))  # faster = not physical
        self.on_omega = None  # callback(track, frame_k, frame_k+1) when omega is known

    # -- input ---------------------------------------------------------------------------
    def add(self, k, t_ns, box, pose, prox, other):
        f = _Frame(k, t_ns, np.asarray(box, float), pose is not None and pose.valid,
                   pose.n_tags if pose is not None else 0,
                   pose.tag_ids if pose is not None else (), prox, other)
        self.frames[k] = f
        self.t2k[t_ns] = k
        self.order.append(k)
        self.last_k = k
        if self.eval_k is None:
            self.eval_k = k
        if pose is not None and pose.helmet_id is not None:
            self.helmet_id = pose.helmet_id
        t = t_ns * 1e-9
        out = self.sm.push(t, pose.q if f.pose_valid else None,
                           pose.cov_rot if f.pose_valid else None)
        self._absorb(out)

    def finish(self):
        self._absorb(self.sm.flush())
        for k in list(self.frames):  # frames the smoother never emitted: unknown
            self.frames[k].smoothed = True
        self.smoothed_k = self.last_k

    def _absorb(self, samples):
        for s in samples:
            k = self.t2k.get(round(s.t * 1e9))
            if k is None:
                # float round trip; find nearest
                k = min(self.t2k.items(), key=lambda kv: abs(kv[0] - s.t * 1e9))[1]
            f = self.frames[k]
            f.q = s.q
            f.smoothed = True
            self.smoothed_k = max(self.smoothed_k, k)
            p = self.frames.get(k - 1)
            if p is not None and p.q is not None and f.q is not None:
                q1 = quat.same_hemisphere(f.q, p.q)
                p.w = quat.log(quat.mul(quat.conj(p.q), q1)) / ((f.t_ns - p.t_ns) * 1e-9)
                if self.on_omega is not None:
                    self.on_omega(self, p, f)

    # -- evaluation ----------------------------------------------------------------------
    def _ready(self, k):
        # Smoothed output arrives in order, so "smoothed up to `need`" is enough; the frame
        # `need` itself may be missing (the tracker dropped the helmet for a few frames).
        need = k + max(self.n_d + 1, self.n_fit + self.n_ex)
        return self.smoothed_k >= need or self._done

    _done = False

    def _metric(self, k):
        fr = self.frames
        f = fr[k]
        m = {"t_ns": f.t_ns, "w": None, "dw": None, "dv": None, "prox": f.prox,
             "known": f.q is not None, "other": f.other}
        run, j = 0, k
        while j in fr and fr[j].q is None and run < 1000:
            run, j = run + 1, j - 1
        m["unknown_run"] = run
        if f.w is not None and np.linalg.norm(f.w) <= self.max_w:
            m["w"] = float(np.linalg.norm(f.w))
        def ok(j):
            return j in fr and fr[j].w is not None and np.linalg.norm(fr[j].w) <= self.max_w

        before = [fr[j].w for j in range(k - self.n_d, k) if ok(j)]
        after = [fr[j].w for j in range(k, k + self.n_d) if ok(j)]
        if len(before) * 2 >= self.n_d and len(after) * 2 >= self.n_d:
            m["dw"] = float(np.linalg.norm(np.mean(after, 0) - np.mean(before, 0)))
        bk = [j for j in range(k - self.n_ex - self.n_fit, k - self.n_ex + 1) if j in fr]
        ak = [j for j in range(k + self.n_ex, k + self.n_ex + self.n_fit + 1) if j in fr]
        if len(bk) >= 3 and len(ak) >= 3:
            def cw(js):
                b = np.array([fr[j].box for j in js])
                return (np.array([fr[j].t_ns for j in js]) * 1e-9,
                        np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2],
                        np.median(b[:, 2] - b[:, 0]))
            tb, cb, wb = cw(bk)
            ta, ca, wa = cw(ak)
            vb, va = _fit_slope(tb, cb), _fit_slope(ta, ca)
            if vb is not None and va is not None:
                m["dv"] = float(np.linalg.norm(va - vb) / max(0.5 * (wa + wb), 1.0))
        return m

    def _triggers(self, m, prev_prox):
        T = self.thr
        tr = []
        t_om, t_dom = T.get("rotation.T_omega_rad_s"), T.get("rotation.T_domega_rad_s")
        if (t_om is not None and m["w"] is not None and m["w"] > t_om) or (
            t_dom is not None and m["dw"] is not None and m["dw"] > t_dom
        ):
            tr.append("rotation")
        t_dv = T.get("linear.T_dv_widths_per_s")
        if t_dv is not None and m["dv"] is not None and m["dv"] > t_dv:
            tr.append("linear")
        t_cdv = T.get("contact.T_dv_widths_per_s")
        if m["prox"] and t_cdv is not None and m["dv"] is not None and m["dv"] > t_cdv:
            tr.append("contact")
        n_lost = T.get("lost_orientation.min_unknown_frames")  # null = rule off (no tags)
        if m["prox"] and n_lost is not None and m["unknown_run"] >= n_lost:
            tr.append("lost_orientation")
        if m["prox"] and not prev_prox and not tr:
            tr.append("proximity")  # logged as Low unless something else fires
        return tr

    def evaluate(self, done=False) -> list[Candidate]:
        self._done = done
        out = []
        while self.eval_k is not None and self.eval_k <= self.last_k and self._ready(self.eval_k):
            k = self.eval_k
            if k in self.frames:
                self.metrics[k] = self._metric(k)
                prev = self.metrics.get(k - 1)
                trig = self._triggers(self.metrics[k], prev["prox"] if prev else False)
                if self.open is None and trig:
                    self.open = {"k0": k, "triggers": set(trig)}
                elif self.open is not None:
                    self.open["triggers"].update(t for t in trig if t != "proximity")
                if self.open is not None and k - self.open["k0"] >= self.n_post:
                    out.append(self._close(k))
                    self.open = None
            self.eval_k += 1
        if done and self.open is not None:
            out.append(self._close(self.last_k))
            self.open = None
        self._prune()
        return out

    def _close(self, k_dec):
        k0 = self.open["k0"]
        trig = sorted(self.open["triggers"])
        if "proximity" in trig and len(trig) > 1:
            trig.remove("proximity")
        ks = [j for j in range(k0 - self.n_win, k_dec + 1) if j in self.metrics]
        ms = [self.metrics[j] for j in ks]
        ws = [m["w"] for m in ms if m["w"] is not None]
        # impact time: largest delta-omega; else largest dv; else the opening frame
        k_imp = k0
        dws = [(m["dw"], j) for m, j in zip(ms, ks, strict=True) if m["dw"] is not None]
        dvs = [(m["dv"], j) for m, j in zip(ms, ks, strict=True) if m["dv"] is not None]
        if dws and "rotation" in trig:
            k_imp = max(dws)[1]
        elif dvs and ({"linear", "contact"} & set(trig)):
            k_imp = max(dvs)[1]
        mi = self.metrics.get(k_imp, {})
        near = [self.frames[j] for j in range(k_imp - 2, k_imp + 3) if j in self.frames]
        valid = [f for f in near if f.pose_valid]
        nt = max((f.n_tags for f in valid), default=0)
        qual = "unknown" if not valid else (f"{nt}_tags" if nt > 1 else "1_tag")
        tag_ids = tuple(sorted({t for f in near for t in f.tag_ids}))
        others = [m["other"] for m in ms if m["other"] is not None]
        return Candidate(
            camera=self.camera, track_id=self.track_id, helmet_id=self.helmet_id,
            t_open_ns=self.frames[k0].t_ns, t_impact_ns=self.frames[k_imp].t_ns,
            t_decided_ns=self.frames[self.last_k].t_ns,
            triggers=trig,
            peak_omega=max(ws) if ws else None,
            delta_omega=mi.get("dw"),
            dv_widths_s=max(dvs)[0] if dvs else None,
            contact=any(m["prox"] for m in ms),
            lost_orientation="lost_orientation" in trig,
            orientation_quality=qual,
            tag_ids=tag_ids,
            other_track=max(set(others), key=others.count) if others else None,
        )

    def _prune(self):
        while self.order and self.order[0] < self.last_k - self.keep:
            k = self.order.popleft()
            f = self.frames.pop(k, None)
            if f is not None:
                self.t2k.pop(f.t_ns, None)
            self.metrics.pop(k, None)


def proximity(boxes: dict[int, np.ndarray], k_widths: float = 1.2) -> dict[int, int | None]:
    """track -> the nearest other track in contact (overlap, or centres within k widths)."""
    ids = list(boxes)
    res = dict.fromkeys(ids)
    best = {i: np.inf for i in ids}
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            A, B = boxes[ids[a]], boxes[ids[b]]
            overlap = min(A[2], B[2]) > max(A[0], B[0]) and min(A[3], B[3]) > max(A[1], B[1])
            ca = np.array([(A[0] + A[2]) / 2, (A[1] + A[3]) / 2])
            cb = np.array([(B[0] + B[2]) / 2, (B[1] + B[3]) / 2])
            w = 0.5 * ((A[2] - A[0]) + (B[2] - B[0]))
            d = np.linalg.norm(ca - cb)
            if overlap or d <= k_widths * w:
                for i, j in ((ids[a], ids[b]), (ids[b], ids[a])):
                    if d < best[i]:
                        best[i], res[i] = d, j
    return res


def score(c: Candidate, thr: Thresholds) -> str:
    """High / medium / low (spec 'Scoring' table)."""
    t_high = thr.get("rotation.T_high_rad_s")
    t_pos = thr.get("classifier.T_positive")
    t_neg = thr.get("classifier.T_negative")
    rot = "rotation" in c.triggers
    if t_high is not None and c.peak_omega is not None and c.peak_omega > t_high:
        return "high"
    cls_pos = c.classifier_score is not None and t_pos is not None and c.classifier_score >= t_pos
    if rot and c.contact and cls_pos:
        return "high"
    if c.lost_orientation:
        return "medium"  # never downgraded
    if set(c.triggers) & {"rotation", "linear", "contact"}:
        if c.classifier_score is not None and t_neg is not None and c.classifier_score < t_neg:
            return "low"
        return "medium"
    return "low"


class KinematicsEngine:
    """All tracks of one camera."""

    def __init__(self, camera: str, fps: float, thr: Thresholds, kin: dict):
        self.camera, self.fps, self.thr, self.kin = camera, fps, thr, kin
        self.tracks: dict[int, TrackKinematics] = {}
        self.k = -1
        self.k_widths = thr.get("contact.centre_distance_widths", 1.2)
        self.on_omega = None

    def update(self, t_ns: int, boxes: dict[int, np.ndarray], poses: dict) -> list[Candidate]:
        self.k += 1
        prox = proximity(boxes, self.k_widths)
        out = []
        for tid, box in boxes.items():
            tk = self.tracks.get(tid)
            if tk is None:
                tk = self.tracks[tid] = TrackKinematics(self.camera, tid, self.fps, self.thr,
                                                        self.kin)
                tk.on_omega = self.on_omega
            tk.add(self.k, t_ns, box, poses.get(tid), prox[tid] is not None, prox[tid])
            out += tk.evaluate()
        # tracks that disappeared: finish them after their lag window
        for tid in [t for t in self.tracks if t not in boxes]:
            tk = self.tracks[tid]
            if self.k - tk.last_k > 2:
                tk.finish()
                out += tk.evaluate(done=True)
                del self.tracks[tid]
        return out

    def finish(self) -> list[Candidate]:
        out = []
        for tk in self.tracks.values():
            tk.finish()
            out += tk.evaluate(done=True)
        self.tracks.clear()
        return out
