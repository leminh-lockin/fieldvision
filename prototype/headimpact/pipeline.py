"""The full runtime pipeline in Python: capture -> detector -> tracker -> pose pool ->
kinematics -> events, with the encoder branch beside it.

Two schedules, same stage objects:
- `run(source, threaded=True)`: the spec's process layout. Threads joined by bounded queues;
  the detector takes the LATEST frame (older ones are dropped and counted, the tracker
  predicts boxes for them), the pose path takes EVERY frame (never dropped: the capture
  thread blocks and an overload counter is raised instead).
- `run(source, threaded=False)`: deterministic, frame by frame; the detector runs on every
  `stride`-th frame. Used by replay / regression tests so results are reproducible.
"""

from __future__ import annotations

import csv
import json
import logging
import queue
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .clips import ClipBuilder, SegmentRecorder
from .config import CameraModel, TagMap, Thresholds
from .events import Clock, EventSink, Publisher
from .impact import KinematicsEngine
from .pose import PoseSolver
from .session import Frame, SessionRecorder
from .tags import TagDetector
from .tracker import ByteTracker

log = logging.getLogger(__name__)


class StageTimer:
    def __init__(self):
        self.ms = defaultdict(list)

    def add(self, name, dt_s):
        self.ms[name].append(dt_s * 1e3)

    def summary(self):
        out = {}
        for k, v in self.ms.items():
            a = np.asarray(v)
            out[k] = {"n": len(a), "mean_ms": round(float(a.mean()), 3),
                      "p50_ms": round(float(np.percentile(a, 50)), 3),
                      "p99_ms": round(float(np.percentile(a, 99)), 3),
                      "max_ms": round(float(a.max()), 3)}
        return out


class LatestSlot:
    """Single-element mailbox: put() overwrites (counted as a detector drop)."""

    def __init__(self):
        self.cv = threading.Condition()
        self.item = None
        self.dropped = 0
        self.closed = False

    def put(self, item):
        with self.cv:
            if self.item is not None:
                self.dropped += 1
            self.item = item
            self.cv.notify()

    def get(self):
        with self.cv:
            while self.item is None and not self.closed:
                self.cv.wait(0.1)
            it, self.item = self.item, None
            return it

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()


class Pipeline:
    def __init__(self, cfg: dict, cam: CameraModel, tagmap: TagMap, thr: Thresholds,
                 detector, out_dir, clock: Clock | None = None, record_dir=None,
                 classifier=None, n_cameras=1, write_clips=True, camera_name=None):
        self.cfg, self.cam, self.tagmap, self.thr = cfg, cam, tagmap, thr
        self.name = camera_name or cam.name
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.detector = detector
        self.stride = int(cfg.get("detector", {}).get("stride", 1))
        self.tracker = ByteTracker(**cfg.get("tracker", {}))
        at = dict(cfg.get("apriltag", {}))
        self.enlarge = float(at.get("crop_enlarge", 1.2))
        pose_cfg = cfg.get("pose", {})
        self.n_workers = int(pose_cfg.get("workers", 4))
        # one AprilTag detector per worker thread (the C detector is not re-entrant)
        self._tls = threading.local()
        self._at_cfg = at
        self.solver = PoseSolver(cam, tagmap, **pose_cfg)
        self.pool = ThreadPoolExecutor(self.n_workers, thread_name_prefix="pose")
        self.engine = KinematicsEngine(self.name, cam.fps, thr, cfg.get("kinematics", {}))
        self.clock = clock or Clock.now()
        ev = cfg.get("events", {})
        self.segments = self.clips = None
        if write_clips:
            self.segments = SegmentRecorder(self.out / "segments", cam.width, cam.height,
                                            cam.fps, ev.get("segment_s", 1.0),
                                            ev.get("keep_segments_s", 10.0))
            self.clips = ClipBuilder(self.segments, self.out / "clips", ev.get("clip_pre_s", 2.0),
                                     ev.get("clip_post_s", 2.0))
        self.pub = Publisher(**ev.get("mqtt", {}))
        self.classifier = classifier
        self.sink = EventSink(thr, self.clock, self.out / "events.sqlite", self.pub, self.clips,
                              classifier, n_cameras)
        self.recorder = None
        if record_dir:
            self.recorder = SessionRecorder(record_dir, self.name, cam.width, cam.height,
                                            cam.fps, cam.to_dict(),
                                            (self.clock.mono_ns, self.clock.wall_ns))
        self.prev_pose: dict[int, object] = {}
        self.crops: dict[int, deque] = {}
        self.timer = StageTimer()
        self.counters = defaultdict(int)
        self.events = []
        self._pose_f = open(self.out / "poses.csv", "w", newline="")
        self._pose_w = csv.writer(self._pose_f)
        self._pose_w.writerow(["t_capture_ns", "track_id", "helmet_id", "qw", "qx", "qy", "qz",
                               "tx", "ty", "tz", "reproj_err", "n_tags", "tag_ids", "status",
                               "x0", "y0", "x1", "y1"])
        self._sm_f = open(self.out / "smoothed.csv", "w", newline="")
        self._sm_w = csv.writer(self._sm_f)
        self._sm_w.writerow(["t0_ns", "t1_ns", "track_id", "helmet_id", "qw", "qx", "qy", "qz",
                             "wx", "wy", "wz"])
        self.engine.on_omega = self._write_omega
        self.unset = thr.unset()
        if self.unset:
            log.warning("thresholds %s unset -> those triggers are OFF: %s", thr.version,
                        ", ".join(self.unset))
        self.tracker_lock = threading.Lock()

    def _write_omega(self, tk, a, b):
        self._sm_w.writerow([a.t_ns, b.t_ns, tk.track_id, tk.helmet_id, *np.round(a.q, 7),
                             *np.round(a.w, 4)])

    # -- stages --------------------------------------------------------------------------
    def _tagdet(self):
        d = getattr(self._tls, "det", None)
        if d is None:
            d = self._tls.det = TagDetector(**self._at_cfg)
        return d

    def detect_and_track(self, f: Frame):
        t0 = time.perf_counter()
        boxes, scores = self.detector.detect(f.gray, f.t_ns)
        t1 = time.perf_counter()
        with self.tracker_lock:
            self.tracker.update(boxes, scores, f.t_ns * 1e-9)
        self.timer.add("detector", t1 - t0)
        self.timer.add("tracker", time.perf_counter() - t1)
        self.counters["detector_frames"] += 1

    def _pose_one(self, f: Frame, tid, box, hint):
        dets = self._tagdet().detect(f.gray, box, self.enlarge)
        return self.solver.solve(f.t_ns, tid, dets, self.prev_pose.get(tid), hint)

    def poses(self, f: Frame):
        t0 = time.perf_counter()
        with self.tracker_lock:
            tracks = self.tracker.predict(f.t_ns * 1e-9)
            hints = {tid: (self.tracker.get(tid).helmet_id if self.tracker.get(tid) else None)
                     for tid, _ in tracks}
        boxes = {tid: b for tid, b in tracks}
        futs = {tid: self.pool.submit(self._pose_one, f, tid, b, hints[tid]) for tid, b in tracks}
        poses = {tid: fu.result() for tid, fu in futs.items()}
        for tid, p in poses.items():
            if p.valid:
                self.prev_pose[tid] = p
                self.counters["pose_valid"] += 1
            if p.helmet_id is not None:
                with self.tracker_lock:
                    tr = self.tracker.get(tid)
                    if tr is not None:
                        tr.helmet_votes[p.helmet_id] = tr.helmet_votes.get(p.helmet_id, 0) + 1
            self.counters["pose_attempts"] += 1
            q = p.q if p.valid else [np.nan] * 4
            tv = p.t_cam if p.valid else [np.nan] * 3
            self._pose_w.writerow([f.t_ns, tid, p.helmet_id, *np.round(q, 7), *np.round(tv, 5),
                                   None if p.reproj_err is None else round(p.reproj_err, 4),
                                   p.n_tags, " ".join(map(str, p.tag_ids)),
                                   "ok" if p.valid else f"orientation_unknown:{p.reason}",
                                   *np.round(boxes[tid], 1)])
        if self.classifier is not None:
            self._keep_crops(f, boxes)
        self.timer.add("pose", time.perf_counter() - t0)
        return boxes, poses

    def _keep_crops(self, f, boxes, size=96, keep=None):
        keep = keep or int(self.cam.fps * 1.0)
        for tid, b in boxes.items():
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            s = max(b[2] - b[0], b[3] - b[1]) * 1.5 / 2
            x0, y0 = int(max(0, cx - s)), int(max(0, cy - s))
            x1, y1 = int(min(f.gray.shape[1], cx + s)), int(min(f.gray.shape[0], cy + s))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            c = cv2.resize(f.gray[y0:y1, x0:x1], (size, size))
            self.crops.setdefault(tid, deque(maxlen=keep)).append((f.t_ns, c))

    def _attach_crops(self, cands, n=9):
        for c in cands:
            ring = self.crops.get(c.track_id)
            if not ring:
                continue
            ts = np.array([t for t, _ in ring])
            i = int(np.argmin(np.abs(ts - c.t_impact_ns)))
            idx = np.clip(np.arange(i - n // 2, i + n // 2 + 1), 0, len(ring) - 1)
            c.crops = np.stack([ring[j][1] for j in idx])

    def kinematics_and_events(self, f: Frame, boxes, poses):
        t0 = time.perf_counter()
        cands = self.engine.update(f.t_ns, boxes, poses)
        self.timer.add("kinematics", time.perf_counter() - t0)
        self._events(cands, f)

    def _events(self, cands, f: Frame | None):
        t0 = time.perf_counter()
        if self.classifier is not None:
            self._attach_crops(cands)
        now = f.t_ns if f is not None else (self.engine_last_t or 0)
        proc = (time.monotonic_ns() - f.t_arrival_ns) * 1e-9 if f is not None and \
            f.t_arrival_ns else None
        recs = self.sink.handle(cands, now, proc)
        for r in recs:
            self.events.append(r)
            self.counters[f"events_{r.level}"] += 1
            if r.level == "high":
                log.warning("HIGH impact: %s", json.dumps(r.payload()))
        self.timer.add("events", time.perf_counter() - t0)

    engine_last_t = None

    def encode(self, f: Frame):
        if self.segments is not None:
            t0 = time.perf_counter()
            self.segments.write(f.gray, f.t_ns)
            self.timer.add("encode_enqueue", time.perf_counter() - t0)
        if self.recorder is not None:
            self.recorder.write(f)

    # -- schedules -----------------------------------------------------------------------
    def process(self, f: Frame):
        """Deterministic: one frame through every stage."""
        self.counters["frames"] += 1
        self.encode(f)
        if f.index % self.stride == 0:
            self.detect_and_track(f)
        boxes, poses = self.poses(f)
        self.engine_last_t = f.t_ns
        self.kinematics_and_events(f, boxes, poses)

    def run(self, source, threaded=False):
        t_start = time.perf_counter()
        if not threaded:
            for f in source:
                t0 = time.perf_counter()
                self.process(f)
                self.timer.add("frame_total", time.perf_counter() - t0)
        else:
            self._run_threaded(source)
        self._finish()
        wall = time.perf_counter() - t_start
        return self.summary(wall)

    def _run_threaded(self, source):
        q = self.cfg.get("queues", {})
        slot = LatestSlot()
        pose_q: queue.Queue = queue.Queue(maxsize=int(q.get("capture_to_pose", 64)))
        kin_q: queue.Queue = queue.Queue(maxsize=int(q.get("pose_to_kinematics", 256)))
        ev_q: queue.Queue = queue.Queue(maxsize=int(q.get("kinematics_to_events", 256)))
        first_det = threading.Event()
        stop = object()

        def capture():
            for f in source:
                self.counters["frames"] += 1
                self.encode(f)
                slot.put(f)
                if pose_q.full():
                    self.counters["pose_queue_full"] += 1  # overload: we block, never drop
                pose_q.put(f)
            slot.close()
            pose_q.put(stop)

        def detector():
            while True:
                f = slot.get()
                if f is None:
                    break
                self.detect_and_track(f)
                first_det.set()
            first_det.set()

        def pose():
            while True:
                f = pose_q.get()
                if f is stop:
                    kin_q.put(stop)
                    return
                first_det.wait(timeout=2.0)
                boxes, poses = self.poses(f)
                kin_q.put((f, boxes, poses))

        def kinematics():
            while True:
                it = kin_q.get()
                if it is stop:
                    ev_q.put(stop)
                    return
                f, boxes, poses = it
                self.engine_last_t = f.t_ns
                t0 = time.perf_counter()
                cands = self.engine.update(f.t_ns, boxes, poses)
                self.timer.add("kinematics", time.perf_counter() - t0)
                if cands:
                    ev_q.put((cands, f))

        def events():
            while True:
                it = ev_q.get()
                if it is stop:
                    return
                self._events(*it)

        ths = [threading.Thread(target=fn, name=fn.__name__, daemon=True)
               for fn in (capture, detector, pose, kinematics, events)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.counters["detector_dropped"] = slot.dropped

    def _finish(self):
        cands = self.engine.finish()
        self._events(cands, None)
        recs = self.sink.flush(self.engine_last_t or 0)
        self.events += recs
        self.pool.shutdown()
        self._pose_f.close()
        self._sm_f.close()
        if self.recorder is not None:
            self.recorder.close()
        if self.segments is not None:
            self.segments.close()
        if self.clips is not None:
            self.clips.close(wait=True)

    def summary(self, wall_s):
        n = self.counters["frames"]
        s = {
            "camera": self.name,
            "fps": self.cam.fps,
            "frames": n,
            "wall_s": round(wall_s, 3),
            "throughput_fps": round(n / wall_s, 2) if wall_s > 0 else None,
            "counters": dict(self.counters),
            "stages": self.timer.summary(),
            "thresholds_version": self.thr.version,
            "thresholds_unset": self.unset,
            "tag_coverage": (self.counters["pose_valid"] / self.counters["pose_attempts"]
                             if self.counters["pose_attempts"] else None),
            "events": [e.payload() for e in self.events],
            "clips": list(self.clips.done) if self.clips is not None else [],
        }
        (self.out / "run.json").write_text(json.dumps(s, indent=2, default=str))
        self.sink.close()
        return s
