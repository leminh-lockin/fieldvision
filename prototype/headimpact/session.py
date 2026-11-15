"""Frame sources and the recorded-session format.

A session directory (written by tools/record.py, by `--record`, or by synth.py):
  session.json         cameras, clock anchor {mono_ns, wall_ns}, config versions, IMU files
  <cam>.mkv            raw video, lossless FFV1 (gray)
  <cam>_frames.csv     frame, t_capture_ns   (CLOCK_MONOTONIC capture stamps)
  imu_*.csv            t_imu_ns, gx, gy, gz (rad/s), ax, ay, az (m/s^2)   (bench helmets)
  sync.json            IMU clock -> capture clock (tools/sync_imu.py)
  outputs/             pipeline outputs of a run: poses.csv, smoothed.csv, events.sqlite...
  truth.json           synthetic sessions only
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    camera: str
    index: int
    t_ns: int  # capture time, CLOCK_MONOTONIC ns
    gray: np.ndarray
    t_arrival_ns: int = 0  # when the pipeline received it (latency accounting)


def read_frames_csv(path) -> list[int]:
    with open(path) as f:
        r = csv.DictReader(f)
        return [int(row["t_capture_ns"]) for row in r]


class SessionSource:
    """Replays a recorded session. `realtime=True` paces frames at their capture times."""

    def __init__(self, session_dir, camera="cam0", realtime=False, max_frames=None):
        self.dir = Path(session_dir)
        self.meta = json.loads((self.dir / "session.json").read_text())
        c = self.meta["cameras"][camera]
        self.camera = camera
        self.video = self.dir / c["video"]
        self.t_ns = read_frames_csv(self.dir / c["frames"])
        self.cam_dict = c.get("camera")
        self.realtime = realtime
        self.max_frames = max_frames
        cap = cv2.VideoCapture(str(self.video))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 120.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    @property
    def clock_anchor(self):
        a = self.meta.get("clock_anchor", {})
        return a.get("mono_ns", self.t_ns[0]), a.get("wall_ns", time.time_ns())

    def __iter__(self):
        cap = cv2.VideoCapture(str(self.video))
        start_wall = time.monotonic_ns()
        i = 0
        while True:
            ok, img = cap.read()
            if not ok or i >= len(self.t_ns) or (self.max_frames and i >= self.max_frames):
                break
            gray = img if img.ndim == 2 else img[:, :, 0] if self._is_gray(img) else \
                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if self.realtime:
                due = start_wall + (self.t_ns[i] - self.t_ns[0])
                while time.monotonic_ns() < due:
                    time.sleep(max(0.0, (due - time.monotonic_ns()) * 1e-9 - 0.0002))
            yield Frame(self.camera, i, self.t_ns[i], np.ascontiguousarray(gray),
                        time.monotonic_ns())
            i += 1
        cap.release()

    @staticmethod
    def _is_gray(img):
        return img.ndim == 3 and np.array_equal(img[::64, ::64, 0], img[::64, ::64, 1])


class CameraSource:
    """Live camera: a GStreamer pipeline string (Jetson, from pipeline.yaml) or a device
    index. Capture stamps are CLOCK_MONOTONIC at buffer arrival; on the Jetson the C++
    runtime uses the sensor timestamp from the NVMM buffer instead."""

    def __init__(self, spec, camera="cam0", fps=120.0):
        self.camera = camera
        if isinstance(spec, str) and "!" in spec:
            self.cap = cv2.VideoCapture(spec, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(int(spec) if str(spec).isdigit() else spec)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {spec}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.clock_anchor = (time.monotonic_ns(), time.time_ns())

    def __iter__(self):
        i = 0
        while True:
            ok, img = self.cap.read()
            t = time.monotonic_ns()
            if not ok:
                break
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            yield Frame(self.camera, i, t, gray, t)
            i += 1


class SessionRecorder:
    """`--record`: raw lossless video + capture stamps (+ the session metadata)."""

    def __init__(self, out_dir, camera, width, height, fps, camera_dict=None, anchor=None,
                 extra=None):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.camera = camera
        self.vw = cv2.VideoWriter(str(self.dir / f"{camera}.mkv"),
                                  cv2.VideoWriter_fourcc(*"FFV1"), fps, (width, height),
                                  isColor=False)
        self.fcsv = open(self.dir / f"{camera}_frames.csv", "w")
        self.fcsv.write("frame,t_capture_ns\n")
        mono, wall = anchor or (time.monotonic_ns(), time.time_ns())
        meta_p = self.dir / "session.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {
            "session_id": self.dir.name, "cameras": {}, "clock_anchor":
            {"mono_ns": mono, "wall_ns": wall}}
        meta["cameras"][camera] = {"video": f"{camera}.mkv", "frames": f"{camera}_frames.csv",
                                   "camera": camera_dict}
        meta.update(extra or {})
        meta_p.write_text(json.dumps(meta, indent=2))
        self.n = 0

    def write(self, f: Frame):
        self.vw.write(f.gray)
        self.fcsv.write(f"{self.n},{f.t_ns}\n")
        self.n += 1

    def close(self):
        self.vw.release()
        self.fcsv.close()
