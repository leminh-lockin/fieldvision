"""Rolling 1 s H.264 segments (last 10 s) and impact clips cut from them.

The encoder runs beside the analysis path, so clip building never delays an alert:
  Jetson   GStreamer branch ... ! nvv4l2h264enc ! h264parse ! splitmuxsink (configs/pipeline.yaml)
  laptop   one ffmpeg process fed raw frames on stdin, segment muxer, keyframe every segment

Frames are numbered as they enter the encoder; `segments.csv` maps frame number -> capture
time, so a clip [t - pre, t + post] becomes a frame range, the segments covering it are
concatenated, and the exact frames are cut (re-encoded, so the cut is frame-accurate).
A clip waits until the segment holding its last frame is closed (post-roll written).
"""

from __future__ import annotations

import bisect
import logging
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def encoder_args(width, height, fps, out_pattern, segment_s=1.0, encoder="libx264"):
    gop = max(1, round(fps * segment_s))
    enc = ["-c:v", encoder]
    if encoder == "libx264":
        enc += ["-preset", "ultrafast", "-tune", "zerolatency", "-crf", "20"]
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", *enc, "-pix_fmt", "yuv420p",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
        "-force_key_frames", f"expr:gte(n,n_forced*{gop})",
        "-f", "segment", "-segment_time", str(segment_s), "-break_non_keyframes", "0",
        "-reset_timestamps", "1", "-segment_format", "mp4", str(out_pattern),
    ]


class SegmentRecorder:
    def __init__(self, seg_dir, width, height, fps, segment_s=1.0, keep_s=10.0,
                 encoder="libx264"):
        self.dir = Path(seg_dir)
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.fps, self.w, self.h = fps, width, height
        self.per_seg = max(1, round(fps * segment_s))
        self.keep = max(2, int(np.ceil(keep_s / segment_s)))
        self.t_ns: list[int] = []  # frame number -> capture time
        self.lock = threading.Lock()
        self.pinned: dict[int, int] = {}  # segment -> pin count
        self.proc = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                encoder_args(width, height, fps, self.dir / "seg_%05d.mp4", segment_s, encoder),
                stdin=subprocess.PIPE)
        else:  # pragma: no cover
            log.warning("ffmpeg not found: no segments / clips")
        self.index = open(self.dir / "segments.csv", "w")
        self.index.write("frame,t_capture_ns\n")
        self.closed = False

    def write(self, gray: np.ndarray, t_ns: int):
        if self.proc is None or self.closed:
            return
        self.proc.stdin.write(np.ascontiguousarray(gray, np.uint8).tobytes())
        with self.lock:
            n = len(self.t_ns)
            self.t_ns.append(int(t_ns))
        self.index.write(f"{n},{t_ns}\n")
        if n % self.per_seg == 0:
            self._rotate(n // self.per_seg)

    def _rotate(self, cur_seg):
        old = cur_seg - self.keep
        with self.lock:
            if old >= 0 and not self.pinned.get(old):
                p = self.dir / f"seg_{old:05d}.mp4"
                p.unlink(missing_ok=True)

    def frame_range(self, t0_ns, t1_ns):
        with self.lock:
            a = bisect.bisect_left(self.t_ns, t0_ns)
            b = bisect.bisect_right(self.t_ns, t1_ns) - 1
            return a, b, len(self.t_ns)

    def segment_closed(self, seg) -> bool:
        """A segment is complete once frames of the next one have been written."""
        with self.lock:
            return self.closed or len(self.t_ns) > (seg + 1) * self.per_seg + 1

    def pin(self, segs, delta):
        with self.lock:
            for s in segs:
                self.pinned[s] = self.pinned.get(s, 0) + delta

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        self.index.close()


class ClipBuilder:
    """Requests wait (on a worker thread) for their post-roll, then are cut with ffmpeg."""

    def __init__(self, recorder: SegmentRecorder | None, clip_dir, pre_s=2.0, post_s=2.0):
        self.rec = recorder
        self.dir = Path(clip_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pre, self.post = int(pre_s * 1e9), int(post_s * 1e9)
        self.pending: list[tuple] = []
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.done: list[str] = []
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="clips")
        self.thread.start()

    def planned_path(self, name) -> str:
        return str(self.dir / name)

    def request(self, t_impact_ns, out_path, on_done=None):
        if self.rec is None:
            return
        with self.cv:
            self.pending.append((t_impact_ns, out_path, on_done))
            self.cv.notify()

    def poke(self):
        with self.cv:
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait(timeout=0.05)
                if self._stop and not self.pending:
                    return
                items = list(self.pending)
            for it in items:
                t, out, cb = it
                a, b, n = self.rec.frame_range(t - self.pre, t + self.post)
                seg_last = max(b, 0) // self.rec.per_seg
                end_reached = n > 0 and self.rec.t_ns[-1] >= t + self.post
                if not ((end_reached and self.rec.segment_closed(seg_last)) or self.rec.closed):
                    continue
                with self.cv:
                    self.pending.remove(it)
                path = self._cut(a, b, out)
                if path:
                    self.done.append(path)
                if cb is not None:
                    cb(path)

    def _cut(self, a, b, out):
        if b < a:
            return None
        ps = self.rec.per_seg
        segs = list(range(a // ps, b // ps + 1))
        files = [self.rec.dir / f"seg_{s:05d}.mp4" for s in segs]
        files = [f for f in files if f.exists()]
        if not files:
            log.warning("clip %s: segments already rotated out", out)
            return None
        first = int(files[0].stem.split("_")[1])
        lst = Path(out).with_suffix(".txt")
        lst.write_text("".join(f"file '{f.resolve()}'\n" for f in files))
        s0, s1 = a - first * ps, b - first * ps + 1
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
               "-i", str(lst), "-vf", f"trim=start_frame={s0}:end_frame={s1},setpts=PTS-STARTPTS",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        lst.unlink(missing_ok=True)
        if r.returncode != 0:
            log.warning("clip %s failed: %s", out, r.stderr[-400:])
            return None
        with open(Path(out).with_suffix(".frames.csv"), "w") as f:
            f.write("clip_frame,t_capture_ns\n")
            for i, fr in enumerate(range(a, b + 1)):
                f.write(f"{i},{self.rec.t_ns[fr]}\n")
        return str(out)

    def close(self, wait=True):
        with self.cv:
            self._stop = True
            self.cv.notify()
        if wait:
            self.thread.join()
