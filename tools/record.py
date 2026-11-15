#!/usr/bin/env python
"""Record a session (raw lossless video + CLOCK_MONOTONIC capture stamps), no analysis.

  tools/record.py --camera 0 --out data/sessions/bench_01 --seconds 60 [--imu phone.csv:7]

Flash the sync LED and tap the helmet at the start and end of every recording; then copy
the IMU log in (--imu FILE:HELMET_ID, or later by hand) and run tools/sync_imu.py.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
from headimpact.config import CONFIGS, CameraModel
from headimpact.session import CameraSource, SessionRecorder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--name", default="cam0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=float, default=120)
    ap.add_argument("--camera-config", default=str(CONFIGS / "camera.yaml"))
    ap.add_argument("--imu", action="append", default=[], help="FILE:HELMET_ID")
    a = ap.parse_args()
    src = CameraSource(a.camera, a.name, a.fps)
    cam = CameraModel.load(a.camera_config)
    rec = SessionRecorder(a.out, a.name, src.width, src.height, src.fps, cam.to_dict(),
                          src.clock_anchor)
    t_end = time.monotonic() + a.seconds
    n = 0
    for f in src:
        rec.write(f)
        n += 1
        if time.monotonic() > t_end:
            break
    rec.close()
    meta_p = Path(a.out) / "session.json"
    meta = json.loads(meta_p.read_text())
    for spec in a.imu:
        path, hid = spec.rsplit(":", 1)
        dst = Path(a.out) / f"imu_helmet{hid}.csv"
        shutil.copy(path, dst)
        meta.setdefault("imu", {})[hid] = dst.name
    meta_p.write_text(json.dumps(meta, indent=2))
    print(f"recorded {n} frames ({n / a.seconds:.1f} fps) to {a.out}")


if __name__ == "__main__":
    main()
