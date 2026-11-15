#!/usr/bin/env python
"""Run the pipeline live on a camera (thread layout), or on a recorded session.

  tools/run.py --camera "nvarguscamerasrc ... ! appsink"   live (GStreamer pipeline string)
  tools/run.py --camera 0 --record data/sessions/bench_01   live + record raw video/stamps
  tools/run.py --session data/sessions/bench_01              recorded session (as replay.py)
"""
import argparse
import logging
import time
from pathlib import Path

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
from headimpact import app
from headimpact.config import load_pipeline
from headimpact.monitor import Tegrastats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--camera", help="device index, video path or GStreamer pipeline")
    g.add_argument("--session", help="recorded session directory")
    ap.add_argument("--sensor-id", type=int, default=0)
    ap.add_argument("--out", default=None, help="output dir (default data/runs/<time>)")
    ap.add_argument("--record", help="save raw video + stamps + outputs to this session dir")
    ap.add_argument("--realtime", action="store_true", help="pace a session at capture rate")
    app.add_common_args(ap)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(a.out or f"data/runs/{time.strftime('%Y%m%d-%H%M%S')}")
    mon = Tegrastats(out / "tegrastats.log")
    mon.start()
    try:
        if a.session:
            s = app.run_session(a, a.session, out, realtime=a.realtime)
        else:
            cfg = load_pipeline(a.pipeline)
            cam = cfg.get("camera", {})
            spec = a.camera
            if spec == "csi":
                spec = cfg["camera"]["gst_capture"].format(
                    sensor_id=a.sensor_id, width=cam["width"], height=cam["height"],
                    fps=cam["fps"], segment_dir=out / "segments_hw")
            s = app.run_live(a, spec, out, record_dir=a.record, fps=cam.get("fps", 120))
    finally:
        mon.stop()
    app.print_summary(s)


if __name__ == "__main__":
    main()
