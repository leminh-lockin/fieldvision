"""Builds a Pipeline from configs + CLI args (shared by tools/run.py and tools/replay.py)."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

from .config import CONFIGS, CameraModel, TagMap, Thresholds, load_pipeline
from .detectors import make_detector
from .events import Clock
from .pipeline import Pipeline
from .session import CameraSource, SessionSource

log = logging.getLogger(__name__)


def add_common_args(ap):
    ap.add_argument("--pipeline", default=str(CONFIGS / "pipeline.yaml"))
    ap.add_argument("--camera-config", default=str(CONFIGS / "camera.yaml"))
    ap.add_argument("--tags", default=str(CONFIGS / "helmet_tags.yaml"))
    ap.add_argument("--thresholds", default=str(CONFIGS / "thresholds.yaml"))
    ap.add_argument("--detector", choices=["ultralytics", "tensorrt", "tags", "oracle"],
                    help="override pipeline.yaml detector.backend")
    ap.add_argument("--weights", help="override detector weights (.pt / .engine)")
    ap.add_argument("--stride", type=int, help="run the detector every Nth frame")
    ap.add_argument("--classifier", help="impact classifier (.onnx / .pt) - optional")
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--threaded", action="store_true", help="live thread layout")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--mqtt", action="store_true", help="publish to the MQTT broker")
    ap.add_argument("-v", "--verbose", action="store_true")


def session_camera(src, fallback_path) -> CameraModel:
    """Session-embedded intrinsics win (a recording knows its camera); else camera.yaml."""
    d = getattr(src, "cam_dict", None)
    if d:
        import tempfile

        import yaml

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(d, f)
        return CameraModel.load(f.name)
    return CameraModel.load(fallback_path)


def build(args, source, out_dir, record_dir=None, session_dir=None):
    cfg = copy.deepcopy(load_pipeline(args.pipeline))
    det_cfg = cfg.setdefault("detector", {})
    if args.detector:
        det_cfg["backend"] = args.detector
    if args.weights:
        det_cfg["weights"] = args.weights
    if args.stride:
        det_cfg["stride"] = args.stride
    if args.mqtt:
        cfg.setdefault("events", {}).setdefault("mqtt", {})["enabled"] = True
    cam = session_camera(source, args.camera_config)
    if not cam.calibrated:
        log.warning("camera %s is NOT calibrated (placeholder intrinsics): angles are not "
                    "trustworthy until calibration/charuco_calibrate.py has run", cam.name)
    tagmap = TagMap.load(args.tags)
    thr = Thresholds.load(args.thresholds)
    detector = make_detector(det_cfg, tagmap, session_dir)
    classifier = None
    if args.classifier:
        from training.impact_classifier import load_classifier

        classifier = load_classifier(args.classifier)
    mono, wall = source.clock_anchor
    return Pipeline(cfg, cam, tagmap, thr, detector, out_dir, clock=Clock(mono, wall),
                    record_dir=record_dir, classifier=classifier,
                    write_clips=not args.no_clips, camera_name=getattr(source, "camera", None))


def run_session(args, session_dir, out_dir=None, camera="cam0", realtime=False):
    src = SessionSource(session_dir, camera=camera, realtime=realtime,
                        max_frames=args.max_frames)
    out = Path(out_dir or Path(session_dir) / "outputs")
    pipe = build(args, src, out, session_dir=session_dir)
    summary = pipe.run(src, threaded=args.threaded)
    return summary


def run_live(args, spec, out_dir, record_dir=None, camera="cam0", fps=120.0):
    src = CameraSource(spec, camera=camera, fps=fps)
    pipe = build(args, src, out_dir, record_dir=record_dir)
    return pipe.run(src, threaded=True)


def print_summary(s):
    brief = {k: s[k] for k in ("camera", "frames", "throughput_fps", "tag_coverage",
                               "thresholds_version")}
    brief["events"] = {lv: sum(e["level"] == lv for e in s["events"])
                       for lv in ("high", "medium", "low")}
    brief["counters"] = s["counters"]
    print(json.dumps(brief, indent=2))
