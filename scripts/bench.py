"""Per-stage latency of the live pipeline on THIS machine: is it real time?

    python scripts/bench.py --weights runs/detect/<run>/weights/best.pt [--imgsz 960]
        [--video data/raw/.../57583_000082_Endzone.mp4] [--tag laptop_fp16_960]

Runs the same per-frame path as scripts/analyze_video.py (Ultralytics model.track with the
helmet ByteTrack config) on a real broadcast clip, one frame at a time, as a live feed would
arrive. After WARMUP frames it times the next ITERS frames, per stage:

  decode       cv2 read of the next frame (CPU)
  preprocess   Ultralytics letterbox + to-tensor + upload (its own synchronised timer)
  inference    the network forward pass (synchronised timer)
  postprocess  NMS and box scaling (synchronised timer)
  track        ByteTrack update (timed by wrapping the tracker's own update method)
  measure      metric positions, impact candidates and delta-V fits over the clip

The impact measurement in fv.impact / fv.kinematics is a BATCH step: it runs after tracking,
over whole tracks, and delta-V needs DEFAULT_WINDOW frames after the impact. It is reported
amortised (total ms / frames), labelled as such, plus its one-off total; it is not a per-frame
latency until that code is made incremental.

Refuses to run (exit 1) when: CUDA is requested but unavailable (never falls back to CPU), or
another process is using the GPU (e.g. training): either would make the numbers meaningless.
Warns (and records) when the laptop is on battery or the GPU is not at full clocks.
Writes reports/bench/<tag>.json; scripts/bench.py --report rebuilds reports/benchmarks.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
WARMUP, ITERS = 20, 200
DEFAULT_VIDEO = ROOT / "data/raw/nfl-impact-detection/train/57583_000082_Endzone.mp4"
STAGES = ("decode", "preprocess", "inference", "postprocess", "track")
BENCH_DIR = ROOT / "reports/bench"


def fail(msg: str) -> None:
    print(f"BENCH REFUSED: {msg}", file=sys.stderr)
    sys.exit(1)


def smi(query: str) -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def gpu_state() -> dict:
    """GPU identity and clock/power state; refuses if another process holds the GPU."""
    import os

    others = [
        p
        for p in smi("compute-apps=pid,process_name,used_memory")
        if int(p.split(",")[0]) != os.getpid()
    ]
    if others:
        fail(f"other processes are using the GPU (would contaminate timings): {others}")
    name, driver, sm, sm_max, pstate, temp, power, power_lim = (
        x.strip()
        for x in smi(
            "gpu=name,driver_version,clocks.sm,clocks.max.sm,pstate,temperature.gpu,"
            "power.draw,power.limit"
        )[0].split(",")
    )
    ac = None
    for p in Path("/sys/class/power_supply").glob("A*"):
        if (p / "online").exists():
            ac = (p / "online").read_text().strip() == "1"
    return {
        "name": name,
        "driver": driver,
        "sm_clock_mhz_before": sm,
        "sm_clock_max_mhz": sm_max,
        "pstate_before": pstate,
        "temp_c_before": temp,
        "power_w_before": power,
        "power_limit_w": power_lim,
        "on_ac_power": ac,
    }


def sm_clock_now() -> tuple[int, int]:
    sm, sm_max = (int(float(x)) for x in smi("gpu=clocks.sm,clocks.max.sm")[0].split(","))
    return sm, sm_max


def pct(a, q) -> float:
    return round(float(np.percentile(a, q)), 3)


def run(args) -> dict:
    import cv2
    import torch
    from analyze_video import impact_time, measure

    from fv.impact import (
        DEFAULT_DV_THRESHOLD,
        DEFAULT_PROXIMITY_WIDTHS,
        build_states,
        find_candidates,
    )
    from fv.kinematics import DEFAULT_WINDOW
    from fv.metric import DEFAULT_HFOV_DEG, HELMET_WIDTH_M, Camera
    from fv.provenance import environment, git_state
    from fv.track import Track, video_meta

    cuda = args.device != "cpu"
    if cuda and not torch.cuda.is_available():
        fail("--device is a GPU but torch.cuda.is_available() is False; not falling back to CPU")
    gpu = gpu_state() if cuda else None
    if gpu and gpu["on_ac_power"] is False:
        print("WARNING: on battery power; laptop GPUs throttle hard on battery", file=sys.stderr)

    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")
    meta = video_meta(args.video)
    need = WARMUP + ITERS
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        fail(f"cannot open {args.video}")

    times = {k: [] for k in STAGES}
    wall = []
    track_t = [0.0]
    tracks: dict[int, Track] = {}
    sm_samples = []
    n = 0
    while n < need:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t_dec = time.perf_counter() - t0
        if not ok:
            fail(f"{args.video} has only {n} frames; need {need}")
        n += 1
        track_t[0] = 0.0
        r = model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            quantize=16 if args.half and cuda else None,
            verbose=False,
        )[0]
        if n == 1:  # the tracker exists after the first call: time its own update method
            trk = model.predictor.trackers[0]
            orig = trk.update

            def timed_update(*a, _orig=orig, **k):
                s = time.perf_counter()
                out = _orig(*a, **k)
                track_t[0] += time.perf_counter() - s
                return out

            trk.update = timed_update
        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.int().cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            for tid, b, c in zip(ids, xyxy, cf, strict=True):
                t = tracks.setdefault(int(tid), Track(int(tid)))
                t.frames.append(n)
                t.boxes.append(b)
                t.conf.append(float(c))
        wall.append(time.perf_counter() - t0)
        if n > WARMUP:
            times["decode"].append(t_dec * 1e3)
            for k in ("preprocess", "inference", "postprocess"):
                times[k].append(r.speed[k])
            times["track"].append(track_t[0] * 1e3)
            if cuda and n % 20 == 0:
                sm_samples.append(sm_clock_now())
    cap.release()
    if times["track"][0] == 0.0 and all(x == 0.0 for x in times["track"]):
        fail("tracker timing hook never fired; track stage would be reported as 0")

    # Batch measurement over the same frames.
    t0 = time.perf_counter()
    cam = Camera(meta.width, meta.height, DEFAULT_HFOV_DEG)
    states = build_states(tracks, meta.fps, cam, HELMET_WIDTH_M)
    cands = find_candidates(states, DEFAULT_PROXIMITY_WIDTHS, DEFAULT_DV_THRESHOLD)
    for c in cands:
        ti = impact_time(states, c, meta.fps, DEFAULT_WINDOW)
        measure(states[c.track_a], ti, DEFAULT_WINDOW)
        measure(states[c.track_b], ti, DEFAULT_WINDOW)
    measure_ms = (time.perf_counter() - t0) * 1e3

    stages = {k: {"p50_ms": pct(v, 50), "p95_ms": pct(v, 95)} for k, v in times.items()}
    per_frame = np.sum([times[k] for k in STAGES], axis=0)
    wall_ms = np.array(wall[WARMUP:]) * 1e3
    amort = measure_ms / need
    if sm_samples:
        sm = np.array(sm_samples)
        throttled = bool((sm[:, 0] < 0.9 * sm[:, 1]).any())
        if throttled:
            print(
                f"WARNING: SM clock dipped below 90% of max during the run: {sm[:, 0].tolist()} "
                f"(max {sm[0, 1]} MHz)",
                file=sys.stderr,
            )
    else:
        throttled = None
    p50_total = float(np.median(per_frame)) + amort
    return {
        "tag": args.tag,
        "host": platform.node(),
        "machine": platform.machine(),
        "device": args.device,
        "gpu": gpu,
        "sm_clock_mhz_during": [int(s[0]) for s in sm_samples],
        "sm_clock_below_90pct": throttled,
        "weights": str(Path(args.weights).resolve().relative_to(ROOT))
        if Path(args.weights).resolve().is_relative_to(ROOT)
        else str(args.weights),
        "format": Path(args.weights).suffix.lstrip("."),
        "precision": "fp16" if args.half and cuda else "fp32",
        "imgsz": args.imgsz,
        "video": str(Path(args.video).resolve().relative_to(ROOT)),
        "video_fps": round(meta.fps, 3),
        "video_size": [meta.width, meta.height],
        "warmup": WARMUP,
        "iters": ITERS,
        "stages": stages,
        "per_frame_sum_p50_ms": round(float(np.median(per_frame)), 3),
        "per_frame_sum_p95_ms": round(float(np.percentile(per_frame, 95)), 3),
        "wall_per_frame_p50_ms": round(float(np.median(wall_ms)), 3),
        "wall_per_frame_p95_ms": round(float(np.percentile(wall_ms, 95)), 3),
        "wall_fps_mean": round(1e3 / float(wall_ms.mean()), 2),
        "measure": {
            "total_ms": round(measure_ms, 2),
            "frames": need,
            "amortised_ms_per_frame": round(amort, 3),
            "candidates": len(cands),
            "note": "batch step over the clip; amortised, not a per-frame latency",
        },
        "fps_p50_incl_measure": round(1e3 / (float(np.median(wall_ms)) + amort), 2),
        "realtime_at_source_fps": bool(1e3 / (float(np.median(wall_ms)) + amort) >= meta.fps),
        "p50_total_stage_sum_ms": round(p50_total, 3),
        "env": environment(),
        "git": git_state(ROOT),
        "note": args.note,
    }


ROWS = [
    ("decode", "decode (cv2, CPU)"),
    ("preprocess", "preprocess"),
    ("inference", "inference"),
    ("postprocess", "postprocess (NMS)"),
    ("track", "ByteTrack update"),
]


def report() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(BENCH_DIR.glob("*.json"))]
    lines = [
        "# Benchmarks",
        "",
        "Generated by `scripts/bench.py --report` from `reports/bench/*.json`. Every number "
        "below was measured by `scripts/bench.py` on the machine named in its column: "
        f"{WARMUP} warm-up frames, then {ITERS} timed frames of a real 1280x720 broadcast clip, "
        "fed one frame at a time as a live feed would arrive.",
        "",
        "Latencies are ms per frame, p50 / p95. Preprocess, inference and postprocess use "
        "Ultralytics' own CUDA-synchronised timers; the tracker is timed around ByteTrack's "
        "update call. *Wall* is the whole per-frame loop (decode through tracking, plus "
        "Python overhead between stages).",
        "",
        "The impact measurement (metric positions, candidates, delta-V) is currently a batch "
        "step run after tracking, so its cost is shown amortised over the frames and is not a "
        "per-frame latency. Its results arrive when the clip ends, not live.",
        "",
    ]
    if not runs:
        lines.append("_No runs yet._")
    else:
        hdr = "| | " + " | ".join(r["tag"] for r in runs) + " |"
        lines += [hdr, "|---" * (len(runs) + 1) + "|"]

        def row(label, fn):
            lines.append(f"| {label} | " + " | ".join(fn(r) for r in runs) + " |")

        row("host", lambda r: f"{r['host']} ({r['machine']})")
        row("GPU", lambda r: (r["gpu"] or {}).get("name", "CPU"))
        row("power", lambda r: "AC" if (r["gpu"] or {}).get("on_ac_power") else "battery/unknown")
        row("SM clock <90% of max", lambda r: str(r["sm_clock_below_90pct"]))
        row("model", lambda r: r["weights"])
        row("format / precision", lambda r: f"{r['format']} / {r['precision']}")
        row("input size", lambda r: str(r["imgsz"]))
        for k, label in ROWS:
            row(
                label,
                lambda r, k=k: f"{r['stages'][k]['p50_ms']:.2f} / {r['stages'][k]['p95_ms']:.2f}",
            )
        row(
            "**wall per frame**",
            lambda r: f"**{r['wall_per_frame_p50_ms']:.2f} / {r['wall_per_frame_p95_ms']:.2f}**",
        )
        row(
            "impact measurement (amortised)",
            lambda r: (
                f"{r['measure']['amortised_ms_per_frame']:.2f} "
                f"({r['measure']['total_ms']:.0f} ms total, "
                f"{r['measure']['candidates']} candidates)"
            ),
        )
        row("FPS at p50 incl. measurement", lambda r: f"{r['fps_p50_incl_measure']:.1f}")
        row("source FPS", lambda r: f"{r['video_fps']:.2f}")
        row(
            "real time at source FPS?", lambda r: "yes" if r["realtime_at_source_fps"] else "**no**"
        )
        lines += ["", "Notes per run:", ""]
        lines += [
            f"- `{r['tag']}`: {r['note'] or '-'} (git {r['git'].get('commit', '?')[:7]})"
            for r in runs
        ]
    (ROOT / "reports/benchmarks.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {ROOT / 'reports/benchmarks.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-half", dest="half", action="store_false")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--tracker", default=None)
    ap.add_argument("--tag")
    ap.add_argument("--note", default="")
    ap.add_argument("--report", action="store_true", help="only rebuild reports/benchmarks.md")
    args = ap.parse_args()
    if args.report:
        report()
        return
    if args.weights is None:
        ap.error("--weights is required")
    if args.tracker is None:
        from fv.track import DEFAULT_TRACKER

        args.tracker = DEFAULT_TRACKER
    args.tag = args.tag or f"{platform.node()}_{args.weights.stem}_{args.imgsz}"
    res = run(args)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCH_DIR / f"{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    s = res["stages"]
    for k in STAGES:
        print(f"{k:12s} p50 {s[k]['p50_ms']:7.2f} ms   p95 {s[k]['p95_ms']:7.2f} ms")
    print(
        f"{'wall':12s} p50 {res['wall_per_frame_p50_ms']:7.2f} ms   p95 "
        f"{res['wall_per_frame_p95_ms']:7.2f} ms   ({res['wall_fps_mean']:.1f} fps mean)"
    )
    m = res["measure"]
    print(
        f"measure      {m['total_ms']:.0f} ms batch over {m['frames']} frames = "
        f"{m['amortised_ms_per_frame']:.2f} ms/frame amortised"
    )
    print(
        f"=> {res['fps_p50_incl_measure']:.1f} fps at p50 vs source {res['video_fps']:.2f}: "
        f"{'REAL TIME' if res['realtime_at_source_fps'] else 'NOT real time'}"
    )
    print(f"wrote {out}")
    report()


if __name__ == "__main__":
    main()
