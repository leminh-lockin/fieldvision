#!/usr/bin/env python
"""Replay regression: feed recorded sessions through the full pipeline, grade them, and
fail (exit 1) if any metric got worse than the last release's baseline.

  tools/replay.py                                   whole suite (tests/sessions/suite.yaml)
  tools/replay.py --only impact_25 pileup           a subset
  tools/replay.py --session data/sessions/bench_01  one session, no baseline check
  tools/replay.py --update-baseline                 accept current results as the baseline
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
import yaml
from headimpact import app, synth
from headimpact.metrics import evaluate_session

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests/sessions/baseline.json"
# metric -> (direction, absolute tolerance)
CHECKS = {
    "recall": ("higher", 0.0),
    "false_triggers": ("lower", 0),
    "orientation_err_deg": ("lower", 0.25),
    "omega_median_rel": ("lower", 0.02),
    "tag_coverage": ("higher", 0.02),
    "latency_algo_s_max": ("lower", 0.05),
    "high_events": ("equal", 0),
}


def ensure_session(spec, synth_dir):
    if "path" in spec:
        return ROOT / spec["path"]
    d = ROOT / synth_dir / spec["name"]
    if not (d / "session.json").exists():
        kw = {k: v for k, v in spec.items() if k not in ("name", "scenario", "seed",
                                                         "thresholds", "detector")}
        print(f"rendering synthetic session {spec['name']} ...", flush=True)
        synth.render_session(synth.scenario(spec["scenario"], seed=spec.get("seed", 0), **kw), d)
    return d


def flatten(ev):
    m = {"recall": ev["triggers"]["recall"], "false_triggers": ev["triggers"]["false_triggers"],
         "latency_algo_s_max": ev.get("latency_algo_s_max")}
    oe = [h["orientation_err_deg"]["median"] for h in ev["per_helmet"].values()
          if "orientation_err_deg" in h]
    om = [h["omega"]["median_rel"] for h in ev["per_helmet"].values()
          if h.get("omega") and h["omega"].get("median_rel") is not None]
    tc = [h["tag_coverage"] for h in ev["per_helmet"].values() if h.get("tag_coverage") is not None]
    m["orientation_err_deg"] = max(oe) if oe else None
    m["omega_median_rel"] = max(om) if om else None
    m["tag_coverage"] = min(tc) if tc else None
    return m


def compare(name, cur, base):
    bad = []
    for k, (direction, tol) in CHECKS.items():
        c, b = cur.get(k), base.get(k)
        if b is None:
            continue
        if c is None:
            bad.append(f"{name}.{k}: {b} -> missing")
        elif direction == "higher" and c < b - tol or direction == "lower" and c > b + tol or direction == "equal" and c != b:
            bad.append(f"{name}.{k}: {b} -> {c}")
    return bad


def run_one(spec, suite, path, args):
    a = SimpleNamespace(
        pipeline=str(ROOT / "configs/pipeline.yaml"), camera_config=str(ROOT / "configs/camera.yaml"),
        tags=args.tags, thresholds=str(ROOT / spec.get("thresholds", suite.get("thresholds",
                                                                              "configs/thresholds.yaml"))),
        detector=spec.get("detector", "oracle" if "scenario" in spec else None), weights=None,
        stride=args.stride, classifier=None, no_clips=not args.clips, threaded=args.threaded,
        max_frames=None, mqtt=False, verbose=False)
    if "scenario" in spec and args.tags is None:
        import tempfile

        from headimpact.config import dump_yaml, nominal_tag_map

        tf = Path(tempfile.gettempdir()) / "hi_synthetic_tags.yaml"
        dump_yaml(nominal_tag_map(range(24)), tf)
        a.tags = str(tf)
    a.tags = a.tags or str(ROOT / "configs/helmet_tags.yaml")
    out = path / "outputs"
    t0 = time.time()
    s = app.run_session(a, path, out)
    ev = evaluate_session(path, out)
    m = flatten(ev)
    m["high_events"] = sum(e["level"] == "high" for e in s["events"])
    m["throughput_fps"] = s["throughput_fps"]
    m["seconds"] = round(time.time() - t0, 1)
    return m, ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--suite", default=str(ROOT / "tests/sessions/suite.yaml"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--session")
    ap.add_argument("--tags")
    ap.add_argument("--stride", type=int)
    ap.add_argument("--clips", action="store_true", help="also build clips (slower)")
    ap.add_argument("--threaded", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--report", default=str(ROOT / "reports/replay.json"))
    args = ap.parse_args()
    suite = yaml.safe_load(open(args.suite))
    specs = suite["sessions"]
    if args.session:
        specs = [{"name": Path(args.session).name, "path": args.session}]
    if args.only:
        specs = [s for s in specs if s["name"] in args.only]
    results, details = {}, {}
    for spec in specs:
        path = ensure_session(spec, suite.get("synthetic_dir", "data/sessions/synthetic"))
        m, ev = run_one(spec, suite, path, args)
        results[spec["name"]] = m
        details[spec["name"]] = ev
        print(f"{spec['name']:12s} " + "  ".join(f"{k}={v if not isinstance(v, float) else round(v, 4)}"
                                               for k, v in m.items()), flush=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps({"results": results, "details": details}, indent=2,
                                            default=str))
    if args.update_baseline:
        base = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
        base.update(results)
        BASELINE.write_text(json.dumps(base, indent=2))
        print(f"baseline updated: {BASELINE}")
        return 0
    if args.session or not BASELINE.exists():
        return 0
    base = json.loads(BASELINE.read_text())
    bad = []
    for name, m in results.items():
        if name in base:
            bad += compare(name, m, base[name])
    if bad:
        print("REGRESSION:\n  " + "\n  ".join(bad))
        return 1
    print("no regressions vs baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
