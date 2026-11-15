#!/usr/bin/env python
"""Grade a processed session against ground truth (IMU via sync.json, labelled
impacts.csv, or a synthetic truth.json) with the spec's validation metrics and gates.

  tools/eval.py data/sessions/bench_01 [--imu-impact-thresh 15] [--json out.json]
"""
import argparse
import json

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
from headimpact.metrics import evaluate_session

GATES = {"orientation_err_deg": 3.0, "omega_median_rel": 0.15, "recall": 0.95,
         "latency_s": 3.0}


def gate_report(r):
    rows = []
    for h, m in r["per_helmet"].items():
        if "orientation_err_deg" in m:
            v = m["orientation_err_deg"]["median"]
            rows.append((f"helmet {h} orientation error (median deg)", v,
                         v <= GATES["orientation_err_deg"]))
        om = m.get("omega") or {}
        if om.get("median_rel") is not None:
            rows.append((f"helmet {h} omega error (median, / peak)", om["median_rel"],
                         om["median_rel"] <= GATES["omega_median_rel"]))
        rows.append((f"helmet {h} tag coverage", m.get("tag_coverage"), None))
    t = r["triggers"]
    if t["recall"] is not None:
        rows.append(("trigger recall", t["recall"], t["recall"] >= GATES["recall"]))
    rows.append(("false triggers", t["false_triggers"], None))
    if r.get("latency_algo_s_max") is not None:
        rows.append(("impact->decision latency (max s)", r["latency_algo_s_max"],
                     r["latency_algo_s_max"] <= GATES["latency_s"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--outputs")
    ap.add_argument("--imu-impact-thresh", type=float)
    ap.add_argument("--json")
    a = ap.parse_args()
    r = evaluate_session(a.session, a.outputs, a.imu_impact_thresh)
    for name, v, ok in gate_report(r):
        flag = "" if ok is None else ("PASS" if ok else "FAIL")
        print(f"{name:45s} {v if v is None else round(float(v), 4)!s:>10} {flag}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
