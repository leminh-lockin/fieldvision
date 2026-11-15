#!/usr/bin/env python
"""Set trigger thresholds from bench sessions, recall first (spec: thresholds start empty
and come from Phase 1 bench data, never from papers).

For every processed session (run the pipeline first; the trigger thresholds may still be
null, the smoothed omega and boxes are logged regardless) with ground-truth impacts
(IMU spikes via sync.json, impacts.csv, or synthetic truth):
  - per impact: video peak |omega| and max delta-omega within +-window of the impact,
    max linear dv (helmet widths / s)
  - background: the same statistics in windows >= 0.5 s away from any impact
Thresholds = the value that keeps >= --recall of impacts above it, times --margin (< 1, so
the thresholds sit below the weakest impacts), reported with how many background windows
would fire. T_high uses only impacts whose reference peak >= --high-ref (rad/s).

  tools/tune_thresholds.py data/sessions/bench_* --recall 0.95 --high-ref 30 \
      --write configs/thresholds.yaml --version thresholds@v1
"""
import argparse
import json
from pathlib import Path

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
import numpy as np
import pandas as pd
import yaml
from headimpact.metrics import imu_impacts, load_impacts_csv, load_imu, load_truth


def omega_series(sm, h):
    s = sm[sm.helmet_id == h].sort_values("t0_ns")
    return s.t0_ns.to_numpy(np.int64), s[["wx", "wy", "wz"]].to_numpy(float)


def delta_omega(t, w, n=4):
    out = np.full(len(t), np.nan)
    for i in range(n, len(t) - n):
        out[i] = np.linalg.norm(w[i:i + n].mean(0) - w[i - n:i].mean(0))
    return out


def dv_series(poses, h, n_fit=6, n_ex=1):
    p = poses[poses.helmet_id == h].sort_values("t_capture_ns")
    t = p.t_capture_ns.to_numpy(float) * 1e-9
    c = np.c_[(p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2]
    wd = (p.x1 - p.x0).to_numpy(float)
    out = np.full(len(t), np.nan)
    for k in range(n_fit + n_ex, len(t) - n_fit - n_ex):
        b = slice(k - n_ex - n_fit, k - n_ex + 1)
        a = slice(k + n_ex, k + n_ex + n_fit + 1)
        vb = np.polyfit(t[b], c[b], 1)[0]
        va = np.polyfit(t[a], c[a], 1)[0]
        out[k] = np.linalg.norm(va - vb) / max(np.median(wd[b.start:a.stop]), 1.0)
    return p.t_capture_ns.to_numpy(np.int64), out


def window_max(t, v, t0, half_ns, min_cover=0.5):
    """Max of v within +-half of t0; NaN when under `min_cover` of the window has data
    (impacts with orientation lost are caught by the lost-orientation rule instead)."""
    w = (t >= t0 - half_ns) & (t <= t0 + half_ns)
    m = w & np.isfinite(v)
    if len(t) > 1:
        dt = np.median(np.diff(t))
        if m.sum() < min_cover * (2 * half_ns / dt):
            return np.nan
    return float(v[m].max()) if m.any() else np.nan


def collect(session, imu_thresh, window_s):
    s = Path(session)
    sm = pd.read_csv(s / "outputs/smoothed.csv")
    poses = pd.read_csv(s / "outputs/poses.csv")
    truth = load_truth(s)
    imp, bg = [], []
    for h in sorted(int(x) for x in sm.helmet_id.dropna().unique()):
        t, w = omega_series(sm, h)
        if len(t) < 10:
            continue
        mag, dw = np.linalg.norm(w, axis=1), delta_omega(t, w)
        td, dv = dv_series(poses, h)
        ref = {}
        if truth:
            ims = [i["t_ns"] for i in truth["impacts"] if i["helmet_id"] == h]
            for i in truth["impacts"]:
                if i["helmet_id"] == h:
                    ref[i["t_ns"]] = float(np.linalg.norm(i["d_omega"]))
        elif (s / "impacts.csv").exists():
            ims = [i["t_ns"] for i in load_impacts_csv(s / "impacts.csv") if i["helmet_id"] == h]
        else:
            g = load_imu(s, h)
            ims = imu_impacts(g[0], g[1], imu_thresh) if g is not None else []
            for ti in ims:
                ref[ti] = window_max(g[0], np.linalg.norm(g[1], axis=1), ti, int(0.1e9))
        half = int(window_s * 1e9)
        for ti in ims:
            imp.append({"session": s.name, "helmet": h, "t_ns": ti, "ref_peak": ref.get(ti),
                        "omega": window_max(t, mag, ti, half), "domega": window_max(t, dw, ti, half),
                        "dv": window_max(td, dv, ti, half)})
        # background windows (0.1 s) at least 0.5 s from any impact
        for t0 in range(int(t[0]), int(t[-1]), half):
            if all(abs(t0 - ti) > 0.5e9 for ti in ims):
                bg.append({"omega": window_max(t, mag, t0, half // 2),
                           "domega": window_max(t, dw, t0, half // 2),
                           "dv": window_max(td, dv, t0, half // 2)})
    return imp, bg


def pick(values, recall, margin):
    v = np.sort(np.asarray([x for x in values if np.isfinite(x)]))
    if len(v) == 0:
        return None
    k = int(np.floor((1 - recall) * len(v)))
    return float(v[k] * margin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--recall", type=float, default=0.95)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--high-ref", type=float, help="reference peak (rad/s) of high-severity hits")
    ap.add_argument("--imu-impact-thresh", type=float, default=15.0)
    ap.add_argument("--window", type=float, default=0.1)
    ap.add_argument("--base", default="configs/thresholds.yaml")
    ap.add_argument("--write")
    ap.add_argument("--version")
    a = ap.parse_args()
    imp, bg = [], []
    for s in a.sessions:
        i, b = collect(s, a.imu_impact_thresh, a.window)
        imp += i
        bg += b
    if not imp:
        raise SystemExit("no impacts found in the given sessions")
    T = {k: pick([x[k] for x in imp], a.recall, a.margin) for k in ("omega", "domega", "dv")}
    high = [x for x in imp if a.high_ref and x["ref_peak"] and x["ref_peak"] >= a.high_ref]
    T["high"] = pick([x["omega"] for x in high], a.recall, a.margin) if high else None
    rep = {"impacts": len(imp), "background_windows": len(bg), "thresholds": T,
           "background_fire_rate": {k: (float(np.mean([x[k] > T[k] for x in bg
                                                       if np.isfinite(x[k])]))
                                        if T[k] is not None and bg else None)
                                    for k in ("omega", "domega", "dv")},
           "impact_table": imp}
    print(json.dumps({k: v for k, v in rep.items() if k != "impact_table"}, indent=2))
    if a.write:
        d = yaml.safe_load(open(a.base))
        d["version"] = a.version or d.get("version", "thresholds@v0") + "+tuned"
        d["rotation"]["T_omega_rad_s"] = T["omega"]
        d["rotation"]["T_domega_rad_s"] = T["domega"]
        d["rotation"]["T_high_rad_s"] = T["high"]
        d["linear"]["T_dv_widths_per_s"] = T["dv"]
        with open(a.write, "w") as f:
            f.write(f"# tuned by tools/tune_thresholds.py from {len(a.sessions)} session(s), "
                    f"{len(imp)} impacts, recall target {a.recall}, margin {a.margin}\n")
            yaml.safe_dump(d, f, sort_keys=False)
        Path(a.write).with_suffix(".tuning.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
