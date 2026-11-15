"""Validation metrics (spec 'Validation plan'): orientation error, omega error vs gyro,
tag coverage, trigger recall, false triggers per hour of motion, latency.

Ground truth comes from either
- a synthetic session's truth.json (exact orientation and impacts), or
- a bench IMU log aligned with tools/sync_imu.py (gyro = true angular velocity; impacts =
  gyro spikes above a sensor threshold, or a labelled impacts.csv).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import quat


def load_outputs(out_dir):
    out = Path(out_dir)
    poses = pd.read_csv(out / "poses.csv")
    sm = pd.read_csv(out / "smoothed.csv")
    run = json.loads((out / "run.json").read_text())
    return poses, sm, run


def load_truth(session_dir):
    p = Path(session_dir) / "truth.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_imu(session_dir, helmet_id):
    """Gyro on the CAPTURE clock (needs sync.json). Returns t_ns, w (N,3) rad/s."""
    s = Path(session_dir)
    meta = json.loads((s / "session.json").read_text())
    f = meta.get("imu", {}).get(str(helmet_id))
    sync_p = s / "sync.json"
    if f is None or not sync_p.exists():
        return None
    sync = json.loads(sync_p.read_text())
    d = pd.read_csv(s / f)
    t = (d.t_imu_ns.to_numpy(float) - sync["b_ns"]) / sync["a"]
    w = d[["gx", "gy", "gz"]].to_numpy(float)
    R = np.asarray(sync.get("R_helmet_imu", np.eye(3)))
    return t.astype(np.int64), w @ R.T


def orientation_error_static(poses: pd.DataFrame, truth: dict, helmet_id: int):
    """Per-frame angle (deg) between the pose and true orientation (raw poses)."""
    tq = {f["t_ns"]: next((np.array(h["q"]) for h in f["helmets"]
                           if h["helmet_id"] == helmet_id), None) for f in truth["frames"]}
    p = poses[(poses.helmet_id == helmet_id) & (poses.status == "ok")]
    errs = []
    for r in p.itertuples():
        q_true = tq.get(r.t_capture_ns)
        if q_true is not None:
            errs.append(np.degrees(quat.angle_between(np.array([r.qw, r.qx, r.qy, r.qz]),
                                                      q_true)))
    return np.array(errs)


def omega_truth_from_quats(truth, helmet_id):
    fr = truth["frames"]
    t = np.array([f["t_ns"] for f in fr])
    q = np.array([next(h["q"] for h in f["helmets"] if h["helmet_id"] == helmet_id)
                  for f in fr])
    w = quat.angular_velocity(q, t * 1e-9)
    return t[:-1], t[1:], w


def omega_error(sm: pd.DataFrame, helmet_id, t_ref0, w_ref, fast_frac=0.3, t_ref1=None):
    """Median | |w_video| - |w_ref| | / peak |w_ref| over fast-motion samples
    (|w_ref| > fast_frac * peak). w_ref sampled at t_ref0 (interval starts) or interpolated."""
    s = sm[sm.helmet_id == helmet_id]
    if s.empty:
        return None
    tv = s.t0_ns.to_numpy()
    wv = np.linalg.norm(s[["wx", "wy", "wz"]].to_numpy(float), axis=1)
    ref_mag = np.linalg.norm(w_ref, axis=1)
    if t_ref1 is not None:  # same intervals as the video: exact match on t0
        m = dict(zip(t_ref0, ref_mag, strict=True))
        r = np.array([m.get(t, np.nan) for t in tv])
    else:  # IMU at 1 kHz: average the gyro over each video interval
        t1 = s.t1_ns.to_numpy()
        r = np.array([ref_mag[(t_ref0 >= a) & (t_ref0 < b)].mean()
                      if np.any((t_ref0 >= a) & (t_ref0 < b)) else np.nan
                      for a, b in zip(tv, t1, strict=True)])
    ok = np.isfinite(r)
    if not ok.any():
        return None
    peak = np.nanmax(ref_mag)
    fast = ok & (r > fast_frac * peak)
    if not fast.any():
        return {"peak_ref": float(peak), "n_fast": 0}
    e = np.abs(wv[fast] - r[fast]) / peak
    return {"median_rel": float(np.median(e)), "p90_rel": float(np.percentile(e, 90)),
            "peak_ref": float(peak), "peak_video": float(wv.max()), "n_fast": int(fast.sum())}


def match_events(events, impacts, tol_s=0.1, min_level="medium"):
    """Recall / false triggers. impacts: [{'helmet_id', 't_ns'}]."""
    rank = {"low": 0, "medium": 1, "high": 2}
    ev = [e for e in events if rank[e["level"]] >= rank[min_level]]
    used = set()
    hits = []
    for im in impacts:
        best = None
        for i, e in enumerate(ev):
            if i in used or (e.get("helmet_id") not in (None, im["helmet_id"])):
                continue
            dt = abs(e["t_impact_ns"] - im["t_ns"]) * 1e-9
            if dt <= tol_s and (best is None or dt < best[1]):
                best = (i, dt)
        if best:
            used.add(best[0])
            hits.append({"t_ns": im["t_ns"], "helmet_id": im["helmet_id"],
                         "event_id": ev[best[0]]["event_id"], "level": ev[best[0]]["level"],
                         "dt_s": best[1], "latency_algo_s": ev[best[0]].get("latency_algo_s")})
        else:
            hits.append({"t_ns": im["t_ns"], "helmet_id": im["helmet_id"], "event_id": None})
    false = [e for i, e in enumerate(ev) if i not in used]
    n = len(impacts)
    return {"impacts": n, "detected": sum(h["event_id"] is not None for h in hits),
            "recall": (sum(h["event_id"] is not None for h in hits) / n) if n else None,
            "false_triggers": len(false), "hits": hits,
            "false": [f["event_id"] for f in false]}


def imu_impacts(t_ns, w, thresh_rad_s, min_sep_s=0.5):
    """Impacts from the gyro: |w| crossing `thresh` upward, at least min_sep apart."""
    mag = np.linalg.norm(w, axis=1)
    above = mag > thresh_rad_s
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    out, last = [], -np.inf
    for i in starts:
        if (t_ns[i] - last) * 1e-9 >= min_sep_s:
            out.append(int(t_ns[i]))
            last = t_ns[i]
    return out


def load_impacts_csv(path):
    with open(path) as f:
        return [{"helmet_id": int(r["helmet_id"]), "t_ns": int(r["t_ns"])}
                for r in csv.DictReader(f)]


def evaluate_session(session_dir, out_dir=None, imu_impact_thresh=None):
    s = Path(session_dir)
    out = Path(out_dir or s / "outputs")
    poses, sm, run = load_outputs(out)
    truth = load_truth(s)
    res = {"session": s.name, "frames": run["frames"], "tag_coverage": run["tag_coverage"],
           "throughput_fps": run["throughput_fps"], "per_helmet": {}}
    helmets = sorted(int(h) for h in poses.helmet_id.dropna().unique())
    impacts = []
    if truth:
        impacts = [{"helmet_id": i["helmet_id"], "t_ns": i["t_ns"]} for i in truth["impacts"]]
    elif (s / "impacts.csv").exists():
        impacts = load_impacts_csv(s / "impacts.csv")
    for h in helmets:
        r = {}
        if truth:
            e = orientation_error_static(poses, truth, h)
            if len(e):
                r["orientation_err_deg"] = {"median": float(np.median(e)),
                                            "p90": float(np.percentile(e, 90)), "n": len(e)}
            t0, t1, w = omega_truth_from_quats(truth, h)
            r["omega"] = omega_error(sm, h, t0, w, t_ref1=t1)
        else:
            imu = load_imu(s, h)
            if imu is not None:
                r["omega"] = omega_error(sm, h, imu[0], imu[1])
                if imu_impact_thresh and not impacts:
                    impacts += [{"helmet_id": h, "t_ns": t}
                                for t in imu_impacts(imu[0], imu[1], imu_impact_thresh)]
        hp = poses[poses.helmet_id == h]
        r["tag_coverage"] = float((hp.status == "ok").mean()) if len(hp) else None
        res["per_helmet"][str(h)] = r
    res["triggers"] = match_events(run["events"], impacts)
    dur_h = run["frames"] / max(run.get("fps", 120.0), 1) / 3600
    res["false_triggers_per_hour"] = res["triggers"]["false_triggers"] / dur_h if dur_h else None
    lat = [x["latency_algo_s"] for x in res["triggers"]["hits"] if x.get("latency_algo_s")]
    res["latency_algo_s_max"] = max(lat) if lat else None
    return res
