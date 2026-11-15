#!/usr/bin/env python
"""Align IMU clocks with the video capture clock, using the LED flash + helmet tap made at
the start and end of every recording.

  video: LED brightness in a small ROI -> rising edges = flash times (capture clock)
  IMU:   accelerometer magnitude spikes -> tap times (IMU clock)
  fit    t_imu = a * t_capture + b on the first and last pairs (offset + drift)
Writes <session>/sync.json {a, b_ns, residual_ms, ...}. With --align-rotation it also
estimates the IMU -> helmet rotation from gyro vs video angular velocity (Kabsch), which
needs a pipeline run first (outputs/smoothed.csv).
"""
import argparse
import json
from pathlib import Path

try:
    import _paths  # noqa: F401
except ImportError:  # imported as a package module (tests)
    pass
import cv2
import numpy as np
import pandas as pd
from headimpact.session import read_frames_csv


def led_flashes(video, t_ns, xy, r=8, k=6.0):
    cap = cv2.VideoCapture(str(video))
    vals = []
    x, y = xy
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = img[:, :, 0] if img.ndim == 3 else img
        vals.append(float(g[max(0, y - r):y + r, max(0, x - r):x + r].mean()))
    v = np.asarray(vals)
    base, spread = np.median(v), np.median(np.abs(v - np.median(v))) + 1.0
    on = v > base + k * spread
    edges = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    return [int(t_ns[i]) for i in edges if i < len(t_ns)]


def imu_taps(df, thresh=100.0, min_sep_s=0.5):
    a = np.linalg.norm(df[["ax", "ay", "az"]].to_numpy(float), axis=1)
    t = df.t_imu_ns.to_numpy(np.int64)
    on = a > thresh
    out, last = [], -np.inf
    for i in np.flatnonzero(on & ~np.r_[False, on[:-1]]):
        if (t[i] - last) * 1e-9 > min_sep_s:
            out.append(int(t[i]))
            last = t[i]
    return out


def fit_clock(flash_ns, tap_ns):
    if len(flash_ns) < 1 or len(tap_ns) < 1:
        raise SystemExit(f"need sync events: {len(flash_ns)} flashes, {len(tap_ns)} taps")
    n = min(len(flash_ns), len(tap_ns))
    if n == 1:
        return 1.0, tap_ns[0] - flash_ns[0], [0.0]
    f = np.array([flash_ns[0], flash_ns[n - 1]], float)
    t = np.array([tap_ns[0], tap_ns[n - 1]], float)
    a = (t[1] - t[0]) / (f[1] - f[0])
    b = t[0] - a * f[0]
    res = [(tap_ns[i] - (a * flash_ns[i] + b)) * 1e-6 for i in range(n)]
    return a, b, res


def kabsch(src, dst):
    H = src.T @ dst
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--camera", default="cam0")
    ap.add_argument("--led", help="x,y of the LED in the image (default session.json led_xy)")
    ap.add_argument("--tap-thresh", type=float, default=100.0, help="m/s^2")
    ap.add_argument("--helmet", help="helmet ID whose IMU to sync (default: first)")
    ap.add_argument("--align-rotation", action="store_true")
    a = ap.parse_args()
    s = Path(a.session)
    meta = json.loads((s / "session.json").read_text())
    cam = meta["cameras"][a.camera]
    t_ns = read_frames_csv(s / cam["frames"])
    xy = tuple(int(v) for v in a.led.split(",")) if a.led else tuple(meta["led_xy"])
    flashes = led_flashes(s / cam["video"], t_ns, xy)
    hid = a.helmet or next(iter(meta["imu"]))
    imu = pd.read_csv(s / meta["imu"][hid])
    taps = imu_taps(imu, a.tap_thresh)
    A, B, res = fit_clock(flashes, taps)
    out = {"helmet_id": int(hid), "a": A, "b_ns": B, "flashes_ns": flashes, "taps_imu_ns": taps,
           "residual_ms": res, "R_helmet_imu": np.eye(3).tolist()}
    if a.align_rotation:
        sm = pd.read_csv(s / "outputs" / "smoothed.csv")
        sm = sm[sm.helmet_id == int(hid)]
        t_imu = (imu.t_imu_ns.to_numpy(float) - B) / A
        g = imu[["gx", "gy", "gz"]].to_numpy(float)
        wv = sm[["wx", "wy", "wz"]].to_numpy(float)
        tm = ((sm.t0_ns + sm.t1_ns) / 2).to_numpy(float)
        gi = np.stack([np.interp(tm, t_imu, g[:, i]) for i in range(3)], 1)
        fast = np.linalg.norm(gi, axis=1) > 2.0
        if fast.sum() >= 10:
            R = kabsch(gi[fast], wv[fast])
            out["R_helmet_imu"] = R.tolist()
            out["rotation_fit_rms_rad_s"] = float(np.sqrt(((gi[fast] @ R.T - wv[fast]) ** 2)
                                                          .sum(1).mean()))
    (s / "sync.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("a", "b_ns", "residual_ms")}, indent=2))


if __name__ == "__main__":
    main()
