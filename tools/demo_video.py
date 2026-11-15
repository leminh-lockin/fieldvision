#!/usr/bin/env python
"""Annotated demo video of a processed session: helmet boxes and IDs, solved pose axes
(x red = forward, y green = left, z blue = up), pose status, a live |omega| trace per helmet,
and an alert banner when an event fires (coloured by level). Played in slow motion.

  tools/demo_video.py data/sessions/synthetic/impact_40 --out demo/impact_40.mp4 [--slow 4]
Run the pipeline on the session first (tools/run.py or tools/replay.py) so outputs/ exists.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    import _paths  # noqa: F401
except ImportError:
    pass
from headimpact import quat

COLORS = {"high": (40, 40, 230), "medium": (0, 165, 255), "low": (160, 160, 160)}
TRACE = [(255, 200, 0), (0, 220, 120), (220, 120, 255), (0, 200, 255)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--outputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slow", type=float, default=4.0, help="slow-motion factor")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    s = Path(a.session)
    out_dir = Path(a.outputs or s / "outputs")
    meta = json.loads((s / "session.json").read_text())
    cam = meta["cameras"]["cam0"]
    K = np.array(cam["camera"]["K"], float)
    dist = np.array(cam["camera"]["dist"], float)
    t_ns = pd.read_csv(s / cam["frames"]).t_capture_ns.to_numpy()
    poses = pd.read_csv(out_dir / "poses.csv")
    sm = pd.read_csv(out_dir / "smoothed.csv")
    sm["w"] = np.linalg.norm(sm[["wx", "wy", "wz"]].to_numpy(float), axis=1)
    run = json.loads((out_dir / "run.json").read_text())
    events = run["events"]
    truth_p = s / "truth.json"
    impacts = json.loads(truth_p.read_text())["impacts"] if truth_p.exists() else []
    fps = float(cam["camera"].get("fps", 120))
    by_t = {t: g for t, g in poses.groupby("t_capture_ns")}
    tracks = sorted(sm.track_id.unique())
    color_of = {tid: TRACE[i % len(TRACE)] for i, tid in enumerate(tracks)}

    cap = cv2.VideoCapture(str(s / cam["video"]))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    PH = 170  # plot strip height
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H + PH}", "-r", str(fps / a.slow), "-i", "-", "-c:v", "libx264",
         "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(outp)], stdin=subprocess.PIPE)
    t0, t_end = t_ns[0], t_ns[-1]
    w_max = max(20.0, float(np.nanmax(sm.w)) * 1.1 if len(sm) else 20.0)

    def px(t):
        return int(60 + (t - t0) / max(t_end - t0, 1) * (W - 80))

    def py(w):
        return int(H + PH - 25 - min(w, w_max) / w_max * (PH - 45))

    i = 0
    while True:
        ok, img = cap.read()
        if not ok or i >= len(t_ns):
            break
        t = t_ns[i]
        g = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        canvas = np.zeros((H + PH, W, 3), np.uint8)
        canvas[:H] = g
        for r in by_t.get(t, pd.DataFrame()).itertuples():
            col = color_of.get(r.track_id, (255, 255, 255))
            x0, y0, x1, y1 = int(r.x0), int(r.y0), int(r.x1), int(r.y1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, 2)
            hid = "?" if pd.isna(r.helmet_id) else int(r.helmet_id)
            label = f"helmet {hid}  track {r.track_id}"
            if r.status == "ok":
                label += f"  {int(r.n_tags)} tag{'s' if r.n_tags > 1 else ''}"
                q = np.array([r.qw, r.qx, r.qy, r.qz])
                rv = quat.to_rvec(q)
                tv = np.array([r.tx, r.ty, r.tz])
                L = 0.15
                pts, _ = cv2.projectPoints(np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], float),
                                           rv, tv, K, dist)
                pts = pts.reshape(-1, 2).astype(int)
                for k, c in zip((1, 2, 3), ((0, 0, 255), (0, 200, 0), (255, 80, 0)), strict=True):
                    cv2.arrowedLine(canvas, tuple(pts[0]), tuple(pts[k]), c, 3, tipLength=0.2)
            else:
                label += "  ORIENTATION UNKNOWN"
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 255), 3)
            cv2.putText(canvas, label, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        # |omega| traces up to the current time (smoothed output, i.e. what the pipeline sees)
        cv2.rectangle(canvas, (0, H), (W, H + PH), (25, 25, 25), -1)
        for wv in range(0, int(w_max) + 1, 10):
            cv2.line(canvas, (60, py(wv)), (W - 20, py(wv)), (55, 55, 55), 1)
            cv2.putText(canvas, f"{wv}", (20, py(wv) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(canvas, "|omega| rad/s (smoothed)", (60, H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)
        for im in impacts:
            cv2.line(canvas, (px(im["t_ns"]), H + 25), (px(im["t_ns"]), H + PH - 20), (90, 90, 90), 1)
            cv2.putText(canvas, "true impact", (px(im["t_ns"]) - 90, H + 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (150, 150, 150), 1)
        for tid in tracks:
            d = sm[(sm.track_id == tid) & (sm.t0_ns <= t)].sort_values("t0_ns")
            if len(d) > 1:
                # break the line where orientation was unknown (no smoothed samples)
                gap = np.r_[False, d.t0_ns.to_numpy()[1:] != d.t1_ns.to_numpy()[:-1]]
                for seg in np.split(np.arange(len(d)), np.flatnonzero(gap)):
                    if len(seg) > 1:
                        p = np.stack([[px(a), py(b)] for a, b in
                                      zip(d.t0_ns.iloc[seg], d.w.iloc[seg], strict=True)])
                        cv2.polylines(canvas, [p.astype(np.int32)], False, color_of[tid], 2)
        cv2.line(canvas, (px(t), H + 25), (px(t), H + PH - 20), (255, 255, 255), 1)
        # events: banner from the moment the pipeline decided (impact + latency) for 1 s
        y = 34
        for e in events:
            t_dec = e["t_impact_ns"] + int((e.get("latency_algo_s") or 0) * 1e9)
            if e["level"] != "low":
                c = COLORS[e["level"]]
                cv2.circle(canvas, (px(e["t_impact_ns"]), py(e["peak_omega_rad_s"] or 0)), 6, c, -1)
            if t_dec <= t < t_dec + int(1.0e9 * 1):
                c = COLORS[e["level"]]
                txt = (f"{e['level'].upper()} IMPACT  helmet {e['helmet_id']}  peak w "
                       f"{e['peak_omega_rad_s'] if e['peak_omega_rad_s'] is not None else 'n/a'} rad/s  "
                       f"dw {e['delta_omega_rad_s'] if e['delta_omega_rad_s'] is not None else 'n/a'}  "
                       f"[{', '.join(e['triggers'])}]  decided {e['latency_algo_s']:.2f} s after impact")
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(canvas, (10, y - 24), (20 + tw, y + 8), c, -1)
                cv2.putText(canvas, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y += 40
        cv2.putText(canvas, f"{a.title}   t = {(t - t0) / 1e9:5.3f} s   {fps:.0f} fps shown {a.slow:g}x slower",
                    (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        ff.stdin.write(canvas.tobytes())
        i += 1
    ff.stdin.close()
    ff.wait()
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
