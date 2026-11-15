#!/usr/bin/env python
"""Annotated demo of REAL footage processed by the detector / tracker / contact / linear
half of the pipeline (tools/nfl_session.py sessions: no tags, so no orientation).

Overlays: every tracked helmet (thin box), helmets the pipeline FLAGGED around each
event's impact time (orange = medium; label shows the trigger), the dataset's LABELLED
impacts (red), a timeline strip (red = labelled impact, green = flagged and matches a label
within 0.1 s, orange = flag with no label) and running counts. Slow motion.

  tools/demo_video_real.py data/sessions/nfl/57700_001264_Endzone --out data/demo/real_57700_Endzone.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slow", type=float, default=3.0)
    ap.add_argument("--tol", type=float, default=0.1, help="match tolerance, s")
    a = ap.parse_args()
    s = Path(a.session)
    meta = json.loads((s / "session.json").read_text())
    fps = meta["cameras"]["cam0"]["camera"]["fps"]
    t_ns = pd.read_csv(s / "cam0_frames.csv").t_capture_ns.to_numpy()
    poses = pd.read_csv(s / "outputs/poses.csv")
    events = [e for e in json.loads((s / "outputs/run.json").read_text())["events"]
              if e["level"] != "low"]
    gt = pd.read_csv(s / "gt_boxes.csv")
    imp = gt[(gt.impact == 1) & (gt.confidence > 1) & (gt.visibility > 0)]
    imp_t = imp.t_ns.to_numpy()
    tol = int(a.tol * 1e9)
    # A flag is correct only if it is on the labelled helmet: its track's box at the flag
    # time overlaps (IoU >= 0.3) a labelled impact box within +-tol.
    pidx = poses.set_index(["t_capture_ns", "track_id"])
    imp_boxes = np.c_[imp.left, imp.top, imp.left + imp.width, imp.top + imp.height].astype(float)
    lab_hit = np.zeros(len(imp), bool)
    ev_ok = []
    for e in events:
        try:
            r = pidx.loc[(e["t_impact_ns"], e["track_id"])]
            b = np.array([r.x0, r.y0, r.x1, r.y1], float)
        except KeyError:
            ev_ok.append(False)
            continue
        near = np.abs(imp_t - e["t_impact_ns"]) <= tol
        ix0 = np.maximum(b[0], imp_boxes[:, 0])
        iy0 = np.maximum(b[1], imp_boxes[:, 1])
        ix1 = np.minimum(b[2], imp_boxes[:, 2])
        iy1 = np.minimum(b[3], imp_boxes[:, 3])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        union = (b[2] - b[0]) * (b[3] - b[1]) + imp.width.to_numpy() * imp.height.to_numpy() - inter
        m = near & (inter / np.maximum(union, 1) >= 0.3)
        lab_hit |= m
        ev_ok.append(bool(m.any()))
    summary = {"labelled": int(len(imp)), "caught": int(lab_hit.sum()), "flags": len(events),
               "flags_on_labelled_helmet": int(sum(ev_ok))}
    print(json.dumps({s.name: summary}))
    by_t = {t: g for t, g in poses.groupby("t_capture_ns")}
    win = int(0.15e9)

    cap = cv2.VideoCapture(str(s / "cam0.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    PH = 120
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H + PH}", "-r", str(fps / a.slow), "-i", "-", "-c:v", "libx264", "-preset",
         "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    t0, t1 = t_ns[0], t_ns[-1]

    def px(t):
        return int(20 + (t - t0) / max(t1 - t0, 1) * (W - 40))

    i = 0
    while True:
        ok, img = cap.read()
        if not ok or i >= len(t_ns):
            break
        t = t_ns[i]
        c = np.zeros((H + PH, W, 3), np.uint8)
        c[:H] = img
        fr = by_t.get(t)
        boxes = {} if fr is None else {r.track_id: (r.x0, r.y0, r.x1, r.y1) for r in fr.itertuples()}
        for b in boxes.values():
            cv2.rectangle(c, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (230, 200, 60), 1)
        for r in imp[np.abs(imp.t_ns - t) <= win].itertuples():  # labelled impacts
            cv2.rectangle(c, (r.left - 3, r.top - 3), (r.left + r.width + 3, r.top + r.height + 3),
                          (40, 40, 240), 3)
            cv2.putText(c, "LABELLED IMPACT", (r.left - 3, r.top + r.height + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 240), 2)
        for e, okm in zip(events, ev_ok, strict=True):  # flagged by the pipeline
            if abs(e["t_impact_ns"] - t) <= win and e["track_id"] in boxes:
                b = boxes[e["track_id"]]
                col = (60, 200, 60) if okm else (0, 165, 255)
                cv2.rectangle(c, (int(b[0]) - 7, int(b[1]) - 7), (int(b[2]) + 7, int(b[3]) + 7), col, 2)
                cv2.putText(c, "FLAGGED: " + "+".join(e["triggers"]), (int(b[0]) - 7, int(b[1]) - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
        # timeline
        cv2.rectangle(c, (0, H), (W, H + PH), (25, 25, 25), -1)
        cv2.putText(c, "labelled impacts (red: caught / grey: missed)", (20, H + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(c, "flags (green: matches a label / orange: no label)", (20, H + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        for ti, hit in zip(imp_t, lab_hit, strict=True):
            cv2.line(c, (px(ti), H + 28), (px(ti), H + 50), (40, 40, 240) if hit else (130, 130, 130), 2)
        for e, okm in zip(events, ev_ok, strict=True):
            x = px(e["t_impact_ns"])
            cv2.line(c, (x, H + 78), (x, H + 100), (60, 200, 60) if okm else (0, 165, 255), 1)
        cv2.line(c, (px(t), H + 24), (px(t), H + PH - 8), (255, 255, 255), 1)
        n_l = int(np.sum(imp_t <= t))
        n_c = int(np.sum([h for ti, h in zip(imp_t, lab_hit, strict=True) if ti <= t]))
        n_f = int(np.sum([not o for e, o in zip(events, ev_ok, strict=True) if e["t_impact_ns"] <= t]))
        hdr = (f"REAL NFL footage ({s.name}), 60 fps, shown {a.slow:g}x slower | detector + tracker + "
               f"contact/linear only (no tags -> no orientation)")
        cv2.rectangle(c, (0, 0), (W, 52), (0, 0, 0), -1)
        cv2.putText(c, hdr, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(c, f"t={(t - t0) / 1e9:5.2f}s   labelled impacts so far {n_l}, caught {n_c}   "
                       f"flags with no label so far {n_f}", (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)
        ff.stdin.write(c.tobytes())
        i += 1
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
