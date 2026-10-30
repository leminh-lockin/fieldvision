"""Full pipeline: detect + track helmets, metric positions, impact candidates, delta-V.

    python scripts/analyze_video.py VIDEO --weights runs/detect/<run>/weights/best.pt
        [--gt data/raw/nfl-impact-detection/train_labels.csv] [--out-dir runs/analyze]

Writes <out-dir>/<video>/annotated.mp4 and impacts.json. With --gt (Kaggle video labels
for this video) it also scores tracking ID continuity and impact-candidate recall against
the labelled impacts.

Delta-V is quoted ACROSS the viewing ray (camera X, Y). The along-ray (depth) component is
reported separately with its own, much larger, uncertainty; see fv.metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from fv.evaluate import iou_matrix
from fv.impact import (
    DEFAULT_DV_THRESHOLD,
    DEFAULT_PROXIMITY_WIDTHS,
    Candidate,
    TrackState,
    build_states,
    find_candidates,
)
from fv.kinematics import DEFAULT_WINDOW, delta_v, fit_velocity, refine_impact_time
from fv.labels import canonicalize
from fv.metric import (
    DEFAULT_HFOV_DEG,
    HELMET_WIDTH_M,
    Camera,
    across_ray_positions,
    position_sigma,
)
from fv.provenance import environment, git_state
from fv.track import DEFAULT_TRACKER, id_continuity, iter_frames, track_video

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- measurement


def measure(s: TrackState, t0: float, window: int) -> dict:
    """Delta-V of one track at impact time t0: across-ray (quoted) and along-ray."""
    i = int(np.argmin(np.abs(s.t - t0)))  # nearest sample (the track may be hidden at t0)
    p = across_ray_positions(s.centres, s.width_smooth, s.t, t0, helmet_width_m=s.helmet_m)
    across = delta_v(s.t, p, t0, window=window)
    along = delta_v(s.t, s.xyz[:, 2:], t0, window=window)
    return {
        "track_id": s.id,
        "box_width_px": round(float(s.width_smooth[i]), 1),
        "range_m_assumed_fov": round(float(s.xyz[i, 2]), 2),
        "across_ray": across.to_dict() if across else None,
        "along_ray": along.to_dict() if along else None,
        "along_ray_note": "not quotable: biased by box-width change with head yaw",
    }


def impact_time(states: dict[int, TrackState], c: Candidate, fps: float, window: int) -> float:
    """Refine the candidate frame to the two-line breakpoint of both helmets' across-ray
    tracks (candidate frames come out a few frames early; see refine_impact_time)."""
    t_guess = (c.frame - 1) / fps
    series = []
    for tid in (c.track_a, c.track_b):
        s = states[tid]
        p = across_ray_positions(s.centres, s.width_smooth, s.t, t_guess, helmet_width_m=s.helmet_m)
        if delta_v(s.t, p, t_guess, window=window) is not None:
            series.append((s.t, p))
    if not series:
        return t_guess
    return refine_impact_time(series, t_guess, search_s=5 / fps, window=window)


def quality(m: dict, sigma_px: float) -> dict:
    """Is this a measurement? Needs both windows, and fits no worse than the noise floor."""
    if m["across_ray"] is None:
        return {"ok": False, "reason": "too few frames on one side"}
    a = m["across_ray"]
    # expected per-axis across-ray noise D*sigma/w; residual is a 2-axis distance
    expected = HELMET_WIDTH_M * sigma_px / m["box_width_px"] * np.sqrt(2)
    worst = max(a["rms_before"], a["rms_after"])
    ok = worst <= 3 * expected
    return {
        "ok": bool(ok),
        "reason": "" if ok else "fit residual > 3x expected noise (curved path / ID switch)",
        "rms_worst_m": round(worst, 4),
        "rms_expected_m": round(float(expected), 4),
    }


def measured_sigma_px(states: dict[int, TrackState], n: int = 9) -> float:
    """Upper bound on detector centre jitter: median per-axis residual of n-frame line
    fits along every track (real curvature also counts, hence 'upper bound')."""
    res = []
    for s in states.values():
        for k in range(0, len(s.frames) - n + 1, n):
            f = s.frames[k : k + n]
            if f[-1] - f[0] != n - 1:  # contiguous only
                continue
            _, rms = fit_velocity(s.t[k : k + n], s.centres[k : k + n])
            res.append(rms * np.sqrt(n / (n - 2)) / np.sqrt(2))
    return float(np.median(res)) if res else float("nan")


def display_speed(s: TrackState, half: int = 4) -> np.ndarray:
    """Across-ray speed (m/s) per frame from a centred line fit, for the overlay only."""
    out = np.full(len(s.frames), np.nan)
    for i, f in enumerate(s.frames):
        sel = np.abs(s.frames - f) <= half
        if sel.sum() >= 5:
            p = across_ray_positions(
                s.centres[sel], s.width_smooth[sel], s.t[sel], s.t[i], helmet_width_m=s.helmet_m
            )
            v, _ = fit_velocity(s.t[sel], p)
            out[i] = np.linalg.norm(v)
    return out


# ---------------------------------------------------------------- ground truth


def load_gt(csv_path: Path, video: str):
    raw = pd.read_csv(csv_path)
    df = canonicalize(raw, ("video", "frame", "label", "left", "top", "width", "height"))
    sel = df["video"] == video
    if not sel.any():
        return None, None
    df = df[sel].copy()
    df["impact"] = raw.loc[sel, "impact"].fillna(0).to_numpy() if "impact" in raw else 0
    for k in ("impactType", "confidence", "visibility"):
        if k in raw:
            df[k] = raw.loc[sel, k].to_numpy()
    df["x1"] = df["left"] + df["width"]
    df["y1"] = df["top"] + df["height"]
    ident = {}
    for lab, g in df.groupby("label"):
        ident[lab] = {
            int(f): np.array([r.left, r.top, r.x1, r.y1], float)
            for f, r in zip(g["frame"], g.itertuples(), strict=True)
        }
    impacts = df[df["impact"] == 1]
    return ident, impacts


def track_at(states: dict[int, TrackState], frame: int, box: np.ndarray, tol: int = 2):
    """Track whose box best overlaps `box` at `frame` (or within +-tol frames)."""
    best, best_iou = None, 0.3
    for df in sorted(range(-tol, tol + 1), key=abs):
        for s in states.values():
            i = s.index(frame + df)
            if i is None:
                continue
            iou = iou_matrix(box[None], s.boxes[i][None])[0, 0]
            if iou > best_iou:
                best, best_iou = s.id, iou
        if best is not None:
            return best
    return None


def score_impacts(states, candidates: list[Candidate], impacts: pd.DataFrame, tol: int) -> dict:
    rows = []
    for r in impacts.itertuples():
        box = np.array([r.left, r.top, r.x1, r.y1], float)
        tid = track_at(states, int(r.frame), box)
        hit = None
        if tid is not None:
            for c in candidates:
                if abs(c.frame - r.frame) <= tol and tid in (c.track_a, c.track_b):
                    hit = c
                    break
        rows.append(
            {
                "frame": int(r.frame),
                "label": r.label,
                "type": getattr(r, "impactType", None),
                "confidence": getattr(r, "confidence", None),
                "visibility": getattr(r, "visibility", None),
                "box_width_px": int(r.width),
                "track_id": tid,
                "tracked": tid is not None,
                "candidate_frame": hit.frame if hit else None,
                "found": hit is not None,
            }
        )
    n = len(rows)
    tracked = sum(r["tracked"] for r in rows)
    found = sum(r["found"] for r in rows)
    hel = [r for r in rows if r["type"] == "Helmet"]
    near = 0
    for c in candidates:
        for r in rows:
            if abs(c.frame - r["frame"]) <= tol and r["track_id"] in (c.track_a, c.track_b):
                near += 1
                break
    return {
        "frame_tolerance": tol,
        "labelled_impacts": n,
        "tracked_at_impact": tracked,
        "found_by_candidates": found,
        "recall": found / n if n else None,
        "recall_given_tracked": found / tracked if tracked else None,
        "helmet_type": {"n": len(hel), "found": sum(r["found"] for r in hel)},
        "candidates_near_a_labelled_impact": near,
        "impacts": rows,
    }


# ---------------------------------------------------------------- rendering

FLASH_FRAMES = 12


def color_for(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid * 7919)
    c = rng.integers(80, 256, 3)
    return int(c[0]), int(c[1]), int(c[2])


def render(video, out_mp4, states, speeds, events, gt_impacts, fps, size):
    w, h = size
    tmp = out_mp4.with_suffix(".mp4v.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    gt_by_frame = {}
    if gt_impacts is not None:
        for r in gt_impacts.itertuples():
            gt_by_frame.setdefault(int(r.frame), []).append(r)
    for n, frame in iter_frames(video):
        for s in states.values():
            i = s.index(n)
            if i is None:
                continue
            x0, y0, x1, y1 = s.boxes[i].round().astype(int)
            col = color_for(s.id)
            cv2.rectangle(frame, (x0, y0), (x1, y1), col, 1)
            sp = speeds[s.id][i]
            txt = f"{s.id}" + (f" {sp:.1f}" if np.isfinite(sp) else "")
            cv2.putText(frame, txt, (x0, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
        # GT impact markers: green ring for a few frames
        for f0, rs in gt_by_frame.items():
            if 0 <= n - f0 < 10:
                for r in rs:
                    c = (int(r.left + r.width / 2), int(r.top + r.height / 2))
                    cv2.circle(frame, c, int(max(r.width, r.height)), (0, 220, 0), 2)
        # Impact flash: red border fading out, red boxes, large delta-V
        active = [e for e in events if 0 <= n - e["frame"] < FLASH_FRAMES]
        # Per helmet: largest active delta-V (clean fits preferred), one label each.
        per_track: dict[int, tuple[bool, float | None]] = {}
        for e in active:
            for m in e["measurement"]:
                tid = m.get("track_id")
                if tid is None:
                    continue
                a = m.get("across_ray")
                dv = a["dv_magnitude"] if a else None
                key = (m["quality"]["ok"], dv if dv is not None else -1.0)
                old = per_track.get(tid)
                if old is None or key > (old[0], old[1] if old[1] is not None else -1.0):
                    per_track[tid] = (m["quality"]["ok"], dv)
        clean = [e for e in active if e["quality_ok"]]
        if clean:
            alpha = max(1 - (n - e["frame"]) / FLASH_FRAMES for e in clean)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w - 1, h - 1), (0, 0, 255), 24)
            frame = cv2.addWeighted(overlay, 0.8 * alpha, frame, 1 - 0.8 * alpha, 0)
        top = max(
            (tid for tid, (ok, dv) in per_track.items() if ok and dv is not None),
            key=lambda t: per_track[t][1],
            default=None,
        )
        for tid, (ok, dv) in per_track.items():
            s = states[tid]
            i = int(np.argmin(np.abs(s.frames - n)))
            if abs(int(s.frames[i]) - n) > 6:
                continue
            x0, y0, x1, y1 = s.boxes[i].round().astype(int)
            col = (0, 0, 255) if ok else (0, 140, 255)
            cv2.rectangle(frame, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), col, 2 if ok else 1)
            if tid == top:
                continue
            txt = f"{dv:.1f}" if dv is not None else "n/a"
            cv2.putText(frame, txt, (x1 + 4, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        if top is not None:
            s = states[top]
            i = int(np.argmin(np.abs(s.frames - n)))
            x0, y0 = s.boxes[i][:2].round().astype(int)
            label = f"dV {per_track[top][1]:.1f} m/s"
            org = (int(min(x0, w - 260)), int(max(y0 - 30, 60)))
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 6)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 2)
        hud = f"frame {n}  tracks {sum(s.index(n) is not None for s in states.values())}"
        cv2.putText(frame, hud, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(
            frame,
            "id speed(m/s, across-ray) | red: impact candidate dV | green ring: labelled impact",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        vw.write(frame)
    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                str(out_mp4),
            ],
            check=True,
        )
        tmp.unlink()
    else:
        tmp.rename(out_mp4)


# ---------------------------------------------------------------- main


def model_info(weights: Path) -> dict:
    info = {
        "weights": str(weights.resolve()),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    prov = weights.resolve().parents[1] / "provenance.json"
    if prov.exists():
        p = json.loads(prov.read_text())
        info["train_run"] = str(prov.parent)
        info["train_git_commit"] = p.get("git", {}).get("commit")
        info["train_labels_sha256"] = p.get("labels_sha256")
    res = weights.resolve().parents[1] / "results.csv"
    if res.exists():
        info["train_epochs_completed"] = len(res.read_text().strip().splitlines()) - 1
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/analyze")
    ap.add_argument("--gt", type=Path, help="Kaggle video label CSV (train_labels.csv)")
    ap.add_argument(
        "--hfov",
        type=float,
        default=DEFAULT_HFOV_DEG,
        help="assumed horizontal FOV in degrees (sets f; affects depth only)",
    )
    ap.add_argument("--helmet-width", type=float, default=HELMET_WIDTH_M)
    ap.add_argument("--conf", type=float, default=0.1, help="detector conf fed to ByteTrack")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tracker", default=DEFAULT_TRACKER)
    ap.add_argument("--device", default="0")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="frames per delta-V fit")
    ap.add_argument("--proximity", type=float, default=DEFAULT_PROXIMITY_WIDTHS)
    ap.add_argument("--dv-threshold", type=float, default=DEFAULT_DV_THRESHOLD)
    ap.add_argument("--frame-tol", type=int, default=4, help="GT impact matching tolerance")
    args = ap.parse_args()

    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    from ultralytics import YOLO

    out = args.out_dir / args.video.stem
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    model = YOLO(str(args.weights))
    tracks, meta = track_video(
        model,
        args.video,
        conf=args.conf,
        imgsz=args.imgsz,
        tracker=args.tracker,
        device=args.device,
        half=args.device != "cpu",
    )
    t_track = time.perf_counter() - t_start
    cam = Camera(meta.width, meta.height, args.hfov)
    states = build_states(tracks, meta.fps, cam, args.helmet_width)
    candidates = find_candidates(states, args.proximity, args.dv_threshold)
    sigma_px = measured_sigma_px(states)

    events = []
    for c in candidates:
        t0 = impact_time(states, c, meta.fps, args.window)
        ma = measure(states[c.track_a], t0, args.window)
        mb = measure(states[c.track_b], t0, args.window)
        qa, qb = quality(ma, sigma_px), quality(mb, sigma_px)
        dvs = [m["across_ray"]["dv_magnitude"] for m in (ma, mb) if m and m["across_ray"]]
        events.append(
            {
                "frame": c.frame,
                "impact_time_s": round(t0, 4),
                "impact_frame_refined": round(t0 * meta.fps + 1, 1),
                "track_a": c.track_a,
                "track_b": c.track_b,
                "separation_helmet_widths": round(c.separation_widths, 2),
                "detection_score_mps": [round(c.score_a, 3), round(c.score_b, 3)],
                "frames_flagged": c.n_frames_flagged,
                "dv_across_max": max(dvs) if dvs else None,
                "quality_ok": qa["ok"] and qb["ok"],
                "measurement": [{**(ma or {}), "quality": qa}, {**(mb or {}), "quality": qb}],
            }
        )

    widths = np.concatenate([s.width_smooth for s in states.values()]) if states else np.zeros(0)
    errs = position_sigma(widths, cam, sigma_px, args.helmet_width) if len(widths) else {}
    report = {
        "video": str(args.video.resolve()),
        "model": {**model_info(args.weights), **environment()},
        "pipeline_git": git_state(ROOT),
        "camera": cam.to_dict(),
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "video_meta": {
            "fps": meta.fps,
            "width": meta.width,
            "height": meta.height,
            "n_frames": meta.n_frames,
        },
        "tracking": {
            "n_tracks": len(tracks),
            "n_tracks_used": len(states),
            "seconds": round(t_track, 1),
        },
        "error_model": {
            "sigma_px_measured_upper_bound": round(sigma_px, 3),
            "helmet_width_px_median": round(float(np.median(widths)), 1) if len(widths) else None,
            "position_sigma_across_ray_m_median": round(float(np.median(errs["across_m"])), 4)
            if errs
            else None,
            "position_sigma_along_ray_m_median": round(float(np.median(errs["along_m"])), 4)
            if errs
            else None,
            "note": "across-ray is the quoted direction; along-ray (depth) also scales with the "
            "assumed FOV and is not quoted",
        },
        "candidates_per_play": len(events),
        "candidates_quality_ok": sum(e["quality_ok"] for e in events),
        "impacts": events,
    }

    gt_impacts = None
    if args.gt:
        ident, gt_impacts = load_gt(args.gt, args.video.name)
        if ident is None:
            print(f"note: {args.video.name} not in {args.gt}; no ground-truth scoring")
        else:
            report["gt_tracking"] = id_continuity(tracks, ident)
            report["gt_impacts"] = score_impacts(states, candidates, gt_impacts, args.frame_tol)

    (out / "impacts.json").write_text(json.dumps(report, indent=2, default=float))
    (out / "tracks.json").write_text(
        json.dumps(
            {
                str(tid): {
                    "frames": [int(f) for f in t.frames],
                    "boxes_xyxy": [[round(float(x), 1) for x in b] for b in t.boxes],
                    "conf": [round(float(c), 3) for c in t.conf],
                }
                for tid, t in tracks.items()
            }
        )
    )
    speeds = {tid: display_speed(s) for tid, s in states.items()}
    render(
        args.video,
        out / "annotated.mp4",
        states,
        speeds,
        events,
        gt_impacts,
        meta.fps,
        (meta.width, meta.height),
    )

    print(
        f"{meta.n_frames} frames, {len(tracks)} tracks ({t_track:.0f}s tracking on "
        f"{args.device}); camera f={cam.f:.0f}px (assumed {args.hfov:g} deg HFOV)"
    )
    em = report["error_model"]
    print(
        f"position 1-sigma: across-ray {em['position_sigma_across_ray_m_median'] * 100:.1f} cm, "
        f"along-ray {em['position_sigma_along_ray_m_median'] * 100:.0f} cm "
        f"(median helmet {em['helmet_width_px_median']} px, sigma_px<={sigma_px:.2f})"
    )
    print(
        f"impact candidates: {len(events)} this play, {report['candidates_quality_ok']} with "
        f"clean fits"
    )
    if "gt_tracking" in report:
        g = report["gt_tracking"]
        print(
            f"tracking vs labels: coverage {g['coverage']:.3f}, ID switches "
            f"{g['id_switches']}, gaps {g['gaps']}"
        )
        gi = report["gt_impacts"]
        print(
            f"labelled impacts: {gi['labelled_impacts']}, tracked {gi['tracked_at_impact']}, "
            f"found by candidates {gi['found_by_candidates']} (+-{gi['frame_tolerance']} fr)"
        )
    print(f"wrote {out / 'annotated.mp4'}\nwrote {out / 'impacts.json'}")


if __name__ == "__main__":
    main()
