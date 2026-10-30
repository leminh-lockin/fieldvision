"""Validate the system against real ground truth -> reports/accuracy.md (+ PNGs, JSON).

    python scripts/validate.py --weights runs/detect/<run>/weights/best.pt [--device 0]

1. Detection: precision / recall / F1 at the deployment confidence on the held-out TEST
   games, by helmet pixel width.
2. Position: our per-track metric helmet positions vs NGS shoulder-pad tracking on
   nfl-player-contact-detection plays. Rigid transform fitted on identity-verified samples
   in the first 0.5 s after the snap,
   errors split along / across the viewing ray, pad-vs-helmet bias separated from scatter.
3. Impacts: candidates vs player-player contact labels on the same plays (precision,
   recall, timing offset), plus a threshold sweep. Also vs the helmet-impact labels of
   the impact-detection TEST-game videos.

Every number in the report is computed here from the inputs it lists (file SHA-256s,
weights SHA-256, git commit, plays); accuracy.json holds the same numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_video import impact_time, load_gt, score_impacts  # noqa: E402

from fv.contact import LinkedCandidate, contact_steps, onsets, pair  # noqa: E402
from fv.contact import score as score_contacts  # noqa: E402
from fv.evaluate import WIDTH_BUCKETS  # noqa: E402
from fv.impact import DEFAULT_DV_THRESHOLD, DEFAULT_PROXIMITY_WIDTHS, build_states, find_candidates  # noqa: E402  # noqa: E402
from fv.metric import HELMET_WIDTH_M, Camera  # noqa: E402
from fv.ngs import (  # noqa: E402
    YARD_M,
    decompose,
    facing_offset,
    kabsch,
    lift,
    link_tracks,
    video_frame_of_step,
)
from fv.provenance import environment, git_state  # noqa: E402
from fv.track import Track, VideoMeta, track_video  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CONTACT = RAW / "nfl-player-contact-detection"
IMPACT = RAW / "nfl-impact-detection"
DEFAULT_PLAYS = ("58168_003392", "58172_003247", "58173_003606", "58174_001792")
VIEWS = ("Endzone", "Sideline")

# Fit window: steps 0..5 = first 0.5 s after the snap. Not pre-snap: identity can only be
# verified per sample where train_baseline_helmets has boxes, which starts at frame 290
# (~the snap). Linking whole tracks by majority vote and trusting their pre-snap segments
# put half the players on the wrong NGS trace (homography reprojection 30-125 px for those
# players vs 2-10 px for the rest) because of ID switches at the snap.
FIT_STEPS = (0, 5)
CONTACT_TOL_S = 0.25
RANGE_BINS = (0, 20, 30, 40, 60, 1000)
DV_SWEEP = (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0)
PROX_SWEEP = (1.5, 2.0, 3.0)

# Chart palette: dataviz reference categorical slots 1-3, validated on the light surface
# (aqua is < 3:1 contrast: every chart carries a legend and the report has tables).
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"


def sha256(path: Path, cache: dict = {}) -> str:  # noqa: B006 - deliberate memo
    path = Path(path)
    if path not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        cache[path] = h.hexdigest()
    return cache[path]


def rms(x) -> float:
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x**2))) if x.size else float("nan")


def f3(x, nd=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


# ---------------------------------------------------------------- tracking (cached)


def tracks_for(model, weights_sha: str, video: Path, device: str, cache_dir: Path):
    cache = cache_dir / weights_sha[:12] / f"{video.stem}.tracks.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        tracks = {
            int(k): Track(int(k), v["frames"], [np.array(b) for b in v["boxes"]], v["conf"])
            for k, v in d["tracks"].items()
        }
        return tracks, VideoMeta(**d["meta"])
    tracks, meta = track_video(model, video, device=device, half=device != "cpu")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps(
            {
                "video": str(video),
                "video_sha256": sha256(video),
                "meta": meta.__dict__,
                "tracks": {
                    str(k): {
                        "frames": [int(f) for f in t.frames],
                        "boxes": [[float(x) for x in b] for b in t.boxes],
                        "conf": [float(c) for c in t.conf],
                    }
                    for k, t in tracks.items()
                },
            }
        )
    )
    return tracks, meta


# ---------------------------------------------------------------- 1. detection


def detection_section(model, run_dir: Path, device: str) -> dict:
    from evaluate_detector import collect

    data_dir = ROOT / "data/yolo"
    ev = run_dir / "eval.json"
    if ev.exists():
        conf = float(json.loads(ev.read_text())["deploy_conf"])
        conf_src = f"{ev.relative_to(ROOT)} (max F2 on VAL games)"
    else:
        val, _ = collect(model, data_dir, "val", 960, device, (0.5,))
        conf = val[0.5].best_conf(beta=2.0)
        conf_src = "max F2 on VAL games (computed here)"
    test, n_img = collect(model, data_dir, "test", 960, device, (0.5,))
    r = test[0.5].at(conf)
    report = json.loads((data_dir / "report.json").read_text())
    return {
        "deploy_conf": conf,
        "deploy_conf_source": conf_src,
        "split": "test",
        "games": report["games"]["test"],
        "n_images": n_img,
        "iou": 0.5,
        "overall": {k: r[k] for k in ("n_gt", "n_pred", "tp", "recall", "precision")},
        "by_width": r["by_width"],
        "labels_sha256_of_report": sha256(data_dir / "report.json"),
    }


# ---------------------------------------------------------------- 2. position


def play_inputs(play: str):
    meta = pd.read_csv(CONTACT / "train_video_metadata.csv")
    meta = meta[meta["game_play"] == play]
    for c in ("start_time", "snap_time"):
        meta[c] = pd.to_datetime(meta[c])
    snap_s = {r.view: (r.snap_time - r.start_time).total_seconds() for r in meta.itertuples()}
    return snap_s


_BIG: dict[str, pd.DataFrame] = {}


def big_csv(name: str, plays) -> pd.DataFrame:
    if name not in _BIG:
        df = pd.read_csv(CONTACT / name)
        _BIG[name] = df[df["game_play"].isin(plays)]
    return _BIG[name]


def ref_boxes_for(video_name: str, plays) -> dict[int, list[tuple[str, np.ndarray]]]:
    bh = big_csv("train_baseline_helmets.csv", plays)
    bh = bh[bh["video"] == video_name]
    out: dict[int, list] = {}
    for r in bh.itertuples():
        out.setdefault(int(r.frame), []).append(
            (str(r.nfl_player_id), np.array([r.left, r.top, r.left + r.width, r.top + r.height]))
        )
    return out


def sample_track(s, frame_f: float, arr=None) -> np.ndarray | None:
    """Value of a per-frame track array (default camera-frame xyz) at a fractional frame
    (linear interpolation, gaps <= 2 frames)."""
    arr = s.xyz if arr is None else arr
    i = int(np.searchsorted(s.frames, frame_f))
    if i == 0 or i >= len(s.frames):
        return None
    f0, f1 = s.frames[i - 1], s.frames[i]
    if f1 - f0 > 2:
        return None
    a = (frame_f - f0) / (f1 - f0)
    return (1 - a) * arr[i - 1] + a * arr[i]


def fit_rigid(p_cam, xy, depth_scale: float = 1.0):
    """Kabsch on (camera xyz with Z scaled) -> field plane, one trimming pass."""
    p = p_cam * np.array([1, 1, depth_scale])
    T = kabsch(p, lift(xy))
    r = np.linalg.norm(T.apply(p)[:, :2] - xy, axis=1)
    keep = r <= max(1.0, 3 * np.median(r))
    T = kabsch(p[keep], lift(xy[keep]))
    r = np.linalg.norm(T.apply(p[keep])[:, :2] - xy[keep], axis=1)
    return T, rms(r), int((~keep).sum())


def position_rows(play, view, states, links, refs, snap_s, fps, plays):
    """One row per (linked track, NGS sample). `verified`: at that frame our track's box
    overlaps the baseline helmet box of the same player (IoU >= 0.5)."""
    from fv.evaluate import iou_matrix

    ref_by = {(f, pid): b for f, lst in refs.items() for pid, b in lst}
    trk = big_csv("train_player_tracking.csv", plays)
    trk = trk[trk["game_play"] == play]
    rows = []
    for tid, lk in links.items():
        s = states.get(tid)
        if s is None:
            continue
        ngs = trk[trk["nfl_player_id"].astype(str) == lk["identity"]]
        for r in ngs.itertuples():
            ff = float(video_frame_of_step(r.step, snap_s, fps))
            p = sample_track(s, ff)
            if p is None:
                continue
            uv = sample_track(s, ff, s.centres)
            w = sample_track(s, ff, s.width_smooth)
            fi = int(round(ff))
            i = s.index(fi)
            verified = verifiable = False
            if i is not None:
                for df_ in (0, -1, 1):
                    rb = ref_by.get((fi + df_, lk["identity"]))
                    if rb is not None:
                        verifiable = True
                        verified = iou_matrix(s.boxes[i][None], rb[None])[0, 0] >= 0.5
                        break
            rows.append(
                {
                    "play": play,
                    "view": view,
                    "track": tid,
                    "player": lk["identity"],
                    "step": int(r.step),
                    "t_since_snap_s": 0.1 * r.step,
                    "X": p[0],
                    "Y": p[1],
                    "Z": p[2],
                    "x_m": r.x_position * YARD_M,
                    "y_m": r.y_position * YARD_M,
                    "orientation": r.orientation,
                    "speed_yps": r.speed,
                    "u": float(uv[0]),
                    "v": float(uv[1]),
                    "w_px": float(w),
                    "verifiable": bool(verifiable),
                    "verified": bool(verified),
                }
            )
    return pd.DataFrame(rows)


def analyse_positions(df: pd.DataFrame, width_px: int, hfov: float) -> tuple[dict, pd.DataFrame]:
    n_all = len(df)
    n_post = int(df["verifiable"].sum())  # baseline box exists for that player and frame
    df = df[df["verified"]].reset_index(drop=True)
    p = df[["X", "Y", "Z"]].to_numpy()
    xy = df[["x_m", "y_m"]].to_numpy()
    quiet = df["step"].between(*FIT_STEPS).to_numpy()
    info = {
        "n_samples_linked": int(n_all),
        "n_samples_verifiable": n_post,
        "verified_fraction": len(df) / n_post if n_post else float("nan"),
        "n_points": int(len(df)),
        "n_players": int(df["player"].nunique()),
        "fit_window_points": int(quiet.sum()),
        "fit_window_players": int(df.loc[quiet, "player"].nunique()),
    }
    if quiet.sum() < 20 or df.loc[quiet, "player"].nunique() < 4:
        info["error"] = "fit window too small for a stable fit"
        return info, df.iloc[0:0]

    T, fit_rms, trimmed = fit_rigid(p[quiet], xy[quiet])
    # Diagnostic only: let the depth scale float (= true f / assumed f).
    scales = np.exp(np.linspace(np.log(0.2), np.log(15), 240))
    fits = [fit_rigid(p[quiet], xy[quiet], s) for s in scales]
    k = int(np.argmin([f[1] for f in fits]))
    s_best, (Ts, fit_rms_s, _) = float(scales[k]), fits[k]
    f_assumed = Camera(width_px, 720, hfov).f
    info.update(
        {
            "fit_rms_m": fit_rms,
            "fit_trimmed_points": trimmed,
            "depth_scale_fitted": s_best,
            "effective_hfov_deg": float(
                2 * np.degrees(np.arctan((width_px / 2) / (f_assumed * s_best)))
            ),
            "fit_rms_m_with_fitted_depth_scale": fit_rms_s,
        }
    )
    out = df.copy()
    for tag, TT, pp in (("rigid", T, p), ("scaled", Ts, p * np.array([1, 1, s_best]))):
        d = decompose(TT, pp, xy)
        fb = facing_offset(d["residual"], df["orientation"].to_numpy())
        sc = fb["scatter"]
        out[f"{tag}_along"] = d["along"]
        out[f"{tag}_across"] = d["across"]
        out[f"{tag}_along_scatter"] = (sc * d["along_axis"]).sum(1)
        out[f"{tag}_across_scatter"] = (sc * d["across_axis"]).sum(1)
        out[f"{tag}_range_m"] = np.linalg.norm(pp, axis=1)
        info[f"{tag}_pad_offset_m"] = fb["offset_m"]
        info[f"{tag}_pad_offset_face_side_m"] = [fb["k_face"], fb["k_side"]]
        info[f"{tag}_mean_residual_m"] = [float(x) for x in fb["b"]]
    return info, out


CAL_RANGE_BINS = (0, 30, 45, 60, 80, 1000)


BEARING_WINDOW_STEPS = 5  # 0.5 s per affine fit: removes camera pan/zoom between windows
WIDTH_BINS_PX = (0, 15, 20, 25, 30, 1000)


def fit_affine(xy: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Least-squares affine field -> pixel (2x3), one trimming pass at 3x median residual."""
    X = np.column_stack([xy, np.ones(len(xy))])
    A, *_ = np.linalg.lstsq(X, uv, rcond=None)
    r = np.linalg.norm(X @ A - uv, axis=1)
    keep = r <= max(10.0, 3 * np.median(r))
    A, *_ = np.linalg.lstsq(X[keep], uv[keep], rcond=None)
    return A.T


def calibration_attempts(df: pd.DataFrame) -> list[dict]:
    """Evidence for the report: single-focal camera calibration from NGS->pixel homographies
    over different windows of the same play-view. Unstable f = not identifiable."""
    from fv.ngs import camera_from_homography

    out = []
    for lo, hi in ((0, 5), (0, 10), (0, 20), (10, 20), (20, 30), (0, 40)):
        q = df[df["step"].between(lo, hi)]
        row = {"steps": [lo, hi], "n": int(len(q))}
        if len(q) >= 12:
            try:
                c = camera_from_homography(
                    q[["x_m", "y_m"]].to_numpy(), q[["u", "v"]].to_numpy(), 640, 360, 30.0
                )
                row["f_px"] = c["f"]
                row["hfov_deg"] = float(2 * np.degrees(np.arctan(640 / c["f"])))
            except ValueError:
                row["f_px"] = None
                row["note"] = "no real focal length"
        out.append(row)
    return out


def analyse_bearing(
    df: pd.DataFrame, view: str, frame_wh: tuple[int, int]
) -> tuple[dict, pd.DataFrame]:
    """Across-ray accuracy without a calibrated camera.

    The players span a few metres seen from far away, so the field->image map is close to
    affine. Per 0.5 s window, fit an affine map from NGS (x, y) to our helmet pixel centres;
    the pixel residual times 0.28 m / w (metres per pixel at that helmet) is our across-ray
    error. Horizontal (image u) and vertical (image v) are kept apart: v also contains the
    helmet-vs-pad HEIGHT difference. Range itself is not measurable here (see
    calibration_attempts), so results are binned by helmet pixel width.

    Depth (along-ray): our depth is f * D / w, so its relative precision is the relative
    jitter of w. Measured as w about its own 1 s running mean within each track, and as the
    correlation of 1/w with the field coordinate along the camera axis (Sideline: y,
    Endzone: x), which would be near +-1 if width tracked depth.

    Impossible reference pairs: a sample whose NGS position maps OUTSIDE the image under its
    window's map cannot be the visible helmet it was paired with (the competition's
    helmet->player label is a model output and is sometimes wrong). Such samples are flagged
    `bear_ref_offframe`, kept in the CSV, left out of the pad-bias fit and the headline
    statistics, and counted; the all-samples numbers are reported alongside.
    """
    rows = []
    for ws in range(int(df["step"].min()), int(df["step"].max()) + 1, BEARING_WINDOW_STEPS):
        q = df[df["step"].between(ws, ws + BEARING_WINDOW_STEPS - 1)]
        if len(q) < 12 or q["player"].nunique() < 5:
            continue
        A = fit_affine(q[["x_m", "y_m"]].to_numpy(), q[["u", "v"]].to_numpy())
        pred = q[["x_m", "y_m"]].to_numpy() @ A[:, :2].T + A[:, 2]
        e = q[["u", "v"]].to_numpy() - pred
        inside = (
            (pred[:, 0] >= 0)
            & (pred[:, 0] < frame_wh[0])
            & (pred[:, 1] >= 0)
            & (pred[:, 1] < frame_wh[1])
        )
        m = HELMET_WIDTH_M / q["w_px"].to_numpy()
        # image-u direction on the field, for the pad-offset model
        g = A[0, :2] / np.linalg.norm(A[0, :2])
        o = np.radians(q["orientation"].to_numpy())
        face_u = np.sin(o) * g[0] + np.cos(o) * g[1]
        side_u = np.cos(o) * g[0] - np.sin(o) * g[1]
        rows.append(
            q.assign(
                bear_e_u_px=e[:, 0],
                bear_e_v_px=e[:, 1],
                bear_across_u=e[:, 0] * m,
                bear_across_v=e[:, 1] * m,
                bear_face_u=face_u,
                bear_side_u=side_u,
                bear_window=ws,
                bear_ref_offframe=~inside,
            )
        )
    if not rows:
        return {"error": "no window with enough verified players"}, df.iloc[0:0]
    out = pd.concat(rows, ignore_index=True)
    X = np.column_stack([np.ones(len(out)), out["bear_face_u"], out["bear_side_u"]])
    ok = ~out["bear_ref_offframe"].to_numpy()
    coef, *_ = np.linalg.lstsq(X[ok], out["bear_across_u"].to_numpy()[ok], rcond=None)
    out["bear_across_u_scatter"] = out["bear_across_u"] - X @ coef
    axis = "y_m" if view == "Sideline" else "x_m"
    w_rel = []
    for _, g_ in out.sort_values("step").groupby("track"):
        if len(g_) >= 5:
            w = g_["w_px"].to_numpy()
            mu = pd.Series(w).rolling(11, center=True, min_periods=5).mean().to_numpy()
            w_rel.append(w / mu - 1)
    w_rel = np.concatenate(w_rel) if w_rel else np.zeros(0)
    info = {
        "windows": int(out["bear_window"].nunique()),
        "samples": int(ok.sum()),
        "samples_ref_offframe": int((~ok).sum()),
        "pad_offset_u": {"mean_m": float(coef[0]), "facing_m": float(np.hypot(coef[1], coef[2]))},
        "helmet_width_px_median": float(out["w_px"].median()),
        "depth_axis": axis,
        "corr_inverse_width_vs_depth_axis": float(np.corrcoef(1 / out["w_px"], out[axis])[0, 1]),
        "width_relative_jitter_1s_rms": rms(w_rel),
        "calibration_attempts": calibration_attempts(df),
    }
    return info, out


def bearing_summary(d_all: pd.DataFrame) -> dict:
    off = d_all["bear_ref_offframe"].astype(bool)
    d = d_all[~off]
    au, aus, av = d["bear_across_u"], d["bear_across_u_scatter"], d["bear_across_v"]
    av_c = av - av.groupby([d["play"], d["view"], d["track"]]).transform("mean")
    out = {
        "overall": {
            "n": int(len(d)),
            "across_u_rms_raw": rms(au),
            "across_u_rms_after_pad_bias": rms(aus),
            "across_u_median_abs_after_pad_bias": float(np.median(np.abs(aus))),
            "across_u_within_track_1s_rms": rms(within_track(d, "bear_across_u_scatter")),
            "across_v_rms_raw": rms(av),
            "across_v_rms_minus_track_mean": rms(av_c),
            "pixel_error_u_median_abs": float(np.median(np.abs(d["bear_e_u_px"]))),
            "n_excluded_ref_offframe": int(off.sum()),
            "tracks_excluded_ref_offframe": int(
                d_all[off][["play", "view", "track"]].drop_duplicates().shape[0]
            ),
            "across_u_rms_after_pad_bias_all_samples": rms(d_all["bear_across_u_scatter"]),
            "across_u_median_abs_after_pad_bias_all_samples": float(
                np.median(np.abs(d_all["bear_across_u_scatter"]))
            ),
        },
        "by_width": [],
    }
    w = d["w_px"]
    for lo, hi in zip(WIDTH_BINS_PX[:-1], WIDTH_BINS_PX[1:], strict=True):
        sel = (w >= lo) & (w < hi)
        if sel.sum() == 0:
            continue
        out["by_width"].append(
            {
                "width_px": [lo, hi],
                "n": int(sel.sum()),
                "across_u_rms_after_pad_bias": rms(aus[sel]),
                "across_u_median_abs_after_pad_bias": float(np.median(np.abs(aus[sel]))),
                "across_v_rms_minus_track_mean": rms(av_c[sel]),
                "pixel_error_u_rms": rms(d.loc[sel, "bear_e_u_px"]),
            }
        )
    return out


def within_track(df: pd.DataFrame, col: str) -> np.ndarray:
    """Residual minus its own 1 s running mean per track: short-term precision."""
    vals = []
    for _, g in df.sort_values("step").groupby(["play", "view", "track"]):
        x = g[col].to_numpy()
        if len(x) < 5:
            continue
        m = pd.Series(x).rolling(11, center=True, min_periods=5).mean().to_numpy()
        vals.append(x - m)
    return np.concatenate(vals) if vals else np.zeros(0)


def position_summary(all_df: pd.DataFrame, tag: str) -> dict:
    out = {"by_range": [], "by_time": []}
    a, c = all_df[f"{tag}_along"], all_df[f"{tag}_across"]
    as_, cs = all_df[f"{tag}_along_scatter"], all_df[f"{tag}_across_scatter"]
    out["overall"] = {
        "n": int(len(all_df)),
        "along_rms_raw": rms(a),
        "across_rms_raw": rms(c),
        "along_rms_after_pad_bias": rms(as_),
        "across_rms_after_pad_bias": rms(cs),
        "along_within_track_1s_rms": rms(within_track(all_df, f"{tag}_along_scatter")),
        "across_within_track_1s_rms": rms(within_track(all_df, f"{tag}_across_scatter")),
    }
    r = all_df[f"{tag}_range_m"]
    for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:], strict=True):
        sel = (r >= lo) & (r < hi)
        if sel.sum() == 0:
            continue
        out["by_range"].append(
            {
                "range_m": [lo, hi],
                "n": int(sel.sum()),
                "across_rms_after_pad_bias": rms(cs[sel]),
                "along_rms_after_pad_bias": rms(as_[sel]),
                "across_median_abs": float(np.median(np.abs(cs[sel]))),
                "along_median_abs": float(np.median(np.abs(as_[sel]))),
            }
        )
    t = all_df["t_since_snap_s"]
    for lo in range(-3, 14):
        sel = (t >= lo) & (t < lo + 1)
        if sel.sum() < 10:
            continue
        out["by_time"].append(
            {
                "t_s": [lo, lo + 1],
                "n": int(sel.sum()),
                "across_rms_after_pad_bias": rms(cs[sel]),
                "along_rms_after_pad_bias": rms(as_[sel]),
            }
        )
    return out


# ---------------------------------------------------------------- 3. impacts


def linked_candidates(states, links, fps, prox, thr) -> list[LinkedCandidate]:
    out = []
    for c in find_candidates(states, prox, thr):
        t0 = impact_time(states, c, fps, 10)
        la, lb = links.get(c.track_a), links.get(c.track_b)
        players = pair(la["identity"], lb["identity"]) if la and lb else None
        out.append(LinkedCandidate(t0 * fps + 1, players, c.score))
    return out


def fresh_states(tracks, meta):
    cam = Camera(meta.width, meta.height)
    return build_states(tracks, meta.fps, cam, HELMET_WIDTH_M)


def observable_events(ev, links, states, frame_of_step) -> int:
    """Events whose both players are linked to tracks present within +-10 frames."""
    by_player: dict[str, list] = {}
    for tid, lk in links.items():
        if tid in states:
            by_player.setdefault(lk["identity"], []).append(states[tid])
    n = 0
    for step, (a, b) in ev:
        f = frame_of_step(step)
        ok = all(
            any(np.any(np.abs(s.frames - f) <= 10) for s in by_player.get(p, [])) for p in (a, b)
        )
        n += ok
    return n


# ---------------------------------------------------------------- plots


def style(ax):
    ax.set_facecolor(SURFACE)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_detection(det: dict, path: Path):
    import matplotlib.pyplot as plt

    names = [b[0] for b in WIDTH_BUCKETS if b[0] != ">30"]
    bw = det["by_width"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
    style(ax)
    for off, key, col, lab in (
        (-0.2, "recall", C1, "recall (by GT width)"),
        (0.2, "precision", C2, "precision (by predicted width)"),
    ):
        vals = [bw[n][key] for n in names]
        ax.bar(x + off, np.nan_to_num(vals), 0.36, color=col, label=lab)
        for xi, v in zip(x + off, vals, strict=True):
            ax.text(
                xi,
                (0 if math.isnan(v) else v) + 0.015,
                f3(v, 2),
                ha="center",
                fontsize=8,
                color=INK,
            )
    ax.set_xticks(x, [f"{n} px\n(n={bw[n]['n_gt']})" for n in names])
    ax.set_ylim(0, 1.22)  # headroom above the bars for the legend
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("fraction", color=INK2)
    ax.set_title(
        f"Detection on held-out test games, conf {det['deploy_conf']:.2f}, IoU 0.5",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_position_range(df: pd.DataFrame, summ: dict, tag: str, path: Path, title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    for ax, comp, col in ((axes[0], "across", C1), (axes[1], "along", C2)):
        style(ax)
        ax.scatter(
            df[f"{tag}_range_m"],
            df[f"{tag}_{comp}_scatter"],
            s=6,
            color=col,
            alpha=0.25,
            linewidths=0,
            label="samples (pad bias removed)",
        )
        mids = [
            np.mean(b["range_m"]) if b["range_m"][1] < 1000 else b["range_m"][0] + 10
            for b in summ["by_range"]
        ]
        ax.plot(
            mids,
            [b[f"{comp}_rms_after_pad_bias"] for b in summ["by_range"]],
            "-o",
            color=INK,
            linewidth=2,
            markersize=6,
            label="RMS per range bin",
        )
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xlabel("range from camera (m)", color=INK2)
        ax.set_ylabel(f"{comp}-ray error (m)", color=INK2)
        ax.set_title(f"{comp.upper()} the viewing ray", color=INK, fontsize=11, loc="left")
        lim = np.nanpercentile(np.abs(df[f"{tag}_{comp}_scatter"]), 99) * 1.1
        ax.set_ylim(-lim, lim)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_bearing(d: pd.DataFrame, summ: dict, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    style(ax)
    ax.scatter(
        d["w_px"],
        d["bear_across_u_scatter"],
        s=6,
        color=C1,
        alpha=0.25,
        linewidths=0,
        label="samples (pad bias removed)",
    )
    mids = [
        np.mean(b["width_px"]) if b["width_px"][1] < 1000 else b["width_px"][0] + 5
        for b in summ["by_width"]
    ]
    ax.plot(
        mids,
        [b["across_u_rms_after_pad_bias"] for b in summ["by_width"]],
        "-o",
        color=INK,
        linewidth=2,
        markersize=6,
        label="RMS per width bin",
    )
    ax.axhline(0, color=INK2, linewidth=0.8)
    lim = np.nanpercentile(np.abs(d["bear_across_u_scatter"]), 99) * 1.1
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("helmet box width (px)  -  farther away to the left", color=INK2)
    ax.set_ylabel("across-ray error, horizontal (m)", color=INK2)
    ax.set_title(
        "Across-ray error vs NGS (affine field->image per 0.5 s window)",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_position_time(summ: dict, path: Path, title: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=SURFACE)
    style(ax)
    t = [b["t_s"][0] + 0.5 for b in summ["by_time"]]
    ax.plot(
        t,
        [b["across_rms_after_pad_bias"] for b in summ["by_time"]],
        "-o",
        color=C1,
        linewidth=2,
        markersize=6,
        label="across-ray RMS",
    )
    ax.plot(
        t,
        [b["along_rms_after_pad_bias"] for b in summ["by_time"]],
        "-o",
        color=C2,
        linewidth=2,
        markersize=6,
        label="along-ray RMS",
    )
    ax.axvspan(FIT_STEPS[0] / 10, FIT_STEPS[1] / 10, color="#e6e5e1", label="fit window")
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("time since snap (s)", color=INK2)
    ax.set_ylabel("error RMS (m)", color=INK2)
    ax.set_yscale("log")
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pr(curves: dict, op: tuple, path: Path, title: str, note: str):
    import textwrap

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    # fixed layout: plot left, legend in the right margin, wrapped note underneath
    fig.subplots_adjust(left=0.08, right=0.66, top=0.9, bottom=0.25)
    style(ax)
    for (prox, pts), col in zip(curves.items(), (C1, C2, C3), strict=False):
        r = [p["recall"] for p in pts]
        pr = [p["precision"] for p in pts]
        ax.plot(
            r,
            pr,
            "-o",
            color=col,
            linewidth=2,
            markersize=6,
            label=f"proximity {prox} helmet widths",
        )
        for p in pts:
            if prox == op[0]:
                ax.annotate(
                    f"{p['dv_threshold']:g}",
                    (p["recall"], p["precision"]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7,
                    color=INK2,
                )
        if prox == op[0]:
            o = [p for p in pts if p["dv_threshold"] == op[1]]
            if o:
                ax.scatter(
                    [o[0]["recall"]],
                    [o[0]["precision"]],
                    s=140,
                    facecolors="none",
                    edgecolors=INK,
                    linewidths=1.5,
                    zorder=5,
                    label=f"current default (dV {op[1]:g} m/s, prox {op[0]:g})",
                )
    ax.set_xlabel("recall (events found)", color=INK2)
    ax.set_ylabel("precision (candidates that are real)", color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(0.05, ax.get_ylim()[1]))
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.text(0.08, 0.03, textwrap.fill(note, 130), fontsize=8, color=INK2, va="bottom")
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="labels on points: dV threshold (m/s)",
        title_fontsize=8,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--plays", nargs="+", default=list(DEFAULT_PLAYS))
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--hfov", type=float, default=60.0)
    ap.add_argument("--skip-detection", action="store_true")
    ap.add_argument("--skip-impact-labels", action="store_true")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    t_start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out / "cache"
    weights_sha = sha256(args.weights)
    model = YOLO(str(args.weights))
    run_dir = args.weights.resolve().parents[1]
    res: dict = {
        "command": " ".join(sys.argv),
        "weights": str(args.weights.resolve()),
        "weights_sha256": weights_sha,
        "train_provenance": json.loads((run_dir / "provenance.json").read_text())
        if (run_dir / "provenance.json").exists()
        else None,
        "git": git_state(ROOT),
        "env": environment(),
        "plays": args.plays,
        "inputs": {},
    }
    for f in (
        "train_video_metadata.csv",
        "train_player_tracking.csv",
        "train_labels.csv",
        "train_baseline_helmets.csv",
    ):
        res["inputs"][f"nfl-player-contact-detection/{f}"] = sha256(CONTACT / f)

    # 1 ------------------------------------------------------------ detection
    if not args.skip_detection:
        print("[1/3] detection on test games ...", flush=True)
        res["detection"] = detection_section(model, run_dir, args.device)
        plot_detection(res["detection"], args.out / "detection_by_width.png")

    # 2+3 --------------------------------------------------------- per play / view
    print("[2/3] positions vs NGS, [3/3] impacts vs contact labels ...", flush=True)
    labels = big_csv("train_labels.csv", args.plays)
    pos_frames, cal_frames, per_pv, curves = [], [], [], {p: [] for p in PROX_SWEEP}
    sweep_acc = {(p, t): [] for p in PROX_SWEEP for t in DV_SWEEP}
    events_found_any: dict[tuple, bool] = {}
    for play in args.plays:
        snap = play_inputs(play)
        sp = contact_steps(labels[labels["game_play"] == play])
        ev = onsets(sp)
        for view in VIEWS:
            video = CONTACT / "train" / f"{play}_{view}.mp4"
            res["inputs"][str(video.relative_to(RAW))] = sha256(video)
            tracks, meta = tracks_for(model, weights_sha, video, args.device, cache_dir)
            states = fresh_states(tracks, meta)
            refs = ref_boxes_for(video.name, args.plays)
            tb = {tid: dict(zip(t.frames, t.boxes, strict=True)) for tid, t in tracks.items()}
            links = link_tracks(tb, refs)
            snap_s = snap[view]
            rows = position_rows(play, view, states, links, refs, snap_s, meta.fps, args.plays)
            info, df = analyse_positions(rows, meta.width, args.hfov) if len(rows) else ({}, rows)
            if len(df):
                pos_frames.append(df)
            cinfo, cdf = (
                analyse_bearing(df, view, (meta.width, meta.height))
                if len(df)
                else ({"error": "no samples"}, df)
            )
            if len(cdf):
                cal_frames.append(cdf)

            def fos(s, snap_s=snap_s, fps=meta.fps):
                return float(video_frame_of_step(s, snap_s, fps))

            pv = {
                "play": play,
                "view": view,
                "frames": meta.n_frames,
                "tracks": len(tracks),
                "linked_tracks": len(links),
                "link_agreement_median": float(np.median([v["agreement"] for v in links.values()]))
                if links
                else None,
                "position": info,
                "bearing": cinfo,
                "events": len(ev),
                "events_observable": observable_events(ev, links, states, fos),
            }
            for prox in PROX_SWEEP:
                for thr in DV_SWEEP:
                    cands = linked_candidates(states, links, meta.fps, prox, thr)
                    r = score_contacts(cands, sp, fos, CONTACT_TOL_S, meta.fps)
                    sweep_acc[(prox, thr)].append(r)
                    if prox == DEFAULT_PROXIMITY_WIDTHS and thr == DEFAULT_DV_THRESHOLD:
                        pv["contact_at_default"] = {
                            k: v for k, v in r.items() if k != "timing_offset_ms"
                        }
                        pv["contact_at_default"]["timing_offset_ms"] = [
                            round(x, 1) for x in r["timing_offset_ms"]
                        ]
                        for st, p_ in ev:
                            key = (play, st, p_)
                            f = fos(st)
                            hit = any(
                                c.players == p_ and abs(c.frame - f) <= CONTACT_TOL_S * meta.fps
                                for c in cands
                            )
                            events_found_any[key] = events_found_any.get(key, False) or hit
            per_pv.append(pv)
            print(
                f"   {play} {view}: {len(tracks)} tracks, {len(links)} linked, "
                f"{len(rows)} NGS-paired samples",
                flush=True,
            )
    res["per_play_view"] = per_pv

    # aggregate positions
    if pos_frames:
        all_df = pd.concat(pos_frames, ignore_index=True)
        all_df.to_csv(args.out / "position_samples.csv", index=False)
        res["position"] = {
            "fit_window": {"steps": FIT_STEPS},
            "rigid_assumed_fov": position_summary(all_df, "rigid"),
            "rigid_fitted_depth_scale": position_summary(all_df, "scaled"),
            "samples_csv": "reports/position_samples.csv",
        }
        plot_position_range(
            all_df,
            res["position"]["rigid_assumed_fov"],
            "rigid",
            args.out / "position_error_vs_range.png",
            f"Helmet position vs NGS, rigid fit, assumed {args.hfov:g} deg HFOV",
        )
        plot_position_range(
            all_df,
            res["position"]["rigid_fitted_depth_scale"],
            "scaled",
            args.out / "position_error_vs_range_fitted_depth.png",
            "Same, with the depth scale (FOV) fitted per play-view (diagnostic)",
        )
        if cal_frames:
            cal_df = pd.concat(cal_frames, ignore_index=True)
            cal_df.to_csv(args.out / "position_samples_bearing.csv", index=False)
            res["position"]["bearing"] = bearing_summary(cal_df)
            plot_bearing(
                cal_df[~cal_df["bear_ref_offframe"].astype(bool)],
                res["position"]["bearing"],
                args.out / "position_across_ray_vs_width.png",
            )
        plot_position_time(
            res["position"]["rigid_assumed_fov"],
            args.out / "position_error_vs_time.png",
            "Error vs time: one transform fitted at the snap, applied all play",
        )

    # aggregate contact sweep
    def agg(rs):
        n = sum(r["n_candidates"] for r in rs)
        tp = sum(r["true_positives"] for r in rs)
        ne = sum(r["n_events"] for r in rs)
        fe = sum(r["events_found"] for r in rs)
        offs = [x for r in rs for x in r["timing_offset_ms"]]
        return {
            "n_candidates": n,
            "candidates_per_play_view": n / max(len(rs), 1),
            "true_positives": tp,
            "unlinked_candidates": sum(r["n_candidates_unlinked"] for r in rs),
            "precision": tp / n if n else float("nan"),
            "events_per_view_total": ne,
            "events_found": fe,
            "recall": fe / ne if ne else float("nan"),
            "median_timing_offset_ms": float(np.median(offs)) if offs else float("nan"),
            "timing_offset_iqr_ms": [float(np.percentile(offs, 25)), float(np.percentile(offs, 75))]
            if offs
            else None,
        }

    sweep = []
    for (prox, thr), rs in sweep_acc.items():
        a = agg(rs)
        a.update({"proximity_widths": prox, "dv_threshold": thr})
        sweep.append(a)
        curves[prox].append(a)
    n_events_unique = len(events_found_any)
    res["contact"] = {
        "tolerance_s": CONTACT_TOL_S,
        "event_definition": "onset of a player-player contact run (10 Hz labels)",
        "default": next(
            s
            for s in sweep
            if s["proximity_widths"] == DEFAULT_PROXIMITY_WIDTHS
            and s["dv_threshold"] == DEFAULT_DV_THRESHOLD
        ),
        "events_unique": n_events_unique,
        "events_found_in_either_view": int(sum(events_found_any.values())),
        "events_observable_per_view_total": int(sum(p["events_observable"] for p in per_pv)),
        "sweep": sweep,
    }
    plot_pr(
        curves,
        (DEFAULT_PROXIMITY_WIDTHS, DEFAULT_DV_THRESHOLD),
        args.out / "contact_pr.png",
        "Impact candidates vs player-player contact labels",
        f"Plays {', '.join(args.plays)} x {{Endzone, Sideline}}; event = contact onset; "
        f"tolerance +-{CONTACT_TOL_S:g} s. Point labels: dV threshold (m/s).",
    )

    # helmet-impact labels on impact-detection TEST games (secondary ground truth)
    if not args.skip_impact_labels:
        print("[3b] helmet-impact labels, impact-detection test games ...", flush=True)
        test_games = set(json.loads((ROOT / "data/yolo/report.json").read_text())["games"]["test"])
        il = pd.read_csv(IMPACT / "train_labels.csv")
        res["inputs"]["nfl-impact-detection/train_labels.csv"] = sha256(IMPACT / "train_labels.csv")
        vids = sorted(v for v in il["video"].unique() if v.split("_")[0] in test_games)
        res["impact_labels"] = {"videos": vids, "tolerance_frames": 4}
        icurves = {p: [] for p in PROX_SWEEP}
        cache = {}
        for v in vids:
            video = IMPACT / "train" / v
            res["inputs"][str(video.relative_to(RAW))] = sha256(video)
            tracks, meta = tracks_for(model, weights_sha, video, args.device, cache_dir)
            cache[v] = (fresh_states(tracks, meta), load_gt(IMPACT / "train_labels.csv", v)[1])
        for prox in PROX_SWEEP:
            for thr in DV_SWEEP:
                n = found = lab = near = 0
                for states, imp in cache.values():
                    c = find_candidates(states, prox, thr)
                    r = score_impacts(states, c, imp, 4)
                    n += len(c)
                    found += r["found_by_candidates"]
                    lab += r["labelled_impacts"]
                    near += r["candidates_near_a_labelled_impact"]
                icurves[prox].append(
                    {
                        "proximity_widths": prox,
                        "dv_threshold": thr,
                        "n_candidates": n,
                        "candidates_per_video": n / len(cache),
                        "labelled": lab,
                        "found": found,
                        "recall": found / lab if lab else float("nan"),
                        "precision": near / n if n else float("nan"),
                    }
                )
        res["impact_labels"]["sweep"] = [p for v in icurves.values() for p in v]
        plot_pr(
            icurves,
            (DEFAULT_PROXIMITY_WIDTHS, DEFAULT_DV_THRESHOLD),
            args.out / "impact_labels_pr.png",
            "Impact candidates vs helmet-impact labels (impact-detection test games)",
            f"{len(vids)} videos; found = candidate on the labelled helmet's track within "
            "+-4 frames. Point labels: dV threshold (m/s).",
        )

    res["runtime_s"] = round(time.time() - t_start, 1)
    (args.out / "accuracy.json").write_text(json.dumps(res, indent=2, default=float))
    (args.out / "accuracy.md").write_text(render(res))
    print(f"wrote {args.out / 'accuracy.md'} and accuracy.json in {res['runtime_s']} s")


# ---------------------------------------------------------------- report


def render_bearing(r: dict, c: dict) -> list[str]:
    o = c["overall"]
    L = [
        "",
        "### Across the ray, measured without the depth estimate",
        "",
        "The rigid fit above is driven by our depth error, so it cannot isolate the "
        "across-ray component. Calibrating the camera from NGS (homography, one unknown "
        "focal length) was tried and is NOT identifiable on these clips: the recovered "
        "field of view swings wildly between time windows of the same play (table below), "
        "because the players cover a few metres seen from far away through a zoomed lens. "
        "So true range cannot be measured here, and errors are binned by helmet pixel width "
        "(for a fixed lens, range is proportional to 1 / width).",
        "",
        "Method: per 0.5 s window, an affine map from NGS (x, y) to our helmet pixel centres "
        "(this also removes camera pan/zoom between windows). Pixel residual x 0.28 m / w = "
        "across-ray error in metres. The helmet-vs-pad offset is modelled along each "
        "player's facing direction projected on the image horizontal and removed as bias. "
        "Vertical residuals also contain the helmet-vs-pad height difference and are shown "
        "separately with each track's mean removed. Samples whose NGS position maps outside "
        "the image cannot be the helmet they were paired with (the helmet->player reference "
        "is a model output); they are excluded from the headline numbers, counted, and the "
        "all-samples figures are shown too.",
        "",
        "| play | view | windows | samples | helmet px | pad bias: mean, facing (m) | "
        "corr(1/w, depth axis) | width jitter about 1 s mean |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pv in r["per_play_view"]:
        q = pv.get("bearing") or {}
        if not q or "error" in q:
            L.append(f"| {pv['play']} | {pv['view']} | {q.get('error', 'n/a')} | | | | | |")
            continue
        L.append(
            f"| {pv['play']} | {pv['view']} | {q['windows']} | {q['samples']} | "
            f"{q['helmet_width_px_median']:.1f} | {q['pad_offset_u']['mean_m']:+.2f}, "
            f"{q['pad_offset_u']['facing_m']:.2f} | "
            f"{q['corr_inverse_width_vs_depth_axis']:+.2f} ({q['depth_axis'][0]}) | "
            f"{100 * q['width_relative_jitter_1s_rms']:.1f}% |"
        )
    L += [
        "",
        "| across-ray, horizontal | metres |",
        "|---|---|",
        f"| RMS, raw | {f3(o['across_u_rms_raw'])} |",
        f"| RMS, pad bias removed (scatter) | **{f3(o['across_u_rms_after_pad_bias'])}** |",
        f"| median abs, pad bias removed | {f3(o['across_u_median_abs_after_pad_bias'])} |",
        f"| RMS about each track's own 1 s mean | {f3(o['across_u_within_track_1s_rms'])} |",
        f"| vertical, RMS raw (includes height) | {f3(o['across_v_rms_raw'])} |",
        f"| vertical, RMS about each track's mean | {f3(o['across_v_rms_minus_track_mean'])} |",
        f"| (pixel error, horizontal, median abs) | {f3(o['pixel_error_u_median_abs'], 1)} px |",
        f"| samples | {o['n']} |",
        f"| excluded: NGS position maps outside the image (impossible reference pair) | "
        f"{o['n_excluded_ref_offframe']} samples, {o['tracks_excluded_ref_offframe']} tracks |",
        f"| all samples incl. those: RMS / median abs, pad bias removed | "
        f"{f3(o['across_u_rms_after_pad_bias_all_samples'])} / "
        f"{f3(o['across_u_median_abs_after_pad_bias_all_samples'])} |",
        "",
        "| helmet width (px) | n | across-h RMS (m) | across-h median abs (m) | "
        "across-v RMS about track mean (m) | pixel RMS (h) |",
        "|---|---|---|---|---|---|",
    ]
    for b in c["by_width"]:
        hi = "+" if b["width_px"][1] >= 1000 else f"-{b['width_px'][1]}"
        L.append(
            f"| {b['width_px'][0]}{hi} | {b['n']} | {f3(b['across_u_rms_after_pad_bias'])} | "
            f"{f3(b['across_u_median_abs_after_pad_bias'])} | "
            f"{f3(b['across_v_rms_minus_track_mean'])} | {f3(b['pixel_error_u_rms'], 1)} |"
        )
    L += [
        "",
        "![across-ray](position_across_ray_vs_width.png)",
        "",
        "#### Along the ray (depth from helmet width)",
        "",
        "Not measurable in metres on these clips (no calibrated camera). What is "
        "measurable: our depth is f * 0.28 / w, so its relative precision equals the "
        "relative jitter of w (table above, ~ the depth error as a fraction of range), and "
        "1/w should correlate strongly with position along the camera axis if width "
        "tracked depth. The correlations above show how much depth information the width "
        "actually carries at this zoom.",
        "",
        "#### Camera calibration attempts (why range is not reported in metres)",
        "",
        "| play | view | NGS steps | n | focal length (px) | implied HFOV |",
        "|---|---|---|---|---|---|",
    ]
    for pv in r["per_play_view"]:
        for a in (pv.get("bearing") or {}).get("calibration_attempts", []):
            fpx = a.get("f_px")
            L.append(
                f"| {pv['play']} | {pv['view']} | {a['steps'][0]}..{a['steps'][1]} | {a['n']} | "
                f"{f'{fpx:.0f}' if fpx else a.get('note', 'too few points')} | "
                f"{f3(a.get('hfov_deg'), 1) + ' deg' if fpx else ''} |"
            )
    return L


def render(r: dict) -> str:
    L = ["# FieldVision accuracy report", ""]
    L.append(f"Generated by `{r['command']}`.")
    tp = r.get("train_provenance") or {}
    L += [
        "",
        "## Inputs",
        "",
        f"- weights: `{r['weights']}`  sha256 `{r['weights_sha256']}`",
        f"- detector trained at git `{(tp.get('git') or {}).get('commit')}`, labels sha256 "
        f"`{tp.get('labels_sha256')}`",
        f"- this report: git `{r['git'].get('commit')}` (dirty: {r['git'].get('dirty')})",
        f"- plays (nfl-player-contact-detection): {', '.join(f'`{p}`' for p in r['plays'])}, "
        "views Endzone and Sideline. Chosen as the first 4 plays in sorted order of "
        "train_video_metadata.csv; none of their games is in the detector's training data.",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    L += [f"| `{k}` | `{v[:16]}...` |" for k, v in r["inputs"].items()]
    L.append("\nFull hashes and every number below: `reports/accuracy.json`.")

    if "detection" in r:
        d = r["detection"]
        L += [
            "",
            "## 1. Detection on held-out games",
            "",
            f"Test split: {d['n_images']} images from games {', '.join(d['games'])} (never "
            "used for training or checkpoint selection). IoU 0.5. Deployment confidence "
            f"**{d['deploy_conf']:.2f}** ({d['deploy_conf_source']}).",
            "",
            "| helmet width | GT helmets | recall | predictions | precision | F1 |",
            "|---|---|---|---|---|---|",
        ]
        for name, *_ in WIDTH_BUCKETS:
            b = d["by_width"][name]
            L.append(
                f"| {name} px | {b['n_gt']} | {f3(b['recall'])} | {b['n_pred']} | "
                f"{f3(b['precision'])} | {f3(b['f1'])} |"
            )
        o = d["overall"]
        L.append(
            f"| all | {o['n_gt']} | {f3(o['recall'])} | {o['n_pred']} | "
            f"{f3(o['precision'])} | "
            f"{f3(2 * o['precision'] * o['recall'] / (o['precision'] + o['recall']))} |"
        )
        L += [
            "",
            "Recall is bucketed by ground-truth width, precision by predicted width.",
            "",
            "![detection](detection_by_width.png)",
        ]

    if "position" in r:
        p = r["position"]
        L += ["", "## 2. Position accuracy vs NGS tracking", ""]
        L.append(
            "Method: our tracks are linked to `nfl_player_id` by majority vote of IoU >= 0.5 "
            "matches against `train_baseline_helmets.csv` (>= 10 votes, >= 60% agreement). "
            "NGS step s is compared with our helmet position interpolated at video frame "
            "(snap_s + 0.1 s) * fps + 1. Each sample is kept only if, at that frame, our track's "
            "box overlaps the same player's baseline helmet box (IoU >= 0.5); baseline boxes "
            "start at the snap, so only post-snap samples can be verified. A rigid transform "
            "(rotation + translation, no scale) from camera frame to the field plane is fitted "
            "per play-view on verified samples at NGS steps "
            f"{p['fit_window']['steps'][0]}..{p['fit_window']['steps'][1]} (first 0.5 s after "
            "the snap), then applied unchanged to the whole play. Errors are split along / "
            "across the viewing ray on the field plane.\n\nWhy not a pre-snap window: "
            "trusting whole-track links before the snap put about half the players on the "
            "wrong NGS trace (ID switches at the snap), which a pixel-space homography check "
            "exposed (30-125 px reprojection for those players vs 2-10 px for the rest)."
        )
        L.append(
            "\nNGS measures the shoulder pads, not the helmet. That offset is modelled as "
            "residual = b + k_face * facing + k_side * side (player orientation from NGS) and "
            "reported as **bias**; everything left is **scatter**."
        )
        L += [
            "",
            "### Per play-view fit",
            "",
            "| play | view | tracks | linked | verified samples (frac. of verifiable) | "
            "fit RMS (m) | "
            "fitted depth scale | implied HFOV | pad offset (m) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for pv in r["per_play_view"]:
            q = pv["position"]
            if not q or "error" in q:
                L.append(
                    f"| {pv['play']} | {pv['view']} | {pv['tracks']} | "
                    f"{pv['linked_tracks']} | {q.get('n_points', 0)} | "
                    f"{(q or {}).get('error', 'no samples')} | | | |"
                )
                continue
            L.append(
                f"| {pv['play']} | {pv['view']} | {pv['tracks']} | {pv['linked_tracks']} | "
                f"{q['n_points']} ({f3(q['verified_fraction'], 2)}) | "
                f"{f3(q['fit_rms_m'], 2)} | {f3(q['depth_scale_fitted'], 2)} | "
                f"{f3(q['effective_hfov_deg'], 1)} deg | {f3(q['rigid_pad_offset_m'], 2)} |"
            )
        for tag, title in (
            ("rigid_assumed_fov", "Rigid fit, assumed 60 deg HFOV (as specified)"),
            ("rigid_fitted_depth_scale", "Diagnostic: depth scale fitted per play-view"),
        ):
            s = p[tag]
            o = s["overall"]
            L += [
                "",
                f"### {title}",
                "",
                "| | across-ray (m) | along-ray (m) |",
                "|---|---|---|",
                f"| RMS, raw | {f3(o['across_rms_raw'])} | {f3(o['along_rms_raw'])} |",
                f"| RMS, pad bias removed (scatter) | {f3(o['across_rms_after_pad_bias'])} | "
                f"{f3(o['along_rms_after_pad_bias'])} |",
                f"| RMS about each track's own 1 s mean | "
                f"{f3(o['across_within_track_1s_rms'])} | {f3(o['along_within_track_1s_rms'])} |",
                f"| samples | {o['n']} | |",
                "",
                "| range (m) | n | across RMS | along RMS | across median abs | along median abs |",
                "|---|---|---|---|---|---|",
            ]
            for b in s["by_range"]:
                hi = "+" if b["range_m"][1] >= 1000 else f"-{b['range_m'][1]}"
                L.append(
                    f"| {b['range_m'][0]}{hi} | {b['n']} | "
                    f"{f3(b['across_rms_after_pad_bias'])} | "
                    f"{f3(b['along_rms_after_pad_bias'])} | {f3(b['across_median_abs'])} | "
                    f"{f3(b['along_median_abs'])} |"
                )
        L += [
            "",
            "![position vs range](position_error_vs_range.png)",
            "",
            "![position vs range, fitted depth](position_error_vs_range_fitted_depth.png)",
            "",
            "![position vs time](position_error_vs_time.png)",
        ]
        bt = p["rigid_assumed_fov"]["by_time"]
        if bt:
            L += ["", "| t since snap (s) | n | across RMS | along RMS |", "|---|---|---|---|"]
            L += [
                f"| {b['t_s'][0]}..{b['t_s'][1]} | {b['n']} | "
                f"{f3(b['across_rms_after_pad_bias'])} | {f3(b['along_rms_after_pad_bias'])} |"
                for b in bt
            ]
        if "bearing" in p:
            L += render_bearing(r, p["bearing"])

    if "contact" in r:
        c = r["contact"]
        d = c["default"]
        L += [
            "",
            "## 3. Impact candidates vs contact labels",
            "",
            f"Event = {c['event_definition']}; tolerance +-{c['tolerance_s']:g} s. Labels "
            "cover any player-player contact (hands, bodies), not only helmet impacts. A "
            "candidate is correct if its two linked players are labelled in contact within the "
            "tolerance; candidates on unlinked tracks cannot be correct and count against "
            "precision. Each view is scored on its own.",
            "",
            f"At the current default (dV >= {d['dv_threshold']:g} m/s, proximity "
            f"{d['proximity_widths']:g} helmet widths):",
            "",
            "| | value |",
            "|---|---|",
            f"| candidates (all play-views) | {d['n_candidates']} "
            f"({d['candidates_per_play_view']:.0f} per play-view) |",
            f"| candidates on unlinked tracks | {d['unlinked_candidates']} |",
            f"| **precision** | **{f3(d['precision'])}** ({d['true_positives']} correct) |",
            f"| contact onsets, summed over views | {d['events_per_view_total']} |",
            f"| of which both players were tracked and linked | "
            f"{c['events_observable_per_view_total']} |",
            f"| **recall** (per view) | **{f3(d['recall'])}** ({d['events_found']} found) |",
            f"| recall, found in either view | {c['events_found_in_either_view']} / "
            f"{c['events_unique']} |",
            f"| **median timing offset** (candidate - label) | "
            f"**{f3(d['median_timing_offset_ms'], 0)} ms** (IQR "
            f"{', '.join(f3(x, 0) for x in (d['timing_offset_iqr_ms'] or []))}) |",
            "",
            "![contact PR](contact_pr.png)",
            "",
            "| proximity | dV threshold | candidates | precision | recall | median offset ms |",
            "|---|---|---|---|---|---|",
        ]
        L += [
            f"| {s['proximity_widths']:g} | {s['dv_threshold']:g} | {s['n_candidates']} | "
            f"{f3(s['precision'])} | {f3(s['recall'])} | {f3(s['median_timing_offset_ms'], 0)} |"
            for s in c["sweep"]
        ]

    if "impact_labels" in r:
        il = r["impact_labels"]
        L += [
            "",
            "### Against helmet-impact labels (impact-detection, held-out test games)",
            "",
            f"Videos: {', '.join(f'`{v}`' for v in il['videos'])}. Found = a candidate on "
            "the labelled helmet's track within +-4 frames; precision = candidates within +-4 "
            "frames of a labelled impact involving one of their tracks.",
            "",
            "![impact PR](impact_labels_pr.png)",
            "",
            "| proximity | dV threshold | candidates/video | precision | recall |",
            "|---|---|---|---|---|",
        ]
        L += [
            f"| {s['proximity_widths']:g} | {s['dv_threshold']:g} | "
            f"{s['candidates_per_video']:.0f} | {f3(s['precision'])} | {f3(s['recall'])} |"
            for s in il["sweep"]
        ]
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
