"""Impact candidates: two helmets close together AND a sudden velocity change.

Tuned to over-trigger. A false candidate costs a little compute and a reviewer's glance;
a missed impact is a measurement we never make. Thresholds are therefore low and every
candidate carries the numbers needed to reject it later (fit residuals, sample counts).

Proximity is measured in helmet widths between box centres in the image, which is the
across-ray separation in units of D (0.28 m): it needs no depth, so it is as reliable as
the detections. Two helmets at different depths that overlap in the image also pass,
which is the intended direction of error.

The velocity-change score of a track at frame f is the across-ray delta-V of short line
fits on each side of f (kinematics.delta_v on metric.across_ray_positions). Across-ray
only: along-ray (depth) velocity is ~50x noisier and would make the score fire on noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fv.kinematics import delta_v
from fv.metric import Camera, across_ray_positions, positions, smooth_widths
from fv.track import Track

# Chosen on three TRAINING-game clips (89 labelled impacts; test-game clips are not used
# for tuning): dv 0.7 / prox 2 found 95% of tracked impacts at ~655 candidates per play;
# dv 1.0 / prox 3 found 94% at ~900; prox 4 added 1-2 impacts for ~1000 more candidates.
DEFAULT_PROXIMITY_WIDTHS = 2.0  # centres within 2 helmet widths (~0.56 m across the ray)
DEFAULT_DV_THRESHOLD = 0.7  # m/s, across-ray; low on purpose
DEFAULT_SCORE_WINDOW = 6  # frames each side for the detection score (shorter = sharper in time)
DEFAULT_MERGE_GAP = 4  # frames: score peaks of the same pair closer than this merge
DEFAULT_OCCLUSION_FRAMES = 6  # a partner unseen for up to this many frames still counts


@dataclass
class TrackState:
    """Per-track arrays used by the pipeline."""

    id: int
    frames: np.ndarray  # (n,)
    t: np.ndarray  # (n,) seconds
    boxes: np.ndarray  # (n, 4) xyxy px
    centres: np.ndarray  # (n, 2) px
    width_px: np.ndarray  # (n,) raw box width
    width_smooth: np.ndarray  # (n,) running median
    xyz: np.ndarray  # (n, 3) metres, camera frame; use for range only (see fv.metric)
    helmet_m: float
    score: np.ndarray = field(default=None)  # (n,) across-ray delta-V magnitude, nan if n/a

    def index(self, frame: int) -> int | None:
        i = int(np.searchsorted(self.frames, frame))
        return i if i < len(self.frames) and self.frames[i] == frame else None


def build_states(
    tracks: dict[int, Track], fps: float, cam: Camera, helmet_width_m: float, min_len: int = 3
) -> dict[int, TrackState]:
    out = {}
    for tid, tr in tracks.items():
        frames, boxes, _ = tr.arrays()
        if len(frames) < min_len:
            continue
        order = np.argsort(frames)
        frames, boxes = frames[order], boxes[order]
        c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
        w = boxes[:, 2] - boxes[:, 0]
        ws = smooth_widths(frames, w)
        out[tid] = TrackState(
            id=tid,
            frames=frames,
            t=(frames - 1) / fps,
            boxes=boxes,
            centres=c,
            width_px=w,
            width_smooth=ws,
            xyz=positions(c[:, 0], c[:, 1], ws, cam, helmet_width_m),
            helmet_m=helmet_width_m,
        )
    return out


def velocity_change_scores(s: TrackState, window: int = DEFAULT_SCORE_WINDOW) -> np.ndarray:
    score = np.full(len(s.frames), np.nan)
    min_frames = max(3, window - 2)
    for i, ti in enumerate(s.t):
        p = across_ray_positions(s.centres, s.width_smooth, s.t, ti, helmet_width_m=s.helmet_m)
        r = delta_v(s.t, p, ti, window=window, min_frames=min_frames)
        if r is not None:
            score[i] = r.magnitude
    return score


@dataclass
class Candidate:
    frame: int
    track_a: int
    track_b: int
    separation_widths: float
    score_a: float
    score_b: float
    n_frames_flagged: int

    @property
    def score(self) -> float:
        return float(np.nanmax([self.score_a, self.score_b]))


def find_candidates(
    states: dict[int, TrackState],
    proximity_widths: float = DEFAULT_PROXIMITY_WIDTHS,
    dv_threshold: float = DEFAULT_DV_THRESHOLD,
    merge_gap: int = DEFAULT_MERGE_GAP,
    score_window: int = DEFAULT_SCORE_WINDOW,
    occlusion_frames: int = DEFAULT_OCCLUSION_FRAMES,
) -> list[Candidate]:
    """Pairs of helmets within `proximity_widths` of each other while either one shows an
    across-ray velocity change >= `dv_threshold`.

    A partner missing at frame f (often hidden by the other helmet at the moment of
    contact) is placed at its nearest position within +-`occlusion_frames`.
    Each run of flagged frames for a pair yields one candidate per local score peak
    (highest within +-`merge_gap` frames), not just the run's maximum: the run maximum is
    often a tracking artefact a few frames away from the real contact.
    """
    for s in states.values():
        if s.score is None:
            s.score = velocity_change_scores(s, score_window)

    # frame -> [(track_id, centre, width, score)], including recently-seen partners
    by_frame: dict[int, list[tuple[int, np.ndarray, float, float]]] = {}
    for s in states.values():
        f_all = s.frames
        lo, hi = int(f_all[0]) - occlusion_frames, int(f_all[-1]) + occlusion_frames
        for f in range(lo, hi + 1):
            j = int(np.argmin(np.abs(f_all - f)))
            if abs(int(f_all[j]) - f) > occlusion_frames:
                continue
            present = int(f_all[j]) == f
            sc = float(s.score[j]) if present else np.nan
            by_frame.setdefault(f, []).append((s.id, s.centres[j], float(s.width_smooth[j]), sc))

    hits: dict[tuple[int, int], dict[int, tuple[float, float, float]]] = {}
    for f, members in by_frame.items():
        if len(members) < 2:
            continue
        ids = [m[0] for m in members]
        c = np.stack([m[1] for m in members])
        w = np.array([m[2] for m in members])
        sc = np.array([m[3] for m in members])
        d = np.linalg.norm(c[:, None] - c[None], axis=2) / ((w[:, None] + w[None]) / 2)
        hot = np.nan_to_num(sc, nan=-1) >= dv_threshold
        for a, b in zip(*np.nonzero(np.triu(d < proximity_widths, 1)), strict=True):
            if hot[a] or hot[b]:
                if ids[a] < ids[b]:
                    key, sa, sb = (ids[a], ids[b]), sc[a], sc[b]
                else:
                    key, sa, sb = (ids[b], ids[a]), sc[b], sc[a]
                hits.setdefault(key, {})[f] = (float(d[a, b]), float(sa), float(sb))

    out = []
    for (ta, tb), rows in hits.items():
        frames = sorted(rows)
        peak = {f: np.nanmax(rows[f][1:]) for f in frames}
        run_start = 0
        for k in range(1, len(frames) + 1):
            if k < len(frames) and frames[k] - frames[k - 1] <= merge_gap:
                continue
            run = frames[run_start:k]
            for f in run:
                near = [g for g in run if abs(g - f) <= merge_gap]
                if peak[f] >= max(peak[g] for g in near) and not any(
                    g < f and peak[g] == peak[f] for g in near
                ):
                    d, sa, sb = rows[f]
                    out.append(Candidate(f, ta, tb, d, sa, sb, len(run)))
            run_start = k
    out.sort(key=lambda c: (c.frame, c.track_a, c.track_b))
    return out
