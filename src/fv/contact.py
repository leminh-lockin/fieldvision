"""Score impact candidates against frame-level contact labels (nfl-player-contact-detection)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def pair(a, b) -> tuple[str, str]:
    a, b = str(a), str(b)
    return (a, b) if a < b else (b, a)


def contact_steps(labels: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """{player pair: sorted steps with contact == 1}, player-player only."""
    pp = labels[(labels["nfl_player_id_2"].astype(str) != "G") & (labels["contact"] == 1)]
    out: dict[tuple[str, str], list[int]] = {}
    for a, b, s in zip(pp["nfl_player_id_1"], pp["nfl_player_id_2"], pp["step"], strict=True):
        out.setdefault(pair(a, b), []).append(int(s))
    return {k: np.array(sorted(v)) for k, v in out.items()}


def onsets(steps_by_pair: dict[tuple[str, str], np.ndarray]) -> list[tuple[int, tuple]]:
    """(onset step, pair) for every run of consecutive contact steps."""
    out = []
    for p, steps in steps_by_pair.items():
        prev = None
        for s in steps:
            if prev is None or s != prev + 1:
                out.append((int(s), p))
            prev = s
    return sorted(out)


@dataclass
class LinkedCandidate:
    frame: float  # video frame (refined impact frame if available)
    players: tuple[str, str] | None  # None if either track is unlinked
    score: float  # max across-ray velocity-change score of the pair (m/s)


def score(
    cands: list[LinkedCandidate],
    steps_by_pair: dict[tuple[str, str], np.ndarray],
    frame_of_step,
    tol_s: float,
    fps: float,
) -> dict:
    """Precision, recall and timing offsets of candidates against contact labels."""
    tol_f = tol_s * fps
    ev = onsets(steps_by_pair)
    ev_frames = [float(frame_of_step(s)) for s, _ in ev]

    tp = 0
    unlinked = 0
    for c in cands:
        if c.players is None:
            unlinked += 1
            continue
        steps = steps_by_pair.get(c.players)
        if steps is None:
            continue
        fr = np.array([frame_of_step(s) for s in steps])
        if np.any(np.abs(fr - c.frame) <= tol_f):
            tp += 1

    found, offsets_ms = 0, []
    for (_, p), ef in zip(ev, ev_frames, strict=True):
        near = [c.frame for c in cands if c.players == p and abs(c.frame - ef) <= tol_f]
        best = min(near, key=lambda f: abs(f - ef)) if near else None
        if best is not None:
            found += 1
            offsets_ms.append((best - ef) / fps * 1000)

    n = len(cands)
    return {
        "n_candidates": n,
        "n_candidates_unlinked": unlinked,
        "true_positives": tp,
        "precision": tp / n if n else float("nan"),
        "n_events": len(ev),
        "events_found": found,
        "recall": found / len(ev) if ev else float("nan"),
        "timing_offset_ms": offsets_ms,
        "median_timing_offset_ms": float(np.median(offsets_ms)) if offsets_ms else float("nan"),
    }
