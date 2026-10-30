"""Label-file handling: column aliasing, box cleaning, YOLO encoding, game-level splits.

All boxes in the NFL CSVs are top-left + size in pixels: (left, top, width, height).
YOLO wants normalised centre + size: (cx/W, cy/H, w/W, h/H).
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Canonical field -> accepted column names, across nfl-impact-detection (2020/21),
# nfl-health-and-safety-helmet-assignment (2021) and nfl-player-contact-detection (2022).
ALIASES: dict[str, tuple[str, ...]] = {
    "image": ("image", "image_name", "filename", "file_name", "img"),
    "video": ("video", "video_name", "video_file"),
    "frame": ("frame", "frame_id", "frame_num", "frameNumber"),
    "game_key": ("gameKey", "game_key", "gamekey", "game_id", "gameId"),
    "play_id": ("playID", "play_id", "playId"),
    "game_play": ("game_play", "gamePlay"),
    "view": ("view", "camera", "camera_view"),
    # Deliberately no bare "x"/"y": in the tracking CSVs those are field positions in yards.
    "left": ("left", "bbox_left"),
    "top": ("top", "bbox_top"),
    "width": ("width", "bbox_width"),
    "height": ("height", "bbox_height"),
    "label": ("label", "player_label"),
}


class ColumnError(KeyError):
    """A required field matched none of its aliases."""


def find_column(columns: Iterable[str], fld: str, required: bool = True) -> str | None:
    """Return the column in `columns` that matches one of `fld`'s aliases."""
    cols = list(columns)
    for alias in ALIASES[fld]:
        if alias in cols:
            return alias
    lowered = {c.lower(): c for c in cols}
    for alias in ALIASES[fld]:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    if required:
        raise ColumnError(
            f"no column for field {fld!r}: tried {list(ALIASES[fld])}; columns present: {cols}"
        )
    return None


def canonicalize(
    df: pd.DataFrame, required: Iterable[str], optional: Iterable[str] = ()
) -> pd.DataFrame:
    """Return a frame with canonical column names for the requested fields."""
    out = {}
    for fld in required:
        out[fld] = df[find_column(df.columns, fld)]
    for fld in optional:
        col = find_column(df.columns, fld, required=False)
        if col is not None:
            out[fld] = df[col]
    return pd.DataFrame(out, index=df.index)


_GAME_PREFIX = re.compile(r"^(\d+)_")


def game_key_from_name(name: str) -> str:
    """'57583_000082_Endzone_frame0001.jpg' -> '57583'."""
    base = name.rsplit("/", 1)[-1]
    m = _GAME_PREFIX.match(base)
    if not m:
        raise ValueError(f"cannot derive game key from filename {name!r}")
    return m.group(1)


def game_keys(df: pd.DataFrame, name_field: str) -> pd.Series:
    """Game key per row: gameKey column, then game_play prefix, then filename prefix."""
    col = find_column(df.columns, "game_key", required=False)
    if col is not None:
        return df[col].astype(str)
    col = find_column(df.columns, "game_play", required=False)
    if col is not None:
        return df[col].astype(str).str.split("_").str[0]
    col = find_column(df.columns, name_field)
    return df[col].astype(str).map(game_key_from_name)


@dataclass
class CleanStats:
    kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def add(self, other: CleanStats) -> None:
        self.kept += other.kept
        for k, v in other.dropped.items():
            self.dropped[k] = self.dropped.get(k, 0) + v


def clean_boxes(
    boxes: pd.DataFrame, img_w: int, img_h: int, tol: float = 2.0
) -> tuple[pd.DataFrame, CleanStats]:
    """Drop degenerate boxes. `boxes` has canonical left/top/width/height columns.

    - non-finite or width/height <= 0             -> 'degenerate'
    - extends past the frame by more than `tol` px -> 'outside_frame'
    Overshoot within `tol` (annotation rounding) is clipped to the frame.
    """
    x0 = boxes["left"].astype(float).to_numpy()
    y0 = boxes["top"].astype(float).to_numpy()
    w = boxes["width"].astype(float).to_numpy()
    h = boxes["height"].astype(float).to_numpy()

    finite = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(w) & np.isfinite(h)
    degenerate = ~finite | (w <= 0) | (h <= 0)
    with np.errstate(invalid="ignore"):
        outside = ~degenerate & (
            (x0 < -tol) | (y0 < -tol) | (x0 + w > img_w + tol) | (y0 + h > img_h + tol)
        )
    keep = ~degenerate & ~outside

    out = boxes.loc[keep].copy()
    x1 = np.clip(x0[keep] + w[keep], 0, img_w)
    y1 = np.clip(y0[keep] + h[keep], 0, img_h)
    out["left"] = np.clip(x0[keep], 0, img_w)
    out["top"] = np.clip(y0[keep], 0, img_h)
    out["width"] = x1 - out["left"].to_numpy()
    out["height"] = y1 - out["top"].to_numpy()
    # Clipping a box that sat right on the border can collapse it.
    collapsed = (out["width"] <= 0) | (out["height"] <= 0)
    out = out.loc[~collapsed]

    stats = CleanStats(
        kept=len(out),
        dropped={
            "degenerate": int(degenerate.sum()) + int(collapsed.sum()),
            "outside_frame": int(outside.sum()),
        },
    )
    return out, stats


def to_yolo_lines(boxes: pd.DataFrame, img_w: int, img_h: int, cls: int = 0) -> list[str]:
    """Encode top-left xywh pixel boxes as YOLO 'cls cx cy w h' (normalised) lines."""
    lines = []
    for x, y, w, h in boxes[["left", "top", "width", "height"]].itertuples(index=False):
        cx = (x + w / 2) / img_w
        cy = (y + h / 2) / img_h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w / img_w:.6f} {h / img_h:.6f}")
    return lines


def parse_yolo_lines(lines: Iterable[str], img_w: int, img_h: int) -> list[tuple[float, ...]]:
    """Inverse of `to_yolo_lines`: returns (cls, x0, y0, x1, y1) in pixels."""
    out = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
        out.append(
            (
                c,
                (cx - w / 2) * img_w,
                (cy - h / 2) * img_h,
                (cx + w / 2) * img_w,
                (cy + h / 2) * img_h,
            )
        )
    return out


SPLITS = ("train", "val", "test")


def split_games(
    groups: Mapping[str, Iterable[str]],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> dict[str, str]:
    """Assign every game to exactly one split.

    `groups` maps a stratum name (e.g. 'video', 'image_only') to its game keys; each stratum
    is split separately so that val/test get games from every source. A game listed in more
    than one stratum is assigned once, in the first stratum it appears in.
    """
    assigned: dict[str, str] = {}
    rng = random.Random(seed)
    for _, games in groups.items():
        todo = sorted({str(g) for g in games} - assigned.keys())
        rng.shuffle(todo)
        n = len(todo)
        n_val = round(n * fractions[1])
        n_test = round(n * fractions[2])
        # With few games, still give val/test at least one each when possible.
        if n >= 3:
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        for i, g in enumerate(todo):
            if i < n_val:
                assigned[g] = "val"
            elif i < n_val + n_test:
                assigned[g] = "test"
            else:
                assigned[g] = "train"
    return assigned


def width_summary(widths: Iterable[float]) -> dict[str, float]:
    w = np.asarray(list(widths), dtype=float)
    if w.size == 0:
        return {"n": 0}
    return {
        "n": int(w.size),
        "p10": float(np.percentile(w, 10)),
        "p50": float(np.percentile(w, 50)),
        "p90": float(np.percentile(w, 90)),
        "frac_lt_20px": float((w < 20).mean()),
    }
