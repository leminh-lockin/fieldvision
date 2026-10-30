"""Convert NFL helmet label CSVs into a single-class YOLO dataset, split by game."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from fv.labels import (
    SPLITS,
    CleanStats,
    canonicalize,
    clean_boxes,
    game_keys,
    split_games,
    to_yolo_lines,
    width_summary,
)

BOX = ("left", "top", "width", "height")


def load_image_labels(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    df = canonicalize(raw, ("image", *BOX))
    df["game"] = game_keys(raw, "image").to_numpy()
    return df


def load_video_labels(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    df = canonicalize(raw, ("video", "frame", *BOX))
    df["frame"] = df["frame"].astype(int)
    df["game"] = game_keys(raw, "video").to_numpy()
    return df


@dataclass
class Sample:
    name: str  # output stem
    source: str  # 'image' | 'video'
    game: str
    width: int
    height: int
    boxes: pd.DataFrame


@dataclass
class Report:
    every: int
    seed: int
    games: dict[str, list[str]] = field(default_factory=lambda: {s: [] for s in SPLITS})
    counts: dict[str, dict[str, dict[str, int]]] = field(
        default_factory=lambda: {
            s: {src: {"images": 0, "boxes": 0} for src in ("image", "video")} for s in SPLITS
        }
    )
    widths: dict[str, list[float]] = field(default_factory=lambda: {s: [] for s in SPLITS})
    clean: CleanStats = field(default_factory=CleanStats)
    image_sizes: dict[str, int] = field(default_factory=dict)
    missing_files: list[str] = field(default_factory=list)

    def record(self, split: str, s: Sample) -> None:
        c = self.counts[split][s.source]
        c["images"] += 1
        c["boxes"] += len(s.boxes)
        self.widths[split].extend(s.boxes["width"].tolist())
        key = f"{s.width}x{s.height}"
        self.image_sizes[key] = self.image_sizes.get(key, 0) + 1

    def to_dict(self) -> dict:
        all_w = [w for s in SPLITS for w in self.widths[s]]
        return {
            "every": self.every,
            "seed": self.seed,
            "games": {s: sorted(g) for s, g in self.games.items()},
            "counts": self.counts,
            "box_width_px": {
                "all": width_summary(all_w),
                **{s: width_summary(self.widths[s]) for s in SPLITS},
            },
            "box_width_histogram": width_histogram(all_w),
            "boxes_kept": self.clean.kept,
            "boxes_dropped": self.clean.dropped,
            "image_sizes": self.image_sizes,
            "missing_files": self.missing_files,
        }


HIST_EDGES = (0, 10, 15, 20, 25, 30, 40, 50, 75, 100, float("inf"))


def width_histogram(widths: list[float]) -> list[dict]:
    counts, _ = np.histogram(np.asarray(widths, dtype=float), bins=np.asarray(HIST_EDGES))
    total = max(int(counts.sum()), 1)
    return [
        {"lo": lo, "hi": hi, "n": int(n), "frac": int(n) / total}
        for lo, hi, n in zip(HIST_EDGES[:-1], HIST_EDGES[1:], counts, strict=True)
    ]


def format_report(r: dict) -> str:
    lines = [f"FieldVision data report (video every={r['every']}, seed={r['seed']})", ""]
    lines.append(f"{'split':<6} {'games':>5} {'src':<6} {'images':>8} {'boxes':>9}")
    for s in SPLITS:
        for src in ("image", "video"):
            c = r["counts"][s][src]
            lines.append(
                f"{s:<6} {len(r['games'][s]):>5} {src:<6} {c['images']:>8} {c['boxes']:>9}"
            )
    lines += ["", f"boxes kept: {r['boxes_kept']}  dropped: {r['boxes_dropped']}"]
    lines.append(f"image sizes: {r['image_sizes']}")
    if r["missing_files"]:
        lines.append(f"MISSING source files ({len(r['missing_files'])}): {r['missing_files'][:5]}")
    lines += [
        "",
        "helmet box width (px)",
        f"{'split':<6} {'n':>8} {'p10':>6} {'p50':>6} {'p90':>6} {'<20px':>7}",
    ]
    for s in ("all", *SPLITS):
        w = r["box_width_px"][s]
        if w["n"] == 0:
            lines.append(f"{s:<6} {0:>8}")
            continue
        lines.append(
            f"{s:<6} {w['n']:>8} {w['p10']:>6.1f} {w['p50']:>6.1f} {w['p90']:>6.1f} "
            f"{w['frac_lt_20px']:>7.1%}"
        )
    lines += ["", "width histogram (all splits)"]
    for b in r["box_width_histogram"]:
        hi = "inf" if b["hi"] == float("inf") else f"{b['hi']:.0f}"
        bar = "#" * round(b["frac"] * 100)
        lines.append(f"  [{b['lo']:>3.0f},{hi:>4}) {b['n']:>8} {b['frac']:>6.1%} {bar}")
    return "\n".join(lines)


def _write(out: Path, split: str, s: Sample, image_src: Path | np.ndarray) -> None:
    img_path = out / "images" / split / f"{s.name}.jpg"
    if isinstance(image_src, Path):
        img_path.symlink_to(image_src.resolve())
    else:
        cv2.imwrite(str(img_path), image_src, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lbl = to_yolo_lines(s.boxes, s.width, s.height)
    (out / "labels" / split / f"{s.name}.txt").write_text("\n".join(lbl) + ("\n" if lbl else ""))


def prepare(
    image_csv: Path | None,
    image_dir: Path | None,
    video_csv: Path | None,
    video_dir: Path | None,
    out: Path,
    every: int = 6,
    seed: int = 0,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict:
    if every < 1:
        raise ValueError("every must be >= 1")
    imgs = load_image_labels(image_csv) if image_csv else None
    vids = load_video_labels(video_csv) if video_csv else None

    video_games = set(vids["game"]) if vids is not None else set()
    image_games = set(imgs["game"]) if imgs is not None else set()
    assignment = split_games(
        {"video": video_games, "image_only": image_games - video_games}, fractions, seed
    )

    # Generated directories only: stale files from a previous split would leak across splits.
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        for s in SPLITS:
            (out / sub / s).mkdir(parents=True, exist_ok=True)

    rep = Report(every=every, seed=seed)
    for g, s in assignment.items():
        rep.games[s].append(g)

    if imgs is not None:
        assert image_dir is not None
        for name, boxes in imgs.groupby("image", sort=True):
            src = image_dir / name
            if not src.exists():
                rep.missing_files.append(str(src))
                continue
            with Image.open(src) as im:  # reads the header only
                w, h = im.size
            kept, st = clean_boxes(boxes, w, h)
            rep.clean.add(st)
            game = boxes["game"].iloc[0]
            sample = Sample(Path(name).stem, "image", game, w, h, kept)
            split = assignment[game]
            _write(out, split, sample, src)
            rep.record(split, sample)

    if vids is not None:
        assert video_dir is not None
        for video, vboxes in vids.groupby("video", sort=True):
            src = video_dir / video
            if not src.exists():
                rep.missing_files.append(str(src))
                continue
            # Label frames are 1-based: frame=1 is the first decoded frame (checked on the real
            # data: in 119/120 videos labels run 1..N with N == decoded frame count).
            bad = vboxes["frame"] < 1
            if bad.any():
                rep.clean.dropped["bad_frame_index"] = rep.clean.dropped.get(
                    "bad_frame_index", 0
                ) + int(bad.sum())
                vboxes = vboxes.loc[~bad]
            wanted = {f for f in vboxes["frame"].unique() if (f - 1) % every == 0}
            by_frame = {f: b for f, b in vboxes.groupby("frame") if f in wanted}
            game = vboxes["game"].iloc[0]
            split = assignment[game]
            cap = cv2.VideoCapture(str(src))
            idx = 0
            last = max(wanted) if wanted else 0
            while idx < last:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                if idx not in by_frame:
                    continue
                h, w = frame.shape[:2]
                kept, st = clean_boxes(by_frame[idx], w, h)
                rep.clean.add(st)
                sample = Sample(f"{Path(video).stem}_frame{idx:04d}", "video", game, w, h, kept)
                _write(out, split, sample, frame)
                rep.record(split, sample)
            cap.release()
            if idx < last:
                rep.missing_files.append(f"{src}: decoded {idx} frames, labels go to {last}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: helmet\n"
    )
    result = rep.to_dict()
    (out / "report.json").write_text(json.dumps(result, indent=2))
    (out / "report.txt").write_text(format_report(result) + "\n")
    return result
