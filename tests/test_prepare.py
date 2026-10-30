"""End-to-end conversion on synthetic stills and a synthetic video."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from fv.labels import parse_yolo_lines
from fv.prepare import format_report, prepare

# (image name, (w, h), [(left, top, width, height), ...])
STILLS = [
    ("57583_000082_Endzone_frame0001.jpg", (1280, 720), [(100, 200, 20, 24), (600, 300, 40, 44)]),
    ("57584_000100_Sideline_frame0010.jpg", (1920, 1080), [(1500, 900, 30, 30)]),
] + [
    (f"{g}_000001_Endzone_frame0001.jpg", (1280, 720), [(50, 50, 18, 18)])
    for g in range(57590, 57600)
]

VIDEO = "57700_000123_Endzone.mp4"
N_FRAMES = 13
VW, VH = 320, 240


def box_at(frame: int) -> tuple[int, int, int, int]:
    """A white square that moves 16 px right per frame, so off-by-one frame errors show up."""
    return (16 * frame, 100, 24, 24)


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rows = []
    for name, (w, h), boxes in STILLS:
        img = np.zeros((h, w, 3), np.uint8)
        for x, y, bw, bh in boxes:
            img[y : y + bh, x : x + bw] = 255
            rows.append((name, "Helmet", x, bw, y, bh))
        cv2.imwrite(str(img_dir / name), img)
    rows.append((STILLS[0][0], "Helmet", 10, 0, 10, 10))  # zero width
    pd.DataFrame(rows, columns=["image", "label", "left", "width", "top", "height"]).to_csv(
        tmp_path / "image_labels.csv", index=False
    )

    vid_dir = tmp_path / "train"
    vid_dir.mkdir()
    vw = cv2.VideoWriter(str(vid_dir / VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), 30, (VW, VH))
    vrows = []
    for f in range(1, N_FRAMES + 1):  # labels are 1-based
        img = np.zeros((VH, VW, 3), np.uint8)
        x, y, w, h = box_at(f)
        img[y : y + h, x : x + w] = 255
        vw.write(img)
        vrows.append((57700, 123, "Endzone", VIDEO, f, "H1", x, w, y, h, 0))
    vw.release()
    vrows.append((57700, 123, "Endzone", VIDEO, 7, "H2", 300, 50, 10, 10, 0))  # outside frame
    vrows.append((57700, 123, "Endzone", VIDEO, 0, "H3", 10, 10, 10, 10, 0))  # stray frame 0
    pd.DataFrame(
        vrows,
        columns=[
            "gameKey",
            "playID",
            "view",
            "video",
            "frame",
            "label",
            "left",
            "width",
            "top",
            "height",
            "impact",
        ],
    ).to_csv(tmp_path / "video_labels.csv", index=False)
    return tmp_path


def run(raw: Path, out: Path, every: int = 6) -> dict:
    return prepare(
        raw / "image_labels.csv",
        raw / "images",
        raw / "video_labels.csv",
        raw / "train",
        out,
        every=every,
    )


def read_labels(out: Path, split: str, stem: str, w: int, h: int):
    return parse_yolo_lines((out / "labels" / split / f"{stem}.txt").read_text().splitlines(), w, h)


def find_split(out: Path, stem: str) -> str:
    (hit,) = [s for s in ("train", "val", "test") if (out / "labels" / s / f"{stem}.txt").exists()]
    return hit


def test_end_to_end(raw: Path, tmp_path: Path):
    out = tmp_path / "yolo"
    rep = run(raw, out)

    # every label decodes back onto bright pixels, at the image's true size
    for name, (w, h), boxes in STILLS:
        stem = Path(name).stem
        split = find_split(out, stem)
        img = cv2.imread(str(out / "images" / split / name))
        assert img.shape[:2] == (h, w)
        got = read_labels(out, split, stem, w, h)
        assert len(got) == len(boxes)
        for (_, x0, y0, x1, y1), (x, y, bw, bh) in zip(got, boxes, strict=True):
            assert (x0, y0, x1, y1) == pytest.approx((x, y, x + bw, y + bh), abs=0.01)
            assert img[round(y0) + 2 : round(y1) - 2, round(x0) + 2 : round(x1) - 2].min() > 200

    # video: every=6 keeps frames 1, 7, 13 and each box lands on that frame's square
    stem = Path(VIDEO).stem
    split = find_split(out, f"{stem}_frame0001")
    kept = sorted(p.stem for p in (out / "images" / split).glob(f"{stem}_frame*.jpg"))
    assert kept == [f"{stem}_frame{f:04d}" for f in (1, 7, 13)]
    for f in (1, 7, 13):
        img = cv2.imread(str(out / "images" / split / f"{stem}_frame{f:04d}.jpg"))
        ((_, x0, y0, x1, y1),) = read_labels(out, split, f"{stem}_frame{f:04d}", VW, VH)
        inner = img[round(y0) + 3 : round(y1) - 3, round(x0) + 3 : round(x1) - 3]
        assert inner.mean() > 200, f"frame {f}: label box is not on the square"

    assert rep["boxes_dropped"] == {"degenerate": 1, "outside_frame": 1, "bad_frame_index": 1}
    assert rep["image_sizes"]["1920x1080"] == 1
    assert rep["counts"][split]["video"]["images"] == 3
    total = sum(
        rep["counts"][s][src]["images"] for s in rep["counts"] for src in ("image", "video")
    )
    assert total == len(STILLS) + 3
    assert rep["box_width_px"]["all"]["n"] == sum(len(b) for *_, b in STILLS) + 3
    assert "helmet box width" in format_report(rep)
    assert (out / "dataset.yaml").read_text().count("helmet") == 1


def test_split_is_by_game(raw: Path, tmp_path: Path):
    out = tmp_path / "yolo"
    rep = run(raw, out)
    games = [set(rep["games"][s]) for s in ("train", "val", "test")]
    assert not (games[0] & games[1] or games[0] & games[2] or games[1] & games[2])
    for s in ("train", "val", "test"):
        for p in (out / "labels" / s).glob("*.txt"):
            assert p.name.split("_")[0] in rep["games"][s]
    assert rep["games"]["val"] and rep["games"]["test"]


def test_rerun_leaves_no_stale_files(raw: Path, tmp_path: Path):
    out = tmp_path / "yolo"
    prepare(raw / "image_labels.csv", raw / "images", None, None, out, seed=0)
    prepare(raw / "image_labels.csv", raw / "images", None, None, out, seed=1)
    stems = [p.stem for s in ("train", "val", "test") for p in (out / "labels" / s).glob("*.txt")]
    assert len(stems) == len(set(stems)) == len(STILLS)
