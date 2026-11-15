"""Loading and validating the YAML configs in configs/.

camera.yaml        intrinsics (K, distortion) at the production resolution
helmet_tags.yaml   tag ID -> 4 corner points (m) in the helmet frame, grouped by helmet
thresholds.yaml    trigger / scoring thresholds; versioned; start EMPTY (null)
pipeline.yaml      runtime tunables (fps, queues, detector stride, AprilTag params, ...)

Thresholds and tunables live here and nowhere in code. Every event stores the
thresholds `version` it ran with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"

# Corner order of one detected tag, in the tag's own plane (u right, v up, normal toward the
# viewer, as printed and seen from the front). This is the order pupil-apriltags / the
# AprilTag 3 C library return them in for an upright tag: TR, TL, BL, BR.
# Verified by tests/test_tags.py::test_corner_order_matches_detector.
TAG_CORNERS_UNIT = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])


def _load(path: Path | str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    fps: float
    calibrated: bool
    rms_px: float | None = None
    name: str = "cam0"

    @classmethod
    def load(cls, path: Path | str = CONFIGS / "camera.yaml", name: str | None = None):
        d = _load(path)
        if "cameras" in d:  # multi-camera file
            cams = d["cameras"]
            name = name or next(iter(cams))
            d = cams[name]
        K = np.asarray(d["K"], float).reshape(3, 3)
        dist = np.asarray(d.get("dist", [0, 0, 0, 0, 0]), float).ravel()
        return cls(
            K=K,
            dist=dist,
            width=int(d["width"]),
            height=int(d["height"]),
            fps=float(d.get("fps", 120)),
            calibrated=bool(d.get("calibrated", False)),
            rms_px=d.get("rms_px"),
            name=name or d.get("name", "cam0"),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "calibrated": self.calibrated,
            "rms_px": self.rms_px,
            "K": self.K.round(6).tolist(),
            "dist": self.dist.round(8).tolist(),
        }

    def scaled(self, sx: float, sy: float | None = None) -> CameraModel:
        sy = sx if sy is None else sy
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return CameraModel(
            K, self.dist.copy(), round(self.width * sx), round(self.height * sy), self.fps,
            self.calibrated, self.rms_px, self.name,
        )


@dataclass
class TagMap:
    family: str
    tag_size_m: float
    version: str
    corners: dict[int, np.ndarray]  # tag id -> (4, 3) helmet-frame corners, m
    helmet_of: dict[int, int]  # tag id -> helmet id
    tags_of: dict[int, list[int]] = field(default_factory=dict)  # helmet id -> tag ids

    @classmethod
    def load(cls, path: Path | str = CONFIGS / "helmet_tags.yaml") -> TagMap:
        d = _load(path)
        corners, helmet_of, tags_of = {}, {}, {}
        for hid, h in (d.get("helmets") or {}).items():
            hid = int(hid)
            tags_of[hid] = []
            for tid, pts in h["tags"].items():
                tid = int(tid)
                if tid in helmet_of:
                    raise ValueError(f"tag {tid} assigned to helmets {helmet_of[tid]} and {hid}")
                c = np.asarray(pts, float)
                if c.shape != (4, 3):
                    raise ValueError(f"tag {tid}: expected 4x3 corners, got {c.shape}")
                corners[tid] = c
                helmet_of[tid] = hid
                tags_of[hid].append(tid)
        return cls(
            family=d.get("family", "tag36h11"),
            tag_size_m=float(d["tag_size_m"]),
            version=str(d.get("version", "unversioned")),
            corners=corners,
            helmet_of=helmet_of,
            tags_of=tags_of,
        )


# The four plates on a nominal helmet: name -> (centre direction, outward normal, "up").
# Helmet frame: origin at helmet centre, x forward, y left, z up (right-handed).
PLATES = {
    "left": ((0, 1, 0), (0, 0, 1)),
    "right": ((0, -1, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 0, 1)),
    "top": ((0, 0, 1), (1, 0, 0)),
}


def plate_corners(normal, up, radius: float, size: float) -> np.ndarray:
    """4 helmet-frame corners of a flat square tag tangent to a sphere of `radius`."""
    n = np.asarray(normal, float)
    v = np.asarray(up, float)
    u = np.cross(v, n)  # "right" when looking at the tag from outside
    c = n * radius
    return np.array([c + size * (a * u + b * v) for a, b in TAG_CORNERS_UNIT])


def nominal_tag_map(
    helmet_ids, radius: float = 0.125, size: float = 0.045, plates=("left", "right", "back", "top")
) -> dict:
    """Nominal helmet_tags.yaml content: helmet h gets tag IDs 4h .. 4h+3 (helmet 7 = 28-31)."""
    helmets = {}
    for h in helmet_ids:
        tags = {}
        for i, p in enumerate(plates):
            n, up = PLATES[p]
            tags[4 * h + i] = plate_corners(n, up, radius, size).round(5).tolist()
        helmets[int(h)] = {"plates": list(plates), "tags": tags}
    return {
        "version": "nominal@v1",
        "family": "tag36h11",
        "tag_size_m": size,
        "source": f"nominal geometry: flat plates tangent to a {radius} m sphere. "
        "REPLACE with CAD or calibration/tag_map_solver.py output before trusting angles.",
        "corner_order": "TR, TL, BL, BR of the printed tag seen from the front",
        "helmets": helmets,
    }


@dataclass
class Thresholds:
    version: str
    values: dict

    @classmethod
    def load(cls, path: Path | str = CONFIGS / "thresholds.yaml") -> Thresholds:
        d = _load(path)
        return cls(version=str(d.get("version", "unversioned")), values=d)

    def get(self, key: str, default=None):
        """Dotted lookup; a null (unset) threshold returns `default` (None = trigger off)."""
        cur = self.values
        for k in key.split("."):
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return default if cur is None else cur

    def unset(self) -> list[str]:
        out = []

        def walk(d, prefix=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    walk(v, f"{prefix}{k}.")
                elif v is None:
                    out.append(prefix + k)

        walk(self.values)
        return out


def load_pipeline(path: Path | str = CONFIGS / "pipeline.yaml") -> dict:
    return _load(path)


def dump_yaml(d: dict, path: Path | str, header: str = "") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        if header:
            f.write("".join(f"# {line}\n" for line in header.splitlines()))
        yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None)
