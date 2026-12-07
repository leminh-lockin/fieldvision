"""Monocular metric helmet position from apparent size."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

HELMET_WIDTH_M = 0.28
DEFAULT_HFOV_DEG = 60.0


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with focal length estimated from an assumed horizontal FOV."""

    width_px: int
    height_px: int
    hfov_deg: float = DEFAULT_HFOV_DEG

    @property
    def f(self) -> float:
        return (self.width_px / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def cx(self) -> float:
        return self.width_px / 2

    @property
    def cy(self) -> float:
        return self.height_px / 2

    def to_dict(self) -> dict:
        return {
            "width_px": self.width_px,
            "height_px": self.height_px,
            "hfov_deg": self.hfov_deg,
            "f_px": round(self.f, 2),
            "f_source": "assumed horizontal FOV (no calibration)",
        }


def positions(
    u: np.ndarray,
    v: np.ndarray,
    w_px: np.ndarray,
    cam: Camera,
    helmet_width_m: float = HELMET_WIDTH_M,
) -> np.ndarray:
    """(N, 3) camera-frame positions in metres from box centre (u, v) and width w_px."""
    u, v, w = (np.asarray(a, float) for a in (u, v, w_px))
    scale = helmet_width_m / w  # metres per pixel at the helmet's depth
    return np.stack([(u - cam.cx) * scale, (v - cam.cy) * scale, cam.f * scale], axis=-1)


def position_sigma(
    w_px: np.ndarray, cam: Camera, sigma_px: float, helmet_width_m: float = HELMET_WIDTH_M
) -> dict[str, np.ndarray]:
    """1-sigma position error across and along the viewing ray, in metres."""
    w = np.asarray(w_px, float)
    z = cam.f * helmet_width_m / w
    return {
        "across_m": z * sigma_px / cam.f,
        "along_m": z * sigma_px / w,
    }


def smooth_widths(frames: np.ndarray, w_px: np.ndarray, window: int = 9) -> np.ndarray:
    """Running median of box width along one track (frames sorted, gaps allowed)."""
    frames = np.asarray(frames)
    w = np.asarray(w_px, float)
    half = window // 2
    out = np.empty_like(w)
    for i, f in enumerate(frames):
        sel = np.abs(frames - f) <= half
        out[i] = np.median(w[sel])
    return out


def across_ray_positions(
    centres_px: np.ndarray,
    w_px: np.ndarray,
    t: np.ndarray,
    t_ref: float,
    half_window_s: float = 0.2,
    helmet_width_m: float = HELMET_WIDTH_M,
) -> np.ndarray:
    """(N, 2) across-ray positions in metres for velocity fitting around t_ref.

    Pixel centres times a single scale D / w_ref, w_ref = median box width within
    +-half_window_s of t_ref. Only differences of these positions are meaningful.
    """
    t = np.asarray(t, float)
    w = np.asarray(w_px, float)
    near = np.abs(t - t_ref) <= half_window_s
    w_ref = float(np.median(w[near] if near.any() else w))
    return np.asarray(centres_px, float) * (helmet_width_m / w_ref)
