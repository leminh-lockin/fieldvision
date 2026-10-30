"""Monocular metric helmet position from apparent size.

A helmet is a rigid object of roughly known width D, so its pixel width w fixes the scale:

    Z = f * D / w                      (range along the optical axis)
    X = (u - cx) * Z / f = (u - cx) * D / w
    Y = (v - cy) * Z / f = (v - cy) * D / w

with camera axes X right, Y down, Z forward. f cancels in X and Y, so the uncalibrated
focal length (from an assumed horizontal FOV) only affects depth Z. Broadcast cameras
zoom, so the true FOV can be far from the 60 degree default; treat Z as approximate.

Camera X, Y are NOT the across-ray direction for an off-axis helmet: X = (u - cx) D / w
has a lever arm (u - cx) on the box width, and box width swings 20-30% within a few
frames as the head turns or is partly occluded. On a real clip that faked a 9 m/s
velocity change for a helmet moving smoothly at 1 px/frame. Motion ACROSS the viewing
ray is angular motion times range: du * Z / f = du * D / w, with no (u - cx) term. So
velocities are measured with `across_ray_positions`: pixel centres times one scale D / w
held fixed over the fit window. Width jitter then becomes a proportional scale error on
the velocity (a few percent) instead of a fake velocity.

Error model (sigma_px = detector jitter of box centre and width, in pixels):
    across the ray:  Z * sigma_px / f  =  D * sigma_px / w      -> centimetres
    along the ray:   Z * sigma_px / w  =  f * D * sigma_px / w^2 -> tens of centimetres
They differ by the factor f / w (~50 for a 20 px helmet with f ~ 1100 px), so they are
always reported separately. The across-ray component is the one to quote.

`smooth_widths` takes a per-track running median of w, used for range and for the
fixed scale: depth changes slowly compared with frame-to-frame box jitter.

Helmet width D: about 0.28 m; the visible box width varies with head yaw by roughly
+-15%, which is a systematic scale error on X, Y (and on delta-V) of the same size.
"""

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
