"""Synthetic recorded sessions: rendered tagged helmets with known motion, plus an IMU log.

Used by the unit / replay tests and as a stand-in for Phase 1 bench data until the real
bench exists. It renders what the pose code needs to be tested against: perspective tags on
a helmet-sized body at a working distance, sensor noise, short-exposure motion blur, tag
occlusion, two helmets in contact, an LED sync flash, and a 1 kHz gyro on its own clock.

Nothing here is used at runtime.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import quat
from .config import CameraModel, TagMap, nominal_tag_map

TAG_TEXTURE_CELLS = 10  # 36h11: 8x8 black-bordered code + 1 white cell on each side


def tag_texture(tag_id: int, px_per_cell: int = 12) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    m = cv2.aruco.generateImageMarker(d, tag_id, 8 * px_per_cell)
    out = np.full((10 * px_per_cell, 10 * px_per_cell), 255, np.uint8)
    out[px_per_cell:-px_per_cell, px_per_cell:-px_per_cell] = m
    return out


@dataclass
class Impact:
    t: float  # s, contact time
    d_omega: np.ndarray  # body-frame change in angular velocity, rad/s
    d_vel: np.ndarray  # change in linear velocity (camera frame), m/s
    duration: float = 0.012  # s, half-sine pulse length
    contact_with: int | None = None  # other helmet index (contact scenarios)


@dataclass
class HelmetMotion:
    helmet_id: int
    p0: np.ndarray  # camera-frame position at t=0, m
    q0: np.ndarray  # helmet -> camera
    v0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    impacts: list[Impact] = field(default_factory=list)
    # extra smooth body-frame angular velocity: f(t) -> (3,) rad/s
    w_fn: object = None
    damping: float = 0.0  # 1/s, angular velocity decay after impacts (neck)

    def simulate(self, T: float, rate: float = 4000.0):
        """Integrate at `rate` Hz. Returns t, q (N,4), p (N,3), w_body (N,3), a_cam (N,3)."""
        n = int(round(T * rate)) + 1
        t = np.arange(n) / rate
        dt = 1.0 / rate
        q = np.zeros((n, 4))
        p = np.zeros((n, 3))
        w = np.zeros((n, 3))
        a = np.zeros((n, 3))
        qk, pk, vk, wk = quat.normalize(self.q0), self.p0.astype(float), self.v0.astype(float), \
            self.w0.astype(float)
        for i in range(n):
            ti = t[i]
            alpha = np.zeros(3)
            acc = np.zeros(3)
            for im in self.impacts:
                if im.t <= ti < im.t + im.duration:
                    # half-sine pulse whose integral over `duration` is 1
                    g = np.pi / (2 * im.duration) * np.sin(np.pi * (ti - im.t) / im.duration)
                    alpha += im.d_omega * g
                    acc += im.d_vel * g
            w_extra = self.w_fn(ti) if self.w_fn is not None else 0.0
            q[i], p[i], w[i], a[i] = qk, pk, wk + w_extra, acc
            wk = wk + alpha * dt - self.damping * wk * dt
            vk = vk + acc * dt
            pk = pk + vk * dt
            qk = quat.normalize(quat.mul(qk, quat.exp((w[i]) * dt)))
        return t, q, p, w, a


@dataclass
class Scene:
    cam: CameraModel
    tagmap: TagMap
    helmets: list[HelmetMotion]
    duration: float = 2.0
    exposure_s: float = 0.0008
    blur_subsamples: int = 3
    noise_sigma: float = 2.0
    helmet_radius: float = 0.13
    occluders: list[dict] = field(default_factory=list)  # {t0, t1, helmet, frac}
    led_flash_t: list[float] = field(default_factory=list)  # s
    led_xy: tuple[int, int] = (30, 30)
    seed: int = 0


def project(cam: CameraModel, P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    uv = (cam.K @ P.T).T
    return uv[:, :2] / uv[:, 2:3]


class Renderer:
    def __init__(self, scene: Scene):
        self.s = scene
        self.tex = {}
        self.rng = np.random.default_rng(scene.seed)
        h, w = scene.cam.height, scene.cam.width
        yy, xx = np.mgrid[0:h, 0:w]
        self.bg = (90 + 25 * np.sin(xx / 97.0) * np.cos(yy / 61.0)).astype(np.float32)

    def _texture(self, tid):
        if tid not in self.tex:
            self.tex[tid] = tag_texture(tid).astype(np.float32)
        return self.tex[tid]

    def render_state(self, states, t) -> tuple[np.ndarray, list]:
        """states: list of (q, p) per helmet at one instant. Returns float image, boxes."""
        s = self.s
        img = self.bg.copy()
        boxes = []
        order = np.argsort([-st[1][2] for st in states])  # far first
        for hi in order:
            q, p = states[hi]
            hm = s.helmets[hi]
            R = quat.to_matrix(q)
            c = project(s.cam, p)[0]
            f = s.cam.K[0, 0]
            r_px = f * s.helmet_radius / p[2]
            cv2.circle(img, (int(round(c[0] * 4)), int(round(c[1] * 4))), int(round(r_px * 4)),
                       150.0, -1, lineType=cv2.LINE_AA, shift=2)
            boxes.append((hm.helmet_id, np.array([c[0] - r_px, c[1] - r_px, c[0] + r_px,
                                                  c[1] + r_px])))
            for tid in s.tagmap.tags_of.get(hm.helmet_id, []):
                corners_h = s.tagmap.corners[tid]
                ctr = corners_h.mean(0)
                n_h = np.cross(corners_h[0] - corners_h[1], corners_h[0] - corners_h[3])
                n_h /= np.linalg.norm(n_h)
                pc = R @ ctr + p
                if (R @ n_h) @ (-pc / np.linalg.norm(pc)) < 0.17:  # facing away / grazing
                    continue
                # white-border square: 10/8 of the black square, same centre
                outer = ctr + (corners_h - ctr) * (TAG_TEXTURE_CELLS / 8)
                uv = project(s.cam, (R @ outer.T).T + p).astype(np.float32)
                T = self._texture(tid)
                n = T.shape[0] - 1
                src = np.float32([[n, 0], [0, 0], [0, n], [n, n]])  # TR, TL, BL, BR
                Hm = cv2.getPerspectiveTransform(src, uv)
                x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - 1, 0)
                x1 = min(int(np.ceil(uv[:, 0].max())) + 2, s.cam.width)
                y1 = min(int(np.ceil(uv[:, 1].max())) + 2, s.cam.height)
                if x1 <= x0 or y1 <= y0:
                    continue
                Hs = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ Hm
                warped = cv2.warpPerspective(T, Hs, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
                mask = cv2.warpPerspective(np.ones_like(T), Hs, (x1 - x0, y1 - y0),
                                           flags=cv2.INTER_LINEAR)
                roi = img[y0:y1, x0:x1]
                img[y0:y1, x0:x1] = roi * (1 - mask) + warped * mask
        for oc in s.occluders:
            if oc["t0"] <= t < oc["t1"]:
                _, b = boxes[[b[0] for b in boxes].index(s.helmets[oc["helmet"]].helmet_id)]
                x0, y0, x1, y1 = b
                w = (x1 - x0) * oc.get("frac", 1.0)
                cv2.rectangle(img, (int(x0 - 2), int(y0 - 2)), (int(x0 + w + 2), int(y1 + 2)),
                              40.0, -1)
        for ft in s.led_flash_t:
            if ft <= t < ft + 0.02:
                cv2.circle(img, s.led_xy, 10, 255.0, -1)
        return img, boxes


def render_session(scene: Scene, out_dir: Path | str, write_video: bool = True) -> dict:
    """Render `scene` to a session directory (same layout tools/record.py writes)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cam = scene.cam
    rate = 4000.0
    sims = [h.simulate(scene.duration, rate) for h in scene.helmets]
    n_frames = int(scene.duration * cam.fps)
    rend = Renderer(scene)
    t0_ns = 5_000_000_000  # CLOCK_MONOTONIC at the first frame (arbitrary)
    wall0_ns = 1_731_611_000_000_000_000
    frames_csv = []
    truth = {"frames": [], "helmets": [], "impacts": []}
    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(out / "cam0.mkv"), cv2.VideoWriter_fourcc(*"FFV1"),
                                 cam.fps, (cam.width, cam.height), isColor=False)
    sub = max(1, scene.blur_subsamples if scene.exposure_s > 0 else 1)
    for k in range(n_frames):
        t = k / cam.fps
        acc = np.zeros((cam.height, cam.width), np.float32)
        for j in range(sub):
            ts = t + (scene.exposure_s * ((j + 0.5) / sub - 0.5) if sub > 1 else 0.0)
            i = int(np.clip(round(ts * rate), 0, len(sims[0][0]) - 1))
            img, boxes = rend.render_state([(sm[1][i], sm[2][i]) for sm in sims], ts)
            acc += img
        img = acc / sub + rend.rng.normal(0, scene.noise_sigma, acc.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if writer is not None:
            writer.write(img)
        t_ns = t0_ns + round(t * 1e9)
        frames_csv.append((k, t_ns))
        i = int(round(t * rate))
        truth["frames"].append({
            "frame": k, "t_ns": t_ns,
            "helmets": [{"helmet_id": h.helmet_id, "q": sm[1][i].tolist(),
                         "p": sm[2][i].tolist(), "box": b.tolist()}
                        for h, sm, (_, b) in zip(scene.helmets, sims, boxes, strict=True)],
        })
    if writer is not None:
        writer.release()
    with open(out / "cam0_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_capture_ns"])
        w.writerows(frames_csv)
    for h in scene.helmets:
        for im in h.impacts:
            truth["impacts"].append({
                "helmet_id": h.helmet_id, "t_ns": t0_ns + round(im.t * 1e9),
                "d_omega": np.asarray(im.d_omega).tolist(), "d_vel": np.asarray(im.d_vel).tolist(),
                "contact_with": None if im.contact_with is None
                else scene.helmets[im.contact_with].helmet_id,
            })
    # IMU: 1 kHz gyro (body frame) + accelerometer, on its OWN clock (offset + drift), with
    # taps (accelerometer spikes) at the LED flash times for clock alignment.
    imu_rate = 1000.0
    imu_offset_ns, imu_drift = 123_456_789, 40e-6
    for hi, (h, sm) in enumerate(zip(scene.helmets, sims, strict=True)):
        ti, _, _, w_b, a_c = sm
        idx = np.arange(0, len(ti), int(rate / imu_rate))
        rng = np.random.default_rng(scene.seed + 100 + hi)
        rows = []
        for i in idx:
            tv = ti[i]
            acc_b = quat.to_matrix(sm[1][i]).T @ a_c[i]
            for ft in scene.led_flash_t:
                if ft <= tv < ft + 0.003:
                    acc_b = acc_b + np.array([0, 0, 300.0])  # tap
            g = w_b[i] + rng.normal(0, 0.02, 3)
            imu_ns = round((t0_ns + tv * 1e9) * (1 + imu_drift)) + imu_offset_ns
            rows.append((imu_ns, *g.round(5), *(acc_b + rng.normal(0, 0.3, 3)).round(4)))
        with open(out / f"imu_helmet{h.helmet_id}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_imu_ns", "gx", "gy", "gz", "ax", "ay", "az"])
            w.writerows(rows)
        truth["helmets"].append({"helmet_id": h.helmet_id, "imu": f"imu_helmet{h.helmet_id}.csv"})
    truth["imu_clock"] = {"offset_ns": imu_offset_ns, "drift": imu_drift}
    meta = {
        "session_id": out.name,
        "synthetic": True,
        "cameras": {"cam0": {"video": "cam0.mkv", "frames": "cam0_frames.csv",
                             "camera": cam.to_dict()}},
        "clock_anchor": {"mono_ns": t0_ns, "wall_ns": wall0_ns},
        "tag_map_version": scene.tagmap.version,
        "led_flash_t_ns": [t0_ns + round(x * 1e9) for x in scene.led_flash_t],
        "led_xy": list(scene.led_xy),
        "imu": {str(h.helmet_id): f"imu_helmet{h.helmet_id}.csv" for h in scene.helmets},
    }
    (out / "session.json").write_text(json.dumps(meta, indent=2))
    (out / "truth.json").write_text(json.dumps(truth))
    return meta


# ---------------------------------------------------------------------------------------
# Ready-made scenarios (bench tests from the validation plan + field-like cases)

def default_camera(f: float = 1400.0, width=1280, height=800, fps=120.0) -> CameraModel:
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    return CameraModel(K, np.zeros(5), width, height, fps, calibrated=True, rms_px=0.0,
                       name="cam0")


def default_tagmap(helmet_ids=range(0, 24), size=0.045) -> TagMap:
    import tempfile

    import yaml

    d = nominal_tag_map(helmet_ids, size=size)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(d, f)
    return TagMap.load(f.name)


def facing_camera(yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    """Helmet -> camera orientation: helmet's left side (+y, where tag 4h sits) faces the
    camera, rotated by intrinsic yaw/pitch/roll (rad, helmet frame z, y, x)."""
    # Columns are the helmet axes in camera coords: y (left) -> (0,0,-1) toward the camera,
    # z (up) -> (0,-1,0) image up, x = y cross z -> (-1,0,0) (faces image-left).
    R0 = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
    Rx = cv2.Rodrigues(np.array([roll, 0, 0.0]))[0]
    Ry = cv2.Rodrigues(np.array([0, pitch, 0.0]))[0]
    Rz = cv2.Rodrigues(np.array([0, 0, yaw]))[0]
    # Base pose: turned 0.7 rad and tipped 0.6 rad so a high camera sees the left AND top
    # tags (two tags, as on the real mount), then the requested offsets.
    base = cv2.Rodrigues(np.array([0, 0, 0.7]))[0] @ cv2.Rodrigues(np.array([-0.6, 0, 0.0]))[0]
    return quat.from_matrix(R0 @ base @ Rz @ Ry @ Rx)


def scenario(name: str, seed: int = 0, **kw) -> Scene:
    cam = kw.pop("cam", None) or default_camera(kw.pop("f", 1400.0))
    tm = kw.pop("tagmap", None) or default_tagmap()
    rng = np.random.default_rng(seed)
    z = kw.pop("distance", 2.0)
    if name == "static":
        yaw, pitch, roll = kw.pop("angles", (0.3, 0.1, -0.15))
        h = HelmetMotion(7, np.array([0.0, 0.0, z]), facing_camera(yaw, pitch, roll))
        return Scene(cam, tm, [h], duration=kw.pop("duration", 0.5), seed=seed, **kw)
    if name == "nods":  # hand-driven rotations at increasing speed
        amp = kw.pop("amp", 0.5)
        freq = kw.pop("freq", 2.0)

        def w_fn(t, amp=amp, freq=freq):
            return np.array([0.3, 1.0, 0.2]) * amp * 2 * np.pi * freq * np.cos(2 * np.pi * freq * t)

        h = HelmetMotion(7, np.array([0.0, 0.0, z]), facing_camera(0.2, 0.0, 0.0), w_fn=w_fn)
        return Scene(cam, tm, [h], duration=kw.pop("duration", 1.5), seed=seed, **kw)
    if name == "impact":  # pendulum / drop onto padding
        mag = kw.pop("d_omega", 25.0)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        t_imp = kw.pop("t_impact", 0.8)
        v0 = kw.pop("speed", 1.0)
        # Starts left of centre and reaches the image centre at the impact; the neck brings
        # rotation back down within ~50 ms (damping 30 /s).
        h = HelmetMotion(7, np.array([-v0 * t_imp, 0.0, z]), facing_camera(0.1, 0.05, 0.0),
                         v0=np.array([v0, 0.0, 0.0]),
                         impacts=[Impact(t_imp, axis * mag, np.array([-1.5 * v0, 0.3, 0.0]))],
                         damping=kw.pop("damping", 30.0))
        return Scene(cam, tm, [h], duration=kw.pop("duration", 1.6), seed=seed,
                     led_flash_t=kw.pop("led_flash_t", [0.05, 1.5]), **kw)
    if name == "collision":  # two helmets meet; optional occlusion of tags at contact
        t_imp = kw.pop("t_impact", 0.7)
        occlude = kw.pop("occlude", False)
        vx = 1.2
        a = HelmetMotion(7, np.array([-vx * t_imp - 0.13, 0.0, z]), facing_camera(0.2, 0, 0),
                         v0=np.array([vx, 0, 0]),
                         impacts=[Impact(t_imp, np.array([0, 0, 1.0]) * kw.pop("d_omega", 20.0),
                                         np.array([-2.0, 0, 0]), contact_with=1)], damping=30.0)
        b = HelmetMotion(9, np.array([vx * t_imp + 0.13, 0.0, z]), facing_camera(-0.3, 0, 0),
                         v0=np.array([-vx, 0, 0]),
                         impacts=[Impact(t_imp, np.array([0, 0, -12.0]),
                                         np.array([2.0, 0, 0]), contact_with=0)], damping=30.0)
        occ = [{"t0": t_imp - 0.06, "t1": t_imp + 0.12, "helmet": 0, "frac": 1.0},
               {"t0": t_imp - 0.06, "t1": t_imp + 0.12, "helmet": 1, "frac": 1.0}] if occlude else []
        return Scene(cam, tm, [a, b], duration=kw.pop("duration", 1.4), seed=seed,
                     occluders=occ, **kw)
    if name == "walk":  # no impact: false-trigger check
        def w_fn(t):
            return np.array([0.4 * np.sin(2 * np.pi * 1.1 * t), 0.8 * np.sin(2 * np.pi * 0.7 * t),
                             0.3 * np.cos(2 * np.pi * 1.6 * t)])

        h = HelmetMotion(7, np.array([-0.4, 0.0, z]), facing_camera(0.1, 0, 0),
                         v0=np.array([0.5, 0, 0]), w_fn=w_fn)
        return Scene(cam, tm, [h], duration=kw.pop("duration", 2.0), seed=seed, **kw)
    raise ValueError(f"unknown scenario {name}")
