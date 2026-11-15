"""Unit tests for the head-impact prototype: quaternion and pose math against synthetic
poses, smoother, triggers / scoring, events, tracker, calibration solvers, end to end."""

import json
import sqlite3

import numpy as np
import pytest
from headimpact import quat, synth
from headimpact.config import TAG_CORNERS_UNIT, Thresholds
from headimpact.events import Clock, CrossCameraMerger, Deduper, EventSink, Publisher, event_id
from headimpact.impact import Candidate, proximity, score
from headimpact.pose import PoseSolver
from headimpact.smoother import FixedLagSmoother, omega_from_samples, smooth_batch
from headimpact.tags import TagDetector
from headimpact.tracker import ByteTracker

RNG = np.random.default_rng(0)


def rand_q(n=None):
    v = RNG.normal(size=(4,) if n is None else (n, 4))
    return quat.normalize(v)


# --- quaternions ----------------------------------------------------------------------
def test_exp_log_roundtrip():
    for _ in range(50):
        v = RNG.normal(size=3)
        phi = v / np.linalg.norm(v) * RNG.uniform(0, 3.1)  # log is the shortest rotation
        assert np.allclose(quat.log(quat.exp(phi)), phi, atol=1e-9)
    assert np.allclose(quat.log(quat.identity()), 0)
    assert np.allclose(quat.exp(np.zeros(3)), quat.identity())


def test_matrix_roundtrip_and_hamilton_product():
    a, b = rand_q(), rand_q()
    assert np.allclose(quat.to_matrix(quat.mul(a, b)), quat.to_matrix(a) @ quat.to_matrix(b))
    q = quat.from_matrix(quat.to_matrix(a))
    assert quat.angle_between(q, a) < 1e-7
    # Hamilton: i*j = k
    i, j = np.array([0, 1, 0, 0.0]), np.array([0, 0, 1, 0.0])
    assert np.allclose(quat.mul(i, j), [0, 0, 0, 1])


def test_check_rejects_non_unit():
    with pytest.raises(ValueError):
        quat.check(np.array([1.0, 0.1, 0, 0]))
    with pytest.raises(ValueError):
        quat.check(np.array([np.nan, 0, 0, 0]))


def test_angular_velocity_formula_body_frame():
    w = np.array([3.0, -1.0, 2.0])
    t = np.arange(10) / 120
    q0 = rand_q()
    q = np.array([quat.mul(q0, quat.exp(w * ti)) for ti in t])
    assert np.allclose(quat.angular_velocity(q, t), w, atol=1e-9)


def test_one_degree_pose_error_is_2_rad_s_at_120fps():
    # spec: 1 deg between two frames at 120 fps ~ 2.1 rad/s of fake angular velocity
    dq = quat.exp(np.array([np.radians(1), 0, 0]))
    w = quat.angular_velocity(np.array([quat.identity(), dq]), np.array([0, 1 / 120]))
    assert abs(np.linalg.norm(w) - 2.094) < 0.01


# --- AprilTag + pose ------------------------------------------------------------------
@pytest.fixture(scope="module")
def scene():
    return synth.scenario("static")


def render(scene, q, p):
    img, boxes = synth.Renderer(scene).render_state([(q, p)], 0.0)
    g = np.clip(img + RNG.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
    return g, boxes[0][1]


def test_corner_order_matches_detector():
    tex = synth.tag_texture(5, 10)
    img = np.full((200, 200), 255, np.uint8)
    img[50:150, 50:150] = tex
    d = TagDetector(upsample_below_px=0, subpix_win=0).detect(img)[0]
    # TR, TL, BL, BR of the upright tag; black square spans 60..140
    exp = np.array([[140, 60], [60, 60], [60, 140], [140, 140]])
    assert np.abs(d.corners - exp).max() < 1.0
    assert np.allclose(TAG_CORNERS_UNIT[0], [0.5, 0.5])


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.4, 0.2, -0.3), (-0.5, 0.1, 0.4)])
def test_pose_static_orientation_under_3_deg(scene, angles):
    q, p = synth.facing_camera(*angles), np.array([0.1, -0.05, 2.0])
    g, box = render(scene, q, p)
    dets = TagDetector().detect(g, box)
    r = PoseSolver(scene.cam, scene.tagmap).solve(0, 1, dets)
    assert r.valid and r.helmet_id == 7
    # single frames: error consistent with the pose's own covariance (3 sigma)
    sig = np.sqrt(np.linalg.eigvalsh(r.cov_rot).max())
    assert quat.angle_between(r.q, q) < 3 * sig + np.radians(0.5)
    assert np.linalg.norm(r.t_cam - p) < 0.05


def test_static_orientation_median_under_3_deg(scene):
    # spec gate: <= 3 deg median static orientation error
    rng = np.random.default_rng(7)
    solver, det = PoseSolver(scene.cam, scene.tagmap), TagDetector()
    errs = []
    for _ in range(15):
        q = synth.facing_camera(*rng.uniform(-0.5, 0.5, 3))
        g, box = render(scene, q, np.array([0.0, 0.0, 2.0]))
        r = solver.solve(0, 1, det.detect(g, box))
        if r.valid:
            errs.append(np.degrees(quat.angle_between(r.q, q)))
    assert len(errs) >= 12 and np.median(errs) < 3.0


def test_single_tag_ippe_picks_candidate_near_previous(scene):
    q, p = synth.facing_camera(0.2, 0.1, 0.0), np.array([0.0, 0.0, 2.0])
    g, box = render(scene, q, p)
    dets = [d for d in TagDetector().detect(g, box) if d.tag_id == 28]
    solver = PoseSolver(scene.cam, scene.tagmap)
    prev = solver.solve(0, 1, TagDetector().detect(g, box))
    r = solver.solve(int(1e9 / 120), 1, dets, prev)
    assert r.valid and r.n_tags == 1
    assert np.degrees(quat.angle_between(r.q, q)) < 5.0


def test_quality_gates(scene):
    q, p = synth.facing_camera(), np.array([0.0, 0.0, 2.0])
    g, box = render(scene, q, p)
    dets = TagDetector().detect(g, box)
    solver = PoseSolver(scene.cam, scene.tagmap, max_reproj_px=2.0, max_omega_rad_s=50)
    good = solver.solve(0, 1, dets)
    # an implied 90 deg turn in one frame is impossible -> unknown, never a guess
    prev = type(good)(**{**good.__dict__, "q": quat.mul(good.q, quat.exp(np.array([1.57, 0, 0])))})
    r = solver.solve(int(1e9 / 120), 1, dets, prev)
    assert not r.valid and r.reason == "jump"
    for d in dets:
        d.corners = d.corners + RNG.normal(0, 6, d.corners.shape)
    r = solver.solve(0, 1, dets)
    assert not r.valid and r.reason == "reproj"
    assert solver.solve(0, 1, []).reason == "no_tags"


# --- smoother -------------------------------------------------------------------------
def _noisy_track(sig_deg=0.7, d_omega=30.0):
    sc = synth.scenario("impact", d_omega=d_omega)
    t, q, _, _, _ = sc.helmets[0].simulate(sc.duration)
    idx = np.arange(0, len(t), 4000 // 120)
    sig = np.radians(sig_deg)
    rng = np.random.default_rng(1)
    qm = [quat.normalize(quat.mul(x, quat.exp(rng.normal(0, sig, 3)))) for x in q[idx]]
    return t[idx], q[idx], qm, [np.eye(3) * sig**2] * len(idx)


def test_smoother_omega_within_15_percent_of_peak():
    tf, qt, qm, R = _noisy_track()
    sm = smooth_batch(tf, qm, R, accel_psd=1e3)
    _, w = omega_from_samples(sm)
    wt = quat.angular_velocity(qt, tf)
    peak = np.linalg.norm(wt, axis=1).max()
    err = np.linalg.norm(w - wt, axis=1) / peak
    assert np.median(err) < 0.15
    raw = quat.angular_velocity(np.array(qm), tf)
    assert np.median(np.linalg.norm(raw - wt, axis=1)) > 2 * np.median(np.linalg.norm(w - wt, axis=1))


def test_fixed_lag_matches_batch_and_flags_long_gaps():
    tf, _, qm, R = _noisy_track()
    qm = list(qm)
    for i in range(60, 70):  # 83 ms without a pose: longer than max_bridge
        qm[i] = None
        R[i] = None
    fl = FixedLagSmoother(lag_s=0.25, fps=120, accel_psd=1e3)
    out = []
    for ti, qi, Ri in zip(tf, qm, R, strict=True):
        out += fl.push(ti, qi, Ri)
    out += fl.flush()
    sm = smooth_batch(tf, qm, R, accel_psd=1e3)
    assert [s.t for s in out] == [s.t for s in sm]
    for a, b in zip(out, sm, strict=True):
        assert (a.q is None) == (b.q is None)
        if a.q is not None:
            assert quat.angle_between(a.q, b.q) < 1e-3
    assert all(out[i].q is None for i in range(61, 69))


# --- triggers, scoring, events --------------------------------------------------------
THR = Thresholds("thresholds@test", {
    "rotation": {"T_omega_rad_s": 12, "T_domega_rad_s": 8, "T_high_rad_s": 20},
    "classifier": {"T_positive": 0.5, "T_negative": 0.1},
    "dedup": {"per_track_s": 0.5, "cross_camera_s": 0.05},
})


def cand(**kw):
    d = dict(camera="cam0", track_id=1, helmet_id=7, t_open_ns=0, t_impact_ns=10**9,
             t_decided_ns=10**9 + 6 * 10**8, triggers=["rotation"], peak_omega=15.0,
             delta_omega=9.0, dv_widths_s=None, contact=False, lost_orientation=False,
             orientation_quality="2_tags", tag_ids=(28, 31))
    d.update(kw)
    return Candidate(**d)


def test_scoring_table():
    assert score(cand(peak_omega=25), THR) == "high"
    assert score(cand(), THR) == "medium"
    assert score(cand(contact=True, classifier_score=0.9), THR) == "high"
    assert score(cand(classifier_score=0.05), THR) == "low"  # downgraded
    assert score(cand(triggers=["lost_orientation"], lost_orientation=True, peak_omega=None,
                      classifier_score=0.0), THR) == "medium"  # never downgraded
    assert score(cand(triggers=["proximity"], peak_omega=None), THR) == "low"
    empty = Thresholds("v0", {"rotation": {"T_high_rad_s": None}})
    assert score(cand(peak_omega=99), empty) == "medium"  # unset threshold = trigger off


def test_unset_thresholds_listed():
    t = Thresholds.load()
    assert "rotation.T_omega_rad_s" in t.unset()


def test_proximity():
    boxes = {1: np.array([0, 0, 10, 10.0]), 2: np.array([11, 0, 21, 10.0]),
             3: np.array([100, 100, 110, 110.0])}
    p = proximity(boxes, 1.2)
    assert p[1] == 2 and p[2] == 1 and p[3] is None


def test_dedup_and_cross_camera_merge():
    d = Deduper(0.5)
    assert d.accept(cand())[0]
    assert not d.accept(cand(t_impact_ns=10**9 + 3 * 10**8))[0]
    assert d.accept(cand(t_impact_ns=10**9 + 6 * 10**8))[0]
    m = CrossCameraMerger(0.05, n_cameras=2)
    a = cand(level="medium")
    b = cand(camera="cam1", track_id=9, t_impact_ns=10**9 + 2 * 10**7, level="high",
             peak_omega=30.0, tag_ids=(29, 31), contact=True)
    assert m.push(a, a.t_decided_ns) == []
    out = m.push(b, a.t_decided_ns + 10**6)
    out += m.release(a.t_decided_ns + 10**8)
    assert len(out) == 1 and out[0].level == "high" and out[0].contact
    assert out[0].tag_ids == (28, 29, 31) and out[0].merged_cameras == ["cam0", "cam1"]


def test_event_record_matches_spec(tmp_path):
    clock = Clock(mono_ns=0, wall_ns=1_731_611_002_000_000_000)
    pub = Publisher(enabled=False)
    sink = EventSink(THR, clock, tmp_path / "e.sqlite", pub)
    recs = sink.handle([cand(peak_omega=25.0, t_impact_ns=481_000_000)], 10**9)
    assert len(recs) == 1
    p = recs[0].payload()
    assert p["event_id"] == "2024-11-14T19:03:22.481Z-07"
    for k in ("event_id", "t_impact_ns", "helmet_id", "track_id", "level", "peak_omega_rad_s",
              "delta_omega_rad_s", "orientation_quality", "contact", "classifier_score",
              "clip_path", "config_version"):
        assert k in p
    assert p["config_version"] == "thresholds@test"
    assert pub.sent[0][0] == "impact/alerts"
    assert event_id(clock, 481_000_000, None, 412).endswith("Z-t412")
    sink.close()
    row = sqlite3.connect(tmp_path / "e.sqlite").execute("SELECT level, status FROM events").fetchone()
    assert row == ("high", "alerted")


def test_medium_goes_to_review_without_push(tmp_path):
    pub = Publisher(enabled=False)
    sink = EventSink(THR, Clock(0, 0), tmp_path / "e.sqlite", pub)
    recs = sink.handle([cand()], 10**9)
    assert recs[0].status == "review" and pub.sent == []


# --- tracker --------------------------------------------------------------------------
def test_bytetrack_keeps_ids_and_predicts_between_detections():
    tr = ByteTracker(track_buffer_s=0.5)
    for k in range(20):
        t = k / 120
        if k % 2:  # detector every 2nd frame
            continue
        boxes = np.array([[100 + 2 * k, 100, 140 + 2 * k, 140], [400 - 2 * k, 100, 440 - 2 * k, 140]])
        act = tr.update(boxes, np.array([0.9, 0.8]), t)
    ids = sorted(a.track_id for a in act)
    assert ids == [1, 2]
    pred = dict(tr.predict(19 / 120))
    assert abs(pred[1][0] - (100 + 2 * 19)) < 3


# --- calibration ----------------------------------------------------------------------
def test_tag_map_solver_recovers_perturbed_tag():
    import calibration.tag_map_solver as tms

    sc = synth.scenario("static")
    true = synth.default_tagmap()
    nominal = synth.default_tagmap()
    R = quat.to_matrix(quat.exp(np.radians([0, 0, 4.0])))
    c = true.corners[31]
    true.corners[31] = (c - c.mean(0)) @ R.T + c.mean(0) + np.array([0.008, -0.004, 0.0])
    sc.tagmap = true
    rend = synth.Renderer(sc)
    det = TagDetector()
    obs = []
    rng = np.random.default_rng(3)
    for _ in range(25):
        q = synth.facing_camera(*rng.uniform(-0.6, 0.6, 3))
        img, b = rend.render_state([(q, np.array([0, 0, 1.2]))], 0)
        g = np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
        obs.append({d.tag_id: d.corners for d in det.detect(g)})
    new, rms = tms.solve(obs, sc.cam, nominal, nominal.tags_of[7], verbose=False)
    # The helmet frame is a convention (fixed by aligning to nominal), so compare shapes:
    # residual after the best rigid alignment onto the true map.
    ids = [28, 31]  # the tags these views see (29/30 stay at their nominal prior)

    def resid(m):
        src = np.concatenate([m[t] for t in ids])
        dst = np.concatenate([true.corners[t] for t in ids])
        R, tr = tms.kabsch(src, dst)
        return np.abs(src @ R.T + tr - dst).max()
    assert rms < 1.0
    assert resid(new) < 0.001 < resid(nominal.corners)


def test_imu_clock_fit():
    import tools.sync_imu as si

    a_true, b_true = 1 + 40e-6, 123_456_789
    flashes = [5_000_000_000, 65_000_000_000]
    taps = [round(a_true * f + b_true) for f in flashes]
    a, b, res = si.fit_clock(flashes, taps)
    assert abs(a - a_true) < 1e-9 and abs(b - b_true) < 10 and max(map(abs, res)) < 1e-3


# --- end to end -----------------------------------------------------------------------
def test_end_to_end_impact_session(tmp_path):
    from types import SimpleNamespace

    from headimpact import app
    from headimpact.config import REPO, dump_yaml, nominal_tag_map
    from headimpact.metrics import evaluate_session

    d = tmp_path / "s"
    synth.render_session(synth.scenario("impact", seed=3, d_omega=30.0, duration=1.3), d)
    dump_yaml(nominal_tag_map(range(24)), tmp_path / "tags.yaml")
    a = SimpleNamespace(pipeline=str(REPO / "configs/pipeline.yaml"),
                        camera_config=str(REPO / "configs/camera.yaml"),
                        tags=str(tmp_path / "tags.yaml"),
                        thresholds=str(REPO / "tests/sessions/thresholds_synthetic.yaml"),
                        detector="oracle", weights=None, stride=2, classifier=None,
                        no_clips=False, threaded=False, max_frames=None, mqtt=False)
    s = app.run_session(a, d, d / "outputs")
    ev = evaluate_session(d)
    assert ev["triggers"]["recall"] == 1.0 and ev["triggers"]["false_triggers"] == 0
    e = s["events"][0]
    assert e["level"] == "high" and e["latency_algo_s"] < 0.8
    assert e["clip_path"] and (d / "outputs/clips").exists()
    assert ev["per_helmet"]["7"]["omega"]["median_rel"] < 0.15
    assert json.loads((d / "outputs/run.json").read_text())["frames"] == 156
