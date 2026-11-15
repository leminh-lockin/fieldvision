"""Event records, SQLite event log, MQTT publishing, de-duplication and two-camera merge.

Actions by level (spec 'Scoring'):
  high    -> immediate MQTT alert on impact/alerts; clip; path follows on impact/clips
  medium  -> review queue (SQLite status 'review'); clip; no push alert
  low     -> logged only
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .impact import Candidate, score

log = logging.getLogger(__name__)
LEVEL_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass
class EventRecord:
    event_id: str
    t_impact_ns: int
    helmet_id: int | None
    track_id: int
    level: str
    peak_omega_rad_s: float | None
    delta_omega_rad_s: float | None
    orientation_quality: str
    contact: bool
    classifier_score: float | None
    clip_path: str | None
    config_version: str
    # beyond the spec's minimum record: what fired, where, and how late
    camera: str = "cam0"
    cameras: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    tag_ids: list[int] = field(default_factory=list)
    dv_widths_s: float | None = None
    wall_time: str = ""
    latency_algo_s: float | None = None  # capture time of deciding frame - impact time
    latency_proc_s: float | None = None  # processing delay of the deciding frame
    status: str = "logged"  # alerted | review | logged

    def payload(self) -> dict:
        d = asdict(self)
        for k in ("peak_omega_rad_s", "delta_omega_rad_s", "classifier_score", "dv_widths_s"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 3)
        return d


class Clock:
    """CLOCK_MONOTONIC capture time -> wall clock, via one anchor per session."""

    def __init__(self, mono_ns: int, wall_ns: int):
        self.mono_ns, self.wall_ns = int(mono_ns), int(wall_ns)

    def wall(self, t_ns: int) -> datetime:
        return datetime.fromtimestamp((self.wall_ns + t_ns - self.mono_ns) / 1e9, tz=UTC)

    @classmethod
    def now(cls):
        return cls(time.monotonic_ns(), time.time_ns())


def event_id(clock: Clock, t_ns: int, helmet_id, track_id) -> str:
    w = clock.wall(t_ns)
    suffix = f"{helmet_id:02d}" if helmet_id is not None else f"t{track_id}"
    return w.strftime("%Y-%m-%dT%H:%M:%S.") + f"{w.microsecond // 1000:03d}Z-{suffix}"


def clip_name(clock: Clock, t_ns: int, helmet_id, track_id) -> str:
    w = clock.wall(t_ns)
    suffix = f"{helmet_id:02d}" if helmet_id is not None else f"t{track_id}"
    return w.strftime("%Y-%m-%dT%H-%M-%S") + f"-{suffix}.mp4"


class EventLog:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY, t_impact_ns INTEGER, helmet_id INTEGER, track_id INTEGER,
        level TEXT, peak_omega_rad_s REAL, delta_omega_rad_s REAL, orientation_quality TEXT,
        contact INTEGER, classifier_score REAL, clip_path TEXT, config_version TEXT,
        camera TEXT, status TEXT, payload TEXT, created_ns INTEGER,
        reviewed_by TEXT, review_label TEXT, review_note TEXT
    );
    CREATE INDEX IF NOT EXISTS events_t ON events(t_impact_ns);
    CREATE INDEX IF NOT EXISTS events_status ON events(status);
    """

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(self.SCHEMA)
        self.lock = threading.Lock()

    def write(self, e: EventRecord):
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO events (event_id, t_impact_ns, helmet_id, track_id, level,"
                " peak_omega_rad_s, delta_omega_rad_s, orientation_quality, contact,"
                " classifier_score, clip_path, config_version, camera, status, payload,"
                " created_ns) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (e.event_id, e.t_impact_ns, e.helmet_id, e.track_id, e.level,
                 e.peak_omega_rad_s, e.delta_omega_rad_s, e.orientation_quality, int(e.contact),
                 e.classifier_score, e.clip_path, e.config_version, e.camera, e.status,
                 json.dumps(e.payload()), time.time_ns()),
            )
            self.db.commit()

    def set_clip(self, event_id: str, clip_path: str):
        with self.lock:
            row = self.db.execute("SELECT payload FROM events WHERE event_id=?",
                                  (event_id,)).fetchone()
            if row:
                p = json.loads(row[0])
                p["clip_path"] = clip_path
                self.db.execute("UPDATE events SET clip_path=?, payload=? WHERE event_id=?",
                                (clip_path, json.dumps(p), event_id))
                self.db.commit()

    def all(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT payload FROM events ORDER BY t_impact_ns").fetchall()
        return [json.loads(r[0]) for r in rows]

    def close(self):
        self.db.close()


class Publisher:
    """MQTT via paho (QoS 1). Disabled or unreachable broker -> messages are only logged;
    the SQLite log is the record of truth either way."""

    def __init__(self, enabled=False, host="localhost", port=1883, topic_alerts="impact/alerts",
                 topic_clips="impact/clips", qos=1, **_ignored):
        self.topic_alerts, self.topic_clips, self.qos = topic_alerts, topic_clips, qos
        self.client = None
        self.sent: list[tuple[str, dict]] = []
        if enabled:
            try:
                import paho.mqtt.client as mqtt

                self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                          client_id="head-impact-jetson")
                self.client.connect_async(host, int(port), keepalive=30)
                self.client.loop_start()
            except Exception as ex:  # pragma: no cover - depends on a broker
                log.warning("MQTT disabled: %s", ex)
                self.client = None

    def publish(self, topic: str, payload: dict):
        self.sent.append((topic, payload))
        if self.client is not None:
            self.client.publish(topic, json.dumps(payload), qos=self.qos)

    def alert(self, e: EventRecord):
        self.publish(self.topic_alerts, e.payload())

    def clip(self, e: EventRecord, path: str):
        self.publish(self.topic_clips, {"event_id": e.event_id, "clip_path": path,
                                        "level": e.level, "helmet_id": e.helmet_id})

    def close(self):
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()


class Deduper:
    """One event per track (or helmet) per window; a later, higher-level candidate inside the
    window upgrades the kept one instead of creating a second event."""

    def __init__(self, window_s=0.5):
        self.win = int(window_s * 1e9)
        self.last: dict[tuple, Candidate] = {}

    def key(self, c: Candidate):
        return (c.camera, c.track_id)

    def accept(self, c: Candidate) -> tuple[bool, Candidate | None]:
        """(is_new, previous) - previous is set when c falls in an earlier event's window."""
        k = self.key(c)
        p = self.last.get(k)
        if p is not None and abs(c.t_impact_ns - p.t_impact_ns) < self.win:
            return False, p
        self.last[k] = c
        return True, None


def merge_candidates(a: Candidate, b: Candidate) -> Candidate:
    """Two cameras saw the same impact: keep the stronger evidence of each."""
    best = a if LEVEL_RANK[a.level or "low"] >= LEVEL_RANK[b.level or "low"] else b
    other = b if best is a else a
    qual_rank = {"unknown": 0, "1_tag": 1}

    def q(s):
        return qual_rank.get(s, int(s.split("_")[0]))

    def mx(x, y):
        return max((v for v in (x, y) if v is not None), default=None)

    best.peak_omega = mx(a.peak_omega, b.peak_omega)
    best.delta_omega = mx(a.delta_omega, b.delta_omega)
    best.contact = a.contact or b.contact
    best.triggers = sorted(set(a.triggers) | set(b.triggers))
    best.orientation_quality = max(a.orientation_quality, b.orientation_quality, key=q)
    best.tag_ids = tuple(sorted(set(a.tag_ids) | set(b.tag_ids)))
    best.classifier_score = mx(a.classifier_score, b.classifier_score)
    best.helmet_id = best.helmet_id if best.helmet_id is not None else other.helmet_id
    best.merged_cameras = sorted({a.camera, b.camera})
    return best


class CrossCameraMerger:
    """Hold each scored candidate `window_s` (50 ms of capture time), merging candidates from
    other cameras whose tag IDs (or helmet IDs) overlap and whose impact times are within
    the window. With one camera this is a pass-through."""

    def __init__(self, window_s=0.05, n_cameras=1):
        self.win = int(window_s * 1e9)
        self.n = n_cameras
        self.pending: list[Candidate] = []

    @staticmethod
    def same(a: Candidate, b: Candidate) -> bool:
        if a.camera == b.camera:
            return False
        if set(a.tag_ids) & set(b.tag_ids):
            return True
        return a.helmet_id is not None and a.helmet_id == b.helmet_id

    def push(self, c: Candidate, now_ns: int) -> list[Candidate]:
        if self.n <= 1:
            return [c]
        for i, p in enumerate(self.pending):
            if self.same(p, c) and abs(p.t_impact_ns - c.t_impact_ns) <= self.win:
                self.pending[i] = merge_candidates(p, c)
                return self.release(now_ns)
        self.pending.append(c)
        return self.release(now_ns)

    def release(self, now_ns: int, force=False) -> list[Candidate]:
        out = [p for p in self.pending if force or now_ns - p.t_decided_ns >= self.win]
        self.pending = [p for p in self.pending if p not in out]
        return out


class EventSink:
    """Candidate -> (classifier) -> score -> dedup -> merge -> record -> SQLite/MQTT/clip."""

    def __init__(self, thr, clock: Clock, log_path, publisher: Publisher, clips=None,
                 classifier=None, n_cameras=1, dedup_s=None, merge_s=None):
        self.thr, self.clock, self.pub, self.clips = thr, clock, publisher, clips
        self.classifier = classifier
        self.log = EventLog(log_path)
        self.dedup = Deduper(dedup_s if dedup_s is not None else thr.get("dedup.per_track_s", 0.5))
        self.merger = CrossCameraMerger(
            merge_s if merge_s is not None else thr.get("dedup.cross_camera_s", 0.05), n_cameras)
        self.records: dict[str, EventRecord] = {}
        self.by_key: dict[int, str] = {}

    def handle(self, cands: list[Candidate], now_ns: int, proc_delay_s: float | None = None):
        ready = []
        for c in cands:
            if self.classifier is not None and c.crops is not None:
                try:
                    c.classifier_score = float(self.classifier(c.crops))
                except Exception as ex:  # classifier is a second opinion only
                    log.warning("classifier failed: %s", ex)
            c.crops = None
            c.level = score(c, self.thr)
            ready += self.merger.push(c, now_ns)
        ready += self.merger.release(now_ns)
        return [r for r in (self._emit(c, proc_delay_s) for c in ready) if r is not None]

    def flush(self, now_ns):
        return [r for r in (self._emit(c, None) for c in self.merger.release(now_ns, True))
                if r is not None]

    def _emit(self, c: Candidate, proc_delay_s):
        is_new, prev = self.dedup.accept(c)
        if not is_new:
            eid = self.by_key.get(id(prev))
            rec = self.records.get(eid)
            if rec is None or LEVEL_RANK[c.level] <= LEVEL_RANK[rec.level]:
                return None
            # upgrade the existing event in place (same event_id)
            prev.level = c.level
            rec.level = c.level
            rec.peak_omega_rad_s = max(filter(None, [rec.peak_omega_rad_s, c.peak_omega]),
                                       default=None)
            rec.triggers = sorted(set(rec.triggers) | set(c.triggers))
            rec.status = {"high": "alerted", "medium": "review"}.get(c.level, "logged")
            self._dispatch(rec, upgraded=True)
            return rec
        rec = EventRecord(
            event_id=event_id(self.clock, c.t_impact_ns, c.helmet_id, c.track_id),
            t_impact_ns=int(c.t_impact_ns), helmet_id=c.helmet_id, track_id=c.track_id,
            level=c.level, peak_omega_rad_s=c.peak_omega, delta_omega_rad_s=c.delta_omega,
            orientation_quality=c.orientation_quality, contact=bool(c.contact),
            classifier_score=c.classifier_score, clip_path=None,
            config_version=self.thr.version, camera=c.camera,
            cameras=getattr(c, "merged_cameras", [c.camera]), triggers=list(c.triggers),
            tag_ids=list(c.tag_ids), dv_widths_s=c.dv_widths_s,
            wall_time=self.clock.wall(c.t_impact_ns).isoformat(),
            latency_algo_s=(c.t_decided_ns - c.t_impact_ns) * 1e-9,
            latency_proc_s=proc_delay_s,
            status={"high": "alerted", "medium": "review"}.get(c.level, "logged"),
        )
        self.records[rec.event_id] = rec
        self.by_key[id(c)] = rec.event_id
        self._dispatch(rec)
        return rec

    def _dispatch(self, rec: EventRecord, upgraded=False):
        if rec.level in ("high", "medium") and self.clips is not None and rec.clip_path is None:
            rec.clip_path = self.clips.planned_path(
                clip_name(self.clock, rec.t_impact_ns, rec.helmet_id, rec.track_id))
            self.clips.request(rec.t_impact_ns, rec.clip_path,
                               on_done=lambda path, r=rec: self._clip_done(r, path))
        self.log.write(rec)
        if rec.level == "high":
            self.pub.alert(rec)

    def _clip_done(self, rec: EventRecord, path: str | None):
        if path is None:
            return
        self.log.set_clip(rec.event_id, path)
        self.pub.clip(rec, path)

    def close(self):
        self.log.close()
        self.pub.close()
