#!/usr/bin/env python
"""Sideline client: show live alerts from MQTT, and work the review queue in the event log.

  tools/sideline.py listen --host jetson.local          print impact/alerts + impact/clips
  tools/sideline.py queue  --db data/events/events.sqlite      list events awaiting review
  tools/sideline.py label  --db ... EVENT_ID confirmed|dismissed --by "trainer" [--note ..]
This tool flags impacts for human review; it does not diagnose concussion.
"""
import argparse
import json
import sqlite3


def listen(a):
    import paho.mqtt.client as mqtt

    def on_msg(_c, _u, m):
        p = json.loads(m.payload)
        if m.topic.endswith("alerts"):
            print(f"ALERT [{p['level'].upper()}] helmet {p['helmet_id']} at {p.get('wall_time')}"
                  f"  peak omega {p['peak_omega_rad_s']} rad/s  contact={p['contact']}"
                  f"  ({p['event_id']})", flush=True)
        else:
            print(f"  clip ready for {p['event_id']}: {p['clip_path']}", flush=True)

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sideline")
    c.on_message = on_msg
    c.connect(a.host, a.port)
    c.subscribe([("impact/alerts", 1), ("impact/clips", 1)])
    c.loop_forever()


def queue(a):
    db = sqlite3.connect(a.db)
    q = ("SELECT event_id, level, helmet_id, peak_omega_rad_s, contact, clip_path, status "
         "FROM events WHERE review_label IS NULL AND level IN ('high','medium') "
         "ORDER BY t_impact_ns")
    for r in db.execute(q):
        print(" | ".join("" if v is None else str(v) for v in r))


def label(a):
    db = sqlite3.connect(a.db)
    n = db.execute("UPDATE events SET review_label=?, reviewed_by=?, review_note=? "
                   "WHERE event_id=?", (a.label, a.by, a.note, a.event_id)).rowcount
    db.commit()
    print("updated" if n else "no such event")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("listen")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p = sub.add_parser("queue")
    p.add_argument("--db", default="data/events/events.sqlite")
    p = sub.add_parser("label")
    p.add_argument("--db", default="data/events/events.sqlite")
    p.add_argument("event_id")
    p.add_argument("label", choices=["confirmed", "dismissed", "unsure"])
    p.add_argument("--by", required=True)
    p.add_argument("--note")
    a = ap.parse_args()
    {"listen": listen, "queue": queue, "label": label}[a.cmd](a)


if __name__ == "__main__":
    main()
