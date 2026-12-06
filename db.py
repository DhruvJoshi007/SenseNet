"""SQLite store for SenseNet: PON inventory, raw ONT telemetry, per-ONT anomalies and alerts.

Schema mirrors what a controller deployment needs:
  olt_port(id, name)                         segment(id, port_id, name, type, parent_id)
  ont(id, port_id, serial, drop_segment_id, branch_segment_id)
  telemetry(ont_id, ts, rx_dbm)              -- one row per poll (OMCI/DDM Rx power)
  anomaly(ont_id, ts, z, flagged)            -- detector output, only flagged rows kept
  alert(id, port_id, segment_id, event_type, label, confidence, ts_start, ts_last,
        affected_count, severity, action, rule_type, model_type)
Usage: python db.py            -> builds sensenet.db from 7 demo scenarios on 7 simulated days
       python db.py --query    -> prints example queries
"""
from __future__ import annotations

import sqlite3, sys, warnings
from datetime import datetime, timedelta

import numpy as np

from alerts import ACTION, severity
from config import Config
from pipeline import run
from export_demo import SCENARIOS

warnings.filterwarnings("ignore", category=RuntimeWarning)
SCHEMA = """
CREATE TABLE olt_port(id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE segment(id INTEGER PRIMARY KEY, port_id INT REFERENCES olt_port, name TEXT, type TEXT CHECK(type IN('feeder','branch','drop')), parent_id INT REFERENCES segment);
CREATE TABLE ont(id INTEGER PRIMARY KEY, port_id INT REFERENCES olt_port, serial TEXT UNIQUE, drop_segment_id INT REFERENCES segment, branch_segment_id INT REFERENCES segment);
CREATE TABLE telemetry(ont_id INT REFERENCES ont, ts TEXT, rx_dbm REAL, PRIMARY KEY(ont_id, ts)) WITHOUT ROWID;
CREATE TABLE anomaly(ont_id INT REFERENCES ont, ts TEXT, z REAL, PRIMARY KEY(ont_id, ts)) WITHOUT ROWID;
CREATE TABLE alert(id INTEGER PRIMARY KEY, port_id INT REFERENCES olt_port, segment_id INT REFERENCES segment, event_type TEXT, label TEXT,
  confidence REAL, ts_start TEXT, ts_last TEXT, affected_count INT, severity TEXT, action TEXT, rule_type TEXT, model_type TEXT);
CREATE INDEX telemetry_ts ON telemetry(ts);
CREATE INDEX alert_port_ts ON alert(port_id, ts_start);
"""


def build(path="sensenet.db"):
    import os, joblib
    from ml import features
    if os.path.exists(path): os.remove(path)
    clf = joblib.load("models/event_clf.joblib")["model"] if os.path.exists("models/event_clf.joblib") else None
    con = sqlite3.connect(path); con.executescript(SCHEMA)
    cfg = Config(seed=3); day0 = datetime(2026, 12, 1)
    for p, (sid, name, desc, events) in enumerate(SCENARIOS):
        port = p + 1; con.execute("INSERT INTO olt_port VALUES(?,?)", (port, f"OLT-1/1/{port}"))
        out = run(cfg, events, seed=cfg.seed + p); topo = out["topo"]; seg_id = {}
        for n, sgm in topo.segments.items():
            cur = con.execute("INSERT INTO segment(port_id,name,type,parent_id) VALUES(?,?,?,?)",
                              (port, n, sgm["type"], seg_id.get(sgm["parent"])))
            seg_id[n] = cur.lastrowid
        ont_id = {}
        for j in range(cfg.n_onts):
            cur = con.execute("INSERT INTO ont(port_id,serial,drop_segment_id,branch_segment_id) VALUES(?,?,?,?)",
                              (port, f"ALCL{port:02d}{j:06X}", seg_id[f"drop_{j}"], seg_id[f"branch_{topo.branch_of_ont[j]}"]))
            ont_id[j] = cur.lastrowid
        day = day0 + timedelta(days=p); ts = [(day + timedelta(seconds=float(s))).isoformat() for s in out["time_s"]]
        rx, det = out["rx"], out["det"]
        con.executemany("INSERT INTO telemetry VALUES(?,?,?)", ((ont_id[j], ts[t], float(rx[t, j])) for t in range(len(ts)) for j in range(cfg.n_onts)))
        fl = np.argwhere(det["flags"])
        con.executemany("INSERT INTO anomaly VALUES(?,?,?)", ((ont_id[int(j)], ts[int(t)], float(det["z"][t, j])) for t, j in fl))
        for a in out["alerts"]:
            mt = clf.predict([features(a, det, cfg)])[0] if clf else None
            con.execute("INSERT INTO alert(port_id,segment_id,event_type,label,confidence,ts_start,ts_last,affected_count,severity,action,rule_type,model_type) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (port, seg_id[a["segment"]], mt or a["type"], a["label"], a["confidence"], ts[a["i_start"]], ts[a["i_last"]],
                         len(a["onts"]), severity(a), ACTION[a["type"]].format(seg=a["segment"]), a["type"], mt))
    con.commit(); return con


QUERIES = {
    "Alerts with segment and homes affected": "SELECT a.id, p.name, s.name, s.type, a.event_type, a.confidence, a.affected_count, a.ts_start FROM alert a JOIN segment s ON s.id=a.segment_id JOIN olt_port p ON p.id=a.port_id ORDER BY a.ts_start",
    "Rows stored per table": "SELECT 'telemetry', COUNT(*) FROM telemetry UNION ALL SELECT 'anomaly', COUNT(*) FROM anomaly UNION ALL SELECT 'ont', COUNT(*) FROM ont UNION ALL SELECT 'segment', COUNT(*) FROM segment",
    "Hourly mean Rx of ONTs under the alerted branch on the bend day": "SELECT substr(t.ts,12,2) hr, ROUND(AVG(t.rx_dbm),2) FROM telemetry t JOIN ont o ON o.id=t.ont_id JOIN segment s ON s.id=o.branch_segment_id WHERE o.port_id=1 AND s.name='branch_1' GROUP BY hr ORDER BY hr LIMIT 14",
}

if __name__ == "__main__":
    con = sqlite3.connect("sensenet.db") if "--query" in sys.argv else build()
    for k, q in QUERIES.items():
        print("\n--", k); [print(r) for r in con.execute(q).fetchall()]
