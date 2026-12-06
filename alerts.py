"""Northbound alert output: one JSON object per root-cause alert, for a controller
(e.g. an Altiplano-style access controller app) or ticketing system.

Schema (one object):
  alert_id str, severity "critical|major|minor|warning", segment str,
  segment_type "feeder|branch|drop", event_type str, event_label str,
  confidence float 0-1, t_start str (ISO, sim clock), t_last_seen str,
  affected_onts [int], affected_count int, recommended_action str,
  suppressed_ont_alarms int  (per-ONT anomalies folded into this one alert)
  threshold_alarms int       (alarms a classic per-ONT -X dB threshold raised; optional)
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

ACTION = {
    "cut": "Dispatch crew; run OTDR from OLT port to locate break on {seg}",
    "step_dip": "Schedule inspection of {seg} for macro-bend / damaged connector; OTDR trace",
    "transient": "Log disturbance on {seg}; check for civil works permits along route",
    "slow_drift": "Plan preventive maintenance on {seg}: check closures for water ingress, clean connectors",
    "vibration": "Possible tampering / nearby works on {seg}: notify security, review route; consider DAS spot-check",
}
SIM_EPOCH = datetime(2026, 12, 1, 0, 0, 0)


def severity(a: dict) -> str:
    n = len(a["onts"])
    if a["type"] == "cut":
        return "critical" if n > 1 else "major"
    if n >= 8:
        return "major"
    return "minor" if a["type"] in ("step_dip", "slow_drift") else "warning"


def to_dict(a: dict, n_baseline_alarms: int | None = None) -> dict:
    iso = lambda s: (SIM_EPOCH + timedelta(seconds=s)).isoformat()
    return {
        "alert_id": a["alert_id"], "severity": severity(a), "segment": a["segment"],
        "segment_type": a["level"], "event_type": a["type"], "event_label": a["label"],
        "confidence": a["confidence"], "t_start": iso(a["t_start_s"]), "t_last_seen": iso(a["t_last_s"]),
        "affected_onts": a["onts"], "affected_count": len(a["onts"]),
        "recommended_action": ACTION[a["type"]].format(seg=a["segment"]),
        "suppressed_ont_alarms": len(a["flagged_onts"]),
        **({"threshold_alarms": n_baseline_alarms} if n_baseline_alarms is not None else {}),
    }


def to_json(alerts: list[dict], n_baseline_alarms: int | None = None) -> str:
    per = n_baseline_alarms if len(alerts) == 1 else None
    return json.dumps([to_dict(a, per) for a in alerts], indent=2)
