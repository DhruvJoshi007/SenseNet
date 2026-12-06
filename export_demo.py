"""Run a set of demo scenarios through the real SenseNet pipeline and save them as
web/data.json for the browser replay demo (web/index.html). Downsampled to 5 minutes."""
from __future__ import annotations

import json
import os

import numpy as np

from alerts import ACTION, severity
from config import Config
from pipeline import run
from sim import Event

H = 3600
SCENARIOS = [
    ("bend", "Bend on a splitter branch", "2 dB macro-bend on branch 1 at 10:00. Below the classic 3 dB alarm, so today nobody is told.",
     [Event("step_dip", "branch_1", 10 * H, 0, 2.0)]),
    ("feeder-cut", "Feeder cut", "Excavator cuts the feeder at 11:00. Every ONT on the port goes dark.",
     [Event("cut", "feeder", 11 * H, 0, 0)]),
    ("construction", "Construction near branch 2", "Road works press on the branch-2 duct for 30 minutes, then leave.",
     [Event("transient", "branch_2", 9.5 * H, 30 * 60, 2.5)]),
    ("water", "Water ingress at one drop", "Water seeps into the drop closure of ONT 13: loss builds to 2.5 dB over 6 hours.",
     [Event("slow_drift", "drop_13", 8 * H, 6 * H, 2.5)]),
    ("tamper", "Tampering on branch 3", "Someone handles the branch-3 cable for 40 minutes: power fluctuates, no lasting loss.",
     [Event("vibration", "branch_3", 12 * H, 40 * 60, 0.6)]),
    ("branch-cut", "Branch cut", "Branch 0 distribution fiber is cut at 14:00: 8 homes lose service.",
     [Event("cut", "branch_0", 14 * H, 0, 0)]),
    ("normal", "Normal day", "No fault. Only the daily temperature swing, which SenseNet must ignore.", []),
]
STEP = 5   # samples per point (5 min at 60 s sampling)


def block(a: np.ndarray, how: str) -> np.ndarray:
    T = a.shape[0] // STEP * STEP
    b = a[:T].reshape(T // STEP, STEP, *a.shape[1:])
    if how == "mean":
        return b.mean(axis=1)
    if how == "any":
        return b.any(axis=1)
    idx = np.abs(b).argmax(axis=1)                       # signed value with the largest |z|
    return np.take_along_axis(b, idx[:, None, :], axis=1)[:, 0, :]


def export(path="web/data.json"):
    cfg = Config(seed=3)
    out_all = {"n_branches": cfg.n_branches, "onts_per_branch": cfg.onts_per_branch,
               "step_min": STEP * cfg.sample_interval_s / 60, "warmup_h": cfg.warmup_h,
               "threshold_db": cfg.baseline_drop_db, "scenarios": []}
    clf = None
    if os.path.exists("models/event_clf.joblib"):
        import joblib
        from ml import features as ml_features
        clf = joblib.load("models/event_clf.joblib")["model"]

    def ml_out(a, det):
        if clf is None:
            return None
        from ml import FEATURES
        f = ml_features(a, det, cfg); p = clf.predict_proba([f])[0]
        return {"type": str(clf.classes_[p.argmax()]), "probs": {str(c): round(float(v), 3) for c, v in zip(clf.classes_, p)},
                "features": {n: round(float(v), 3) for n, v in zip(FEATURES, f)}}

    for sid, name, desc, events in SCENARIOS:
        o = run(cfg, events)
        rx = block(o["rx"], "mean")
        zz = np.where(o["det"]["los"], -15.0, o["det"]["z"])          # show LOS as maximum loss
        z = np.clip(block(zz, "maxabs"), -15, 15)
        flags = block(o["det"]["flags"], "any")
        al = o["baseline"]["alarm"]
        onsets = (al & ~np.vstack([np.zeros((1, al.shape[1]), bool), al[:-1]]))
        base_times = sorted(float(o["time_s"][t] / H) for t, i in zip(*np.where(onsets)))
        out_all["scenarios"].append({
            "id": sid, "name": name, "desc": desc,
            "truth": [{"kind": t["kind"], "segment": t["segment"], "t_start_h": t["t_start_s"] / H,
                       "t_end_h": t["t_end_s"] / H, "magnitude_db": t["magnitude_db"]} for t in o["truth"]],
            "alerts": [{"id": a["alert_id"], "segment": a["segment"], "level": a["level"], "type": a["type"],
                        "label": a["label"], "confidence": a["confidence"], "t_start_h": a["t_start_s"] / H,
                        "t_last_h": a["t_last_s"] / H, "onts": a["onts"], "n_flagged": len(a["flagged_onts"]),
                        "severity": severity(a), "action": ACTION[a["type"]].format(seg=a["segment"]),
                        "ml": ml_out(a, o["det"])}
                       for a in o["alerts"]],
            "baseline_alarm_times_h": [round(x, 3) for x in base_times],
            "rx": [[round(float(v), 2) for v in row] for row in rx.T],        # per ONT
            "z": [[int(round(float(v))) for v in row] for row in z.T],
            "flags": ["".join("1" if f else "0" for f in row) for row in flags.T],
            "classic": ["".join("1" if f else "0" for f in row) for row in block(al, "any").T],
        })
        print(f"{sid:13s} alerts={[(a['segment'], a['type'], a['confidence']) for a in o['alerts']]}"
              f" classic alarms={o['baseline']['n_alarms']}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out_all, f, separators=(",", ":"))
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    export()
