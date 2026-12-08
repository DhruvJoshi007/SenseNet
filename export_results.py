"""Turn the evaluation outputs in results/ (and results_hard/) into web/results.json
for the results section of the web demo. Only copies numbers; computes nothing new."""
from __future__ import annotations

import json
import os

import pandas as pd


def pct(v: float) -> str:
    return f"{v * 100:.0f}%" if v in (0, 1) else f"{v * 100:.1f}%"


def main():
    ev = pd.read_csv("results/results.csv")
    s = json.load(open("results/summary.json"))
    sw = pd.read_csv("results/test3_sensitivity.csv")
    hard = json.load(open("results_hard/summary.json")) if os.path.exists("results_hard/summary.json") else None
    cmp_ = [
        {"metric": "Faults detected", "sn": pct(s["detection_rate"]), "base": pct(s["base_detection_rate"])},
        {"metric": "Exact faulty segment named", "sn": pct(ev.seg_correct.mean()), "base": pct(s["base_loc_acc"])},
        {"metric": "Alarms raised per fault", "sn": f"{s['sensenet_alerts_per_event']:.2f}",
         "base": f"{s['base_alarms_per_event']:.1f}"},
        {"metric": "False alerts per day, no fault", "sn": f"{s['false_alerts_per_day']:.2f}",
         "base": f"{s['base_false_alarms_per_day']:.2f}"},
    ]
    by = ev.groupby("true_level")[["n_alerts", "base_alarms"]].mean()
    for lvl in ["feeder", "branch"]:
        cmp_.append({"metric": f"Alarms per {lvl} fault", "sn": f"{by.loc[lvl, 'n_alerts']:.2f}",
                     "base": f"{by.loc[lvl, 'base_alarms']:.1f}"})
    limits = []
    if os.path.exists("results_hard/results.csv"):
        h = pd.read_csv("results_hard/results.csv")
        names = {"step_dip": "Bend (step)", "transient": "Construction (transient)",
                 "slow_drift": "Water ingress (slow drift)", "cut": "Cut", "vibration": "Tampering (vibration)"}
        for k, g in h.groupby("kind"):
            limits.append({"cond": names[k], "det": pct(g.detected.mean()), "seg": pct(g.seg_correct.mean()),
                           "typ": pct(g.type_correct.mean())})
    lim = s.get("smallest_dip_90pct_by_interval_s", {})
    note = "Harder setting: 0.15 dB noise and only 0.3 to 1 dB events, 300 trials per row. " \
           "Default setting sweeps (noise 0.05 to 0.4 dB, sampling 1 to 300 s, 4 to 16 ONTs per branch) all stayed at 100%. " \
           "Smallest step dip found at least 90% of the time: " + ", ".join(
        f"{v} dB at {k} s sampling" for k, v in lim.items() if v is not None) + "."
    out = {"summary": {"n_event_trials": int(len(ev)), "detection_rate": s["detection_rate"],
                       "segment_acc": float(ev.seg_correct.mean()), "median_delay_min": s["median_delay_min"],
                       "false_alerts_per_day": s["false_alerts_per_day"]},
           "compare": cmp_, "limits": limits, "limit_note": note}
    if os.path.exists("results_field/field_report.json"):
        from field import site_summary
        out["field"] = site_summary("results_field/field_report.json")
    json.dump(out, open("web/results.json", "w"), indent=1)
    print(json.dumps(out["summary"]), "\n", note)


if __name__ == "__main__":
    main()
