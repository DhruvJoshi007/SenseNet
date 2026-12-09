"""Write our result files into one Excel workbook (data_export/sensenet_results.xlsx).

The deck charts and the site charts are drawn from these sheets.
Usage: python export_excel.py   (run field.py, real_check.py and sim_twin.py first)
"""
import json
import os

import pandas as pd

NAMES = {"step_dip": "Bend (step loss)", "transient": "Transient", "slow_drift": "Slow drift",
         "cut": "Cut", "vibration": "Vibration"}


def main(out="data_export/sensenet_results.xlsx"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d = pd.read_csv("results_field/field_results.csv")
    ev = d[d.kind.isin(NAMES)]
    kt = ev.groupby("kind").agg(faults=("seed", "size"), sensenet_found=("v2_detected", "mean"),
                                home_alarm_found=("base_detected", "mean"), right_segment=("v2_seg_correct", "mean"),
                                sensenet_alerts_per_fault=("v2_alerts", "mean"),
                                home_alarms_per_fault=("base_alarms", "mean")).reset_index()
    kt.insert(0, "fault_type", kt.pop("kind").map(NAMES))
    lv = ev.groupby("level").agg(faults=("seed", "size"), right_segment=("v2_seg_correct", "mean"),
                                 sensenet_alerts_per_fault=("v2_alerts", "mean"),
                                 home_alarms_per_fault=("base_alarms", "mean")).reset_index()
    r = json.load(open("results_field/field_report.json"))
    v2, base = r["v2"], r["classic_3dB_alarm"]
    head = pd.DataFrame([
        ("Simulated fiber faults", r["fiber_faults"]),
        ("Found by SenseNet", v2["detected"]),
        ("Found by 3 dB per-home alarm", base["detected"]),
        ("Right segment named", v2["segment_exact"]),
        ("Median minutes to detect", v2["median_delay_min"]),
        ("SenseNet alerts per fault", v2["alerts_per_fault"]),
        ("Per-home alarms per fault", base["alarms_per_fault"]),
        ("False alerts per port per day", v2["false_alerts_per_day"]),
        ("  of which: home dark, no dying gasp", v2["false_alerts_per_day_home_dark"]),
        ("Slow drift under 1 dB found", v2["slow_drift_under_1dB_detected"]),
    ], columns=["metric", "value"])
    rr = json.load(open("results_real/real_report.json"))
    tw = json.load(open("results_real/twin_report.json"))
    ng, wg = tw["without_wobble_guard"]["soft"], tw["with_wobble_guard"]["soft"]
    real = pd.DataFrame([
        ("Real ARNO trace", ng["real"]["false_alarms_per_hour"], wg["real"]["false_alarms_per_hour"]),
        ("Sim twin, white noise only", ng["sim_white"]["false_alarms_per_hour"], wg["sim_white"]["false_alarms_per_hour"]),
        ("Sim twin + measured wobble", ng["sim_wobble"]["false_alarms_per_hour"], wg["sim_wobble"]["false_alarms_per_hour"]),
    ], columns=["soft_failure_data", "false_alarms_per_hour_before_guard", "false_alarms_per_hour_with_guard"])
    real_found = pd.DataFrame([("hard", rr["hard"]["labelled_failures"], rr["hard"]["detected"]),
                               ("soft", rr["soft"]["labelled_failures"], rr["soft"]["detected"])],
                              columns=["experiment", "labelled_failures", "found"])
    note = pd.DataFrame({"note": [
        "PON numbers are SIMULATED: field-like test (field.py), eval seeds 500000+, 100 runs per fault type and segment level.",
        "ARNO numbers are real optical-link telemetry (github.com/Network-And-Services/optical-failure-dataset). It is not a PON.",
        "Made by export_excel.py from results_field/ and results_real/."]})
    with pd.ExcelWriter(out) as w:
        note.to_excel(w, sheet_name="README", index=False)
        head.to_excel(w, sheet_name="headline", index=False)
        kt.to_excel(w, sheet_name="by_fault_type", index=False)
        lv.to_excel(w, sheet_name="by_segment_level", index=False)
        real.to_excel(w, sheet_name="real_false_alarms", index=False)
        real_found.to_excel(w, sheet_name="real_found", index=False)
        d.to_excel(w, sheet_name="field_trials_raw", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
