"""The four tests from the build plan, on synthetic data with known ground truth.

  Test 1 detection   : detection rate, delay, false alerts/day (noise-only days)
  Test 2 localization: confusion matrix of true vs predicted segment level; type accuracy
  Test 3 sensitivity : detection vs noise, sampling interval, dip size, ONTs per branch
  Test 4 baseline    : SenseNet vs independent per-ONT threshold alarms

Evaluation seeds start at 10_000 so they never overlap the seeds used while tuning.
Usage: python evaluate.py [--quick] [--trials N] [--no-sweeps]
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from config import Config
from pipeline import run
from sim import EVENT_KINDS, make_random_event

LEVELS = ["feeder", "branch", "drop"]
EVAL_SEED0 = 10_000
OUT = "results"


def score(out: dict) -> dict:
    """Compare SenseNet and baseline output with the ground truth of one run."""
    alerts, truth, base, cfg = out["alerts"], out["truth"], out["baseline"], out["cfg"]
    days = cfg.duration_h / 24
    if not truth:
        return {"false_alerts": len(alerts) / days, "base_false_alarms": base["n_alarms"] / days,
                "n_alerts": len(alerts), "base_alarms": base["n_alarms"]}
    tr = truth[0]
    slack = 3600
    hit = [a for a in alerts if set(a["onts"]) & set(tr["onts"])
           and a["t_last_s"] >= tr["t_start_s"] and a["t_start_s"] <= tr["t_end_s"] + slack]
    m = min(hit, key=lambda a: a["t_start_s"]) if hit else None
    b_hit = bool(set(base["onts_alarmed"]) & set(tr["onts"]))
    b_loc = (b_hit and tr["level"] == "drop" and base["first_ont"] in tr["onts"])
    return {
        "kind": tr["kind"], "true_level": tr["level"], "magnitude_db": tr["magnitude_db"],
        "detected": m is not None,
        "delay_min": (m["t_start_s"] - tr["t_start_s"]) / 60 if m else np.nan,
        "pred_level": m["level"] if m else "missed",
        "seg_correct": bool(m and m["segment"] == tr["segment"]),
        "type_correct": bool(m and m["type"] == tr["kind"]),
        "pred_type": m["type"] if m else "missed",
        "confidence": m["confidence"] if m else np.nan,
        "n_alerts": len(alerts), "extra_alerts": len(alerts) - len(hit),
        "base_detected": b_hit, "base_alarms": base["n_alarms"], "base_loc_correct": b_loc,
    }


def _mag_fix(overrides: dict) -> dict:
    return {k: v for k, v in overrides.items() if k != "_mag"}


def run_trials(jobs, label):
    out = []
    with Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(_trial_safe, jobs, chunksize=4)):
            out.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"\r  {label}: {i + 1}/{len(jobs)}", end="", flush=True)
    print()
    return pd.DataFrame(out)


def _trial_safe(args):
    kind, level, seed, overrides = args
    # Config has no _mag field: keep it only for event creation.
    cfg_over = _mag_fix(overrides)
    cfg = Config().with_(**cfg_over)
    rng = np.random.default_rng(seed)
    events = [] if kind == "noise" else [make_random_event(kind, cfg, rng, level, overrides.get("_mag"))]
    res = score(run(cfg, events, seed=seed + 1))
    res.update(overrides, seed=seed)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="10 trials per cell")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--no-sweeps", action="store_true")
    ap.add_argument("--hard", action="store_true",
                    help="harder setting: 0.15 dB noise and 0.3-1.0 dB events; writes to results_hard/")
    args = ap.parse_args()
    n = 10 if args.quick else args.trials
    global OUT
    base_over = {}
    if args.hard:
        OUT = "results_hard"
        base_over = {"noise_std_db": 0.15, "event_mag_min_db": 0.3, "event_mag_max_db": 1.0}
    os.makedirs(OUT, exist_ok=True)
    import plots

    # Test 1 + 2 + 4: every kind x level, plus noise-only days.
    jobs = [(k, l, EVAL_SEED0 + 1000 * ki + 100 * li + s, dict(base_over))
            for ki, k in enumerate(EVENT_KINDS) for li, l in enumerate(LEVELS) for s in range(n)]
    ev = run_trials(jobs, "events")
    noise = run_trials([("noise", None, EVAL_SEED0 + 90_000 + s, dict(base_over)) for s in range(n)], "noise-only days")
    ev.to_csv(f"{OUT}/results.csv", index=False)
    noise.to_csv(f"{OUT}/noise_only.csv", index=False)

    t1 = ev.groupby(["kind", "true_level"]).agg(
        detection_rate=("detected", "mean"), median_delay_min=("delay_min", "median"),
        segment_acc=("seg_correct", "mean"), type_acc=("type_correct", "mean"),
        base_detection=("base_detected", "mean")).round(3)
    t1.to_csv(f"{OUT}/test1_detection.csv")
    print("\nTest 1/2 - per kind and level\n", t1.to_string())
    summary = {
        "trials_per_cell": n,
        "detection_rate": ev.detected.mean(),
        "median_delay_min": ev.delay_min.median(),
        "segment_exact_acc_given_detected": ev[ev.detected].seg_correct.mean(),
        "level_acc_given_detected": (ev[ev.detected].pred_level == ev[ev.detected].true_level).mean(),
        "type_acc_given_detected": ev[ev.detected].type_correct.mean(),
        "false_alerts_per_day": noise.false_alerts.mean(),
        "base_false_alarms_per_day": noise.base_false_alarms.mean(),
        "sensenet_alerts_per_event": ev.n_alerts.mean(),
        "base_alarms_per_event": ev.base_alarms.mean(),
        "base_detection_rate": ev.base_detected.mean(),
        "base_loc_acc": ev.base_loc_correct.mean(),
    }
    cmp_ = pd.DataFrame({
        "metric": ["detection rate", "false alerts per day (noise-only)", "alerts raised per event",
                   "localization accuracy (exact segment)"],
        "SenseNet": [summary["detection_rate"], summary["false_alerts_per_day"],
                     summary["sensenet_alerts_per_event"], ev.seg_correct.mean()],
        "per-ONT threshold": [summary["base_detection_rate"], summary["base_false_alarms_per_day"],
                              summary["base_alarms_per_event"], summary["base_loc_acc"]],
    }).round(3)
    cmp_.to_csv(f"{OUT}/test4_baseline.csv", index=False)
    print("\nTest 4 - SenseNet vs per-ONT thresholds\n", cmp_.to_string(index=False))
    plots.confusion(ev, f"{OUT}/confusion_matrix.png")
    plots.type_confusion(ev, f"{OUT}/type_confusion.png")
    plots.compare(ev, f"{OUT}/compare.png")

    # Test 3: sensitivity sweeps (step_dip, random level), one parameter at a time.
    if not args.no_sweeps and not args.hard:
        ns = max(10, n // 3)
        sweeps = {
            "noise_std_db": [0.05, 0.1, 0.2, 0.4],
            "sample_interval_s": [1, 10, 60, 300],
            "_mag": [0.2, 0.3, 0.5, 1.0, 2.0, 4.0],
            "onts_per_branch": [4, 8, 16],
        }
        rows = []
        for p, vals in sweeps.items():
            for v in vals:
                over = {p: v}
                if p == "sample_interval_s" and v < 60:
                    over["duration_h"] = 12.0          # keep 1 s runs fast
                df = run_trials([("step_dip", None, EVAL_SEED0 + 50_000 + s, over) for s in range(ns)],
                                f"sweep {p}={v}")
                rows.append({"param": p.lstrip("_") if p != "_mag" else "dip_db", "value": v,
                             "detection_rate": df.detected.mean(),
                             "segment_acc": df.seg_correct.mean(),
                             "median_delay_min": df.delay_min.median()})
        # Smallest dip with >= 90% detection at each sampling interval.
        for si in [1, 10, 60, 300]:
            for mag in [0.2, 0.3, 0.5, 1.0, 2.0]:
                over = {"sample_interval_s": si, "_mag": mag}
                if si < 60:
                    over["duration_h"] = 12.0
                df = run_trials([("step_dip", None, EVAL_SEED0 + 60_000 + s, over) for s in range(ns)],
                                f"limit si={si}s dip={mag}dB")
                rows.append({"param": f"dip_db@{si}s", "value": mag, "detection_rate": df.detected.mean(),
                             "segment_acc": df.seg_correct.mean(), "median_delay_min": df.delay_min.median()})
        sw = pd.DataFrame(rows).round(3)
        sw.to_csv(f"{OUT}/test3_sensitivity.csv", index=False)
        print("\nTest 3 - sensitivity\n", sw.to_string(index=False))
        plots.sweeps(sw, OUT)
        lim = {}
        for si in [1, 10, 60, 300]:
            s = sw[(sw.param == f"dip_db@{si}s") & (sw.detection_rate >= 0.9)]
            lim[si] = float(s.value.min()) if len(s) else None
        summary["smallest_dip_90pct_by_interval_s"] = lim
        print("Smallest step dip detected >= 90% of the time, by sampling interval:", lim)

    pd.Series(summary).to_json(f"{OUT}/summary.json", indent=2)
    print("\nSummary:", pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
