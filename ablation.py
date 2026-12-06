"""Ablation: which parts of SenseNet matter? Re-runs step_dip and cut (all levels)
plus noise-only days with one component switched off at a time.

  A full SenseNet            D no topology logic (one alert per flagged ONT)
  B no common-mode removal   E CUSUM replaced by a plain |z| > 4 threshold
  C no baseline freezing
Usage: python ablation.py [--trials N]

Finding (100 trials per cell, results/ablation.csv): topology logic matters most.
Without it exact-segment localization falls from 98% to 33% and alerts per event rise
from 1.2 to 13.7. CUSUM is what catches slow drift (99.7% vs 65% with a plain z-score).
Common-mode removal is what keeps false alerts low (0.03 vs 0.93 per day).
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import EVAL_SEED0, LEVELS, run_trials

VARIANTS = {
    "A full": {},
    "B no common-mode": {"use_common_mode": False},
    "C no baseline freeze": {"use_baseline_freeze": False},
    "D no topology": {"use_topology": False},
    "E z-score not CUSUM": {"use_cusum": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    n = ap.parse_args().trials
    os.makedirs("results", exist_ok=True)
    rows = []
    for name, over in VARIANTS.items():
        jobs = [(k, l, EVAL_SEED0 + 1000 * ki + 100 * li + s, dict(over))
                for ki, k in enumerate(["step_dip", "cut", "slow_drift"]) for li, l in enumerate(LEVELS)
                for s in range(n)]
        ev = run_trials(jobs, name)
        noise = run_trials([("noise", None, EVAL_SEED0 + 90_000 + s, dict(over)) for s in range(n)],
                           name + " noise")
        rows.append({"variant": name, "detection_rate": ev.detected.mean(),
                     "false_alerts_per_day": noise.false_alerts.mean(),
                     "localization_acc": ev.seg_correct.mean(),
                     "alerts_per_event": ev.n_alerts.mean(),
                     "slow_drift_detection": ev[ev.kind == "slow_drift"].detected.mean()})
    df = pd.DataFrame(rows).round(3)
    df.to_csv("results/ablation.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    cols = ["detection_rate", "localization_acc", "false_alerts_per_day", "alerts_per_event"]
    titles = ["detection rate", "exact-segment localization", "false alerts / day", "alerts per event"]
    colors = ["#1f5fbf"] + ["#9aa3ad"] * 4
    for ax, c, t in zip(axes, cols, titles):
        ax.bar(range(len(df)), df[c], color=colors)
        ax.set_xticks(range(len(df)), [v.split(" ")[0] for v in df.variant])
        ax.set_title(t)
        for i, v in enumerate(df[c]):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Ablation (A full, B no common-mode, C no freeze, D no topology, E z-score)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/ablation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
