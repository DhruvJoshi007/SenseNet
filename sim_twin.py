"""Simulated twins of the real ARNO experiments, scored exactly like the real traces.

For each real experiment we copy the failure schedule (when, how long, how deep) and
regenerate the readings with our simulator's noise model. The same `score()` from
real_check.py is applied to the real trace and to the twins, so the numbers line up.

Twins:
  sim_white   : what our PON simulator assumes (white noise 0.08 dB, 0.1 dB steps)
  sim_wobble  : the same plus a slow +-0.9 dB staircase wobble (8 min period), which
                is the disturbance we measured in the real soft-failure trace

If sim_white looks much better than real, our simulator is too kind. If sim_wobble
matches real, we know which missing effect caused the gap.

Usage: python sim_twin.py  ->  results_real/twin_report.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from real_check import episodes, fetch, load, real_cfg, score

OUT = "results_real"
SEEDS = range(900000, 900020)   # twin seeds, separate from every other seed range


def schedule(t, x, fl, keep_trace):
    """Programmed level: failure depth copied per episode; normal level flat (or the
    real trace itself when it has no measurement noise to remove, as in Hard)."""
    if keep_trace:
        lvl = x.copy()
    else:
        lvl = np.full_like(x, np.median(x[~fl]))
    for i, j in episodes(fl):
        lvl[i:j] = np.median(x[i:j]) if not keep_trace else x[i:j]
    return lvl


def staircase(t, rng, amp=0.9, period=480.0, step=0.45):
    """Triangle wave quantized to `step`, like the real soft trace (-19.2 ... -21.0)."""
    ph = (t / period + rng.random()) % 1.0
    tri = amp * (4 * np.abs(ph - 0.5) - 1)
    return np.round(tri / step) * step


def twin(t, lvl, rng, noise=0.08, wobble=False):
    y = lvl + rng.normal(0, noise, len(t))
    if wobble:
        y = y + staircase(t, rng)
    return np.round(y, 1)


def run(path, exclude_h, keep_trace, cfg):
    t, x, fl = load(path)
    lvl = schedule(t, x, fl, keep_trace)
    out = {"real": score(t, x, fl, exclude_h, cfg)}
    for name, wob in (("sim_white", False), ("sim_wobble", True)):
        rs = [score(t, twin(t, lvl, np.random.default_rng(s), wobble=wob), fl, exclude_h, cfg)
              for s in SEEDS]
        out[name] = {k: round(float(np.mean([r[k] for r in rs])), 3)
                     for k in ("detected", "false_alarms_per_hour", "median_delay_s")}
        out[name]["seeds"] = len(rs)
    return out


def main():
    fetch()
    os.makedirs(OUT, exist_ok=True)
    rep = {}
    for label, kw in (("without_wobble_guard", {"wobble_guard": False}), ("with_wobble_guard", {"wobble_guard": True})):
        cfg = real_cfg(**kw)
        rep[label] = {
            "hard": run("data_real/HardFailure_dataset.csv", (6, 8), True, cfg),
            "soft": run("data_real/SoftFailure_dataset.csv", None, False, cfg),
        }
    json.dump(rep, open(f"{OUT}/twin_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
