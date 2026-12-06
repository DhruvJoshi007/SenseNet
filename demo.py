"""Inject one event, run SenseNet end to end and print a report.

Example: python demo.py --kind step_dip --segment branch_1 --magnitude 2
         python demo.py --kind cut --segment feeder --json
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from alerts import to_json
from config import Config
from pipeline import run
from sim import EVENT_KINDS, Event


def heatmap(out: dict, path: str):
    t, z, cfg = out["time_s"] / 3600, out["det"]["z"], out["cfg"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(np.clip(z.T, -15, 15), aspect="auto", cmap="RdBu", vmin=-15, vmax=15,
                   extent=[t[0], t[-1], cfg.n_onts - 0.5, -0.5], interpolation="nearest")
    for k in range(1, cfg.n_branches):
        ax.axhline(k * cfg.onts_per_branch - 0.5, color="k", lw=0.5)
    ax.set_yticks([(k + 0.5) * cfg.onts_per_branch - 0.5 for k in range(cfg.n_branches)],
                  [f"branch_{k}" for k in range(cfg.n_branches)])
    for tr in out["truth"]:
        ax.axvspan(tr["t_start_s"] / 3600, tr["t_end_s"] / 3600, color="gold", alpha=0.15)
        ax.axvline(tr["t_start_s"] / 3600, color="goldenrod", ls="--", lw=1)
    for a in out["alerts"]:
        ax.annotate(f"{a['alert_id']}: {a['segment']} · {a['type']} · conf {a['confidence']:.2f}",
                    (a["t_start_s"] / 3600, -0.5), xytext=(0, 6), textcoords="offset points",
                    fontsize=8, color="#b00020", annotation_clip=False)
    ax.axvspan(0, cfg.warmup_h, color="grey", alpha=0.12)
    ax.text(cfg.warmup_h / 2, cfg.n_onts - 1, "warm-up", ha="center", fontsize=8, color="dimgrey")
    ax.set(xlabel="time (h)", ylabel="ONTs (grouped by splitter branch)")
    fig.colorbar(im, ax=ax, label="residual z-score (red = power loss)", fraction=0.025)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=EVENT_KINDS, default="step_dip")
    ap.add_argument("--segment", default="branch_1", help="feeder | branch_k | drop_j")
    ap.add_argument("--magnitude", type=float, default=2.0, help="loss in dB (vibration: std in dB)")
    ap.add_argument("--start-h", type=float, default=10.0)
    ap.add_argument("--duration-min", type=float, default=30.0, help="transient/vibration window; drift ramp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="print northbound alert JSON")
    a = ap.parse_args()
    dur = a.duration_min * 60 if a.kind != "slow_drift" else max(a.duration_min * 60, 3 * 3600)
    cfg = Config(seed=a.seed)
    out = run(cfg, [Event(a.kind, a.segment, a.start_h * 3600, dur, a.magnitude)])
    tr = out["truth"][0]
    print(f"Injected : {tr['kind']} on {tr['segment']} ({len(tr['onts'])} ONTs) at {tr['t_start_s']/3600:.2f} h,"
          f" {tr['magnitude_db']} dB")
    if not out["alerts"]:
        print("Detected : NO")
    for al in out["alerts"]:
        delay = (al["t_start_s"] - tr["t_start_s"]) / 60
        print(f"Detected : yes, {al['alert_id']} after {delay:.1f} min")
        print(f"Predicted: segment={al['segment']} ({al['level']}), type={al['type']} [{al['label']}],"
              f" confidence={al['confidence']:.2f}, affected ONTs={len(al['onts'])}")
    b = out["baseline"]
    print(f"Alarms   : per-ONT threshold system raised {b['n_alarms']} alarms on {len(b['onts_alarmed'])} ONTs;"
          f" SenseNet raised {len(out['alerts'])} alert(s)")
    heatmap(out, "demo.png")
    print("Saved demo.png")
    if a.json:
        print(to_json(out["alerts"], b["n_alarms"]))


if __name__ == "__main__":
    main()
