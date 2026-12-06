"""Figures for the evaluation and the slides (matplotlib only)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, GREY, RED = "#1f5fbf", "#9aa3ad", "#d1495b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _matrix(ax, cm: pd.DataFrame, title: str):
    frac = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    ax.imshow(frac.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(cm.shape[1]), cm.columns, rotation=30, ha="right")
    ax.set_yticks(range(cm.shape[0]), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = frac.values[i, j]
            ax.text(j, i, f"{v:.0%}\n({cm.values[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else "black")
    ax.set(xlabel="predicted", ylabel="true", title=title)


def confusion(ev: pd.DataFrame, path: str):
    rows, cols = ["feeder", "branch", "drop"], ["feeder", "branch", "drop", "missed"]
    cm = pd.crosstab(ev.true_level, ev.pred_level).reindex(index=rows, columns=cols, fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    _matrix(ax, cm, "Localization: true vs predicted segment level")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def type_confusion(ev: pd.DataFrame, path: str):
    kinds = ["step_dip", "transient", "slow_drift", "cut", "vibration"]
    cm = pd.crosstab(ev.kind, ev.pred_type).reindex(index=kinds, columns=kinds + ["missed"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    _matrix(ax, cm, "Event typing: true vs predicted type")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def compare(ev: pd.DataFrame, path: str):
    by = ev.groupby("true_level")[["n_alerts", "base_alarms"]].mean().reindex(["feeder", "branch", "drop"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(3)
    axes[0].bar(x - 0.2, by.base_alarms, 0.4, color=GREY, label="per-ONT threshold alarms")
    axes[0].bar(x + 0.2, by.n_alerts, 0.4, color=BLUE, label="SenseNet alerts")
    axes[0].set_xticks(x, ["feeder event", "branch event", "drop event"])
    axes[0].set(ylabel="alarms raised per event", title="Alarm storm vs one root-cause alert")
    axes[0].legend(fontsize=8)
    det = [ev.base_detected.mean(), ev.detected.mean()]
    loc = [ev.base_loc_correct.mean(), ev.seg_correct.mean()]
    axes[1].bar(np.arange(2) - 0.2, det, 0.4, color=[GREY, BLUE])
    axes[1].bar(np.arange(2) + 0.2, loc, 0.4, color=[GREY, BLUE], alpha=0.55, hatch="//")
    axes[1].set_xticks([-0.2, 0.2, 0.8, 1.2], ["detect", "localize", "detect", "localize"])
    axes[1].text(0, -0.2, "per-ONT threshold", ha="center", transform=axes[1].get_xaxis_transform())
    axes[1].text(1, -0.2, "SenseNet", ha="center", transform=axes[1].get_xaxis_transform())
    axes[1].set(ylim=(0, 1.05), title="Detection and exact-segment localization")
    for i, v in enumerate(det + loc):
        xx = [-0.2, 0.8, 0.2, 1.2][i]
        axes[1].text(xx, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def sweeps(sw: pd.DataFrame, out: str):
    labels = {"noise_std_db": "noise std (dB)", "sample_interval_s": "sampling interval (s)",
              "dip_db": "step dip size (dB)", "onts_per_branch": "ONTs per branch"}
    for p, lab in labels.items():
        d = sw[sw.param == p]
        if d.empty:
            continue
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.plot(d.value.astype(str), d.detection_rate, "o-", color=BLUE, label="detected")
        ax.plot(d.value.astype(str), d.segment_acc, "s--", color=RED, label="exact segment")
        ax.set(ylim=(0, 1.05), xlabel=lab, ylabel="rate", title=f"Sensitivity: {lab}")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{out}/sens_{p}.png", dpi=150); plt.close(fig)
    d = sw[sw.param.str.startswith("dip_db@")]
    if not d.empty:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for p, g in d.groupby("param"):
            ax.plot(g.value, g.detection_rate, "o-", label=p.split("@")[1] + " sampling")
        ax.axhline(0.9, color="k", ls=":", lw=0.8)
        ax.set(xscale="log", xlabel="step dip (dB)", ylabel="detection rate", ylim=(0, 1.05),
               title="Detection vs dip size and sampling interval")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{out}/sens_dip_by_interval.png", dpi=150); plt.close(fig)
