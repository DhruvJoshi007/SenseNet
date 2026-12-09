"""Figures for the evaluation and the slides (matplotlib only)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Our palette (matches the deck and site): teal for SenseNet, warm grey for today's alarm, rust for limits.
BLUE, GREY, RED = "#1f6f6b", "#b9b3a8", "#b5452f"
INK, MUTE = "#1e2124", "#6b737b"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTE,
                     "axes.edgecolor": "#cfc9bf", "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#ece8e1", "grid.linewidth": 0.6, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})

SIM = "Source: SenseNet simulator, evaluate.py (1,500 simulated faults, seeds 10000+). Simulated data."


def _save(fig, path, source=SIM):
    """Every figure carries its source line at the bottom."""
    fig.text(0.01, 0.01, source, fontsize=7, color=MUTE, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


def _matrix(ax, cm: pd.DataFrame, title: str):
    frac = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    ax.imshow(frac.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("sn", ["#ffffff", BLUE]), vmin=0, vmax=1); ax.grid(False)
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
    _save(fig, path)


def type_confusion(ev: pd.DataFrame, path: str):
    kinds = ["step_dip", "transient", "slow_drift", "cut", "vibration"]
    cm = pd.crosstab(ev.kind, ev.pred_type).reindex(index=kinds, columns=kinds + ["missed"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    _matrix(ax, cm, "Event typing: true vs predicted type")
    _save(fig, path)


def compare(ev: pd.DataFrame, path: str):
    by = ev.groupby("true_level")[["n_alerts", "base_alarms"]].mean().reindex(["feeder", "branch", "drop"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(3)
    axes[0].bar(x - 0.2, by.base_alarms, 0.4, color=GREY, label="per-ONT threshold alarms")
    axes[0].bar(x + 0.2, by.n_alerts, 0.4, color=BLUE, label="SenseNet alerts")
    axes[0].set_xticks(x, ["feeder event", "branch event", "drop event"])
    axes[0].set(ylabel="alarms raised per fault", title="Alarms raised per fault, by where it is")
    axes[0].legend(fontsize=8)
    det = [ev.base_detected.mean(), ev.detected.mean()]
    loc = [ev.base_loc_correct.mean(), ev.seg_correct.mean()]
    axes[1].bar(np.arange(2) - 0.2, det, 0.4, color=[GREY, BLUE])
    axes[1].bar(np.arange(2) + 0.2, loc, 0.4, color=[GREY, BLUE], alpha=0.55, hatch="//")
    axes[1].set_xticks([-0.2, 0.2, 0.8, 1.2], ["detect", "localize", "detect", "localize"])
    axes[1].text(0, -0.2, "per-ONT threshold", ha="center", transform=axes[1].get_xaxis_transform())
    axes[1].text(1, -0.2, "SenseNet", ha="center", transform=axes[1].get_xaxis_transform())
    axes[1].set(ylim=(0, 1.05), title="Faults found and exact segment named"); axes[1].grid(False)
    for i, v in enumerate(det + loc):
        xx = [-0.2, 0.8, 0.2, 1.2][i]
        axes[1].text(xx, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    _save(fig, path)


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
        _save(fig, f"{out}/sens_{p}.png", "Source: evaluate.py sweeps (test3_sensitivity.csv). Simulated.")
    d = sw[sw.param.str.startswith("dip_db@")]
    if not d.empty:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for p, g in d.groupby("param"):
            ax.plot(g.value, g.detection_rate, "o-", label=p.split("@")[1] + " sampling")
        ax.axhline(0.9, color=MUTE, ls=":", lw=0.8)
        ax.set(xscale="log", xlabel="step dip (dB)", ylabel="detection rate", ylim=(0, 1.05),
               title="Detection vs dip size and sampling interval")
        ax.legend(fontsize=8)
        _save(fig, f"{out}/sens_dip_by_interval.png", "Source: evaluate.py sweeps (test3_sensitivity.csv). Simulated.")


def field_by_type(xlsx: str, path: str):
    """Faults found by type in the field-like test, from data_export/sensenet_results.xlsx."""
    d = pd.read_excel(xlsx, sheet_name="by_fault_type").sort_values("sensenet_found")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(d))
    ax.barh(y + 0.2, d.sensenet_found, 0.38, color=BLUE, label="SenseNet")
    ax.barh(y - 0.2, d.home_alarm_found, 0.38, color=GREY, label="3 dB per-home alarm")
    for yy, a, b in zip(y, d.sensenet_found, d.home_alarm_found):
        ax.text(a + 0.01, yy + 0.2, f"{a:.1%}", va="center", fontsize=8, color=INK)
        ax.text(b + 0.01, yy - 0.2, f"{b:.1%}", va="center", fontsize=8, color=MUTE)
    ax.set_yticks(y, d.fault_type); ax.set_xlim(0, 1.12); ax.xaxis.set_visible(False)
    ax.grid(False); ax.spines["bottom"].set_visible(False)
    ax.set_title("Faults found, by type (field-like test, 300 each)", pad=22)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    _save(fig, path, "Source: field.py, data_export/sensenet_results.xlsx (by_fault_type). Simulated data.")


if __name__ == "__main__":
    # Redraw every figure from the saved CSVs, without re-running the tests.
    import os
    ev = pd.read_csv("results/results.csv")
    confusion(ev, "results/confusion_matrix.png")
    type_confusion(ev, "results/type_confusion.png")
    compare(ev, "results/compare.png")
    sweeps(pd.read_csv("results/test3_sensitivity.csv"), "results")
    if os.path.exists("data_export/sensenet_results.xlsx"):
        field_by_type("data_export/sensenet_results.xlsx", "results_field/field_by_type.png")
    print("figures redrawn")
