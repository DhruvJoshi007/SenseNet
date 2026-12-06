"""SenseNet live demo dashboard.  Run: streamlit run app.py"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import streamlit as st

from alerts import to_json
from config import Config
from pipeline import run
from sim import EVENT_KINDS, KIND_CAUSE, Event

st.set_page_config(page_title="SenseNet", layout="wide")
GREEN, RED, GREY, AMBER = "#2e9e5b", "#d1495b", "#c4c9cf", "#e8a33d"


@st.cache_data(show_spinner="Simulating PON telemetry and running SenseNet...")
def simulate_and_detect(kind, segment, magnitude, start_h, dur_min, noise, interval, seed, n_br, per_br):
    cfg = Config(seed=seed, noise_std_db=noise, sample_interval_s=interval, n_branches=n_br, onts_per_branch=per_br)
    events = [] if kind == "none (normal day)" else [
        Event(kind, segment, start_h * 3600, (max(dur_min, 180) if kind == "slow_drift" else dur_min) * 60, magnitude)]
    out = run(cfg, events)
    out.pop("topo")
    return out


def draw_topology(out, cfg):
    from topology import build_topology
    topo = build_topology(cfg)
    g = nx.DiGraph([(u, v) for u, v in topo.graph.edges if not v.startswith("ONT_")])
    pos = {"OLT_PORT": (0, 0), "feeder": (0, -1)}
    n = cfg.n_onts
    for k, b in enumerate(topo.branches):
        pos[b] = ((k + 0.5) / cfg.n_branches * n - n / 2, -2)
    for j in range(n):
        pos[f"drop_{j}"] = (j + 0.5 - n / 2, -3)
    status = {node: GREEN for node in g.nodes}
    status["OLT_PORT"] = "#34495e"
    for a in out["alerts"]:
        for o in a["onts"]:
            status[f"drop_{o}"] = GREY                      # suppressed: covered by the root cause
        for c in [s for s in topo.segments if topo.segments[s]["parent"] == a["segment"]]:
            status[c] = GREY
        status[a["segment"]] = RED
    fig, ax = plt.subplots(figsize=(11, 3.2))
    nx.draw_networkx_edges(g, pos, ax=ax, arrows=False, edge_color="#8a949e", width=1)
    nodes = list(g.nodes)
    sizes = [500 if v in ("OLT_PORT", "feeder") else 380 if v.startswith("branch") else 70 for v in nodes]
    nx.draw_networkx_nodes(g, pos, nodelist=nodes, node_color=[status[v] for v in nodes], node_size=sizes, ax=ax)
    labels = {"OLT_PORT": "OLT", "feeder": "feeder", **{b: b.replace("branch_", "B") for b in topo.branches}}
    nx.draw_networkx_labels(g, pos, labels, font_size=7, font_color="white", ax=ax)
    for a in out["alerts"]:
        x, y = pos[a["segment"]]
        ax.annotate(f"{a['type']}  conf {a['confidence']:.2f}", (x, y), xytext=(8, 10), textcoords="offset points",
                    color=RED, fontsize=8, fontweight="bold")
    ax.text(-n / 2, -3.55, "drops / ONTs", fontsize=7, color="dimgrey")
    ax.axis("off")
    fig.tight_layout()
    return fig


def power_plot(out, cfg):
    t = out["time_s"] / 3600
    rx = out["rx"]
    aff = out["truth"][0]["onts"] if out["truth"] else []
    others = [i for i in range(cfg.n_onts) if i not in aff][:3]
    fig, ax = plt.subplots(figsize=(11, 3))
    for i in aff[:6]:
        ax.plot(t, rx[:, i], lw=0.8, color=RED, alpha=0.8)
    for i in others:
        ax.plot(t, rx[:, i], lw=0.8, color="#1f5fbf", alpha=0.7)
    ax.plot([], [], color=RED, label="ONTs under the event")
    ax.plot([], [], color="#1f5fbf", label="unaffected ONTs")
    for a in out["alerts"]:
        ax.axvline(a["t_start_s"] / 3600, color="k", ls="--", lw=1)
        ax.text(a["t_start_s"] / 3600, ax.get_ylim()[1], f" {a['alert_id']} detected", fontsize=8, va="top")
    lo = rx[rx > cfg.los_floor_dbm].min() if (rx > cfg.los_floor_dbm).any() else -30
    ax.set_ylim(max(lo - 1, cfg.los_floor_dbm - 1), rx.max() + 0.5)
    ax.set(xlabel="time (h)", ylabel="Rx power (dBm)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def z_heatmap(out, cfg):
    z = out["det"]["z"]
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.imshow(np.clip(z.T, -15, 15), aspect="auto", cmap="RdBu", vmin=-15, vmax=15,
              extent=[0, cfg.duration_h, cfg.n_onts - 0.5, -0.5], interpolation="nearest")
    for k in range(1, cfg.n_branches):
        ax.axhline(k * cfg.onts_per_branch - 0.5, color="k", lw=0.5)
    ax.set(xlabel="time (h)", ylabel="ONT (by branch)")
    fig.tight_layout()
    return fig


# ---------------- Sidebar: event injection ----------------
st.sidebar.title("Inject a fiber event")
n_br = st.sidebar.select_slider("Splitter branches", [2, 3, 4], 4)
per_br = st.sidebar.select_slider("ONTs per branch", [4, 8, 16], 8)
kind = st.sidebar.selectbox("Event", ["none (normal day)"] + EVENT_KINDS, index=1,
                            format_func=lambda k: k if k not in KIND_CAUSE else f"{k} ({KIND_CAUSE[k]})")
level = st.sidebar.radio("Where", ["feeder", "branch", "drop"], index=1, horizontal=True)
if level == "branch":
    segment = f"branch_{st.sidebar.number_input('Branch', 0, n_br - 1, 1)}"
elif level == "drop":
    segment = f"drop_{st.sidebar.number_input('ONT / drop', 0, n_br * per_br - 1, 5)}"
else:
    segment = "feeder"
magnitude = st.sidebar.slider("Loss (dB)  [vibration: fluctuation std]", 0.1, 5.0, 2.0, 0.1)
start_h = st.sidebar.slider("Start time (h)", 5.0, 18.0, 10.0, 0.5)
dur_min = st.sidebar.slider("Duration (min) [transient / vibration / drift ramp]", 10, 480, 30, 5)
noise = st.sidebar.select_slider("Telemetry noise std (dB)", [0.05, 0.08, 0.1, 0.2, 0.4], 0.08)
interval = st.sidebar.select_slider("Sampling interval (s)", [10, 60, 300], 60)
seed = st.sidebar.number_input("Seed", 0, 9999, 0)

out = simulate_and_detect(kind, segment, magnitude, start_h, dur_min, noise, interval, seed, n_br, per_br)
cfg = out["cfg"]

# ---------------- Main page ----------------
st.title("SenseNet: fiber sensing from ONT telemetry")
st.caption("Simulated GPON port. Uses only the Rx power ONTs already report (OMCI/DDM). No interrogator hardware.")

c1, c2, c3, c4 = st.columns(4)
b = out["baseline"]
c1.metric("SenseNet alerts", len(out["alerts"]))
c2.metric("Per-ONT threshold alarms", b["n_alarms"], help="Classic rule: Rx more than 3 dB below normal, or LOS")
c3.metric("Affected subscribers", sum(len(a["onts"]) for a in out["alerts"]))
if out["alerts"] and out["truth"]:
    c4.metric("Time to detect", f"{(out['alerts'][0]['t_start_s'] - out['truth'][0]['t_start_s']) / 60:.0f} min")
else:
    c4.metric("Time to detect", "n/a")

st.subheader("PON topology (red = root-cause segment, grey = folded into it)")
st.pyplot(draw_topology(out, cfg))

left, right = st.columns([3, 2])
with left:
    st.subheader("Rx power")
    st.pyplot(power_plot(out, cfg))
    st.subheader("Residual z-score heatmap")
    st.pyplot(z_heatmap(out, cfg))
with right:
    st.subheader("Alert panel")
    if not out["alerts"]:
        st.success("No fiber events. Temperature drift was recognised as common-mode and ignored.")
    for a in out["alerts"]:
        st.error(f"**{a['alert_id']} · {a['label']}**  \n"
                 f"Segment **{a['segment']}** ({a['level']}) · confidence **{a['confidence']:.2f}**  \n"
                 f"{len(a['onts'])} subscribers affected · {len(a['flagged_onts'])} ONT anomalies folded into one alert")
    if out["truth"]:
        tr = out["truth"][0]
        st.info(f"Ground truth: {tr['kind']} on {tr['segment']} at {tr['t_start_s'] / 3600:.1f} h")
    st.metric("Threshold alarms → SenseNet alerts", f"{b['n_alarms']} → {len(out['alerts'])}")
    with st.expander("Northbound JSON (controller / ticketing)"):
        st.code(to_json(out["alerts"], b["n_alarms"]) if out["alerts"] else "[]", language="json")
