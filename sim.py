"""Synthetic PON telemetry: Rx power per ONT over time, with injectable fiber events.

Physics: a loss on a fiber segment lowers the Rx power of every ONT downstream
of it, and only those ONTs.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from config import Config
from topology import Topology, build_topology

EVENT_KINDS = ["step_dip", "transient", "slow_drift", "cut", "vibration"]

# Human-readable cause behind each simulated signature.
KIND_CAUSE = {
    "step_dip": "bend / damaged connector",
    "transient": "construction / handling",
    "slow_drift": "water ingress / aging",
    "cut": "fiber cut",
    "vibration": "vibration / tampering",
}


@dataclass
class Event:
    kind: str            # one of EVENT_KINDS
    segment: str         # "feeder", "branch_k" or "drop_j"
    t_start_s: float
    duration_s: float    # transient / slow_drift ramp / vibration window; ignored for step_dip and cut
    magnitude_db: float  # loss in dB (vibration: std of the fluctuation in dB)


def simulate(cfg: Config, events: list[Event], rng: np.random.Generator,
             topo: Topology | None = None, phase: float | None = None):
    """Return (time_s [T], rx_dbm [T x N], truth list of dicts)."""
    topo = topo or build_topology(cfg)
    T, N = cfg.n_samples, cfg.n_onts
    t = np.arange(T) * cfg.sample_interval_s
    offset = rng.normal(0.0, cfg.ont_offset_std_db, N)
    # Temperature drift: shared daily sinusoid, each ONT scaled 0.8-1.2 (different fiber lengths).
    phase_draw = rng.uniform(0, 2 * np.pi)
    phase = phase_draw if phase is None else phase   # field.py passes one phase to several ports
    scale = rng.uniform(0.8, 1.2, N)
    temp = cfg.tempdrift_amp_db * np.sin(2 * np.pi * t / (cfg.tempdrift_period_h * 3600) + phase)
    clean = cfg.base_rx_dbm + offset[None, :] + temp[:, None] * scale[None, :]

    loss = np.zeros((T, N))
    extra_noise = np.zeros((T, N))
    los = np.zeros((T, N), bool)
    truth = []
    for ev in events:
        m = topo.mask(ev.segment)
        on = t >= ev.t_start_s
        end = ev.t_start_s + ev.duration_s
        if ev.kind == "step_dip":
            loss[np.ix_(on, m)] += ev.magnitude_db
            t_end = t[-1]
        elif ev.kind == "transient":
            w = on & (t < end)
            jitter = 1 + 0.2 * rng.standard_normal(w.sum())
            loss[np.ix_(w, m)] += np.clip(ev.magnitude_db * jitter, 0, None)[:, None]
            t_end = end
        elif ev.kind == "slow_drift":
            ramp = np.clip((t - ev.t_start_s) / max(ev.duration_s, 1), 0, 1) * ev.magnitude_db
            loss[:, m] += ramp[:, None]
            t_end = t[-1]
        elif ev.kind == "cut":
            los[np.ix_(on, m)] = True
            t_end = t[-1]
        elif ev.kind == "vibration":
            w = on & (t < end)
            # Mostly common to the segment (same fiber shakes), a little per-ONT.
            common = rng.normal(0, ev.magnitude_db, w.sum())[:, None]
            own = rng.normal(0, 0.3 * ev.magnitude_db, (w.sum(), m.sum()))
            extra_noise[np.ix_(w, m)] += common + own
            t_end = end
        else:
            raise ValueError(f"unknown event kind {ev.kind}")
        truth.append({**asdict(ev), "level": topo.level(ev.segment), "t_end_s": float(t_end),
                      "onts": topo.get_onts_under(ev.segment)})

    rx = clean - loss + extra_noise + rng.normal(0, cfg.noise_std_db, (T, N))
    rx = np.round(rx / cfg.quant_step_db) * cfg.quant_step_db
    rx[los] = cfg.los_floor_dbm
    return t, rx, truth


def random_segment(level: str, cfg: Config, rng: np.random.Generator) -> str:
    if level == "feeder":
        return "feeder"
    if level == "branch":
        return f"branch_{rng.integers(cfg.n_branches)}"
    return f"drop_{rng.integers(cfg.n_onts)}"


def make_random_event(kind: str, cfg: Config, rng: np.random.Generator,
                      level: str | None = None, magnitude_db: float | None = None) -> Event:
    """Random valid event, starting after the warm-up and at least 6 h before the end."""
    level = level or rng.choice(["feeder", "branch", "drop"])
    seg = random_segment(level, cfg, rng)
    t0 = rng.uniform(cfg.warmup_h * 3600 + 1800, max(cfg.duration_h - 6, cfg.warmup_h + 1) * 3600)
    if magnitude_db is None:
        magnitude_db = rng.uniform(0.3, 1.0) if kind == "vibration" else rng.uniform(cfg.event_mag_min_db, cfg.event_mag_max_db)
    dur = {"transient": rng.uniform(10, 45) * 60, "slow_drift": rng.uniform(3, 8) * 3600,
           "vibration": rng.uniform(20, 60) * 60}.get(kind, 0.0)
    return Event(kind, seg, float(t0), float(dur), float(magnitude_db))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = Config()
    ev = Event("step_dip", "branch_1", 10 * 3600, 0, 2.0)
    t, rx, truth = simulate(cfg, [ev], np.random.default_rng(cfg.seed))
    fig, ax = plt.subplots(figsize=(9, 4))
    for i in [0, 8, 9, 10, 20]:
        ax.plot(t / 3600, rx[:, i], lw=0.8, label=f"ONT {i} (branch {i // 8})")
    ax.axvline(10, color="k", ls="--", lw=0.8)
    ax.set(xlabel="time (h)", ylabel="Rx power (dBm)", title="2 dB step on branch_1 at 10 h")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plot_sim.png", dpi=120)
    print("saved plot_sim.png; truth:", truth[0]["kind"], truth[0]["segment"], len(truth[0]["onts"]), "ONTs")
