"""One call that runs the whole chain: simulate -> detect -> localize -> classify (+ baseline)."""
from __future__ import annotations

import numpy as np

from baseline import baseline_alarms
from classify import classify
from config import Config
from detect import detect
from localize import localize
from sim import Event, simulate
from topology import Topology, build_topology


def analyse(time_s: np.ndarray, rx: np.ndarray, cfg: Config, topo: Topology) -> dict:
    det = detect(time_s, rx, cfg)
    alerts = localize(det, time_s, topo, cfg)
    for a in alerts:
        a.update(classify(a, det, cfg))
    return {"det": det, "alerts": alerts, "baseline": baseline_alarms(time_s, rx, cfg)}


def run(cfg: Config, events: list[Event], seed: int | None = None) -> dict:
    topo = build_topology(cfg)
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    t, rx, truth = simulate(cfg, events, rng, topo)
    out = analyse(t, rx, cfg, topo)
    out.update(time_s=t, rx=rx, truth=truth, topo=topo, cfg=cfg)
    return out
