"""Topology-aware localization: turn per-ONT flags into ONE alert per root-cause segment.

For every sliding window we compute f(n) = fraction of segment n's ONTs that are
anomalous, and pick the deepest segment that explains them:
    f(feeder) >= frac_thresh            -> "feeder"
    else each branch with f >= thresh   -> that branch
    else each remaining anomalous ONT   -> its drop
Children are folded into a parent alert when the parent confirms (escalation),
so a branch fault gives one alert, not eight.
"""
from __future__ import annotations

import numpy as np

from config import Config
from topology import Topology


def _active(flags: np.ndarray, cfg: Config) -> np.ndarray:
    """ONT counts as anomalous at t if flagged in >= loc_min_hits of the last loc_window samples."""
    c = np.cumsum(np.vstack([np.zeros((1, flags.shape[1])), flags]), axis=0)
    W = cfg.loc_window
    hits = c[1:] - c[np.maximum(0, np.arange(1, len(flags) + 1) - W)]
    return hits >= min(cfg.loc_min_hits, W)


def _fired(act: np.ndarray, topo: Topology, cfg: Config) -> list[tuple[str, float]]:
    if not act.any():
        return []
    if not cfg.use_topology:
        return [(f"drop_{i}", 1.0) for i in np.where(act)[0]]
    f_feed = act.mean()
    if f_feed >= cfg.frac_thresh:
        return [("feeder", float(f_feed))]
    out, covered = [], np.zeros_like(act)
    for b in topo.branches:
        m = topo.mask(b)
        fb = act[m].mean()
        if fb >= cfg.frac_thresh:
            out.append((b, float(fb)))
            covered |= m
    out += [(f"drop_{i}", 1.0) for i in np.where(act & ~covered)[0]]
    return out


def _confidence(alert: dict, det: dict, topo: Topology, i0: int, i1: int) -> float:
    onts = alert["onts"]
    if alert["level"] == "drop":
        # One ONT alone could also be an ONT-side issue (laser aging, dirty connector).
        return round(0.8 * min(1.0, alert["n_windows"] / 10), 2)
    los = det["los"][i0:i1 + 1][:, onts]
    if los.any(axis=0).mean() >= 0.5:
        agree = 1.0
    else:
        r = det["residual"][i0:i1 + 1][:, onts]
        stat = np.sqrt(np.nanmean(r ** 2, axis=0))      # RMS deviation per ONT (level or fluctuation)
        agree = float(np.clip(1 - np.nanstd(stat) / (np.nanmean(stat) + 1e-9), 0, 1))
    return round(float(alert["f"]) * (0.5 + 0.5 * agree), 2)


def localize(det: dict, time_s: np.ndarray, topo: Topology, cfg: Config) -> list[dict]:
    flags = det["flags"]
    act = _active(flags, cfg)
    gap = cfg.samples(cfg.merge_gap_min)
    open_: dict[str, dict] = {}
    alerts: list[dict] = []
    for t in range(len(flags)):
        for seg, f in _fired(act[t], topo, cfg):
            a = open_.get(seg)
            if a is None or t - a["i_last"] > gap:
                a = {"segment": seg, "level": topo.level(seg), "onts": topo.get_onts_under(seg),
                     "i_start": t, "i_last": t, "f": f, "n_windows": 0, "children": []}
                open_[seg] = a
                alerts.append(a)
            a["i_last"] = t
            a["f"] = max(a["f"], f)
            a["n_windows"] += 1

    # Noise guard: a lone ONT must stay anomalous for a few windows.
    alerts = [a for a in alerts if a["level"] != "drop" or a["n_windows"] >= cfg.min_drop_windows]

    # Escalation: fold child alerts that start shortly before / during a parent alert into it.
    grace = cfg.samples(cfg.escalation_grace_min)
    rank = {"feeder": 0, "branch": 1, "drop": 2}
    alerts.sort(key=lambda a: (rank[a["level"]], a["i_start"]))
    kept: list[dict] = []
    for a in alerts:
        parent = next((p for p in kept if rank[p["level"]] < rank[a["level"]]
                       and set(a["onts"]) <= set(p["onts"])
                       and p["i_start"] - grace <= a["i_start"] <= p["i_last"] + grace), None)
        if parent is not None:
            parent["children"].append(a["segment"])
            parent["i_start"] = min(parent["i_start"], a["i_start"])
        else:
            kept.append(a)

    for k, a in enumerate(sorted(kept, key=lambda a: a["i_start"])):
        a["alert_id"] = f"SN-{k + 1:03d}"
        a["t_start_s"] = float(time_s[a["i_start"]])
        a["t_last_s"] = float(time_s[a["i_last"]])
        seg_flags = flags[a["i_start"]:a["i_last"] + 1][:, a["onts"]]
        a["flagged_onts"] = [a["onts"][j] for j in np.where(seg_flags.any(axis=0))[0]]
        a["confidence"] = _confidence(a, det, topo, a["i_start"], a["i_last"])
    return sorted(kept, key=lambda a: a["i_start"])
