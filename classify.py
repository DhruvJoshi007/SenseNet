"""Event typing from the power signature of the localized segment.

    LOS on the subtree                       -> cut
    fluctuation with little mean shift       -> vibration (tampering, nearby works)
    loss that recovers within ~60 min        -> transient (construction, handling)
    loss that builds up over > 60 min        -> slow_drift (water ingress, aging)
    otherwise, a sudden persistent loss      -> step_dip (bend, connector damage)
"""
from __future__ import annotations

import numpy as np

from config import Config

TYPE_LABEL = {
    "cut": "Fiber cut (LOS)",
    "step_dip": "Bend / connector damage",
    "transient": "Transient: construction / handling",
    "slow_drift": "Slow degradation: water ingress / aging",
    "vibration": "Vibration / tampering",
}


def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)


def classify(alert: dict, det: dict, cfg: Config) -> dict:
    T = det["flags"].shape[0]
    onts = alert["onts"]
    i0 = alert["i_start"]
    i1 = min(T - 1, alert["i_last"] + cfg.samples(cfg.transient_recover_min))
    pre = max(det["warmup_samples"], i0 - cfg.samples(120))
    los = det["los"][i0:i1 + 1][:, onts]
    feats: dict = {}
    if los.any(axis=0).mean() >= 0.5:
        return {"type": "cut", "label": TYPE_LABEL["cut"], "features": {"los_frac": float(los.any(axis=0).mean())}}

    r = det["residual"][pre:i1 + 1][:, onts]
    s = -np.nanmean(r, axis=1)                 # mean loss of the segment (dB, positive = loss)
    s = np.where(np.isnan(s), 0, s)
    noise = float(np.median(det["sigma"][onts]) / np.sqrt(len(onts)))
    ev = s[i0 - pre:alert["i_last"] - pre + 1]          # while the alert is active
    fluct = float(np.median(np.abs(np.diff(ev))) * 1.4826 / np.sqrt(2)) if len(ev) > 2 else 0.0
    level = float(np.median(ev))
    feats.update(level_db=round(level, 2), fluct_db=round(fluct, 3), noise_db=round(noise, 3))
    if fluct > max(3 * noise, 0.12) and abs(level) < 1.5 * fluct:
        return {"type": "vibration", "label": TYPE_LABEL["vibration"], "features": feats}

    sm = _smooth(s)
    peak = float(np.percentile(np.abs(sm[i0 - pre:]), 95))
    big = np.abs(sm) >= 0.5 * peak
    on_idx = np.where(big[i0 - pre:])[0] + (i0 - pre)
    if len(on_idx):
        last_on = on_idx[-1]
        after = np.abs(sm[last_on + 1:])
        on_dur_min = (last_on - on_idx[0] + 1) * cfg.sample_interval_s / 60
        feats["on_duration_min"] = round(on_dur_min, 1)
        if len(after) >= cfg.samples(10) and np.all(after[-cfg.samples(10):] < 0.3 * peak) \
                and on_dur_min <= cfg.transient_recover_min:
            return {"type": "transient", "label": TYPE_LABEL["transient"], "features": feats}

    tail = np.abs(sm[-cfg.samples(30):])
    plateau = float(np.median(tail)) if len(tail) else peak
    a = np.abs(sm)
    if plateau > 0:
        a = _smooth(s, max(5, cfg.samples(15)))        # heavier smoothing for timing the rise
        a = np.abs(a)
        reach = int(np.argmax(a >= 0.8 * plateau))
        below = np.where(a[:reach] < 0.2 * plateau)[0]  # last time it was still near baseline
        start = int(below[-1]) if len(below) else 0
        rise_min = max(0, reach - start) * cfg.sample_interval_s / 60
        feats["rise_min"] = round(float(rise_min), 1)
        if rise_min > cfg.drift_rise_min:
            return {"type": "slow_drift", "label": TYPE_LABEL["slow_drift"], "features": feats}
    return {"type": "step_dip", "label": TYPE_LABEL["step_dip"], "features": feats}


if __name__ == "__main__":
    from detect import detect
    from localize import localize
    from sim import Event, simulate
    from topology import build_topology

    cfg = Config()
    topo = build_topology(cfg)
    cases = [Event("step_dip", "branch_1", 10 * 3600, 0, 2.0),
             Event("transient", "branch_2", 9 * 3600, 25 * 60, 2.5),
             Event("slow_drift", "branch_0", 8 * 3600, 6 * 3600, 2.5),
             Event("cut", "drop_5", 11 * 3600, 0, 0),
             Event("vibration", "branch_3", 12 * 3600, 40 * 60, 0.6)]
    for ev in cases:
        t, rx, _ = simulate(cfg, [ev], np.random.default_rng(7))
        det = detect(t, rx, cfg)
        al = localize(det, t, topo, cfg)
        got = [(a["segment"], classify(a, det, cfg)["type"]) for a in al]
        ok = got == [(ev.segment, ev.kind)]
        print(f"{'PASS' if ok else 'FAIL'}  {ev.kind:10s} on {ev.segment:9s} -> {got}")
