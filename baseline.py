"""Today's practice, for comparison: independent per-ONT threshold alarms, no topology.
Alarm when Rx drops more than baseline_drop_db below the ONT's first-4-hour mean, or on LOS.
Uses 1 dB hysteresis (clears only when back within baseline_drop_db - 1 dB) so a reading
hovering at the threshold does not flap, which keeps the comparison fair.
"""
from __future__ import annotations

import numpy as np

from config import Config


def baseline_alarms(time_s: np.ndarray, rx_dbm: np.ndarray, cfg: Config) -> dict:
    warm = int(cfg.warmup_h * 3600 / cfg.sample_interval_s)
    ref = rx_dbm[:warm].mean(axis=0)
    los = rx_dbm <= cfg.los_floor_dbm + 1e-9
    raise_ = (rx_dbm < ref - cfg.baseline_drop_db) | los
    clear = (rx_dbm > ref - (cfg.baseline_drop_db - 1.0)) & ~los
    alarm = np.zeros_like(raise_)
    state = np.zeros(rx_dbm.shape[1], bool)
    for t in range(warm, len(rx_dbm)):
        state = (state | raise_[t]) & ~(state & clear[t] & ~raise_[t])
        alarm[t] = state
    rising = alarm & ~np.vstack([np.zeros((1, alarm.shape[1]), bool), alarm[:-1]])
    n_alarms = int(rising.sum())                           # one alarm per raise, like a NMS
    first_t = np.where(alarm.any(axis=0), np.argmax(alarm, axis=0), np.iinfo(int).max)
    first_ont = int(np.argmin(first_t)) if alarm.any() else None
    return {"alarm": alarm, "n_alarms": n_alarms, "onts_alarmed": np.where(alarm.any(axis=0))[0].tolist(),
            "first_ont": first_ont,
            "first_alarm_s": float(time_s[first_t[first_ont]]) if first_ont is not None else None}
