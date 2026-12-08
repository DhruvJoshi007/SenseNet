"""Run the SenseNet detector on REAL optical telemetry.

Data: ARNO testbed, Scuola Superiore Sant'Anna (Pisa), public on GitHub:
https://github.com/Network-And-Services/optical-failure-dataset
Ericsson SPO 1400 transponders over a 240 km DWDM link with 4 EDFAs; a WSS injects
attenuation. We use Ampli1 input power (dBm, 0.1 dB steps, ~3 s polling), the reading
closest to an ONT Rx-power feed. Labelled failures: 25 dB (hard) and 10 dB (soft) drops.

What this checks: the detector on real noise, quantization and periodic fluctuations.
What it does not check: localization over a PON splitter tree (the testbed has none).
Usage: python real_check.py -> results_real/real_report.json
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from config import Config
from detect import detect

OUT = "results_real"


def load(path, dev="Ampli1"):
    d = pd.read_csv(path)
    a = d[d.ID == dev].sort_values("Timestamp")
    t = (a.Timestamp - a.Timestamp.iloc[0]).to_numpy(float)
    grid = np.arange(0, t[-1], 3.0)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    x = a.InputPower.to_numpy(float)[idx]
    fl = a.Failure.fillna(0).to_numpy()[idx] > 0
    return grid, x, fl


def episodes(mask):
    ch = np.flatnonzero(np.diff(mask.astype(int))) + 1
    b = np.r_[0, ch]; e = np.r_[ch, len(mask)]
    return [(i, j) for i, j in zip(b, e) if mask[i]]


def real_cfg(**kw):
    return Config().with_(sample_interval_s=3, warmup_h=1.0, use_common_mode=False,
                          baseline_update_s=30, loc_window=10, **kw)


def evaluate(path, exclude_h=None, **kw):
    t, x, fl = load(path)
    return score(t, x, fl, exclude_h, real_cfg(**kw))


def score(t, x, fl, exclude_h=None, cfg=None):
    """The scoring used for both the real traces and their simulated twins."""
    cfg = cfg or real_cfg()
    det = detect(t, x[:, None], cfg)
    flag = det["flags"][:, 0] | det["los"][:, 0]
    eps = episodes(fl)
    hit, delay = [], []
    for i, j in eps:
        w = flag[i:min(len(flag), j + 20)]
        hit.append(bool(w.any()))
        if w.any():
            delay.append(float(np.argmax(w) * 3))
    # false alarms: rising edges of flags in labelled-normal time, away from failures
    near = np.zeros_like(fl)
    for i, j in eps:
        near[max(0, i - 20):j + 100] = True
    normal = ~near
    normal[: det["warmup_samples"]] = False
    if exclude_h:
        normal[(t >= exclude_h[0] * 3600) & (t < exclude_h[1] * 3600)] = False
    rise = flag & ~np.r_[False, flag[:-1]]
    hours = normal.sum() * 3 / 3600
    return {"labelled_failures": len(eps), "detected": float(np.mean(hit)),
            "median_delay_s": float(np.median(delay)) if delay else None,
            "false_alarm_episodes": int((rise & normal).sum()), "normal_hours_checked": round(hours, 2),
            "false_alarms_per_hour": round(float((rise & normal).sum() / max(hours, 1e-9)), 3),
            "noise_std_db_first_hour": round(float(np.std(x[t < 3600])), 3)}


RAW = "https://raw.githubusercontent.com/Network-And-Services/optical-failure-dataset/main/"


def fetch():
    """Download the two CSVs (not stored in this repo: the source states no licence)."""
    import urllib.request
    os.makedirs("data_real", exist_ok=True)
    for f in ("HardFailure_dataset.csv", "SoftFailure_dataset.csv"):
        if not os.path.exists(f"data_real/{f}"):
            urllib.request.urlretrieve(RAW + f, f"data_real/{f}")


def main():
    fetch()
    os.makedirs(OUT, exist_ok=True)
    rep = {"source": "https://github.com/Network-And-Services/optical-failure-dataset",
           "hard": evaluate("data_real/HardFailure_dataset.csv", exclude_h=(6, 8)),
           "soft": evaluate("data_real/SoftFailure_dataset.csv")}
    d = pd.read_csv("data_real/HardFailure_dataset.csv")
    st = d[(d.Type == "Infrastructure") & (d.ID != "Ampli1")].groupby("ID").InputPower.std()
    rep["real_noise_std_db_stable_amplifiers"] = st.round(3).to_dict()
    json.dump(rep, open(f"{OUT}/real_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
