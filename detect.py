"""Per-ONT anomaly detection on Rx power. Everything is causal: the decision at
time t uses only samples at or before t.

Steps: rolling baseline (frozen while flagged) -> residual ->
common-mode (temperature) removal -> robust z-score -> CUSUM + variance alarm.
"""
from __future__ import annotations

import numpy as np

from config import Config


def detect(time_s: np.ndarray, rx_dbm: np.ndarray, cfg: Config) -> dict:
    T, N = rx_dbm.shape
    W = max(2, int(cfg.baseline_window_h * 3600 / cfg.sample_interval_s))  # baseline window
    upd = max(1, int(cfg.baseline_update_s / cfg.sample_interval_s))
    Wcm = max(1, int(cfg.cm_window_h * 3600 / cfg.sample_interval_s))
    warm = max(W, int(cfg.warmup_h * 3600 / cfg.sample_interval_s))
    los = rx_dbm <= cfg.los_floor_dbm + 1e-9

    clean_hist = np.where(los, np.nan, rx_dbm).astype(float)  # samples allowed into the baseline
    baseline = np.full(N, np.nan)
    residual = np.zeros((T, N))
    z = np.zeros((T, N))
    flags = np.zeros((T, N), bool)
    cm = np.zeros(T)
    cm_sum = np.zeros(T + 1)
    cm_cnt = np.zeros(T + 1)
    sigma = np.ones(N)
    env = np.zeros(N)
    s_pos = np.zeros(N)
    s_neg = np.zeros(N)
    cap = cfg.cusum_cap_factor * cfg.cusum_h
    prev_flag = np.zeros(N, bool)

    for t in range(T):
        # 1. Baseline: rolling mean of past *clean* (non-flagged) samples, refreshed every `upd`
        #    samples. Event samples are already excluded by the freeze, so a mean is robust
        #    enough; a median would be biased by up to half the 0.1 dB quantization step,
        #    which is enough to trip CUSUM on a quiet ONT.
        if t == 0:
            baseline = np.where(los[0], cfg.base_rx_dbm, rx_dbm[0]).astype(float)
        elif t % upd == 0 or t < upd:
            hist = clean_hist[max(0, t - W):t]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmean(hist, axis=0)
            # ONTs with no clean samples in the window are frozen. Carry the common slow
            # (temperature) trend of the other ONTs into their baseline, so a long event is
            # measured against "what normal would be now", not against the morning's level.
            live = ~np.isnan(med)
            trend = np.median(med[live] - baseline[live]) if live.sum() >= 0.5 * N else 0.0
            baseline = np.where(live, med, baseline + (trend if cfg.use_common_mode else 0.0))

        # 2. Residual.
        r = rx_dbm[t] - baseline
        r = np.where(los[t], np.nan, r)

        # 3. Common-mode removal. We must NOT subtract the raw cross-ONT median at each
        #    step: a feeder event is also common to all ONTs and would be erased. Instead,
        #    take the median over ONTs that are currently normal, only when most ONTs are
        #    normal, and smooth it over cm_window_h so only slow (temperature) change remains.
        ok = ~prev_flag & ~los[t]
        val = np.median(r[ok]) if ok.sum() >= 0.5 * N else np.nan
        cm_sum[t + 1] = cm_sum[t] + (0.0 if np.isnan(val) else val)
        cm_cnt[t + 1] = cm_cnt[t] + (0 if np.isnan(val) else 1)
        lo = max(0, t + 1 - Wcm)
        n = cm_cnt[t + 1] - cm_cnt[lo]
        cm[t] = (cm_sum[t + 1] - cm_sum[lo]) / n if n > 0 else (cm[t - 1] if t else 0.0)
        if cfg.use_common_mode:
            r = r - cm[t]
        residual[t] = r

        # 4. Noise scale per ONT from the quiet reference period (first warmup_h hours).
        if t == warm:
            ref = residual[upd:warm]
            mad = np.nanmedian(np.abs(ref - np.nanmedian(ref, axis=0)), axis=0)
            sigma = np.maximum(1.4826 * mad, cfg.min_sigma_db)
            sigma = np.maximum(sigma, np.nanstd(ref, axis=0))
            # Wobble guard: if the warm-up residual is slow and correlated (lag-1
            # autocorrelation > 0.8 and clearly above the noise floor), CUSUM would keep
            # summing it. Learn its envelope and require level alarms to leave it.
            # White noise (our PON simulator) never turns this on.
            env = np.zeros(N)
            if cfg.wobble_guard:
                rc = np.nan_to_num(ref - np.nanmean(ref, axis=0))
                ac = (rc[1:] * rc[:-1]).sum(0) / np.maximum((rc ** 2).sum(0), 1e-12)
                slow = (ac > 0.8) & (np.nanstd(ref, axis=0) > 2 * cfg.min_sigma_db)
                env = np.where(slow, np.nanquantile(np.abs(ref), 0.999, axis=0) + 0.1, 0.0)
        if t < warm:
            prev_flag[:] = False
            continue
        zt = np.nan_to_num(r / sigma)
        z[t] = zt

        # 5. Detection: two-sided CUSUM (steps, drift) or plain z threshold (ablation),
        #    plus short-window variance ratio (vibration), plus LOS.
        if cfg.use_cusum:
            s_pos = np.clip(s_pos + zt - cfg.cusum_k, 0, cap)
            s_neg = np.clip(s_neg - zt - cfg.cusum_k, 0, cap)
            lvl = (s_pos > cfg.cusum_h) | (s_neg > cfg.cusum_h)
            if cfg.wobble_guard:
                lvl &= np.abs(np.nan_to_num(r)) > env
        else:
            lvl = np.abs(zt) > cfg.zscore_thresh
        vw = z[max(warm, t - cfg.var_window + 1):t + 1]
        var_alarm = (vw.var(axis=0) > cfg.var_ratio_thresh) if len(vw) >= cfg.var_window else np.zeros(N, bool)
        f = lvl | var_alarm | los[t]
        flags[t] = f
        prev_flag = f
        if cfg.use_baseline_freeze:
            clean_hist[t, f] = np.nan   # do not learn an event as the new normal

    return {"residual": residual, "z": z, "flags": flags, "los": los, "cm": cm,
            "sigma": sigma, "warmup_samples": warm}


if __name__ == "__main__":
    from sim import Event, simulate
    cfg = Config()
    rng = np.random.default_rng(1)
    t, rx, truth = simulate(cfg, [Event("step_dip", "branch_1", 10 * 3600, 0, 2.0)], rng)
    out = detect(t, rx, cfg)
    fl = out["flags"]
    first = np.argmax(fl.any(axis=1))
    print("first flag at %.2f h (event at 10.00 h)" % (t[first] / 3600))
    print("ONTs ever flagged:", sorted(np.where(fl.any(axis=0))[0].tolist()))
    t2, rx2, _ = simulate(cfg, [], np.random.default_rng(2))
    print("noise-only flags:", int(detect(t2, rx2, cfg)["flags"].sum()))
