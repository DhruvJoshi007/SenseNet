"""Learned slow-drift detector: a second stage that finds small, slow losses the CUSUM stage misses.

Why: the main detector compares each ONT with a 1-hour rolling baseline, so a 0.3-1 dB loss that
builds up over 3-8 hours is partly learned as "normal" and is often missed (hard mode: about 40%
found). This stage compares every ONT with a long anchor (its mean over the warm-up hours), removes
the common temperature trend using the ONTs outside the segment, and lets a gradient-boosted model
decide, per segment and every 5 minutes, whether a slow loss is building up there.

Everything is causal: features at time t use only samples at or before t.
Training seeds 400 000+, threshold chosen on noise-only seeds 300 000+, test on the evaluation seeds
(10 000+) that evaluate.py uses. All data is simulated.
Usage: python drift_model.py [--n 40] [--test-n 60]  -> models/drift_det.joblib, results/drift_report.json
"""
from __future__ import annotations

import argparse, json, os, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")  # forked workers + OpenMP inside sklearn can deadlock
from multiprocessing import Pool

import numpy as np

from config import Config
from pipeline import run
from sim import EVENT_KINDS, make_random_event

warnings.filterwarnings("ignore", category=RuntimeWarning)
HARD = {"noise_std_db": 0.15, "event_mag_min_db": 0.3, "event_mag_max_db": 1.0}
FEATURES = ["r_now", "r_30m", "r_1h", "r_2h", "r_3h", "slope_1h", "slope_3h", "frac_below", "spread", "sib",
            "raw_now", "raw_2h", "noise_scale", "n_log", "is_feeder", "is_branch", "los_frac", "hours_since_warmup"]
STRIDE = 5          # samples between decisions (5 min at 60 s polling)
SMOOTH = 30         # causal smoothing window (samples)


def _roll(x: np.ndarray, w: int) -> np.ndarray:
    """Causal rolling mean over the last w rows, NaN-aware."""
    v = np.nan_to_num(x); c = (~np.isnan(x)).astype(float)
    cs = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), v]), 0); cc = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), c]), 0)
    i = np.arange(1, len(x) + 1); lo = np.maximum(0, i - w)
    with np.errstate(all="ignore"):
        return (cs[i] - cs[lo]) / (cc[i] - cc[lo])


def segment_features(out: dict) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return X [n_times x n_segments x F], segment names, decision sample indices."""
    cfg, rx, topo = out["cfg"], out["rx"].astype(float), out["topo"]
    los = rx <= cfg.los_floor_dbm + 1e-9
    x = np.where(los, np.nan, rx)
    warm = int(cfg.warmup_h * 3600 / cfg.sample_interval_s)
    anchor = np.nanmean(x[:warm], 0)
    sig = np.nanstd(np.diff(x[:warm], axis=0), 0) / np.sqrt(2)
    dev = _roll(x, SMOOTH) - anchor                      # T x N
    ts = np.arange(warm + SMOOTH, len(rx), STRIDE)
    segs = list(topo.segments)
    lag = lambda k: np.maximum(ts - k, warm)
    F = np.full((len(ts), len(segs), len(FEATURES)), np.nan)
    for si, s in enumerate(segs):
        m = topo.mask(s); seg = topo.segments[s]; n = m.sum()
        out_c = (lambda t: np.nanmedian(dev[t][:, ~m], 1)) if (~m).any() else (lambda t: np.zeros(len(t)))
        g = lambda t: np.nanmean(dev[t][:, m], 1)
        r = lambda t: g(t) - out_c(t)
        r0, r30, r60, r120, r180 = r(ts), r(lag(30)), r(lag(60)), r(lag(120)), r(lag(180))
        rel = dev[ts][:, m] - out_c(ts)[:, None]
        par = seg["parent"]
        if par:
            pm = topo.mask(par) & ~m
            sib = (np.nanmean(dev[ts][:, pm], 1) - out_c(ts)) if pm.any() else np.zeros(len(ts))
        else:
            sib = np.zeros(len(ts))
        F[:, si] = np.column_stack([r0, r30, r60, r120, r180, r0 - r60, (r0 - r180) / 3, np.nanmean(rel < -.15, 1), np.nanstd(rel, 1), sib,
                                    g(ts), g(lag(120)), np.full(len(ts), np.nanmedian(sig[m]) / np.sqrt(n)), np.full(len(ts), np.log2(n)),
                                    np.full(len(ts), float(seg["type"] == "feeder")), np.full(len(ts), float(seg["type"] == "branch")),
                                    los[ts][:, m].mean(1), (ts - warm) * cfg.sample_interval_s / 3600])
    return F, segs, ts


def labels(out: dict, segs: list[str], ts: np.ndarray) -> np.ndarray:
    """1 = a slow drift on exactly this segment has built up at least 25% of its loss; -1 = ignore
    (a descendant of a drifting segment: its ONTs deviate, but the cause sits higher); 0 = negative."""
    y = np.zeros((len(ts), len(segs)), int); t_s = out["time_s"][ts]; topo = out["topo"]
    for tr in out["truth"]:
        if tr["kind"] != "slow_drift":
            continue
        on = t_s >= tr["t_start_s"] + .25 * max(tr["duration_s"], 1)
        for si, s in enumerate(segs):
            if s == tr["segment"]:
                y[on, si] = 1
            elif set(topo.segments[s]["onts"]) < set(tr["onts"]):
                y[on, si] = -1
    return y


def _rows(args):
    kind, level, seed, over, keep = args
    cfg = Config().with_(**over); rng = np.random.default_rng(seed)
    ev = [make_random_event(kind, cfg, rng, level)] if kind else []
    out = run(cfg, ev, seed=seed + 1)
    F, segs, ts = segment_features(out); y = labels(out, segs, ts)
    X = F.reshape(-1, F.shape[-1]); y = y.reshape(-1)
    r = np.random.default_rng(seed + 7).random(len(y))
    sel = (y == 1) | ((y == 0) & (r < keep))
    return X[sel], y[sel]


def train_set(seed0: int, n: int, n_noise: int):
    jobs = []
    for name, over in {"default": {}, "hard": HARD}.items():
        off = 50_000 if name == "hard" else 0
        for ki, k in enumerate(EVENT_KINDS):
            for li, l in enumerate(["feeder", "branch", "drop"]):
                for s in range(n * (3 if k == "slow_drift" else 1)):
                    jobs.append((k, l, seed0 + off + 1000 * ki + 100 * li + s, over, .04))
        jobs += [(None, None, seed0 + off + 90_000 + s, over, .08) for s in range(n_noise)]
    with Pool(os.cpu_count()) as p:
        parts = p.map(_rows, jobs, chunksize=2)
    return np.vstack([a for a, _ in parts]), np.concatenate([b for _, b in parts])


# ---------- inference: per-run drift alerts ----------
def drift_alerts(out: dict, model: dict) -> list[dict]:
    """Segments whose drift probability stays above the threshold for `persist` decisions in a row.
    The topmost flagged segment wins (a branch beats its drops). Skips ONTs the main stage already alerted on."""
    clf, th, k = model["model"], model["threshold"], model["persist"]
    F, segs, ts = segment_features(out); topo = out["topo"]
    P = clf.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(len(ts), len(segs))
    run_len = np.zeros(len(segs), int); res, done = [], set()
    rank = {"feeder": 0, "branch": 1, "drop": 2}
    main = [(set(a["onts"]), a["i_start"]) for a in out["alerts"]]
    for ti, t in enumerate(ts):
        run_len = np.where(P[ti] >= th, run_len + 1, 0)
        hot = [segs[i] for i in np.where(run_len >= k)[0] if segs[i] not in done]
        hot.sort(key=lambda s: rank[topo.level(s)])
        for s in hot:
            onts = set(topo.segments[s]["onts"])
            if any(onts <= set(topo.segments[d]["onts"]) for d in done):
                continue
            if any(onts & o and i0 <= t for o, i0 in main):
                done.add(s); continue
            si = segs.index(s)
            res.append({"segment": s, "level": topo.level(s), "onts": sorted(onts), "i_start": int(t), "i_last": int(len(out["rx"]) - 1),
                        "t_start_s": float(out["time_s"][t]), "t_last_s": float(out["time_s"][-1]), "type": "slow_drift",
                        "prob": float(P[ti, si]), "source": "drift_model"})
            done.add(s)
    return res


def _eval(args):
    kind, level, seed, over, model = args
    cfg = Config().with_(**over); rng = np.random.default_rng(seed)
    ev = [make_random_event(kind, cfg, rng, level)] if kind else []
    out = run(cfg, ev, seed=seed + 1); extra = drift_alerts(out, model)
    days = cfg.duration_h / 24
    if not kind:
        return {"noise": True, "main_false": len(out["alerts"]) / days, "drift_false": len(extra) / days}
    tr = out["truth"][0]
    hit = lambda al: [a for a in al if set(a["onts"]) & set(tr["onts"]) and a["t_last_s"] >= tr["t_start_s"] and a["t_start_s"] <= tr["t_end_s"] + 3600]
    hm, hd = hit(out["alerts"]), hit(extra)
    return {"noise": False, "kind": kind, "level": level, "mag": tr["magnitude_db"], "main": bool(hm), "drift": bool(hd), "both": bool(hm or hd),
            "drift_seg_ok": bool(hd and hd[0]["segment"] == tr["segment"]), "drift_delay_min": (hd[0]["t_start_s"] - tr["t_start_s"]) / 60 if hd else None,
            "extra_wrong": len(extra) - len(hd)}


def evaluate_model(model: dict, seed0: int, n: int, n_noise: int, settings: dict) -> dict:
    rep = {}
    for name, over in settings.items():
        off = 50_000 if name == "hard" else 0
        jobs = [(k, l, seed0 + off + 1000 * ki + 100 * li + s, over, model) for ki, k in enumerate(EVENT_KINDS)
                for li, l in enumerate(["feeder", "branch", "drop"]) for s in range(n)]
        jobs += [(None, None, seed0 + off + 90_000 + s, over, model) for s in range(n_noise)]
        with Pool(os.cpu_count()) as p:
            rs = p.map(_eval, jobs, chunksize=2)
        ev = [r for r in rs if not r["noise"]]; nz = [r for r in rs if r["noise"]]
        d = {"noise_days": len(nz), "false_alerts_per_day_main": float(np.mean([r["main_false"] for r in nz])),
             "false_alerts_per_day_drift": float(np.mean([r["drift_false"] for r in nz])), "per_kind": {}}
        for k in EVENT_KINDS:
            e = [r for r in ev if r["kind"] == k]
            d["per_kind"][k] = {"trials": len(e), "detected_before": float(np.mean([r["main"] for r in e])), "detected_after": float(np.mean([r["both"] for r in e])),
                                "extra_wrong_alerts_per_event": float(np.mean([r["extra_wrong"] for r in e]))}
        dr = [r for r in ev if r["kind"] == "slow_drift"]
        d["slow_drift_by_level"] = {l: {"before": float(np.mean([r["main"] for r in dr if r["level"] == l])), "after": float(np.mean([r["both"] for r in dr if r["level"] == l]))} for l in ["feeder", "branch", "drop"]}
        new = [r for r in dr if r["drift"] and not r["main"]]
        d["drift_alerts_segment_exact"] = float(np.mean([r["drift_seg_ok"] for r in new])) if new else None
        d["drift_alert_median_delay_min"] = float(np.median([r["drift_delay_min"] for r in new])) if new else None
        d["overall_detected_before"] = float(np.mean([r["main"] for r in ev])); d["overall_detected_after"] = float(np.mean([r["both"] for r in ev]))
        rep[name] = d
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30); ap.add_argument("--noise", type=int, default=80)
    ap.add_argument("--test-n", type=int, default=40); ap.add_argument("--test-noise", type=int, default=100)
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, average_precision_score
    import joblib
    X, y = train_set(400_000, a.n, a.noise); print("train rows", X.shape, "positives", int(y.sum()))
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, y)
    # Threshold: smallest one that keeps drift-stage false alerts at or below 0.03/day on held-out noise-only days.
    best = None
    for th in [.5, .6, .7, .8, .85, .9, .93, .95, .97, .98, .99]:
        m = {"model": clf, "threshold": th, "persist": 3, "features": FEATURES}
        v = evaluate_model(m, 300_000, 0, 120, {"default": {}, "hard": HARD})
        fa = max(v["default"]["false_alerts_per_day_drift"], v["hard"]["false_alerts_per_day_drift"]); print("threshold", th, "false/day", fa)
        if fa <= .03:
            best = th; break
    model = {"model": clf, "threshold": best or .99, "persist": 3, "features": FEATURES}
    os.makedirs("models", exist_ok=True); joblib.dump(model, "models/drift_det.joblib")
    Xv, yv = train_set(320_000, 6, 20)
    rep = {"train_rows": int(len(y)), "train_positives": int(y.sum()), "threshold": model["threshold"], "persist_decisions": 3,
           "window_auc": float(roc_auc_score(yv, clf.predict_proba(Xv)[:, 1])), "window_avg_precision": float(average_precision_score(yv, clf.predict_proba(Xv)[:, 1])),
           "test": evaluate_model(model, 10_000, a.test_n, a.test_noise, {"default": {}, "hard": HARD})}
    json.dump(rep, open("results/drift_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
