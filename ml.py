"""Learned event classifier: features from an alert's power signature -> event type.

Training data: simulated faults on seeds 200 000+ (never used by evaluate.py), drawn from both
the default and the harder setting, so the model sees small, noisy events too.
Test data: the same seeds evaluate.py uses (10 000+), default and hard. Compared with the
hand-written rules in classify.py on exactly the same alerts.
Usage: python ml.py [--n 60]   -> models/event_clf.joblib, results/ml_report.json, results/ml_confusion.png
"""
from __future__ import annotations

import argparse, json, os, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from multiprocessing import Pool

import numpy as np

from config import Config
from pipeline import run
from sim import EVENT_KINDS, make_random_event

FEATURES = ["los_frac", "n_onts_log", "level_db", "peak_db", "fluct_db", "fluct_ratio", "level_over_fluct",
            "on_duration_min", "rise_min", "recovered", "end_over_peak", "slope_db_h", "early_late_ratio", "alert_len_min"]


def features(alert: dict, det: dict, cfg: Config) -> list[float]:
    T = det["flags"].shape[0]; onts = alert["onts"]; i0 = alert["i_start"]
    i1 = min(T - 1, alert["i_last"] + cfg.samples(60))
    pre = max(det["warmup_samples"], i0 - cfg.samples(120))
    los = det["los"][i0:i1 + 1][:, onts].any(axis=0).mean()
    r = det["residual"][pre:i1 + 1][:, onts]
    with np.errstate(all="ignore"):
        s = -np.nanmean(r, axis=1)
    s = np.nan_to_num(s); ev = s[i0 - pre:alert["i_last"] - pre + 1]
    noise = float(np.median(det["sigma"][onts]) / np.sqrt(len(onts)))
    fl = float(np.median(np.abs(np.diff(ev))) * 1.4826 / np.sqrt(2)) if len(ev) > 2 else 0.0
    lvl = float(np.median(ev)) if len(ev) else 0.0
    a = np.abs(s[i0 - pre:]); peak = float(np.percentile(a, 95)) if len(a) else 0.0
    big = np.where(a >= .5 * peak)[0] if peak > 0 else np.array([0])
    on_dur = (big[-1] - big[0] + 1) * cfg.sample_interval_s / 60 if len(big) else 0
    tail = a[-cfg.samples(15):]; end = float(np.median(tail)) if len(tail) else 0
    reach = int(np.argmax(np.abs(s) >= .8 * max(end, 1e-6))); below = np.where(np.abs(s[:reach]) < .2 * max(end, 1e-6))[0]
    rise = (reach - (below[-1] if len(below) else 0)) * cfg.sample_interval_s / 60
    n = len(ev); half = max(1, n // 2)
    slope = float(np.polyfit(np.arange(n), ev, 1)[0] * 3600 / cfg.sample_interval_s) if n > 3 else 0.0
    el = float((np.mean(np.abs(ev[:half])) + 1e-3) / (np.mean(np.abs(ev[half:])) + 1e-3)) if n > 1 else 1.0
    return [los, np.log2(len(onts)), lvl, peak, fl, fl / max(noise, 1e-3), abs(lvl) / max(fl, 1e-3), on_dur, rise,
            float(end < .3 * peak), end / max(peak, 1e-3), slope, el, (alert["i_last"] - i0) * cfg.sample_interval_s / 60]


def _trial(args):
    kind, level, seed, over = args
    cfg = Config().with_(**over); rng = np.random.default_rng(seed)
    ev = make_random_event(kind, cfg, rng, level)
    out = run(cfg, [ev], seed=seed + 1); tr = out["truth"][0]
    hit = [a for a in out["alerts"] if set(a["onts"]) & set(tr["onts"]) and a["t_last_s"] >= tr["t_start_s"]
           and a["t_start_s"] <= tr["t_end_s"] + 3600]
    if not hit:
        return None
    a = min(hit, key=lambda a: a["t_start_s"])
    return features(a, out["det"], cfg), kind, a["type"]


HARD = {"noise_std_db": 0.15, "event_mag_min_db": 0.3, "event_mag_max_db": 1.0}


def dataset(seed0: int, n: int, settings: dict[str, dict]):
    jobs = [(k, l, seed0 + 1000 * ki + 100 * li + s + (50_000 if name == "hard" else 0), over)
            for name, over in settings.items() for ki, k in enumerate(EVENT_KINDS)
            for li, l in enumerate(["feeder", "branch", "drop"]) for s in range(n)]
    with Pool(os.cpu_count()) as p:
        rows = [r for r in p.map(_trial, jobs, chunksize=4) if r]
    X = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); rule = np.array([r[2] for r in rows])
    return X, y, rule


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); ap.add_argument("--test-n", type=int, default=40)
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix
    import joblib
    Xtr, ytr, _ = dataset(200_000, a.n, {"default": {}, "hard": HARD})
    print("train alerts:", len(ytr))
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=.08, max_leaf_nodes=31, random_state=0).fit(Xtr, ytr)
    os.makedirs("models", exist_ok=True); joblib.dump({"model": clf, "features": FEATURES}, "models/event_clf.joblib")
    rep = {"train_alerts": int(len(ytr)), "features": FEATURES, "test": {}}
    for name, over in {"default": {}, "hard": HARD}.items():
        X, y, rule = dataset(10_000, a.test_n, {name: over})
        pred = clf.predict(X)
        rep["test"][name] = {"alerts": int(len(y)), "rules_acc": float(accuracy_score(y, rule)), "model_acc": float(accuracy_score(y, pred)),
                             "per_kind": {k: {"rules": float((rule[y == k] == k).mean()), "model": float((pred[y == k] == k).mean())} for k in EVENT_KINDS},
                             "confusion": confusion_matrix(y, pred, labels=EVENT_KINDS).tolist()}
        print(name, json.dumps({k: v for k, v in rep["test"][name].items() if k != "confusion"}, indent=1))
    from sklearn.inspection import permutation_importance
    Xh, yh, _ = dataset(10_000, 15, {"hard": HARD})
    imp = permutation_importance(clf, Xh, yh, n_repeats=5, random_state=0).importances_mean
    rep["importance"] = sorted([[f, float(v)] for f, v in zip(FEATURES, imp)], key=lambda x: -x[1])
    json.dump(rep, open("results/ml_report.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, name in enumerate(["default", "hard"]):
        t = rep["test"][name]; x = np.arange(len(EVENT_KINDS))
        ax[j].bar(x - .2, [t["per_kind"][k]["rules"] for k in EVENT_KINDS], .4, color="#9aa3ad", label="rules")
        ax[j].bar(x + .2, [t["per_kind"][k]["model"] for k in EVENT_KINDS], .4, color="#1f5fbf", label="trained model")
        ax[j].set_xticks(x, EVENT_KINDS, rotation=20); ax[j].set_ylim(0, 1.05); ax[j].set_title(f"{name}: type accuracy"); ax[j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("results/ml_compare.png", dpi=150)


if __name__ == "__main__":
    main()
