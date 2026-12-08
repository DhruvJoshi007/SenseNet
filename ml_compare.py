"""Compare event-type models fairly and calibrate the chosen one's confidence.

Train: seeds 200 000+ (as ml.py). Calibration: seeds 250 000+. Test: evaluation seeds 10 000+, default + hard.
Models: hand-written rules (classify.py), logistic regression, random forest, gradient boosting, and gradient
boosting with sigmoid (Platt) calibration. Accuracy carries a 95% bootstrap interval. Confidence quality is
measured with expected calibration error (ECE) and Brier score: a model that says 100% on everything and is
wrong 2% of the time has a worse ECE than one that says 97%.
Usage: python ml_compare.py [--n 40] -> results/ml_compare.json, models/event_clf.joblib (calibrated GBM)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json

import numpy as np

from ml import FEATURES, HARD, dataset
from sim import EVENT_KINDS


def ece(p: np.ndarray, y_idx: np.ndarray, bins: int = 10) -> float:
    conf = p.max(1); pred = p.argmax(1); ok = (pred == y_idx).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def boot_ci(ok: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    r = np.random.default_rng(seed); s = [ok[r.integers(0, len(ok), len(ok))].mean() for _ in range(n)]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--cal-n", type=int, default=20); ap.add_argument("--test-n", type=int, default=40)
    a = ap.parse_args()
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.frozen import FrozenEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, log_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr, _ = dataset(200_000, a.n, {"default": {}, "hard": HARD})
    Xc, yc, _ = dataset(250_000, a.cal_n, {"default": {}, "hard": HARD})
    tests = {name: dataset(10_000, a.test_n, {name: over}) for name, over in {"default": {}, "hard": HARD}.items()}
    print("train", len(ytr), "calib", len(yc), {k: len(v[1]) for k, v in tests.items()})

    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=.08, max_leaf_nodes=31, random_state=0).fit(Xtr, ytr)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=3.0)).fit(Xtr, ytr),
        "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=0, n_jobs=1).fit(Xtr, ytr),
        "Gradient boosting": gbm,
        "Gradient boosting + calibration": CalibratedClassifierCV(FrozenEstimator(gbm), method="sigmoid").fit(Xc, yc),
    }
    rep = {"train_alerts": int(len(ytr)), "calibration_alerts": int(len(yc)), "test": {}}
    for name, (X, y, rule) in tests.items():
        r = {"alerts": int(len(y)), "models": {}}
        ok = (rule == y).astype(float)
        r["models"]["Hand-written rules"] = {"accuracy": float(ok.mean()), "ci95": boot_ci(ok), "macro_f1": float(f1_score(y, rule, average="macro"))}
        for mn, m in models.items():
            p = m.predict_proba(X); cls = list(m.classes_); yi = np.array([cls.index(v) for v in y]); pred = np.array(cls)[p.argmax(1)]
            ok = (pred == y).astype(float); onehot = np.eye(len(cls))[yi]
            r["models"][mn] = {"accuracy": float(ok.mean()), "ci95": boot_ci(ok), "macro_f1": float(f1_score(y, pred, average="macro")),
                               "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1), labels=cls)), "brier": float(((p - onehot) ** 2).sum(1).mean()),
                               "ece": ece(p, yi), "mean_confidence": float(p.max(1).mean()), "share_at_100pct": float((p.max(1) > .995).mean())}
        rep["test"][name] = r
        print(name, json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in r["models"].items()}, indent=1))
    json.dump(rep, open("results/ml_compare.json", "w"), indent=1)
    joblib.dump({"model": models["Gradient boosting + calibration"], "features": FEATURES, "calibrated": "sigmoid"}, "models/event_clf.joblib")


if __name__ == "__main__":
    main()
