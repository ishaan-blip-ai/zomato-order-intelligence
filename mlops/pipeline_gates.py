"""Part E -- release gates. Returns pass/fail with reasons; exits non-zero on failure.

    PYTHONPATH=. python mlops/pipeline_gates.py            # real run (should pass)
    PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo # deliberate failing run

Gates:
  data-quality : no missing after pipeline imputation, exact feature count, binary
                 target, no constant feature, minority-class share >= 5%.
  model        : ETA test RMSE >= 30% below baseline; cancel-risk PR-AUC >= 2x the
                 positive rate; predicted probabilities contain no NaN.
  output       : cancel-risk labels in {0,1}; ETA predictions all positive.
"""
from __future__ import annotations

import json
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import root_mean_squared_error, average_precision_score

from src.features import (build_features, make_preprocessor, compute_freq_counts,
                          NUMERIC_FEATURES, CATEGORICAL_FEATURES)

EXPECTED_FEATURES = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)  # 20
MIN_MINORITY_SHARE = 0.05


def data_quality_gate(train_path: str = "data/train.csv") -> dict:
    reasons = []
    df = pd.read_csv(train_path)
    fc = compute_freq_counts(df)
    feats = build_features(df, fc)
    if feats.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {feats.shape[1]} != expected {EXPECTED_FEATURES}")
    # no missing after the pipeline's imputation step
    pre = make_preprocessor(drop_first=False)
    arr = pre.fit_transform(feats)
    if np.isnan(np.asarray(arr, dtype=float)).any():
        reasons.append("missing values remain after imputation")
    if not set(pd.unique(df["cancelled"])) <= {0, 1}:
        reasons.append("cancelled target is not binary")
    constant = [c for c in NUMERIC_FEATURES if feats[c].nunique(dropna=True) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    share = float(df["cancelled"].mean())
    if min(share, 1 - share) < MIN_MINORITY_SHARE:
        reasons.append(f"minority-class share {min(share, 1-share):.3f} < {MIN_MINORITY_SHARE}")
    return {"gate": "data_quality", "passed": not reasons, "reasons": reasons}


def model_gate() -> dict:
    reasons = []
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    baseline = root_mean_squared_error(test["delivery_time_min"],
                                       np.full(len(test), train["delivery_time_min"].mean()))
    eta_rmse = root_mean_squared_error(test["delivery_time_min"], eta.predict(test))
    if eta_rmse > 0.70 * baseline:
        reasons.append(f"ETA RMSE {eta_rmse:.2f} not 30% below baseline {baseline:.2f}")
    proba = cancel.predict_proba(test)[:, 1]
    if np.isnan(proba).any():
        reasons.append("cancel probabilities contain NaN")
    pr_auc = average_precision_score(test["cancelled"], proba)
    pos_rate = float(test["cancelled"].mean())
    if pr_auc < 2 * pos_rate:
        reasons.append(f"cancel PR-AUC {pr_auc:.3f} < 2x positive rate {2*pos_rate:.3f}")
    return {"gate": "model", "passed": not reasons, "reasons": reasons}


def output_gate() -> dict:
    reasons = []
    test = pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel labels not in {0,1}")
    if (eta.predict(test) <= 0).any():
        reasons.append("ETA predictions include non-positive values")
    return {"gate": "output", "passed": not reasons, "reasons": reasons}


def run_all() -> list[dict]:
    return [data_quality_gate(), model_gate(), output_gate()]


def _print(results):
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['gate']}: {('; '.join(r['reasons']) or 'all checks passed')}")


if __name__ == "__main__":
    if "--fail-demo" in sys.argv:
        # deliberately break data quality: make one feature constant.
        df = pd.read_csv("data/train.csv")
        df["distance_km"] = 1.0
        bad = "data/_train_constant_demo.csv"
        df.to_csv(bad, index=False)
        res = [data_quality_gate(bad)]
        _print(res)
        import os
        os.remove(bad)
        sys.exit(0 if all(r["passed"] for r in res) else 1)
    results = run_all()
    _print(results)
    sys.exit(0 if all(r["passed"] for r in results) else 1)
