"""Shared feature engineering and preprocessing for Part B (and Part E serving).

`build_features` is a plain, picklable, top-level function. It is wired into
every saved pipeline as the FIRST step via

    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})

so the training-set restaurant frequency counts travel inside the pickled
pipeline and are never recomputed from request data. Because the same function
runs in training and in the Part E API, training and serving cannot drift apart.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Distance-band cut points (km), reused by the Part B Stage 1 segment analysis.
DIST_BINS = [0.0, 3.0, 7.0, np.inf]
DIST_LABELS = ["short", "medium", "long"]

# Output feature columns produced by build_features.
NUMERIC_FEATURES = [
    "distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
    "promo_used", "hour", "peak_hour", "hour_sin", "hour_cos",
    "restaurant_freq", "rating", "avg_prep_min", "price_tier", "dist_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

# Columns of orders.csv deliberately excluded from the feature set (leakage register).
LEAKAGE_EXCLUDED = {
    "order_id": "row identifier, carries no predictive signal and would leak row order",
    "cancelled": "Stage 2 target; unknown when the ETA is shown",
    "refund_issued": "recorded only after the order outcome; pure leakage",
    "delivery_time_min": "the ETA target itself",
    "customer_id": "identifier; customer behaviour is not joined for the ETA model",
}

_REST_PATH = os.path.join("data", "restaurants.csv")


def _restaurants() -> pd.DataFrame:
    """Load the restaurant lookup (small, read on demand; relative to repo root)."""
    return pd.read_csv(_REST_PATH)


def build_features(df: pd.DataFrame, freq_counts: dict | None = None) -> pd.DataFrame:
    """Turn raw order rows into the model feature matrix.

    Steps: (a) join restaurants.csv; (b) hour + peak-hour flag (19-21) from
    order_ts; (c) cyclical hour sine/cosine; (d) frequency-encode restaurant_id
    from freq_counts (absent id -> 0); (e) a distance x rain interaction and a
    binned distance feature.

    The input may still contain missing values (imputation happens in the next
    pipeline step) and the target/leaky columns (they are simply not selected).
    """
    if freq_counts is None:
        freq_counts = {}
    df = df.copy()

    # (a) join restaurant attributes.
    rest = _restaurants()
    df = df.merge(rest, on="restaurant_id", how="left")

    # (b) hour + peak-hour flag from order_ts.
    ts = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    if ts.isna().any():
        ts = ts.fillna(pd.to_datetime(df["order_ts"], errors="coerce"))
    df["hour"] = ts.dt.hour.astype(float)
    df["peak_hour"] = df["hour"].between(19, 21).astype(int)

    # (c) cyclical encoding of the hour.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    # (d) frequency encoding of restaurant_id using training counts.
    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    # (e) interaction (distance x rain) and a binned distance feature.
    rain_flag = df["weather"].isin(["rain", "heavy_rain"]).astype(int)
    df["dist_x_rain"] = df["distance_km"].fillna(0) * rain_flag
    band = pd.cut(df["distance_km"], bins=DIST_BINS, labels=DIST_LABELS, right=False)
    df["distance_band"] = band.astype(object).where(band.notna(), "missing")

    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(drop_first: bool) -> ColumnTransformer:
    """Column transformer: impute+scale numerics, impute+one-hot categoricals.

    `drop_first=True` (linear family) drops one dummy per categorical so the
    design matrix with an intercept is full rank; tree models use the full
    one-hot (`drop_first=False`).
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    ohe = OneHotEncoder(
        drop="first" if drop_first else None,
        handle_unknown="ignore",
        sparse_output=False,
    )
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", ohe),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def make_pipeline(estimator, freq_counts: dict, drop_first: bool) -> Pipeline:
    """Full pipeline: build_features -> preprocess -> estimator.

    `build_features` is the first step through a FunctionTransformer so the
    frequency counts are pickled with the model.
    """
    from sklearn.preprocessing import FunctionTransformer
    feat = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)
    return Pipeline([
        ("features", feat),
        ("preprocess", make_preprocessor(drop_first)),
        ("model", estimator),
    ])


def compute_freq_counts(train: pd.DataFrame) -> dict:
    """Restaurant order frequencies from the training set (no target used)."""
    return train["restaurant_id"].value_counts().to_dict()
