"""Part E -- data drift: Kolmogorov-Smirnov test and Population Stability Index.

Six numeric inputs are always monitored (items, order_value_inr, distance_km,
prep_time_min, rider_load, promo_used), even those excluded from the model
feature set (marked "not a model feature"). PSI uses 10 bins whose edges are the
reference quantiles; duplicate edges are dropped and the actual bin count is
reported (promo_used collapses to one bin -> PSI 0). Weather PSI is over the
categories clear, rain, heavy_rain and missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_DRIFT = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = set()  # filled from the leakage register below
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10):
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = len(edges) - 1
    if n_bins < 1:
        return 0.0, 1
    cur_c = np.clip(cur, edges[0], edges[-1])
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur_c, bins=edges)[0].astype(float)
    ref_share = ref_counts / ref_counts.sum()
    cur_share = cur_counts / cur_counts.sum()
    ref_share = np.where(ref_share == 0, 1e-4, ref_share)
    cur_share = np.where(cur_share == 0, 1e-4, cur_share)
    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi, n_bins


def psi_categorical(ref: pd.Series, cur: pd.Series, cats):
    rc = ref.value_counts().reindex(cats).fillna(0).to_numpy(dtype=float)
    cc = cur.value_counts().reindex(cats).fillna(0).to_numpy(dtype=float)
    rs = rc / rc.sum(); cs = cc / cc.sum()
    rs = np.where(rs == 0, 1e-4, rs); cs = np.where(cs == 0, 1e-4, cs)
    return float(np.sum((cs - rs) * np.log(cs / rs)))


def _flag(psi: float) -> str:
    if psi > 0.2:
        return "significant drift"
    if psi >= 0.1:
        return "monitor"
    return "no drift"


def weather_cat(s: pd.Series) -> pd.Series:
    return s.fillna("missing").replace({np.nan: "missing"})


def compute_drift(ref: pd.DataFrame, cur: pd.DataFrame, not_model_features=None) -> pd.DataFrame:
    not_model_features = not_model_features or set()
    rows = []
    for c in NUMERIC_DRIFT:
        r = ref[c].to_numpy(dtype=float)
        cu = cur[c].to_numpy(dtype=float)
        ks = stats.ks_2samp(r[~np.isnan(r)], cu[~np.isnan(cu)])
        psi, n_bins = psi_numeric(r, cu)
        rows.append({"feature": c, "ks_stat": ks.statistic, "ks_pvalue": ks.pvalue,
                     "psi": psi, "bins_used": n_bins, "flag": _flag(psi),
                     "note": "not a model feature" if c in not_model_features else "model feature"})
    wpsi = psi_categorical(weather_cat(ref["weather"]), weather_cat(cur["weather"]), WEATHER_CATS)
    rows.append({"feature": "weather", "ks_stat": np.nan, "ks_pvalue": np.nan,
                 "psi": wpsi, "bins_used": len(WEATHER_CATS), "flag": _flag(wpsi),
                 "note": "categorical (4 categories)"})
    return pd.DataFrame(rows)


def make_shifted(test: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Shifted copy: distance_km += 4; relabel to heavy_rain until it is 25% of rows."""
    rng = np.random.default_rng(seed)
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    n = len(shifted)
    target = round(0.25 * n)
    w = shifted["weather"].fillna("missing")
    is_heavy = (w == "heavy_rain").to_numpy()
    need = target - int(is_heavy.sum())
    if need > 0:
        candidates = np.where(~is_heavy)[0]
        pick = rng.choice(candidates, size=min(need, len(candidates)), replace=False)
        shifted.iloc[pick, shifted.columns.get_loc("weather")] = "heavy_rain"
    return shifted
