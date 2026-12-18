"""Part A cleaning utilities for the Zomato order-intelligence capstone.

Public functions
----------------
clean_orders(df, log=None)   : apply the four ordered cleaning steps.
flag_outliers(train, test)   : add is_value_outlier using train-only IQR fences.
impute_train_test(train, test): fill missing values using train-only statistics.

Every statistic that is later applied to the test set (IQR fences, medians,
weather mode) is learned from the training set only, so there is no leakage of
test information into any cleaning or imputation decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The four columns whose missing cells are counted in the audit log.
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# Columns imputed with a numeric median learned on the training set.
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]


def _missing_cells(df: pd.DataFrame) -> int:
    """Total missing cells across the four audited columns."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log_step(log, step: str, df: pd.DataFrame) -> None:
    """Append a {step, rows, missing_cells} record to an audit log list."""
    if log is not None:
        log.append({"step": step, "rows": len(df), "missing_cells": _missing_cells(df)})


def clean_orders(df: pd.DataFrame, log=None) -> pd.DataFrame:
    """Clean the raw, deliberately dirty orders table.

    The raw frame must be loaded with
    ``pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])``
    so that the text ``"NA"`` in ``weather`` survives until cleaning step 2 while
    genuinely empty cells are still read as missing.

    The four cleaning steps are applied in this exact order:

    1. remove exact duplicate rows, keeping the first occurrence;
    2. standardise strings (strip whitespace, title-case ``city``, map the
       spelling "Bangalore" to "Bengaluru", and turn the text ``"NA"`` in
       ``weather`` into a true missing value -- the missing count rises here);
    3. correct types (parse ``order_value_inr`` text such as ``"INR 1,240"`` to a
       float, and parse ``order_ts`` using an explicit format per date style);
    4. remove impossible rows (``items == 0`` and negative ``distance_km``).

    Remaining missing values and the extreme baskets are left in place; the
    Part B pipelines impute inside cross-validation and Part C needs the baskets.

    Parameters
    ----------
    df : raw orders frame (not modified in place).
    log : optional list; one audit record is appended per logged state.

    Returns
    -------
    The cleaned frame with a fresh positional index.
    """
    df = df.copy()
    _log_step(log, "raw (loaded)", df)

    # --- Step 1: remove exact duplicate rows, keep first occurrence ---
    df = df.drop_duplicates(keep="first")
    _log_step(log, "1 remove duplicates", df)

    # --- Step 2: standardise strings ---
    # Strip whitespace on the free-text string columns.
    df["city"] = df["city"].astype(str).str.strip()
    df["weather"] = df["weather"].astype(str).str.strip()
    # Title-case city, then fix the "Bangalore" spelling.
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    # The text "NA" in weather becomes a genuine missing value.
    df["weather"] = df["weather"].replace({"NA": np.nan})
    _log_step(log, "2 standardise strings", df)

    # --- Step 3: correct types ---
    # order_value_inr: strip the "INR" unit and thousands commas, then to float.
    value_text = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["order_value_inr"] = value_text.astype(float)
    assert df["order_value_inr"].notna().all(), "order_value_inr conversion produced NaN"

    # order_ts: two text formats. Day-first strings contain '/'; parse each
    # subset with its own explicit format so no silent month/day swap occurs.
    ts = df["order_ts"].astype(str)
    is_dayfirst = ts.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed.loc[is_dayfirst] = pd.to_datetime(ts[is_dayfirst], format="%d/%m/%Y %H:%M")
    parsed.loc[~is_dayfirst] = pd.to_datetime(ts[~is_dayfirst], format="%Y-%m-%d %H:%M")
    assert parsed.notna().all(), "order_ts parsing produced NaT"
    df["order_ts"] = parsed
    _log_step(log, "3 correct types", df)

    # --- Step 4: remove impossible values ---
    # items == 0 and negative distance_km. Rows with missing distance stay
    # (NaN < 0 is False, so those rows are kept).
    keep = (df["items"] >= 1) & ~(df["distance_km"] < 0)
    df = df[keep]
    _log_step(log, "4 remove impossible", df)

    return df.reset_index(drop=True)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add an ``is_value_outlier`` column using train-only IQR fences.

    Fences are the 1.5*IQR Tukey fences of ``order_value_inr`` computed on the
    training set and applied unchanged to both sets. Flagged rows are kept (not
    removed or capped) because Part C needs the extreme baskets intact.

    Returns ``(train, test, info)`` where ``info`` carries the fences and the
    number of rows flagged in each set.
    """
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    train = train.copy()
    test = test.copy()
    train["is_value_outlier"] = (
        (train["order_value_inr"] < low) | (train["order_value_inr"] > high)
    ).astype(int)
    test["is_value_outlier"] = (
        (test["order_value_inr"] < low) | (test["order_value_inr"] > high)
    ).astype(int)

    info = {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "low_fence": float(low),
        "high_fence": float(high),
        "train_flagged": int(train["is_value_outlier"].sum()),
        "test_flagged": int(test["is_value_outlier"].sum()),
    }
    return train, test, info


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Impute missing values using training-set statistics only.

    Numeric columns (``distance_km``, ``prep_time_min``, ``rider_load``) get the
    training median; ``weather`` gets the training mode. The same learned values
    are applied to the test set. Asserts zero missing cells afterwards.

    Returns ``(train_imputed, test_imputed, info)``.
    """
    train = train.copy()
    test = test.copy()

    medians = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    weather_mode = train["weather"].mode(dropna=True).iloc[0]

    for c, m in medians.items():
        train[c] = train[c].fillna(m)
        test[c] = test[c].fillna(m)
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    assert _missing_cells(train) == 0, "training set still has missing values after imputation"
    assert _missing_cells(test) == 0, "test set still has missing values after imputation"

    info = {"medians": medians, "weather_mode": str(weather_mode)}
    return train, test, info
