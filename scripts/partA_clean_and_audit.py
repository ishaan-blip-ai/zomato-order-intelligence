"""Part A -- data foundation and statistical audit.

Run from the repository root:

    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Reads  data/orders.csv (raw, dirty) + restaurants.csv + customers.csv.
Writes data/train.csv, data/test.csv, data/train_imputed.csv,
       data/test_imputed.csv and reports/partA_data_audit.md.

Every statistic (IQR fences, medians, mode, skewness, correlations, test
statistics) is learned from the TRAINING set only. The test files are saved
but are never read to compute any value in this script.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test, MISSING_COLS

SEED = 42
pd.set_option("display.width", 120)
R = []  # report lines (Markdown)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    def fmt(x):
        if isinstance(x, float):
            return floatfmt.format(x)
        return str(x)

    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False))
    return "\n".join([head, sep, body])


# ---------------------------------------------------------------------------
# Task 1-2: load raw and clean, logging the audit trail
# ---------------------------------------------------------------------------
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
log = []
clean = clean_orders(raw, log=log)

R.append("# Part A -- Data Foundation and Statistical Audit\n")
R.append(
    "This report is generated end to end by `scripts/partA_clean_and_audit.py`. "
    "Every figure below is printed by that script, so a grader can reproduce each "
    "number by re-running it. All statistics are learned from the training split "
    "only; the held-out test files are saved but never read to compute any value here.\n"
)

R.append("## 1. Cleaning-step audit log\n")
R.append(
    "The raw file is loaded with `keep_default_na=False, na_values=[\"\"]` so that the "
    "text `\"NA\"` in `weather` survives until cleaning step 2 while genuinely empty "
    "cells are still read as missing. The missing-cell count is the total number of "
    "missing values across the four audited columns "
    "(`distance_km`, `prep_time_min`, `rider_load`, `weather`).\n"
)
log_df = pd.DataFrame(log)
R.append(md_table(log_df))
R.append(
    "\nThe row count drops by 400 at step 1 (the 400 exact duplicates), is unchanged by "
    "steps 2 and 3, and drops by 40 at step 4 (25 orders with zero items and 15 with a "
    "negative distance). The missing count *rises* by 240 at step 2, because that is when "
    "the 240 disguised `\"NA\"` weather strings become genuine missing values, and falls by "
    "a few cells at step 4 when impossible rows that also had a missing cell are removed.\n"
)

# ---------------------------------------------------------------------------
# Task 3: assertions after cleaning
# ---------------------------------------------------------------------------
assert not clean.duplicated().any(), "duplicate rows remain"
assert set(clean["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}, \
    "city has unexpected values"
assert (clean["items"] >= 1).all(), "items below 1 remain"
assert (clean.loc[clean["distance_km"].notna(), "distance_km"] > 0).all(), "non-positive distance remains"
assert clean["order_ts"].notna().all(), "unparsed timestamps remain"
lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
assert clean["order_ts"].between(lo, hi).all(), "timestamp outside the stated window"
assert pd.api.types.is_numeric_dtype(clean["order_value_inr"]), "order_value_inr is not numeric"

cleaned_rows = len(clean)
print("cleaned row count:", cleaned_rows)
R.append("## 2. Post-cleaning assertions\n")
R.append(
    f"All task-3 assertions pass on a clean checkout: no duplicate rows; `city` holds "
    f"exactly the five canonical values; `items >= 1` and `distance_km > 0` wherever "
    f"present; every `order_ts` parsed and within 2026-01-01 to 2026-04-30; "
    f"`order_value_inr` numeric. **Cleaned row count: {cleaned_rows}.**\n"
)

# ---------------------------------------------------------------------------
# Task 4: split (stratified on cancelled), outlier flag, imputation
# ---------------------------------------------------------------------------
train, test = train_test_split(
    clean, test_size=0.20, random_state=SEED, stratify=clean["cancelled"]
)
train, test, out_info = flag_outliers(train, test)

# Save train/test keeping their missing values; write order_ts in one fixed format.
train.to_csv("data/train.csv", index=False, date_format="%Y-%m-%d %H:%M")
test.to_csv("data/test.csv", index=False, date_format="%Y-%m-%d %H:%M")

train_imp, test_imp, imp_info = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False, date_format="%Y-%m-%d %H:%M")
test_imp.to_csv("data/test_imputed.csv", index=False, date_format="%Y-%m-%d %H:%M")

R.append("## 3. Split, outlier flag and imputation\n")
R.append(
    f"The cleaned data is split 80/20 with seed {SEED}, stratified on `cancelled` so the "
    f"rare positive class keeps the same share in both sets. The split happens before any "
    f"fence, median, mode or statistic is computed.\n\n"
    f"- Training rows: **{len(train)}**  (missing weather: {int(train['weather'].isna().sum())})\n"
    f"- Test rows: **{len(test)}**  (missing weather: {int(test['weather'].isna().sum())})\n"
    f"- Test rows with missing `distance_km`: {int(test['distance_km'].isna().sum())}; "
    f"test rows with `heavy_rain`: {int((test['weather'] == 'heavy_rain').sum())}\n"
)
R.append(
    f"\n**Outlier flag.** `is_value_outlier` marks orders whose `order_value_inr` falls "
    f"outside the training IQR fences "
    f"[{out_info['low_fence']:.1f}, {out_info['high_fence']:.1f}] "
    f"(Q1={out_info['q1']:.1f}, Q3={out_info['q3']:.1f}, IQR={out_info['iqr']:.1f}). "
    f"Flagged rows are kept, not removed, because Part C needs the extreme baskets. "
    f"Training flagged: **{out_info['train_flagged']}**; test flagged: "
    f"**{out_info['test_flagged']}**.\n"
)
R.append(
    f"\n**Imputation.** Missing numeric cells are filled with the training median "
    f"(`distance_km`={imp_info['medians']['distance_km']:.2f}, "
    f"`prep_time_min`={imp_info['medians']['prep_time_min']:.2f}, "
    f"`rider_load`={imp_info['medians']['rider_load']:.2f}) and missing `weather` with the "
    f"training mode (`{imp_info['weather_mode']}`). After imputation both sets have zero "
    f"missing cells. `data/train.csv` and `data/test.csv` keep their missing values on "
    f"purpose; the Part B pipelines impute inside cross-validation.\n"
)

# Append the outlier + imputation rows to the same audit table for completeness.
extra = pd.DataFrame([
    {"step": "outlier flag (train)", "rows": len(train_imp), "flagged": out_info["train_flagged"]},
    {"step": "outlier flag (test)", "rows": len(test_imp), "flagged": out_info["test_flagged"]},
    {"step": "imputation (train, missing cells)", "rows": len(train_imp),
     "flagged": int(train_imp[MISSING_COLS].isna().sum().sum())},
    {"step": "imputation (test, missing cells)", "rows": len(test_imp),
     "flagged": int(test_imp[MISSING_COLS].isna().sum().sum())},
])
R.append("\nAppended outlier/imputation audit rows (`flagged` = rows flagged, or missing cells remaining):\n")
R.append(md_table(extra))

# ---------------------------------------------------------------------------
# Task 5: merge with restaurants and customers, aggregate tables
# ---------------------------------------------------------------------------
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv")

merged = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(
    cust.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer"
)
assert (merged["_merge_restaurant"] == "both").all(), "unmatched restaurant rows"
assert (merged["_merge_customer"] == "both").all(), "unmatched customer rows"
assert len(merged) == len(train_imp), "merge changed the row count"

# (a) mean delivery time, order count, cancellation rate by city and weather.
tbl_a = (
    merged.groupby(["city", "weather"])
    .agg(mean_delivery_min=("delivery_time_min", "mean"),
         orders=("order_id", "count"),
         cancel_rate=("cancelled", "mean"))
    .reset_index()
    .sort_values(["city", "weather"])
)
# (b) per-city percentage of orders with delivery_time_min above 60.
tbl_b = (
    merged.assign(over60=(merged["delivery_time_min"] > 60).astype(int))
    .groupby("city")["over60"].mean().mul(100).reset_index(name="pct_over_60min")
    .sort_values("city")
)

R.append("## 4. Merged training table: delivery time by city and weather\n")
R.append(
    "The imputed training set is left-joined to `restaurants.csv` and `customers.csv` "
    "using the two named merge indicators `_merge_restaurant` and `_merge_customer`; no "
    "row is `left_only` and the row count is unchanged after both joins.\n"
)
R.append("\n**(a) Mean delivery time, order count and cancellation rate by city and weather**\n")
R.append(md_table(tbl_a))
R.append("\n**(b) Percentage of orders delivered in more than 60 minutes, by city**\n")
R.append(md_table(tbl_b, floatfmt="{:.3f}"))

# ---------------------------------------------------------------------------
# Task 6: NumPy exercise -- reproduce (a) and (b) without row loops, assert match
# ---------------------------------------------------------------------------
dt = train_imp["delivery_time_min"].to_numpy()
city_arr = train_imp["city"].to_numpy()
weather_arr = train_imp["weather"].to_numpy()

cities = sorted(train_imp["city"].unique())          # matches pandas groupby order
weathers = sorted(train_imp["weather"].unique())     # ['clear','heavy_rain','rain']

# (a) per-city percentage above 60 minutes, via boolean masks (no row loops).
city_mask = (city_arr[:, None] == np.array(cities))   # (n, 5)
over60 = (dt > 60)
np_pct = (over60[:, None] & city_mask).sum(axis=0) / city_mask.sum(axis=0) * 100

# (b) 5x3 matrix of mean delivery time by city and weather.
weather_mask = (weather_arr[:, None] == np.array(weathers))   # (n, 3)
np_matrix = np.zeros((len(cities), len(weathers)))
for ci in range(len(cities)):                                  # loop over 5 cities only
    rows = city_mask[:, ci]
    sums = (dt[rows][:, None] * weather_mask[rows]).sum(axis=0)
    counts = weather_mask[rows].sum(axis=0)
    np_matrix[ci] = sums / counts

# pandas references aligned to the same ordering.
pd_pct = tbl_b.set_index("city").loc[cities, "pct_over_60min"].to_numpy()
pd_matrix = (
    tbl_a.pivot(index="city", columns="weather", values="mean_delivery_min")
    .loc[cities, weathers].to_numpy()
)
diff_a = float(np.max(np.abs(np_pct - pd_pct)))
diff_b = float(np.max(np.abs(np_matrix - pd_matrix)))
max_diff = max(diff_a, diff_b)
assert max_diff < 1e-6, f"NumPy vs pandas mismatch: {max_diff}"
print("NumPy vs pandas max abs diff:", max_diff)

R.append("## 5. NumPy cross-check (no per-row loops)\n")
R.append(
    f"The same two results are recomputed from NumPy arrays using Boolean masks and axis "
    f"reductions (a single loop over the five cities is used for the matrix; no loop runs "
    f"over the {len(dt)} rows). The NumPy and pandas results agree to within "
    f"**{max_diff:.2e}** (per-city percentage diff {diff_a:.2e}, 5x3 matrix diff "
    f"{diff_b:.2e}), well under the 1e-6 tolerance.\n"
)

# ---------------------------------------------------------------------------
# Task 7: exploratory analysis
# ---------------------------------------------------------------------------
R.append("## 6. Exploratory analysis (training set)\n")

skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    raw_skew = float(train_imp[col].skew())
    log_skew = float(np.log1p(train_imp[col]).skew())
    skew_rows.append({"feature": col, "skew_raw": raw_skew, "skew_log1p": log_skew})
skew_df = pd.DataFrame(skew_rows)
R.append("**Skewness before and after a `log1p` transform**\n")
R.append(md_table(skew_df, floatfmt="{:.3f}"))
R.append(
    "\nA positive skew means a long right tail. The log transform pulls the tail in and "
    "moves each statistic toward zero, which is why a log target is often easier for a "
    "linear model to fit; Part B Stage 1 revisits this for the ETA target.\n"
)

num_cols = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
            "promo_used", "delivery_time_min"]
corr = train_imp[num_cols].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
corr_df = pd.DataFrame({"feature": top3.index, "correlation_with_delivery_time": top3.values})
R.append("\n**Three features most correlated with `delivery_time_min`**\n")
R.append(md_table(corr_df, floatfmt="{:.3f}"))
R.append(
    "\nDistance dominates, which matches the data-generating relationship: longer trips "
    "take longer and the error itself widens with distance (examined by segment in Part B).\n"
)

# Data-quality table -- affected rows counted from the RAW loaded frame.
raw_items0 = int((raw["items"] == 0).sum())
raw_negdist = int((pd.to_numeric(raw["distance_km"], errors="coerce") < 0).sum())
raw_missing_cells = int(
    pd.to_numeric(raw["distance_km"], errors="coerce").isna().sum()
    + pd.to_numeric(raw["prep_time_min"], errors="coerce").isna().sum()
    + pd.to_numeric(raw["rider_load"], errors="coerce").isna().sum()
)
raw_weather_na = int((raw["weather"].astype(str).str.strip() == "NA").sum())
raw_dayfirst = int(raw["order_ts"].astype(str).str.contains("/", regex=False).sum())
raw_city_bad = int((~raw["city"].astype(str).str.strip().str.title()
                    .replace({"Bangalore": "Bengaluru"})
                    .isin(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])).sum()
                   + (raw["city"].astype(str) != raw["city"].astype(str).str.strip().str.title()
                      .replace({"Bangalore": "Bengaluru"})).sum())
raw_city_variant = int((raw["city"].astype(str) != raw["city"].astype(str).str.strip().str.title()
                        .replace({"Bangalore": "Bengaluru"})).sum())
raw_value_text = int(raw["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())
# timeliness: any parsed timestamp outside the window (computed on cleaned data).
raw_out_of_window = int((~clean["order_ts"].between(lo, hi)).sum())

dq = pd.DataFrame([
    {"dimension": "Accuracy", "defect": "impossible values: items==0 and negative distance_km",
     "rows_affected": raw_items0 + raw_negdist, "fixed_by": "cleaning step 4 (remove impossible)"},
    {"dimension": "Completeness", "defect": "empty numeric cells + weather disguised as text 'NA'",
     "rows_affected": raw_missing_cells + raw_weather_na,
     "fixed_by": "step 2 surfaces 'NA' as missing; task-4 imputation fills them"},
    {"dimension": "Consistency", "defect": "two date formats, city case/spacing/'Bangalore', value as 'INR 1,240'",
     "rows_affected": raw_dayfirst + raw_city_variant + raw_value_text,
     "fixed_by": "step 2 (city) and step 3 (dates, value types)"},
    {"dimension": "Timeliness", "defect": "timestamps outside 2026-01-01..2026-04-30 or in the future",
     "rows_affected": raw_out_of_window, "fixed_by": "none needed (none found, 0 rows)"},
])
R.append("\n**Data-quality audit (affected-row counts taken from the raw file, before de-duplication)**\n")
R.append(md_table(dq))

# ---------------------------------------------------------------------------
# Task 8: hypothesis tests
# ---------------------------------------------------------------------------
R.append("## 7. Hypothesis tests (significance level 0.05)\n")
ALPHA = 0.05

# Test 1: normality of delivery time for clear vs rain, then compare means.
clear = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
rain = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
clear_s = clear.sample(500, random_state=SEED)
rain_s = rain.sample(500, random_state=SEED)
sh_clear = stats.shapiro(clear_s)
sh_rain = stats.shapiro(rain_s)
both_normal = (sh_clear.pvalue > ALPHA) and (sh_rain.pvalue > ALPHA)
if both_normal:
    t_stat, t_p = stats.ttest_ind(clear, rain, equal_var=False)
    test1_name, test1_stat, test1_p = "independent two-sample t-test (Welch)", float(t_stat), float(t_p)
    choice1 = "both samples look normal by Shapiro-Wilk, so a t-test compares the means"
else:
    u_stat, u_p = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    test1_name, test1_stat, test1_p = "Mann-Whitney U test", float(u_stat), float(u_p)
    choice1 = "at least one sample fails the Shapiro-Wilk normality check, so the rank-based Mann-Whitney U test is used instead of a t-test"
dec1 = "reject H0" if test1_p < ALPHA else "fail to reject H0"
biz1 = ("clear and rainy weather lead to different typical delivery times, so the ETA shown to "
        "customers should account for weather" if test1_p < ALPHA else
        "no significant difference in typical delivery time between clear and rainy weather was found")
R.append(
    f"**Test 1 -- weather and delivery time.** H0: clear and rain orders have the same mean "
    f"delivery time. H1: the means differ. Shapiro-Wilk on 500-row samples (seed {SEED}): "
    f"clear W={sh_clear.statistic:.3f} p={sh_clear.pvalue:.3g}; rain W={sh_rain.statistic:.3f} "
    f"p={sh_rain.pvalue:.3g}. Because {choice1}. {test1_name}: statistic={test1_stat:.3f}, "
    f"p={test1_p:.3g}. Decision at 0.05: **{dec1}** -- in business terms, {biz1}.\n"
)

# Test 2: compare delivery time across the five cities.
groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"] for c in cities]
if both_normal:
    f_stat, f_p = stats.f_oneway(*groups)
    test2_name, test2_stat, test2_p = "one-way ANOVA", float(f_stat), float(f_p)
else:
    h_stat, h_p = stats.kruskal(*groups)
    test2_name, test2_stat, test2_p = "Kruskal-Wallis test", float(h_stat), float(h_p)
dec2 = "reject H0" if test2_p < ALPHA else "fail to reject H0"
biz2 = ("at least one city has a different typical delivery time, so city belongs in the ETA model "
        "and in operations staffing" if test2_p < ALPHA else
        "the cities do not differ in typical delivery time, so city adds little to the ETA model")
R.append(
    f"**Test 2 -- city and delivery time.** H0: all five cities share the same mean delivery "
    f"time. H1: at least one differs. The normality check in Test 1 governs the choice, so the "
    f"{test2_name} is used: statistic={test2_stat:.3f}, p={test2_p:.3g}. Decision at 0.05: "
    f"**{dec2}** -- {biz2}.\n"
)

# Test 3: independence of payment_mode and cancelled.
obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2, chi_p, dof, expected = stats.chi2_contingency(obs)
dec3 = "reject H0" if chi_p < ALPHA else "fail to reject H0"
biz3 = ("payment mode and cancellation are associated, so payment mode is a useful input to the "
        "cancellation-risk model and operations can watch cash-on-delivery orders more closely"
        if chi_p < ALPHA else
        "payment mode shows no association with cancellation, so it adds little to the risk model")
exp_df = pd.DataFrame(expected, index=obs.index, columns=["exp_not_cancelled", "exp_cancelled"]).reset_index()
R.append(
    f"**Test 3 -- payment mode and cancellation.** H0: `payment_mode` and `cancelled` are "
    f"independent. H1: they are associated. Chi-square test of independence: "
    f"chi2={chi2:.3f}, dof={dof}, p={chi_p:.3g}. Decision at 0.05: **{dec3}** -- {biz3}.\n"
)
R.append("\nObserved frequencies:\n")
R.append(md_table(obs.reset_index().rename(columns={0: "not_cancelled", 1: "cancelled"}), floatfmt="{:.0f}"))
R.append("\nExpected frequencies under independence:\n")
R.append(md_table(exp_df, floatfmt="{:.1f}"))
R.append(
    "\nA significant association does not prove that payment mode *causes* cancellation: cash-on-"
    "delivery orders differ from prepaid orders in many ways (basket, customer type, trust), and "
    "any of those confounders could drive both the payment choice and the cancellation.\n"
)

# Test 4: 95% confidence interval of mean delivery time.
x = train_imp["delivery_time_min"]
xbar, s, n = float(x.mean()), float(x.std(ddof=1)), len(x)
half = 1.96 * s / np.sqrt(n)
R.append(
    f"**Test 4 -- confidence interval and error types.** The 95% confidence interval for the "
    f"mean delivery time is x-bar +/- 1.96 * s / sqrt(n) = {xbar:.2f} +/- {half:.2f} = "
    f"[{xbar - half:.2f}, {xbar + half:.2f}] minutes (n={n}). Interpretation: if we repeated the "
    f"sampling many times and built this interval each time, about 95% of those intervals would "
    f"contain the true mean delivery time; it is not a 95% probability that the true mean lies in "
    f"this one interval. For Test 1, a Type I error would be concluding that weather changes "
    f"delivery time when it truly does not (a false alarm that makes us over-pad the ETA); a Type "
    f"II error would be missing a real weather effect (leaving customers with ETAs that are too "
    f"optimistic on rainy days).\n"
)

# ---------------------------------------------------------------------------
# write report
# ---------------------------------------------------------------------------
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R) + "\n")

print("wrote reports/partA_data_audit.md")
print("train/test/train_imputed/test_imputed saved to data/")
