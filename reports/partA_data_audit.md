# Part A -- Data Foundation and Statistical Audit

This report is generated end to end by `scripts/partA_clean_and_audit.py`. Every figure below is printed by that script, so a grader can reproduce each number by re-running it. All statistics are learned from the training split only; the held-out test files are saved but never read to compute any value here.

## 1. Cleaning-step audit log

The raw file is loaded with `keep_default_na=False, na_values=[""]` so that the text `"NA"` in `weather` survives until cleaning step 2 while genuinely empty cells are still read as missing. The missing-cell count is the total number of missing values across the four audited columns (`distance_km`, `prep_time_min`, `rider_load`, `weather`).

| step | rows | missing_cells |
| --- | --- | --- |
| raw (loaded) | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible | 11960 | 1437 |

The row count drops by 400 at step 1 (the 400 exact duplicates), is unchanged by steps 2 and 3, and drops by 40 at step 4 (25 orders with zero items and 15 with a negative distance). The missing count *rises* by 240 at step 2, because that is when the 240 disguised `"NA"` weather strings become genuine missing values, and falls by a few cells at step 4 when impossible rows that also had a missing cell are removed.

## 2. Post-cleaning assertions

All task-3 assertions pass on a clean checkout: no duplicate rows; `city` holds exactly the five canonical values; `items >= 1` and `distance_km > 0` wherever present; every `order_ts` parsed and within 2026-01-01 to 2026-04-30; `order_value_inr` numeric. **Cleaned row count: 11960.**

## 3. Split, outlier flag and imputation

The cleaned data is split 80/20 with seed 42, stratified on `cancelled` so the rare positive class keeps the same share in both sets. The split happens before any fence, median, mode or statistic is computed.

- Training rows: **9568**  (missing weather: 193)
- Test rows: **2392**  (missing weather: 46)
- Test rows with missing `distance_km`: 91; test rows with `heavy_rain`: 184


**Outlier flag.** `is_value_outlier` marks orders whose `order_value_inr` falls outside the training IQR fences [-589.0, 2059.0] (Q1=404.0, Q3=1066.0, IQR=662.0). Flagged rows are kept, not removed, because Part C needs the extreme baskets. Training flagged: **124**; test flagged: **30**.


**Imputation.** Missing numeric cells are filled with the training median (`distance_km`=3.56, `prep_time_min`=18.20, `rider_load`=2.00) and missing `weather` with the training mode (`clear`). After imputation both sets have zero missing cells. `data/train.csv` and `data/test.csv` keep their missing values on purpose; the Part B pipelines impute inside cross-validation.


Appended outlier/imputation audit rows (`flagged` = rows flagged, or missing cells remaining):

| step | rows | flagged |
| --- | --- | --- |
| outlier flag (train) | 9568 | 124 |
| outlier flag (test) | 2392 | 30 |
| imputation (train, missing cells) | 9568 | 0 |
| imputation (test, missing cells) | 2392 | 0 |
## 4. Merged training table: delivery time by city and weather

The imputed training set is left-joined to `restaurants.csv` and `customers.csv` using the two named merge indicators `_merge_restaurant` and `_merge_customer`; no row is `left_only` and the row count is unchanged after both joins.


**(a) Mean delivery time, order count and cancellation rate by city and weather**

| city | weather | mean_delivery_min | orders | cancel_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

**(b) Percentage of orders delivered in more than 60 minutes, by city**

| city | pct_over_60min |
| --- | --- |
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |
## 5. NumPy cross-check (no per-row loops)

The same two results are recomputed from NumPy arrays using Boolean masks and axis reductions (a single loop over the five cities is used for the matrix; no loop runs over the 9568 rows). The NumPy and pandas results agree to within **1.07e-13** (per-city percentage diff 0.00e+00, 5x3 matrix diff 1.07e-13), well under the 1e-6 tolerance.

## 6. Exploratory analysis (training set)

**Skewness before and after a `log1p` transform**

| feature | skew_raw | skew_log1p |
| --- | --- | --- |
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.578 | 0.674 |

A positive skew means a long right tail. The log transform pulls the tail in and moves each statistic toward zero, which is why a log target is often easier for a linear model to fit; Part B Stage 1 revisits this for the ETA target.


**Three features most correlated with `delivery_time_min`**

| feature | correlation_with_delivery_time |
| --- | --- |
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

Distance dominates, which matches the data-generating relationship: longer trips take longer and the error itself widens with distance (examined by segment in Part B).


**Data-quality audit (affected-row counts taken from the raw file, before de-duplication)**

| dimension | defect | rows_affected | fixed_by |
| --- | --- | --- | --- |
| Accuracy | impossible values: items==0 and negative distance_km | 40 | cleaning step 4 (remove impossible) |
| Completeness | empty numeric cells + weather disguised as text 'NA' | 1491 | step 2 surfaces 'NA' as missing; task-4 imputation fills them |
| Consistency | two date formats, city case/spacing/'Bangalore', value as 'INR 1,240' | 5219 | step 2 (city) and step 3 (dates, value types) |
| Timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | 0 | none needed (none found, 0 rows) |
## 7. Hypothesis tests (significance level 0.05)

**Test 1 -- weather and delivery time.** H0: clear and rain orders have the same mean delivery time. H1: the means differ. Shapiro-Wilk on 500-row samples (seed 42): clear W=0.966 p=2.17e-09; rain W=0.982 p=9.23e-06. Because at least one sample fails the Shapiro-Wilk normality check, so the rank-based Mann-Whitney U test is used instead of a t-test. Mann-Whitney U test: statistic=5216525.000, p=3.27e-65. Decision at 0.05: **reject H0** -- in business terms, clear and rainy weather lead to different typical delivery times, so the ETA shown to customers should account for weather.

**Test 2 -- city and delivery time.** H0: all five cities share the same mean delivery time. H1: at least one differs. The normality check in Test 1 governs the choice, so the Kruskal-Wallis test is used: statistic=2.994, p=0.559. Decision at 0.05: **fail to reject H0** -- the cities do not differ in typical delivery time, so city adds little to the ETA model.

**Test 3 -- payment mode and cancellation.** H0: `payment_mode` and `cancelled` are independent. H1: they are associated. Chi-square test of independence: chi2=182.225, dof=3, p=2.92e-39. Decision at 0.05: **reject H0** -- payment mode and cancellation are associated, so payment mode is a useful input to the cancellation-risk model and operations can watch cash-on-delivery orders more closely.


Observed frequencies:

| payment_mode | not_cancelled | cancelled |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | exp_not_cancelled | exp_cancelled |
| --- | --- | --- |
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

A significant association does not prove that payment mode *causes* cancellation: cash-on-delivery orders differ from prepaid orders in many ways (basket, customer type, trust), and any of those confounders could drive both the payment choice and the cancellation.

**Test 4 -- confidence interval and error types.** The 95% confidence interval for the mean delivery time is x-bar +/- 1.96 * s / sqrt(n) = 53.92 +/- 0.29 = [53.62, 54.21] minutes (n=9568). Interpretation: if we repeated the sampling many times and built this interval each time, about 95% of those intervals would contain the true mean delivery time; it is not a 95% probability that the true mean lies in this one interval. For Test 1, a Type I error would be concluding that weather changes delivery time when it truly does not (a false alarm that makes us over-pad the ETA); a Type II error would be missing a real weather effect (leaving customers with ETAs that are too optimistic on rainy days).

