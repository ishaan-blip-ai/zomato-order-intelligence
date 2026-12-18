# Part B Stage 1 -- Delivery-Time (ETA) Regression

Every number below is printed by `scripts/partB_eta.py`. The test set is evaluated exactly once, for the single chosen model; model selection, tuning and the k/penalty choices all use the training set only.

## 1. Problem framing and baseline

**Target** `delivery_time_min` (minutes). **Type** supervised regression. **Success metric** RMSE in minutes. **Baseline** predicts the training-set mean (53.92 min) for every order; its test RMSE is **14.75 min** (a reporting figure only). **Success criterion:** the final model must cut test RMSE by at least 30%, i.e. to <= 10.32 min.

## 2. Features, leakage register and design-matrix rank

`build_features` joins restaurants.csv, extracts `hour` and a peak-hour flag (19-21), encodes the hour cyclically (sine/cosine), frequency-encodes `restaurant_id` from training counts, and adds a `distance_km x rain` interaction and a binned `distance_band`. It is the first step of every saved pipeline through `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, so the counts (which use no target) are pickled with the model and never recomputed from request data.

For the linear family, categoricals use `drop='first'`; with an intercept column the design matrix has **rank 33 of 33** columns, i.e. full column rank, so the coefficients are identifiable. Tree models keep the full one-hot encoding.


**Leakage register**

| excluded_column | reason |
| --- | --- |
| order_id | row identifier, carries no predictive signal and would leak row order |
| cancelled | Stage 2 target; unknown when the ETA is shown |
| refund_issued | recorded only after the order outcome; pure leakage |
| delivery_time_min | the ETA target itself |
| customer_id | identifier; customer behaviour is not joined for the ETA model |

`prep_time_min` and `rider_load` are **kept**: at the moment the estimate is shown the platform already has an expected kitchen prep time for the restaurant and the rider's current queue length, so both are available at order time. Part E's serving feature list follows this decision.

## 3. Linear regression and k-nearest-neighbours

**KNN: 5-fold cross-validated RMSE per k**

| k | cv_rmse_mean | cv_rmse_std |
| --- | --- | --- |
| 3 | 7.754 | 0.178 |
| 5 | 7.355 | 0.200 |
| 7 | 7.210 | 0.264 |
| 9 | 7.143 | 0.244 |
| 11 | 7.113 | 0.234 |
| 13 | 7.118 | 0.233 |
| 15 | 7.111 | 0.232 |
| 17 | 7.118 | 0.239 |
| 19 | 7.117 | 0.246 |
| 21 | 7.129 | 0.240 |
| 23 | 7.144 | 0.240 |
| 25 | 7.164 | 0.237 |
| 27 | 7.173 | 0.241 |
| 29 | 7.188 | 0.243 |
| 31 | 7.208 | 0.233 |

Lowest CV RMSE at **k = 15** (7.111 min).


**Linear regression: three largest coefficients (by absolute value)**

| feature | std_coefficient_min | interpretation |
| --- | --- | --- |
| cat__weather_heavy_rain | 13.928 | +13.93 min for weather_heavy_rain vs the 'clear' baseline |
| num__distance_km | 11.133 | +4.11 min per unit of distance_km |
| cat__weather_rain | 5.861 | +5.86 min for weather_rain vs the 'clear' baseline |

Numeric features are standardised, so each numeric coefficient is the change in minutes for a one-standard-deviation increase; a one-hot coefficient is the difference in minutes from that variable's dropped baseline category (for example `weather` relative to `clear`). Distance is the dominant driver, as expected.

## 4. Regularisation (Ridge, Lasso, ElasticNet)

**Cross-validated RMSE across the penalty grid**

| alpha | ridge_cv_rmse | lasso_cv_rmse | enet_cv_rmse |
| --- | --- | --- | --- |
| 0.0010 | 4.7819 | 4.7886 | 4.7888 |
| 0.0032 | 4.7819 | 4.7876 | 4.7882 |
| 0.0100 | 4.7819 | 4.7856 | 4.7902 |
| 0.0316 | 4.7819 | 4.7877 | 4.8210 |
| 0.1000 | 4.7819 | 4.8460 | 5.0041 |
| 0.3162 | 4.7819 | 5.2062 | 5.4326 |
| 1.0000 | 4.7818 | 5.9901 | 6.4570 |
| 3.1623 | 4.7819 | 8.3215 | 9.5406 |
| 10.0000 | 4.7828 | 13.5043 | 13.6941 |
| 31.6228 | 4.7923 | 14.5578 | 14.5578 |
| 100.0000 | 4.8518 | 14.5578 | 14.5578 |
| 316.2278 | 5.0523 | 14.5578 | 14.5578 |
| 1000.0000 | 5.4526 | 14.5578 | 14.5578 |

Penalty strengths are chosen by cross-validation over a 13-point logarithmic grid (1e-3 to 1e3). Chosen alphas: Ridge=1, Lasso=0.01, ElasticNet=0.003162 (l1_ratio=0.8).

Lasso sets **8** coefficient(s) exactly to zero: num__items, num__hour_sin, num__hour_cos, num__price_tier, cat__city_Mumbai, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza. Lasso's L1 penalty has a corner at zero so it can drop a feature entirely; Ridge's L2 penalty only shrinks coefficients smoothly toward zero and never exactly to it. A zeroed one-hot dummy means that category is indistinguishable from the baseline category for this target.

## 5. Tree ensembles

Random forest (300 trees, min_samples_leaf=5) fit on the 80% part of the ETA validation split: **OOB R^2 = 0.868**, R^2 on the 20% validation split = 0.865 (test R^2 = 0.865, a reporting figure). The OOB and validation R^2 are close, which indicates the forest is not over-fitting. XGBoost with early stopping on the same validation split stopped at **best iteration 87** (early stopping is used only for this one validation-split fit, never inside a cross-validated estimator).


**Random-forest top-5 features: impurity vs permutation importance**

| impurity_feature | impurity | permutation_feature | permutation_drop_rmse |
| --- | --- | --- | --- |
| num__distance_km | 0.656 | num__distance_km | 10.228 |
| num__prep_time_min | 0.149 | num__prep_time_min | 3.362 |
| num__dist_x_rain | 0.058 | num__dist_x_rain | 1.590 |
| num__rider_load | 0.027 | num__rider_load | 0.755 |
| num__peak_hour | 0.023 | num__peak_hour | 0.722 |

Impurity importance can inflate high-cardinality or continuous splits even when they add little out-of-sample signal, whereas permutation importance measures the actual loss in validation RMSE when a feature is shuffled; the two can therefore disagree in their lower ranks.

## 6. Validation protocol, tuning and experiment tracking

`experiments/experiment_log.csv` holds **26 runs**: seven single-model candidates, a 13-point exhaustive Ridge grid search, and the top five configurations of a 20-sample randomised XGBoost search. `data_version` is the SHA-256 of `data/train.csv` (`074f6298b4c02ca6...`). `val_rmse` is the RMSE on the ETA validation split for a fit on the other 80%. Test metrics appear in exactly one `FINAL` row. No `early_stopping_rounds` is set on any cross-validated estimator.

The chosen model is **elasticnet** (lowest CV RMSE 4.781). Its test RMSE is **4.9137 min**, MAE 3.5439 min, R^2 0.889. Against the 14.75 min baseline that is a **66.7% reduction**, which meets the 30% target.

## 7. Residual and segment analysis (test set)

Residual (actual - predicted) mean **-0.037 min**, standard deviation **4.914 min**. A near-zero mean shows the estimate is unbiased on average.


**RMSE by city**

| city | n | rmse_min |
| --- | --- | --- |
| Bengaluru | 518 | 4.694 |
| Delhi | 450 | 4.666 |
| Hyderabad | 426 | 4.923 |
| Mumbai | 525 | 4.812 |
| Pune | 473 | 5.452 |

**RMSE by distance band** (cut points 3 km and 7 km; missing-distance rows reported separately)

| distance_band | n | rmse_min | resid_std |
| --- | --- | --- | --- |
| short [0.0,3.0) | 943 | 3.600 | 3.600 |
| medium [3.0,7.0) | 1027 | 4.188 | 4.188 |
| long [7.0,inf) | 331 | 5.567 | 5.565 |
| distance missing | 91 | 13.770 | 13.751 |

The residual spread widens from short to long trips (short resid-std 3.60 vs long 5.56 min), matching the generator's distance-scaled noise. In business terms a typical estimate is off by about 3.5 minutes; because long trips are least reliable, the app should show a wider ETA window (or a small buffer) on long-distance orders. The model is least reliable on long trips and on the small missing-distance segment, where distance was imputed to the median.

## 8. Saved artefact

The final pipeline is saved as `models/eta_pipeline.joblib` (**0.00 MB**, under the 25 MB limit; `compress=3`). SHA-256: `62c16d2258dfe4d23b47a79716fffd0b941a85b025067d50432dec3e06a6097a`. Reloaded, it predicts the first five test rows as [49.7, 57.0, 58.7, 35.2, 58.4] minutes. A model file must never be loaded from an untrusted source: joblib/pickle can execute arbitrary code on load.

