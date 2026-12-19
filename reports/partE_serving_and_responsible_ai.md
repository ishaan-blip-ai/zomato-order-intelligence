# Part E -- Serving, MLOps, Monitoring and Responsible AI

## 1. Release gates

Three gates (data-quality, model, output) each return pass/fail with reasons and the script exits non-zero on failure. The passing run exits 0; the deliberate failing run (one feature forced constant) exits 1 with named reasons (see the verification log). The 5% minority-share threshold is configurable and relaxed for a naturally rare event: cancellations are ~6.5% by design, so a hard floor far above that would wrongly block a legitimately imbalanced target.

## 2. API and packaging

`tests/api_checks.py` exits 0: all endpoints return 200 for valid input, an invalid body (items=0) returns 422, the API's ETA and cancel probability equal the offline pipeline within 1e-9 for five rows, and an injection attempt is refused. Both saved pipelines start with `build_features`, so serving uses the exact training feature code. The Dockerfile builds from a slim Python base, installs pinned requirements (CPU torch) before copying code, sets PYTHONPATH and runs Uvicorn on 0.0.0.0:8000.

## 3. Structured logging and monitoring

Each prediction writes one JSON line to `logs/predictions.jsonl` (gitignored) with timestamp, model version, endpoint, prediction, a confidence value and latency, and never the raw body or personal data. Over 200 simulated requests: counter {'total_predictions': 200, 'total_errors': 0}, flagged-gauge (last 100 cancel predictions) 0.360, latency **P50 6.59 ms, P95 7.31 ms, P99 7.54 ms**. The P99 matters more than the average because it captures the slow tail that users actually feel; a good mean can still hide unacceptable worst-case latency.

## 4. Drift detection

Reference = `data/train.csv`. **(a) vs the unshifted test set:**

| feature | ks_stat | ks_pvalue | psi | bins_used | flag | note |
| --- | --- | --- | --- | --- | --- | --- |
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift | model feature |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift | model feature |
| distance_km | 0.0142 | 0.8471 | 0.0031 | 10 | no drift | model feature |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift | model feature |
| rider_load | 0.0048 | 1.0000 | 0.0009 | 5 | no drift | model feature |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift | model feature |
| weather | nan | nan | 0.0007 | 4 | no drift | categorical (4 categories) |

**(b) vs a shifted set (distance_km + 4; heavy_rain forced to 25%):**

| feature | ks_stat | ks_pvalue | psi | bins_used | flag | note |
| --- | --- | --- | --- | --- | --- | --- |
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift | model feature |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift | model feature |
| distance_km | 0.6178 | 0.0000 | 4.8945 | 10 | significant drift | model feature |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift | model feature |
| rider_load | 0.0048 | 1.0000 | 0.0009 | 5 | no drift | model feature |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift | model feature |
| weather | nan | nan | 0.2326 | 4 | significant drift | categorical (4 categories) |

The shifted set shows significant drift (PSI > 0.2) for: `distance_km`, `weather` (`distance_km` PSI 4.895), while the unshifted comparison has no feature above 0.2. Retraining rule: if any model-feature PSI exceeds 0.2 for two consecutive monitoring windows, or a KS test rejects at 0.01 with PSI in the monitor band, trigger a retraining and a fairness re-check before the new model is promoted.

## 5. Responsible AI
### (i) Fairness by city (at the cost-optimal threshold)

| city | selection_rate | tpr | fpr | precision | positives |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 0.1853 | 0.5758 | 0.1588 | 0.1979 | 33 |
| Delhi | 0.1511 | 0.5600 | 0.1271 | 0.2059 | 25 |
| Hyderabad | 0.1784 | 0.6897 | 0.1411 | 0.2632 | 29 |
| Mumbai | 0.2190 | 0.6552 | 0.1935 | 0.1652 | 29 |
| Pune | 0.1628 | 0.5366 | 0.1273 | 0.2857 | 41 |

Demographic-parity difference 0.0679; equal-opportunity (TPR) difference 0.1531; selection ratio (min/max) 0.6899 (below 0.80 -- flagged). These rates rest on few positives per city (see the positives column), so differences are noisy. One mitigation is a per-city threshold calibrated to equalise selection rates; the trade-off is a more complex, harder-to-audit policy and a small rise in total expected cost.

### (ii) Privacy classification of every data column/key

| file | column_or_key | classification | decision |
| --- | --- | --- | --- |
| orders.csv | order_id | direct identifier | pseudonymise; never in logs |
| orders.csv | customer_id | direct identifier | do not store in logs |
| orders.csv | restaurant_id | quasi-identifier | retain (business key) |
| orders.csv | order_ts | quasi-identifier | retain; coarsen if externalised |
| orders.csv | city | quasi-identifier | retain aggregated |
| orders.csv | items | non-identifying | retain |
| orders.csv | order_value_inr | quasi-identifier | retain aggregated |
| orders.csv | distance_km | quasi-identifier | retain aggregated |
| orders.csv | prep_time_min | non-identifying | retain |
| orders.csv | rider_load | non-identifying | retain |
| orders.csv | weather | non-identifying | retain |
| orders.csv | payment_mode | quasi-identifier | retain aggregated |
| orders.csv | promo_used | non-identifying | retain |
| orders.csv | delivery_time_min | non-identifying (outcome) | retain |
| orders.csv | cancelled | non-identifying (label) | retain |
| orders.csv | refund_issued | non-identifying (outcome) | retain; excluded from features |
| restaurants.csv | restaurant_id | quasi-identifier | retain |
| restaurants.csv | cuisine | non-identifying | retain |
| restaurants.csv | rating | non-identifying | retain |
| restaurants.csv | avg_prep_min | non-identifying | retain |
| restaurants.csv | price_tier | non-identifying | retain |
| customers.csv | customer_id | direct identifier | do not store in logs |
| customers.csv | city | quasi-identifier | retain aggregated |
| customers.csv | monthly_orders | quasi-identifying behaviour | retain aggregated |
| customers.csv | avg_order_value_inr | quasi-identifying behaviour | retain aggregated |
| customers.csv | promo_share | quasi-identifying behaviour | retain aggregated |
| customers.csv | late_night_share | quasi-identifying behaviour | retain aggregated |
| interactions.csv | user_id | direct identifier (panel) | pseudonymise |
| interactions.csv | restaurant_id | non-identifying | retain |
| interactions.csv | rating | non-identifying | retain |
| tickets.csv | ticket_id | direct identifier | pseudonymise |
| tickets.csv | text | quasi-identifier (free text may contain PII) | scrub before storage |
| tickets.csv | category | non-identifying | retain |
| anomaly_truth.csv | order_id | direct identifier | internal use only |
| help_center.json | doc_id | non-identifying (public policy) | retain |
| help_center.json | text | non-identifying (public policy) | retain |
| golden_set.json | question | non-identifying (test data) | retain |
| golden_set.json | expected_doc_id | non-identifying (test data) | retain |
| oos_questions.json | question | non-identifying (test data) | retain |
| oos_questions.json | type | non-identifying (test data) | retain |
| human_eval.json | question | non-identifying (test data) | retain |
| human_eval.json | assistant_answer | non-identifying (model output) | retain |
| human_eval.json | judge_accuracy | non-identifying (eval score) | retain |
| human_eval.json | human_accuracy | non-identifying (eval score) | retain |
| train.csv | (all columns) | derived split of orders.csv | inherit orders.csv classification; is_value_outlier is a non-identifying flag |
| test.csv | (all columns) | derived split of orders.csv | inherit orders.csv classification; is_value_outlier is a non-identifying flag |
| train_imputed.csv | (all columns) | derived split of orders.csv | inherit orders.csv classification; is_value_outlier is a non-identifying flag |
| test_imputed.csv | (all columns) | derived split of orders.csv | inherit orders.csv classification; is_value_outlier is a non-identifying flag |

Pseudonymisation replaces an identifier with a reversible token (re-linkable with a key held separately); anonymisation irreversibly removes the link so re-identification is not possible. Prediction logs store **no** identifiers at all here -- only the prediction, a confidence and latency -- which is stronger than pseudonymisation for an operational log that does not need to be re-linked to a customer.

### (iii) Human-oversight policy (bands from the Stage 2 cost sweep)

| band | rule | orders_per_1000 | cost_inr_per_1000 |
| --- | --- | --- | --- |
| no action | risk < 0.10 | 819 | 0 |
| proactive confirmation message | 0.10 <= risk < 0.39 | 162 | 2433 |
| human support call | risk >= 0.39 | 18 | 18 staffed calls (higher unit cost) |

The lower cut (0.10) is the cost-minimising threshold read directly from `experiments/cancel_cost_sweep.csv`; the upper cut (0.39) is the 90th percentile of predicted risk among flagged orders, so only the clearest ~10% of flagged cases escalate to a human. Each proactive confirmation costs INR 15 (the Stage 2 false-positive cost); human calls are staffed and cost more per order, so the band is kept small. Volumes are per 1000 test orders.

