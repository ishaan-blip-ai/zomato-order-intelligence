# Part E -- Serving, MLOps, Monitoring and Responsible AI

## 1. Release gates

Three gates (data-quality, model, output) each return pass/fail with reasons and the script exits non-zero on failure. The passing run exits 0; the deliberate failing run (one feature forced constant) exits 1 with named reasons (see the verification log). The 5% minority-share threshold is configurable and relaxed for a naturally rare event: cancellations are ~6.5% by design, so a hard floor far above that would wrongly block a legitimately imbalanced target.

## 2. API and packaging

`tests/api_checks.py` exits 0: all endpoints return 200 for valid input, an invalid body (items=0) returns 422, the API's ETA and cancel probability equal the offline pipeline within 1e-9 for five rows, and an injection attempt is refused. Both saved pipelines start with `build_features`, so serving uses the exact training feature code. The Dockerfile builds from a slim Python base, installs pinned requirements (CPU torch) before copying code, sets PYTHONPATH and runs Uvicorn on 0.0.0.0:8000.

## 3. Structured logging and monitoring

Each prediction writes one JSON line to `logs/predictions.jsonl` (gitignored) with timestamp, model version, endpoint, prediction, a confidence value and latency, and never the raw body or personal data. Over 200 simulated requests: counter {'total_predictions': 200, 'total_errors': 0}, flagged-gauge (last 100 cancel predictions) 0.360, latency **P50 19.26 ms, P95 26.50 ms, P99 30.54 ms**. The P99 matters more than the average because it captures the slow tail that users actually feel; a good mean can still hide unacceptable worst-case latency.

## 4. Drift detection

Reference = `data/train.csv`. **(a) vs the unshifted test set:**

| feature | ks_stat | ks_pvalue | psi | bins_used | flag | note |
| --- | --- | --- | --- | --- | --- | --- |
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift | model feature |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift | model feature |
| distance_km | 0.0142 | 0.8471 | 0.0031 | 10 | no drift | model feature |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift | not a model feature |
| rider_load | 0.0048 | 1.0000 | 0.0009 | 5 | no drift | not a model feature |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift | model feature |
| weather | nan | nan | 0.0007 | 4 | no drift | categorical (4 categories) |

**(b) vs a shifted set (distance_km + 4; heavy_rain forced to 25%):**

| feature | ks_stat | ks_pvalue | psi | bins_used | flag | note |
| --- | --- | --- | --- | --- | --- | --- |
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift | model feature |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift | model feature |
| distance_km | 0.6178 | 0.0000 | 4.8945 | 10 | significant drift | model feature |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift | not a model feature |
| rider_load | 0.0048 | 1.0000 | 0.0009 | 5 | no drift | not a model feature |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift | model feature |
| weather | nan | nan | 0.2326 | 4 | significant drift | categorical (4 categories) |

The shifted set shows significant drift for `distance_km` (PSI 4.895 > 0.2) and for `weather`, while the unshifted comparison has no feature above 0.2. Retraining rule: if any model-feature PSI exceeds 0.2 for two consecutive monitoring windows, or a KS test rejects at 0.01 with PSI in the monitor band, trigger a retraining and a fairness re-check before the new model is promoted.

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
| orders.csv | order_id | direct identifier | pseudonymise in logs |
| orders.csv | customer_id | direct identifier | do not store in logs |
| orders.csv | restaurant_id | quasi-identifier | retain (business key) |
| orders.csv | order_ts/city/items/order_value_inr/distance_km/prep_time_min/rider_load/weather/payment_mode/promo_used | quasi-identifier / non-identifying | retain aggregated |
| orders.csv | delivery_time_min/cancelled/refund_issued | non-identifying (outcome) | retain |
| restaurants.csv | restaurant_id | quasi-identifier | retain |
| restaurants.csv | cuisine/rating/avg_prep_min/price_tier | non-identifying | retain |
| customers.csv | customer_id | direct identifier | do not store in logs |
| customers.csv | city | quasi-identifier | retain aggregated |
| customers.csv | monthly_orders/avg_order_value_inr/promo_share/late_night_share | quasi-identifying behaviour | retain aggregated |
| interactions.csv | user_id | direct identifier (panel) | pseudonymise |
| interactions.csv | restaurant_id/rating | non-identifying | retain |
| tickets.csv | ticket_id | direct identifier | pseudonymise |
| tickets.csv | text | quasi-identifier (free text may contain PII) | scrub before storage |
| tickets.csv | category | non-identifying | retain |
| anomaly_truth.csv | order_id | direct identifier | internal only |
| help_center.json | doc_id/text | non-identifying (public policy) | retain |
| golden_set.json | question/expected_doc_id | non-identifying (test data) | retain |

Pseudonymisation replaces an identifier with a reversible token (re-linkable with a key held separately); anonymisation irreversibly removes the link so re-identification is not possible. Prediction logs store **no** identifiers at all here -- only the prediction, a confidence and latency -- which is stronger than pseudonymisation for an operational log that does not need to be re-linked to a customer.

### (iii) Human-oversight policy (bands from the Stage 2 cost sweep)

| band | rule | orders_per_1000 | cost_implication |
| --- | --- | --- | --- |
| no action | risk < 0.1 | 819 | no cost |
| proactive confirmation message | 0.1 <= risk < 0.5 | 172 | INR 15 confirmation call each |
| human support call | risk >= 0.5 | 8 | staffed support call (higher cost) |

The lower cut is the cost-optimal threshold (0.1); the upper cut (0.5) escalates the riskiest orders to a human. Volumes are per 1000 test orders.

