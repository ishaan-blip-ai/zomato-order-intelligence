# Model Card -- Delivery-Time (ETA) Regressor

**Intended use.** Predict the delivery time shown to a customer at order placement.
Not for billing, SLA penalties or staffing decisions on its own.

**Training data.** The Part A cleaned, imputed training split (9568 orders),
features engineered by `build_features` (distance, prep time, rider load, hour and
peak flag, weather, city, restaurant attributes and frequency). No post-outcome
columns are used.

**Metrics.** Test RMSE 4.91 min vs a mean-predictor baseline
14.75 min (a 66.7% reduction, meeting the
30% target). RMSE by city:

| city | rmse_min |
| --- | --- |
| Bengaluru | 4.694 |
| Delhi | 4.666 |
| Hyderabad | 4.923 |
| Mumbai | 4.812 |
| Pune | 5.452 |

Error also grows with distance and is largest on long trips and on the small
missing-distance group (full by-distance table in reports/partB_eta_model.md).

**Limitations.** Trained on synthetic data for one 4-month window; assumes prep time
and rider load are known at order time; least reliable on long-distance orders.

**Ethical considerations.** An over-optimistic ETA erodes trust; the estimate should be
shown with a buffer on long trips. No protected attributes are used as features.
