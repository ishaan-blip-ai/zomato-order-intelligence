# Part B Stage 2 -- Cancellation-Risk Classifier

Costs: a missed cancellation (false negative) costs INR 120, a false flag (false positive) costs INR 15. The positive class is rare, so the headline metric is the precision-recall AUC and the operating threshold is chosen by expected cost. All choices use the training set only.

## 9. Framing and imbalance diagnostics

Positive class = cancelled order. Training counts: 8942 not-cancelled / 626 cancelled (positive rate 0.0654). Test counts: 2235 / 157 (positive rate 0.0656). A 'never cancelled' dummy classifier scores accuracy **0.9344** yet is useless, and a no-skill precision-recall AUC equals the positive rate (**0.0656**). Accuracy rewards always predicting the majority class, and ROC-AUC is dominated by the many true negatives; the precision-recall AUC focuses on the rare positives we actually care about, so it is the headline metric.

## 10. Leakage audit with evidence

A logistic regression that includes `refund_issued` and `delivery_time_min` reaches a test ROC-AUC of **0.9977** -- near perfect, because `refund_issued` is recorded *after* the order outcome (almost every cancellation triggers a refund) and `delivery_time_min` is unknown at order time. Both are removed; every model below uses the leak-free `build_features` set. Added to the leakage register: `refund_issued` (post-outcome) and `delivery_time_min` (unknown at order time). `prep_time_min` and `rider_load` are kept, with the same order-time availability reasoning as Stage 1.


**Leakage register (Stage 2)**

| excluded_column | reason |
| --- | --- |
| refund_issued | recorded after the order outcome; leaks the label |
| delivery_time_min | the ETA, unknown at order placement time |
| order_id / customer_id | identifiers with no order-time predictive signal |
| cancelled | the Stage 2 target itself |

`prep_time_min` and `rider_load` are **kept**: both are known at order time (expected restaurant prep time and current rider queue).

## 11. Logistic regression (default and class-weighted) at threshold 0.5

**Default** confusion matrix [[TN=2228, FP=7], [FN=144, TP=13]]; precision 0.6500, recall 0.0828, F1 0.1469. The hand-computed precision/recall/F1 from the confusion cells match sklearn to within 1e-9. At the default 0.5 threshold the model barely flags the rare class (recall is very low), which is exactly why a cost-based threshold is needed.

**Class-weighted** confusion matrix [[TN=1655, FP=580], [FN=42, TP=115]]; precision 0.1655, recall 0.7325, F1 0.2700. Weighting the positive class trades precision for far higher recall.


**Predicted probability vs class label for five test orders (default model)**

| order_id | pred_proba | class_at_0.5 |
| --- | --- | --- |
| 100376 | 0.0195 | 0 |
| 105045 | 0.2038 | 0 |
| 105272 | 0.0115 | 0 |
| 104708 | 0.0072 | 0 |
| 101619 | 0.5288 | 1 |
## 12. Five approaches with resampling inside the CV loop

Stratified 5-fold CV (shuffle, seed 42, identical folds for every approach). Oversampling (SMOTE) runs inside each training fold only, through an `imblearn.pipeline.Pipeline` (`features -> preprocess -> SMOTE -> model`); the validation fold and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | pr_auc_std | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| a_logreg_default | 0.4885 | 0.0479 | 0.0867 | 0.2632 | 0.0351 | 0.7794 |
| b_logreg_weighted | 0.1528 | 0.6870 | 0.2499 | 0.2498 | 0.0293 | 0.7768 |
| c_logreg_smote | 0.1562 | 0.6918 | 0.2547 | 0.2503 | 0.0297 | 0.7746 |
| d_rf_weighted | 0.2411 | 0.3947 | 0.2989 | 0.2506 | 0.0334 | 0.7707 |
| e_xgb_scalepos | 0.2318 | 0.2748 | 0.2506 | 0.2021 | 0.0259 | 0.7221 |

Best approach by mean CV precision-recall AUC: **a_logreg_default** (PR-AUC 0.2632, fold std 0.0351). The top two approaches differ by less than one fold standard deviation, so this is a near-tie; the stated criterion (highest mean PR-AUC) still selects a_logreg_default.

## 13. Interpretable decision tree and pruning

Unpruned Gini tree: train PR-AUC 1.0000, test PR-AUC 0.0774 (a large train-test gap of 0.9226 signals over-fitting). Pruned tree (max_depth=4, min_samples_leaf=50): train PR-AUC 0.2033, test PR-AUC 0.2041 (gap -0.0008). Pruning shrinks the gap and generalises better. Root Gini impurity by hand = 1 - 0.0654^2 - 0.9346^2 = **0.122292**, equal to the library's root impurity (0.122292) within 1e-9.


**Pruned decision-tree rules (depth <= 4)**
```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## 14. Threshold tuning by business cost

Using out-of-fold training probabilities for the chosen model (a_logreg_default), the cost (120*FN + 15*FP per 1000 orders) is swept over thresholds 0.05-0.95. The minimum-cost threshold is **0.1** (training cost INR 5664.19 per 1000 orders). Applied to the test set:

| threshold | cost INR/1000 | recall | precision | confusion [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- |
| 0.1 (chosen) | 5280.10 | 0.5987 | 0.2176 | [[1897, 338], [63, 94]] |
| 0.50 | 7267.98 | 0.0828 | 0.6500 | [[2228, 7], [144, 13]] |

The cost-optimal threshold saves INR 1987.88 per 1000 orders versus 0.5 by catching more cancellations (each missed one costs 8x a false flag). Saved to `models/cancel_threshold.json`.

## 15. SHAP explanation (XGBoost tree model)

**Global importance: top-5 features by mean absolute SHAP value**

| feature | mean_abs_shap |
| --- | --- |
| num__distance_km | 0.6408 |
| num__order_value_inr | 0.6319 |
| num__rider_load | 0.5721 |
| cat__payment_mode_cod | 0.4422 |
| num__avg_prep_min | 0.2975 |

**Local explanations for three test orders** (additivity checked against the raw log-odds margin)

- **highest risk** (order_id 101619, predicted risk 98.7%): base -0.007 + SHAP sum +4.303 = margin 4.297 (matches the model margin within 1e-4). Top contributions: num__rider_load (+3.381), cat__payment_mode_cod (+1.686), num__avg_prep_min (+0.312). In plain terms, this order's risk is raised mainly because rider_load = 7.0 (distance 1.74 km, cod payment, value INR 1070).

- **near median** (order_id 109512, predicted risk 8.9%): base -0.007 + SHAP sum -2.324 = margin -2.331 (matches the model margin within 1e-4). Top contributions: num__order_value_inr (-0.652), num__rider_load (-0.416), cat__payment_mode_cod (-0.330). In plain terms, this order's risk is lowered mainly because order_value_inr = 654.0 (distance 7.33 km, card payment, value INR 654).

- **lowest risk** (order_id 102353, predicted risk 0.0%): base -0.007 + SHAP sum -8.500 = margin -8.507 (matches the model margin within 1e-4). Top contributions: num__order_value_inr (-3.347), num__avg_prep_min (-1.814), num__restaurant_freq (-0.674). In plain terms, this order's risk is lowered mainly because order_value_inr = 198.0 (distance 13.06 km, upi payment, value INR 198).

## 16. Saved artefact

The chosen pipeline (a_logreg_default, build_features first) is saved as `models/cancel_pipeline.joblib` (**0.00 MB**). SHA-256 `8d62dab1b9150ef92409f8b28e8cf079edb7382f313348d2cbde5093750588d1`. The threshold lives in `models/cancel_threshold.json`.

