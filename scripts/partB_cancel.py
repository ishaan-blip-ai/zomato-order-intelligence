"""Part B Stage 2 -- cancellation-risk classifier for a rare positive class.

    PYTHONPATH=. python scripts/partB_cancel.py

Business costs: a missed cancellation (false negative) costs INR 120; a false
flag (false positive) costs INR 15. The threshold is chosen on training
out-of-fold probabilities only; the test set is used once for final figures.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

from src.features import (build_features, make_pipeline, make_preprocessor, compute_freq_counts)
from src.reporting import md_table, sha256_file

SEED = 42
TARGET = "cancelled"
FN_COST, FP_COST = 120, 15
R = []

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()
fc = compute_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

R.append("# Part B Stage 2 -- Cancellation-Risk Classifier\n")
R.append(
    "Costs: a missed cancellation (false negative) costs INR 120, a false flag (false "
    "positive) costs INR 15. The positive class is rare, so the headline metric is the "
    "precision-recall AUC and the operating threshold is chosen by expected cost. All choices "
    "use the training set only.\n"
)

# ---------------------------------------------------------------------------
# Task 9: framing + imbalance diagnostics
# ---------------------------------------------------------------------------
pos_rate_tr = float(y.mean())
pos_rate_te = float(y_test.mean())
dummy_acc = 1 - pos_rate_te
R.append("## 9. Framing and imbalance diagnostics\n")
R.append(
    f"Positive class = cancelled order. Training counts: {int((y==0).sum())} not-cancelled / "
    f"{int((y==1).sum())} cancelled (positive rate {pos_rate_tr:.4f}). Test counts: "
    f"{int((y_test==0).sum())} / {int((y_test==1).sum())} (positive rate {pos_rate_te:.4f}). "
    f"A 'never cancelled' dummy classifier scores accuracy **{dummy_acc:.4f}** yet is useless, "
    f"and a no-skill precision-recall AUC equals the positive rate (**{pos_rate_te:.4f}**). "
    f"Accuracy rewards always predicting the majority class, and ROC-AUC is dominated by the "
    f"many true negatives; the precision-recall AUC focuses on the rare positives we actually "
    f"care about, so it is the headline metric.\n"
)

# ---------------------------------------------------------------------------
# Task 10: leakage audit with evidence
# ---------------------------------------------------------------------------
leak_cols = ["refund_issued", "delivery_time_min", "distance_km", "rider_load"]
Xl_tr = SimpleImputer(strategy="median").fit_transform(train[leak_cols])
Xl_te = SimpleImputer(strategy="median").fit(train[leak_cols]).transform(test[leak_cols])
leak_lr = SkPipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])
leak_lr.fit(Xl_tr, y)
leak_auc = roc_auc_score(y_test, leak_lr.predict_proba(Xl_te)[:, 1])
R.append("## 10. Leakage audit with evidence\n")
R.append(
    f"A logistic regression that includes `refund_issued` and `delivery_time_min` reaches a "
    f"test ROC-AUC of **{leak_auc:.4f}** -- near perfect, because `refund_issued` is recorded "
    f"*after* the order outcome (almost every cancellation triggers a refund) and "
    f"`delivery_time_min` is unknown at order time. Both are removed; every model below uses the "
    f"leak-free `build_features` set. Added to the leakage register: `refund_issued` "
    f"(post-outcome) and `delivery_time_min` (unknown at order time). `prep_time_min` and "
    f"`rider_load` are kept, with the same order-time availability reasoning as Stage 1.\n"
)
_lk = pd.DataFrame([
    {"excluded_column": "refund_issued", "reason": "recorded after the order outcome; leaks the label"},
    {"excluded_column": "delivery_time_min", "reason": "the ETA, unknown at order placement time"},
    {"excluded_column": "order_id / customer_id", "reason": "identifiers with no order-time predictive signal"},
    {"excluded_column": "cancelled", "reason": "the Stage 2 target itself"},
])
R.append("\n**Leakage register (Stage 2)**\n")
R.append(md_table(_lk))
R.append("\n`prep_time_min` and `rider_load` are **kept**: both are known at order time (expected "
         "restaurant prep time and current rider queue).\n")

# ---------------------------------------------------------------------------
# Task 11: logistic regression, default and class-weighted
# ---------------------------------------------------------------------------
def metrics_at(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel()
    return cm, tn, fp, fn, tp, pred

lr_def = make_pipeline(LogisticRegression(max_iter=1000), fc, drop_first=True).fit(train, y)
proba_def = lr_def.predict_proba(test)[:, 1]
cm, tn, fp, fn, tp, pred = metrics_at(y_test, proba_def, 0.5)
# hand-computed metrics from confusion cells
p_hand = tp / (tp + fp) if (tp + fp) else 0.0
r_hand = tp / (tp + fn) if (tp + fn) else 0.0
f_hand = 2 * p_hand * r_hand / (p_hand + r_hand) if (p_hand + r_hand) else 0.0
p_lib, r_lib, f_lib = precision_score(y_test, pred), recall_score(y_test, pred), f1_score(y_test, pred)
assert abs(p_hand - p_lib) < 1e-9 and abs(r_hand - r_lib) < 1e-9 and abs(f_hand - f_lib) < 1e-9, \
    "hand-computed precision/recall/F1 disagree with sklearn"

lr_bal = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), fc, drop_first=True).fit(train, y)
proba_bal = lr_bal.predict_proba(test)[:, 1]
cm_b, tn_b, fp_b, fn_b, tp_b, pred_b = metrics_at(y_test, proba_bal, 0.5)

R.append("## 11. Logistic regression (default and class-weighted) at threshold 0.5\n")
R.append(
    f"**Default** confusion matrix [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]; precision "
    f"{p_lib:.4f}, recall {r_lib:.4f}, F1 {f_lib:.4f}. The hand-computed precision/recall/F1 "
    f"from the confusion cells match sklearn to within 1e-9. At the default 0.5 threshold the "
    f"model barely flags the rare class (recall is very low), which is exactly why a cost-based "
    f"threshold is needed.\n\n"
    f"**Class-weighted** confusion matrix [[TN={tn_b}, FP={fp_b}], [FN={fn_b}, TP={tp_b}]]; "
    f"precision {precision_score(y_test, pred_b):.4f}, recall {recall_score(y_test, pred_b):.4f}, "
    f"F1 {f1_score(y_test, pred_b):.4f}. Weighting the positive class trades precision for far "
    f"higher recall.\n"
)
five = test.head(5).copy()
five_proba = proba_def[:5]
five_tbl = pd.DataFrame({
    "order_id": five["order_id"].values,
    "pred_proba": five_proba,
    "class_at_0.5": (five_proba >= 0.5).astype(int),
})
R.append("\n**Predicted probability vs class label for five test orders (default model)**\n")
R.append(md_table(five_tbl, floatfmt="{:.4f}"))

# ---------------------------------------------------------------------------
# Task 12: five approaches, resampling inside the CV loop
# ---------------------------------------------------------------------------
pre = make_preprocessor(drop_first=True)
pre_tree = make_preprocessor(drop_first=False)
from sklearn.preprocessing import FunctionTransformer
feat = FunctionTransformer(build_features, kw_args={"freq_counts": fc}, validate=False)
feat_tree = FunctionTransformer(build_features, kw_args={"freq_counts": fc}, validate=False)
spw = float((y == 0).sum() / (y == 1).sum())

approaches = {
    "a_logreg_default": make_pipeline(LogisticRegression(max_iter=1000), fc, drop_first=True),
    "b_logreg_weighted": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), fc, drop_first=True),
    "c_logreg_smote": ImbPipeline([
        ("features", feat), ("preprocess", make_preprocessor(drop_first=True)),
        ("smote", SMOTE(random_state=SEED)), ("model", LogisticRegression(max_iter=1000)),
    ]),
    "d_rf_weighted": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1), fc, drop_first=False),
    "e_xgb_scalepos": make_pipeline(XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, scale_pos_weight=spw, random_state=SEED, n_jobs=-1, eval_metric="logloss"), fc, drop_first=False),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cmp_rows = []
for name, pipe in approaches.items():
    cv = cross_validate(pipe, train, y, cv=skf, scoring=scoring, n_jobs=-1)
    cmp_rows.append({
        "approach": name,
        "precision": cv["test_precision"].mean(), "recall": cv["test_recall"].mean(),
        "f1": cv["test_f1"].mean(), "pr_auc": cv["test_pr_auc"].mean(),
        "pr_auc_std": cv["test_pr_auc"].std(), "roc_auc": cv["test_roc_auc"].mean(),
    })
cmp_df = pd.DataFrame(cmp_rows)
best_row = cmp_df.loc[cmp_df["pr_auc"].idxmax()]
best_approach = best_row["approach"]
top2 = cmp_df.sort_values("pr_auc", ascending=False).head(2)
near_tie = (top2["pr_auc"].iloc[0] - top2["pr_auc"].iloc[1]) < best_row["pr_auc_std"]

R.append("## 12. Five approaches with resampling inside the CV loop\n")
R.append(
    "Stratified 5-fold CV (shuffle, seed 42, identical folds for every approach). Oversampling "
    "(SMOTE) runs inside each training fold only, through an `imblearn.pipeline.Pipeline` "
    "(`features -> preprocess -> SMOTE -> model`); the validation fold and the test set are "
    "never oversampled.\n"
)
R.append(md_table(cmp_df))
R.append(
    f"\nBest approach by mean CV precision-recall AUC: **{best_approach}** "
    f"(PR-AUC {best_row['pr_auc']:.4f}, fold std {best_row['pr_auc_std']:.4f}). "
    + (f"The top two approaches differ by less than one fold standard deviation, so this is a "
       f"near-tie; the stated criterion (highest mean PR-AUC) still selects {best_approach}.\n"
       if near_tie else "The top approach is clear of the second by more than one fold std.\n")
)

# ---------------------------------------------------------------------------
# Task 13: decision tree + pruning + root Gini
# ---------------------------------------------------------------------------
Xtr_tree = pre_tree.fit_transform(build_features(train, fc))
Xte_tree = pre_tree.transform(build_features(test, fc))
tree_names = list(pre_tree.get_feature_names_out())

tree_full = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_tree, y)
full_tr = average_precision_score(y, tree_full.predict_proba(Xtr_tree)[:, 1])
full_te = average_precision_score(y_test, tree_full.predict_proba(Xte_tree)[:, 1])
tree_pr = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED).fit(Xtr_tree, y)
pr_tr = average_precision_score(y, tree_pr.predict_proba(Xtr_tree)[:, 1])
pr_te = average_precision_score(y_test, tree_pr.predict_proba(Xte_tree)[:, 1])

p1 = y.mean()
root_gini_hand = 1 - p1**2 - (1 - p1)**2
root_gini_lib = float(tree_full.tree_.impurity[0])
assert abs(root_gini_hand - root_gini_lib) < 1e-9, "root Gini mismatch"

R.append("## 13. Interpretable decision tree and pruning\n")
R.append(
    f"Unpruned Gini tree: train PR-AUC {full_tr:.4f}, test PR-AUC {full_te:.4f} (a large "
    f"train-test gap of {full_tr - full_te:.4f} signals over-fitting). Pruned tree "
    f"(max_depth=4, min_samples_leaf=50): train PR-AUC {pr_tr:.4f}, test PR-AUC {pr_te:.4f} "
    f"(gap {pr_tr - pr_te:.4f}). Pruning shrinks the gap and generalises better. "
    f"Root Gini impurity by hand = 1 - {p1:.4f}^2 - {1-p1:.4f}^2 = **{root_gini_hand:.6f}**, "
    f"equal to the library's root impurity ({root_gini_lib:.6f}) within 1e-9.\n"
)
rules = export_text(tree_pr, feature_names=tree_names, max_depth=4)
R.append("\n**Pruned decision-tree rules (depth <= 4)**\n```\n" + rules + "```\n")

# ---------------------------------------------------------------------------
# Task 14: threshold tuning by business cost (chosen model)
# ---------------------------------------------------------------------------
chosen_pipe = approaches[best_approach]
oof = cross_val_predict(chosen_pipe, train, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
n_tr = len(y)
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = []
for t in thresholds:
    pred = (oof >= t).astype(int)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    costs.append((FN_COST * fn + FP_COST * fp) / n_tr * 1000)
costs = np.array(costs)
best_t = float(thresholds[int(costs.argmin())])
best_cost_tr = float(costs.min())
# Persist the OOF cost sweep so Part E can derive oversight bands from it.
pd.DataFrame({"threshold": thresholds, "cost_inr_per_1000": costs}).to_csv(
    "experiments/cancel_cost_sweep.csv", index=False)

chosen_pipe.fit(train, y)
proba_test = chosen_pipe.predict_proba(test)[:, 1]
def cost_per_1000(y_true, proba, t):
    pred = (proba >= t).astype(int)
    fn = int(((y_true == 1) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    cm = confusion_matrix(y_true, pred)
    return (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000, recall_score(y_true, pred), precision_score(y_true, pred, zero_division=0), cm

c_best, rec_best, prec_best, cm_best = cost_per_1000(y_test, proba_test, best_t)
c_half, rec_half, prec_half, cm_half = cost_per_1000(y_test, proba_test, 0.5)
json.dump({"threshold": best_t, "model": best_approach,
           "train_cost_inr_per_1000": round(best_cost_tr, 2),
           "fn_cost": FN_COST, "fp_cost": FP_COST},
          open("models/cancel_threshold.json", "w"), indent=2)

R.append("## 14. Threshold tuning by business cost\n")
R.append(
    f"Using out-of-fold training probabilities for the chosen model ({best_approach}), the cost "
    f"(120*FN + 15*FP per 1000 orders) is swept over thresholds 0.05-0.95. The minimum-cost "
    f"threshold is **{best_t}** (training cost INR {best_cost_tr:.2f} per 1000 orders). Applied "
    f"to the test set:\n\n"
    f"| threshold | cost INR/1000 | recall | precision | confusion [[TN,FP],[FN,TP]] |\n"
    f"| --- | --- | --- | --- | --- |\n"
    f"| {best_t} (chosen) | {c_best:.2f} | {rec_best:.4f} | {prec_best:.4f} | {cm_best.tolist()} |\n"
    f"| 0.50 | {c_half:.2f} | {rec_half:.4f} | {prec_half:.4f} | {cm_half.tolist()} |\n\n"
    f"The cost-optimal threshold saves INR {c_half - c_best:.2f} per 1000 orders versus 0.5 by "
    f"catching more cancellations (each missed one costs 8x a false flag). Saved to "
    f"`models/cancel_threshold.json`.\n"
)

# ---------------------------------------------------------------------------
# Task 15: SHAP on an XGBoost tree model
# ---------------------------------------------------------------------------
xgb_shap = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                         scale_pos_weight=spw, random_state=SEED, n_jobs=-1, eval_metric="logloss")
xgb_shap.fit(Xtr_tree, y)
explainer = shap.TreeExplainer(xgb_shap)
sv = explainer.shap_values(Xte_tree)
base_value = float(explainer.expected_value)
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=tree_names).sort_values(ascending=False).head(5)
R.append("## 15. SHAP explanation (XGBoost tree model)\n")
R.append("**Global importance: top-5 features by mean absolute SHAP value**\n")
R.append(md_table(pd.DataFrame({"feature": mean_abs.index, "mean_abs_shap": mean_abs.values}), floatfmt="{:.4f}"))

margins = xgb_shap.predict(Xte_tree, output_margin=True)
order_idx = {"highest risk": int(np.argmax(margins)),
             "near median": int(np.argsort(margins)[len(margins)//2]),
             "lowest risk": int(np.argmin(margins))}
RAW_COLS = ["city", "weather", "payment_mode", "distance_km", "order_value_inr",
            "rider_load", "prep_time_min", "items", "promo_used"]


def raw_phrase(name, row):
    if name.startswith("num__"):
        c = name[5:]
        return f"{c} = {row[c]}" if c in row else c
    rem = name[5:]
    for f in ["city", "weather", "payment_mode", "cuisine", "distance_band"]:
        if rem.startswith(f + "_"):
            return f"{f} = {row[f]}" if f in row else rem
    return name


R.append("\n**Local explanations for three test orders** (additivity checked against the raw log-odds margin)\n")
for label, idx in order_idx.items():
    row = test.iloc[idx]
    contrib = pd.Series(sv[idx], index=tree_names)
    top3 = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
    recon = base_value + sv[idx].sum()
    assert abs(recon - margins[idx]) < 1e-4, f"SHAP additivity failed for {label}"
    parts = ", ".join(f"{f} ({v:+.3f})" for f, v in top3.items())
    driver, dval = top3.index[0], top3.iloc[0]
    direction = "raised" if dval > 0 else "lowered"
    prob = 1 / (1 + np.exp(-margins[idx]))
    R.append(
        f"- **{label}** (order_id {int(row['order_id'])}, predicted risk {prob:.1%}): base "
        f"{base_value:.3f} + SHAP sum {sv[idx].sum():+.3f} = margin {recon:.3f} (matches the "
        f"model margin within 1e-4). Top contributions: {parts}. In plain terms, this order's "
        f"risk is {direction} mainly because {raw_phrase(driver, row)} "
        f"(distance {row['distance_km']} km, {row['payment_mode']} payment, value INR "
        f"{row['order_value_inr']:.0f}).\n"
    )

# ---------------------------------------------------------------------------
# Task 16: save chosen pipeline
# ---------------------------------------------------------------------------
joblib.dump(chosen_pipe, "models/cancel_pipeline.joblib", compress=3)
import os
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
cancel_hash = sha256_file("models/cancel_pipeline.joblib")
R.append("## 16. Saved artefact\n")
R.append(
    f"The chosen pipeline ({best_approach}, build_features first) is saved as "
    f"`models/cancel_pipeline.joblib` (**{size_mb:.2f} MB**). SHA-256 `{cancel_hash}`. The "
    f"threshold lives in `models/cancel_threshold.json`.\n"
)

with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R) + "\n")
print(f"chosen approach: {best_approach}; threshold {best_t}; "
      f"test cost/1000 {c_best:.2f}; model {size_mb:.2f} MB")
print("wrote reports/partB_cancel_risk.md")
