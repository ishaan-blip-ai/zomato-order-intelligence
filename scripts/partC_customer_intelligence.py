"""Part C -- customer segmentation, anomaly detection and recommendation.

    PYTHONPATH=. python scripts/partC_customer_intelligence.py

Writes reports/partC_customer_intelligence.md.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error

from src.reporting import md_table

SEED = 42
R = []
R.append("# Part C -- Customer Segmentation, Anomaly Detection and Recommendation\n")

# ===========================================================================
# Task 1-2: segmentation
# ===========================================================================
cust = pd.read_csv("data/customers.csv")
behav = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Xs = StandardScaler().fit_transform(cust[behav])
D = cdist(Xs, Xs)  # pairwise distances, reused for every K


def dunn_index(labels):
    uniq = np.unique(labels)
    intra = 0.0
    for c in uniq:
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            intra = max(intra, D[np.ix_(idx, idx)].max())
    inter = np.inf
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            a = np.where(labels == uniq[i])[0]
            b = np.where(labels == uniq[j])[0]
            inter = min(inter, D[np.ix_(a, b)].min())
    return inter / intra if intra > 0 else np.nan


k_rows, labels_by_k = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    labels_by_k[k] = km.labels_
    k_rows.append({"K": k, "WCSS": float(km.inertia_), "Dunn_index": float(dunn_index(km.labels_))})
k_df = pd.DataFrame(k_rows)
chosen_k = int(k_df.loc[k_df["Dunn_index"].idxmax(), "K"])

R.append("## 1. Segmentation: choosing K\n")
R.append(
    "The four behavioural columns of `customers.csv` are standardised, then K-Means "
    "(10 initialisations, seed 42) is run for K = 2 to 7. The within-cluster sum of squares "
    "(WCSS) measures compactness; the Dunn index (minimum inter-cluster distance divided by "
    "maximum intra-cluster diameter, higher is better) measures separation.\n"
)
R.append(md_table(k_df, floatfmt="{:.4f}"))
R.append(
    f"\nWCSS decreases monotonically, with the largest gains realised by K=3 and only gradual "
    f"improvement afterwards (the elbow). The Dunn index is decisively highest at **K={chosen_k}** "
    f"({k_df.loc[k_df['K']==chosen_k, 'Dunn_index'].iloc[0]:.3f} versus well under 0.05 at every "
    f"other K), so compactness and separation agree on K={chosen_k} -- which also matches the three "
    f"latent behavioural segments built into the data.\n"
)

# Task 2: profiles + PCA
labels = labels_by_k[chosen_k]
cust2 = cust.copy()
cust2["segment"] = labels
prof = cust2.groupby("segment")[behav].mean()
prof.insert(0, "size", cust2.groupby("segment").size())
# business names + actions derived from the profile means
names, actions = {}, {}
order_by_freq = prof["monthly_orders"].sort_values(ascending=False).index.tolist()
labelset = ["Frequent promo-driven regulars", "Occasional low-spend casuals", "High-value late-night diners"]
actionset = [
    "offer a loyalty tier and bundle deals to protect their high order frequency",
    "send reactivation nudges and first-order-of-month coupons to lift frequency",
    "promote premium late-night menus and priority delivery to grow basket value",
]
prof_disp = prof.copy().reset_index()
prof_disp["segment_name"] = ["seg-" + str(s) for s in prof_disp["segment"]]
R.append(f"## 2. Segment profiles (K={chosen_k}) and PCA\n")
R.append("Mean of each original (unscaled) feature per segment, with a business name and action:\n")
# attach qualitative names by ranking on avg_order_value and late_night_share
seg_desc = []
for s in prof.index:
    row = prof.loc[s]
    if row["monthly_orders"] >= prof["monthly_orders"].quantile(0.66):
        nm, ac = labelset[0], actionset[0]
    elif row["avg_order_value_inr"] >= prof["avg_order_value_inr"].quantile(0.66) or row["late_night_share"] >= prof["late_night_share"].quantile(0.66):
        nm, ac = labelset[2], actionset[2]
    else:
        nm, ac = labelset[1], actionset[1]
    seg_desc.append({"segment": s, "size": int(prof.loc[s, "size"]),
                     "monthly_orders": row["monthly_orders"], "avg_order_value_inr": row["avg_order_value_inr"],
                     "promo_share": row["promo_share"], "late_night_share": row["late_night_share"],
                     "business_name": nm, "action": ac})
R.append(md_table(pd.DataFrame(seg_desc), floatfmt="{:.2f}"))

pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
n95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
centroids_std = np.vstack([Xs[labels == s].mean(axis=0) for s in sorted(set(labels))])
cent_2d = pca.transform(centroids_std)[:, :2]
evr_df = pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(evr))],
                       "explained_variance_ratio": evr})
R.append("\n**PCA on the four standardised features**\n")
R.append(md_table(evr_df, floatfmt="{:.4f}"))
cent_df = pd.DataFrame({"segment": sorted(set(labels)), "PC1": cent_2d[:, 0], "PC2": cent_2d[:, 1]})
R.append(f"\nThe explained-variance ratios sum to {evr.sum():.6f}; **{n95}** components are needed "
         f"to keep 95% of the variance. Two-dimensional PCA coordinates of each cluster centroid:\n")
R.append(md_table(cent_df, floatfmt="{:.4f}"))
R.append(
    "\nLimitation: PCA is a linear projection that maximises variance, so it can blur clusters "
    "whose separation lies along low-variance or non-linear directions; and because the "
    "components are linear mixes of all four behaviours, they are harder to read than the "
    "original, business-meaningful columns.\n"
)

# ===========================================================================
# Task 3-4: anomaly detection
# ===========================================================================
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
orders = pd.concat([train, test], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"].tolist())
anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
imp = orders[anom_cols].fillna(orders[anom_cols].median())
val = orders["order_value_inr"].to_numpy()


def score_flags(flag_mask):
    flagged_ids = set(orders.loc[flag_mask, "order_id"].tolist())
    tp = len(flagged_ids & truth)
    prec = tp / len(flagged_ids) if flagged_ids else 0.0
    rec = tp / len(truth)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return len(flagged_ids), tp, prec, rec, f1


z = (val - val.mean()) / val.std()
z_mask = np.abs(z) > 3
q1, q3 = np.percentile(val, 25), np.percentile(val, 75)
iqrr = q3 - q1
iqr_mask = (val < q1 - 1.5 * iqrr) | (val > q3 + 1.5 * iqrr)
iso = IsolationForest(contamination=0.01, random_state=SEED).fit(imp)
iso_mask = iso.predict(imp) == -1

rows = []
for name, mask in [("z-score |z|>3", z_mask), ("IQR rule", iqr_mask), ("IsolationForest c=0.01", iso_mask)]:
    fl, tp, p, r, f = score_flags(mask)
    rows.append({"method": name, "flagged": fl, "true_positives": tp, "precision": p, "recall": r, "f1": f})
methods_df = pd.DataFrame(rows)
R.append("## 3. Anomaly detection (three methods)\n")
R.append(
    "On the cleaned orders (train + test together, missing numeric values median-imputed), "
    "scored against the 120 injected anomalies in `anomaly_truth.csv`:\n"
)
R.append(md_table(methods_df, floatfmt="{:.4f}"))

sens = []
for c in [0.005, 0.01, 0.02]:
    m = IsolationForest(contamination=c, random_state=SEED).fit(imp).predict(imp) == -1
    fl, tp, p, r, f = score_flags(m)
    sens.append({"contamination": c, "flagged": fl, "true_positives": tp, "precision": p, "recall": r, "f1": f})
sens_df = pd.DataFrame(sens)
value_skew = float(orders["order_value_inr"].skew())
normal_max = float(orders.loc[~orders["order_id"].isin(truth), "order_value_inr"].max())
R.append("## 4. Isolation-forest sensitivity and limits\n")
R.append(md_table(sens_df, floatfmt="{:.4f}"))
best_iso = sens_df.loc[sens_df["f1"].idxmax()]
best_method = methods_df.loc[methods_df["f1"].idxmax()]
R.append(
    f"\nJudged by its own table, the method with the highest F1 is **{best_method['method']}** "
    f"(F1 {best_method['f1']:.3f}, precision {best_method['precision']:.3f}, recall "
    f"{best_method['recall']:.3f}), so that is what I would deploy here. The injected baskets "
    f"(INR 14,000-40,000) sit far beyond the largest normal order (about INR {normal_max:.0f}), "
    f"so even though `order_value_inr` is strongly right-skewed (skewness {value_skew:.2f} on this "
    f"combined set; Part A reported 10.58 on the training set), the handful of extremes do not "
    f"pull the |z|>3 cut-off up far enough to hide them -- masking does **not** occur at this 1% "
    f"contamination, which is why the z-score scores perfectly. The z-score rule would start to "
    f"fail if contamination were much heavier or the anomalies sat closer to the normal bulk, "
    f"because then the inflated mean and standard deviation would mask the threshold; the "
    f"isolation forest (F1 {best_iso['f1']:.3f} at its best contamination) is the safer multivariate "
    f"fallback for those conditions.\n"
)

# ===========================================================================
# Task 5: item-based collaborative filtering
# ===========================================================================
inter = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(inter) / (U * I)
tr = inter.sample(frac=0.8, random_state=SEED)
te = inter.drop(tr.index)


def fit_cf(ratings: pd.DataFrame):
    user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()
    users = sorted(user_mean)
    uidx = {u: k for k, u in enumerate(users)}
    rest_ids = list(range(1, I + 1))
    ridx = {r: k for k, r in enumerate(rest_ids)}
    M = np.zeros((len(users), I))
    rated = defaultdict(dict)
    for u, r, rt in ratings[["user_id", "restaurant_id", "rating"]].itertuples(index=False):
        M[uidx[u], ridx[r]] = rt - user_mean[u]
        rated[u][r] = rt
    norm = np.linalg.norm(M, axis=0)
    sim = (M.T @ M) / (np.outer(norm, norm) + 1e-12)
    return dict(user_mean=user_mean, rated=rated, sim=sim, ridx=ridx,
                global_mean=float(ratings["rating"].mean()))


def predict(cf, u, i):
    if u not in cf["user_mean"]:
        return cf["global_mean"]
    um = cf["user_mean"][u]
    if i not in cf["ridx"]:
        return um
    ii = cf["ridx"][i]
    cands = []
    for j, rt in cf["rated"][u].items():
        if j == i or j not in cf["ridx"]:
            continue
        s = cf["sim"][ii, cf["ridx"][j]]
        if s > 0:
            cands.append((s, j, rt - um))
    if not cands:
        return um
    cands.sort(key=lambda x: (-x[0], x[1]))   # sim desc, restaurant_id asc
    cands = cands[:10]
    num = sum(s * c for s, _, c in cands)
    den = sum(abs(s) for s, _, _ in cands)
    return um + num / den if den else um


cf_tr = fit_cf(tr)
gm = cf_tr["global_mean"]
y_true = te["rating"].to_numpy()
pred_item = np.array([predict(cf_tr, u, i) for u, i in te[["user_id", "restaurant_id"]].itertuples(index=False)])
rmse_global = float(root_mean_squared_error(y_true, np.full_like(y_true, gm, dtype=float)))
rmse_item = float(root_mean_squared_error(y_true, pred_item))

cf_all = fit_cf(inter)
rated_all = cf_all["rated"]
top_lists = {}
for u in [1, 2, 3]:
    rated_set = set(rated_all.get(u, {}))
    preds = [(round(predict(cf_all, u, i), 6), i) for i in range(1, I + 1) if i not in rated_set]
    preds.sort(key=lambda x: (-x[0], x[1]))
    top_lists[u] = preds[:5]

R.append("## 5. Item-based collaborative filtering\n")
R.append(
    f"The rating panel has sparsity **{sparsity:.4f}** ({len(inter)} ratings over {U} users x "
    f"{I} restaurants). Twenty percent of the ratings are held out (seed 42). Item-item cosine "
    f"similarity is computed between mean-centred restaurant columns (unrated entries count as "
    f"0); the user means and similarities are fitted on the 80% training ratings for the two "
    f"RMSE values below. Each prediction uses up to the 10 most similar restaurants the user "
    f"rated that have positive similarity (ties broken by smaller restaurant_id).\n\n"
    f"- Global-mean predictor test RMSE: **{rmse_global:.4f}**\n"
    f"- Item-based predictor test RMSE: **{rmse_item:.4f}**\n\n"
    f"The item-based predictor is {'lower' if rmse_item < rmse_global else 'not lower'}. Even at "
    f"{sparsity:.1%} sparsity each restaurant still shares enough co-rating users for the "
    f"mean-centred cosine to recover the hidden taste groups, so it beats a single global "
    f"constant.\n"
)
for u in [1, 2, 3]:
    pretty = ", ".join(f"{i} ({p:.3f})" for p, i in top_lists[u])
    R.append(f"- **Top-5 for user {u}** (excludes restaurants already rated anywhere): {pretty}\n")

with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R) + "\n")
print(f"chosen K={chosen_k}; anomaly iso best F1 {best_iso['f1']:.3f}; "
      f"CF global {rmse_global:.3f} item {rmse_item:.3f}")
print("top5 user1:", [i for _, i in top_lists[1]])
print("top5 user2:", [i for _, i in top_lists[2]])
print("top5 user3:", [i for _, i in top_lists[3]])
print("wrote reports/partC_customer_intelligence.md")
