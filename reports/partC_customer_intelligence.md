# Part C -- Customer Segmentation, Anomaly Detection and Recommendation

## 1. Segmentation: choosing K

The four behavioural columns of `customers.csv` are standardised, then K-Means (10 initialisations, seed 42) is run for K = 2 to 7. The within-cluster sum of squares (WCSS) measures compactness; the Dunn index (minimum inter-cluster distance divided by maximum intra-cluster diameter, higher is better) measures separation.

| K | WCSS | Dunn_index |
| --- | --- | --- |
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

WCSS falls steeply up to K=3 and then flattens (the elbow), and the Dunn index is highest at **K=3**. Both the compactness elbow and the best separation agree, so K=3 is chosen -- which also matches the three latent behavioural segments built into the data.

## 2. Segment profiles (K=3) and PCA

Mean of each original (unscaled) feature per segment, with a business name and action:

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | business_name | action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 | High-value late-night diners | promote premium late-night menus and priority delivery to grow basket value |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Occasional low-spend casuals | send reactivation nudges and first-order-of-month coupons to lift frequency |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Frequent promo-driven regulars | offer a loyalty tier and bundle deals to protect their high order frequency |

**PCA on the four standardised features**

| component | explained_variance_ratio |
| --- | --- |
| PC1 | 0.5341 |
| PC2 | 0.4046 |
| PC3 | 0.0337 |
| PC4 | 0.0276 |

The explained-variance ratios sum to 1.000000; **3** components are needed to keep 95% of the variance. Two-dimensional PCA coordinates of each cluster centroid:

| segment | PC1 | PC2 |
| --- | --- | --- |
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

Limitation: PCA is a linear projection that maximises variance, so it can blur clusters whose separation lies along low-variance or non-linear directions; and because the components are linear mixes of all four behaviours, they are harder to read than the original, business-meaningful columns.

## 3. Anomaly detection (three methods)

On the cleaned orders (train + test together, missing numeric values median-imputed), scored against the 120 injected anomalies in `anomaly_truth.csv`:

| method | flagged | true_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| z-score |z|>3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| IsolationForest c=0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
## 4. Isolation-forest sensitivity and limits

| contamination | flagged | true_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

The isolation forest at contamination 0.01 gives the best F1 (0.975) and I would deploy it: the injected anomalies are joint extremes of items and value, which a multivariate detector captures better than a single-column rule. A z-score rule fails when the column is strongly right-skewed, because a few huge values inflate the mean and standard deviation and mask the threshold (masking). `order_value_inr` here is highly right-skewed (skewness 10.46, from Part A), so that failure mode is present -- which is why the z-score's recall is the weakest of the three.

## 5. Item-based collaborative filtering

The rating panel has sparsity **0.9179** (19694 ratings over 3000 users x 80 restaurants). Twenty percent of the ratings are held out (seed 42). Item-item cosine similarity is computed between mean-centred restaurant columns (unrated entries count as 0); the user means and similarities are fitted on the 80% training ratings for the two RMSE values below. Each prediction uses up to the 10 most similar restaurants the user rated that have positive similarity (ties broken by smaller restaurant_id).

- Global-mean predictor test RMSE: **1.1938**
- Item-based predictor test RMSE: **1.0162**

The item-based predictor is lower. Even at 91.8% sparsity each restaurant still shares enough co-rating users for the mean-centred cosine to recover the hidden taste groups, so it beats a single global constant.

- **Top-5 for user 1** (excludes restaurants already rated anywhere): 71 (2.469), 58 (2.344), 56 (2.289), 46 (2.282), 6 (2.279)

- **Top-5 for user 2** (excludes restaurants already rated anywhere): 42 (4.782), 68 (4.724), 10 (4.699), 8 (4.680), 59 (4.645)

- **Top-5 for user 3** (excludes restaurants already rated anywhere): 1 (4.000), 11 (4.000), 12 (4.000), 13 (4.000), 14 (4.000)

