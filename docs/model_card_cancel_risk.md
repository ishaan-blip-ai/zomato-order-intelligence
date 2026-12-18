# Model Card -- Cancellation-Risk Classifier

**Intended use.** Flag orders at risk of cancellation at order time so operations can
proactively confirm them. A decision-support signal, not an automated cancellation.

**Training data.** The Part A training split (9568 orders), leak-free
`build_features` set (refund_issued and delivery_time_min excluded). Positive class
(cancelled) is ~6.5%.

**Metrics.** Test precision-recall AUC 0.337 (no-skill = positive rate
0.066); operated at the cost-optimal threshold 0.1
(costs: missed cancellation INR 120, false flag INR 15). By city at that threshold:

| city | selection_rate | tpr | fpr | precision |
| --- | --- | --- | --- | --- |
| Bengaluru | 0.1853 | 0.5758 | 0.1588 | 0.1979 |
| Delhi | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 0.1784 | 0.6897 | 0.1411 | 0.2632 |
| Mumbai | 0.2190 | 0.6552 | 0.1935 | 0.1652 |
| Pune | 0.1628 | 0.5366 | 0.1273 | 0.2857 |

**Limitations.** Weak, largely linear signal; few positives per city make per-segment
metrics noisy; threshold reflects the stated cost ratio and must be re-tuned if costs
change.

**Ethical considerations.** A false flag triggers an intrusive confirmation call; a
per-city selection-ratio check guards against disparate flagging. No protected
attributes are used directly.
