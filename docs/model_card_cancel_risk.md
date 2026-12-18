# Model Card -- Cancellation-Risk Classifier

**Intended use.** Flag orders at risk of cancellation at order time so operations can
proactively confirm them. A decision-support signal, not an automated cancellation.

**Training data.** The Part A training split (9568 orders), leak-free
`build_features` set (refund_issued and delivery_time_min excluded). Positive class
(cancelled) is ~6.5%.

**Metrics.** Test precision-recall AUC 0.337 (no-skill = positive rate
0.066); operated at the cost-optimal threshold 0.1
(costs: missed cancellation INR 120, false flag INR 15). By-city fairness in
reports/partE_serving_and_responsible_ai.md.

**Limitations.** Weak, largely linear signal; few positives per city make per-segment
metrics noisy; threshold reflects the stated cost ratio and must be re-tuned if costs
change.

**Ethical considerations.** A false flag triggers an intrusive confirmation call; a
per-city selection-ratio check guards against disparate flagging. No protected
attributes are used directly.
