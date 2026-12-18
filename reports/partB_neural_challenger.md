# Part B Stage 3 -- Neural-Network Challenger (PyTorch)

Architecture: input (37 preprocessed features) -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1) logit (no BN/ReLU on the output). Linear layers use He (Kaiming) initialisation. Parameter count by formula **4737** equals `sum(p.numel())` **4737**.

## Training (per epoch)

Loss: BCE with logits, positive class weighted by the negative/positive ratio (14.28). Optimiser: Adam. Scheduler: ReduceLROnPlateau on validation PR-AUC. Early stopping on validation PR-AUC, patience 8, cap 60 epochs; stopped at epoch 23 (best PR-AUC 0.2781). The reloaded checkpoint reproduces the validation logits within 1e-6.

| epoch | train_loss | val_pr_auc | lr |
| --- | --- | --- | --- |
| 1 | 1.33746 | 0.17641 | 0.00100 |
| 2 | 1.14300 | 0.22252 | 0.00100 |
| 3 | 1.07875 | 0.24379 | 0.00100 |
| 4 | 1.03321 | 0.25445 | 0.00100 |
| 5 | 1.00188 | 0.26397 | 0.00100 |
| 6 | 0.98309 | 0.26905 | 0.00100 |
| 7 | 0.95905 | 0.26671 | 0.00100 |
| 8 | 0.93884 | 0.25998 | 0.00100 |
| 9 | 0.92027 | 0.26645 | 0.00100 |
| 10 | 0.90612 | 0.27062 | 0.00100 |
| 11 | 0.88864 | 0.26604 | 0.00100 |
| 12 | 0.87696 | 0.26741 | 0.00100 |
| 13 | 0.86047 | 0.26933 | 0.00100 |
| 14 | 0.85274 | 0.27198 | 0.00100 |
| 15 | 0.83596 | 0.27805 | 0.00100 |
| 16 | 0.82910 | 0.27122 | 0.00100 |
| 17 | 0.80399 | 0.27152 | 0.00100 |
| 18 | 0.79754 | 0.27329 | 0.00100 |
| 19 | 0.77844 | 0.27724 | 0.00100 |
| 20 | 0.76255 | 0.26881 | 0.00050 |
| 21 | 0.75153 | 0.26651 | 0.00050 |
| 22 | 0.74467 | 0.26708 | 0.00050 |
| 23 | 0.74263 | 0.27037 | 0.00050 |
## Comparison on the test set

| model | threshold | pr_auc | recall | precision | cost_inr_per_1000 |
| --- | --- | --- | --- | --- | --- |
| Stage 2 (served) | 0.1000 | 0.3375 | 0.5987 | 0.2176 | 5280.1003 |
| Neural MLP | 0.6600 | 0.3142 | 0.5223 | 0.2198 | 5587.3746 |

**Recommendation.** On operating cost the lower-cost option here is the Stage 2 model (Stage 2 INR 5280 vs MLP INR 5587 per 1000 orders), and their precision-recall AUCs are close (0.337 vs 0.314). The signal in this rare-event problem is weak and largely linear, so the extra capacity of the network buys little. Given comparable accuracy and cost, the Stage 2 model should be served: it is far more interpretable (SHAP and readable coefficients let operations justify each proactive call), trains and scores faster on CPU, and is simpler to monitor. The network is worth keeping as a challenger to re-evaluate if richer features or more data later widen the accuracy gap.

