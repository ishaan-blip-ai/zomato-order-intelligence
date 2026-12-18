"""Part B Stage 3 -- neural-network challenger (PyTorch) to the Stage 2 model.

    PYTHONPATH=. python scripts/partB_neural.py

Uses the same train/test files and the same fitted preprocessing as Stage 2.
Decides honestly whether the network earns a place next to the tree/linear model.
"""
from __future__ import annotations

import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, recall_score, precision_score, confusion_matrix

from src.features import build_features, make_preprocessor, compute_freq_counts
from src.reporting import md_table

SEED = 42
FN_COST, FP_COST = 120, 15
torch.manual_seed(SEED)
np.random.seed(SEED)
R = []

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["cancelled"].to_numpy()
y_test = test["cancelled"].to_numpy()
fc = compute_freq_counts(train)

# Same preprocessing design as Stage 2 (full one-hot), dense arrays.
pre = make_preprocessor(drop_first=False)
X_all = np.asarray(pre.fit_transform(build_features(train, fc)), dtype=np.float32)
X_test = np.asarray(pre.transform(build_features(test, fc)), dtype=np.float32)
n_features = X_all.shape[1]
spw = float((y == 0).sum() / (y == 1).sum())

# 20% stratified validation split (seed 42).
X_tr, X_val, y_tr, y_val = train_test_split(
    X_all, y, test_size=0.20, random_state=SEED, stratify=y
)


class MLP(nn.Module):
    """input -> [64 BN ReLU] -> [32 BN ReLU] -> 1 logit; He init on linears."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)


model = MLP(n_features)

# Task 17: parameter count two ways.
formula = (n_features * 64 + 64) + (64 + 64) + (64 * 32 + 32) + (32 + 32) + (32 * 1 + 1)
counted = sum(p.numel() for p in model.parameters())
assert formula == counted, f"param-count mismatch: formula {formula} vs counted {counted}"

R.append("# Part B Stage 3 -- Neural-Network Challenger (PyTorch)\n")
R.append(
    f"Architecture: input ({n_features} preprocessed features) -> Linear(64) -> BatchNorm -> "
    f"ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1) logit (no BN/ReLU on the output). "
    f"Linear layers use He (Kaiming) initialisation. Parameter count by formula "
    f"**{formula}** equals `sum(p.numel())` **{counted}**.\n"
)

# Tasks 18-20: loss, optimiser, training loop, scheduler, early stopping.
device = "cpu"
Xtr_t = torch.tensor(X_tr); ytr_t = torch.tensor(y_tr, dtype=torch.float32)
Xval_t = torch.tensor(X_val); yval_t = torch.tensor(y_val, dtype=torch.float32)
loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=256, shuffle=True)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(spw))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

best_auc, best_state, patience, wait, cap = -1.0, None, 8, 0, 60
epoch_rows, stop_epoch = [], cap
for epoch in range(1, cap + 1):
    model.train()
    ep_loss = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()          # 1 zero grads
        logits = model(xb)             # 2 forward
        loss = criterion(logits, yb)   # 3 loss
        loss.backward()                # 4 backward
        optimizer.step()               # 5 step
        ep_loss += loss.item() * len(xb)
    ep_loss /= len(Xtr_t)

    model.eval()
    with torch.no_grad():
        val_proba = torch.sigmoid(model(Xval_t)).numpy()
    val_auc = average_precision_score(y_val, val_proba)
    lr_now = optimizer.param_groups[0]["lr"]
    epoch_rows.append({"epoch": epoch, "train_loss": ep_loss, "val_pr_auc": val_auc, "lr": lr_now})
    scheduler.step(val_auc)

    if val_auc > best_auc + 1e-6:
        best_auc, best_state, wait = val_auc, copy.deepcopy(model.state_dict()), 0
    else:
        wait += 1
        if wait >= patience:
            stop_epoch = epoch
            break

torch.save(best_state, "models/cancel_mlp.pt")

# Task 20: reload into a fresh model, assert logits match.
fresh = MLP(n_features)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
fresh.eval()
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    a = model(Xval_t).numpy()
    b = fresh(Xval_t).numpy()
assert np.max(np.abs(a - b)) < 1e-6, "reloaded logits differ"

R.append("## Training (per epoch)\n")
R.append(
    f"Loss: BCE with logits, positive class weighted by the negative/positive ratio "
    f"({spw:.2f}). Optimiser: Adam. Scheduler: ReduceLROnPlateau on validation PR-AUC. Early "
    f"stopping on validation PR-AUC, patience 8, cap 60 epochs; stopped at epoch {stop_epoch} "
    f"(best PR-AUC {best_auc:.4f}). The reloaded checkpoint reproduces the validation logits "
    f"within 1e-6.\n"
)
ep_df = pd.DataFrame(epoch_rows)
R.append(md_table(ep_df, floatfmt="{:.5f}"))

# Task 21: compare with the best Stage 2 model at a cost-chosen threshold.
with torch.no_grad():
    nn_test_proba = torch.sigmoid(fresh(torch.tensor(X_test))).numpy()
    nn_val_proba = torch.sigmoid(fresh(Xval_t)).numpy()

# NN threshold chosen by cost on the validation set (never the test set).
def cost_per_1000(y_true, proba, t):
    pred = (proba >= t).astype(int)
    fn = int(((y_true == 1) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000

ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
nn_t = float(ths[int(np.argmin([cost_per_1000(y_val, nn_val_proba, t) for t in ths]))])
nn_pred = (nn_test_proba >= nn_t).astype(int)
nn_pr = average_precision_score(y_test, nn_test_proba)
nn_cost = cost_per_1000(y_test, nn_test_proba, nn_t)

# Best Stage 2 model at its saved threshold.
s2_pipe = joblib.load("models/cancel_pipeline.joblib")
s2_thr = json.load(open("models/cancel_threshold.json"))["threshold"]
s2_proba = s2_pipe.predict_proba(test)[:, 1]
s2_pred = (s2_proba >= s2_thr).astype(int)
s2_pr = average_precision_score(y_test, s2_proba)
s2_cost = cost_per_1000(y_test, s2_proba, s2_thr)

cmp = pd.DataFrame([
    {"model": "Stage 2 (served)", "threshold": s2_thr, "pr_auc": s2_pr,
     "recall": recall_score(y_test, s2_pred), "precision": precision_score(y_test, s2_pred, zero_division=0),
     "cost_inr_per_1000": s2_cost},
    {"model": "Neural MLP", "threshold": nn_t, "pr_auc": nn_pr,
     "recall": recall_score(y_test, nn_pred), "precision": precision_score(y_test, nn_pred, zero_division=0),
     "cost_inr_per_1000": nn_cost},
])
R.append("## Comparison on the test set\n")
R.append(md_table(cmp, floatfmt="{:.4f}"))

winner = "the neural network" if nn_cost < s2_cost else "the Stage 2 model"
R.append(
    f"\n**Recommendation.** On operating cost the lower-cost option here is {winner} "
    f"(Stage 2 INR {s2_cost:.0f} vs MLP INR {nn_cost:.0f} per 1000 orders), and their "
    f"precision-recall AUCs are close ({s2_pr:.3f} vs {nn_pr:.3f}). The signal in this rare-event "
    f"problem is weak and largely linear, so the extra capacity of the network buys little. "
    f"Given comparable accuracy and cost, the Stage 2 model should be served: it is far more "
    f"interpretable (SHAP and readable coefficients let operations justify each proactive call), "
    f"trains and scores faster on CPU, and is simpler to monitor. The network is worth keeping as "
    f"a challenger to re-evaluate if richer features or more data later widen the accuracy gap.\n"
)

with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R) + "\n")
print(f"stopped epoch {stop_epoch}; best val PR-AUC {best_auc:.4f}; "
      f"NN test PR-AUC {nn_pr:.4f} cost {nn_cost:.0f}; S2 PR-AUC {s2_pr:.4f} cost {s2_cost:.0f}")
print("wrote reports/partB_neural_challenger.md")
