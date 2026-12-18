# Decision Records and Risk Register

## DR-1: Keep prep_time_min and rider_load as order-time features
**Context.** Both could be seen as only known later. **Decision.** Treat the restaurant's
expected prep time and the rider's current queue as available at order time, so both are
kept. **Consequence.** The serving API requires them in every request; the same decision
is applied consistently in Parts B and E.

## DR-2: Choose the cancellation threshold by expected business cost
**Context.** A 0.5 threshold almost never flags the rare class. **Decision.** Sweep
thresholds on training out-of-fold probabilities and minimise 120*FN + 15*FP, giving
threshold 0.1. **Consequence.** Higher recall at lower precision, which the cost ratio
justifies; the threshold is stored and must be re-tuned if costs change.

## DR-3: Serve the Stage 2 model, keep the neural network as a challenger
**Context.** The MLP did not beat the simpler model on cost or PR-AUC. **Decision.** Serve
the interpretable Stage 2 model. **Consequence.** Easier monitoring and SHAP explanations;
the MLP is retained to re-evaluate when richer features arrive.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Data drift (e.g. distance distribution shifts) | Medium | Medium | PSI/KS monitoring with a retraining rule |
| Unfair flagging across cities | Medium | High | Selection-ratio check; per-city threshold option |
| Training-serving skew | Low | High | Shared build_features embedded in the saved pipelines |
| PII leakage via logs or support answers | Low | High | No identifiers logged; output guard masks PII |
| Prompt injection in the assistant | Medium | Medium | Two-level input guard (keyword + model) |
