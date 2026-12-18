# Zomato Order Intelligence Platform

A single, reproducible, production-minded system for a food-delivery platform,
built end to end in one repository: a cleaned and audited order dataset; a
delivery-time (ETA) regressor; a cancellation-risk classifier with a neural
challenger; customer segmentation, anomaly detection and a restaurant
recommender; an LLM-powered support assistant with retrieval and guardrails; and
a served, containerised, monitored, fairness-checked API around all of it.

All data is **synthetic** and produced by `data/generate_data.py` (seed 2026).
This is a fictional exercise; no real Zomato data, policy or system is involved.

## Environment and the free-path choices made here

- **Python 3.12** in a virtual environment; install with `pip install -r requirements.txt`.
  The stack used here is NumPy 2.5.5 / pandas 3.1.2 / scikit-learn 1.10 / XGBoost 3.4.1 /
  PyTorch 2.16 (CPU) / Transformers 5.27 on Windows CPU (an RTX 3050 is present but all
  code runs on CPU).
- **LLM (triage, answers, judge):** local `Qwen/Qwen2.5-0.5B-Instruct` via Transformers on
  CPU. A deterministic stub with the same signatures is used automatically if the model
  cannot be loaded (`ASSISTANT_STUB=1` forces it); `app/assistant.llm_is_stub()` reports which.
  The LLM runs triage, answer generation and the judge; for any judge item whose JSON cannot
  be parsed it falls back to a deterministic overlap scorer (the fallback count, usually zero,
  is recorded in `reports/partD_support_assistant.md`).
- **Embeddings:** `all-MiniLM-L6-v2` (384-dim, normalised).
- **Cross-encoder re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Vector store:** ChromaDB, in-process with local persistence (`chroma_store/`, gitignored,
  rebuilt by `scripts/partD_build_index.py`).
- **Docker:** not installed on the build machine, so `docker build`/`run` were not executed;
  the Dockerfile is committed and the API was run locally with Uvicorn (see `docs/verification_log.md`).

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/        generate_data.py and all generated files; train/test and imputed splits; oos_questions.json; human_eval.json
src/         cleaning.py  features.py  reporting.py
scripts/     partA_clean_and_audit.py  partB_eta.py  partB_cancel.py  partB_neural.py
             partC_customer_intelligence.py  partD_build_index.py  partD_support_assistant.py
             partE_serving_and_responsible_ai.py
reports/     partA_data_audit.md  partB_eta_model.md  partB_cancel_risk.md  partB_neural_challenger.md
             partC_customer_intelligence.md  partD_support_assistant.md  partE_serving_and_responsible_ai.md
experiments/ experiment_log.csv  cancel_cost_sweep.csv
models/      eta_pipeline.joblib  cancel_pipeline.joblib  cancel_threshold.json  cancel_mlp.pt
prompts/     triage_zero_shot.txt  triage_few_shot.txt  rag_answer.txt  judge_rubric.txt
app/         main.py (FastAPI)  assistant.py
guardrails/  input_guard.py  output_guard.py
mlops/       pipeline_gates.py  monitoring.py  drift.py
tests/       api_checks.py
docs/        verification_log.md  model_card_eta.md  model_card_cancel_risk.md  decisions.md
logs/        predictions.jsonl (gitignored; written at runtime)
chroma_store/ persisted Chroma collection (gitignored; rebuilt on demand)
```

## Data dictionary

**`orders.csv`** (raw, deliberately dirty; the target tables of Part B)

| column | meaning |
| --- | --- |
| order_id | unique order identifier |
| customer_id | joins to `customers.csv` |
| restaurant_id | joins to `restaurants.csv` |
| order_ts | order time as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items in the order |
| order_value_inr | basket value in INR; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | `clear`, `rain`, `heavy_rain`, or the text `NA` (disguised missing) |
| payment_mode | `upi`, `card`, `cod`, `wallet` |
| promo_used | 0/1 |
| delivery_time_min | Part B Stage 1 target (ETA) |
| cancelled | 0/1, Part B Stage 2 target (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky; excluded from features) |

**Other files**

- `restaurants.csv` -- `restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3)`.
- `customers.csv` -- `customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share` (three hidden behavioural segments; used in Part C).
- `interactions.csv` -- `user_id, restaurant_id, rating (1-5)`; a separate rating panel whose `user_id` is **not** the `customer_id` of `customers.csv`.
- `tickets.csv` -- `ticket_id, text, category` (six categories).
- `help_center.json` -- 18 policy documents (`doc_id, text`).
- `golden_set.json` -- 16 questions with the `expected_doc_id` that answers each.
- `anomaly_truth.csv` -- `order_id` of the 120 orders with an injected abnormal basket (Part C scoring only).
- `oos_questions.json` -- 8 out-of-scope questions (Part D guard), written by us.
- `human_eval.json` -- 8 assistant answers + judge accuracy, with a `human_accuracy` field the student fills (Part D task 7).

## Reproduce everything (run from the repository root)

On Linux/macOS use `PYTHONPATH=. python ...`; on Windows PowerShell use
`$env:PYTHONPATH="."` once, then `python ...`.

| # | command | one-line result |
| --- | --- | --- |
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned row count: 11960` and `NumPy vs pandas max abs diff: ~1e-13` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `FINAL model: elasticnet; test RMSE 4.91` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `chosen approach: a_logreg_default; threshold 0.1` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `NN test PR-AUC ~0.31 cost ~5587; S2 PR-AUC ~0.34 cost ~5280` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `chosen K=3; CF global 1.19 item 1.02; top5 user1 [71,58,56,46,6]` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Chroma collection rebuilt: help_center | documents: 18` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `triage zero acc 0.920 few acc 0.900; chosen guard threshold 0.25; judge means ~4.1-4.4` |
| 9 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `[PASS] data_quality / model / output` (exit 0) |
| 10 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 11 | `PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py` | `gates pass exit 0; fail-demo exit 1; api_checks exit 0; latency P50/P95/P99 ~20/23/24 ms; shifted distance PSI 4.9; selection ratio 0.69` |

Steps 7-8 download the models on first run (cached afterwards). Step 8 writes
`data/human_eval.json`; the student grades its 8 answers, after which re-running
step 8 prints the human-vs-judge comparison.

## Run the API

```
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then `GET /health` returns `{"status":"ok"}`, `GET /info` lists model versions and
the feature list, `POST /predict/eta` and `POST /predict/cancel-risk` take an order
body (validated by Pydantic), and `POST /support/ask` runs the input guard, retrieval,
the similarity threshold guard and the output guard. A new engineer only needs
`pip install -r requirements.txt`, then step 7 (build the index) and the Uvicorn
command above.
