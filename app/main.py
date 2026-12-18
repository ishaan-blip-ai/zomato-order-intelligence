"""Part E -- FastAPI service around the Part B models and the Part D assistant.

    PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

Both saved pipelines embed build_features as their first step, so the service
uses the exact training-time feature code (no training-serving skew). Models are
loaded once at start-up. Every prediction writes one JSON line to
logs/predictions.jsonl (gitignored) with no raw request body or personal data.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.reporting import sha256_file
from mlops import monitoring

MODELS = {}
LOG_PATH = os.path.join("logs", "predictions.jsonl")


def _log(endpoint: str, prediction, confidence: float, model_version: str, latency_ms: float):
    os.makedirs("logs", exist_ok=True)
    rec = {"timestamp": datetime.now(timezone.utc).isoformat(), "endpoint": endpoint,
           "model_version": model_version, "prediction": prediction,
           "confidence": (round(float(confidence), 4) if confidence is not None else None),
           "latency_ms": round(latency_ms, 2)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    monitoring.record(endpoint, prediction, confidence, latency_ms)


@asynccontextmanager
async def lifespan(app: FastAPI):
    MODELS["eta"] = joblib.load("models/eta_pipeline.joblib")
    MODELS["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    MODELS["threshold"] = json.load(open("models/cancel_threshold.json"))["threshold"]
    MODELS["guard_threshold"] = (json.load(open("models/guard_threshold.json"))["threshold"]
                                 if os.path.exists("models/guard_threshold.json") else 0.35)
    MODELS["eta_version"] = sha256_file("models/eta_pipeline.joblib")[:12]
    MODELS["cancel_version"] = sha256_file("models/cancel_pipeline.joblib")[:12]
    yield
    MODELS.clear()


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


class OrderFeatures(BaseModel):
    order_ts: str = Field(examples=["2026-02-14 20:15"])
    restaurant_id: int
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)
    customer_id: Optional[int] = None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()])


class AskRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"message": "Zomato Order Intelligence API. See /info and /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES
    return {
        "models": {"eta": "eta_pipeline.joblib", "cancel_risk": "cancel_pipeline.joblib"},
        "versions": {"eta": MODELS["eta_version"], "cancel_risk": MODELS["cancel_version"]},
        "cancel_threshold": MODELS["threshold"],
        "feature_list": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    }


@app.post("/predict/eta")
def predict_eta(order: OrderFeatures):
    t0 = time.perf_counter()
    eta = float(MODELS["eta"].predict(order.to_frame())[0])
    ms = (time.perf_counter() - t0) * 1000
    # ETA is a point regression estimate, so there is no probabilistic confidence (null).
    _log("/predict/eta", round(eta, 2), None, MODELS["eta_version"], ms)
    # full-precision value so training/serving equality is testable to 1e-9
    return {"eta_minutes": eta, "eta_minutes_display": round(eta, 2), "model_version": MODELS["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderFeatures):
    t0 = time.perf_counter()
    prob = float(MODELS["cancel"].predict_proba(order.to_frame())[0, 1])
    thr = MODELS["threshold"]
    flag = bool(prob >= thr)
    ms = (time.perf_counter() - t0) * 1000
    _log("/predict/cancel-risk", int(flag), prob, MODELS["cancel_version"], ms)
    return {"cancel_probability": prob, "cancel_probability_display": round(prob, 4),
            "flag": flag, "threshold": thr, "model_version": MODELS["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    from guardrails import input_guard as IG
    from guardrails import output_guard as OG
    from app import assistant as A

    guard_in = IG.check_input(req.question)
    if guard_in["blocked"]:
        return {"answer": A.REFUSAL, "refused": True, "sources": [],
                "guardrails": {"input": guard_in, "reason": "prompt-injection blocked"}}
    res = A.answer(req.question, threshold=MODELS["guard_threshold"])
    sanitized = OG.sanitize_output(res["answer"])
    return {"answer": sanitized["clean"], "refused": res["refused"], "sources": res["sources"],
            "guardrails": {"input": guard_in, "output": {k: v for k, v in sanitized.items() if k != "clean"},
                           "top_similarity": round(res["top_similarity"], 4)}}
