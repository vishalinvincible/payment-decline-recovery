"""Real-time API (only needed for retry-at-checkout or on-demand use; scheduled dunning can stay batch).

NOTE: written for FastAPI but NOT run in the build environment (FastAPI was not installable there).
The decision logic it calls is covered by tests/ ; test this wrapper in your own environment first:

  uv sync --extra api            (from the repo root)
  uv run uvicorn app:app --app-dir production/serving --port 8080
  curl -s localhost:8080/v1/recommend -H 'content-type: application/json' -d @production/sample/one_decline.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from fastapi import FastAPI
from pydantic import BaseModel, Field

from decisioning import recommend, fallback
from rules import load_policy
from scorer import TreeModel

HERE = os.path.dirname(__file__)
MODEL = TreeModel(os.environ.get("MODEL_PATH", os.path.join(HERE, "..", "..", "docs", "model.json")))
POLICY = load_policy(os.environ.get("POLICY_PATH"))
app = FastAPI(title="Decline recovery", version=MODEL.version)


class Decline(BaseModel):
    decline_id: str
    decline_ts: str = Field(description="ISO timestamp, merchant local time, e.g. 2026-11-24T14:30")
    decline_code: str
    amount: float
    merchant_category: str
    card_type: str
    is_recurring: int
    customer_tenure_months: int
    prior_retries: int


@app.get("/healthz")
def health():
    return {"status": "ok", "model_version": MODEL.version, "policy_version": POLICY.version}


@app.post("/v1/recommend")
def recommend_retry(d: Decline):
    rec = d.model_dump()
    try:
        return recommend(rec, MODEL, POLICY, decline_id=d.decline_id)
    except Exception as e:                      # fail safe: incumbent schedule, flagged
        return fallback(rec, POLICY, d.decline_id, error=type(e).__name__)
