"""FastAPI service: prediction, explanation, health and audit trail."""

import json
import logging
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from heart.artifacts import load_artifacts, load_explainer
from heart.config import ROOT
from heart.data import FEATURES

logger = logging.getLogger("heart.api")
DISCLAIMER = "Academic decision-support prototype. Not a medical diagnosis."


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=18, le=100, description="Age in years")
    sex: int = Field(ge=0, le=1, description="0 female, 1 male")
    cp: int = Field(ge=1, le=4, description="Chest pain type")
    trestbps: float = Field(ge=70, le=250, description="Resting blood pressure, mm Hg")
    chol: float = Field(ge=100, le=600, description="Serum cholesterol, mg/dl")
    fbs: int = Field(ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(ge=0, le=2, description="Resting ECG result")
    thalach: float = Field(ge=60, le=220, description="Maximum heart rate")
    exang: int = Field(ge=0, le=1, description="Exercise induced angina")
    oldpeak: float = Field(ge=0, le=10, description="ST depression")
    slope: int = Field(ge=1, le=3, description="Slope of peak exercise ST segment")
    ca: int | None = Field(default=None, ge=0, le=3, description="Major vessels")
    thal: int | None = Field(default=None, description="3 normal, 6 fixed, 7 reversible")


class Factor(BaseModel):
    feature: str
    value: float | None
    shap_value: float
    effect: str


class Prediction(BaseModel):
    request_id: str
    model_version: str
    explainer_version: str
    probability: float
    threshold: float
    high_risk: bool
    base_value: float
    factors: list[Factor]
    disclaimer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, metadata, _ = load_artifacts()
    app.state.model = model
    app.state.metadata = metadata
    app.state.explainer = load_explainer()
    yield


app = FastAPI(title="Heart disease risk API", version="1.0.0", lifespan=lifespan)


def check_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def audit(record: dict) -> None:
    """Append-only trace. Contains no name, ID or raw clinical values."""
    path = Path(os.getenv("AUDIT_LOG", ROOT / "logs" / "audit.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.metadata["model_version"]}


@app.get("/model-info", dependencies=[Depends(check_key)])
def model_info():
    keys = [
        "model_version", "explainer_version", "run_id", "trained_at", "data_sha256",
        "threshold", "test_metrics",
    ]
    return {k: app.state.metadata[k] for k in keys}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(check_key)])
def predict(patient: Patient):
    if patient.thal is not None and patient.thal not in (3, 6, 7):
        raise HTTPException(status_code=422, detail="thal must be 3, 6 or 7")
    meta = app.state.metadata
    X = pd.DataFrame([patient.model_dump()], columns=FEATURES).astype(float)
    probability = float(app.state.model.predict_proba(X)[0, 1])
    values = app.state.explainer.shap_values(X)[0]
    ranked = sorted(zip(FEATURES, values, strict=True), key=lambda p: abs(p[1]), reverse=True)
    factors = [
        Factor(
            feature=name,
            value=None if pd.isna(X.at[0, name]) else float(X.at[0, name]),
            shap_value=float(v),
            effect="increases risk" if v > 0 else "decreases risk",
        )
        for name, v in ranked[:3]
    ]
    result = Prediction(
        request_id=str(uuid.uuid4()),
        model_version=meta["model_version"],
        explainer_version=meta["explainer_version"],
        probability=probability,
        threshold=meta["threshold"],
        high_risk=probability >= meta["threshold"],
        base_value=meta["shap_base_value"],
        factors=factors,
        disclaimer=DISCLAIMER,
    )
    audit({
        "timestamp": datetime.now(UTC).isoformat(),
        "request_id": result.request_id,
        "model_version": result.model_version,
        "explainer_version": result.explainer_version,
        "probability": round(probability, 4),
        "high_risk": result.high_risk,
        "top_factors": [f.feature for f in factors],
    })
    logger.info("prediction %s served", result.request_id)
    return result
