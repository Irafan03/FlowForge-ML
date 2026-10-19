"""HTTP inference API for the locally persisted FlowForge classifier."""

from __future__ import annotations

import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from flowforge_ml.data import TARGET_NAMES


MODEL_ID = "breast_cancer_logistic_regression"
DEFAULT_MODEL_PATH = Path("artifacts/breast_cancer_logistic_regression.joblib")


class PredictRequest(BaseModel):
    """Request format used by the FlowForge backend contract."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    input: dict[str, float]

    @field_validator("input", mode="before")
    @classmethod
    def require_finite_numeric_features(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            raise ValueError("input must be an object mapping feature names to numbers")
        normalized: dict[str, float] = {}
        for name, number in value.items():
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                raise ValueError(f"input.{name} must be a number")
            converted = float(number)
            if not math.isfinite(converted):
                raise ValueError(f"input.{name} must be finite")
            normalized[name] = converted
        return normalized


def _configured_model_path() -> Path:
    configured = os.getenv("FLOWFORGE_MODEL_PATH")
    return Path(configured).expanduser() if configured else DEFAULT_MODEL_PATH


def _load_model(model_path: Path) -> Any:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train the model or set FLOWFORGE_MODEL_PATH."
        )
    model = joblib.load(model_path)
    feature_names = getattr(model, "feature_names_in_", None)
    classes = getattr(model, "classes_", None)
    if feature_names is None or classes is None or not callable(getattr(model, "predict_proba", None)):
        raise ValueError("The model must expose feature_names_in_, classes_, and predict_proba().")
    if set(classes.tolist()) != set(TARGET_NAMES):
        raise ValueError("The model classes do not match the labels used by the training pipeline.")
    return model


def create_app(model_path: Path | None = None) -> FastAPI:
    """Create an API app; model loading occurs once during application startup."""

    selected_path = model_path or _configured_model_path()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.model = None
        application.state.load_error = None
        try:
            application.state.model = _load_model(selected_path)
        except Exception as exc:
            application.state.load_error = str(exc)
        yield
        application.state.model = None

    application = FastAPI(
        title="FlowForge ML Inference API",
        version="0.1.0",
        description="Inference for the locally trained Wisconsin breast-cancer classifier.",
        lifespan=lifespan,
    )
    application.state.model = None
    application.state.load_error = "Application lifespan has not loaded the model yet."

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        loaded = request.app.state.model is not None
        response: dict[str, Any] = {
            "status": "ok" if loaded else "not_ready",
            "model_loaded": loaded,
            "ready": loaded,
        }
        if not loaded:
            response["error"] = request.app.state.load_error or "Model is not loaded."
        return response

    @application.get("/models")
    def models(request: Request) -> dict[str, list[dict[str, Any]]]:
        model = request.app.state.model
        if model is None:
            return {"models": []}
        return {
            "models": [
                {
                    "model_id": MODEL_ID,
                    "model_type": "StandardScaler + LogisticRegression",
                    "feature_count": len(model.feature_names_in_),
                    "features": model.feature_names_in_.tolist(),
                    "labels": [TARGET_NAMES[int(label)] for label in model.classes_],
                }
            ]
        }

    @application.post("/predict")
    def predict(payload: PredictRequest, request: Request) -> dict[str, Any]:
        model = request.app.state.model
        if model is None:
            raise HTTPException(
                status_code=503,
                detail=f"Inference model is not ready: {request.app.state.load_error or 'model not loaded'}",
            )
        if payload.model_id != MODEL_ID:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model_id '{payload.model_id}'. Available model: '{MODEL_ID}'.",
            )

        expected = list(model.feature_names_in_)
        provided = set(payload.input)
        missing = [name for name in expected if name not in provided]
        unexpected = sorted(provided.difference(expected))
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing features: {missing}")
            if unexpected:
                details.append(f"unexpected features: {unexpected}")
            raise HTTPException(status_code=422, detail="Invalid input; " + "; ".join(details))

        row = pd.DataFrame([[payload.input[name] for name in expected]], columns=expected)
        started = time.perf_counter()
        try:
            predicted_class = int(model.predict(row)[0])
            class_probabilities = model.predict_proba(row)[0]
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        raw_output = {
            TARGET_NAMES[int(label)]: float(probability)
            for label, probability in zip(model.classes_, class_probabilities, strict=True)
        }
        return {
            "model_id": MODEL_ID,
            "prediction": TARGET_NAMES[predicted_class],
            "confidence": raw_output[TARGET_NAMES[predicted_class]],
            "raw_output": raw_output,
            "duration_ms": duration_ms,
        }

    return application


app = create_app()


def main() -> None:
    """Run the API on the port expected by FlowForge backend."""

    host = os.getenv("FLOWFORGE_API_HOST", "127.0.0.1")
    port = int(os.getenv("FLOWFORGE_API_PORT", "8001"))
    uvicorn.run("flowforge_ml.api:app", host=host, port=port)
