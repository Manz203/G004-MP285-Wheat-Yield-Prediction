
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mp285.cleaning import clean_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

# Structured logging: every prediction request is written as one JSON line.
logger = logging.getLogger("mp285.api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)


def log_event(**fields):
    """Write one JSON line describing an API event."""
    fields["timestamp"] = datetime.now(timezone.utc).isoformat()
    logger.info(json.dumps(fields, default=str))

app = FastAPI(
    title="MP285 Wheat Yield Prediction API",
    description="API for predicting wheat yield using trained ML models.",
    version="1.0.0",
)

# Load the model lazily when the first prediction is requested.
model = None


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rainfall_mm: float = Field(ge=0)
    fertilizer_kg: float = Field(ge=0)
    sowing_delay_days: int = Field(ge=0)
    irrigation_count: Optional[int] = Field(default=None, ge=-1)
    soil_ph: float = Field(ge=0, le=14)
    farm_acres: float = Field(gt=0)
    seed_variety: str = Field(min_length=1)
    tehsil: str = Field(min_length=1)


class PredictionOutput(BaseModel):
    predicted_yield_qtl_per_acre: float


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "MP285 Wheat Yield Prediction API",
        "model_available": MODEL_PATH.exists(),
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    global model

    request_id = str(uuid.uuid4())
    started = time.perf_counter()
    payload = data.model_dump()

    def elapsed_ms():
        return round((time.perf_counter() - started) * 1000, 2)

    def fail(status_code, detail):
        # Log the failed request as JSON, then return the same error as before.
        log_event(
            event="prediction_error",
            request_id=request_id,
            input=payload,
            status=status_code,
            error=detail,
            latency_ms=elapsed_ms(),
        )
        raise HTTPException(status_code=status_code, detail=detail)

    # Clean and validate features.
    try:
        input_df = pd.DataFrame([payload])
        cleaned_df = clean_features(input_df)
    except ValueError as exc:
        fail(422, str(exc))

    # Check model availability.
    if not MODEL_PATH.exists():
        fail(503, "Champion model is not available yet.")

    # Load the model only once.
    if model is None:
        try:
            import joblib
            model = joblib.load(MODEL_PATH)
        except Exception:
            fail(503, "Could not load the prediction model.")

    # Generate prediction.
    try:
        prediction = float(model.predict(cleaned_df)[0])
    except Exception:
        fail(500, "Prediction failed.")

    log_event(
        event="prediction",
        request_id=request_id,
        input=payload,
        prediction=prediction,
        status=200,
        latency_ms=elapsed_ms(),
    )
    return PredictionOutput(predicted_yield_qtl_per_acre=prediction)
