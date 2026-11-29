
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mp285.cleaning import clean_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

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

    # Clean and validate features.
    try:
        input_df = pd.DataFrame([data.model_dump()])
        cleaned_df = clean_features(input_df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    # Check model availability.
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Champion model is not available yet.",
        )

    # Load the model only once.
    if model is None:
        try:
            import joblib
            model = joblib.load(MODEL_PATH)
        except Exception:
            raise HTTPException(
                status_code=503,
                detail="Could not load the prediction model.",
            )

    # Generate prediction.
    try:
        prediction = model.predict(cleaned_df)[0]

        return PredictionOutput(
            predicted_yield_qtl_per_acre=float(prediction)
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        )
