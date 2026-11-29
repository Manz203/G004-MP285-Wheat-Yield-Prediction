"""Predict September holdout yields with the champion model (Stage 4)."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from mp285.evaluation import PREDICTION_COLUMN, predict_holdout  # noqa: E402


HOLDOUT_PATH = PROJECT_ROOT / "data" / "raw" / "holdout_features.csv"
CHAMPION_PATH = PROJECT_ROOT / "models" / "model.joblib"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "holdout_predictions.csv"


def main():
    holdout = pd.read_csv(HOLDOUT_PATH)
    print(f"Loaded {len(holdout)} rows from {HOLDOUT_PATH.name}")

    # Holdout data is only used for prediction, never for training.
    if "yield_qtl_per_acre" in holdout.columns:
        raise ValueError("Holdout file should not contain the target column.")

    if holdout["record_id"].duplicated().any():
        raise ValueError("Holdout file has duplicate record_id values.")

    model = joblib.load(CHAMPION_PATH)
    print(f"Loaded champion model from {CHAMPION_PATH.relative_to(PROJECT_ROOT)}")

    predictions = predict_holdout(model, holdout)

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    predictions.to_csv(OUTPUT_PATH, index=False)

    values = predictions[PREDICTION_COLUMN]
    print(f"\nSaved {len(predictions)} predictions to "
          f"{OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Predicted yield: min {values.min():.3f}, "
          f"mean {values.mean():.3f}, max {values.max():.3f}")


if __name__ == "__main__":
    main()
