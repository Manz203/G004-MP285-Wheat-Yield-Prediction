
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.base import clone

from src.mp285.cleaning import (
    clean_features,
    clean_training_data,
)
from src.mp285.preprocessing import FEATURE_COLUMNS
from src.mp285.tracking import (
    setup_tracking,
    run_experiment,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data/raw/train.csv"
LATER_PATH = PROJECT_ROOT / "data/raw/later.csv"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

TARGET = "yield_qtl_per_acre"

EXPERIMENT_NAME = "MP285_Wheat_Yield_Prediction_v2"
REGISTERED_MODEL_NAME = "MP285_Wheat_Yield_Prediction_Model"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_datasets():

    # Clean original training data.
    train = clean_training_data(
        pd.read_csv(TRAIN_PATH)
    )

    # Clean later data without applying original target corrections.
    later = clean_features(
        pd.read_csv(LATER_PATH)
    )

    # Sort chronologically with a deterministic tie-breaker.
    later["date"] = pd.to_datetime(
        later["date"],
        errors="raise",
    )

    later = later.sort_values(
        ["date", "record_id"]
    ).reset_index(drop=True)

    # Use the first 70% for retraining.
    split_index = int(len(later) * 0.7)

    later_train = later.iloc[:split_index].copy()
    check = later.iloc[split_index:].copy()

    # Combine original data with permitted later records.
    combined = pd.concat(
        [train, later_train],
        ignore_index=True,
    )

    # Verify that no check record enters training.
    assert set(combined["record_id"]).isdisjoint(
        set(check["record_id"])
    ), "Check dataset leakage detected"

    return combined, later_train, check


def main():

    combined, later_train, check = load_datasets()

    print("Combined training rows:", len(combined))
    print("Later retraining rows:", len(later_train))
    print("Check rows:", len(check))

    print("Retraining dates:",
          later_train["date"].min(),
          "to",
          later_train["date"].max())

    print("Check dates:",
          check["date"].min(),
          "to",
          check["date"].max())

    X_train = combined[FEATURE_COLUMNS]
    y_train = combined[TARGET]

    X_check = check[FEATURE_COLUMNS]
    y_check = check[TARGET]

    # Load and clone the original v1 champion.
    # Clone preserves hyperparameters but removes fitted state.
    v1 = joblib.load(
        MODEL_DIR / "model_v1.joblib"
    )

    v2 = clone(v1)

    # Use a separate experiment for v2.
    setup_tracking(EXPERIMENT_NAME)

    params = {
        "model_version": "v2",
        "model_type": type(
            v2.named_steps["model"]
        ).__name__,
        "training_rows": len(combined),
        "later_training_rows": len(later_train),
        "check_rows": len(check),
        "later_train_fraction": 0.7,
        "split_strategy": "chronological",
        "train_sha256": file_hash(TRAIN_PATH),
        "later_sha256": file_hash(LATER_PATH),
        **v2.named_steps["model"].get_params(),
    }

    # Fit v2 and log metrics and model to MLflow.
    run_id, mae = run_experiment(
        "v2_retraining",
        v2,
        params,
        X_train,
        y_train,
        X_check,
        y_check,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save candidate separately.
    candidate_path = MODEL_DIR / "model_v2.joblib"

    joblib.dump(v2, candidate_path)

    # Save run metadata for the comparison script.
    metadata = {
        "experiment_name": EXPERIMENT_NAME,
        "run_id": run_id,
        "training_rows": len(combined),
        "check_rows": len(check),
        "mae_v2_on_check": float(mae),
        "v1_sha256": file_hash(
            MODEL_DIR / "model_v1.joblib"
        ),
        "v2_sha256": file_hash(candidate_path),
        "train_sha256": file_hash(TRAIN_PATH),
        "later_sha256": file_hash(LATER_PATH),
    }

    with open(
        REPORT_DIR / "retraining_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 50)
    print("V2 RETRAINING COMPLETED")
    print("=" * 50)

    print("Experiment:", EXPERIMENT_NAME)
    print("V2 run ID:", run_id)
    print("V2 check MAE:", mae)
    print("Candidate saved to models/model_v2.joblib")
    print("Current champion remains unchanged.")


if __name__ == "__main__":
    main()
