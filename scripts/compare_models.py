
import argparse
import json
import math
from pathlib import Path

import joblib
import mlflow
import numpy as np

from sklearn.metrics import mean_absolute_error

from src.mp285.preprocessing import FEATURE_COLUMNS

from src.mp285.tracking import (
    setup_tracking,
    register_model,
    set_champion,
)

from scripts.retrain import (
    load_datasets,
    file_hash,
    TRAIN_PATH,
    LATER_PATH,
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

TARGET = "yield_qtl_per_acre"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--min-improvement-pct",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--apply",
        action="store_true",
    )

    args = parser.parse_args()

    if args.min_improvement_pct < 0:
        parser.error("Improvement threshold cannot be negative")

    # Load retraining metadata.
    with open(
        REPORT_DIR / "retraining_metadata.json",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    v1_path = MODEL_DIR / "model_v1.joblib"
    v2_path = MODEL_DIR / "model_v2.joblib"

    # Verify dataset and model integrity.
    assert file_hash(TRAIN_PATH) == metadata["train_sha256"]
    assert file_hash(LATER_PATH) == metadata["later_sha256"]
    assert file_hash(v1_path) == metadata["v1_sha256"]
    assert file_hash(v2_path) == metadata["v2_sha256"]

    # Recreate exactly the same chronological check dataset.
    _, _, check = load_datasets()

    assert len(check) == metadata["check_rows"]

    X_check = check[FEATURE_COLUMNS]
    y_check = check[TARGET]

    v1 = joblib.load(v1_path)
    v2 = joblib.load(v2_path)

    # Evaluate both models on identical records.
    predictions_v1 = v1.predict(X_check)
    predictions_v2 = v2.predict(X_check)

    assert np.isfinite(predictions_v1).all()
    assert np.isfinite(predictions_v2).all()

    mae_v1 = float(
        mean_absolute_error(y_check, predictions_v1)
    )

    mae_v2 = float(
        mean_absolute_error(y_check, predictions_v2)
    )

    assert math.isclose(
        mae_v2,
        metadata["mae_v2_on_check"],
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    improvement = (
        ((mae_v1 - mae_v2) / mae_v1) * 100
        if mae_v1 > 0
        else 0.0
    )

    # Candidate decision.
    decision = (
        "promote"
        if mae_v2 < mae_v1
        and improvement >= args.min_improvement_pct
        else "keep"
    )

    setup_tracking(EXPERIMENT_NAME)

    client = mlflow.MlflowClient()

    run_id = metadata["run_id"]

    client.log_metric(run_id, "mae_v1_on_check", mae_v1)
    client.log_metric(run_id, "mae_v2_on_check", mae_v2)
    client.log_metric(run_id, "improvement_pct", improvement)

    # Only modify the deployed model when explicitly requested.
    if args.apply:

        if decision == "promote":

            version = register_model(
                run_id,
                REGISTERED_MODEL_NAME,
            )

            registered = mlflow.sklearn.load_model(
                f"models:/{REGISTERED_MODEL_NAME}/{version}"
            )

            np.testing.assert_allclose(
                registered.predict(X_check),
                predictions_v2,
            )

            set_champion(
                REGISTERED_MODEL_NAME,
                version,
            )

            joblib.dump(
                registered,
                MODEL_DIR / "model.joblib",
            )

        else:

            # Preserve the original champion.
            version = client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME,
                "champion",
            ).version

            registered = mlflow.sklearn.load_model(
                f"models:/{REGISTERED_MODEL_NAME}/{version}"
            )

            np.testing.assert_allclose(
                registered.predict(X_check),
                predictions_v1,
            )

            joblib.dump(
                v1,
                MODEL_DIR / "model.joblib",
            )

    else:
        version = None

    results = {
        "check_rows": len(check),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "improvement_pct": improvement,
        "min_improvement_pct": args.min_improvement_pct,
        "decision": decision,
        "applied": args.apply,
        "final_registered_version": version,
        "v2_run_id": run_id,
    }

    with open(
        REPORT_DIR / "retraining_comparison.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    print("Check rows:", len(check))
    print("V1 MAE:", mae_v1)
    print("V2 MAE:", mae_v2)
    print("Improvement (%):", improvement)
    print("Decision:", decision)
    print("Decision applied:", args.apply)
    print("Final registered version:", version)


if __name__ == "__main__":
    main()
