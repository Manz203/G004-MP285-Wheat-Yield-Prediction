
import hashlib
from pathlib import Path

import joblib
import pandas as pd
import yaml

from mlflow import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from src.mp285.cleaning import clean_training_data
from src.mp285.preprocessing import (
    build_preprocessor,
    FEATURE_COLUMNS,
)
from src.mp285.tracking import (
    setup_tracking,
    run_experiment,
    register_model,
    set_champion,
    load_champion,
)


EXPERIMENT_NAME = "MP285_Wheat_Yield_Prediction"
REGISTERED_MODEL_NAME = "MP285_Wheat_Yield_Prediction_Model"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():

    # 1. Load configuration

    with open(PROJECT_ROOT / "params.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    random_state = config["random_state"]
    test_size = config["test_size"]
    model_params = config["models"]

    # 2. Load and clean training data

    data_path = PROJECT_ROOT / "data/raw/train.csv"

    data_sha256 = hashlib.sha256(
        data_path.read_bytes()
    ).hexdigest()

    print("Training data SHA-256:", data_sha256)

    raw = pd.read_csv(data_path)
    df = clean_training_data(raw)

    X = df[FEATURE_COLUMNS]
    y = df["yield_qtl_per_acre"]

    # 3. Training-validation split

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    # 4. Define models using params.yaml

    models = {
        "linear_regression": LinearRegression(
            **model_params["linear_regression"]
        ),

        "random_forest": RandomForestRegressor(
            random_state=random_state,
            **model_params["random_forest"]
        ),

        "gradient_boosting": GradientBoostingRegressor(
            random_state=random_state,
            **model_params["gradient_boosting"]
        ),
    }

    # 5. Train models and track experiments

    setup_tracking(EXPERIMENT_NAME)

    results = []

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ])

        params = {
            "model_name": model_name,
            "test_size": test_size,
            "random_state": random_state,
            "training_rows": len(X_train),
            "validation_rows": len(X_val),
            "data_sha256": data_sha256,
            **model.get_params(),
        }

        run_id, mae = run_experiment(
            model_name,
            pipeline,
            params,
            X_train,
            y_train,
            X_val,
            y_val,
        )

        metrics = MlflowClient().get_run(run_id).data.metrics

        results.append({
            "model": model_name,
            "run_id": run_id,
            "MAE": metrics["mae"],
            "RMSE": metrics["rmse"],
            "R2": metrics["r2"],
        })

        print(f"\n{model_name}")
        print("MAE:", metrics["mae"])
        print("RMSE:", metrics["rmse"])
        print("R2:", metrics["r2"])
        print("Run ID:", run_id)

    # 6. Save model comparison report

    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results)[
        ["model", "MAE", "RMSE", "R2"]
    ].to_csv(
        report_dir / "model_comparison.csv",
        index=False,
    )

    # 7. Select the best model from this training execution

    best = min(results, key=lambda row: row["MAE"])

    best_run_id = best["run_id"]

    version = register_model(
        best_run_id,
        REGISTERED_MODEL_NAME,
    )

    set_champion(
        REGISTERED_MODEL_NAME,
        version,
    )

    # 8. Export champion model for FastAPI

    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    champion = load_champion(REGISTERED_MODEL_NAME)

    joblib.dump(
        champion,
        model_dir / "model.joblib",
    )

    # 9. Print final summary

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print("Experiment:", EXPERIMENT_NAME)
    print("Best model:", best["model"])
    print("Best MAE:", best["MAE"])
    print("Best run id:", best_run_id)
    print("Registered model:", REGISTERED_MODEL_NAME)
    print("Registered version:", version)
    print("Alias: champion")
    print("Model saved to models/model.joblib")


if __name__ == "__main__":
    main()
