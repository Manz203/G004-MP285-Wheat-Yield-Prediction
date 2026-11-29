import numpy as np
import pandas as pd

from mp285.cleaning import clean_features
from mp285.preprocessing import FEATURE_COLUMNS


TARGET = "yield_qtl_per_acre"
GROUP_COLUMN = "tehsil"
PREDICTION_COLUMN = "predicted_yield_qtl_per_acre"


def mae_by_group(y_true, y_pred, groups):
    """Return the mean absolute error for each group value."""
    errors = pd.DataFrame({
        "abs_error": np.abs(
            np.asarray(y_true, dtype=float)
            - np.asarray(y_pred, dtype=float)
        ),
        "group": np.asarray(groups),
    })

    if errors.empty:
        raise ValueError("Cannot compute MAE on an empty dataset.")

    result = errors.groupby("group")["abs_error"].mean()
    return {str(group): float(mae) for group, mae in result.items()}


def worst_served_group(group_mae):
    """Return the group with the highest MAE."""
    if not group_mae:
        raise ValueError("group_mae is empty.")

    return max(group_mae, key=group_mae.get)


def evaluate_by_group(model, df, group_column=GROUP_COLUMN):
    """Clean labelled data, predict with the model and score each group."""
    cleaned = clean_features(df)
    predictions = model.predict(cleaned[FEATURE_COLUMNS])

    return mae_by_group(
        cleaned[TARGET],
        predictions,
        cleaned[group_column],
    )


def predict_holdout(model, holdout_df):
    """Clean holdout rows and return one prediction per record_id."""
    cleaned = clean_features(holdout_df)
    predictions = np.asarray(
        model.predict(cleaned[FEATURE_COLUMNS]),
        dtype=float,
    )

    if len(predictions) != len(holdout_df):
        raise ValueError("Model returned a different number of predictions.")

    if not np.isfinite(predictions).all():
        raise ValueError("Model returned missing or infinite predictions.")

    return pd.DataFrame({
        "record_id": holdout_df["record_id"].to_numpy(),
        PREDICTION_COLUMN: predictions,
    })
