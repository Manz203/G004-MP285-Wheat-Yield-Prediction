import numpy as np
import pandas as pd
import pytest

from mp285.evaluation import (
    PREDICTION_COLUMN,
    evaluate_by_group,
    mae_by_group,
    predict_holdout,
    worst_served_group,
)


def make_rows(n=3):
    rows = {
        "record_id": [f"R{i:05d}" for i in range(n)],
        "date": ["2026-09-01"] * n,
        "rainfall_mm": [500.0] * n,
        "fertilizer_kg": [100.0] * n,
        "sowing_delay_days": [10] * n,
        "irrigation_count": [3] * n,
        "soil_ph": [7.0] * n,
        "farm_acres": [2.0] * n,
        "seed_variety": ["HD-2967"] * n,
        "tehsil": ["Tehsil North"] * n,
    }
    return pd.DataFrame(rows)


class ConstantModel:
    def __init__(self, value):
        self.value = value
        self.seen = None

    def predict(self, X):
        self.seen = X.copy()
        return np.full(len(X), self.value)


def test_mae_by_group_calculates_per_group():
    y_true = [10, 12, 20, 20]
    y_pred = [11, 10, 20, 26]
    groups = ["A", "A", "B", "B"]

    result = mae_by_group(y_true, y_pred, groups)

    assert result == pytest.approx({"A": 1.5, "B": 3.0})


def test_mae_by_group_rejects_empty_input():
    with pytest.raises(ValueError):
        mae_by_group([], [], [])


def test_worst_served_group_picks_highest_mae():
    assert worst_served_group({"A": 1.0, "B": 3.0, "C": 2.0}) == "B"


def test_worst_served_group_rejects_empty_input():
    with pytest.raises(ValueError):
        worst_served_group({})


def test_evaluate_by_group_uses_cleaned_features():
    df = make_rows(4)
    df["tehsil"] = ["Tehsil North", "Tehsil North", "Tehsil South", "Tehsil South"]
    df["yield_qtl_per_acre"] = [20.0, 22.0, 15.0, 25.0]
    model = ConstantModel(20.0)

    result = evaluate_by_group(model, df)

    assert result == pytest.approx({"Tehsil North": 1.0, "Tehsil South": 5.0})
    assert "yield_qtl_per_acre" not in model.seen.columns


def test_predict_holdout_returns_one_row_per_record():
    df = make_rows(3)

    result = predict_holdout(ConstantModel(18.5), df)

    assert list(result.columns) == ["record_id", PREDICTION_COLUMN]
    assert list(result["record_id"]) == list(df["record_id"])
    assert (result[PREDICTION_COLUMN] == 18.5).all()


def test_predict_holdout_cleans_features():
    df = make_rows(2)
    df.loc[0, "seed_variety"] = " Hd-2967 "
    df.loc[1, "irrigation_count"] = -1
    model = ConstantModel(18.5)

    predict_holdout(model, df)

    assert model.seen.loc[0, "seed_variety"] == "HD-2967"
    assert pd.isna(model.seen.loc[1, "irrigation_count"])


def test_predict_holdout_rejects_non_finite_predictions():
    with pytest.raises(ValueError):
        predict_holdout(ConstantModel(np.nan), make_rows(2))
