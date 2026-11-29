import numpy as np
import pandas as pd
import pytest

from mp285.monitoring import (
    calculate_psi,
    calculate_psi_by_feature,
    identify_most_drifted_feature,
)


def test_identical_distributions_have_near_zero_psi():
    values = pd.Series(np.arange(1, 101))

    psi = calculate_psi(values, values)

    assert psi < 0.001


def test_shifted_distribution_has_higher_psi():
    reference = pd.Series(np.arange(1, 101))
    current = pd.Series(np.arange(101, 201))

    psi = calculate_psi(reference, current)

    assert psi > 0.25


def test_missing_values_are_included_in_psi():
    reference = pd.Series([1, 2, 3, 4, np.nan])
    current = pd.Series([1, 2, 3, 4, 5])

    psi = calculate_psi(reference, current)

    assert psi > 0


def test_calculate_psi_by_feature():
    reference = pd.DataFrame({
        "rainfall_mm": [10, 20, 30, 40],
        "fertilizer_kg": [5, 10, 15, 20],
    })

    current = pd.DataFrame({
        "rainfall_mm": [10, 20, 30, 40],
        "fertilizer_kg": [50, 60, 70, 80],
    })

    results = calculate_psi_by_feature(
        reference,
        current,
        features=["rainfall_mm", "fertilizer_kg"],
    )

    assert set(results) == {"rainfall_mm", "fertilizer_kg"}
    assert results["fertilizer_kg"] > results["rainfall_mm"]


def test_identify_most_drifted_feature():
    results = {
        "rainfall_mm": 0.05,
        "fertilizer_kg": 8.04,
        "soil_ph": 0.006,
    }

    assert identify_most_drifted_feature(results) == "fertilizer_kg"


def test_empty_psi_results_raise_error():
    with pytest.raises(ValueError):
        identify_most_drifted_feature({})


def test_invalid_bins_raise_error():
    with pytest.raises(ValueError):
        calculate_psi([1, 2, 3], [1, 2, 3], bins=0)
