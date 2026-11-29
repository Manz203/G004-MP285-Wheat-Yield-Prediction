import numpy as np
import pandas as pd

from mp285.preprocessing import NUMERIC_FEATURES


def calculate_psi(reference, current, bins=10, epsilon=0.5):
    """
    Calculate Population Stability Index (PSI).

    Bin boundaries are calculated from the reference data and reused
    for the current data. Missing values are treated as a separate bin.
    A 0.5 pseudocount is added to each bin before normalization
    to avoid unstable PSI values when a bin has zero observations.
    """
    reference = pd.to_numeric(pd.Series(reference), errors="coerce")
    current = pd.to_numeric(pd.Series(current), errors="coerce")

    reference = reference.replace([np.inf, -np.inf], np.nan)
    current = current.replace([np.inf, -np.inf], np.nan)

    reference_valid = reference.dropna().to_numpy()
    current_valid = current.dropna().to_numpy()

    if len(reference_valid) == 0:
        raise ValueError("Reference data has no valid numeric values.")

    if len(current_valid) == 0:
        raise ValueError("Current data has no valid numeric values.")

    if bins < 1:
        raise ValueError("bins must be at least 1.")

    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    # Derive quantile boundaries only from reference data.
    quantiles = np.quantile(
        reference_valid,
        np.linspace(0, 1, bins + 1)
    )

    # Remove duplicate boundaries when values repeat.
    inner_edges = np.unique(quantiles[1:-1])

    edges = np.concatenate((
        [-np.inf],
        inner_edges,
        [np.inf]
    ))

    # Apply exactly the same boundaries to both datasets.
    reference_binned = pd.cut(
        reference,
        bins=edges,
        include_lowest=True
    )

    current_binned = pd.cut(
        current,
        bins=edges,
        include_lowest=True
    )

    reference_counts = (
        reference_binned.value_counts(sort=False).to_numpy(dtype=float)
    )
    current_counts = (
        current_binned.value_counts(sort=False).to_numpy(dtype=float)
    )

    # Add a separate bucket for missing values.
    reference_counts = np.append(
        reference_counts,
        reference.isna().sum()
    )
    current_counts = np.append(
        current_counts,
        current.isna().sum()
    )

    # Smooth and normalize distributions.
    reference_pct = reference_counts + epsilon
    current_pct = current_counts + epsilon

    reference_pct /= reference_pct.sum()
    current_pct /= current_pct.sum()

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def calculate_psi_by_feature(
    reference_df,
    current_df,
    features=None,
    bins=10
):
    """Calculate PSI for each requested numeric feature."""

    if features is None:
        features = NUMERIC_FEATURES

    missing_reference = set(features) - set(reference_df.columns)
    missing_current = set(features) - set(current_df.columns)

    if missing_reference:
        raise ValueError(
            f"Missing reference columns: {sorted(missing_reference)}"
        )

    if missing_current:
        raise ValueError(
            f"Missing current columns: {sorted(missing_current)}"
        )

    results = {}

    for feature in features:
        results[feature] = calculate_psi(
            reference_df[feature],
            current_df[feature],
            bins=bins
        )

    return results


def identify_most_drifted_feature(psi_results):
    """Return the feature with the highest PSI value."""

    if not psi_results:
        raise ValueError("PSI results cannot be empty.")

    return max(psi_results, key=psi_results.get)
