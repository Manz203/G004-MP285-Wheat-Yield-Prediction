import pandas as pd

from mp285.cleaning import clean_features
from mp285.monitoring import (
    calculate_psi_by_feature,
    identify_most_drifted_feature,
)

TRAIN_PATH = "data/raw/train.csv"
LATER_PATH = "data/raw/later.csv"
BINS = 10


def main():
    print("Loading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    later_df = pd.read_csv(LATER_PATH)

    print(f"Training dataset: {len(train_df)} rows")
    print(f"Later dataset: {len(later_df)} rows")

    print("\nCleaning features...")
    train_clean = clean_features(train_df)
    later_clean = clean_features(later_df)

    print("\nCalculating PSI...")
    psi_results = calculate_psi_by_feature(
        reference_df=train_clean,
        current_df=later_clean,
        bins=BINS,
    )

    most_drifted = identify_most_drifted_feature(psi_results)

    results_df = pd.DataFrame(
        [
            {"feature": feature, "psi": value}
            for feature, value in psi_results.items()
        ]
    ).sort_values("psi", ascending=False)

    print("\n" + "=" * 55)
    print("DATA DRIFT MONITORING REPORT")
    print("=" * 55)
    print("Reference: train.csv (January-June 2026)")
    print("Current:   later.csv (July-August 2026)")
    print(f"Bins:      {BINS}")

    print("\nPSI RESULTS (highest drift first):")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print(f"\nMost drifted feature: {most_drifted}")
    print(f"PSI value: {psi_results[most_drifted]:.6f}")

    print("\nInterpretation guide:")
    print("PSI < 0.10: Little or no significant drift")
    print("0.10-0.25: Moderate drift")
    print("PSI > 0.25: Significant drift")

    results_df.to_csv(
        "reports/psi_results.csv",
        index=False,
    )

    print("\nDetailed results saved to reports/psi_results.csv")


if __name__ == "__main__":
    main()
