"""Evaluate the v1 model on later.csv, per tehsil (Stage 4)."""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from mp285.evaluation import (  # noqa: E402
    evaluate_by_group,
    worst_served_group,
)


LATER_PATH = PROJECT_ROOT / "data" / "raw" / "later.csv"
V1_MODEL_PATH = PROJECT_ROOT / "models" / "model_v1.joblib"
REPORT_DIR = PROJECT_ROOT / "reports"


def main():
    later = pd.read_csv(LATER_PATH)
    print(f"Loaded {len(later)} rows from {LATER_PATH.name}")

    model = joblib.load(V1_MODEL_PATH)
    print(f"Loaded v1 model from {V1_MODEL_PATH.relative_to(PROJECT_ROOT)}")

    group_mae = evaluate_by_group(model, later)
    worst = worst_served_group(group_mae)
    counts = later["tehsil"].value_counts().to_dict()

    print("\nv1 MAE by tehsil (later.csv):")
    for group, mae in sorted(group_mae.items()):
        print(f"  {group:<14} MAE = {mae:.6f}  (rows = {counts[group]})")
    print(f"\nWorst-served group: {worst}")

    REPORT_DIR.mkdir(exist_ok=True)

    table = pd.DataFrame([
        {"tehsil": group, "rows": counts[group], "mae_v1": round(mae, 6)}
        for group, mae in sorted(group_mae.items())
    ])
    table.to_csv(REPORT_DIR / "group_mae.csv", index=False)

    summary = {
        "model": "models/model_v1.joblib",
        "dataset": "data/raw/later.csv",
        "mae_by_group": {g: round(m, 6) for g, m in group_mae.items()},
        "worst_served_group": worst,
    }
    with open(REPORT_DIR / "group_mae.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved reports/group_mae.csv and reports/group_mae.json")


if __name__ == "__main__":
    main()
