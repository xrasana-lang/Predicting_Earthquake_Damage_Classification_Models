"""Score new building records using a model trained from the survey data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import load_building_dataset
from .modeling import build_model_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Score new building records for severe damage.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data"), help="Training survey data directory."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV with the same feature columns as the training data.",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument(
        "--district-id",
        type=int,
        default=0,
        help="Optional training district filter; 0 uses all districts.",
    )
    parser.add_argument(
        "--model",
        choices=["logistic_regression", "decision_tree", "random_forest"],
        default="logistic_regression",
    )
    args = parser.parse_args()

    training = load_building_dataset(
        args.data_dir, district_id=None if args.district_id == 0 else args.district_id
    )
    model = build_model_pipeline(training, args.model)
    model.fit(training.drop(columns=["severe_damage"]), training["severe_damage"])
    incoming = pd.read_csv(args.input)
    probabilities = model.predict_proba(incoming)[:, 1]
    result = incoming.copy()
    result["severe_damage_probability"] = probabilities
    result["predicted_severe_damage"] = (probabilities >= 0.5).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result):,} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
