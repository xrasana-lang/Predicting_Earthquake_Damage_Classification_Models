"""Command-line interface for the reproducible Nepal earthquake pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_building_dataset, validate_model_table
from .modeling import compare_models, train_and_evaluate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Nepal earthquake damage classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--district-id", type=int, default=4, help="District filter; use 0 for all districts."
    )
    parser.add_argument("--output", type=Path, default=Path("reports/model_metrics.json"))
    args = parser.parse_args()

    district_id = None if args.district_id == 0 else args.district_id
    frame = load_building_dataset(args.data_dir, district_id=district_id)
    quality = validate_model_table(frame)
    _, evaluation = train_and_evaluate(frame)
    comparison = [item.as_dict() for item in compare_models(frame)]
    payload = {
        "data_quality": quality,
        "evaluation": evaluation.as_dict(),
        "model_comparison": comparison,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
