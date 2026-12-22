from pathlib import Path

import pandas as pd
import pytest

from nepal_earthquake.data import load_building_dataset, validate_model_table
from nepal_earthquake.modeling import compare_models, group_aware_evaluate, train_and_evaluate


def write_fixture_data(root: Path) -> None:
    pd.DataFrame(
        {
            "building_id": [1, 2, 3, 4],
            "age_building": [10, 20, 30, 40],
            "plinth_area_sq_ft": [500, 600, 700, 800],
            "height_ft_pre_eq": [10, 12, 14, 16],
            "foundation_type": ["A", "A", "B", "B"],
            "ground_floor_type": ["X", "Y", "X", "Y"],
        }
    ).to_csv(root / "building_structure.csv", index=False)
    pd.DataFrame(
        {"building_id": [1, 2, 3, 4], "damage_grade": ["Grade 1", "Grade 4", "Grade 5", "Grade 3"]}
    ).to_csv(root / "building_damage.csv", index=False)
    pd.DataFrame({"building_id": [1, 2, 3, 4], "district_id": [4, 4, 5, 4]}).to_csv(
        root / "id_map.csv", index=False
    )


def test_join_creates_binary_target_and_filters_district(tmp_path):
    write_fixture_data(tmp_path)
    frame = load_building_dataset(tmp_path, district_id=4)
    assert list(frame.index) == [1, 2, 4]
    assert frame["severe_damage"].tolist() == [0, 1, 0]
    assert "damage_grade" not in frame.columns


def test_missing_input_file_fails_with_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing authorised input"):
        load_building_dataset(tmp_path, district_id=4)


def test_validation_rejects_duplicate_ids():
    frame = pd.DataFrame({"building_id": [1, 1], "severe_damage": [0, 1]}).set_index("building_id")
    with pytest.raises(ValueError, match="duplicate"):
        validate_model_table(frame)


def test_validation_rejects_non_binary_target():
    frame = pd.DataFrame({"building_id": [1, 2], "severe_damage": [0, 2]}).set_index("building_id")
    with pytest.raises(ValueError, match="binary"):
        validate_model_table(frame)


def test_model_training_returns_metrics(tmp_path):
    rows = 80
    frame = pd.DataFrame(
        {
            "building_id": range(rows),
            "district_id": [4] * rows,
            "age_building": list(range(rows)),
            "plinth_area_sq_ft": [500 + i * 3 for i in range(rows)],
            "height_ft_pre_eq": [10 + i % 5 for i in range(rows)],
            "foundation_type": ["A", "B"] * (rows // 2),
            "ground_floor_type": ["X", "Y"] * (rows // 2),
            "severe_damage": [0, 1] * (rows // 2),
        }
    ).set_index("building_id")
    _, metrics = train_and_evaluate(frame)
    assert metrics.rows == 16
    assert 0 <= metrics.auc <= 1


def test_model_comparison_returns_three_models():
    rows = 120
    frame = pd.DataFrame(
        {
            "building_id": range(rows),
            "district_id": [4, 5, 6] * 40,
            "age_building": list(range(rows)),
            "plinth_area_sq_ft": [500 + i * 3 for i in range(rows)],
            "height_ft_pre_eq": [10 + i % 5 for i in range(rows)],
            "foundation_type": ["A", "B"] * (rows // 2),
            "ground_floor_type": ["X", "Y"] * (rows // 2),
            "severe_damage": [0, 1] * (rows // 2),
        }
    ).set_index("building_id")
    results = compare_models(frame)
    assert {result.model for result in results} == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }
    assert all(0 <= result.auc <= 1 for result in results)


def test_group_aware_evaluation_keeps_split_explicit():
    rows = 120
    frame = pd.DataFrame(
        {
            "building_id": range(rows),
            "district_id": [4, 5, 6, 7] * 30,
            "age_building": list(range(rows)),
            "plinth_area_sq_ft": [500 + i * 3 for i in range(rows)],
            "height_ft_pre_eq": [10 + i % 5 for i in range(rows)],
            "foundation_type": ["A", "B"] * (rows // 2),
            "ground_floor_type": ["X", "Y"] * (rows // 2),
            "severe_damage": [(i // 4) % 2 for i in range(rows)],
        }
    ).set_index("building_id")
    result = group_aware_evaluate(frame)
    assert result.split == "group_aware"
