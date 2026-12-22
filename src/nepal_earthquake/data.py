"""Data loading and validation for the Nepal earthquake survey."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .config import DataPaths


def _sql_path(path: Path) -> str:
    """Escape a filesystem path for a DuckDB string literal."""
    return str(path.resolve()).replace("'", "''")


def load_building_dataset(
    data_dir: str | Path = "data", district_id: int | None = None
) -> pd.DataFrame:
    """Join structure, damage, and geography data into a modelling table.

    The target is ``severe_damage``: damage Grades 4 or 5 are positive.
    Raw ``damage_grade`` is retained only long enough to derive the target,
    then removed to prevent target leakage.
    """
    paths = DataPaths(Path(data_dir))
    paths.validate()
    district_filter = ""
    if district_id is not None:
        district_filter = f"AND CAST(i.district_id AS INTEGER) = {int(district_id)}"

    query = f"""
        SELECT DISTINCT
            s.building_id,
            i.district_id,
            s.age_building,
            s.plinth_area_sq_ft,
            s.height_ft_pre_eq,
            s.foundation_type,
            s.ground_floor_type,
            b.damage_grade
        FROM read_csv_auto('{_sql_path(paths.structure)}') AS s
        INNER JOIN read_csv_auto('{_sql_path(paths.damage)}') AS b
            ON s.building_id = b.building_id
        INNER JOIN read_csv_auto('{_sql_path(paths.id_map)}') AS i
            ON s.building_id = i.building_id
        WHERE b.damage_grade IS NOT NULL {district_filter}
        ORDER BY s.building_id
    """
    frame = duckdb.sql(query).df()
    if frame.empty:
        raise ValueError("The join produced no rows; check file contents and district_id.")
    frame["severe_damage"] = (
        frame["damage_grade"]
        .astype("string")
        .str.extract(r"(\d+)")[0]
        .astype("Int64")
        .isin([4, 5])
        .astype(int)
    )
    return frame.drop(columns=["damage_grade"]).set_index("building_id")


def validate_model_table(frame: pd.DataFrame) -> dict[str, int]:
    """Return compact quality metrics and fail on structural problems."""
    required = {"building_id", "severe_damage"}
    missing = required - set(frame.reset_index().columns)
    if missing:
        raise ValueError(f"Model table missing required columns: {sorted(missing)}")
    if frame.index.has_duplicates:
        raise ValueError("Model table contains duplicate building_id values.")
    if not set(frame["severe_damage"].dropna().unique()).issubset({0, 1}):
        raise ValueError("severe_damage must be binary.")
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_cells": int(frame.isna().sum().sum()),
        "positive_rows": int(frame["severe_damage"].sum()),
    }
