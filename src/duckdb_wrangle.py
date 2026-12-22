"""
duckdb_wrangle.py

Data wrangling module for the Nepal earthquake damage prediction project.
Provides `wrangle_nepal_data()` for loading and preparing the data.

Usage:
    from src.duckdb_wrangle import wrangle_nepal_data

    # All districts
    df = wrangle_nepal_data("./data")

    # Specific district (Gorkha = 4)
    df_gorkha = wrangle_nepal_data("./data", district_id=4)
"""

from pathlib import Path

import pandas as pd

from nepal_earthquake.data import load_building_dataset


def wrangle_nepal_data(csv_path: str = "./data", district_id: int | None = None) -> pd.DataFrame:
    """
    Retrieve and prepare Nepal earthquake data for binary classification.

    Reads building_structure.csv, building_damage.csv, and id_map.csv
    using DuckDB. Joins on building_id, filters by district (optional),
    creates binary target `severe_damage` (Grade 4-5 = 1), and drops
    damage_grade to prevent target leakage.

    Parameters
    ----------
    csv_path : str
        Path to the data folder (default: "./data")
    district_id : int, optional
        Filter by district (e.g., 4 for Gorkha). If None, returns all districts.

    Returns
    -------
    pd.DataFrame
        Indexed by building_id, with 6 pre-earthquake features,
        district_id, and binary target `severe_damage`.
    """
    return load_building_dataset(Path(csv_path), district_id=district_id)
