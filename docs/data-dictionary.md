# Data dictionary

The source survey files are intentionally not committed because they are authorised course data. Place them in `data/` locally.

| Field | Source | Meaning | Role |
|---|---|---|---|
| `building_id` | all building tables | Stable building key used for relational joins | Identifier |
| `district_id` | `id_map.csv` | District associated with the building | Geography |
| `age_building` | `building_structure.csv` | Building age before the earthquake | Numeric feature |
| `plinth_area_sq_ft` | `building_structure.csv` | Building footprint area in square feet | Numeric feature |
| `height_ft_pre_eq` | `building_structure.csv` | Pre-earthquake building height in feet | Numeric feature |
| `foundation_type` | `building_structure.csv` | Foundation construction category | Categorical feature |
| `ground_floor_type` | `building_structure.csv` | Ground-floor construction category | Categorical feature |
| `damage_grade` | `building_damage.csv` | Original ordered damage label from Grade 1 to Grade 5 | Source label; removed before modelling |
| `severe_damage` | Derived | 1 for Grade 4 or 5, otherwise 0 | Classification target |

## Join keys

The engineered pipeline joins structure, damage, and geography tables on `building_id`, checks that the resulting table is non-empty, and rejects duplicate building IDs.

## Missing data

The modelling pipeline imputes numeric features with the median and categorical features with the most frequent category inside the training pipeline. This keeps preprocessing reproducible and prevents information from the test set being used during fitting.
