"""Interactive portfolio dashboard for the Nepal earthquake project.

Run with: uv run streamlit run dashboard.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from nepal_earthquake.data import load_building_dataset, validate_model_table
from nepal_earthquake.modeling import compare_models, train_and_evaluate

st.set_page_config(page_title="Nepal Earthquake Damage Analysis", page_icon="🏔️", layout="wide")


def demo_data() -> pd.DataFrame:
    rows = 240
    return pd.DataFrame(
        {
            "building_id": range(rows),
            "district_id": [4] * rows,
            "age_building": [(i * 7) % 100 for i in range(rows)],
            "plinth_area_sq_ft": [400 + (i * 37) % 900 for i in range(rows)],
            "height_ft_pre_eq": [8 + (i % 9) for i in range(rows)],
            "foundation_type": ["Mud mortar", "Cement mortar", "RC"] * 80,
            "ground_floor_type": ["Mud", "Brick", "RC"] * 80,
            "severe_damage": [int((i % 7 in (0, 1, 2)) or (i % 11 == 0)) for i in range(rows)],
        }
    ).set_index("building_id")


@st.cache_data(show_spinner=False)
def load_data(data_dir: str, district_id: int) -> tuple[pd.DataFrame, bool]:
    required = [
        Path(data_dir) / name
        for name in ("building_structure.csv", "building_damage.csv", "id_map.csv")
    ]
    if all(path.exists() for path in required):
        return load_building_dataset(data_dir, district_id=district_id), False
    return demo_data(), True


st.title("Nepal Earthquake Damage Classification")
st.caption(
    "A reproducible data-engineering and machine-learning project "
    "for the 2015 Nepal earthquake survey."
)

with st.sidebar:
    st.header("Dashboard controls")
    data_dir = st.text_input("Data directory", "data")
    district_id = st.number_input(
        "District ID", min_value=0, value=4, step=1, help="Use 0 for all districts."
    )
    st.divider()
    st.markdown("**Responsible use**")
    st.caption(
        "This dashboard describes associations in retrospective survey data. "
        "It is not an early-warning system or an aid-allocation tool."
    )

frame, is_demo = load_data(data_dir, int(district_id))
if is_demo:
    st.info(
        "Private survey files were not found, so the dashboard is showing a clearly "
        "labelled synthetic demo dataset. Add the authorised CSVs to switch to real results."
    )

quality = validate_model_table(frame)
_, metrics = train_and_evaluate(frame)
comparison = pd.DataFrame([item.as_dict() for item in compare_models(frame)]).set_index("model")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Buildings analysed", f"{quality['rows']:,}")
col2.metric("Severe-damage rate", f"{frame['severe_damage'].mean():.1%}")
col3.metric("Test accuracy", f"{metrics.accuracy:.1%}")
col4.metric("Test AUC", f"{metrics.auc:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Damage severity")
    counts = frame["severe_damage"].map({0: "Grade 1–3", 1: "Grade 4–5"}).value_counts()
    st.bar_chart(counts)
with right:
    st.subheader("Damage rate by foundation type")
    by_foundation = (
        frame.groupby("foundation_type", observed=True)["severe_damage"]
        .mean()
        .sort_values(ascending=False)
    )
    st.bar_chart(by_foundation)

st.subheader("Model evaluation")
metric_frame = comparison[["accuracy", "precision", "recall", "auc"]]
st.dataframe(metric_frame.style.format("{:.3f}"), use_container_width=True)
st.caption(
    "The baseline model is intentionally simple: one class-weighted "
    "logistic-regression pipeline with imputation, scaling, and one-hot encoding."
)

with st.expander("Data-quality summary"):
    st.json(quality)
    st.dataframe(frame.head(20), use_container_width=True)

with st.expander("Validation notes"):
    st.markdown(
        "The displayed comparison uses one fixed stratified holdout. "
        "For operational use, evaluate with municipality-aware group splits so nearby buildings "
        "do not appear in both training and test data."
    )
