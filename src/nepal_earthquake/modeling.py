"""Leakage-resistant model training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class Evaluation:
    model: str
    accuracy: float
    precision: float
    recall: float
    auc: float
    confusion_matrix: list[list[int]]
    rows: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "accuracy": round(self.accuracy, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "auc": round(self.auc, 6),
            "confusion_matrix": self.confusion_matrix,
            "rows": self.rows,
        }


def build_logistic_pipeline(frame: pd.DataFrame, target: str = "severe_damage") -> Pipeline:
    features = frame.drop(columns=[target])
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def train_and_evaluate(
    frame: pd.DataFrame,
    target: str = "severe_damage",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, Evaluation]:
    if target not in frame:
        raise ValueError(f"Target column not found: {target}")
    X = frame.drop(columns=[target])
    y = frame[target].astype(int)
    if y.nunique() < 2:
        raise ValueError("Training requires both severe and non-severe observations.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    pipeline = build_logistic_pipeline(frame, target)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = Evaluation(
        model="logistic_regression",
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        auc=float(roc_auc_score(y_test, probabilities)),
        confusion_matrix=confusion_matrix(y_test, predictions).tolist(),
        rows=int(len(y_test)),
    )
    return pipeline, metrics
