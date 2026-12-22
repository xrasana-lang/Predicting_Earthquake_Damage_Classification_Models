"""Leakage-resistant model training, comparison, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Evaluation:
    model: str
    accuracy: float
    precision: float
    recall: float
    auc: float
    confusion_matrix: list[list[int]]
    rows: int
    split: str = "stratified_random"

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "accuracy": round(self.accuracy, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "auc": round(self.auc, 6),
            "confusion_matrix": self.confusion_matrix,
            "rows": self.rows,
            "split": self.split,
        }


def _preprocessor(frame: pd.DataFrame, target: str) -> ColumnTransformer:
    features = frame.drop(columns=[target])
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    return ColumnTransformer(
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


def build_model_pipeline(
    frame: pd.DataFrame, model: str = "logistic_regression", target: str = "severe_damage"
) -> Pipeline:
    estimators = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }
    if model not in estimators:
        raise ValueError(f"Unknown model {model!r}. Choose from: {', '.join(estimators)}")
    return Pipeline([("preprocess", _preprocessor(frame, target)), ("model", estimators[model])])


def build_logistic_pipeline(frame: pd.DataFrame, target: str = "severe_damage") -> Pipeline:
    """Backwards-compatible constructor for the original baseline model."""
    return build_model_pipeline(frame, "logistic_regression", target)


def _evaluate_predictions(
    y_test: pd.Series, probabilities: Any, model: str, split: str
) -> Evaluation:
    predictions = (probabilities >= 0.5).astype(int)
    return Evaluation(
        model=model,
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        auc=float(roc_auc_score(y_test, probabilities)),
        confusion_matrix=confusion_matrix(y_test, predictions).tolist(),
        rows=int(len(y_test)),
        split=split,
    )


def compare_models(
    frame: pd.DataFrame,
    target: str = "severe_damage",
    test_size: float = 0.2,
    random_state: int = 42,
) -> list[Evaluation]:
    """Compare three candidate models on one fixed stratified holdout."""
    if target not in frame:
        raise ValueError(f"Target column not found: {target}")
    X = frame.drop(columns=[target])
    y = frame[target].astype(int)
    if y.nunique() < 2:
        raise ValueError("Training requires both severe and non-severe observations.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    evaluations = []
    for name in ("logistic_regression", "decision_tree", "random_forest"):
        pipeline = build_model_pipeline(frame, name, target)
        pipeline.fit(X_train, y_train)
        evaluations.append(
            _evaluate_predictions(
                y_test, pipeline.predict_proba(X_test)[:, 1], name, "stratified_random"
            )
        )
    return evaluations


def group_aware_evaluate(
    frame: pd.DataFrame,
    group_column: str = "district_id",
    target: str = "severe_damage",
    random_state: int = 42,
) -> Evaluation:
    """Evaluate the baseline with groups kept entirely in train or test."""
    if group_column not in frame:
        raise ValueError(f"Group column not found: {group_column}")
    if frame[group_column].nunique() < 2:
        raise ValueError("Group-aware evaluation requires at least two groups.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_idx, test_idx = next(splitter.split(frame, frame[target], groups=frame[group_column]))
    train, test = frame.iloc[train_idx], frame.iloc[test_idx]
    if test[target].nunique() < 2:
        raise ValueError("Group-aware test split must contain both target classes.")
    pipeline = build_logistic_pipeline(train, target)
    pipeline.fit(train.drop(columns=[target]), train[target].astype(int))
    probabilities = pipeline.predict_proba(test.drop(columns=[target]))[:, 1]
    return _evaluate_predictions(
        test[target].astype(int), probabilities, "logistic_regression", "group_aware"
    )


def train_and_evaluate(
    frame: pd.DataFrame,
    target: str = "severe_damage",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, Evaluation]:
    """Train and evaluate the logistic-regression baseline."""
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
    metrics = _evaluate_predictions(
        y_test, pipeline.predict_proba(X_test)[:, 1], "logistic_regression", "stratified_random"
    )
    return pipeline, metrics
