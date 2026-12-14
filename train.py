"""Churn model training, evaluation, leakage demonstration, and fairness check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = [
    "plan",
    "payment_mode",
]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"

LEAKAGE_CATEGORICAL = CATEGORICAL + ["final_bill_raised"]
LEAKAGE_FEATURES = NUMERIC + LEAKAGE_CATEGORICAL

DEFAULT_RAW_PATH = Path("data") / "customers.csv"
DEFAULT_CLEAN_PATH = Path("out") / "customers_clean.csv"
DEFAULT_METRICS_PATH = Path("out") / "metrics.json"


def validate_dataset(df: pd.DataFrame, features: list[str], target: str = TARGET) -> None:
    """Validate that required features and binary target values exist."""
    missing_cols = [col for col in [*features, target] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Input dataset must not be empty.")

    target_values = set(df[target].dropna().unique().tolist())
    if df[target].isna().any() or not target_values.issubset({0, 1}):
        raise ValueError(f"Target column '{target}' must contain only binary 0 and 1.")


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 4
def split_data(
    df: pd.DataFrame,
    features: list[str] = FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified 75/25 train-test split preserving original indices."""
    validate_dataset(df, features, TARGET)
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 4
def build_pipeline(
    model: Any,
    numeric: list[str] = NUMERIC,
    categorical: list[str] = CATEGORICAL,
) -> Pipeline:
    """Build a preprocessing + estimator Pipeline to prevent data leakage."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric)),
            ("categorical", categorical_pipeline, list(categorical)),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 4
def evaluate(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Evaluate a fitted pipeline on test features and binary labels."""
    predictions = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "precision": round(
            float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
            3,
        ),
        "recall": round(
            float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
            3,
        ),
        "f1": round(
            float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
            3,
        ),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 4
def group_report(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    groups: Iterable[Any],
) -> pd.DataFrame:
    """Compute per-group sample count, actual/predicted churn %, and recall."""
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    groups_list = list(groups)

    if not (len(y_true_list) == len(y_pred_list) == len(groups_list)):
        raise ValueError("y_true, y_pred, and groups must have the same length.")

    columns = ["customers", "actual_churn_pct", "predicted_churn_pct", "recall"]
    if not y_true_list:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(
        {
            "y_true": y_true_list,
            "y_pred": y_pred_list,
            "group": groups_list,
        }
    )

    if frame["group"].isna().any():
        raise ValueError("groups must not contain missing (NaN/None) values.")
    if frame["y_true"].isna().any() or frame["y_pred"].isna().any():
        raise ValueError("y_true and y_pred must not contain missing values.")

    rows: list[dict[str, Any]] = []
    for group_name, grp in frame.groupby("group", sort=False):
        actual_pos = int((grp["y_true"] == 1).sum())
        group_recall = (
            round(
                float(
                    recall_score(
                        grp["y_true"],
                        grp["y_pred"],
                        pos_label=1,
                        zero_division=0,
                    )
                ),
                3,
            )
            if actual_pos > 0
            else 0.0
        )
        rows.append(
            {
                "group": group_name,
                "customers": int(len(grp)),
                "actual_churn_pct": round(float(grp["y_true"].mean() * 100), 1),
                "predicted_churn_pct": round(float(grp["y_pred"].mean() * 100), 1),
                "recall": group_recall,
            }
        )

    report = pd.DataFrame(rows).set_index("group")
    report = report.sort_index(key=lambda idx: idx.map(str))
    return report[columns]


def _load_clean_customers(input_path: Path | None = None) -> pd.DataFrame:
    """Load and clean customer data via prep.py or an existing clean CSV."""
    if input_path is not None:
        raw = prep.load_raw(input_path)
        if "churned" in raw.columns and set(raw["churned"].str.strip().unique()).issubset(
            {"0", "1"}
        ):
            return pd.read_csv(input_path)
        return prep.clean_customers(raw)

    raw_default = (
        DEFAULT_RAW_PATH
        if DEFAULT_RAW_PATH.exists()
        else Path(__file__).resolve().parent / DEFAULT_RAW_PATH
    )
    if raw_default.exists():
        return prep.clean_customers(prep.load_raw(raw_default))

    clean_default = (
        DEFAULT_CLEAN_PATH
        if DEFAULT_CLEAN_PATH.exists()
        else Path(__file__).resolve().parent / DEFAULT_CLEAN_PATH
    )
    if clean_default.exists():
        return pd.read_csv(clean_default)

    raise FileNotFoundError(
        f"Could not find input dataset at '{raw_default}' or '{clean_default}'."
    )


def _format_metric_line(name: str, metrics: dict[str, Any]) -> str:
    """Format a single readable summary line for a model run."""
    return (
        f"{name:<18} | "
        f"acc={metrics['accuracy']:.3f}  "
        f"prec={metrics['precision']:.3f}  "
        f"rec={metrics['recall']:.3f}  "
        f"f1={metrics['f1']:.3f}  "
        f"confusion={metrics['confusion']}"
    )


def _create_prescribed_models() -> dict[str, Any]:
    """Return fresh instances of the four prescribed Task 2 models."""
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 4
def main(argv: list[str] | None = None) -> int:
    """Train, evaluate, cross-validate, and check fairness for churn models."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("path", nargs="?", default=None)
    args = parser.parse_args(argv)

    cli_path = Path(args.path) if args.path is not None else None
    df = _load_clean_customers(cli_path)

    validate_dataset(df, [*FEATURES, "area_type", "final_bill_raised"], TARGET)
    X_train, X_test, y_train, y_test = split_data(df, FEATURES)

    print(
        f"Dataset split: train={len(X_train)} rows, "
        f"test={len(X_test)} rows (test churners={int(y_test.sum())})"
    )
    print("\nModel comparison (test set):")

    results: dict[str, dict[str, Any]] = {}
    balanced_predictions = None

    for name, estimator in _create_prescribed_models().items():
        pipe = build_pipeline(estimator, NUMERIC, CATEGORICAL)
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        results[name] = metrics
        print(" ", _format_metric_line(name, metrics))
        if name == "logistic_balanced":
            balanced_predictions = pipe.predict(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        NUMERIC,
        CATEGORICAL,
    )
    cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    print(
        f"\n5-fold CV F1 (logistic_balanced): "
        f"{cv_scores.mean():.3f} \u00b1 {cv_scores.std():.3f}"
    )

    # Leakage experiment: intentionally adds final_bill_raised (post-outcome field)
    leak_train = df.loc[X_train.index, LEAKAGE_FEATURES]
    leak_test = df.loc[X_test.index, LEAKAGE_FEATURES]
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        NUMERIC,
        LEAKAGE_CATEGORICAL,
    )
    leak_pipe.fit(leak_train, y_train)
    leak_metrics = evaluate(leak_pipe, leak_test, y_test)
    results["leakage"] = leak_metrics

    print("\nLeakage experiment [INTENTIONALLY INVALID FOR PRODUCTION USE]:")
    print(" ", _format_metric_line("leakage", leak_metrics))

    groups = df.loc[X_test.index, "area_type"]
    fairness = group_report(y_test, balanced_predictions, groups)
    print("\nFairness report (logistic_balanced on test set by area_type):")
    print(fairness.to_string())

    metrics_path = DEFAULT_METRICS_PATH
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to: {metrics_path.as_posix()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
