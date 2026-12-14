"""Automated tests for Task 2 churn model training, evaluation, and fairness."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import prep
import train


def _make_synthetic_clean_df(n_rows: int = 20) -> pd.DataFrame:
    """Create a small cleaned DataFrame for isolated unit tests."""
    rows = []
    for idx in range(n_rows):
        churn_val = 1 if idx % 4 == 0 else 0
        rows.append(
            {
                "customer_id": f"MFN{1000 + idx}",
                "area": "Melur" if idx % 2 == 0 else "Madurai City",
                "area_type": "Rural" if idx % 2 == 0 else "Urban",
                "plan": ["Basic", "Plus", "Pro"][idx % 3],
                "monthly_fee": [499, 699, 999][idx % 3],
                "tenure_months": 6 + idx,
                "avg_speed_mbps": None if idx % 5 == 0 else 40.0 + idx * 3.5,
                "outages_last_3m": idx % 4,
                "support_calls_last_3m": (idx % 3) + churn_val * 2,
                "late_payments_last_6m": idx % 2,
                "payment_mode": ["AutoPay", "Cash", "UPI"][idx % 3],
                "final_bill_raised": "Yes" if churn_val == 1 else "No",
                "churned": churn_val,
            }
        )
    return pd.DataFrame(rows)


def test_feature_definitions_and_exclusions() -> None:
    assert train.NUMERIC == [
        "tenure_months",
        "monthly_fee",
        "avg_speed_mbps",
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ]
    assert train.CATEGORICAL == ["plan", "payment_mode"]
    assert train.FEATURES == train.NUMERIC + train.CATEGORICAL
    assert train.TARGET == "churned"

    forbidden = {"customer_id", "area", "area_type", "final_bill_raised", "churned"}
    assert forbidden.isdisjoint(set(train.FEATURES))


def test_split_data_stratification_indices_and_validation() -> None:
    df = _make_synthetic_clean_df(20)
    df.index = [100 + i for i in range(len(df))]

    X_train, X_test, y_train, y_test = train.split_data(df)
    X_train_2, X_test_2, y_train_2, y_test_2 = train.split_data(df)

    assert len(X_train) == 15
    assert len(X_test) == 5
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert set(X_train.index).union(set(X_test.index)) == set(df.index)
    assert y_train.index.equals(X_train.index)
    assert y_test.index.equals(X_test.index)
    assert X_train.equals(X_train_2)
    assert X_test.equals(X_test_2)
    assert pytest.approx(y_test.mean(), abs=0.1) == df["churned"].mean()

    with pytest.raises(ValueError):
        train.split_data(df.drop(columns=["plan"]))

    bad_target = df.copy()
    bad_target.loc[bad_target.index[0], "churned"] = 2
    with pytest.raises(ValueError):
        train.split_data(bad_target)


def test_build_pipeline_prevents_leakage_and_handles_unknown_categories() -> None:
    pipe = train.build_pipeline(LogisticRegression(max_iter=1000))
    assert isinstance(pipe, Pipeline)

    preprocessor = pipe.named_steps["preprocessor"]
    assert isinstance(preprocessor, ColumnTransformer)

    transformers = {name: tr for name, tr, _ in preprocessor.transformers}
    num_pipe = transformers["numeric"]
    cat_enc = transformers["categorical"]
    assert isinstance(num_pipe, Pipeline)
    assert isinstance(num_pipe.named_steps["imputer"], SimpleImputer)
    assert num_pipe.named_steps["imputer"].strategy == "median"
    assert isinstance(num_pipe.named_steps["scaler"], StandardScaler)
    assert isinstance(cat_enc, OneHotEncoder)
    assert cat_enc.handle_unknown == "ignore"

    # Verify imputer fits on X_train only and ignores extreme test outliers
    X_train = pd.DataFrame(
        {
            "tenure_months": [10, 20, 30, 40],
            "monthly_fee": [499, 699, 699, 999],
            "avg_speed_mbps": [10.0, 20.0, 30.0, None],
            "outages_last_3m": [0, 1, 2, 3],
            "support_calls_last_3m": [0, 1, 3, 4],
            "late_payments_last_6m": [0, 0, 1, 1],
            "plan": ["Basic", "Plus", "Plus", "Pro"],
            "payment_mode": ["AutoPay", "UPI", "Cash", "Cash"],
        }
    )
    y_train = pd.Series([0, 0, 1, 1])

    X_test = pd.DataFrame(
        {
            "tenure_months": [15, 25],
            "monthly_fee": [599, 899],
            "avg_speed_mbps": [99999.0, None],
            "outages_last_3m": [1, 2],
            "support_calls_last_3m": [0, 4],
            "late_payments_last_6m": [0, 1],
            "plan": ["EnterpriseUnknown", "Basic"],
            "payment_mode": ["CryptoUnknown", "Cash"],
        }
    )

    pipe.fit(X_train, y_train)
    fitted_imputer = pipe.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
    assert fitted_imputer.statistics_[2] == pytest.approx(20.0)

    preds = pipe.predict(X_test)
    assert len(preds) == 2


def test_evaluate_metrics_zero_division_and_json_serializable() -> None:
    X = pd.DataFrame({"x": [0, 1, 2, 3]})
    y_true = pd.Series([0, 0, 1, 1])

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X, y_true)
    res = train.evaluate(dummy, X, y_true)

    assert set(res.keys()) == {"accuracy", "precision", "recall", "f1", "confusion"}
    assert res["accuracy"] == 0.5
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["f1"] == 0.0
    assert res["confusion"] == [[2, 0], [2, 0]]
    assert isinstance(res["accuracy"], float)
    assert isinstance(res["confusion"][0][0], int)
    json.dumps(res)


def test_group_report_hidden_case_sorting_alignment_and_validation() -> None:
    report = train.group_report(
        [1, 0, 0, 1, 1],
        [1, 1, 0, 0, 1],
        ["B", "A", "A", "B", "B"],
    )
    assert list(report.columns) == [
        "customers",
        "actual_churn_pct",
        "predicted_churn_pct",
        "recall",
    ]
    assert list(report.index) == ["A", "B"]
    assert report.loc["A"].to_dict() == {
        "customers": 2.0,
        "actual_churn_pct": 0.0,
        "predicted_churn_pct": 50.0,
        "recall": 0.0,
    }
    assert report.loc["B"].to_dict() == {
        "customers": 3.0,
        "actual_churn_pct": 100.0,
        "predicted_churn_pct": 66.7,
        "recall": 0.667,
    }

    # Misaligned pandas Series indices must align by row position and sort A-Z
    s_true = pd.Series([1, 0, 1], index=[10, 20, 30])
    s_pred = pd.Series([1, 0, 0], index=[1, 2, 3])
    s_grp = pd.Series(["Zeta", "Alpha", "Zeta"], index=[99, 88, 77])
    aligned = train.group_report(s_true, s_pred, s_grp)
    assert list(aligned.index) == ["Alpha", "Zeta"]
    assert aligned.loc["Alpha", "recall"] == 0.0
    assert aligned.loc["Zeta", "recall"] == 0.5

    with pytest.raises(ValueError):
        train.group_report([1, 0], [1], ["A", "B"])

    with pytest.raises(ValueError):
        train.group_report([1, 0], [1, 0], ["A", None])


def test_official_dataset_training_workflow_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "customers.csv", data_dir / "customers.csv")

    exit_code = train.main([])
    assert exit_code == 0

    metrics_file = tmp_path / "out" / "metrics.json"
    assert metrics_file.is_file()
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

    assert list(metrics.keys()) == [
        "baseline",
        "logistic",
        "logistic_balanced",
        "tree",
        "leakage",
    ]
    assert metrics["baseline"] == {
        "accuracy": 0.733,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "confusion": [[110, 0], [40, 0]],
    }
    assert metrics["logistic"]["recall"] == pytest.approx(0.375, abs=0.01)
    assert metrics["logistic_balanced"]["recall"] == pytest.approx(0.600, abs=0.01)
    assert metrics["tree"]["f1"] == pytest.approx(0.296, abs=0.01)
    assert metrics["leakage"]["f1"] == pytest.approx(0.987, abs=0.01)


def test_validate_empty_df_and_task03_wrapper_imports_train() -> None:
    import importlib.util

    empty_df = pd.DataFrame(columns=[*train.FEATURES, train.TARGET])
    with pytest.raises(ValueError):
        train.validate_dataset(empty_df, train.FEATURES)

    wrapper_path = (
        PROJECT_ROOT
        / "Task03_TrainAndCompareModels"
        / "URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelCode.py"
    )
    spec = importlib.util.spec_from_file_location("task03_wrapper", wrapper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.split_data is train.split_data
    assert mod.build_pipeline is train.build_pipeline
    assert mod.evaluate is train.evaluate
    assert mod.group_report is train.group_report
    assert not hasattr(mod, "clean_text")
