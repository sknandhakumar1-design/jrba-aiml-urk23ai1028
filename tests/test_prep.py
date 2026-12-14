"""Automated tests for Task 1 customer data preparation and EDA."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import prep

COLUMNS = [
    "customer_id",
    "area",
    "area_type",
    "plan",
    "monthly_fee",
    "tenure_months",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
    "payment_mode",
    "final_bill_raised",
    "churned",
]


def _make_row(**overrides: str) -> dict[str, str]:
    """Return a valid raw string customer record with optional field overrides."""
    base = {
        "customer_id": "MFN9001",
        "area": "Melur",
        "area_type": "Rural",
        "plan": "Plus",
        "monthly_fee": "699",
        "tenure_months": "12",
        "avg_speed_mbps": "75.5",
        "outages_last_3m": "1",
        "support_calls_last_3m": "0",
        "late_payments_last_6m": "0",
        "payment_mode": "UPI",
        "final_bill_raised": "No",
        "churned": "No",
    }
    base.update(overrides)
    return base


def test_load_raw_preserves_strings_and_empty_values(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    df_in = pd.DataFrame(
        [
            _make_row(
                customer_id=" MFN1001 ",
                monthly_fee="Rs 1,099",
                avg_speed_mbps="",
                tenure_months="0",
            )
        ],
        columns=COLUMNS,
    )
    df_in.to_csv(csv_path, index=False)

    loaded = prep.load_raw(csv_path)

    assert list(loaded.columns) == COLUMNS
    assert loaded.loc[0, "customer_id"] == " MFN1001 "
    assert loaded.loc[0, "monthly_fee"] == "Rs 1,099"
    assert loaded.loc[0, "avg_speed_mbps"] == ""
    assert loaded.loc[0, "tenure_months"] == "0"
    assert all(isinstance(val, str) for val in loaded.iloc[0])


def test_clean_customers_applies_all_rules_without_mutating_input() -> None:
    rows = [
        # Valid row with whitespace, lowercase area_type, uppercase plan, Rs+comma fee
        _make_row(
            customer_id=" MFN001 ",
            area=" Madurai City ",
            area_type=" urban ",
            plan=" PLUS ",
            monthly_fee=" Rs 1,099 ",
            tenure_months=" 10 ",
            avg_speed_mbps=" 95.4 ",
            outages_last_3m=" 2 ",
            support_calls_last_3m=" 1 ",
            late_payments_last_6m=" 0 ",
            payment_mode=" AutoPay ",
            final_bill_raised=" No ",
            churned=" yes ",
        ),
        # Dropped by R4: empty churned (even though same customer_id as next row)
        _make_row(customer_id="MFN002", churned=""),
        # Kept after R4 dropped the empty-churn MFN002 above; tests R4 precedes R5
        _make_row(
            customer_id="MFN002",
            area_type="rural",
            plan="basic",
            monthly_fee="Rs 499",
            avg_speed_mbps="",
            churned="NO",
        ),
        # Dropped by R5: duplicate of MFN001 (keep first)
        _make_row(customer_id="MFN001", churned="No", monthly_fee="499"),
        # Dropped by R4: invalid churn string
        _make_row(customer_id="MFN003", churned="Maybe"),
        # Dropped by R6: empty tenure
        _make_row(customer_id="MFN004", tenure_months="", churned="No"),
        # Dropped by R6: zero tenure
        _make_row(customer_id="MFN005", tenure_months="0", churned="No"),
        # Dropped by R6: negative tenure
        _make_row(customer_id="MFN006", tenure_months="-3", churned="Yes"),
        # Dropped by R6: non-integer tenure
        _make_row(customer_id="MFN007", tenure_months="2.5", churned="No"),
        # Valid row with invalid avg_speed_mbps -> becomes NaN (not imputed)
        _make_row(
            customer_id="MFN008",
            plan="pro",
            monthly_fee="999",
            avg_speed_mbps="N/A",
            churned="Yes",
        ),
    ]
    raw = pd.DataFrame(rows, columns=COLUMNS)
    raw_snapshot = raw.copy(deep=True)

    clean = prep.clean_customers(raw)

    # Input DataFrame must remain untouched
    pd.testing.assert_frame_equal(raw, raw_snapshot)

    # Column order and reset index preserved
    assert list(clean.columns) == COLUMNS
    assert list(clean.index) == [0, 1, 2]
    assert list(clean["customer_id"]) == ["MFN001", "MFN002", "MFN008"]

    # R2 Title Case & R3 monthly_fee integer
    assert list(clean["area_type"]) == ["Urban", "Rural", "Rural"]
    assert list(clean["plan"]) == ["Plus", "Basic", "Pro"]
    assert list(clean["monthly_fee"]) == [1099, 499, 999]
    assert pd.api.types.is_integer_dtype(clean["monthly_fee"])

    # R4 binary churned
    assert list(clean["churned"]) == [1, 0, 1]
    assert pd.api.types.is_integer_dtype(clean["churned"])

    # R6 tenure integer
    assert list(clean["tenure_months"]) == [10, 12, 12]
    assert pd.api.types.is_integer_dtype(clean["tenure_months"])

    # R7 avg_speed_mbps numeric with NaN preserved (not filled)
    assert pd.api.types.is_numeric_dtype(clean["avg_speed_mbps"])
    assert clean.loc[0, "avg_speed_mbps"] == pytest.approx(95.4)
    assert pd.isna(clean.loc[1, "avg_speed_mbps"])
    assert pd.isna(clean.loc[2, "avg_speed_mbps"])

    # R8 count columns integer
    for col in ("outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"):
        assert pd.api.types.is_integer_dtype(clean[col])


def test_clean_customers_raises_on_invalid_fee_or_counts() -> None:
    bad_fee = pd.DataFrame([_make_row(monthly_fee="abc")], columns=COLUMNS)
    with pytest.raises(ValueError):
        prep.clean_customers(bad_fee)

    bad_count = pd.DataFrame([_make_row(outages_last_3m="1.5")], columns=COLUMNS)
    with pytest.raises(ValueError):
        prep.clean_customers(bad_count)


def test_churn_rate_by_sorting_rounding_and_immutability() -> None:
    df = pd.DataFrame(
        {
            "payment_mode": ["UPI", "Cash", "UPI", "AutoPay", "Cash", "Cash"],
            "support_calls_last_3m": [10, 2, 0, 2, 10, 2],
            "churned": [1, 0, 0, 0, 0, 1],
        }
    )
    snapshot = df.copy(deep=True)

    pm_rates = prep.churn_rate_by(df, "payment_mode")
    assert isinstance(pm_rates, pd.Series)
    assert list(pm_rates.index) == ["AutoPay", "Cash", "UPI"]
    assert pm_rates.to_dict() == {"AutoPay": 0.0, "Cash": 33.3, "UPI": 50.0}

    sc_rates = prep.churn_rate_by(df, "support_calls_last_3m")
    assert list(sc_rates.index) == [0, 2, 10]
    assert sc_rates.to_dict() == {0: 0.0, 2: 33.3, 10: 50.0}

    pd.testing.assert_frame_equal(df, snapshot)


def test_official_dataset_checkpoints() -> None:
    official_path = PROJECT_ROOT / "data" / "customers.csv"
    raw = prep.load_raw(official_path)
    clean = prep.clean_customers(raw)

    assert len(raw) == 621
    assert len(clean) == 600
    assert list(clean.columns) == COLUMNS
    assert clean["churned"].sum() == 158
    assert round(float(clean["churned"].mean() * 100), 1) == 26.3
    assert int(clean["avg_speed_mbps"].isna().sum()) == 31
    assert set(clean["plan"]) == {"Basic", "Plus", "Pro"}
    assert set(clean["payment_mode"]) == {"AutoPay", "Cash", "UPI"}

    fee_means = clean.groupby("plan")["monthly_fee"].mean().round(1).to_dict()
    assert fee_means == {"Basic": 487.5, "Plus": 688.8, "Pro": 991.2}

    assert prep.churn_rate_by(clean, "payment_mode").to_dict() == {
        "AutoPay": 15.9,
        "Cash": 37.9,
        "UPI": 23.8,
    }
    assert prep.churn_rate_by(clean, "support_calls_last_3m").to_dict() == {
        0: 17.5,
        1: 20.5,
        2: 32.4,
        3: 33.9,
        4: 58.6,
        5: 71.4,
        6: 66.7,
    }
    assert prep.churn_rate_by(clean, "area_type").to_dict() == {
        "Rural": 27.8,
        "Urban": 25.2,
    }


def test_main_custom_path_creates_outputs_and_prints_exact_four_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_csv = tmp_path / "custom_customers.csv"
    sample = pd.DataFrame(
        [
            _make_row(
                customer_id="MFN101",
                payment_mode="AutoPay",
                support_calls_last_3m="0",
                avg_speed_mbps="",
                churned="Yes",
            ),
            _make_row(
                customer_id="MFN102",
                payment_mode="Cash",
                support_calls_last_3m="1",
                avg_speed_mbps="50.0",
                churned="No",
            ),
            _make_row(
                customer_id="MFN103",
                payment_mode="UPI",
                support_calls_last_3m="2",
                avg_speed_mbps="60.0",
                churned="",
            ),
        ],
        columns=COLUMNS,
    )
    sample.to_csv(custom_csv, index=False)

    exit_code = prep.main([str(custom_csv)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    assert lines == [
        "Raw rows: 3",
        "Clean rows: 2",
        "Churn rate: 50.0%",
        "Missing avg_speed_mbps: 1",
    ]
    assert (tmp_path / "out" / "customers_clean.csv").is_file()
    assert (tmp_path / "out" / "eda.png").is_file()
    cleaned_out = pd.read_csv(tmp_path / "out" / "customers_clean.csv")
    assert len(cleaned_out) == 2
    assert list(cleaned_out.columns) == COLUMNS


def test_main_default_path_in_temp_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sample = pd.DataFrame(
        [
            _make_row(customer_id="MFN201", churned="No", avg_speed_mbps="40.0"),
            _make_row(customer_id="MFN202", churned="Yes", avg_speed_mbps=""),
        ],
        columns=COLUMNS,
    )
    sample.to_csv(data_dir / "customers.csv", index=False)

    exit_code = prep.main([])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip().splitlines() == [
        "Raw rows: 2",
        "Clean rows: 2",
        "Churn rate: 50.0%",
        "Missing avg_speed_mbps: 1",
    ]
    assert (tmp_path / "out" / "customers_clean.csv").is_file()
    assert (tmp_path / "out" / "eda.png").is_file()


def test_clean_customers_handles_rs_variants_and_task02_wrapper_imports_prep() -> None:
    import importlib.util

    raw = pd.DataFrame(
        [
            _make_row(customer_id="MFN910", monthly_fee="Rs. 699"),
            _make_row(customer_id="MFN911", monthly_fee="1,099 Rs"),
        ],
        columns=COLUMNS,
    )
    cleaned = prep.clean_customers(raw)
    assert list(cleaned["monthly_fee"]) == [699, 1099]

    wrapper_path = (
        PROJECT_ROOT
        / "Task02_DataPreparation"
        / "URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationCode.py"
    )
    spec = importlib.util.spec_from_file_location("task02_wrapper", wrapper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.clean_customers is prep.clean_customers
    assert mod.load_raw is prep.load_raw
    assert not hasattr(mod, "split_data")
