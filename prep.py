"""Data preparation and exploratory analysis for Malligai Fibernet customers."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import pandas as pd

COUNT_COLUMNS = (
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
)
CHURN_LABEL_MAP = {"yes": 1, "no": 0}
DEFAULT_INPUT_PATH = Path("data") / "customers.csv"
DEFAULT_OUTPUT_DIR = Path("out")


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the raw customer CSV preserving every field as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _to_whole_int(series: pd.Series, column_name: str) -> pd.Series:
    """Convert a cleaned string series into whole-number int64 values."""
    numeric = pd.to_numeric(series, errors="raise")
    if (numeric % 1 != 0).any():
        raise ValueError(f"Column '{column_name}' must contain whole numbers.")
    return numeric.astype("int64")


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 3
def clean_customers(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the customer DataFrame using rules R1-R8."""
    original_columns = list(raw.columns)
    df = raw.copy()

    # R1: Strip leading and trailing whitespace from every value in every column.
    for column in df.columns:
        df[column] = df[column].fillna("").astype(str).str.strip()

    # R2: Standardize plan and area_type to Title Case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Clean monthly_fee ("Rs 1,099" -> 1099) and cast to integer.
    fee_cleaned = (
        df["monthly_fee"]
        .str.replace(r"(?i)rs\.?", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = _to_whole_int(fee_cleaned, "monthly_fee")

    # R4: Encode churned ("Yes" -> 1, "No" -> 0, case-insensitive); drop unknowns.
    df["churned"] = df["churned"].str.lower().map(CHURN_LABEL_MAP)
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype("int64")

    # R5: Drop duplicate customer_id rows, keeping the first occurrence.
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()

    # R6: Keep whole-number tenure_months >= 1 and convert to integer.
    tenure_numeric = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid_tenure = (
        tenure_numeric.notna() & (tenure_numeric >= 1) & (tenure_numeric % 1 == 0)
    )
    df = df.loc[valid_tenure].copy()
    df["tenure_months"] = tenure_numeric.loc[valid_tenure].astype("int64")

    # R7: Convert avg_speed_mbps to numeric, keeping invalid/empty values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: Convert remaining count columns to integer dtype.
    for column in COUNT_COLUMNS:
        df[column] = _to_whole_int(df[column], column)

    df = df.loc[:, original_columns].reset_index(drop=True)
    return df


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.Series:
    """Return churn rate (%) rounded to 1 decimal place per value of column."""
    rates = df.groupby(column, sort=True)["churned"].mean().mul(100).round(1)
    rates.name = "churn_rate"
    return rates


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 3
def _plot_churn_bar(
    ax: Axes,
    series: pd.Series,
    title: str,
    xlabel: str,
    bar_color: str,
) -> None:
    """Draw a formatted bar chart with percentage value labels on ax."""
    labels = [str(idx) for idx in series.index]
    values = series.to_list()

    bars = ax.bar(labels, values, color=bar_color, edgecolor="#1B3A57", width=0.58)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#1A202C")
    ax.set_xlabel(xlabel, fontsize=10, labelpad=8, color="#2D3748")
    ax.set_ylabel("Churn Rate (%)", fontsize=10, labelpad=8, color="#2D3748")
    ax.set_facecolor("white")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#A0AEC0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E0")
    ax.spines["bottom"].set_color("#CBD5E0")
    ax.tick_params(axis="both", labelsize=9.5, colors="#2D3748")

    max_val = max(values) if values else 0.0
    ax.set_ylim(0, max(10.0, max_val * 1.18))

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * 0.02 + 0.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1A202C",
        )


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 3
def save_eda_chart(clean: pd.DataFrame, output_path: Path) -> None:
    """Generate and save the two-panel EDA chart to output_path."""
    payment_rates = churn_rate_by(clean, "payment_mode")
    support_rates = churn_rate_by(clean, "support_calls_last_3m")

    fig = Figure(figsize=(13, 5.2), dpi=300)
    FigureCanvasAgg(fig)
    ax_left, ax_right = fig.subplots(1, 2)
    fig.patch.set_facecolor("white")

    _plot_churn_bar(
        ax_left,
        payment_rates,
        title="Customer Churn Rate by Payment Mode",
        xlabel="Payment Mode",
        bar_color="#2B6CB0",
    )
    _plot_churn_bar(
        ax_right,
        support_rates,
        title="Customer Churn Rate by Support Calls",
        xlabel="Support Calls in Last 3 Months",
        bar_color="#3182CE",
    )

    fig.suptitle(
        "Malligai Fibernet — Customer Churn Exploration",
        fontsize=13.5,
        fontweight="bold",
        color="#1A202C",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=3.0)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")


def _resolve_input_path(cli_path: str | None) -> Path:
    """Resolve the input CSV path from CLI argument or default locations."""
    if cli_path is not None:
        return Path(cli_path)
    if DEFAULT_INPUT_PATH.exists():
        return DEFAULT_INPUT_PATH
    return Path(__file__).resolve().parent / DEFAULT_INPUT_PATH


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 3
def main(argv: list[str] | None = None) -> int:
    """Run customer data preparation, save outputs, and print summary metrics."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("path", nargs="?", default=None)
    args = parser.parse_args(argv)

    input_path = _resolve_input_path(args.path)
    out_dir = DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(input_path)
    clean = clean_customers(raw)

    raw_rows = len(raw)
    clean_rows = len(clean)
    churn_rate = float(clean["churned"].mean() * 100) if clean_rows else 0.0
    missing_speed = int(clean["avg_speed_mbps"].isna().sum())

    clean.to_csv(out_dir / "customers_clean.csv", index=False)
    save_eda_chart(clean, out_dir / "eda.png")

    print(f"Raw rows: {raw_rows}")
    print(f"Clean rows: {clean_rows}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
