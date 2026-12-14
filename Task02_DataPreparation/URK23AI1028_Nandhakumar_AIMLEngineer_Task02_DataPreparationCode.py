"""COTPOT Task 02 Data Preparation wrapper importing root prep.py."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prep import (  # noqa: E402
    CHURN_LABEL_MAP,
    COUNT_COLUMNS,
    churn_rate_by,
    clean_customers,
    load_raw,
    main,
    save_eda_chart,
)

__all__ = [
    "CHURN_LABEL_MAP",
    "COUNT_COLUMNS",
    "churn_rate_by",
    "clean_customers",
    "load_raw",
    "main",
    "save_eda_chart",
]

if __name__ == "__main__":
    sys.exit(main())
