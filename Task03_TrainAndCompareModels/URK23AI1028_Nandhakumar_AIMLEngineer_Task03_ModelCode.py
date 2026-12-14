"""COTPOT Task 03 Model Training & Comparison wrapper importing root train.py."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train import (  # noqa: E402
    CATEGORICAL,
    FEATURES,
    LEAKAGE_CATEGORICAL,
    LEAKAGE_FEATURES,
    NUMERIC,
    TARGET,
    build_pipeline,
    evaluate,
    group_report,
    main,
    split_data,
    validate_dataset,
)

__all__ = [
    "CATEGORICAL",
    "FEATURES",
    "LEAKAGE_CATEGORICAL",
    "LEAKAGE_FEATURES",
    "NUMERIC",
    "TARGET",
    "build_pipeline",
    "evaluate",
    "group_report",
    "main",
    "split_data",
    "validate_dataset",
]

if __name__ == "__main__":
    sys.exit(main())
