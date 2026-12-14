"""COTPOT Task 3 code submission entry point reusing root tickets.py."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tickets import (  # noqa: E402
    CATEGORIES,
    build_text_model,
    clean_text,
    main,
    predict_ticket,
    top_words,
    train_and_evaluate,
)

__all__ = [
    "CATEGORIES",
    "build_text_model",
    "clean_text",
    "main",
    "predict_ticket",
    "top_words",
    "train_and_evaluate",
]

if __name__ == "__main__":
    sys.exit(main())
