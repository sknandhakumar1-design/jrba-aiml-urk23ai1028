"""Automated tests for Task 3 support ticket NLP classification."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tickets


def test_clean_text_rules_and_edge_cases() -> None:
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"
    assert tickets.clean_text("   MFN1042: net varala, slow!!  ") == "mfn1042 net varala slow"
    assert tickets.clean_text("இணையம் வேலை செய்யவில்லை") == ""
    assert tickets.clean_text("") == ""
    assert tickets.clean_text(None) == ""  # type: ignore[arg-type]


def test_build_text_model_exact_configuration() -> None:
    assert tickets.CATEGORIES == [
        "billing",
        "installation",
        "no_connection",
        "slow_speed",
    ]
    model = tickets.build_text_model()
    assert isinstance(model, Pipeline)
    assert list(model.named_steps.keys()) == ["tfidf", "nb"]

    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    assert isinstance(tfidf, TfidfVectorizer)
    assert tfidf.preprocessor is tickets.clean_text
    assert tfidf.ngram_range == (1, 2)
    assert tfidf.stop_words is None
    assert isinstance(nb, MultinomialNB)
    assert nb.alpha == pytest.approx(0.1)


def test_train_and_evaluate_official_dataset_and_no_leakage() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "tickets.csv", dtype=str, keep_default_na=False)
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    model_2, metrics_2, X_test_2, y_test_2 = tickets.train_and_evaluate(df)

    assert len(X_test) == 60
    assert len(y_test) == 60
    assert X_test.index.equals(X_test_2.index)
    assert y_test.equals(y_test_2)
    assert metrics == metrics_2
    assert metrics["accuracy"] == pytest.approx(0.967, abs=0.002)
    assert metrics["macro_f1"] == pytest.approx(0.963, abs=0.002)

    # Stratification preserved
    expected_counts = {"billing": 17, "installation": 12, "no_connection": 16, "slow_speed": 15}
    assert y_test.value_counts().to_dict() == expected_counts

    # Test-only token must not leak into fitted vocabulary
    synth = pd.DataFrame(
        {
            "text": [f"billing issue {i}" for i in range(6)] + [f"speed slow {i}" for i in range(6)],
            "category": ["billing"] * 6 + ["slow_speed"] * 6,
        }
    )
    # Place unique token in row 0..11 deterministically by replacing one test row after checking split
    s_model, _, s_X_test, _ = tickets.train_and_evaluate(synth)
    test_idx = s_X_test.index[0]
    synth.loc[test_idx, "text"] = "zzz_test_only_token_xyz"
    s_model_2, _, _, _ = tickets.train_and_evaluate(synth)
    vocab = set(s_model_2.named_steps["tfidf"].get_feature_names_out())
    assert "zzz_test_only_token_xyz" not in vocab

    with pytest.raises(ValueError):
        tickets.train_and_evaluate(df.drop(columns=["category"]))


def test_top_words_official_and_tie_breaking() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "tickets.csv", dtype=str, keep_default_na=False)
    model, _, _, _ = tickets.train_and_evaluate(df)

    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]
    assert tickets.top_words(model, "billing") == ["bill", "for", "but", "payment", "month"]

    with pytest.raises(ValueError):
        tickets.top_words(model, "unknown_category")

    # Verify alphabetical tie-breaking when feature_log_prob_ values are equal
    tiny = pd.DataFrame(
        {
            "text": ["zebra", "alpha", "mango", "speed"],
            "category": ["billing", "billing", "billing", "slow_speed"],
        }
    )
    tiny_model = tickets.build_text_model().fit(tiny["text"], tiny["category"])
    tiny_model.named_steps["nb"].feature_log_prob_[0] = np.full(
        len(tiny_model.named_steps["tfidf"].get_feature_names_out()), -1.0
    )
    assert tickets.top_words(tiny_model, "billing", 3) == ["alpha", "mango", "speed"]


def test_predict_ticket_confidence_threshold_empty_and_tamil() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "tickets.csv", dtype=str, keep_default_na=False)
    full_model = tickets.build_text_model().fit(df["text"], df["category"])

    cat, prob = tickets.predict_ticket(full_model, "Net not working since morning")
    assert cat == "no_connection"
    assert isinstance(cat, str)
    assert prob == 1.0

    hello_cat, hello_prob = tickets.predict_ticket(full_model, "hello")
    assert hello_cat == "needs_human"
    assert hello_prob == 0.36

    tamil_cat, tamil_prob = tickets.predict_ticket(full_model, "இணையம் வேலை செய்யவில்லை")
    assert tamil_cat == "needs_human"
    assert tamil_prob == 0.28

    empty_cat, empty_prob = tickets.predict_ticket(full_model, "")
    assert empty_cat == "needs_human"
    assert empty_prob == 0.28

    # Raw probability (0.496) < 0.5 must return needs_human even though rounded prob is 0.50
    class _BoundaryModel:
        classes_ = np.array(["billing", "slow_speed"])

        def predict_proba(self, texts: list[str]) -> np.ndarray:
            return np.array([[0.496, 0.504]])

    # Flip so 0.496 is max? Use 0.496 vs 0.252 vs 0.252
    class _StrictRawBoundaryModel:
        classes_ = np.array(["billing", "slow_speed", "installation"])

        def predict_proba(self, texts: list[str]) -> np.ndarray:
            return np.array([[0.496, 0.252, 0.252]])

    b_cat, b_prob = tickets.predict_ticket(_StrictRawBoundaryModel(), "test", min_confidence=0.5)  # type: ignore[arg-type]
    assert b_cat == "needs_human"
    assert b_prob == 0.5

    with pytest.raises(ValueError):
        tickets.predict_ticket(full_model, "hello", min_confidence=1.2)


def test_cli_predictions_and_missing_input_handling(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert tickets.main(["Net not working since morning"]) == 0
    assert capsys.readouterr().out.strip() == "no_connection (1.00)"

    assert tickets.main(["hello"]) == 0
    assert capsys.readouterr().out.strip() == "needs_human (0.36) - send to a support agent"

    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == 'Usage: python tickets.py "<ticket text>"'
    assert "Traceback" not in captured.err

    # Verify real subprocess exit code 1 and clean stderr with no traceback
    proc = subprocess.run(
        [sys.executable, "tickets.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr.strip() == 'Usage: python tickets.py "<ticket text>"'
    assert "Traceback" not in proc.stderr


def test_cli_tamil_script_routes_to_needs_human_and_top_words_nonpositive_n(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert tickets.main(["இணையம் வேலை செய்யவில்லை"]) == 0
    assert capsys.readouterr().out.strip() == "needs_human (0.28) - send to a support agent"

    df = pd.read_csv(PROJECT_ROOT / "data" / "tickets.csv", dtype=str, keep_default_na=False)
    model, _, _, _ = tickets.train_and_evaluate(df)
    assert tickets.top_words(model, "billing", n=0) == []
