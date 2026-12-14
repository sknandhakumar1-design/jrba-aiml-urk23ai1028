"""Support ticket NLP classification and human-review routing for Malligai Fibernet."""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]

DEFAULT_TICKETS_PATH = Path("data") / "tickets.csv"


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 6
def clean_text(text: str) -> str:
    """Lowercase text, keep only a-z, 0-9, and single spaces, and strip edges."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"[^a-z0-9 ]", " ", cleaned)
    cleaned = re.sub(r" +", " ", cleaned)
    return cleaned.strip()


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 6
def build_text_model() -> Pipeline:
    """Return the prescribed TF-IDF (1-2 grams) + MultinomialNB(alpha=0.1) pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


def _validate_tickets_df(df: pd.DataFrame) -> None:
    """Validate that required ticket columns exist and have valid non-empty labels."""
    required = {"text", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Tickets DataFrame must not be empty.")
    if df["text"].isna().any() or df["category"].isna().any():
        raise ValueError("Tickets DataFrame must not contain NaN text or category values.")
    if (df["category"].astype(str).str.strip() == "").any():
        raise ValueError("Tickets DataFrame must not contain empty category labels.")


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 6
def train_and_evaluate(
    df: pd.DataFrame,
) -> tuple[Pipeline, dict[str, float], pd.Series, pd.Series]:
    """Perform a stratified 75/25 split, fit the NLP pipeline, and evaluate."""
    _validate_tickets_df(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )

    model = build_text_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 6
def top_words(model: Pipeline, category: str, n: int = 5) -> list[str]:
    """Return top n words/bigrams by feature_log_prob_ for category (ties A-Z)."""
    nb = model.named_steps["nb"]
    tfidf = model.named_steps["tfidf"]
    classes = list(nb.classes_)
    if category not in classes:
        raise ValueError(f"Unknown category: {category!r}. Expected one of {classes}.")
    if n <= 0:
        return []

    cat_idx = classes.index(category)
    log_probs = nb.feature_log_prob_[cat_idx]
    feature_names = tfidf.get_feature_names_out()

    ranked = sorted(
        zip(log_probs, feature_names),
        key=lambda item: (-float(item[0]), str(item[1])),
    )
    return [str(word) for _, word in ranked[:n]]


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 6
def predict_ticket(
    model: Pipeline,
    text: str,
    min_confidence: float = 0.5,
) -> tuple[str, float]:
    """Predict category and confidence, routing uncertain tickets to 'needs_human'."""
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0.0 and 1.0.")

    safe_text = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    probabilities = model.predict_proba([safe_text])[0]
    best_idx = int(probabilities.argmax())
    raw_prob = float(probabilities[best_idx])
    rounded_prob = round(raw_prob, 2)
    predicted_category = str(model.classes_[best_idx])

    if raw_prob < min_confidence:
        return ("needs_human", rounded_prob)
    return (predicted_category, rounded_prob)


def _resolve_tickets_path() -> Path:
    """Locate data/tickets.csv relative to CWD or module directory."""
    if DEFAULT_TICKETS_PATH.exists():
        return DEFAULT_TICKETS_PATH
    return Path(__file__).resolve().parent / DEFAULT_TICKETS_PATH


# AI-assisted (Google Gemini), checked by me — AI_Log S.No 6
def main(argv: list[str] | None = None) -> int:
    """Train on all tickets and classify the CLI-supplied support message."""
    args = sys.argv[1:] if argv is None else list(argv)
    ticket_text = " ".join(args).strip()
    if not ticket_text:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv(_resolve_tickets_path(), dtype=str, keep_default_na=False)
    _validate_tickets_df(df)

    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(model, ticket_text)
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
