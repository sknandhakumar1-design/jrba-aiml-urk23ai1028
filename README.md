# Malligai Fibernet (ConnectPlus) — JRBA AI/ML Developer Assessment

Customer churn analysis, leak-free churn modeling, and NLP support-ticket classification for **Malligai Fibernet** (Madurai).

## Commands

| Task | Command | Purpose |
|---|---|---|
| Task 1 | `python prep.py` | Clean and explore customer data |
| Task 2 | `python train.py` | Train, compare and evaluate churn models |
| Task 3 | `python tickets.py "Net not working since morning"` | Classify a support ticket |

## Task 4 — Debugging, Testing & Version Control

- **Objective:** Identify six defects in `ml_utils.py`, expose each with a failing pytest test before fixing, commit each test + fix in its own `Fix:` commit, and run automated CI tests.
- **Six Fixed Functions in `ml_utils.py`:** `encode_labels`, `split_and_scale`, `apply_threshold`, `confusion_counts`, `precision_recall`, and `f1`.
- **Bug Documentation:** See [BUGS.md](BUGS.md).
- **Task 4 Deliverables:** Stored in `Task04_ModelEvaluation/` (`URK23AI1028_Nandha_AIMLEngineer_Task04_ModelEvaluationReport.pdf` and `URK23AI1028_Nandha_AIMLEngineer_Task04_EvaluationMetrics.xlsx`).
- **GitHub Actions Workflow:** Defined in `.github/workflows/tests.yml` (runs `python -m pytest -v` on Python 3.12 on `push` and `pull_request`).

## Running Tests

```bash
python -m pytest -v
```
