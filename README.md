# ConnectPlus – AI/ML Developer Assessment

- **Student name:** Nandhakumar
- **Register number:** URK23AI1028
- **College and department:** Recorded in JRBA assessment submission form (not stored in repository)
- **Selected job role:** AI/ML Developer
- **Project/scenario name:** ConnectPlus – Malligai Fibernet

AI/ML Developer assessment project for ConnectPlus, featuring customer churn analysis and prediction, model comparison, fairness evaluation, NLP-based support ticket classification, six documented ML helper bug fixes, automated tests and GitHub Actions CI.

## Project overview

ConnectPlus addresses two operational challenges for **Malligai Fibernet**, a fictional broadband provider in Madurai:

1. **Customer Churn Prediction (Tasks 1–2):** Clean raw customer billing data (`data/customers.csv`), explore churn drivers across payment modes, support calls, and plans, and build a leak-free scikit-learn pipeline comparing `DummyClassifier`, `LogisticRegression`, balanced `LogisticRegression`, and `DecisionTreeClassifier` alongside post-hoc Rural/Urban fairness evaluation.
2. **Support Ticket Classification (Task 3 & Task 5):** Automatically classify WhatsApp customer complaints (`data/tickets.csv`) into `billing`, `installation`, `no_connection`, or `slow_speed` using TF-IDF (1–2 grams) and Multinomial Naive Bayes, routing uncertain, short, or Tamil-script messages to `needs_human`.
3. **Debugging, Testing & CI (Task 4 & Task 6):** Expose and fix six defects in `ml_utils.py` using test-first `pytest` commits, document root causes in `BUGS.md`, run 30 automated tests via GitHub Actions, and compile final reports.

## Folder and file list

- **Root Technical Files:**
  - `prep.py` — Task 1 customer data loading, cleaning (R1–R8), churn-rate summaries, and EDA chart generation
  - `train.py` — Task 2 stratified split, leak-free pipeline training, 5-fold CV, leakage experiment, and group fairness report
  - `tickets.py` — Task 3 NLP preprocessing, TF-IDF + MultinomialNB classifier, `top_words`, and confidence-threshold CLI
  - `ml_utils.py` — Task 4 debugged ML helper module (`encode_labels`, `split_and_scale`, `apply_threshold`, `confusion_counts`, `precision_recall`, `f1`)
  - `MODEL_CARD.md` — Model documentation, fairness analysis, and safe-use boundaries
  - `BUGS.md` — Documentation of all six bugs fixed in `ml_utils.py`
  - `AIML_URK23AI1028_AI_Log.xlsx` — JRBA Task 5 AI Usage Log workbook (`AI_Log` tab)
  - `requirements.txt` — Core runtime and test dependencies (`pandas`, `scikit-learn`, `matplotlib`, `pytest`)
  - `.github/workflows/tests.yml` — GitHub Actions CI workflow (Python 3.12)
- **`data/`:** `customers.csv` (621 raw rows), `tickets.csv` (240 labeled complaints)
- **`tests/`:** `test_ml.py`, `test_prep.py`, `test_train.py`, `test_tickets.py`
- **`Task01_DataUnderstandingAndEDA/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_DataAnalysis_EDA.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_DatasetOverview.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_EDA_Notebook.ipynb`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_AvgMonthlyFeeByPlan.png`
- **`Task02_DataPreparation/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationReport.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task02_CleanedDataset.csv`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationCode.py`
- **`Task03_TrainAndCompareModels/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonReport.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelCode.py`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonResults.xlsx`
- **`Task04_ModelEvaluation/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task04_ModelEvaluationReport.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task04_EvaluationMetrics.xlsx`
- **`Task05_SamplePredictions/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionResults.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task05_SamplePredictions.csv`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionExplanation.pdf`
- **`Task06_ReportGitHubAndDemo/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task06_ProjectReport.pdf`

## Tools used

- **Language:** Python 3.12
- **Libraries:** `pandas`, `scikit-learn`, `matplotlib`, `pytest`
- **Notebooks & Environment:** Jupyter Notebook (`Task01_EDA_Notebook.ipynb`), Git, GitHub Actions
- **AI Assistance:** Google Gemini (Antigravity) — used for pipeline structuring, test drafting, debugging assistance, and report preparation, with all code and outputs independently verified (see `AIML_URK23AI1028_AI_Log.xlsx`)

## How to open or run the project

Clone the repository and install the four dependencies inside a virtual environment:

```bash
git clone https://github.com/sknandhakumar1-design/jrba-aiml-urk23ai1028.git
cd jrba-aiml-urk23ai1028
python -m venv .venv
pip install -r requirements.txt
```

Activate the virtual environment before installing or running commands:

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Run the three JRBA entry-point commands from the repository root:

| Task | Command | Purpose |
|---|---|---|
| Task 1 | `python prep.py` | Clean customer data and generate EDA outputs |
| Task 2 | `python train.py` | Train, compare and evaluate churn prediction models |
| Task 3 | `python tickets.py "Net not working since morning"` | Classify a customer support ticket |

Run the full automated test suite:

```bash
python -m pytest -v
```

## Demo / walkthrough

- **Expected demo video filename:** `URK23AI1028_Nandhakumar_AIMLEngineer_Task06_DemoVideo.mp4` (maximum 3 minutes, showing `python train.py`, three `python tickets.py` runs, and `python -m pytest -v`).
- **Current status:** Not yet recorded or uploaded; the recording will be completed and uploaded to Google Drive separately before final form submission.

## AI Usage Log

- **Workbook:** [AIML_URK23AI1028_AI_Log.xlsx](AIML_URK23AI1028_AI_Log.xlsx) (worksheet `AI_Log`)
- Contains 7 verified entries covering Tasks 1–4 with verbatim prompts, AI response summaries, independent verification steps, decisions, and a 3-line personal reflection.
- Maintained as a local `.xlsx` workbook ready for import into Google Sheets as `AIML_URK23AI1028_AI_Log`.

## Project Tasks

- **[Task 1 — Data Understanding and EDA](Task01_DataUnderstandingAndEDA/):** Cleans 621 raw customer rows to 600 valid records (`prep.py`), preserves 31 missing `avg_speed_mbps` values as `NaN`, and analyzes churn rates by payment mode, support calls, area type, and plan fee.
- **[Task 2 — Data Preparation and Churn Modeling](Task02_DataPreparation/):** Trains and compares 4 churn pipelines (`train.py`) on a 450/150 stratified split (`random_state=42`), runs 5-fold CV, demonstrates `final_bill_raised` data leakage, and evaluates Rural/Urban recall fairness (`MODEL_CARD.md`).
- **[Task 3 — Support Ticket NLP Classification](Task03_TrainAndCompareModels/):** Trains TF-IDF (1–2 grams) + MultinomialNB (`alpha=0.1`) on 240 tickets (`tickets.py`), extracts top words per class, and routes low-confidence (`< 0.50`) messages to `needs_human`.
- **[Task 4 — Debugging, Testing & Version Control](Task04_ModelEvaluation/):** Fixes 6 helper bugs in `ml_utils.py` via test-first `Fix:` commits, documented in [BUGS.md](BUGS.md) and tested in `tests/test_ml.py`.
- **[Task 5 — Sample Predictions](Task05_SamplePredictions/):** Documents genuine churn and NLP ticket predictions in CSV and PDFs alongside the separate JRBA AI Usage Log (`AIML_URK23AI1028_AI_Log.xlsx`).
- **[Task 6 — Final Report, GitHub & Demo](Task06_ReportGitHubAndDemo/):** Consolidates Tasks 1–4 results into `URK23AI1028_Nandhakumar_AIMLEngineer_Task06_ProjectReport.pdf`.

## Model Results

### Churn Prediction (Task 2 — Held-Out Test Set, `n = 150`, `40` Churners)

| Model | Accuracy | Precision | Recall | F1 | Confusion `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---|
| `baseline` (`DummyClassifier`) | 0.733 | 0.000 | 0.000 | 0.000 | `[[110, 0], [40, 0]]` |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 | `[[105, 5], [25, 15]]` |
| `logistic_balanced` *(selected)* | 0.680 | 0.429 | 0.600 | 0.500 | `[[78, 32], [16, 24]]` |
| `tree` (`max_depth=4`) | 0.747 | 0.571 | 0.200 | 0.296 | `[[104, 6], [32, 8]]` |
| `leakage` *(invalid — uses `final_bill_raised`)* | 0.993 | 1.000 | 0.975 | 0.987 | `[[110, 0], [1, 39]]` |

- **5-Fold Cross-Validation (`logistic_balanced`, training rows only):** `0.527 ± 0.055` F1.
- **Fairness (`logistic_balanced` by `area_type`):** Rural (`n=68`, `26.5%` churn, `0.500` recall) vs. Urban (`n=82`, `26.8%` churn, `0.682` recall).
- **Metric Interpretation:** Accuracy measures overall correctness (misleading here because `baseline` scores `0.733` while catching `0` churners). Precision measures how many flagged customers actually churn (`TP / (TP + FP)`), Recall measures how many actual churners are caught (`TP / (TP + FN)`), and F1 is their harmonic mean. `logistic_balanced` is selected because catching 24 vs. 15 churners outweighs extra retention calls (`₹50` call vs. `₹8,388` annual customer revenue). The `leakage` run is invalid for real deployment because `final_bill_raised` occurs after cancellation.

### Support Ticket Classification (Task 3 — Held-Out Test Set, `n = 60`)

- **Accuracy:** `0.967` (`58 / 60`) | **Macro F1:** `0.963`
- **Human-review fallback (`min_confidence=0.50`):** `"hello"` → `needs_human (0.36)`; Tamil-script input → `needs_human (0.28)`.

## Testing and GitHub Actions

- **Local & CI Test Count:** **30 passing tests** (`tests/test_ml.py`: 11, `tests/test_prep.py`: 7, `tests/test_tickets.py`: 6, `tests/test_train.py`: 6).
- **GitHub Actions Workflow:** [tests.yml](.github/workflows/tests.yml) runs `python -m pytest -v` on `ubuntu-latest` with Python 3.12.
- **Actions Page:** https://github.com/sknandhakumar1-design/jrba-aiml-urk23ai1028/actions

## Repository Structure

```text
jrba-aiml-urk23ai1028/
├── README.md
├── requirements.txt
├── .gitignore
├── prep.py
├── train.py
├── MODEL_CARD.md
├── tickets.py
├── ml_utils.py
├── BUGS.md
├── AIML_URK23AI1028_AI_Log.xlsx
├── data/
│   ├── customers.csv
│   └── tickets.csv
├── tests/
│   ├── test_ml.py
│   ├── test_prep.py
│   ├── test_train.py
│   └── test_tickets.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── Task01_DataUnderstandingAndEDA/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task01_AvgMonthlyFeeByPlan.png
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task01_DataAnalysis_EDA.pdf
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task01_DatasetOverview.pdf
│   └── URK23AI1028_Nandhakumar_AIMLEngineer_Task01_EDA_Notebook.ipynb
├── Task02_DataPreparation/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task02_CleanedDataset.csv
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationCode.py
│   └── URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationReport.pdf
├── Task03_TrainAndCompareModels/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelCode.py
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonReport.pdf
│   └── URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonResults.xlsx
├── Task04_ModelEvaluation/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task04_EvaluationMetrics.xlsx
│   └── URK23AI1028_Nandhakumar_AIMLEngineer_Task04_ModelEvaluationReport.pdf
├── Task05_SamplePredictions/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionExplanation.pdf
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionResults.pdf
│   └── URK23AI1028_Nandhakumar_AIMLEngineer_Task05_SamplePredictions.csv
└── Task06_ReportGitHubAndDemo/
    └── URK23AI1028_Nandhakumar_AIMLEngineer_Task06_ProjectReport.pdf
```
