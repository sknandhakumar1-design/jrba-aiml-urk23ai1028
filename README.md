# ConnectPlus – AI/ML Developer Assessment

- **Student name:** Nandhakumar
- **Register number:** URK23AI1028
- **College and department:** Karunya Institute of Technology and Sciences — Artificial Intelligence & Data Science (Division of Data Science and Cyber Security)
- **Selected job role:** AI/ML Developer (`AIMLEngineer`)
- **Project/scenario name:** ConnectPlus – Malligai Fibernet

AI/ML Developer assessment project for ConnectPlus, featuring customer churn analysis and data preparation, churn model comparison, fairness and leakage evaluation, NLP-based support ticket classification, six documented ML helper bug fixes, automated tests, and GitHub Actions CI.

## Project overview

ConnectPlus addresses two operational challenges for **Malligai Fibernet**, a fictional broadband provider in Madurai:

1. **Customer Churn Prediction (`prep.py` & `train.py`):** Clean raw customer billing data (`data/customers.csv`), explore churn drivers across payment modes, support calls, and plans, and build a leak-free scikit-learn pipeline comparing `DummyClassifier`, `LogisticRegression`, balanced `LogisticRegression`, and `DecisionTreeClassifier` alongside post-hoc Rural/Urban fairness evaluation.
2. **Support Ticket Classification (`tickets.py`):** Automatically classify WhatsApp customer complaints (`data/tickets.csv`) into `billing`, `installation`, `no_connection`, or `slow_speed` using TF-IDF (1–2 grams) and Multinomial Naive Bayes, routing uncertain, short, or Tamil-script messages to `needs_human`.
3. **Debugging, Testing & CI (`ml_utils.py` & `tests/`):** Expose and fix six defects in `ml_utils.py` using test-first `pytest` commits, document root causes in `BUGS.md`, run 33 automated tests via GitHub Actions, and compile compliant task deliverables.

## Folder and file list

- **Root Technical & Index Files:**
  - `prep.py` — JRBA Task 1 customer data loading, cleaning (R1–R8), churn-rate summaries, and EDA chart generation
  - `train.py` — JRBA Task 2 stratified split, leak-free pipeline training, 5-fold CV, leakage experiment, and group fairness report
  - `tickets.py` — JRBA Task 3 NLP preprocessing, TF-IDF + MultinomialNB classifier, `top_words`, and confidence-threshold CLI
  - `ml_utils.py` — JRBA Task 4 debugged ML helper module (`encode_labels`, `split_and_scale`, `apply_threshold`, `confusion_counts`, `precision_recall`, `f1`)
  - `MODEL_CARD.md` — Model documentation, fairness analysis, and safe-use boundaries
  - `BUGS.md` — Documentation of all six bugs fixed in `ml_utils.py`
  - `AIML_URK23AI1028_AI_Log.xlsx` — JRBA Task 5 AI Usage Log workbook (`AI_Log` tab, 7 exact JRBA columns + 3-line reflection)
  - `AI_USAGE_LOG.md` — COTPOT common-guide AI Usage Log consistent with `AIML_URK23AI1028_AI_Log.xlsx`
  - `requirements.txt` — Core runtime and test dependencies (`pandas`, `scikit-learn`, `matplotlib`, `pytest`)
  - `.gitignore` — Excludes `.venv/`, `__pycache__/`, `out/`, and saved model binaries
  - `.github/workflows/tests.yml` — GitHub Actions CI workflow (Python 3.12)
- **`data/`:** `customers.csv` (621 raw rows, unchanged), `tickets.csv` (240 labeled complaints, unchanged)
- **`tests/`:** `test_ml.py` (11 tests), `test_prep.py` (8 tests), `test_tickets.py` (7 tests), `test_train.py` (7 tests) — **33 tests total**
- **`Task01_DataUnderstandingAndEDA/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_DataAnalysis_EDA.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_DatasetOverview.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_EDA_Notebook.ipynb`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task01_AvgMonthlyFeeByPlan.png`
- **`Task02_DataPreparation/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationReport.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task02_CleanedDataset.csv`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task02_DataPreparationCode.py` (imports `prep.py`)
- **`Task03_TrainAndCompareModels/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonReport.pdf` (churn model comparison)
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelCode.py` (imports `train.py`)
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonResults.xlsx` (4 prescribed churn models + leakage benchmark)
  - `SupportingEvidence_NLP_TicketClassifier/` — Preserved NLP ticket classifier report & workbook (`tickets.py` evidence)
- **`Task04_ModelEvaluation/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task04_ModelEvaluationReport.pdf` (confusion matrices, CV, fairness, leakage)
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task04_EvaluationMetrics.xlsx` (churn evaluation, CV folds, fairness, leakage)
  - `SupportingEvidence_DebuggingAndTesting/` — Preserved `ml_utils.py` debugging report & corrected test-results workbook
- **`Task05_SamplePredictions/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionResults.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task05_SamplePredictions.csv`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionExplanation.pdf`
- **`Task06_ReportGitHubAndDemo/`:**
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task06_ProjectReport.pdf`
  - `URK23AI1028_Nandhakumar_AIMLEngineer_Task06_WrittenWalkthrough.pdf`

## Tools used

- **Language:** Python 3.12
- **Libraries:** `pandas`, `scikit-learn`, `matplotlib`, `pytest`
- **Notebooks & Environment:** Jupyter Notebook (`Task01_EDA_Notebook.ipynb`), Git, GitHub Actions
- **AI Assistance:** Google Gemini (Antigravity) — documented in [AIML_URK23AI1028_AI_Log.xlsx](AIML_URK23AI1028_AI_Log.xlsx) and [AI_USAGE_LOG.md](AI_USAGE_LOG.md), with `# AI-assisted` comments in `prep.py`, `train.py`, `tickets.py`, and `ml_utils.py`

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

- **Written walkthrough (included):** [URK23AI1028_Nandhakumar_AIMLEngineer_Task06_WrittenWalkthrough.pdf](Task06_ReportGitHubAndDemo/URK23AI1028_Nandhakumar_AIMLEngineer_Task06_WrittenWalkthrough.pdf)
- **Required MP4 demo video (Google Drive):** `AIML_URK23AI1028_Demo.mp4` (max 3 minutes, showing `python train.py`, three `python tickets.py` runs including Tamil script or single word, and `python -m pytest -v`) — to be recorded and uploaded to Google Drive before final form submission.

## AI Usage Log

- **Practical Assessment Workbook:** [AIML_URK23AI1028_AI_Log.xlsx](AIML_URK23AI1028_AI_Log.xlsx) (sheet `AI_Log` with the 7 exact JRBA columns + 3-line reflection)
- **Common Guide Markdown Log:** [AI_USAGE_LOG.md](AI_USAGE_LOG.md) (consistent with the Excel workbook, 8 entries covering Tasks 1–4 and submission audit)

## Model Results

### Churn Prediction (Held-Out Test Set, `n = 150`, `40` Churners)

| Model | Accuracy | Precision | Recall | F1 | Confusion `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---|
| `baseline` (`DummyClassifier`) | 0.733 | 0.000 | 0.000 | 0.000 | `[[110, 0], [40, 0]]` |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 | `[[105, 5], [25, 15]]` |
| `logistic_balanced` *(selected)* | 0.680 | 0.429 | 0.600 | 0.500 | `[[78, 32], [16, 24]]` |
| `tree` (`max_depth=4`) | 0.747 | 0.571 | 0.200 | 0.296 | `[[104, 6], [32, 8]]` |
| `leakage` *(invalid — uses `final_bill_raised`)* | 0.993 | 1.000 | 0.975 | 0.987 | `[[110, 0], [1, 39]]` |

- **5-Fold Cross-Validation (`logistic_balanced`, training rows only):** `0.527 ± 0.055` F1.
- **Fairness (`logistic_balanced` by `area_type`):** Rural (`n=68`, `26.5%` churn, `0.500` recall) vs. Urban (`n=82`, `26.8%` churn, `0.682` recall).
- **Business Trade-Off:** `logistic_balanced` is selected because catching 24 vs. 15 churners outweighs extra retention calls (`₹50` call vs. `₹8,388` annual revenue). The `leakage` run is invalid because `final_bill_raised` occurs only after account closure.

### Support Ticket Classification (Held-Out Test Set, `n = 60`)

- **Accuracy:** `0.967` (`58 / 60`) | **Macro F1:** `0.963`
- **Human-review fallback (`min_confidence=0.50`):** `"hello"` → `needs_human (0.36)`; Tamil-script input → `needs_human (0.28)`.

## Testing and GitHub Actions

- **Local Test Count:** **33 passing tests** (`tests/test_ml.py`: 11, `tests/test_prep.py`: 8, `tests/test_tickets.py`: 7, `tests/test_train.py`: 7).
- **GitHub Actions Workflow:** [tests.yml](.github/workflows/tests.yml) runs `python -m pytest -v` on `ubuntu-latest` with Python 3.12.
- **Latest Verified Remote Actions Run:** https://github.com/sknandhakumar1-design/jrba-aiml-urk23ai1028/actions/runs/49307595085 (`c4f83f7`, Success) — push local audit updates to trigger a fresh CI run for the final commit.

## Repository Structure

```text
jrba-aiml-urk23ai1028/
├── README.md
├── AI_USAGE_LOG.md
├── AIML_URK23AI1028_AI_Log.xlsx
├── requirements.txt
├── .gitignore
├── prep.py
├── train.py
├── MODEL_CARD.md
├── tickets.py
├── ml_utils.py
├── BUGS.md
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
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task03_ModelComparisonResults.xlsx
│   └── SupportingEvidence_NLP_TicketClassifier/
│       ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task03_NLP_TicketClassifier_Report.pdf
│       └── URK23AI1028_Nandhakumar_AIMLEngineer_Task03_NLP_TicketClassifier_Results.xlsx
├── Task04_ModelEvaluation/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task04_EvaluationMetrics.xlsx
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task04_ModelEvaluationReport.pdf
│   └── SupportingEvidence_DebuggingAndTesting/
│       ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task04_DebuggingAndTesting_Metrics.xlsx
│       └── URK23AI1028_Nandhakumar_AIMLEngineer_Task04_DebuggingAndTesting_Report.pdf
├── Task05_SamplePredictions/
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionExplanation.pdf
│   ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task05_PredictionResults.pdf
│   └── URK23AI1028_Nandhakumar_AIMLEngineer_Task05_SamplePredictions.csv
└── Task06_ReportGitHubAndDemo/
    ├── URK23AI1028_Nandhakumar_AIMLEngineer_Task06_ProjectReport.pdf
    └── URK23AI1028_Nandhakumar_AIMLEngineer_Task06_WrittenWalkthrough.pdf
```
