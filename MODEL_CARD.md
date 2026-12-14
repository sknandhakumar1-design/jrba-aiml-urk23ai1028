# Model Card — Malligai Fibernet Customer Churn Prediction

## 1. What the model does

This model predicts whether an existing Malligai Fibernet (MFN) broadband subscriber is likely to churn (disconnect) in the following month (`churned = 1` vs `0`). It is designed strictly as a **decision-support tool** for Ms. Revathi's retention team in Madurai to prioritize proactive outreach calls with retention offers before customers leave.

---

## 2. Data

- **Source:** Cleaned customer billing and usage dataset (`out/customers_clean.csv`, produced by `prep.py` from `data/customers.csv`), containing **600 customers** (158 churned, 26.3%) after removing 21 invalid/duplicate rows.
- **Train / Test Split:** Stratified 75% / 25% split (`random_state=42`), yielding **450 training rows** and **150 testing rows** (40 test churners).
- **Features Used (8 total):**
  - **Numeric (6):** `tenure_months`, `monthly_fee`, `avg_speed_mbps`, `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`.
  - **Categorical (2):** `plan`, `payment_mode`.
- **Excluded Columns:** `customer_id` (identifier), `area` and `area_type` (excluded per MFN policy so retention offers do not depend on residential location), and `final_bill_raised` (post-outcome target leakage; tested separately in the leakage experiment only).
- **Preprocessing Inside Pipeline:** Numeric features undergo median imputation (`SimpleImputer(strategy="median")`) followed by `StandardScaler()`, and categorical features undergo `OneHotEncoder(handle_unknown="ignore")`. Fitting occurs exclusively on training folds/rows inside `sklearn.pipeline.Pipeline` to avoid preprocessing leakage.

---

## 3. Results

Test-set evaluation (150 rows, 40 churners):

| Model | Accuracy | Precision | Recall | F1 | Confusion `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---|
| `baseline` | 0.733 | 0.000 | 0.000 | 0.000 | `[[110, 0], [40, 0]]` |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 | `[[105, 5], [25, 15]]` |
| `logistic_balanced` | 0.680 | 0.429 | 0.600 | 0.500 | `[[78, 32], [16, 24]]` |
| `tree` | 0.747 | 0.571 | 0.200 | 0.296 | `[[104, 6], [32, 8]]` |
| `leakage` *(invalid)* | 0.993 | 1.000 | 0.975 | 0.987 | `[[110, 0], [1, 39]]` |

- **5-Fold Cross-Validation (`logistic_balanced`, training rows only):** `0.527 ± 0.055` F1.
- **Recommended Normal Model (`logistic_balanced`):** Although `logistic` and `logistic_balanced` share the same test F1 (`0.500`), `logistic_balanced` raises churn recall from `0.375` (**15** of 40 churners caught) to `0.600` (**24** of 40 churners caught). Given MFN's business assumptions—a retention call costs approximately ₹50 while a lost customer represents approximately ₹8,388 in annual revenue—missing a churner is substantially more costly than making extra retention calls (`32` false positives vs `5` in `logistic`), though false-positive call capacity and actual offer acceptance rates still require operational validation.
- **Leakage Warning:** The `leakage` run adds `final_bill_raised` (a bill raised upon account closure) and achieves `0.993` accuracy / `0.987` F1. It is **invalid for real-world deployment** because final bills are not available in advance when predicting future churn.

---

## 4. Fairness check

Post-hoc evaluation of `logistic_balanced` on the 150 test rows grouped by `area_type` (which was excluded from model features):

| Area Type | Customers | Actual Churn % | Predicted Churn % | Recall |
|---|---:|---:|---:|---:|
| Rural | 68 | 26.5% | 36.8% | 0.500 |
| Urban | 82 | 26.8% | 37.8% | 0.682 |

Despite similar actual churn rates (`26.5%` Rural vs `26.8%` Urban) and similar predicted flag rates (`36.8%` vs `37.8%`), recall is notably lower for Rural customers (`0.500`) than Urban customers (`0.682`). Excluding `area_type` does **not** guarantee fairness because:
1. Permitted features correlate with location—in the cleaned dataset, Rural subscribers experience higher average outages (`2.19` vs `0.93`) and lower average speeds (`71.46` vs `88.63` Mbps), yet record fewer support calls (`1.12` vs `1.54`) and more `Basic` plans (`35.7%` vs `28.8%`).
2. Urban customers make up a larger share of the dataset (`56.2%` vs `43.8%`), and small test-group counts (18 Rural vs 22 Urban churners) introduce sampling variance.

MFN should monitor group-level recall regularly, investigate why Rural churners generate fewer support calls or respond differently to features, and keep human review in the retention workflow before allocating offers.

---

## 5. Limitations and safe use

- **Sample Size & Uncertainty:** With 600 total records (150 test rows), both F1 (`0.527 ± 0.055` CV) and subgroup metrics carry noticeable sampling variance; the model is not guaranteed to generalize without ongoing validation.
- **Missing Speed Readings:** `avg_speed_mbps` is missing in 31 cleaned rows (`5.2%`) and imputed using training medians; router reporting gaps could shift predictions if missingness patterns change over time.
- **Error Trade-offs & Leakage Risk:** Even `logistic_balanced` misses 16 of 40 test churners (false negatives) and flags 32 non-churners (false positives). Production pipelines must strictly block post-outcome columns like `final_bill_raised` and continuously monitor for data drift.
- **Prohibited Uses:** Predictions must **never** be used for:
  - Automatic service cancellation, throttling, or suspension.
  - Denying broadband installation or customer service.
  - Discriminatory treatment across areas or customer segments.
  - Automated pricing changes or fee penalties.
  - Any consequential customer action without human review.
