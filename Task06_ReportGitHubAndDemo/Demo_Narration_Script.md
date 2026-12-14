# Demo Narration Script — ConnectPlus (Max 3 Minutes)

**Target Duration:** ~2 minutes 45 seconds (under the 3:00 maximum)  
**Target Output File:** `URK23AI1028_Nandha_AIMLEngineer_Task06_DemoVideo.mp4`

---

### [0:00–0:20] Introduction (~45 words)
> "Hi, I am Nandha, Register Number URK23AI1028. This is ConnectPlus, my AI/ML Developer assessment project for Malligai Fibernet in Madurai. It solves two real tasks: predicting monthly broadband customer churn without data leakage, and automatically classifying WhatsApp support tickets with human review for uncertain messages."

### [0:20–0:50] Data Preparation and EDA (~65 words)
> "Starting in the project root, `prep.py` loads `data/customers.csv` as raw text and applies eight ordered rules. It cleans 621 raw rows down to 600 valid customers with 26.3% churn, while preserving 31 missing speed values as NaN for Task 2. Looking at `out/eda.png`, Cash users churn highest at 37.9% versus 15.9% for AutoPay, and churn climbs sharply with support calls."

### [0:50–1:25] Churn Prediction (`python train.py`) (~80 words)
> "Next, I run `python train.py`. All preprocessing runs inside a scikit-learn Pipeline so medians and scales are learned from the 450 training rows only. On the 150 test rows, `logistic_balanced` catches 24 of 40 churners—0.600 recall—compared to 15 for standard logistic regression. Because a retention call costs ₹50 versus ₹8,388 in annual revenue, higher recall fits the business. Notice the leakage run hits 0.993 accuracy only because `final_bill_raised` occurs after cancellation."

### [1:25–1:55] Ticket Classification (`python tickets.py`) (~65 words)
> "Now let's test the NLP classifier in `tickets.py`, built with TF-IDF 1–2 grams and Multinomial Naive Bayes. On 60 held-out tickets, it achieves 0.967 accuracy and 0.963 macro F1. Passing `'Net not working since morning'` returns `no_connection (1.00)`. Passing `'hello'` or a Tamil-script message drops below the 0.50 confidence threshold and routes safely to `needs_human` for a support agent."

### [1:55–2:25] Testing, Bug Fixes & CI (`python -m pytest -v`) (~65 words)
> "For Task 4, I fixed six defects in `ml_utils.py`—including pre-split scaler leakage, swapped false positives/negatives, zero-division errors, and harmonic-mean F1—each committed in its own `Fix:` commit alongside a failing-then-passing pytest case. Running `python -m pytest -v` executes all 30 tests across all four modules, and every test passes. Here is the matching green GitHub Actions run in the Actions tab."

### [2:25–2:50] Final Summary & Next Steps (~50 words)
> "Overall, ConnectPlus gives Malligai Fibernet a reproducible, fair-monitored churn workflow and safe ticket triage. With one more day, I would add labeled Tamil-script tickets for direct multilingual classification and monthly drift and subgroup-recall monitoring. Thank you for reviewing my project."
