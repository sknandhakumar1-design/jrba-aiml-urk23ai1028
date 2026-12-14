# Demo Video Storyboard

| Time | Segment | Screen / Window Shown | Exact Command or Visual Action | Key Narration Point |
|---|---|---|---|---|
| `0:00–0:20` | Introduction | VS Code Explorer showing root repository structure | Highlight `prep.py`, `train.py`, `tickets.py`, `ml_utils.py`, `tests/` | Introduce Nandha (`URK23AI1028`), ConnectPlus, churn & ticket goals |
| `0:20–0:50` | Data Cleaning & EDA | Terminal + `out/eda.png` preview | Show `prep.py` summary (`621 -> 600`, `26.3%`) & open `out/eda.png` | Explain R1–R8 rules, Cash vs AutoPay churn, support-call trend |
| `0:50–1:25` | Churn Model & Fairness | Terminal at project root | Run `python train.py` | Highlight `logistic_balanced` recall (`0.600`, 24/40), ₹50 vs ₹8,388, Rural/Urban fairness, invalid `leakage` (`0.993`) |
| `1:25–1:55` | Ticket Classification | Terminal at project root | Run `python tickets.py "Net not working since morning"`, `python tickets.py "hello"`, and a Tamil-script or custom ticket | Show `no_connection (1.00)` and `needs_human` routing for uncertain/Tamil inputs |
| `1:55–2:25` | Testing & GitHub CI | Terminal + GitHub Actions browser tab | Run `python -m pytest -v` (`30 passed`) & `git log --oneline -7`; switch to green GitHub Actions tab | Show 6 `Fix:` commits in `ml_utils.py` and green Python 3.12 CI run |
| `2:25–2:50` | Closing Summary | Repository README or terminal | Brief scroll over `README.md` / `Task06_ProjectReport.pdf` | Summarize business value and 2 next improvements (Tamil tickets, drift/fairness monitoring) |
