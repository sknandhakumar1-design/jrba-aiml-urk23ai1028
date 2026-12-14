# Demo Recording Checklist

## 1. Before Recording
- [ ] Push local Git repository to public GitHub repo `jrba-aiml-URK23AI1028` and confirm the Actions run on `main` has a green checkmark.
- [ ] Close browser tabs, notifications, emails, or windows showing personal data, tokens, `.env` files, or API keys.
- [ ] Open VS Code or a clean terminal at `URK23AI1028_Nandha_AIMLEngineer_ConnectPlus/`.
- [ ] Increase terminal font size (`14–16 pt`) and set 1080p screen/window capture for legible text.
- [ ] Run a dry check of all commands once before recording:
  - `python train.py`
  - `python tickets.py "Net not working since morning"`
  - `python tickets.py "hello"`
  - `python tickets.py "இணையம் வேலை செய்யவில்லை"` (or another Tamil-script message / single word)
  - `python -m pytest -v`

## 2. During Recording (Max 3:00)
- [ ] Keep total video length strictly under **3 minutes** (`~2:45` target).
- [ ] Show the live terminal running `python train.py`, three `python tickets.py` calls (including one Tamil-script or single-word `needs_human` example), and `python -m pytest -v` (`30 passed`).
- [ ] Show `out/eda.png`, `ml_utils.py` / `git log --oneline`, and the green GitHub Actions workflow run in the browser.
- [ ] Verify no secrets, passwords, or private emails appear anywhere on screen.

## 3. After Recording
- [ ] Save the recording inside `Task06_ReportGitHubAndDemo/` as `URK23AI1028_Nandha_AIMLEngineer_Task06_DemoVideo.mp4`.
- [ ] Play back the MP4 from start to finish to verify crisp audio, clear text, and duration `<= 3:00`.
- [ ] Upload to Google Drive with **Anyone with the link → Viewer** and test in an incognito window.
