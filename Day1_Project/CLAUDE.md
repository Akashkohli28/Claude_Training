# Pharma Safety Intake Tracker (training prototype)

## Purpose
A small local Streamlit app that captures fictional product quality complaints and
suspected adverse event reports, validates required fields, lists reports, tracks
review status (New → In Review → Closed) and keeps a minimal audit record.

## Scope boundaries (non-negotiable)
- This is NOT a pharmacovigilance decision system and does not replace one.
- It must NOT assess causality, recommend treatment, determine reportability, or make
  any clinical or regulatory decision. Do not add fields or logic that imply it does.
- Fictional/synthetic data only. No real patient identifiers, contact details, medical
  records or commercially sensitive product data, in code, tests, fixtures or logs.
- Ask before adding dependencies or expanding scope (auth, export, search, severity
  fields, report editing, etc.).

## Structure
streamlit_app.py (UI only) · app/ (models.py, validation.py, storage.py) · tests/ · data/ (SQLite,
gitignored) · logs/ (dev audit log, gitignored) · .claude/ (settings, hooks, skills)

## Conventions
- Python 3.14, stdlib `sqlite3`, Streamlit for UI. Type hints; small pure functions.
- UI holds no business rules: validation and status transitions live in
  validation.py / models.py / storage.py.
- Status changes are explicit, only New → In Review → Closed, and each writes an audit row.
- Audit rows record reference, action, from/to status, timestamp. Never report text.

## Run and test
- Run: `.venv/bin/streamlit run streamlit_app.py`
- Test: `.venv/bin/pytest -q`
- Add or update a test for every change to validation, storage or status behaviour.

## Working style
- Build in small increments; summarise changes after each. No large unexplained rewrites.
- Detailed review checklists live in the `pharma-intake-review` skill, not here.
