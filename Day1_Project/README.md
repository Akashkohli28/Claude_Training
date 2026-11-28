# Pharma Safety Intake Tracker (training prototype)

Fictional data only. Not a pharmacovigilance system; makes no clinical or regulatory decisions.

## Setup
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run
```
.venv/bin/streamlit run streamlit_app.py
```
Opens at http://localhost:8501. Data is stored in `data/intake.db` (local, gitignored).

## Test
```
.venv/bin/pytest -q
```

## Layout
- `streamlit_app.py`: UI only
- `app/`: `models.py` (constants, status rules), `validation.py`, `storage.py` (SQLite + audit)
- `tests/`: validation, storage, status and UI smoke tests
- `.claude/`: project skill (`pharma-intake-review`) and PostToolUse hook (`log_edit.py`) that logs edited file paths to `logs/dev_audit.log` without file contents
