"""SQLite persistence and audit trail. Audit rows never contain report text."""
import os
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

from app.models import (
    ACTION_CREATED, ACTION_STATUS_CHANGED, AE, NEW, InvalidTransition, next_status,
)
from app.validation import validate_report

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "intake.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reference TEXT NOT NULL UNIQUE,
    report_type TEXT NOT NULL,
    product_name TEXT NOT NULL,
    batch_lot TEXT NOT NULL,
    date_received TEXT NOT NULL,
    reporter_type TEXT NOT NULL,
    description TEXT NOT NULL,
    event_description TEXT,
    event_onset_date TEXT,
    status TEXT NOT NULL DEFAULT 'New',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    report_reference TEXT NOT NULL,
    action TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT
);
"""


class ValidationFailed(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    # PSI_DB_PATH lets tests point the UI at a temporary database.
    db_path = db_path or os.environ.get("PSI_DB_PATH") or DEFAULT_DB
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str | None = None) -> None:
    with closing(connect(db_path)) as conn:
        conn.executescript(SCHEMA)


def _iso(value) -> str | None:
    return value.isoformat() if isinstance(value, date) else value


def create_report(data: dict, db_path: Path | str | None = None, today: date | None = None) -> str:
    """Validate, save and audit a report atomically. Returns the new reference."""
    errors = validate_report(data, today)
    if errors:
        raise ValidationFailed(errors)

    today = today or date.today()
    is_ae = data["report_type"] == AE
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")  # serialises sequence generation
        prefix = f"PSI-{today:%Y%m%d}-"
        count = conn.execute(
            "SELECT COUNT(*) FROM reports WHERE reference LIKE ?", (prefix + "%",)
        ).fetchone()[0]
        reference = f"{prefix}{count + 1:04d}"
        conn.execute(
            """INSERT INTO reports (reference, report_type, product_name, batch_lot,
               date_received, reporter_type, description, event_description,
               event_onset_date, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                reference, data["report_type"], data["product_name"].strip(),
                data["batch_lot"].strip(), _iso(data["date_received"]),
                data["reporter_type"], data["description"].strip(),
                data["event_description"].strip() if is_ae else None,
                _iso(data["event_onset_date"]) if is_ae else None,
                NEW, _now(),
            ),
        )
        conn.execute(
            "INSERT INTO audit_log (timestamp, report_reference, action, from_status, to_status)"
            " VALUES (?, ?, ?, NULL, ?)",
            (_now(), reference, ACTION_CREATED, NEW),
        )
        conn.commit()
        return reference
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_reports(db_path: Path | str | None = None) -> list[sqlite3.Row]:
    with closing(connect(db_path)) as conn:
        return conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()


def update_status(reference: str, new_status: str, db_path: Path | str | None = None) -> None:
    """Move a report one step forward and audit it, atomically."""
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT status FROM reports WHERE reference = ?", (reference,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown report reference: {reference}")
        current = row["status"]
        if next_status(current) != new_status:
            raise InvalidTransition(f"Cannot change status from '{current}' to '{new_status}'.")
        conn.execute("UPDATE reports SET status = ? WHERE reference = ?", (new_status, reference))
        conn.execute(
            "INSERT INTO audit_log (timestamp, report_reference, action, from_status, to_status)"
            " VALUES (?, ?, ?, ?, ?)",
            (_now(), reference, ACTION_STATUS_CHANGED, current, new_status),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_audit(db_path: Path | str | None = None) -> list[sqlite3.Row]:
    with closing(connect(db_path)) as conn:
        return conn.execute("SELECT * FROM audit_log ORDER BY id DESC").fetchall()
