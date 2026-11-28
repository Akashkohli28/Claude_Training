from datetime import date

import pytest

from app import storage
from app.models import AE, PQC
from app.storage import ValidationFailed
from tests.test_validation import TODAY, ae, pqc


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    storage.init_db(path)
    return path


def test_create_report_persists_as_new_with_reference(db):
    ref = storage.create_report(pqc(), db, TODAY)
    assert ref == "PSI-20261031-0001"
    rows = storage.list_reports(db)
    assert len(rows) == 1 and rows[0]["status"] == "New"
    assert rows[0]["report_type"] == PQC and rows[0]["event_description"] is None


def test_references_are_unique_and_sequential(db):
    r1 = storage.create_report(pqc(), db, TODAY)
    r2 = storage.create_report(ae(), db, TODAY)
    assert r1 != r2 and r2.endswith("0002")
    assert storage.list_reports(db)[0]["report_type"] == AE


def test_invalid_report_not_saved(db):
    with pytest.raises(ValidationFailed) as exc:
        storage.create_report(pqc(batch_lot=""), db, TODAY)
    assert "Batch/lot number is required." in exc.value.errors
    assert storage.list_reports(db) == [] and storage.list_audit(db) == []


def test_creation_is_audited_without_report_text(db):
    ref = storage.create_report(ae(), db, TODAY)
    audit = storage.list_audit(db)
    assert len(audit) == 1
    assert audit[0]["report_reference"] == ref and audit[0]["action"] == "CREATED"
    dumped = " ".join(str(v) for row in audit for v in tuple(row))
    assert "headache" not in dumped and "chipped" not in dumped


def test_pqc_discards_ae_fields(db):
    storage.create_report(pqc(event_description="x", event_onset_date=date(2026, 10, 1)), db, TODAY)
    row = storage.list_reports(db)[0]
    assert row["event_description"] is None and row["event_onset_date"] is None


def test_audit_failure_rolls_back_report(db):
    import sqlite3
    with storage.connect(db) as conn:
        conn.execute("DROP TABLE audit_log")
    with pytest.raises(sqlite3.Error):
        storage.create_report(pqc(), db, TODAY)
    assert storage.list_reports(db) == []
