import pytest

from app import storage
from app.models import InvalidTransition, next_status
from tests.test_validation import TODAY, pqc


@pytest.fixture
def ref_db(tmp_path):
    path = tmp_path / "t.db"
    storage.init_db(path)
    return storage.create_report(pqc(), path, TODAY), path


def test_next_status_map():
    assert next_status("New") == "In Review"
    assert next_status("In Review") == "Closed"
    assert next_status("Closed") is None


def test_full_workflow_is_audited(ref_db):
    ref, db = ref_db
    storage.update_status(ref, "In Review", db)
    storage.update_status(ref, "Closed", db)
    assert storage.list_reports(db)[0]["status"] == "Closed"
    changes = [(r["from_status"], r["to_status"]) for r in storage.list_audit(db)
               if r["action"] == "STATUS_CHANGED"]
    assert changes == [("In Review", "Closed"), ("New", "In Review")]


@pytest.mark.parametrize("target", ["Closed", "New"])
def test_invalid_transitions_from_new(ref_db, target):
    ref, db = ref_db
    with pytest.raises(InvalidTransition):
        storage.update_status(ref, target, db)
    assert storage.list_reports(db)[0]["status"] == "New"
    assert len(storage.list_audit(db)) == 1  # only CREATED


def test_cannot_reopen_or_repeat(ref_db):
    ref, db = ref_db
    storage.update_status(ref, "In Review", db)
    for bad in ("New", "In Review"):
        with pytest.raises(InvalidTransition):
            storage.update_status(ref, bad, db)


def test_unknown_reference(ref_db):
    _, db = ref_db
    with pytest.raises(KeyError):
        storage.update_status("PSI-NOPE", "In Review", db)
