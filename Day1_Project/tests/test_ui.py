"""Smoke test of the Streamlit UI against a temporary database."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import storage

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def at(tmp_path, monkeypatch):
    monkeypatch.setenv("PSI_DB_PATH", str(tmp_path / "ui.db"))
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()


def test_missing_fields_show_errors(at):
    at.button[0].click().run()
    assert any("Product name is required." in e.value for e in at.error)


def test_submit_then_move_status(at):
    at.text_input[0].set_value("Examplol 10mg (fictional)")
    at.text_input[1].set_value("LOT-TEST-001")
    at.text_area[0].set_value("Synthetic complaint.")
    at.selectbox[0].select("Product Quality Complaint").run()
    at.text_input[0].set_value("Examplol 10mg (fictional)")
    at.text_input[1].set_value("LOT-TEST-001")
    at.text_area[0].set_value("Synthetic complaint.")
    at.button[0].click().run()
    assert at.success and "saved with status New" in at.success[0].value
    ref = storage.list_reports()[0]["reference"]
    at.button(key=f"move-{ref}").click().run()
    assert [r["status"] for r in storage.list_reports()] == ["In Review"]
