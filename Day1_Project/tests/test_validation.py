from datetime import date

import pytest

from app.models import AE, PQC
from app.validation import validate_report

TODAY = date(2026, 10, 31)


def pqc(**over):
    d = {
        "report_type": PQC, "product_name": "Examplol 10mg (fictional)",
        "batch_lot": "LOT-TEST-001", "date_received": date(2026, 10, 30),
        "reporter_type": "Consumer", "description": "Tablet appeared chipped (synthetic).",
    }
    d.update(over)
    return d


def ae(**over):
    d = pqc(report_type=AE, event_description="Synthetic mild headache.",
            event_onset_date=date(2026, 10, 29))
    d.update(over)
    return d


def test_valid_pqc_and_ae_have_no_errors():
    assert validate_report(pqc(), TODAY) == []
    assert validate_report(ae(), TODAY) == []


@pytest.mark.parametrize("field,label", [
    ("product_name", "Product name"), ("batch_lot", "Batch/lot number"),
    ("date_received", "Date received"), ("reporter_type", "Reporter type"),
    ("description", "Description"), ("report_type", "Report type"),
])
def test_common_required_fields(field, label):
    assert f"{label} is required." in validate_report(pqc(**{field: None}), TODAY)


def test_whitespace_only_counts_as_missing():
    assert "Batch/lot number is required." in validate_report(pqc(batch_lot="   "), TODAY)


@pytest.mark.parametrize("field,label", [
    ("event_description", "Event description"), ("event_onset_date", "Event onset date"),
])
def test_ae_requires_event_fields(field, label):
    assert f"{label} is required." in validate_report(ae(**{field: ""}), TODAY)


def test_pqc_does_not_require_ae_fields():
    assert validate_report(pqc(event_description="", event_onset_date=None), TODAY) == []


def test_multiple_errors_reported_together():
    assert len(validate_report(pqc(product_name="", batch_lot=""), TODAY)) == 2


def test_future_received_date_rejected():
    errs = validate_report(pqc(date_received=date(2026, 11, 5)), TODAY)
    assert "Date received cannot be in the future." in errs


def test_onset_after_received_rejected():
    errs = validate_report(ae(event_onset_date=date(2026, 10, 31)), TODAY)
    assert "Event onset date cannot be after the date received." in errs


def test_invalid_dropdown_values_rejected():
    errs = validate_report(pqc(report_type="Something else", reporter_type="Alien"), TODAY)
    assert "Report type must be one of the listed options." in errs
    assert "Reporter type must be one of the listed options." in errs
