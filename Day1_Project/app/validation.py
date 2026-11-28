"""Pure validation: takes a dict of form values, returns a list of messages."""
from datetime import date

from app.models import AE, AE_REQUIRED, COMMON_REQUIRED, REPORT_TYPES, REPORTER_TYPES


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def validate_report(data: dict, today: date | None = None) -> list[str]:
    """Return one clear message per problem; an empty list means valid."""
    today = today or date.today()
    errors: list[str] = []

    required = dict(COMMON_REQUIRED)
    if data.get("report_type") == AE:
        required.update(AE_REQUIRED)

    for field, label in required.items():
        if _blank(data.get(field)):
            errors.append(f"{label} is required.")

    report_type = data.get("report_type")
    if not _blank(report_type) and report_type not in REPORT_TYPES:
        errors.append("Report type must be one of the listed options.")
    reporter = data.get("reporter_type")
    if not _blank(reporter) and reporter not in REPORTER_TYPES:
        errors.append("Reporter type must be one of the listed options.")

    received = data.get("date_received")
    if isinstance(received, date) and received > today:
        errors.append("Date received cannot be in the future.")

    onset = data.get("event_onset_date")
    if report_type == AE and isinstance(onset, date):
        if isinstance(received, date) and onset > received:
            errors.append("Event onset date cannot be after the date received.")
        elif onset > today:
            errors.append("Event onset date cannot be in the future.")

    return errors
