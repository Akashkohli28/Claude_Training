"""Constants and workflow rules. No I/O, no UI."""

AE = "Suspected Adverse Event"
PQC = "Product Quality Complaint"
REPORT_TYPES = [AE, PQC]

REPORTER_TYPES = ["Healthcare professional", "Pharmacist", "Consumer", "Other"]

NEW = "New"
IN_REVIEW = "In Review"
CLOSED = "Closed"
STATUSES = [NEW, IN_REVIEW, CLOSED]

# The only permitted status changes: one explicit step forward.
TRANSITIONS = {NEW: IN_REVIEW, IN_REVIEW: CLOSED}

ACTION_CREATED = "CREATED"
ACTION_STATUS_CHANGED = "STATUS_CHANGED"

# Field name -> label used in validation messages.
COMMON_REQUIRED = {
    "report_type": "Report type",
    "product_name": "Product name",
    "batch_lot": "Batch/lot number",
    "date_received": "Date received",
    "reporter_type": "Reporter type",
    "description": "Description",
}
AE_REQUIRED = {
    "event_description": "Event description",
    "event_onset_date": "Event onset date",
}


class InvalidTransition(Exception):
    """Raised when a status change is not New -> In Review -> Closed."""


def next_status(current: str) -> str | None:
    """Return the single valid next status, or None if the report is final."""
    return TRANSITIONS.get(current)
