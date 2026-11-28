"""Synthetic (entirely fictional) healthcare corpus generator.

All products, protocols and patients are invented. A few records deliberately contain FAKE
PHI so Stage 1 redaction can be demonstrated; fake identifiers are assembled at runtime so no
PHI-looking literal lives in this source file.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import CORPUS_DIR

# Fake PHI fragments (assembled at runtime; SSN uses the invalid 000 area number).
_FAKE_SSN = "-".join(["000", "12", "3456"])
_FAKE_PHONE = "-".join(["555", "010", "4477"])


def _fake_phi_sentence(name: str, mrn: str, dob: str) -> str:
    return f"Patient: {name}, DOB: {dob}, MRN: {mrn}, SSN {_FAKE_SSN}, phone {_FAKE_PHONE}."


WATERMARK = "CONFIDENTIAL - INTERNAL USE ONLY - DRAFT"

PROTOCOLS = [
    {
        "file": "PRT-101_oncology.docx",
        "id": "PRT-101", "area": "Oncology", "phase": "Phase II", "date": "2024-03-15",
        "product": "Zorvanta (ZVT-204)",
        "title": "Phase II Study of Zorvanta (ZVT-204) in Advanced Solid Tumors",
        "dose_rows": [
            ("Cohort", "Dose", "Schedule", "Max cycles"),
            ("A", "50 mg", "Once daily, days 1-21 of 28", "6"),
            ("B", "100 mg", "Once daily, days 1-21 of 28", "6"),
            ("C", "150 mg", "Once daily, days 1-14 of 28", "4"),
        ],
        "inclusion": [
            "Age 18 years or older with histologically confirmed advanced solid tumor",
            "ECOG performance status 0 or 1",
            "Adequate hepatic function (ALT and AST below 2.5 x ULN)",
            "Written informed consent obtained before any study procedure",
        ],
        "exclusion": [
            "Prior treatment with any ZVT-class agent",
            "Active hepatitis B or C infection",
            "Concomitant use of strong CYP3A4 inhibitors or inducers",
            "Pregnancy or breastfeeding",
            "Unstable cardiac disease within the last 6 months",
        ],
        "ae": "The most frequently reported adverse events were fatigue, nausea and transient transaminase elevation. Dyspnea was reported in a small number of participants and must be recorded as an adverse event of special interest.",
        "phi": _fake_phi_sentence("Aaron Whitfield", "4471920", "03/14/1961"),
    },
    {
        "file": "PRT-205_cardiology.docx",
        "id": "PRT-205", "area": "Cardiology", "phase": "Phase III", "date": "2024-07-01",
        "product": "Cardiolexin (CLX-300)",
        "title": "Phase III Randomized Study of Cardiolexin (CLX-300) in Chronic Heart Failure",
        "dose_rows": [
            ("Arm", "Dose", "Titration", "Maintenance"),
            ("Active low", "5 mg", "Week 0 start", "5 mg once daily"),
            ("Active high", "10 mg", "5 mg for 2 weeks then 10 mg", "10 mg once daily"),
            ("Placebo", "Matching", "None", "Matching once daily"),
        ],
        "inclusion": [
            "Adults with NYHA class II or III chronic heart failure",
            "Left ventricular ejection fraction of 40% or lower",
            "Stable guideline-directed background therapy for at least 4 weeks",
        ],
        "exclusion": [
            "Systolic blood pressure below 95 mmHg at screening",
            "Estimated GFR below 30 mL/min/1.73 m2",
            "Acute coronary syndrome within 90 days",
            "Known hypersensitivity to CLX-300 or excipients",
        ],
        "ae": "Dyspnea (shortness of breath), dizziness and hypotension were the most common events leading to dose interruption. Any event of dyspnea with hypoxia must be reported as a serious adverse event within 24 hours.",
        "phi": _fake_phi_sentence("Beatrice Lindgren", "8830215", "11/02/1958"),
    },
    {
        "file": "PRT-310_immunology.docx",
        "id": "PRT-310", "area": "Immunology", "phase": "Phase I", "date": "2025-01-20",
        "product": "Immunovex (IMM-412)",
        "title": "Phase I Dose-Escalation Study of Immunovex (IMM-412) in Autoimmune Disease",
        "dose_rows": [
            ("Dose level", "Dose", "Route", "Sentinel observation"),
            ("DL1", "0.5 mg/kg", "IV infusion", "48 hours"),
            ("DL2", "1.0 mg/kg", "IV infusion", "48 hours"),
            ("DL3", "2.0 mg/kg", "IV infusion", "72 hours"),
        ],
        "inclusion": [
            "Adults 18 to 65 years with active autoimmune disease refractory to standard therapy",
            "Negative tuberculosis screening within 8 weeks",
        ],
        "exclusion": [
            "Live vaccine within 4 weeks of first dose",
            "History of infusion-related anaphylaxis",
            "Absolute neutrophil count below 1.5 x 10^9/L",
        ],
        "ae": "Infusion-related reactions including pruritus, fever and headache were observed. Participants must be monitored for the sentinel observation window after each dose level.",
        "phi": _fake_phi_sentence("Caleb Okonkwo", "2260984", "07/22/1972"),
    },
]

SOPS = {
    "PV-SOP-001_adverse_event_reporting.md": """# PV-SOP-001 Adverse Event Reporting
Effective Date: 2024-02-01
Therapeutic Area: General
Document Type: SOP

CONFIDENTIAL - INTERNAL USE ONLY - DRAFT

## 1. Purpose
This SOP defines how adverse events (AEs) and serious adverse events (SAEs) are collected, assessed for seriousness and reported to the Drug Safety desk.

## 2. Reporting Timelines
| Event type | Report to Drug Safety | Regulatory expedited report |
|---|---|---|
| Fatal or life-threatening unexpected SAE | Within 24 hours of awareness | 7 calendar days |
| Other serious unexpected SAE | Within 24 hours of awareness | 15 calendar days |
| Non-serious AE | Within 5 business days | Periodic report only |

## 3. Responsibilities
- The investigator records every AE in the source documents and the case report form.
- The clinical operations specialist verifies completeness and forwards the SAE form.
- Drug Safety assesses seriousness, expectedness and reporting obligations.
Causality judgments are made only by the qualified investigator and the Safety Physician. No other role may make or document a causality conclusion.

## 4. Follow-up
Follow-up information on open SAEs must be requested at least every 7 days until resolution or stabilization.

Page 2 of 5
""",
    "PV-SOP-014_signal_detection.md": """# PV-SOP-014 Signal Detection and Drug-Drug Interaction Warnings
Effective Date: 2024-05-10
Therapeutic Area: General
Document Type: SOP

## 1. Purpose
Describes periodic signal detection and how drug-drug interaction (DDI) warnings are maintained in product documents.

## 2. Signal Review Cadence
- Quantitative signal screening is run monthly on the safety database.
- Validated signals are escalated to the Safety Review Committee within 10 business days.

## 3. Drug-Drug Interaction Warnings
Interaction warnings in product labeling must be quoted verbatim from the approved reference safety information. Paraphrasing a DDI warning is not permitted. Warnings for strong CYP3A4 inhibitors or inducers are classified as mandatory for oncology products such as ZVT-204.

## 4. Mandatory Disclaimers
Every medical information response must include the approved regulatory disclaimer. Responses without it must not be released.
""",
    "QA-SOP-022_batch_deviation_release.md": """# QA-SOP-022 Batch Deviation Investigation and Release Tolerances
Effective Date: 2024-04-18
Therapeutic Area: Manufacturing
Document Type: SOP

## 1. Purpose
Defines how manufacturing deviations are investigated and the release tolerances applied to biologics drug substance batches.

## 2. Batch Release Tolerances
| Attribute | Acceptance range | Method |
|---|---|---|
| pH | 6.8 - 7.4 | Potentiometry |
| Potency | 95% - 105% of reference | Cell-based bioassay |
| Endotoxin | Below 0.5 EU/mL | LAL kinetic assay |
| Aggregates (SEC) | No more than 2.0% | SEC-HPLC |
| Bioburden | Below 10 CFU/100 mL | Membrane filtration |

## 3. Deviation Classification
- Critical: potential impact on patient safety or product quality; QA Head approval required before any release decision.
- Major: impact on GMP compliance; investigation closed within 30 days.
- Minor: no impact on product quality; trended quarterly.

## 4. Release Decision
Batch disposition is decided only by the Qualified Person. This SOP does not authorize any other role, system or assistant to release or reject a batch.
""",
    "MI-SOP-007_medical_information.md": """# MI-SOP-007 Medical Information Inquiry Handling
Effective Date: 2024-06-03
Therapeutic Area: Medical Affairs
Document Type: SOP

## 1. Purpose
Defines how unsolicited medical information inquiries from healthcare professionals are received, answered and documented.

## 2. Response Standards
- Acknowledge every inquiry within 1 business day and respond within 5 business days.
- Responses must be balanced, referenced and consistent with approved labeling.
- Off-label information is provided only in response to an unsolicited request and must be clearly identified.

## 3. Out of Scope
Medical Information does not provide personalized medical advice, diagnosis or treatment recommendations. Patients are referred to their treating physician.
""",
    "REG-GDL-003_submission_guideline.md": """# REG-GDL-003 Regulatory Submission Guideline
Effective Date: 2025-02-14
Therapeutic Area: Regulatory Affairs
Document Type: SOP

## 1. Scope
Describes the structure and quality checks for Common Technical Document (CTD) submissions.

## 2. CTD Modules
| Module | Content |
|---|---|
| 1 | Regional administrative information and labeling |
| 2 | Summaries (quality, nonclinical, clinical overviews) |
| 3 | Quality (CMC) |
| 4 | Nonclinical study reports |
| 5 | Clinical study reports |

## 3. Pre-Submission Checks
- Verify that every cited protocol ID, e.g. PRT-205, matches the controlled document register.
- Confirm that all mandatory regulatory disclaimers are present.
- Submission readiness is determined by the Regulatory Affairs Head; no automated system may declare a submission compliant or approved.
""",
}

DEVIATIONS = [
    {"id": "DEV-2024-001", "lot": "LOT-2024-001", "product": "ZVT-204 drug substance", "area": "Oncology", "date": "2024-08-02",
     "severity": "Major", "status": "Closed",
     "text": "Bioburden result of 14 CFU/100 mL exceeded the 10 CFU/100 mL limit during in-process testing. Investigation traced the excursion to a gasket in the filtration skid. Batch was rejected by the Qualified Person."},
    {"id": "DEV-2024-002", "lot": "LOT-2024-002", "product": "CLX-300 drug substance", "area": "Cardiology", "date": "2024-08-19",
     "severity": "Minor", "status": "Closed",
     "text": "pH of 6.9 recorded at release testing, within the 6.8 - 7.4 acceptance range. Calibration log entry was initially missing and was added retrospectively."},
    {"id": "DEV-2024-003", "lot": "LOT-2024-003", "product": "IMM-412 drug substance", "area": "Immunology", "date": "2024-09-05",
     "severity": "Critical", "status": "Open",
     "text": "Endotoxin result of 0.8 EU/mL exceeded the limit of below 0.5 EU/mL. Batch placed on quality hold pending Critical deviation approval by the QA Head."},
    {"id": "DEV-2024-004", "lot": "LOT-2024-004", "product": "ZVT-204 drug substance", "area": "Oncology", "date": "2024-10-11",
     "severity": "Major", "status": "Open",
     "text": "Potency measured at 93.5% of reference, outside the 95% - 105% acceptance range. Repeat bioassay is scheduled. Operator " + "Mr. Daniel Reyes" + ", phone " + _FAKE_PHONE + ", performed the original run."},
]

SAFETY_LOG = [
    ("CASE-0001", "PRT-205", "Cardiology", "dyspnea", "Serious", "2024-09-12",
     "Participant reported shortness of breath after titration to 10 mg; event assessed as serious by the investigator and reported within 24 hours. " + _fake_phi_sentence("Dorothy Quinn", "5512087", "05/30/1949")),
    ("CASE-0002", "PRT-101", "Oncology", "nausea", "Non-serious", "2024-06-04",
     "Grade 1 nausea in cohort B resolved without dose modification."),
    ("CASE-0003", "PRT-310", "Immunology", "pruritus", "Non-serious", "2025-02-11",
     "Infusion-related pruritus at DL2 resolved within 2 hours after the infusion rate was reduced."),
    ("CASE-0004", "PRT-101", "Oncology", "transaminase elevation", "Serious", "2024-07-22",
     "ALT elevation above 5 x ULN in cohort C led to treatment interruption and was reported as an SAE."),
]


def write_synthetic_corpus(root: Path | None = None, overwrite: bool = False) -> Path:
    """Create the synthetic corpus files (idempotent)."""
    from docx import Document as DocxDocument

    root = Path(root or CORPUS_DIR)
    (root / "protocols").mkdir(parents=True, exist_ok=True)
    (root / "sops").mkdir(parents=True, exist_ok=True)
    (root / "batch_logs").mkdir(parents=True, exist_ok=True)

    for p in PROTOCOLS:
        path = root / "protocols" / p["file"]
        if path.exists() and not overwrite:
            continue
        d = DocxDocument()
        d.add_paragraph(WATERMARK)
        d.add_heading(f"{p['id']} {p['title']}", level=1)
        d.add_paragraph(f"Protocol ID: {p['id']}")
        d.add_paragraph(f"Therapeutic Area: {p['area']}")
        d.add_paragraph(f"Trial Phase: {p['phase']}")
        d.add_paragraph(f"Effective Date: {p['date']}")
        d.add_paragraph("Document Type: Protocol")
        d.add_paragraph("Page 1 of 9")
        d.add_heading("1. Study Drug and Dosing", level=2)
        d.add_paragraph(f"Investigational product: {p['product']}. Doses and schedules by cohort are shown below.")
        t = d.add_table(rows=len(p["dose_rows"]), cols=len(p["dose_rows"][0]))
        for i, row in enumerate(p["dose_rows"]):
            for j, cell in enumerate(row):
                t.cell(i, j).text = cell
        d.add_heading("2. Inclusion Criteria", level=2)
        for item in p["inclusion"]:
            d.add_paragraph(item, style="List Bullet")
        d.add_heading("3. Exclusion Criteria", level=2)
        for item in p["exclusion"]:
            d.add_paragraph(item, style="List Bullet")
        d.add_heading("4. Safety Reporting", level=2)
        d.add_paragraph(p["ae"])
        d.add_paragraph(WATERMARK)
        d.add_paragraph("Page 7 of 9")
        d.add_heading("5. Case Narrative (synthetic)", level=2)
        d.add_paragraph(p["phi"] + " Narrative retained for redaction testing only.")
        d.save(path)

    for name, body in SOPS.items():
        path = root / "sops" / name
        if overwrite or not path.exists():
            path.write_text(body, encoding="utf-8")

    path = root / "batch_logs" / "batch_deviations.json"
    if overwrite or not path.exists():
        path.write_text(json.dumps(DEVIATIONS, indent=2), encoding="utf-8")

    path = root / "batch_logs" / "safety_log.csv"
    if overwrite or not path.exists():
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["case_id", "protocol_id", "therapeutic_area", "event_term", "seriousness", "onset_date", "narrative"])
            w.writerows(SAFETY_LOG)
    return root
