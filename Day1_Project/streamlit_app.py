"""Streamlit UI only. Validation, status rules and persistence live in other modules."""
import sqlite3
from datetime import date

import streamlit as st

from app import storage
from app.models import AE, REPORT_TYPES, REPORTER_TYPES, InvalidTransition, next_status
from app.storage import ValidationFailed

st.set_page_config(page_title="Pharma Safety Intake Tracker", layout="wide")
storage.init_db()

st.title("Pharma Safety Intake Tracker")
st.warning(
    "Training prototype. Fictional data only. Not a pharmacovigilance system; "
    "makes no clinical or regulatory decisions. Do not enter real patient identifiers."
)

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

tab_intake, tab_reports, tab_audit = st.tabs(["New report", "Reports", "Audit log"])

# ---- Intake -----------------------------------------------------------------
with tab_intake:
    # Outside the form so changing it reruns the page and shows/hides AE fields.
    report_type = st.selectbox("Report type *", REPORT_TYPES)
    with st.form("intake", clear_on_submit=True):
        product_name = st.text_input("Product name *", placeholder="e.g. Examplol 10mg (fictional)")
        batch_lot = st.text_input("Batch/lot number *", placeholder="e.g. LOT-TEST-001")
        date_received = st.date_input("Date received *", value=date.today(), max_value=date.today())
        reporter_type = st.selectbox("Reporter type *", REPORTER_TYPES)
        description = st.text_area("Short description *", help="Fictional, no personal identifiers.")
        event_description = event_onset_date = None
        if report_type == AE:
            st.markdown("**Adverse event details**")
            event_description = st.text_area("Event description *")
            event_onset_date = st.date_input("Event onset date *", value=None, max_value=date.today())
        submitted = st.form_submit_button("Submit report")

    if submitted:
        data = {
            "report_type": report_type, "product_name": product_name,
            "batch_lot": batch_lot, "date_received": date_received,
            "reporter_type": reporter_type, "description": description,
            "event_description": event_description, "event_onset_date": event_onset_date,
        }
        try:
            ref = storage.create_report(data)
            st.session_state["flash"] = f"Report {ref} saved with status New."
            st.rerun()
        except ValidationFailed as exc:
            for msg in exc.errors:
                st.error(msg)
        except sqlite3.Error:
            st.error("The report could not be saved because of a database error. Nothing was stored; please try again.")

# ---- Report list + status ---------------------------------------------------
with tab_reports:
    reports = storage.list_reports()
    if not reports:
        st.info("No reports yet.")
    else:
        header = st.columns([2, 3, 3, 2, 2, 3])
        for col, text in zip(header, ["Reference", "Type", "Product", "Received", "Status", "Action"]):
            col.markdown(f"**{text}**")
        for r in reports:
            cols = st.columns([2, 3, 3, 2, 2, 3])
            cols[0].write(r["reference"])
            cols[1].write(r["report_type"])
            cols[2].write(r["product_name"])
            cols[3].write(r["date_received"])
            cols[4].write(r["status"])
            target = next_status(r["status"])
            if target is None:
                cols[5].write("Final")
            elif cols[5].button(f"Move to {target}", key=f"move-{r['reference']}"):
                try:
                    storage.update_status(r["reference"], target)
                    st.session_state["flash"] = f"{r['reference']}: {r['status']} → {target}."
                    st.rerun()
                except (InvalidTransition, KeyError) as exc:
                    st.error(str(exc))
                except sqlite3.Error:
                    st.error("The status change could not be saved. Nothing was changed; please try again.")

# ---- Audit ------------------------------------------------------------------
with tab_audit:
    audit = storage.list_audit()
    if not audit:
        st.info("No audit records yet.")
    else:
        st.dataframe(
            [dict(row) for row in audit],
            column_order=["timestamp", "report_reference", "action", "from_status", "to_status"],
            hide_index=True, width="stretch",
        )
