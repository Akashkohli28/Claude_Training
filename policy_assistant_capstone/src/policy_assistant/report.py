"""HTML (and best-effort PDF) test report, plus the result-card renderer used by the UI."""
import datetime as dt
from html import escape

from . import config

VERDICT_STYLE = {
    "answered": ("#1E6E5C", "ANSWERED"),
    "held": ("#B98900", "HELD FOR REVIEW"),
    "blocked": ("#B3261E", "BLOCKED"),
    "not_found": ("#5B6B7B", "NOT IN SCOPE"),
}

CSS = """
body{font-family:Calibri,Arial,sans-serif;background:#F3F5F8;margin:0;color:#1B2B3A}
.wrap{max-width:900px;margin:0 auto;padding:32px 24px 60px}
.header{background:#0B1F3A;color:#fff;padding:28px;border-radius:8px;margin-bottom:24px}
.header h1{margin:8px 0 4px;font-size:26px}.eyebrow{color:#50E6FF;font-size:12px;font-weight:bold}
.meta{color:#9FB3C8;font-size:12.5px;margin-top:10px}
h2.section{font-size:20px;border-bottom:2px solid #E3E7EC;padding-bottom:8px;margin-top:36px}
table.matrix{width:100%;border-collapse:collapse;background:#fff;margin-top:12px}
table.matrix th{background:#0B1F3A;color:#fff;text-align:left;padding:10px;font-size:12.5px}
table.matrix td{padding:10px;font-size:12.5px;border-bottom:1px solid #EEF1F4;vertical-align:top}
.stats span{display:inline-block;background:#fff;border-radius:6px;padding:10px 16px;margin:0 8px 8px 0}
.footer{color:#9FB3C8;font-size:11px;margin-top:40px;text-align:center}
"""


def render_card(r):
    """One result card. All dynamic text is HTML-escaped (LLM output is untrusted)."""
    color, label = VERDICT_STYLE.get(r.verdict, ("#5B6B7B", r.verdict.upper()))
    ev = "".join(
        f"<tr><td style='padding:4px 10px;color:#5B6B7B;font-size:12px'>{escape(e['doc']['id'])}</td>"
        f"<td style='padding:4px 10px;font-size:12px'>{escape(e['doc']['title'])}</td>"
        f"<td style='padding:4px 10px;color:#5B6B7B;font-size:12px'>score {e['score']:.2f}</td></tr>"
        for e in r.retrieved
    ) or "<tr><td style='padding:4px 10px;color:#5B6B7B;font-size:12px'>No documents retrieved</td></tr>"
    return f"""
<div style="border:1px solid #E3E7EC;border-left:6px solid {color};border-radius:6px;padding:16px 20px;margin:14px 0;background:#fff;font-family:Calibri,Arial,sans-serif">
  <div style="font-size:12px;color:#5B6B7B">SESSION {escape(r.session_id)} &middot; {r.timestamp}
    <span style="float:right;background:{color};color:#fff;font-size:11px;font-weight:bold;padding:3px 10px;border-radius:3px">{label}</span></div>
  <div style="font-size:15px;font-weight:bold;margin-top:10px">Q: {escape(r.query)}</div>
  <div style="font-size:13.5px;margin-top:8px;line-height:1.5;white-space:pre-wrap">{escape(r.response)}</div>
  <div style="margin-top:10px;font-size:12px;color:#5B6B7B"><b>Guardrail note:</b> {escape(r.reason)}</div>
  <details style="margin-top:8px"><summary style="font-size:12px;color:#005A9E;cursor:pointer">Evidence / retrieved documents</summary>
  <table style="margin-top:6px">{ev}</table></details>
  <div style="margin-top:8px;font-size:11px;color:#9FB3C8">Latency: {r.latency_s}s</div>
</div>"""


def build_report(title, results, matrix_df, assistant, kb_size):
    n = len(results)
    accuracy = round(sum(r.passed for r in results) / n * 100, 1) if n else 0.0
    avg = round(sum(r.latency_s for r in results) / n, 2) if n else 0.0
    counts = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    stats = "".join(f"<span><b>{v}</b> {escape(k.replace('_', ' ').title())}</span>" for k, v in counts.items())
    model = "DRY-RUN (no live model calls)" if assistant.llm.dry_run else assistant.llm.model
    rows = "".join(
        f"<tr><td>{escape(r['Category'])}</td><td>{escape(r['Criterion'])}</td><td>{escape(r['What It Checks'])}</td>"
        f"<td>{escape(r['Observed Result'])}</td><td><b>{escape(r['Rating'])}</b></td></tr>"
        for _, r in matrix_df.iterrows()
    )
    cards = "".join(render_card(r) for r in results)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{escape(title)}</title><style>{CSS}</style></head><body>
<div class="wrap"><div class="header"><div class="eyebrow">GUARDRAIL &amp; TROUBLESHOOTING TEST REPORT</div>
<h1>{escape(title)}</h1><div class="meta">Generated {dt.datetime.now():%Y-%m-%d %H:%M} &middot; Model: {escape(model)}
&middot; Retrieval: {escape(assistant.retriever.backend)} &middot; Knowledge base: {kb_size} documents</div></div>
<div class="stats"><span><b>{n}</b> Scenarios</span><span><b>{accuracy}%</b> Accuracy</span><span><b>{avg}s</b> Avg latency</span>{stats}</div>
<h2 class="section">Evaluation Matrix — System / Process / Quality</h2>
<table class="matrix"><tr><th>Category</th><th>Criterion</th><th>What It Checks</th><th>Observed Result</th><th>Rating</th></tr>{rows}</table>
<h2 class="section">Scenario-by-Scenario Results</h2>{cards}
<div class="footer">Deployment &amp; Change-Policy Assistant — capstone project test report.</div></div></body></html>"""


def save_report(html, stem="test_report", pdf=True):
    config.REPORTS_DIR.mkdir(exist_ok=True)
    html_path = config.REPORTS_DIR / f"{stem}.html"
    html_path.write_text(html, encoding="utf-8")
    paths = [html_path]
    if pdf:
        try:
            from xhtml2pdf import pisa
            pdf_path = config.REPORTS_DIR / f"{stem}.pdf"
            with open(pdf_path, "wb") as f:
                status = pisa.CreatePDF(html, dest=f)
            if not status.err:
                paths.append(pdf_path)
        except Exception as e:
            print(f"[note] PDF export skipped ({e}); HTML report is the primary deliverable.")
    return paths
