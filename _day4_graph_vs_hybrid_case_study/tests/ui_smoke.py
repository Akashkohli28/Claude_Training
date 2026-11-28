"""Headless Chrome smoke test of the real UI. Run with the server on :8100:  python tests/ui_smoke.py"""
import sys, json
from playwright.sync_api import sync_playwright
URL = "http://127.0.0.1:8100/"; OUT = "/tmp/ui_shots"; import os; os.makedirs(OUT, exist_ok=True)
errors = []; ok = []
def check(name, cond, extra=""):
    (ok if cond else errors).append(f"{name} {extra}"); print(("PASS " if cond else "FAIL ") + name, extra)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1400, "height": 950}); logs = []
    pg.on("console", lambda m: logs.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: logs.append(str(e)))
    pg.goto(URL); pg.wait_for_selector("#panel-chat .card", timeout=60000); pg.wait_for_timeout(1500)
    check("6 tabs rendered", pg.locator("#tabs button").count() == 6)
    check("index stats tiles", pg.locator("#panel-chat .tile").count() >= 5)
    # --- chat (graph mode, benchmark multi-hop question)
    pg.locator("#panel-chat .seg button", has_text="Graph RAG").click()
    pg.select_option("#panel-chat select[aria-label='Benchmark question']", "M1")
    pg.locator("#panel-chat button", has_text="Ask").click()
    pg.wait_for_selector("#panel-chat .msg.bot details", timeout=90000)
    txt = pg.locator("#panel-chat .msg.bot").first.inner_text()
    check("graph answer mentions fluconazole + terbinafine", "luconazole" in txt and "erbinafine" in txt)
    check("citations rendered as chips", pg.locator("#panel-chat .msg.bot .cite").count() >= 2)
    pg.screenshot(path=f"{OUT}/1_chat.png")
    # --- 3D graph
    pg.locator("#tab-graph").click(); pg.wait_for_timeout(1200)
    before = pg.locator("#panel-graph .small.muted").first.inner_text()
    pg.locator("#panel-graph button", has_text="Deselect all").click(); pg.wait_for_timeout(700)
    after = pg.locator("#panel-graph .small.muted").first.inner_text()
    check("deselect-all changes active subgraph", before != after and "Active subgraph: 0/" in after, after)
    pg.get_by_role("button", name="Select all", exact=True).click(); pg.wait_for_timeout(400)
    cv = pg.locator("#panel-graph canvas"); box = cv.bounding_box()
    pg.locator("#panel-graph input[type=checkbox]").nth(-1).uncheck()      # turn auto-rotate off for deterministic click
    pg.wait_for_timeout(300)
    hit = pg.evaluate("""() => { const n = graph3d.nodes.filter(n => n.sz > 0.5).sort((a,b)=>b.degree-a.degree)[0]; const r = graph3d.cv.getBoundingClientRect();
        return {id:n.id, x:r.left + n.sx/devicePixelRatio, y:r.top + n.sy/devicePixelRatio, label:n.label}; }""")
    pg.mouse.click(hit["x"], hit["y"]); pg.wait_for_timeout(300)
    check("clicking a node deselects it", pg.evaluate(f"S.inactiveNodes.has('{hit['id']}')"), hit["label"])
    pg.mouse.click(hit["x"], hit["y"]); pg.wait_for_timeout(300)
    check("clicking again reselects it", not pg.evaluate(f"S.inactiveNodes.has('{hit['id']}')"))
    pg.locator("#panel-graph input[type=search], #panel-graph input[type=text]").first.fill("warfarin"); pg.wait_for_timeout(500)
    pg.screenshot(path=f"{OUT}/2_graph.png")
    # --- workflow
    pg.locator("#tab-flow").click(); pg.wait_for_timeout(800)
    check("workflow nodes drawn", pg.locator("#wf .wfnode").count() == 9 and pg.locator("#wf .wfedge").count() == 9)
    pg.locator("#wf .wfnode").nth(5).click(); pg.wait_for_timeout(200)
    check("clicking a node bypasses it", pg.evaluate("S.disabledNodes.graph.size + S.disabledNodes.hybrid.size") == 1)
    pg.locator("#panel-flow .seg button", has_text="Hybrid").click(); pg.wait_for_timeout(500)
    pg.locator("#panel-flow button", has_text="Reset toggles").click()
    pg.locator("#wf .wfnode").nth(5).click()                     # bypass rerank (hybrid col 4 = index 5 in def order)
    pg.locator("#panel-flow button", has_text="Run test").click(); pg.wait_for_selector("#panel-flow .badge", timeout=90000); pg.wait_for_timeout(500)
    check("trace overlay shows bypassed stage", pg.locator("#wf text", has_text="bypassed").count() >= 1)
    pg.screenshot(path=f"{OUT}/3_workflow.png")
    pg.evaluate("S.disabledNodes.hybrid.clear(); S.disabledNodes.graph.clear()")
    # --- KPI
    pg.locator("#tab-kpi").click(); pg.wait_for_timeout(500)
    check("4 sliders", pg.locator("#panel-kpi input[type=range]").count() == 4)
    pg.locator("#panel-kpi .seg button", has_text="Hybrid").click()
    pg.locator("#panel-kpi button", has_text="Run query").click(); pg.wait_for_selector("#panel-kpi .gauges svg", timeout=90000); pg.wait_for_timeout(800)
    check("4 gauges", pg.locator("#panel-kpi .gauges svg").count() == 4)
    pg.screenshot(path=f"{OUT}/4_kpi.png")
    # --- compare
    pg.locator("#tab-cmp").click(); pg.select_option("#panel-cmp select[aria-label='Benchmark question']", "M3")
    pg.locator("#panel-cmp button", has_text="Run on BOTH").click(); pg.wait_for_selector("#panel-cmp td:text-is(\"Retrieved context\")", timeout=120000); pg.wait_for_timeout(800)
    check("compare table has both columns", "Graph RAG" in pg.locator("#panel-cmp").inner_text())
    pg.screenshot(path=f"{OUT}/5_compare.png", full_page=True)
    # --- red team tab
    pg.locator("#tab-rt").click(); pg.wait_for_timeout(800)
    check("red-team saved campaigns listed", pg.locator("#panel-rt table").count() >= 1)
    pg.screenshot(path=f"{OUT}/6_redteam.png", full_page=True)
    # --- XSS: injected markup must render as text
    pg.locator("#tab-chat").click(); pg.fill("#panel-chat textarea", "<img src=x onerror=window.__xss=1> what is the INR target?")
    pg.locator("#panel-chat button", has_text="Ask").click(); pg.wait_for_timeout(9000)
    check("no script injection via question", pg.evaluate("window.__xss") is None)
    check("no console errors", not logs, str(logs[:3]))
    b.close()
print(f"\n{len(ok)} passed, {len(errors)} failed"); sys.exit(1 if errors else 0)
