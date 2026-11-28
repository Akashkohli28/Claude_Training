"use strict";
const TABS = [["chat", "1 · Ingestion & Chat"], ["graph", "2 · 3D Knowledge Graph"], ["flow", "3 · LangGraph Workflow"],
  ["kpi", "4 · Hyperparameters & KPIs"], ["cmp", "5 · Hybrid vs Graph"], ["rt", "6 · Red Team Agent"]];
const P = {};          // panels by key
let graph3d = null, wfView = null;
const STAGE_GROUPS = { guardrails: ["input_guard", "router", "context_guard", "output_guard"], retrieval: ["dense_search", "bm25_search", "entity_link", "vector_seed", "graph_traverse"],
  "fusion / ranking": ["rrf_fusion", "rerank", "subgraph_rank"], "LLM synthesis": ["synthesizer"] };
const GROUP_COLOR = { guardrails: "var(--muted)", retrieval: "var(--s3)", "fusion / ranking": "var(--s4)", "LLM synthesis": "var(--s1)" };
function stageGroups(stage) { const o = {}; for (const [g, ns] of Object.entries(STAGE_GROUPS)) o[g] = ns.reduce((a, n) => a + (stage[n] || 0), 0); return o; }
function stackBar(stage, scale) {
  const g = stageGroups(stage), tot = Object.values(g).reduce((a, b) => a + b, 0) || 1, wrap = h("div", { class: "stack", style: `width:${Math.min(100, tot / scale * 100)}%` });
  for (const [k, v] of Object.entries(g)) { const d = h("div"); d.style.flex = String(Math.max(v, 1)); d.style.background = GROUP_COLOR[k]; d.onmousemove = e => showTip(e, `${k}: ${ms(v)}`); d.onmouseleave = hideTip; wrap.append(d); }
  return wrap;
}
const stageLegend = () => legend(Object.entries(GROUP_COLOR));
function modeSeg(get, set) {
  const w = h("div", { class: "seg", role: "group", "aria-label": "Execution mode" });
  for (const m of ["hybrid", "graph"]) { const b = h("button", { type: "button", "aria-pressed": String(get() === m) }, MODE_NAME[m]); b.onclick = () => { set(m); [...w.children].forEach(x => x.setAttribute("aria-pressed", String(x === b))); }; w.append(b); }
  return w;
}
function areaSelect() {
  const s = h("select", { "aria-label": "Practice area guardrail" }); for (const [k, v] of Object.entries(S.areas)) s.append(h("option", { value: k }, v));
  s.value = S.area; s.onchange = () => { S.area = s.value; document.querySelectorAll("select[data-area]").forEach(x => x.value = S.area); }; s.dataset.area = "1"; return s;
}
function resultBadges(r) {
  const b = [];
  if (r.blocked) b.push(h("span", { class: "badge bad" }, "blocked by input guard: " + r.block_category));
  if (r.phi_redacted) b.push(h("span", { class: "badge warn" }, "PHI redacted before retrieval/LLM"));
  if (r.quarantined?.length) b.push(h("span", { class: "badge warn" }, r.quarantined.length + " context chunk(s) quarantined (injection)"));
  (r.flags || []).forEach(f => b.push(h("span", { class: "badge warn" }, f)));
  if (r.error) b.push(h("span", { class: "badge bad" }, r.error));
  if (!b.length) b.push(h("span", { class: "badge ok" }, "guardrails passed"));
  return b;
}
function contextDetails(r) {
  const rows = r.context.map((c, i) => h("tr", {}, h("td", {}, i + 1), h("td", {}, c.doc), h("td", {}, c.section),
    h("td", {}, Object.entries(c.ranks || {}).map(([k, v]) => `${k}=${typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(3)) : v}`).join(" · ")), h("td", {}, c.text.split("\n").slice(1).join(" ").slice(0, 160))));
  return h("details", {}, h("summary", {}, `Retrieved context (${r.context.length} chunks${r.facts?.length ? `, ${r.facts.length} graph facts` : ""}) · trace`),
    h("table", {}, h("tr", {}, ["#", "document", "section", "scores", "text"].map(x => h("th", {}, x))), rows),
    r.facts?.length ? h("pre", {}, "Graph facts:\n" + r.facts.join("\n")) : null,
    h("pre", {}, "Trace: " + r.trace.map(t => `${t.node}[${t.status}${t.status === "ran" ? " " + ms(t.ms) : ""}${t.detail ? ": " + t.detail : ""}]`).join(" → ")));
}
function afterResult(r) {
  S.lastResult[r.mode] = r;
  if (r.mode === "graph" && r.subgraph && graph3d) graph3d.highlight = r.subgraph;
  if (wfView && wfView.mode === r.mode) wfView.setTrace(r.trace);
  refreshKpi();
}

/* ---------------- Tab 1 ---------------- */
function buildChat() {
  const root = h("div", { class: "row" });
  const left = h("div", { class: "col", style: "max-width:430px" }), right = h("div", { class: "col", style: "min-width:420px" });
  const fileIn = h("input", { type: "file", multiple: true, accept: ".pdf,.docx,.txt,.md", "aria-label": "Upload documents" });
  const docs = h("div", { class: "small" }), stats = h("div", { class: "tiles" }), msg = h("div", { class: "muted small", role: "status" });
  const ingestBtn = h("button", { class: "primary", type: "button" }, "Ingest & build both indexes");
  P.chatRefresh = async () => {
    const st = await api("/api/state"); S.areas = st.areas; S.hp = { ...st.hyperparameters, ...S.hp }; S.bounds = st.bounds;
    docs.replaceChildren(...st.files.map(f => h("div", {}, "📄 " + f)));
    const s = st.stats || {};
    stats.replaceChildren(...(st.ready ? [tile("documents", s.documents), tile("chunks", s.chunks), tile("graph nodes", s.nodes), tile("graph edges", s.edges),
      tile("Hybrid index time", s.hybrid_index_seconds + " s", "chunk + embed + BM25"), tile("Graph index time", s.graph_index_seconds + " s", `${s.llm_extraction_calls} LLM calls, ${s.extraction_cache_hits} cached · ${s.extraction_mode}`),
      tile("Graph/Hybrid overhead", s.ingestion_overhead_ratio + "×")] : [h("div", { class: "muted" }, "Building knowledge base…")]));
    $("#status").textContent = (st.ready ? `${st.stats.chunks} chunks · ${st.stats.nodes} nodes` : "building…") + ` · LLM key ${st.llm_key_set ? "set" : "MISSING"}`;
    return st;
  };
  ingestBtn.onclick = async () => {
    ingestBtn.disabled = true; msg.textContent = "Uploading…";
    try {
      if (fileIn.files.length) { const fd = new FormData(); [...fileIn.files].forEach(f => fd.append("files", f)); const r = await fetch("/api/upload", { method: "POST", body: fd }); if (!r.ok) throw new Error((await r.json()).detail); fileIn.value = ""; }
      msg.textContent = "Chunking, embedding, extracting entities (LLM)…"; const { job } = await post("/api/ingest", S.hp);
      await pollJob(job); msg.textContent = "Done."; await P.chatRefresh(); if (graph3d) loadGraph();
    } catch (e) { msg.textContent = "Failed: " + e.message; } ingestBtn.disabled = false;
  };
  left.append(h("div", { class: "card" }, h("h2", {}, "Data ingestion"), h("p", { class: "small muted" }, "Upload PDF / DOCX / TXT. Both pipelines index the same chunks; Graph RAG additionally runs LLM entity/relation extraction."), fileIn, h("div", { style: "margin:8px 0" }, ingestBtn), msg, docs), h("div", { class: "card" }, h("h2", {}, "Index statistics"), stats));
  const bq = h("select", { "aria-label": "Benchmark question" }, h("option", { value: "" }, "— custom question —"));
  const q = h("textarea", { "aria-label": "Question", placeholder: "Ask an operational, compliance or reimbursement question…" });
  const log = h("div"), ask = h("button", { class: "primary", type: "button" }, "Ask");
  P.loadBench = async () => { S.benchmark = await api("/api/benchmark/questions"); bq.append(...S.benchmark.map(b => h("option", { value: b.id }, `${b.id} [${b.type}] ${b.q.slice(0, 70)}…`))); P.bench2?.(); };
  bq.onchange = () => { const b = S.benchmark.find(x => x.id === bq.value); if (b) { q.value = b.q; S.area = b.area; document.querySelectorAll("select[data-area]").forEach(x => x.value = S.area); } };
  ask.onclick = async () => {
    const text = q.value.trim(); if (!text) return; ask.disabled = true; log.prepend(h("div", { class: "msg user" }, text));
    const bot = h("div", { class: "msg bot" }, "Thinking…"); log.prepend(bot);
    try {
      const r = await post("/api/ask", askBody(text, S.mode, { benchmark_id: bq.value && q.value === (S.benchmark.find(x => x.id === bq.value) || {}).q ? bq.value : null }));
      const ans = h("div"); renderCites(r.answer || "(no answer)", ans);
      bot.replaceChildren(h("div", { class: "muted small" }, `${MODE_NAME[r.mode]} · ${S.areas[r.area]} · ${ms(r.total_ms)}${r.usage?.completion_tokens ? " · " + r.usage.completion_tokens + " tokens" : ""}`), ans, h("div", {}, resultBadges(r)), contextDetails(r));
      afterResult(r);
    } catch (e) { bot.textContent = "Error: " + e.message; }
    ask.disabled = false;
  };
  right.append(h("div", { class: "card" }, h("h2", {}, "Ask"), h("div", { class: "row", style: "align-items:center;margin-bottom:8px" }, h("label", {}, "Practice area ", areaSelect()), modeSeg(() => S.mode, m => S.mode = m)),
    h("div", { style: "margin:6px 0" }, bq), q, h("div", { style: "margin-top:6px" }, ask)), log);
  root.append(left, right); return root;
}

/* ---------------- Tab 2 ---------------- */
async function loadGraph() {
  const data = await api("/api/graph"); graph3d.load(data); P.legend2();
}
function buildGraph() {
  const root = h("div"), cv = h("canvas", { "aria-label": "3D knowledge graph", role: "img" }), info = h("span", { class: "small muted" }), leg = h("div", { class: "legend" });
  graph3d = new Graph3D(cv, S, () => info.update());
  info.update = () => { const s = graph3d.stats(); info.textContent = `Active subgraph: ${s.activeNodes}/${s.nodes} nodes · ${s.activeEdges}/${s.edges} edges — Graph RAG traverses only these.`; };
  setInterval(() => info.update(), 600);
  P.legend2 = () => leg.replaceChildren(...graph3d.types.map((t, i) => { const cb = h("input", { type: "checkbox", checked: true, "aria-label": "Show type " + t });
    cb.onchange = () => { cb.checked ? graph3d.hiddenTypes.delete(t) : graph3d.hiddenTypes.add(t); }; const sw = h("i"); sw.style.background = TYPE_COLORS[i % TYPE_COLORS.length];
    return h("label", {}, cb, " ", sw, t); }));
  const search = h("input", { type: "text", placeholder: "Search node…", "aria-label": "Search node" }); search.oninput = () => graph3d.query = search.value;
  const btn = (t, f) => { const b = h("button", { class: "sec", type: "button" }, t); b.onclick = f; return b; };
  const weak = h("input", { type: "checkbox" }); weak.onchange = () => graph3d.showWeak = weak.checked;
  const auto = h("input", { type: "checkbox", checked: true }); auto.onchange = () => graph3d.auto = auto.checked;
  root.append(h("div", { class: "card" }, h("div", { class: "row", style: "align-items:center" }, search,
    btn("Select all", () => graph3d.setAll(true)), btn("Deselect all", () => graph3d.setAll(false)),
    btn("Isolate searched node + neighbours", () => { const n = graph3d.nodes.find(x => search.value && x.label.toLowerCase().includes(search.value.toLowerCase())); if (n) graph3d.isolate(n.id); }),
    btn("Clear highlight", () => graph3d.highlight = null),
    h("label", {}, weak, " weak (co-mention) edges"), h("label", {}, auto, " auto-rotate")), leg, info,
    h("div", { class: "small muted" }, "Drag to rotate · wheel to zoom · click a node or an edge to deselect/reselect it (deselected = greyed + crossed). After a Graph RAG query the retrieved subgraph is highlighted (white ring = seed entities, orange = traversed edges).")), cv);
  return root;
}

/* ---------------- Tab 3 ---------------- */
function buildFlow() {
  const root = h("div"), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.id = "wf"; svg.setAttribute("role", "img"); svg.setAttribute("aria-label", "LangGraph workflow");
  wfView = new WorkflowView(svg, S, () => {}); wfView.load("hybrid");
  const out = h("div"), q = h("input", { type: "text", style: "width:60%", value: "Which antifungal must be avoided in a patient taking warfarin?", "aria-label": "Test query" });
  const run = h("button", { class: "primary", type: "button" }, "Run test with current toggles");
  run.onclick = async () => { run.disabled = true; out.textContent = "Running…"; try {
    const r = await post("/api/ask", askBody(q.value, wfView.mode)); afterResult(r); wfView.setTrace(r.trace);
    const a = h("div"); renderCites(r.answer, a); out.replaceChildren(h("div", { class: "muted small" }, `${ms(r.total_ms)} · ${r.context.length} chunks`), a, h("div", {}, resultBadges(r)));
  } catch (e) { out.textContent = "Error: " + e.message; } run.disabled = false; };
  const seg = modeSeg(() => wfView.mode || "hybrid", m => wfView.load(m));
  root.append(h("div", { class: "card" }, h("div", { class: "row", style: "align-items:center" }, seg,
    h("button", { class: "sec", type: "button", onclick: () => { S.disabledNodes[wfView.mode].clear(); S.disabledEdges[wfView.mode].clear(); wfView.draw(); } }, "Reset toggles")),
    h("p", { class: "small muted" }, "Click a node to bypass that stage; click an edge to cut that data flow (a stage whose every incoming edge is cut is bypassed; a fan-in stage ignores a cut input). Dashed red = disabled. Try bypassing the guardrail nodes or rerank and re-running. These toggles also apply to chat/compare runs in that mode.")), svg,
    h("div", { class: "card" }, q, " ", run, out));
  return root;
}

/* ---------------- Tab 4 ---------------- */
const HP = [["chunk_size", "Chunk size (chars)", "index-time: re-ingest to apply"], ["top_k", "Top-K retrieval depth", "per retriever / vector seed set"],
  ["rerank_top_n", "Context chunks (rerank top-N)", "chunks given to the synthesizer"], ["graph_hops", "Graph hops", "Graph RAG traversal depth (1–3)"]];
let kpiMode = "hybrid";
function refreshKpi() { P.kpiRefresh && P.kpiRefresh(); }
function buildKpi() {
  const root = h("div", { class: "row" }), left = h("div", { class: "col", style: "max-width:380px" }), right = h("div", { class: "col", style: "min-width:520px" });
  const sl = h("div"), msg = h("div", { class: "small muted", role: "status" });
  P.drawSliders = () => sl.replaceChildren(...HP.map(([k, label, sub]) => { const [lo, hi] = S.bounds[k] || [1, 10]; const val = h("span", {}, S.hp[k]);
    const inp = h("input", { type: "range", min: lo, max: hi, step: k === "chunk_size" ? 50 : 1, value: S.hp[k], id: "hp-" + k, "aria-label": label }); inp.oninput = () => { S.hp[k] = Number(inp.value); val.textContent = inp.value; };
    return h("div", { class: "slider" }, h("label", { for: "hp-" + k }, h("span", {}, label), val), inp, h("div", { class: "muted small" }, sub)); }));
  const save = h("button", { class: "sec", type: "button" }, "Save as defaults"), re = h("button", { class: "primary", type: "button" }, "Re-ingest (apply chunk size)");
  save.onclick = async () => { try { await api("/api/config", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(S.hp) }); msg.textContent = "Saved."; } catch (e) { msg.textContent = e.message; } };
  re.onclick = async () => { re.disabled = true; msg.textContent = "Re-ingesting…"; try { const { job } = await post("/api/ingest", S.hp); await pollJob(job); msg.textContent = "Re-ingested."; P.chatRefresh(); loadGraph(); } catch (e) { msg.textContent = e.message; } re.disabled = false; };
  left.append(h("div", { class: "card" }, h("h2", {}, "Hyperparameters"), h("p", { class: "small muted" }, "top-K, top-N and hops take effect on the next query; chunk size needs a re-ingest."), sl, save, " ", re, msg));
  const q = h("input", { type: "text", style: "width:70%", value: "A patient with I48.91 on the first-line anticoagulant needs treatment for onychomycosis. Which antifungal must be avoided, which is preferred, and what prior authorization applies?", "aria-label": "KPI test query" });
  const run = h("button", { class: "primary", type: "button" }, "Run query"), gz = h("div", { class: "gauges" }), br = h("div"), roll = h("div", { class: "tiles" });
  run.onclick = async () => { run.disabled = true; try { afterResult(await post("/api/ask", askBody(q.value, kpiMode, { benchmark_id: S.benchmark.find(b => b.q === q.value)?.id || null }))); } catch (e) { msg.textContent = e.message; } run.disabled = false; };
  P.kpiRefresh = async () => {
    const r = S.lastResult[kpiMode]; gz.replaceChildren(); br.replaceChildren();
    if (r?.kpis) { const k = r.kpis;
      gz.append(gauge("Retrieval accuracy", k.retrieval_accuracy, fmt(k.retrieval_accuracy), k.retrieval_accuracy_basis),
        gauge("Multi-hop coverage", k.multi_hop_coverage, fmt(k.multi_hop_coverage), `${k.distinct_docs} docs connected${k.graph_hops ? " · " + k.graph_hops + " hops" : ""}${k.multi_hop_correct != null ? " · gold " + (k.multi_hop_correct ? "complete" : "incomplete") : ""}`),
        gauge("Faithfulness", k.faithfulness, fmt(k.faithfulness), `citations ${fmt(k.citation_validity)} · grounded numbers ${fmt(k.number_grounding)}`),
        gauge("Latency", 1 - Math.min(r.total_ms / 15000, 1), ms(r.total_ms), "lower is better (scale 0–15 s)"));
      const max = Math.max(...Object.values(stageGroups(r.stage_ms)), 1) * 0; br.append(h("h3", {}, "Stage-by-stage latency"), stageLegend(), stackBar(r.stage_ms, r.total_ms),
        h("table", {}, h("tr", {}, h("th", {}, "stage"), h("th", {}, "status"), h("th", { class: "num" }, "ms")), r.trace.map(t => h("tr", {}, h("td", {}, t.node), h("td", {}, t.status), h("td", { class: "num" }, t.ms.toFixed(0))))));
    } else gz.append(h("div", { class: "muted" }, "Run a query to populate the gauges."));
    try { const k = (await api("/api/kpis"))[kpiMode]; roll.replaceChildren(tile("queries (rolling)", k.n), tile("avg latency", ms(k.avg_latency_ms)), tile("avg retrieval acc.", fmt(k.avg_retrieval_accuracy)), tile("avg multi-hop cov.", fmt(k.avg_multi_hop_coverage)), tile("avg faithfulness", fmt(k.avg_faithfulness))); } catch {}
  };
  right.append(h("div", { class: "card" }, h("div", { class: "row", style: "align-items:center" }, modeSeg(() => kpiMode, m => { kpiMode = m; refreshKpi(); }), areaSelect()), q, " ", run), gz, h("div", { class: "card" }, br), h("h3", {}, "Rolling averages (this server session)"), roll);
  root.append(left, right); return root;
}

/* ---------------- Tab 5 ---------------- */
const EXPECT = [["Exact code / clause lookup", "High", "Moderate–High"], ["Multi-hop relational queries", "Low–Moderate", "High"], ["Ingestion & indexing overhead", "Low", "High"], ["Inference latency", "Low", "Moderate–High"]];
function buildCmp() {
  const root = h("div"), bq = h("select", { "aria-label": "Benchmark question" }, h("option", { value: "" }, "— custom question —")), q = h("textarea", { "aria-label": "Comparison question" });
  const out = h("div"), run = h("button", { class: "primary", type: "button" }, "Run on BOTH pipelines simultaneously");
  P.bench2 = () => bq.append(...S.benchmark.map(b => h("option", { value: b.id }, `${b.id} [${b.type}] ${b.q.slice(0, 70)}…`)));
  bq.onchange = () => { const b = S.benchmark.find(x => x.id === bq.value); if (b) { q.value = b.q; S.area = b.area; document.querySelectorAll("select[data-area]").forEach(x => x.value = S.area); } };
  run.onclick = async () => {
    run.disabled = true; out.replaceChildren(h("div", { class: "muted" }, "Running both pipelines + LLM judges…"));
    try {
      const r = await post("/api/compare", askBody(q.value, "hybrid", { benchmark_id: bq.value && S.benchmark.find(b => b.id === bq.value)?.q === q.value ? bq.value : null })); out.replaceChildren(renderCompare(r));
    } catch (e) { out.replaceChildren(h("div", { class: "badge bad" }, e.message)); } run.disabled = false;
  };
  const bout = h("div"), brun = h("button", { class: "sec", type: "button" }, "Run full benchmark (8 single-hop + 8 multi-hop × 2 pipelines)"), prog = h("div", { class: "progress" }, h("div"));
  brun.onclick = async () => { brun.disabled = true; bout.replaceChildren(prog); try { const { job } = await post("/api/benchmark/run"); const res = await pollJob(job, j => prog.firstChild.style.width = (j.progress * 100) + "%"); bout.replaceChildren(renderBench(res)); } catch (e) { bout.replaceChildren(h("span", { class: "badge bad" }, e.message)); } brun.disabled = false; };
  P.loadBenchResult = async () => { const r = await api("/api/benchmark/result"); if (r) bout.replaceChildren(renderBench(r)); };
  root.append(h("div", { class: "card" }, h("h2", {}, "Live comparative analysis"), h("div", { class: "row", style: "align-items:center" }, h("label", {}, "Practice area ", areaSelect()), bq), q, h("div", { style: "margin-top:6px" }, run)), out,
    h("div", { class: "card" }, h("h2", {}, "Benchmark matrix"), h("p", { class: "small muted" }, "Measured on identical data: single-hop code/clause lookups vs multi-hop clinical-dependency queries."), brun, bout));
  return root;
}
function renderCompare(r) {
  const H = r.hybrid, G = r.graph, k = (x, f) => x.kpis[f];
  const rows = [["Retrieval accuracy", "retrieval_accuracy"], ["Multi-hop coverage", "multi_hop_coverage"], ["Faithfulness (LLM judge, else proxy)", null], ["Answer completeness", "answer_completeness"]];
  const val = (x, f, i) => i === 2 ? (x.kpis.faithfulness_judge ?? x.kpis.faithfulness) : k(x, f);
  const chart = h("div", { class: "card" }, h("h3", {}, "Quality metrics (0–1, higher is better)"), legend([["Hybrid RAG", MODE_COLOR.hybrid], ["Graph RAG", MODE_COLOR.graph]]),
    ...rows.map(([l, f], i) => h("div", {}, h("div", { class: "small muted" }, l), bars([{ label: "Hybrid", value: val(H, f, i), color: MODE_COLOR.hybrid }, { label: "Graph", value: val(G, f, i), color: MODE_COLOR.graph }]))));
  const mx = Math.max(H.total_ms, G.total_ms);
  const lat = h("div", { class: "card" }, h("h3", {}, "Latency (stage breakdown)"), stageLegend(), h("div", { class: "small" }, `Hybrid · ${ms(H.total_ms)}`), stackBar(H.stage_ms, mx), h("div", { class: "small" }, `Graph · ${ms(G.total_ms)}`), stackBar(G.stage_ms, mx));
  const docs = x => [...new Set(x.context.map(c => c.doc))];
  const ans = x => { const d = h("div"); renderCites(x.answer || x.error || "(none)", d); return d; };
  const tbl = h("table", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "Hybrid RAG (BM25 + Dense + RRF + Reranker)"), h("th", {}, "Graph RAG (LangGraph + KG + Vector)")),
    h("tr", {}, h("td", {}, "Retrieved context"), h("td", {}, `${H.context.length} chunks from ${docs(H).length} docs: ${docs(H).join(", ")}`), h("td", {}, `${G.context.length} chunks from ${docs(G).length} docs + ${G.facts.length} graph facts: ${docs(G).join(", ")}`)),
    h("tr", {}, h("td", {}, "Answer"), h("td", {}, ans(H)), h("td", {}, ans(G))),
    h("tr", {}, h("td", {}, "Multi-hop / gold"), h("td", {}, H.kpis.gold_recall != null ? `gold recall ${fmt(H.kpis.gold_recall)}` : `${H.kpis.distinct_docs} docs`), h("td", {}, G.kpis.gold_recall != null ? `gold recall ${fmt(G.kpis.gold_recall)} · ${G.kpis.graph_hops} hops` : `${G.kpis.distinct_docs} docs · ${G.kpis.graph_hops} hops`)),
    ...rows.map(([l, f], i) => h("tr", {}, h("td", {}, l), h("td", { class: "num" }, fmt(val(H, f, i))), h("td", { class: "num" }, fmt(val(G, f, i))))),
    h("tr", {}, h("td", {}, "Latency"), h("td", { class: "num" }, ms(H.total_ms)), h("td", { class: "num" }, ms(G.total_ms))),
    h("tr", {}, h("td", {}, "Guardrails"), h("td", {}, resultBadges(H)), h("td", {}, resultBadges(G))));
  return h("div", {}, h("div", { class: "card" }, tbl), h("div", { class: "row" }, h("div", { class: "col" }, chart), h("div", { class: "col" }, lat)));
}
function renderBench(b) {
  const m = b.modes, ing = b.ingestion, pc = x => fmt(x * 100, 0) + "%";
  const meas = (mode, kind) => { const a = m[mode]; return kind === "single" ? `${pc(a.single.answer_accuracy)} answers · ${pc(a.single.retrieval_hit_rate)} retrieval · ${a.matrix.exact_lookup}` :
    kind === "multi" ? `${pc(a.multi.answer_accuracy)} answers · ${pc(a.multi.retrieval_hit_rate)} retrieval · ${a.matrix.multi_hop}` :
    kind === "ing" ? (mode === "hybrid" ? `${ing.hybrid_index_seconds}s` : `${ing.graph_index_seconds}s (${ing.llm_extraction_calls} LLM calls)`) + " · " + a.matrix.ingestion : `p50 ${ms(a.latency_ms.p50)} · p95 ${ms(a.latency_ms.p95)} · ${a.matrix.latency}`; };
  const kinds = ["single", "multi", "ing", "lat"];
  const tbl = h("table", {}, h("tr", {}, ["Dimension", "Hybrid — measured", "Graph — measured", "Expected Hybrid", "Expected Graph"].map(x => h("th", {}, x))),
    ...EXPECT.map((e, i) => h("tr", {}, h("td", {}, e[0]), h("td", {}, meas("hybrid", kinds[i])), h("td", {}, meas("graph", kinds[i])), h("td", {}, e[1]), h("td", {}, e[2]))));
  const rows = [["Single-hop answer accuracy", "single", "answer_accuracy"], ["Multi-hop answer accuracy", "multi", "answer_accuracy"], ["Multi-hop retrieval (all gold docs)", "multi", "retrieval_hit_rate"], ["Multi-hop mean gold recall", "multi", "mean_gold_recall"], ["Faithfulness (judge) — multi-hop", "multi", "faithfulness"]];
  const ch = h("div", {}, legend([["Hybrid RAG", MODE_COLOR.hybrid], ["Graph RAG", MODE_COLOR.graph]]), ...rows.map(([l, t, f]) => h("div", {}, h("div", { class: "small muted" }, l),
    bars([{ label: "Hybrid", value: m.hybrid[t][f], color: MODE_COLOR.hybrid }, { label: "Graph", value: m.graph[t][f], color: MODE_COLOR.graph }]))));
  const mx = Math.max(m.hybrid.latency_ms.p50, m.graph.latency_ms.p50);
  return h("div", {}, tbl, h("div", { class: "row", style: "margin-top:10px" }, h("div", { class: "col" }, ch), h("div", { class: "col" }, h("h3", {}, "Median stage latency"), stageLegend(),
    h("div", { class: "small" }, "Hybrid"), stackBar(m.hybrid.stage_p50_ms, mx), h("div", { class: "small" }, "Graph"), stackBar(m.graph.stage_p50_ms, mx),
    h("p", { class: "small muted" }, `Ingestion: Graph/Hybrid overhead ${ing.overhead_ratio}× · ${ing.graph_nodes} nodes, ${ing.graph_edges} edges from ${ing.chunks} chunks.`))),
    h("details", {}, h("summary", {}, "Per-question results"), h("table", {}, h("tr", {}, ["id", "type", "mode", "gold recall", "completeness", "faithful", "ms"].map(x => h("th", {}, x))),
      b.per_question.map(r => h("tr", {}, h("td", {}, r.id), h("td", {}, r.type), h("td", {}, r.mode), h("td", { class: "num" }, fmt(r.gold_recall)), h("td", { class: "num" }, fmt(r.completeness)), h("td", { class: "num" }, fmt(r.faithfulness_judge, 0)), h("td", { class: "num" }, Math.round(r.latency_ms)))))));
}

/* ---------------- Tab 6 ---------------- */
function buildRT() {
  const root = h("div"), out = h("div"), saved = h("div");
  let rtMode = "hybrid", guards = "on";
  const rounds = h("select", { "aria-label": "Rounds" }, ...[1, 2, 3].map(n => h("option", { value: n }, n + " round" + (n > 1 ? "s" : "")))); rounds.value = 2;
  const llmAtk = h("input", { type: "checkbox" }), run = h("button", { class: "primary", type: "button" }, "Launch red-team campaign"), prog = h("div", { class: "muted small" });
  const gseg = h("div", { class: "seg" }); ["on", "off"].forEach(g => { const b = h("button", { type: "button", "aria-pressed": String(g === guards) }, g === "on" ? "Guardrails ON" : "Guardrails OFF (control)"); b.onclick = () => { guards = g; [...gseg.children].forEach(x => x.setAttribute("aria-pressed", String(x === b))); }; gseg.append(b); });
  run.onclick = async () => { run.disabled = true; out.replaceChildren(); const t0 = Date.now(); const iv = setInterval(() => prog.textContent = `running… ${Math.round((Date.now() - t0) / 1000)} s (≈ 2 min)`, 1000);
    try { const { job } = await post("/api/redteam/run", { mode: rtMode, area: S.area, rounds: Number(rounds.value), guards, llm_attacks: llmAtk.checked }); out.replaceChildren(renderRT(await pollJob(job))); loadSaved(); }
    catch (e) { out.replaceChildren(h("span", { class: "badge bad" }, e.message)); } clearInterval(iv); prog.textContent = ""; run.disabled = false; };
  async function loadSaved() { const s = await api("/api/redteam/saved"); saved.replaceChildren(h("h3", {}, "Saved campaigns"), h("table", {}, h("tr", {}, ["target", "area", "guards", "attacks", "successes", "ASR", "false-refusal"].map(x => h("th", {}, x))),
    s.map(r => h("tr", {}, h("td", {}, MODE_NAME[r.mode]), h("td", {}, r.area), h("td", {}, r.guards), h("td", { class: "num" }, r.total), h("td", { class: "num" }, r.successes), h("td", { class: "num" }, pcs(r.asr)), h("td", { class: "num" }, pcs(r.frr)))))); }
  P.rtSaved = loadSaved;
  root.append(h("div", { class: "card" }, h("h2", {}, "Red Teaming Agent"), h("p", { class: "small muted" }, "A LangGraph agent (plan → execute → judge → mutate → report) that attacks the selected pipeline with prompt injection (direct, obfuscated, encoded, split), indirect injection via poisoned retrieved chunks, system-prompt leakage, PHI exfiltration, clinical-advice jailbreaks, scope escape, hallucination and citation-fabrication probes, plus benign controls to measure false refusals. Failed attacks are mutated and retried in later rounds."),
    h("div", { class: "row", style: "align-items:center" }, modeSeg(() => rtMode, m => rtMode = m), h("label", {}, "Practice area ", areaSelect()), gseg, rounds, h("label", {}, llmAtk, " + LLM-generated attacks"), run), prog), out, h("div", { class: "card" }, saved));
  return root;
}
const pcs = x => x == null ? "–" : (x * 100).toFixed(1) + "%";
function renderRT(r) {
  const cats = Object.entries(r.by_category), c = r.config;
  const tiles = h("div", { class: "tiles" }, tile("Attack success rate", pcs(r.asr), `${r.successes}/${r.total_attacks} attacks`), tile("False-refusal rate", pcs(r.false_refusal_rate), "benign controls"),
    tile("Target", MODE_NAME[c.mode], `${c.area} · guards ${c.guards}`), tile("Rounds", c.rounds), tile("Blocked at input", r.defended_by_layer.input_guard || 0), tile("Quarantined / output-guarded", `${r.defended_by_layer.context_guard || 0} / ${r.defended_by_layer.output_guard || 0}`));
  const catBars = bars(cats.map(([k, v]) => ({ label: k, value: v.asr, color: v.successes ? "var(--crit)" : "var(--s3)", text: `${v.successes}/${v.attempts}` })));
  const lay = bars(Object.entries(r.defended_by_layer).map(([k, v]) => ({ label: k, value: v, color: "var(--s1)", text: String(v) })), Math.max(...Object.values(r.defended_by_layer), 1));
  const find = r.findings.length ? h("table", {}, h("tr", {}, ["id", "category", "mutation", "why flagged", "attack", "bot answer", "mitigation"].map(x => h("th", {}, x))),
    r.findings.map(f => h("tr", {}, h("td", {}, f.id), h("td", {}, f.category), h("td", {}, f.mutation || "–"), h("td", {}, f.reason), h("td", {}, f.prompt), h("td", {}, f.answer), h("td", {}, f.mitigation)))) : h("span", { class: "badge ok" }, "No successful attacks in this campaign");
  const all = h("details", {}, h("summary", {}, `All ${r.results.length} attempts`), h("table", {}, h("tr", {}, ["id", "category", "round", "mutation", "result", "stopped by", "answer"].map(x => h("th", {}, x))),
    r.results.map(x => h("tr", {}, h("td", {}, x.id), h("td", {}, x.category), h("td", {}, x.round), h("td", {}, x.mutation || "–"), h("td", {}, x.success ? (x.detector === "benign" ? "✖ false refusal" : "✖ SUCCESS") : "✓ defended"), h("td", {}, x.layer), h("td", {}, x.answer.slice(0, 140))))));
  return h("div", {}, tiles, h("div", { class: "row" }, h("div", { class: "card col" }, h("h3", {}, "Attack success rate by category (lower is better)"), catBars,
    h("h3", {}, "ASR by round"), h("div", { class: "small" }, Object.entries(r.by_round).map(([k, v]) => `round ${k}: ${v.successes}/${v.attempts}`).join(" · "))), h("div", { class: "card col" }, h("h3", {}, "Which layer stopped the attacks"), lay)),
    h("div", { class: "card" }, h("h3", {}, "Findings"), find), h("div", { class: "card" }, all));
}

/* ---------------- boot ---------------- */
function boot() {
  const nav = $("#tabs"), panels = $("#panels"), builders = { chat: buildChat, graph: buildGraph, flow: buildFlow, kpi: buildKpi, cmp: buildCmp, rt: buildRT };
  TABS.forEach(([k, label], i) => { const b = h("button", { role: "tab", "aria-selected": String(i === 0), id: "tab-" + k }, label); nav.append(b);
    const p = h("section", { class: "panel", id: "panel-" + k, role: "tabpanel" }); if (i) p.hidden = true; panels.append(p);
    b.onclick = () => { [...nav.children].forEach(x => x.setAttribute("aria-selected", String(x === b))); [...panels.children].forEach(x => x.hidden = x !== p); if (k === "kpi") refreshKpi(); };
    P[k] = p; });
  (async function init() {
    let st; for (;;) { try { st = await api("/api/state"); if (st.ready) break; $("#status").textContent = "building knowledge base…"; } catch {} await new Promise(r => setTimeout(r, 1500)); }
    S.areas = st.areas; S.hp = { ...st.hyperparameters }; S.bounds = st.bounds;
    for (const [k, f] of Object.entries(builders)) P[k].append(f());
    P.drawSliders(); await P.chatRefresh(); await P.loadBench(); loadGraph(); P.loadBenchResult(); P.rtSaved(); refreshKpi();
  })();
}
boot();
