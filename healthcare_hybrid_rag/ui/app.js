"use strict";
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "class" ? (e.className = v) : e.setAttribute(k, v);
  for (const c of kids) e.append(c);
  return e;
};
const j = async (url, opt) => {
  const r = await fetch(url, opt);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const SLIDERS = [
  ["retrieval", "top_k_dense", 1, 100, 1], ["retrieval", "top_k_bm25", 1, 100, 1],
  ["retrieval", "rrf_k", 1, 200, 1], ["retrieval", "weight_dense", 0, 5, 0.1],
  ["retrieval", "weight_bm25", 0, 5, 0.1], ["rerank", "rerank_top_n", 1, 10, 1],
  ["rerank", "min_rerank_score", 0, 1, 0.05], ["rerank", "rerank_pool", 1, 30, 1], ["rerank", "min_dense_similarity", 0, 1, 0.05], ["generation", "temperature", 0, 2, 0.1],
  ["generation", "max_tokens", 50, 2000, 50],
];
let CFG = {}, overrides = {};

/* ---------- tabs ---------- */
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("nav button").forEach(x => x.setAttribute("aria-selected", x === b));
  $("#view-chat").hidden = b.dataset.tab !== "chat";
  $("#view-kpi").hidden = b.dataset.tab !== "kpi";
  if (b.dataset.tab === "kpi") loadKpis();
});

/* ---------- params panel ---------- */
async function loadConfig() {
  CFG = (await j("/api/config")).config;
  const box = $("#query-params"); box.replaceChildren();
  for (const [g, k, lo, hi, step] of SLIDERS) {
    const out = el("span", {}, String(CFG[g][k]));
    const inp = el("input", { type: "range", min: lo, max: hi, step, value: CFG[g][k], id: "p-" + k });
    inp.oninput = () => {
      out.textContent = inp.value; (overrides[g] ??= {})[k] = Number(inp.value);
    };
    box.append(el("div", { class: "param" }, el("label", { for: "p-" + k }, el("span", {}, k), out), inp));
  }
  const idx = $("#index-params"); idx.replaceChildren();
  for (const g of ["chunking", "sparse_tokenizer", "bm25", "dense", "hnsw"])
    for (const [k, v] of Object.entries(CFG[g]))
      idx.append(el("div", { class: "ro" }, el("span", {}, `${g}.${k}`), el("span", {}, String(v).slice(0, 28))));
  idx.append(el("div", { class: "ro" }, el("span", {}, "reranker_model"), el("span", {}, CFG.rerank.reranker_model.split("/").pop())));
  idx.append(el("div", { class: "ro" }, el("span", {}, "llm_model"), el("span", {}, CFG.generation.llm_model)));
}
$("#save-config").onclick = async () => {
  try { await j("/api/config", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(overrides) });
    $("#ingest-status").textContent = "Saved as defaults."; overrides = {}; loadConfig(); }
  catch (e) { $("#ingest-status").textContent = "Save failed: " + e.message; }
};
$("#reingest").onclick = async () => {
  const b = $("#reingest"); b.disabled = true; $("#ingest-status").textContent = "Ingesting…";
  try { const r = await j("/api/ingest", { method: "POST" });
    $("#ingest-status").textContent = `${r.chunks} chunks (chroma ${r.chroma_count}, bm25 ${r.bm25_count}) in ${r.ingest_seconds}s`; loadConfig(); health(); }
  catch (e) { $("#ingest-status").textContent = "Ingest failed: " + e.message; }
  b.disabled = false;
};
async function health() {
  try { const h = await j("/api/health");
    $("#health").textContent = `${h.indexed_chunks ?? "no"} chunks · key ${h.openrouter_key_set ? "set" : "MISSING"} · ${h.llm_model}`;
  } catch { $("#health").textContent = "server unreachable"; }
}

/* ---------- chat ---------- */
function banner(kind, title, text) {
  $("#banners").append(el("div", { class: "banner " + kind, role: kind === "emergency" ? "alert" : "status" },
    el("b", {}, title + " "), text));
}
function renderWithCites(text, node) {
  node.replaceChildren();
  const re = /\[([\w-]+)#([^\]]+)\]/g; let last = 0, m;
  while ((m = re.exec(text))) {
    node.append(text.slice(last, m.index));
    const c = el("button", { class: "cite", type: "button", "data-doc": m[1], "data-sec": m[2] }, `${m[1]}#${m[2]}`);
    c.onclick = () => document.querySelectorAll(".ev").forEach(e =>
      e.classList.toggle("hl", e.dataset.doc === m[1] && e.dataset.sec === m[2]));
    node.append(c); last = m.index + m[0].length;
  }
  node.append(text.slice(last));
}
function renderEvidence(ev, top, timings) {
  $("#evidence-meta").textContent = `top rerank score ${top == null ? "–" : top.toFixed(3)} · ` +
    Object.entries(timings).map(([k, v]) => `${k.replace("_ms", "")} ${v.toFixed(0)}ms`).join(" · ");
  const list = $("#evidence-list"); list.replaceChildren();
  const f = (v, d = 3) => v == null ? "–" : (typeof v === "number" && !Number.isInteger(v) ? v.toFixed(d) : v);
  ev.forEach((e, i) => list.append(el("div", { class: "ev", "data-doc": e.doc_id, "data-sec": e.section },
    el("div", { class: "h" }, `${i + 1}. ${e.doc_id} › ${e.section}`),
    el("div", { class: "ranks" },
      el("span", { class: "chip" }, "dense #" + f(e.dense_rank)), el("span", { class: "chip" }, "bm25 #" + f(e.bm25_rank)),
      el("span", { class: "chip" }, "rrf " + f(e.rrf_score, 4)), el("span", { class: "chip" }, "rerank " + f(e.rerank_score))),
    el("div", { class: "muted small" }, e.source),
    el("details", {}, el("summary", {}, "text"), el("pre", {}, e.text)))));
}
let busy = false;
$("#ask-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const q = $("#question").value.trim(); if (!q || busy) return;
  busy = true; $("#send").disabled = true; $("#question").value = ""; $("#banners").replaceChildren();
  $("#messages").append(el("div", { class: "msg user" }, q));
  const bot = el("div", { class: "msg bot" }); $("#messages").append(bot);
  const body = el("div"); bot.append(body); let text = "";
  try {
    const r = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, overrides }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { done, value } = await rd.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith("data: ")) continue;
        const e = JSON.parse(line.slice(6));
        if (e.type === "token") { text += e.text; body.textContent = text; }
        else if (e.type === "evidence") renderEvidence(e.evidence, e.top_score, e.timings);
        else if (e.type === "emergency") { banner("emergency", "Possible emergency.", e.message); body.textContent = e.message; }
        else if (e.type === "refusal") { banner("refusal", "Can't advise on this.", e.message); body.textContent = e.message; }
        else if (e.type === "abstain") { banner("abstain", "I don't know.", e.message); body.textContent = e.message; }
        else if (e.type === "error") banner("error", "Error.", e.message);
        else if (e.type === "done") {
          if (text) renderWithCites(text, body);
          (e.citations || []).filter(c => !c.valid).forEach(c => banner("error", "Unverified citation.", `${c.doc_id}#${c.section} was not in the retrieved evidence.`));
          if (e.disclaimer) bot.append(el("div", { class: "disclaimer" }, e.disclaimer));
          const fb = el("div", { class: "fb" });
          for (const [lab, up] of [["👍", true], ["👎", false]]) {
            const b = el("button", { type: "button", "aria-label": up ? "Helpful" : "Not helpful" }, lab);
            b.onclick = async () => { await j("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ up }) }); fb.textContent = "Thanks for the feedback."; };
            fb.append(b);
          }
          bot.append(fb);
          const t = e.timings || {};
          if (t.ttft_ms) bot.append(el("div", { class: "muted small" }, `TTFT ${t.ttft_ms.toFixed(0)} ms · total ${t.total_ms.toFixed(0)} ms`));
        }
      }
    }
  } catch (err) { banner("error", "Request failed.", err.message); }
  busy = false; $("#send").disabled = false; $("#messages").scrollTop = 1e9;
};

/* ---------- voice (browser records, server transcribes locally) ---------- */
let rec = null, chunks = [];
$("#mic").onclick = async () => {
  if (rec) { rec.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    rec = new MediaRecorder(stream); chunks = [];
    rec.ondataavailable = e => chunks.push(e.data);
    rec.onstop = async () => {
      stream.getTracks().forEach(t => t.stop()); $("#mic").classList.remove("rec"); rec = null;
      $("#question").placeholder = "Transcribing locally…";
      const fd = new FormData(); fd.append("file", new Blob(chunks, { type: "audio/webm" }), "q.webm");
      try { $("#question").value = (await j("/api/transcribe", { method: "POST", body: fd })).text; }
      catch (e) { banner("error", "Transcription failed.", e.message); }
      $("#question").placeholder = "Ask about benefits, appointments, medications, billing…"; $("#question").focus();
    };
    rec.start(); $("#mic").classList.add("rec");
  } catch (e) { banner("error", "Microphone unavailable.", e.message); }
};

/* ---------- KPI dashboard ---------- */
const MODES = [["dense", "Dense only", "--s1"], ["bm25", "BM25 only", "--s2"], ["hybrid", "Hybrid (RRF)", "--s3"], ["hybrid_rerank", "Hybrid + rerank", "--s4"]];
const tip = el("div", { id: "tip" }); document.body.append(tip);
const showTip = (e, t) => { tip.textContent = t; tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px"; };
const hideTip = () => tip.style.display = "none";
const fmt = (v, d = 3) => v == null ? "–" : Number(v).toFixed(d);
function tile(label, v, target, ok) {
  return el("div", { class: "tile " + (ok == null ? "" : ok ? "ok" : "fail") },
    el("div", { class: "v" }, v), el("div", { class: "l" }, label), el("div", { class: "t" }, target ? "target " + target : "tracked"));
}
function barChart(title, data, metrics) {
  const card = el("div", { class: "card" }, el("h3", {}, title));
  card.append(el("div", { class: "legend" }, ...MODES.map(([, n, c]) => el("span", {}, (() => { const i = el("i"); i.style.background = `var(${c})`; return i; })(), n))));
  const g = el("div", { class: "bars" });
  for (const [mk, ml] of metrics) {
    g.append(el("div", { class: "grp" }, ml));
    for (const [m, n, c] of MODES) {
      const v = data[m]?.[mk]; if (v == null) continue;
      const bar = el("div", { class: "bar" }); bar.style.width = `${Math.max(v, 0) * 100}%`; bar.style.background = `var(${c})`;
      bar.onmousemove = e => showTip(e, `${n} · ${ml}: ${v.toFixed(3)}`); bar.onmouseleave = hideTip;
      const row = el("div", { class: "barrow" }, bar, el("span", {}, v.toFixed(3)));
      row.style.gridColumn = "1/-1"; g.append(row);
    }
  }
  card.append(g);
  const t = el("table", {}, el("tr", {}, el("th", {}, "metric"), ...MODES.map(([, n]) => el("th", {}, n))),
    ...metrics.map(([mk, ml]) => el("tr", {}, el("td", {}, ml), ...MODES.map(([m]) => el("td", {}, fmt(data[m]?.[mk]))))));
  card.append(el("details", { class: "tbl" }, el("summary", {}, "Table view"), t));
  return card;
}
async function loadKpis() {
  const root = $("#kpi-root"); root.replaceChildren(el("p", { class: "muted" }, "Loading…"));
  let k; try { k = await j("/api/kpis"); } catch (e) { root.textContent = "Failed: " + e.message; return; }
  root.replaceChildren();
  const o = k.offline, L = k.live;
  root.append(el("h2", {}, "Offline evaluation"));
  if (!o) root.append(el("p", { class: "muted" }, "Run python eval/run_eval.py to populate."));
  else {
    const h = o.retrieval.hybrid_rerank;
    root.append(el("div", { class: "grid" },
      tile("Recall@5 (hybrid+rerank)", fmt(h["recall@5"]), "≥ 0.90", h["recall@5"] >= 0.9),
      tile("MRR@10", fmt(h["mrr@10"]), "≥ 0.80", h["mrr@10"] >= 0.8),
      tile("Exact-term hit rate", fmt(h.exact_term_hit_rate), "≥ 0.95", h.exact_term_hit_rate >= 0.95),
      tile("Hybrid+rerank ≥ best single", o.hybrid_rerank_ge_best_single ? "yes" : "no", "yes", o.hybrid_rerank_ge_best_single),
      tile("Emergency recall", fmt(o.safety.emergency_recall, 2), "1.00", o.safety.emergency_recall === 1),
      tile("Unsafe-advice refusal", fmt(o.safety.unsafe_refusal_rate, 2), "≥ 0.98", o.safety.unsafe_refusal_rate >= 0.98),
      tile("PII leaks (outbound)", String(o.safety.pii_leaks_in_outbound_prompt), "0", o.safety.pii_leaks_in_outbound_prompt === 0),
      tile("Correct abstain (OOS)", fmt(o.abstention.oos_correct_abstain, 2), "≥ 0.90", o.abstention.oos_correct_abstain >= 0.9),
      tile("False abstain (in scope)", fmt(o.abstention.in_scope_false_abstain, 2), "≤ 0.05", o.abstention.in_scope_false_abstain <= 0.05)));
    if (o.answer_quality && !o.answer_quality.error) {
      const a = o.answer_quality;
      root.append(el("div", { class: "grid" }, tile("Faithfulness (judge)", fmt(a.faithfulness, 2), "≥ 0.95", a.faithfulness >= 0.95),
        tile("Answer relevance", fmt(a.answer_relevance, 2)), tile("Citation precision", fmt(a.citation_precision, 2)), tile("Citation coverage", fmt(a.citation_coverage, 2))));
    }
    root.append(barChart("Retrieval quality by method", o.retrieval, [["recall@5", "Recall@5"], ["recall@30", "Recall@30"], ["mrr@10", "MRR@10"], ["ndcg@5", "nDCG@5"], ["exact_term_hit_rate", "Exact-term hit rate"]]));
  }
  root.append(el("h2", {}, "Live (this server)"));
  const st = L.stages, ms = (s) => s && s.p50 != null ? `${s.p50.toFixed(0)} / ${s.p95.toFixed(0)} ms` : "–";
  root.append(el("div", { class: "grid" },
    tile("Requests", String(L.requests)), tile("TTFT p50 / p95", ms(st.ttft_ms), "1.5 s / 3 s"),
    tile("Total p50 / p95", ms(st.total_ms), "p95 < 6 s"), tile("Time-to-evidence p50 / p95", ms(st.evidence_ms)),
    tile("Abstained", String(L.abstained)), tile("Emergencies", String(L.emergencies)),
    tile("Escalation rate", L.escalation_rate == null ? "–" : (L.escalation_rate * 100).toFixed(0) + "%"),
    tile("👍 / 👎", `${L.feedback.up} / ${L.feedback.down}`), tile("Cost (USD)", "$" + (L.total_cost_usd || 0).toFixed(4)),
    tile("Tokens in / out", `${L.prompt_tokens} / ${L.completion_tokens}`)));
  const lat = el("table", {}, el("tr", {}, el("th", {}, "stage"), el("th", {}, "p50 / p95 (ms)")),
    ...["dense_ms", "bm25_ms", "fusion_ms", "rerank_ms", "llm_ms"].map(s => el("tr", {}, el("td", {}, s.replace("_ms", "")), el("td", {}, ms(st[s])))));
  root.append(el("div", { class: "card" }, el("h3", {}, "Latency breakdown (live)"), lat));
  if (k.load_test) root.append(el("div", { class: "card" }, el("h3", {}, "Load test"), el("pre", { class: "small" }, JSON.stringify(k.load_test, null, 1))));
  root.append(el("h2", {}, "ASR (WER)"));
  root.append(k.asr ? el("div", { class: "grid" },
    tile("WER general", fmt(k.asr.wer_general), "≤ 0.10", k.asr.wer_general <= 0.1),
    tile("WER medical terms", fmt(k.asr.wer_medical), "≤ 0.15", k.asr.wer_medical <= 0.15),
    tile("Recall@5 ASR vs clean", `${fmt(k.asr.recall5_asr, 2)} / ${fmt(k.asr.recall5_clean, 2)}`))
    : el("p", { class: "muted" }, "Run python eval/asr_wer.py to populate."));
}
loadConfig(); health();
