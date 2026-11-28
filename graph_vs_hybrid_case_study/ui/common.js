"use strict";
const $ = (s, r = document) => r.querySelector(s);
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v; else if (k.startsWith("on")) e[k] = v; else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  return e;
}
async function api(url, opt) {
  const r = await fetch(url, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || r.statusText);
  return data;
}
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });
async function pollJob(id, onProgress) {
  for (;;) {
    const j = await api("/api/jobs/" + id);
    if (onProgress) onProgress(j);
    if (j.status === "done") return j.result;
    if (j.status === "error") throw new Error(j.error);
    await new Promise(r => setTimeout(r, 1200));
  }
}
const fmt = (v, d = 2) => v == null ? "–" : Number(v).toFixed(d);
const ms = v => v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : Math.round(v) + " ms";
const MODE_COLOR = { hybrid: "var(--s1)", graph: "var(--s2)" };
const MODE_NAME = { hybrid: "Hybrid RAG", graph: "Graph RAG" };
const tipEl = () => $("#tip");
function showTip(e, t) { const x = tipEl(); x.textContent = t; x.style.display = "block"; x.style.left = e.clientX + 12 + "px"; x.style.top = e.clientY + 12 + "px"; }
function hideTip() { tipEl().style.display = "none"; }

/* shared app state */
const S = {
  mode: "hybrid", area: "clinical", hp: {}, bounds: {}, areas: {},
  disabledNodes: { hybrid: new Set(), graph: new Set() }, disabledEdges: { hybrid: new Set(), graph: new Set() },
  inactiveNodes: new Set(), inactiveEdges: new Set(), lastResult: {}, benchmark: [], onGraphResult: null,
};
function askBody(question, mode, extra = {}) {
  return { question, mode, area: S.area, hyperparameters: S.hp, disabled_nodes: [...S.disabledNodes[mode]], disabled_edges: [...S.disabledEdges[mode]],
    inactive_nodes: [...S.inactiveNodes], inactive_edges: [...S.inactiveEdges], ...extra };
}
function renderCites(text, node) {
  // safe mini-markdown: headings, bullets, **bold**, and [Source: ...] citation chips (DOM nodes only; never innerHTML)
  node.replaceChildren();
  const inline = (t, d) => {
    const re = /\*\*([^*]+)\*\*|\[(?:Source:\s*)?([^\]\[]{3,160})\]/g; let last = 0, m;
    while ((m = re.exec(t))) {
      d.append(t.slice(last, m.index));
      d.append(m[1] != null ? h("strong", {}, m[1]) : h("span", { class: "cite" }, m[2])); last = m.index + m[0].length;
    }
    d.append(t.slice(last));
  };
  for (const raw of String(text).split("\n")) {
    if (/^\s*-{3,}\s*$/.test(raw)) continue;
    const d = h("div"); let t = raw; const hm = t.match(/^#{1,6}\s+(.*)/);
    if (hm) { t = hm[1]; d.style.fontWeight = "600"; d.style.marginTop = "6px"; }
    else if (/^\s*[-*]\s+/.test(t)) { t = t.replace(/^\s*[-*]\s+/, "• "); d.style.paddingLeft = "10px"; }
    if (!t.trim()) d.style.height = "4px"; else inline(t, d);
    node.append(d);
  }
}
/* horizontal bar chart: rows=[{label,value,color,fmt}] */
function bars(rows, max = 1) {
  return h("div", {}, rows.map(r => {
    const b = h("div", { class: "bar" }); b.style.width = (Math.max(0, r.value || 0) / max * 100) + "%"; b.style.background = r.color;
    b.onmousemove = e => showTip(e, `${r.label}: ${r.text ?? fmt(r.value, 3)}`); b.onmouseleave = hideTip;
    return h("div", { class: "brow" }, h("span", {}, r.label), h("div", {}, b), h("span", { class: "num" }, r.text ?? fmt(r.value)));
  }));
}
function legend(items) { return h("div", { class: "legend" }, items.map(([n, c]) => h("span", {}, (() => { const i = h("i"); i.style.background = c; return i; })(), n))); }
function tile(l, v, extra) { return h("div", { class: "tile" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l), extra ? h("div", { class: "muted small" }, extra) : null); }
/* semicircle gauge: value 0..1 (higher=better unless invert) */
function gauge(label, value, text, sub) {
  const R = 60, C = Math.PI * R, v = Math.max(0, Math.min(1, value ?? 0));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.setAttribute("viewBox", "0 0 160 100"); svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${label}: ${text}`);
  const mk = (d, stroke, extra = {}) => { const p = document.createElementNS(svg.namespaceURI, "path"); p.setAttribute("d", d); p.setAttribute("fill", "none");
    p.setAttribute("stroke", stroke); p.setAttribute("stroke-width", "12"); p.setAttribute("stroke-linecap", "round"); for (const [k, x] of Object.entries(extra)) p.setAttribute(k, x); return p; };
  const d = "M20 80 A60 60 0 0 1 140 80";
  svg.append(mk(d, "var(--grid)"), mk(d, "var(--s1)", { "stroke-dasharray": `${C * v} ${C}` }));
  const t = document.createElementNS(svg.namespaceURI, "text"); t.setAttribute("x", "80"); t.setAttribute("y", "78"); t.setAttribute("text-anchor", "middle");
  t.setAttribute("font-size", "20"); t.setAttribute("font-weight", "600"); t.textContent = value == null ? "–" : text; svg.append(t);
  return h("div", { class: "card", style: "text-align:center" }, svg, h("div", {}, label), h("div", { class: "muted small" }, sub || ""));
}
