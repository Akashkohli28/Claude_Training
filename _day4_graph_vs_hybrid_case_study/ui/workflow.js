"use strict";
/* Interactive LangGraph DAG. Click a node = bypass/enable the stage; click an edge = cut/restore that data flow. */
class WorkflowView {
  constructor(svg, S, onChange) { this.svg = svg; this.S = S; this.onChange = onChange; this.def = null; this.trace = null; }
  async load(mode) { this.mode = mode; this.def = await api("/api/workflow/" + mode); this.draw(); }
  setTrace(trace) { this.trace = trace; this.draw(); }
  draw() {
    const d = this.def, NS = "http://www.w3.org/2000/svg", svg = this.svg, S = this.S, m = this.mode;
    const BW = 118, BH = 52, GX = 150, GY = 100, X0 = 14, Y0 = 20;
    svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${X0 * 2 + GX * 7 + BW} ${Y0 * 2 + GY * 2 + BH + 26}`);
    const el = (t, a = {}, txt) => { const e = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); if (txt != null) e.textContent = txt; return e; };
    const pos = {}; d.nodes.forEach(n => pos[n.id] = { x: X0 + n.x * GX, y: Y0 + n.y * GY });
    const defs = el("defs"); const mk = el("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
    mk.append(el("path", { d: "M0 0L10 5L0 10z", fill: "context-stroke" })); defs.append(mk); svg.append(defs);
    const tr = {}; (this.trace || []).forEach(t => tr[t.node] = t);
    for (const e of d.edges) {
      const a = pos[e.source], b = pos[e.target], off = S.disabledEdges[m].has(e.id);
      const x1 = a.x + BW, y1 = a.y + BH / 2, x2 = b.x, y2 = b.y + BH / 2, mx = (x1 + x2) / 2;
      const g = el("g", { class: "wfedge", tabindex: 0, role: "button", "aria-label": `Edge ${e.id} ${off ? "disabled" : "enabled"}` });
      g.append(el("path", { d: `M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`, fill: "none", stroke: "transparent", "stroke-width": 14 }));
      g.append(el("path", { d: `M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`, fill: "none", stroke: off ? "var(--crit)" : "var(--ink2)", "stroke-width": off ? 2 : 1.6, "stroke-dasharray": off ? "5 4" : "", "marker-end": "url(#arr)" }));
      if (off) g.append(el("text", { x: mx, y: (y1 + y2) / 2 - 4, "text-anchor": "middle", "font-size": 13 }, "✂ cut"));
      g.onclick = () => { toggle(S.disabledEdges[m], e.id); this.draw(); this.onChange && this.onChange(); };
      g.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") g.onclick(); };
      g.onmousemove = ev => showTip(ev, `${e.id} — click to ${off ? "restore" : "cut"} this data flow`); g.onmouseleave = hideTip;
      svg.append(g);
    }
    for (const n of d.nodes) {
      const p = pos[n.id], off = S.disabledNodes[m].has(n.id), t = tr[n.id];
      const st = off ? "bypassed" : t ? t.status : "";
      const fill = off || (t && t.status === "bypassed") ? "var(--grid)" : t && t.status === "ran" ? "var(--surface)" : "var(--surface)";
      const stroke = off ? "var(--crit)" : !t ? "var(--axis)" : t.status === "ran" ? "var(--s1)" : t.status.startsWith("skipped") ? "var(--muted)" : "var(--warn)";
      const g = el("g", { class: "wfnode", tabindex: 0, role: "button", "aria-label": `${n.label} ${off ? "bypassed" : "enabled"}` });
      g.append(el("rect", { x: p.x, y: p.y, width: BW, height: BH, rx: 8, fill, stroke, "stroke-width": 2.2, "stroke-dasharray": off ? "5 4" : "" }));
      const words = n.label.split(" "), half = Math.ceil(words.length / 2);
      g.append(el("text", { x: p.x + BW / 2, y: p.y + 20, "text-anchor": "middle", "font-size": 11.5, "font-weight": 600 }, words.slice(0, half).join(" ")));
      g.append(el("text", { x: p.x + BW / 2, y: p.y + 34, "text-anchor": "middle", "font-size": 11.5, "font-weight": 600 }, words.slice(half).join(" ")));
      const sub = off ? "⏭ BYPASSED" : t ? (t.status === "ran" ? "✓ " + ms(t.ms) : t.status === "bypassed" ? "⏭ bypassed" : "– skipped") : "";
      if (sub) g.append(el("text", { x: p.x + BW / 2, y: p.y + BH + 14, "text-anchor": "middle", "font-size": 11, fill: "var(--ink2)" }, sub));
      g.onclick = () => { toggle(S.disabledNodes[m], n.id); this.draw(); this.onChange && this.onChange(); };
      g.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") g.onclick(); };
      g.onmousemove = ev => showTip(ev, (t && t.detail ? t.detail + " — " : "") + `click to ${off ? "enable" : "bypass"}`); g.onmouseleave = hideTip;
      svg.append(g);
    }
  }
}
