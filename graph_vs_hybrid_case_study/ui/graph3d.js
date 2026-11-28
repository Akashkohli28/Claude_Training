"use strict";
/* 3D spherical knowledge-graph explorer (own canvas projection; no libraries, works offline).
   Click a node / edge to deselect (grey) or reselect it; deselected elements are excluded from graph retrieval. */
const TYPE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#008300", "#e34948", "#898781"];
class Graph3D {
  constructor(canvas, state, onChange) {
    this.cv = canvas; this.ctx = canvas.getContext("2d"); this.S = state; this.onChange = onChange;
    this.nodes = []; this.edges = []; this.byId = {}; this.yaw = 0.6; this.pitch = 0.35; this.zoom = 1; this.auto = true; this.showWeak = false;
    this.hiddenTypes = new Set(); this.highlight = null; this.query = ""; this.hover = null; this.drag = null; this.types = [];
    canvas.addEventListener("pointerdown", e => { this.drag = { x: e.clientX, y: e.clientY, moved: 0 }; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => this.move(e));
    canvas.addEventListener("pointerup", e => { const d = this.drag; this.drag = null; if (d && d.moved < 4) this.click(e); });
    canvas.addEventListener("pointerleave", () => { this.hover = null; hideTip(); });
    canvas.addEventListener("wheel", e => { e.preventDefault(); this.zoom = Math.max(0.5, Math.min(2.5, this.zoom * (e.deltaY < 0 ? 1.08 : 0.92))); }, { passive: false });
    this.loop = this.loop.bind(this); requestAnimationFrame(this.loop);
  }
  load(data) {
    this.types = [...new Set(data.nodes.map(n => n.type))].sort();
    const order = [...data.nodes].sort((a, b) => a.type.localeCompare(b.type) || b.degree - a.degree);
    const N = order.length; this.byId = {};
    this.nodes = order.map((n, i) => {                     // Fibonacci sphere; same-type nodes sit in adjacent bands
      const y = 1 - 2 * (i + 0.5) / N, r = Math.sqrt(1 - y * y), th = i * Math.PI * (3 - Math.sqrt(5));
      const o = { ...n, x: Math.cos(th) * r, y, z: Math.sin(th) * r, color: TYPE_COLORS[this.types.indexOf(n.type) % TYPE_COLORS.length] };
      this.byId[n.id] = o; return o;
    });
    this.edges = data.edges.filter(e => this.byId[e.source] && this.byId[e.target]);
  }
  nodeActive(n) { return !this.S.inactiveNodes.has(n.id) && !this.hiddenTypes.has(n.type); }
  edgeActive(e) { return !this.S.inactiveEdges.has(e.id) && this.nodeActive(this.byId[e.source]) && this.nodeActive(this.byId[e.target]); }
  rot(p) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const x = p.x * cy + p.z * sy, z0 = -p.x * sy + p.z * cy, y = p.y * cp - z0 * sp, z = p.y * sp + z0 * cp;
    return { x, y, z };
  }
  project() {
    const W = this.cv.width, H = this.cv.height, R = Math.min(W, H) * 0.42 * this.zoom;
    for (const n of this.nodes) {
      const r = this.rot(n); const k = 1 / (1 - r.z * 0.28);
      n.sx = W / 2 + r.x * R * k; n.sy = H / 2 + r.y * R * k; n.sz = r.z; n.k = k;
    }
  }
  resize() { const w = this.cv.clientWidth, hh = Math.max(460, Math.round(w * 0.55)); if (this.cv.width !== w * devicePixelRatio) { this.cv.width = w * devicePixelRatio; this.cv.height = hh * devicePixelRatio; this.cv.style.height = hh + "px"; } }
  loop() {
    if (this.cv.offsetParent) {
      this.resize(); if (this.auto && !this.drag) this.yaw += 0.003; this.project(); this.draw();
    }
    requestAnimationFrame(this.loop);
  }
  draw() {
    const c = this.ctx, dpr = devicePixelRatio, css = getComputedStyle(document.body);
    c.clearRect(0, 0, this.cv.width, this.cv.height);
    const hl = this.highlight, hn = hl ? new Set(hl.nodes) : null, he = hl ? new Set(hl.edges) : null, seeds = hl ? new Set(hl.seeds) : null;
    // faint sphere outline
    c.strokeStyle = css.getPropertyValue("--grid"); c.lineWidth = dpr; c.beginPath();
    c.arc(this.cv.width / 2, this.cv.height / 2, Math.min(this.cv.width, this.cv.height) * 0.42 * this.zoom, 0, 7); c.stroke();
    const q = this.query.toLowerCase();
    for (const e of this.edges) {
      if (e.weak && !this.showWeak) continue;
      const a = this.byId[e.source], b = this.byId[e.target], act = this.edgeActive(e), on = he && he.has(e.id);
      const depth = (a.sz + b.sz) / 2; c.globalAlpha = act ? (on ? 0.95 : 0.12 + 0.28 * (depth + 1) / 2) : 0.06;
      c.strokeStyle = !act ? css.getPropertyValue("--muted") : on ? css.getPropertyValue("--s2") : css.getPropertyValue("--ink2");
      c.lineWidth = (on ? 2.2 : 1) * dpr; c.setLineDash(e.weak || !act ? [3 * dpr, 4 * dpr] : []);
      c.beginPath(); c.moveTo(a.sx, a.sy); c.lineTo(b.sx, b.sy); c.stroke();
    }
    c.setLineDash([]); c.globalAlpha = 1;
    const order = [...this.nodes].sort((a, b) => a.sz - b.sz);
    for (const n of order) {
      const act = this.nodeActive(n), r = (3 + Math.min(n.degree, 20) * 0.35) * n.k * dpr, isHl = hn && hn.has(n.id), match = q && n.label.toLowerCase().includes(q);
      c.globalAlpha = act ? (hl && !isHl ? 0.35 : 0.5 + 0.5 * (n.sz + 1) / 2) : 0.18;
      c.fillStyle = act ? n.color : css.getPropertyValue("--muted");
      c.beginPath(); c.arc(n.sx, n.sy, r * (isHl ? 1.3 : 1), 0, 7); c.fill();
      if (seeds && seeds.has(n.id) || match || this.hover === n) { c.globalAlpha = 1; c.lineWidth = 2.5 * dpr; c.strokeStyle = css.getPropertyValue("--ink"); c.stroke(); }
      if (!act) { c.globalAlpha = 0.9; c.strokeStyle = css.getPropertyValue("--crit"); c.lineWidth = dpr; c.beginPath(); c.moveTo(n.sx - r, n.sy - r); c.lineTo(n.sx + r, n.sy + r); c.stroke(); }
      if ((this.hover === n || match || (seeds && seeds.has(n.id)) || (n.sz > 0.55 && n.degree > 14)) ) {
        c.globalAlpha = 1; c.fillStyle = css.getPropertyValue("--ink"); c.font = `${11 * dpr}px system-ui`; c.fillText(n.label, n.sx + r + 3 * dpr, n.sy + 3 * dpr);
      }
    }
    c.globalAlpha = 1;
  }
  pos(e) { const r = this.cv.getBoundingClientRect(); return { x: (e.clientX - r.left) * devicePixelRatio, y: (e.clientY - r.top) * devicePixelRatio }; }
  pickNode(p) {
    let best = null, bd = 1e9;
    for (const n of this.nodes) { if (n.sz < -0.2) continue; const d = Math.hypot(n.sx - p.x, n.sy - p.y), r = (6 + n.degree * 0.35) * n.k * devicePixelRatio; if (d < r && d < bd) { best = n; bd = d; } }
    return best;
  }
  pickEdge(p) {
    let best = null, bd = 7 * devicePixelRatio;
    for (const e of this.edges) {
      if (e.weak && !this.showWeak) continue;
      const a = this.byId[e.source], b = this.byId[e.target]; if (a.sz < -0.3 && b.sz < -0.3) continue;
      const dx = b.sx - a.sx, dy = b.sy - a.sy, L = dx * dx + dy * dy || 1; let t = ((p.x - a.sx) * dx + (p.y - a.sy) * dy) / L; t = Math.max(0, Math.min(1, t));
      const d = Math.hypot(a.sx + t * dx - p.x, a.sy + t * dy - p.y); if (d < bd) { best = e; bd = d; }
    }
    return best;
  }
  move(e) {
    if (this.drag) {
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y; this.drag.moved += Math.abs(dx) + Math.abs(dy);
      this.yaw += dx * 0.006; this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + dy * 0.006)); this.drag.x = e.clientX; this.drag.y = e.clientY; return;
    }
    const p = this.pos(e), n = this.pickNode(p); this.hover = n;
    if (n) showTip(e, `${n.label} · ${n.type} · ${n.degree} links · ${this.nodeActive(n) ? "active" : "deselected"} (click to toggle)`);
    else { const ed = this.pickEdge(p); if (ed) showTip(e, `${this.byId[ed.source].label} —[${ed.relation}]→ ${this.byId[ed.target].label} · ${this.edgeActive(ed) ? "active" : "deselected"} (click to toggle)`); else hideTip(); }
  }
  click(e) {
    const p = this.pos(e), n = this.pickNode(p);
    if (n) { toggle(this.S.inactiveNodes, n.id); } else { const ed = this.pickEdge(p); if (ed) toggle(this.S.inactiveEdges, ed.id); else return; }
    this.onChange && this.onChange();
  }
  stats() {
    const an = this.nodes.filter(n => this.nodeActive(n)).length, ae = this.edges.filter(e => this.edgeActive(e)).length;
    return { activeNodes: an, nodes: this.nodes.length, activeEdges: ae, edges: this.edges.length };
  }
  setAll(active) {
    if (active) { this.S.inactiveNodes.clear(); this.S.inactiveEdges.clear(); this.hiddenTypes.clear(); }
    else { this.nodes.forEach(n => this.S.inactiveNodes.add(n.id)); this.edges.forEach(e => this.S.inactiveEdges.add(e.id)); }
    this.onChange && this.onChange();
  }
  isolate(id) {     // keep only a node and its 1-hop neighbourhood
    const keep = new Set([id]); this.edges.forEach(e => { if (e.source === id) keep.add(e.target); if (e.target === id) keep.add(e.source); });
    this.S.inactiveNodes.clear(); this.S.inactiveEdges.clear();
    this.nodes.forEach(n => { if (!keep.has(n.id)) this.S.inactiveNodes.add(n.id); });
    this.onChange && this.onChange();
  }
}
function toggle(set, id) { set.has(id) ? set.delete(id) : set.add(id); }
