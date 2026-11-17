// SVG charts of the dashboard: line / area with a crosshair, stacked columns, sparkline, table view.
// No library. Rules followed: one y axis per chart, solid hairline grid, 2 px lines, an area is a wash,
// touching fills are separated by a 2 px gap, text is never drawn in a series colour, every chart has a
// tooltip and a table twin, and a chart with two or more series has a legend.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const SURFACE = "#0e1526";

  function el(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const key in attrs || {}) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  }
  function html(tag, className, text, parent) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  // ---- tooltip ------------------------------------------------------------ //
  const tipNode = () => document.getElementById("tooltip");
  function showTip(x, y, title, rows, note) {
    const tip = tipNode();
    tip.replaceChildren();
    if (title) html("div", "tt-title", title, tip);
    for (const r of rows) {
      const row = html("div", "tt-row", null, tip);
      if (r.color) {
        const key = html("span", r.box ? "key-box" : "key-line", null, row);
        if (r.box) key.style.background = r.color; else key.style.borderTopColor = r.color;
      }
      html("b", null, r.value, row);
      html("span", "name", r.name, row);
    }
    if (note) html("div", "tt-note", note, tip);
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = x + 14, top = y + 14;
    if (left + w > window.innerWidth - 8) left = x - w - 14;
    if (top + h > window.innerHeight - 8) top = y - h - 14;
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  }
  function hideTip() { tipNode().hidden = true; }

  // ---- scales -------------------------------------------------------------- //
  function niceStep(span, count) {
    const raw = span / Math.max(1, count);
    const pow = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / pow;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * pow;
  }
  function ticks(min, max, count) {
    if (!(max > min)) return [min];
    const step = niceStep(max - min, count);
    const out = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-9; v += step) out.push(Math.round(v / step) * step + 0);   // + 0 turns -0 into 0
    return out;
  }

  // Each chart container keeps one set of pointer listeners; a re-render only swaps what they call, so a
  // tooltip stays under a resting pointer while the numbers behind it are refreshed.
  function prepare(container) {
    if (!container._wired) {
      container._wired = true;
      container.addEventListener("pointermove", (e) => { container._pointer = e; if (container._hover) container._hover(e); });
      container.addEventListener("pointerleave", () => { container._pointer = null; if (container._leave) container._leave(); hideTip(); });
    }
    container.replaceChildren();
    container._hover = null;
    container._leave = null;
    container.style.display = "flex";
    container.style.flexDirection = "column";
  }
  function legend(container, items) {
    if (!items.length) return;
    const box = html("div", "legend", null, container);
    for (const it of items) {
      const span = html("span", null, null, box);
      const key = html("i", it.kind === "band" ? "key-band" : it.kind === "box" ? "key-box" : "key-line", null, span);
      if (it.kind === "box") key.style.background = it.color;
      else if (it.kind !== "band") key.style.borderTopColor = it.color;
      span.appendChild(document.createTextNode(it.name));
    }
  }
  function plotArea(container, emptyText) {
    const wrap = html("div", null, null, container);
    wrap.style.flex = "1";
    wrap.style.minHeight = "0";
    wrap.style.position = "relative";
    if (emptyText) { html("div", "empty", emptyText, wrap); return null; }
    const w = Math.max(160, wrap.clientWidth), h = Math.max(80, wrap.clientHeight);
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img" }, wrap);
    return { wrap, svg, w, h };
  }

  // ---- line / area ---------------------------------------------------------- //
  // cfg: { x: number[], series: [{name, values, color, area, width}], yMin, yMax, yFormat, xFormat, xTitle,
  //        bands: [[from, to]], bandName, hline: {value, label}, empty, label, points }
  function line(container, cfg) {
    prepare(container);
    const n = cfg.x ? cfg.x.length : 0;
    const items = [];
    if (cfg.series.length > 1) for (const s of cfg.series) items.push({ name: s.name, color: s.color });
    if (cfg.bands && cfg.bandName && n) items.push({ name: cfg.bandName, kind: "band" });
    if (n) legend(container, items);
    const area = plotArea(container, n ? null : cfg.empty || "No data yet");
    if (!area) return;
    const { svg, w, h } = area;
    const m = { l: 40, r: 14, t: 8, b: 24 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const all = cfg.series.flatMap((s) => s.values).filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
    let y0 = cfg.yMin !== undefined ? cfg.yMin : Math.min(0, ...all);
    let y1 = cfg.yMax !== undefined ? cfg.yMax : (all.length ? Math.max(...all) : 1);
    if (!(y1 > y0)) y1 = y0 + 1;
    const yt = ticks(y0, y1, 4);
    if (cfg.yMax === undefined) y1 = Math.max(y1, yt[yt.length - 1] + (yt.length > 1 ? 0 : 1));
    const x0 = cfg.x[0], x1 = n > 1 ? cfg.x[n - 1] : cfg.x[0] + 1;
    const sx = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * pw;
    const sy = (v) => m.t + ph - ((v - y0) / (y1 - y0)) * ph;
    const yf = cfg.yFormat || ((v) => String(Math.round(v * 100) / 100));
    const xf = cfg.xFormat || ((v) => String(v));

    for (const [a, b] of cfg.bands || []) {
      el("rect", { x: sx(a), y: m.t, width: Math.max(2, sx(b) - sx(a)), height: ph, fill: "rgba(208,59,59,0.16)" }, svg);
    }
    for (const t of yt) {
      el("line", { x1: m.l, x2: w - m.r, y1: sy(t), y2: sy(t), stroke: t === y0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
      el("text", { x: m.l - 8, y: sy(t) + 3.5, "text-anchor": "end", class: "axis-text" }, svg).textContent = yf(t);
    }
    const xt = cfg.points ? cfg.x : ticks(x0, x1, Math.max(2, Math.floor(pw / 90)));
    const every = Math.max(1, Math.ceil(xt.length / Math.max(2, Math.floor(pw / 56))));
    xt.forEach((t, i) => {
      if (i % every) return;
      el("text", { x: sx(t), y: h - 6, "text-anchor": "middle", class: "axis-text" }, svg).textContent = xf(t, i);
    });
    if (cfg.hline) {
      el("line", { x1: m.l, x2: w - m.r, y1: sy(cfg.hline.value), y2: sy(cfg.hline.value), stroke: "#8793ad", "stroke-width": 1 }, svg);
    }

    const uid = `g${Math.random().toString(36).slice(2, 8)}`;
    cfg.series.forEach((s, si) => {
      const segs = [];
      let cur = [];
      s.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(v)) { if (cur.length) segs.push(cur); cur = []; } else cur.push([sx(cfg.x[i]), sy(v)]);
      });
      if (cur.length) segs.push(cur);
      if (s.area) {
        const grad = el("linearGradient", { id: `${uid}${si}`, x1: 0, x2: 0, y1: 0, y2: 1 }, svg);
        el("stop", { offset: "0", "stop-color": s.color, "stop-opacity": 0.26 }, grad);
        el("stop", { offset: "1", "stop-color": s.color, "stop-opacity": 0.02 }, grad);
        for (const seg of segs) {
          const d = `M${seg[0][0]},${sy(y0)} ` + seg.map((p) => `L${p[0]},${p[1]}`).join(" ") + ` L${seg[seg.length - 1][0]},${sy(y0)} Z`;
          el("path", { d, fill: `url(#${uid}${si})` }, svg);
        }
      }
      for (const seg of segs) {
        el("path", { d: "M" + seg.map((p) => `${p[0]},${p[1]}`).join(" L"), fill: "none", stroke: s.color, "stroke-width": s.width || 2,
                     "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        if (cfg.points) for (const p of seg) el("circle", { cx: p[0], cy: p[1], r: 4, fill: s.color, stroke: SURFACE, "stroke-width": 2 }, svg);
      }
      const last = segs.length ? segs[segs.length - 1] : null;
      if (last && !cfg.points) el("circle", { cx: last[last.length - 1][0], cy: last[last.length - 1][1], r: 4, fill: s.color, stroke: SURFACE, "stroke-width": 2 }, svg);
    });

    if (cfg.hline) {          // drawn last, on a halo of the surface colour, so the lines cannot hide it
      el("text", { x: m.l + 6, y: sy(cfg.hline.value) - 6, class: "axis-text hline-label" }, svg).textContent = cfg.hline.label;
    }
    const cross = el("line", { y1: m.t, y2: m.t + ph, stroke: "#8793ad", "stroke-width": 1, visibility: "hidden" }, svg);
    const dots = cfg.series.map((s) => el("circle", { r: 4.5, fill: s.color, stroke: SURFACE, "stroke-width": 2, visibility: "hidden" }, svg));
    container._hover = (e) => {
      const box = svg.getBoundingClientRect();
      const px = ((e.clientX - box.left) / box.width) * w;
      if (px < m.l - 6 || px > w - m.r + 6 || e.clientY < box.top || e.clientY > box.bottom) { container._leave(); hideTip(); return; }
      let best = 0, bestD = Infinity;
      for (let i = 0; i < n; i++) { const d = Math.abs(sx(cfg.x[i]) - px); if (d < bestD) { bestD = d; best = i; } }
      cross.setAttribute("x1", sx(cfg.x[best])); cross.setAttribute("x2", sx(cfg.x[best])); cross.setAttribute("visibility", "visible");
      const rows = [];
      cfg.series.forEach((s, si) => {
        const v = s.values[best];
        const ok = v !== null && v !== undefined && !Number.isNaN(v);
        dots[si].setAttribute("visibility", ok ? "visible" : "hidden");
        if (ok) { dots[si].setAttribute("cx", sx(cfg.x[best])); dots[si].setAttribute("cy", sy(v)); }
        rows.push({ color: s.color, value: ok ? (s.format || yf)(v) : "no value", name: s.name });
      });
      const inBand = (cfg.bands || []).some(([a, b]) => cfg.x[best] >= a && cfg.x[best] <= b);
      showTip(e.clientX, e.clientY, (cfg.tipTitle || xf)(cfg.x[best], best), rows, inBand && cfg.bandName ? cfg.bandName : null);
    };
    container._leave = () => { cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); };
    if (container._pointer) container._hover(container._pointer);
  }

  // ---- stacked columns ------------------------------------------------------ //
  // cfg: { labels: string[], series: [{name, values, color}], yFormat, empty, tipTitle(i), note(i) }
  function columns(container, cfg) {
    prepare(container);
    const n = cfg.labels ? cfg.labels.length : 0;
    if (n) legend(container, cfg.series.map((s) => ({ name: s.name, color: s.color, kind: "box" })));
    const area = plotArea(container, n ? null : cfg.empty || "No data yet");
    if (!area) return;
    const { svg, w, h } = area;
    const m = { l: 34, r: 8, t: 8, b: 24 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const totals = cfg.labels.map((_, i) => cfg.series.reduce((a, s) => a + (s.values[i] || 0), 0));
    const yt = ticks(0, Math.max(1, ...totals), 4);
    const y1 = Math.max(yt[yt.length - 1], Math.max(1, ...totals));
    const sy = (v) => m.t + ph - (v / y1) * ph;
    const yf = cfg.yFormat || ((v) => String(v));
    for (const t of yt) {
      el("line", { x1: m.l, x2: w - m.r, y1: sy(t), y2: sy(t), stroke: t === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
      el("text", { x: m.l - 8, y: sy(t) + 3.5, "text-anchor": "end", class: "axis-text" }, svg).textContent = yf(t);
    }
    const band = pw / n, bw = Math.min(24, Math.max(4, band * 0.62));
    const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(pw / 48))));
    const groups = [];
    cfg.labels.forEach((label, i) => {
      const cx = m.l + band * (i + 0.5);
      const g = el("g", {}, svg);
      groups.push(g);
      let base = 0;
      const live = cfg.series.map((s, si) => ({ si, v: s.values[i] || 0 })).filter((p) => p.v > 0);
      live.forEach((p, k) => {
        const yTop = sy(base + p.v), yBottom = sy(base);
        const gap = k > 0 ? 2 : 0;                               // the surface gap between stacked fills
        const hgt = Math.max(1, yBottom - yTop - gap);
        const top = k === live.length - 1;
        const r = top ? Math.min(4, hgt, bw / 2) : 0;
        const x = cx - bw / 2, yy = yTop;
        const d = `M${x},${yy + hgt} L${x},${yy + r} Q${x},${yy} ${x + r},${yy} L${x + bw - r},${yy} Q${x + bw},${yy} ${x + bw},${yy + r} L${x + bw},${yy + hgt} Z`;
        el("path", { d, fill: cfg.series[p.si].color }, g);
        base += p.v;
      });
      if (!(i % every)) el("text", { x: cx, y: h - 6, "text-anchor": "middle", class: "axis-text" }, svg).textContent = label;
    });
    container._hover = (e) => {
      const box = svg.getBoundingClientRect();
      const px = ((e.clientX - box.left) / box.width) * w;
      const i = Math.floor((px - m.l) / band);
      if (i < 0 || i >= n || e.clientY < box.top || e.clientY > box.bottom) { container._leave(); hideTip(); return; }
      groups.forEach((g, k) => g.setAttribute("opacity", k === i ? 1 : 0.45));
      const rows = cfg.series.map((s) => ({ color: s.color, box: true, value: yf(s.values[i] || 0), name: s.name }));
      rows.push({ value: yf(totals[i]), name: "in all" });
      showTip(e.clientX, e.clientY, cfg.tipTitle ? cfg.tipTitle(i) : cfg.labels[i], rows, cfg.note ? cfg.note(i) : null);
    };
    container._leave = () => groups.forEach((g) => g.setAttribute("opacity", 1));
    if (container._pointer) container._hover(container._pointer);
  }

  // ---- sparkline ------------------------------------------------------------ //
  function spark(container, values, color) {
    container.replaceChildren();
    const pts = values.map((v, i) => [i, v]).filter((p) => p[1] !== null && p[1] !== undefined);
    if (pts.length < 2) return;
    const w = 96, h = 34, pad = 4;
    const lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]));
    const sx = (i) => pad + (i / (values.length - 1)) * (w - 2 * pad);
    const sy = (v) => h - pad - ((v - lo) / (hi - lo || 1)) * (h - 2 * pad);
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, "aria-hidden": "true" }, container);
    el("path", { d: "M" + pts.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" L"), fill: "none", stroke: color, "stroke-width": 1.8,
                 "stroke-linejoin": "round", "stroke-linecap": "round", opacity: 0.85 }, svg);
    const last = pts[pts.length - 1];
    el("circle", { cx: sx(last[0]), cy: sy(last[1]), r: 3, fill: color }, svg);
  }

  // ---- table twin ----------------------------------------------------------- //
  function table(container, header, rows) {
    container.replaceChildren();
    const t = html("table", "data", null, container);
    const hr = html("tr", null, null, html("thead", null, null, t));
    header.forEach((name, i) => { const th = html("th", i ? "num" : null, name, hr); th.scope = "col"; });
    const body = html("tbody", null, null, t);
    if (!rows.length) { const td = html("td", "empty", "No data yet", html("tr", null, null, body)); td.colSpan = header.length; }
    for (const r of rows) {
      const tr = html("tr", null, null, body);
      r.forEach((v, i) => html("td", i ? "num" : null, v, tr));
    }
  }

  return { line, columns, spark, table, html, hideTip };
})();
