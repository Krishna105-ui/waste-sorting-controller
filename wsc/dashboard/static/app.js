// The dashboard page. It only reads what the server measured (GET /api/state twice a second while a run is
// on) and draws it; nothing is computed here except differences and formatting. All text that comes from
// files or paths is inserted with textContent.
const $ = (id) => document.getElementById(id);
const H = Charts.html;

const TARGET = "#3987e5";        // target stream, in every chart
const CONTAM = "#d95926";        // contaminants, in every chart
const FORECAST = "#199e70";      // the LSTM's forecast
const NEUTRAL = "#9085e9";
const TITLES = {
  overview: "Overview", live: "Live monitor", alerts: "Alerts", analytics: "Analytics", xai: "Explainable AI",
  reports: "Reports", models: "Model metrics", review: "Review", code: "Code map",
};
const CLASS_TEXT = {
  pet: "PET bottles and jars", pead: "HDPE containers (pead)", mixed_plastic_soft: "Soft plastic: bags, wrappers",
  ecal: "Liquid-food cartons (ecal)", metal: "Metal cans and tins", cardboard: "Cardboard",
  mixed_plastic_rigid: "Other rigid plastic", pet_oleo: "PET oil bottles (pet_oleo)",
};
const STREAM_TEXT = {
  plastic: "plastic: PET, HDPE, soft and rigid plastic, PET oil", pet: "PET only", cartons: "liquid-food cartons",
  cardboard: "cardboard", metal: "metal",
};
const STAGE_TEXT = { last: "Last stage, coarse", previous: "Stage before, finer" };

let info = null;
let state = { state: "idle", session: null };
let runs = [];
let page = "overview";
let pageArgs = {};
let lastFrameId = 0;
let lastSessionId = null;
let frameUrl = null;
let alertKind = "all";
const tables = {};
const openDefs = new Set();
const xai = { tab: "cases", model: null, stage: "last", offset: 0, limit: 24, total: 0, selected: null, extra: null, frame: null };

// ---------- helpers ---------- //
const pct = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "–" : `${(100 * v).toFixed(d)}%`);
const num = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function clockT(t) {
  if (t === null || t === undefined) return "–";
  const s = Math.max(0, t);
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}
const active = () => state.state === "starting" || state.state === "running";
const hasRun = () => !!(state.kpi && state.kpi.frames > 0);
const classText = (name) => CLASS_TEXT[name] || name;

async function api(path, options) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch (e) { /* not JSON */ }
  if (!response.ok) throw new Error((body && body.error) || `${response.status} ${response.statusText}`);
  return body;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#${name}`);
  svg.appendChild(use);
  return svg;
}
function banner(text) {
  $("banner").textContent = text || "";
  $("banner").hidden = !text;
}

// ---------- navigation ---------- //
function parseHash() {
  const raw = location.hash.replace(/^#/, "");
  const [name, query] = raw.split("?");
  const args = {};
  for (const part of (query || "").split("&")) { const [k, v] = part.split("="); if (k) args[k] = decodeURIComponent(v || ""); }
  return { name: TITLES[name] ? name : "overview", args };
}
function go(name, args) {
  page = name;
  pageArgs = args || {};
  document.querySelectorAll(".page").forEach((p) => { p.hidden = p.id !== `page-${name}`; });
  document.querySelectorAll("#nav .nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === name));
  $("page-title").textContent = TITLES[name];
  if (location.hash.replace(/^#/, "").split("?")[0] !== name) history.replaceState(null, "", `#${name}`);
  Charts.hideTip();
  if (name === "analytics" || name === "reports") loadHistory();
  if (name === "xai") openXai();
  if (name === "models") openModels();
  if (name === "review") loadReview();
  if (name === "code") openCode(pageArgs);
  render();
}

// ---------- code map: topic -> file and line ---------- //
const code = { map: null, path: null, line: 1 };
async function openCode(args) {
  if (!code.map) {
    try { code.map = await api("/api/code/map"); } catch (e) { banner(String(e.message || e)); return; }
    const files = $("code-files");
    for (const f of code.map.files) H("button", "file-link", f, files).addEventListener("click", () => showCode(f, 1));
    $("code-open").textContent = `Open in ${code.map.editor}`;
  }
  if (args.q !== undefined) $("code-q").value = args.q;
  renderCodeTopics();
  if (args.path) showCode(args.path, Number(args.line) || 1);
}
function placeButton(parent, path, line, note, title) {
  const b = H("button", "place", null, parent);
  H("span", "place-path", line ? `${path}:${line}` : `${path} (text not found)`, b);
  H("span", "place-note", note, b);
  b.disabled = !line;
  b.addEventListener("click", () => showCode(path, line, title));
}
function renderCodeTopics() {
  const box = $("code-topics");
  box.replaceChildren();
  if (!code.map) return;
  const q = $("code-q").value.trim().toLowerCase();
  const words = q.split(/\s+/).filter(Boolean);
  const text = (t) => [t.title, t.group, t.summary, ...(t.keys || []), ...t.places.map((p) => `${p.path} ${p.note}`)].join(" ").toLowerCase();
  const shown = code.map.topics.filter((t) => words.every((w) => text(t).includes(w)));
  let group = null;
  for (const t of shown) {
    if (t.group !== group) { group = t.group; H("h3", "code-group", group, box); }
    const card = H("div", "topic", null, box);
    H("div", "topic-title", t.title, card);
    H("p", "topic-sum", t.summary, card);
    for (const p of t.places) placeButton(card, p.path, p.line, p.note, t.title);
  }
  $("code-note").textContent = q ? `${shown.length} of ${code.map.topics.length} topics` : `${code.map.topics.length} topics · ${code.map.files.length} source files`;
  if (q.length >= 2) {
    if (!shown.length) searchCode(q);           // no topic: look for the words in the code itself
    else H("button", "btn sm", `Search every file for "${q}"`, box).addEventListener("click", (e) => { e.target.remove(); searchCode(q); });
  }
}
async function searchCode(q) {
  let r;
  try { r = await api(`/api/code/search?q=${encodeURIComponent(q)}`); } catch (e) { banner(String(e.message || e)); return; }
  if ($("code-q").value.trim().toLowerCase() !== q) return;          // the search box changed meanwhile
  const box = $("code-topics");
  H("h3", "code-group", `"${q}" in the code: ${r.hits.length}${r.hits.length >= 150 ? "+" : ""} lines`, box);
  if (!r.hits.length) H("div", "empty-box", "No line of the project's code holds this text.", box);
  for (const h of r.hits) placeButton(box, h.path, h.line, h.text);
}
async function showCode(path, line, title) {
  let r;
  try { r = await api(`/api/code/file?path=${encodeURIComponent(path)}`); } catch (e) { banner(String(e.message || e)); return; }
  code.path = path;
  code.line = Math.min(Math.max(1, line || 1), r.lines.length || 1);
  $("code-title").textContent = path;
  $("code-sub").textContent = `${title ? `${title} · ` : ""}line ${code.line} of ${r.lines.length}`;
  const view = $("code-view");
  const rows = document.createDocumentFragment();
  r.lines.forEach((t, i) => {
    const row = H("div", i + 1 === code.line ? "ln hit" : "ln", null, rows);
    H("span", "ln-n", String(i + 1), row);
    H("span", "ln-t", t || " ", row);
  });
  view.replaceChildren(rows);
  const hit = view.querySelector(".hit");
  view.scrollTop = hit ? Math.max(0, hit.offsetTop - view.clientHeight / 3) : 0;
  $("code-open").disabled = false;
  history.replaceState(null, "", `#code?path=${encodeURIComponent(path)}&line=${code.line}`);
}

// ---------- review queue (active learning) ---------- //
let review = null;
async function loadReview() {
  try { review = await api("/api/review"); } catch (e) { banner(String(e.message || e)); return; }
  renderReview();
}
function renderReview() {
  const grid = $("review-grid");
  grid.replaceChildren();
  if (!review) return;
  const done = Object.values(review.verified).reduce((a, b) => a + b, 0);
  $("review-sub").textContent = `${review.queued} waiting · ${done} labelled so far. Detections scored below the counting threshold, saved during dashboard runs.`;
  $("nav-review").hidden = !review.queued;
  $("nav-review").textContent = String(review.queued);
  if (!review.items.length) H("div", "empty-box", "Nothing to review. Uncertain detections are queued while a run is on (one frame in five, at most 300 per run).", grid);
  for (const it of review.items) {
    const card = H("div", "rv", null, grid);
    const img = H("img", null, null, card);
    img.src = `/api/review/crop?id=${encodeURIComponent(it.id)}`;
    img.alt = `Crop the detector called ${it.detector_class}`;
    H("div", "rv-guess", `${classText(it.detector_class)} · score ${Number(it.detector_score).toFixed(3)}`, card);
    H("div", "rv-src", `${it.source} · frame ${it.frame + 1}`, card);
    if (it.test_scene) H("span", "tag", "test scene: kept out of training", card);
    const row = H("div", "rv-actions", null, card);
    const ok = H("button", "btn sm", "Confirm", row);
    ok.title = `It is ${classText(it.detector_class)}`;
    ok.addEventListener("click", () => sendLabel(it.id, it.detector_class));
    const sel = H("select", null, null, row);
    sel.setAttribute("aria-label", "Correct the class");
    H("option", null, "Correct to...", sel).value = "";
    for (const l of review.labels) {
      if (l === it.detector_class) continue;
      H("option", null, l === "not_waste" ? "not waste / no object" : l === "unknown" ? "unknown (none of these)" : classText(l), sel).value = l;
    }
    sel.addEventListener("change", () => { if (sel.value) sendLabel(it.id, sel.value); });
    const no = H("button", "btn sm", "Discard", row);
    no.addEventListener("click", () => sendLabel(it.id, "discard"));
  }
  $("review-note").textContent = `Labelled crops go to ${review.verified_folder} with a row in labels.csv. train.bat active fine-tunes the crop classifier with them; crops from a test scene are refused.`;
}
async function sendLabel(id, label) {
  try { await post("/api/review/label", { id, label }); } catch (e) { banner(String(e.message || e)); }
  loadReview();
}

// ---------- top bar and side bar ---------- //
function renderTop() {
  const s = state.session, k = state.kpi;
  const pill = $("status-pill");
  pill.className = "pill";
  let text = "Idle";
  if (state.state === "starting") { text = "Loading the models..."; pill.classList.add("live"); }
  else if (state.state === "running") {
    const total = s && s.total_frames ? ` of ${s.total_frames}` : "";
    text = k && k.alert ? `Contamination alert · frame ${k.frames}${total}` : `Live · frame ${k ? k.frames : 0}${total}`;
    pill.classList.add(k && k.alert ? "alert" : "live");
  } else if (state.state === "finished") text = `Finished · ${k ? k.frames : 0} frames`;
  else if (state.state === "stopped") text = `Stopped · ${k ? k.frames : 0} frames`;
  else if (state.state === "failed") { text = "Failed"; pill.classList.add("bad"); }
  else if (state.image) text = "One image";
  $("status-text").textContent = text;

  let sub = "No run yet. Start the demo scene, or choose a source on the Live monitor page.";
  if (info && !info.detector) sub = "No trained detector yet: run train.bat detect first.";
  else if (s && s.source) sub = `${s.source} · target stream: ${s.target} · detector ${s.detector || ""} on ${s.device === "cuda" ? "the GPU" : "the CPU"}`;
  else if (state.image) sub = `${state.image.path}`;
  if (page === "xai") sub = "Why did the classifier choose this class? Grad-CAM heatmaps and confidences";
  if (page === "models") sub = "Stored results of every training stage";
  if (page === "code") sub = "Where each topic lives in the code: forward pass, backpropagation, loss, metrics, data split...";
  if (page === "reports") sub = "CSV and PDF exports of every run";
  $("page-sub").textContent = sub;

  $("top-start").hidden = active();
  $("top-stop").hidden = !active();
  $("top-start").disabled = !info || !info.detector || !info.demo_possible;
  banner(state.state === "failed" ? `The run failed: ${state.error}` : (state.error || ""));

  const alerts = (state.events || []).filter((e) => e.kind === "contamination").length;
  $("nav-alerts").hidden = !alerts;
  $("nav-alerts").textContent = String(alerts);
}
function renderSystem() {
  if (!info) return;
  const s = state.session || {};
  const box = $("system");
  box.replaceChildren();
  const rows = [
    ["Detector", info.detector ? (s.detector || info.detector_run) : "not trained"],
    ["Device", (s.device ? (s.device === "cuda" ? info.gpu : "CPU") : (info.cuda && !info.cpu_only ? info.gpu : "CPU")) || "CPU"],
    ["Forecast", (s.forecaster !== undefined ? s.forecaster : info.forecaster) ? "LSTM on" : "off"],
    ["Threshold", s.score_threshold !== undefined ? String(s.score_threshold) : "–"],
  ];
  for (const [a, b] of rows) { const row = H("div", null, null, box); H("span", null, a, row); H("span", null, b, row); }
}

// ---------- overview ---------- //
function previousRun() {
  const s = state.session;
  if (!s) return null;
  const same = runs.filter((r) => r.id !== s.id && r.target === s.target);
  return same.length ? same[same.length - 1] : null;
}
function deltaChip(now, before, prev) {
  if (now === null || now === undefined || before === null || before === undefined) return null;
  const d = 100 * (now - before);
  const chip = document.createElement("span");
  const dir = Math.abs(d) < 0.05 ? "flat" : d > 0 ? "up" : "down";
  chip.className = `delta ${dir}`;
  chip.textContent = dir === "flat" ? "same as the previous run" : `${d > 0 ? "▲" : "▼"} ${Math.abs(d).toFixed(1)} pts vs the previous run`;
  chip.title = `Against the previous run with this target stream: ${prev.id} (${prev.started})`;
  return chip;
}
function kpiTile(parent, cfg) {
  const tile = H("div", `kpi${cfg.alerting ? " alerting" : ""}`, null, parent);
  const head = H("div", "kpi-head", null, tile);
  head.appendChild(icon(cfg.icon));
  H("span", "label", cfg.label, head);
  const infoBtn = H("button", "icon-btn", null, head);
  infoBtn.appendChild(icon("i-info"));
  infoBtn.title = cfg.definition;
  infoBtn.setAttribute("aria-label", `What "${cfg.label}" means`);
  infoBtn.addEventListener("click", () => { if (openDefs.has(cfg.label)) openDefs.delete(cfg.label); else openDefs.add(cfg.label); render(); });
  const body = H("div", "kpi-body", null, tile);
  const value = H("div", "kpi-value", cfg.value, body);
  if (cfg.unit) H("small", null, cfg.unit, value);
  if (cfg.spark && cfg.spark.length > 1) Charts.spark(H("div", "kpi-spark", null, body), cfg.spark.slice(-60), "#8ec0ff");
  const foot = H("div", "kpi-foot", null, body);
  H("span", null, cfg.foot, foot);
  if (cfg.chip) foot.appendChild(cfg.chip);
  if (openDefs.has(cfg.label)) H("p", "note", cfg.definition, tile);
}
function streamRate(k, s) {
  // how the chain's speed compares with what the stream delivers (nothing to compare when played flat out)
  const rate = s.mode === "camera" ? k.fps_stream : (s.fps || 0) * (s.speed || 0);
  if (!rate || !k.fps_processing) return s.mode !== "camera" && s.speed === 0 ? " · played as fast as possible" : "";
  const ratio = k.fps_processing / rate;
  return ratio >= 1 ? ` · ${num(ratio, 1)} times the stream's ${num(rate, rate % 1 ? 1 : 0)} fps` : ` · slower than the stream's ${num(rate, rate % 1 ? 1 : 0)} fps`;
}
function renderKpis() {
  const box = $("kpis");
  box.replaceChildren();
  const k = state.kpi || {}, se = state.series || {}, s = state.session || {}, d = info ? info.definitions : {};
  const prev = previousRun();
  const gt = state.ground_truth && !active() && hasRun() ? ` · ${state.ground_truth.objects} annotated in this scene` : "";
  kpiTile(box, {
    icon: "i-box", label: "Objects counted", value: hasRun() ? num(k.objects_counted) : "–", definition: d.objects_counted || "",
    foot: hasRun() ? `${num(k.contaminants_counted)} contaminants${k.unknown_flagged ? ` · ${num(k.unknown_flagged)} unknown, inspect` : ""}${k.throughput_per_minute ? ` · ${num(k.throughput_per_minute)} per minute` : ""}${gt}` : "each object once",
    spark: se.counted,
  });
  kpiTile(box, {
    icon: "i-drop", label: "Purity score", value: hasRun() ? pct(k.purity) : "–", alerting: !!k.alert, definition: d.purity || "",
    chip: prev ? deltaChip(k.purity_mean, prev.purity_mean, prev) : null,
    foot: hasRun() ? `mean of the run ${pct(k.purity_mean, 1)}` : "target objects in the last 5 s",
    spark: (se.purity || []).map((v) => (v === null ? null : 100 * v)),
  });
  kpiTile(box, {
    icon: "i-bolt", label: "Processing FPS", value: k.fps_processing ? num(k.fps_processing, 1) : "–", definition: d.fps || "",
    foot: k.chain_ms_median ? `${num(k.chain_ms_median, 1)} ms per frame${streamRate(k, s)}` : "frames the chain processes per second",
    spark: se.fps,
  });
  kpiTile(box, {
    icon: "i-trend", label: "Sorting efficiency", value: hasRun() ? pct(k.efficiency, 1) : "–", definition: d.efficiency || "",
    chip: prev ? deltaChip(k.efficiency, prev.efficiency, prev) : null,
    foot: hasRun() ? `${num((k.objects_counted || 0) - (k.contaminants_counted || 0))} of ${num(k.objects_counted)} objects in the target stream` : "target objects / all objects counted",
    spark: (se.efficiency || []).map((v) => (v === null ? null : 100 * v)),
  });
}
function alertBands(se) {
  const bands = [];
  let start = null;
  (se.alert || []).forEach((on, i) => {
    if (on && start === null) start = i;
    if ((!on || i === se.alert.length - 1) && start !== null) { bands.push([se.t[start], se.t[on ? i : i - 1]]); start = null; }
  });
  return bands;
}
function purityChart(id, tableKey) {
  const se = state.series || { t: [] }, s = state.session || {};
  const line = s.alert_share !== null && s.alert_share !== undefined ? 100 * (1 - s.alert_share) : null;
  const series = [{ name: `Purity, last ${s.window || 25} frames`, values: (se.purity || []).map((v) => (v === null ? null : 100 * v)), color: TARGET, area: true }];
  if ((se.forecast || []).some((v) => v !== null)) series.push({ name: "LSTM forecast of the next 2 s", values: se.forecast.map((v) => (v === null ? null : 100 * v)), color: FORECAST, width: 1.6 });
  Charts.line($(id), {
    x: se.t, series, yMin: 0, yMax: 100, yFormat: (v) => `${Math.round(v)}%`, xFormat: clockT, tipTitle: (t) => `at ${clockT(t)}`,
    bands: alertBands(se), bandName: "In alert", hline: line === null ? null : { value: line, label: `alert line ${Math.round(line)}%` },
    empty: "The purity of the stream appears here once a run is on.",
  });
  tables[tableKey] = { header: ["Time", "Purity", "Forecast", "In alert"], rows: (se.t || []).map((t, i) => [clockT(t), pct(se.purity[i], 1), pct(se.forecast[i], 1), se.alert[i] ? "yes" : "no"]) };
}
function alertItem(e, parent) {
  const item = H("div", "alert-item", null, parent);
  const sev = H("div", `sev ${e.severity}`, null, item);
  sev.appendChild(icon(e.kind === "info" ? "i-info" : e.kind === "forecast" ? "i-clock" : "i-alert"));
  const body = H("div", null, null, item);
  const title = H("div", "title", null, body);
  if (e.kind === "contamination") {
    title.appendChild(document.createTextNode("Contamination alert"));
    if (e.active) H("span", "tag on", "on now", title);
    H("div", "where", `Purity ${pct(e.purity_start, 1)}, worst ${pct(e.purity_worst, 1)}` + (e.top_contaminants.length ? ` · mostly ${e.top_contaminants.map((c) => `${c.class} ${pct(c.share)}`).join(", ")}` : ""), body);
    H("div", "when", `at ${clockT(e.t)} · ${e.active ? "so far " : ""}${e.frames} frames` + (e.clock ? ` · ${e.clock}` : ""), body);
  } else if (e.kind === "forecast") {
    title.appendChild(document.createTextNode("Forecast warning"));
    if (e.followed_by_alert === true) H("span", "tag yes", "alert followed", title);
    else if (e.followed_by_alert === false) H("span", "tag", "no alert followed", title);
    H("div", "where", `LSTM expects ${pct(e.forecast_purity, 1)} within 2 s (now ${pct(e.purity_now, 1)})`, body);
    H("div", "when", `at ${clockT(e.t)}` + (e.clock ? ` · ${e.clock}` : ""), body);
  } else {
    title.textContent = e.text;
    H("div", "when", `at ${clockT(e.t)}` + (e.clock ? ` · ${e.clock}` : ""), body);
  }
}
function renderOverview() {
  renderKpis();
  const s = state.session || {};
  $("purity-sub").textContent = s.target ? `Share of ${s.target}-stream objects in the last ${s.window} frames (5 s of this footage)` : "Share of target-stream objects in the last 5 s";
  purityChart("chart-purity", "purity");

  const recent = $("recent-alerts");
  recent.replaceChildren();
  const events = (state.events || []).filter((e) => e.kind !== "info").slice(0, 4);
  if (!events.length) H("div", "empty-box", hasRun() ? "No contamination alert and no forecast warning in this run so far." : "Alerts of the run appear here.", recent);
  events.forEach((e) => alertItem(e, recent));

  const tp = state.throughput || { t_start: [] };
  const span = tp.bucket_frames && s.fps ? Math.round(tp.bucket_frames / s.fps) : 5;
  document.querySelector("#card-throughput h2").textContent = `Objects counted per ${span} s`;
  Charts.columns($("chart-throughput"), {
    labels: tp.t_start.map((t) => clockT(t)), series: [{ name: "Target stream", values: tp.target || [], color: TARGET }, { name: "Contaminants", values: tp.contaminant || [], color: CONTAM }],
    tipTitle: (i) => `${clockT(tp.t_start[i])} to ${clockT(tp.t_end[i])}`, note: (i) => (tp.partial[i] ? "this stretch is not complete yet" : null),
    empty: "Newly counted objects appear here, one column per 5 s.",
  });
  tables.throughput = { header: ["From", "Target stream", "Contaminants"], rows: tp.t_start.map((t, i) => [clockT(t), String(tp.target[i]), String(tp.contaminant[i])]) };

  const k = state.kpi || {};
  const foot = $("belt-foot");
  foot.replaceChildren();
  if (hasRun()) {
    H("span", null, null, foot).append("frame ", H("b", null, `${k.frames}${s.total_frames ? ` of ${s.total_frames}` : ""}`));
    H("span", null, null, foot).append(H("b", null, String(k.objects_in_frame)), " objects in it");
  } else if (state.image) H("span", null, null, foot).append(H("b", null, String(state.image.objects)), " objects in this image");

  renderMaterials();
  renderImpact();
}
function renderImpact() {
  // Ranges only: the estimate rests on assumed masses (configs/impact.yaml), never on a measurement.
  const box = $("impact");
  box.replaceChildren();
  const im = state.impact;
  const range = (v, d) => `${num(v[0], d)} – ${num(v[1], d)}`;
  const items = [["Recovered material = avoided disposal", "recovered_kg", "kg", 2], ["CO2e saved", "co2e_kg", "kg CO2e", 2], ["Energy saved", "energy_mj", "MJ", 1]];
  for (const [label, key, unit, d] of items) {
    const cell = H("div", "imp", null, box);
    H("div", "label", label, cell);
    H("div", "v", im && hasRun() ? range(im[key], d) : "–", cell).appendChild(H("small", null, unit));
    H("div", "foot", im && im.per_hour ? `${range(im.per_hour[key], 0)} ${unit} per hour of belt at this rate` : "per hour of belt: once a run is on", cell);
  }
  $("impact-note").textContent = im ? `${im.objects_recovered} target-stream objects recovered so far. ${im.limits} Source: ${im.source}` : "";
  tables.impact = { header: ["Class", "Recovered", "Assumed mass per item", "kg CO2e saved per kg", "MJ saved per kg", "Basis"],
    rows: (im ? im.classes : []).map((c) => [classText(c.class), c.recovered ? "yes" : "no (contaminant)", `${num(1000 * c.mass_kg[0])} – ${num(1000 * c.mass_kg[1])} g`,
      `${num(c.co2e_per_kg[0], 2)} – ${num(c.co2e_per_kg[1], 2)}`, `${num(c.mj_per_kg[0], 1)} – ${num(c.mj_per_kg[1], 1)}`, c.note]) };
}
function renderMaterials() {
  const box = $("materials");
  box.replaceChildren();
  let rows = state.materials || (state.image ? state.image.materials.map((m) => ({ ...m, counted: m.count })) : null);
  if (!rows && info) rows = info.class_names.map((n, i) => ({ class: n, index: i, counted: 0, target: (info.streams[info.default_target] || []).includes(n) }));
  if (!rows) return;
  rows = [...rows].sort((a, b) => b.counted - a.counted || a.index - b.index);
  const max = Math.max(1, ...rows.map((r) => r.counted));
  const total = rows.reduce((a, r) => a + r.counted, 0);
  for (const r of rows) {
    const row = H("div", "mat", null, box);
    row.title = `${classText(r.class)}: ${r.counted} counted` + (r.in_window !== undefined ? `, ${r.in_window} seen in the last 5 s` : "");
    const name = H("div", "name", null, row);
    const sw = H("span", "swatch", null, name);
    sw.style.background = r.target ? TARGET : CONTAM;
    H("span", "t", classText(r.class), name);
    if (!r.target) H("span", "ctag", "contaminant", name);
    const count = H("div", "count", String(r.counted), row);
    H("small", null, total ? pct(r.counted / total) : "", count);
    const fill = H("div", null, null, H("div", "track", null, row));
    fill.style.width = `${(100 * r.counted) / max}%`;
    fill.style.background = r.target ? TARGET : CONTAM;
  }
}

// ---------- live monitor ---------- //
function renderLive() {
  const k = state.kpi || {}, s = state.session || {};
  const chips = $("live-chips");
  chips.replaceChildren();
  if (active()) H("span", "badge ok", state.state === "starting" ? "loading" : "live", chips);
  if (k.alert) H("span", "badge bad", "contamination alert", chips);
  const prog = $("progress");
  prog.hidden = !(s.total_frames && hasRun());
  if (!prog.hidden) prog.firstElementChild.style.width = `${Math.min(100, (100 * k.frames) / s.total_frames)}%`;
  const stats = $("frame-stats");
  stats.replaceChildren();
  const add = (label, value) => { H("span", null, null, stats).append(`${label} `, H("b", null, value)); };
  if (hasRun()) {
    add("Frame", `${k.frames}${s.total_frames ? ` of ${s.total_frames}` : ""}`);
    add("Belt time", clockT(k.stream_seconds));
    add("Objects in the frame", String(k.objects_in_frame));
    add("Purity", pct(k.purity));
    if (k.forecast_purity !== null && k.forecast_purity !== undefined) add("Forecast, next 2 s", pct(k.forecast_purity));
    add("Counted", num(k.objects_counted));
    add("Processing", k.fps_processing ? `${num(k.fps_processing, 1)} fps` : "–");
  } else if (state.image) {
    const im = state.image;
    add("Objects found", String(im.objects));
    add(`${im.target} purity of this image`, pct(im.purity));
    add("Contaminants", String(im.contaminants));
    add("Score threshold", String(im.threshold));
  }
  $("run-start").disabled = active() || !info || !info.detector;
  $("run-stop").disabled = !active();
  $("live-explain").disabled = !(hasRun() || state.image) || !info || !info.xai.available;
}
function updateForm() {
  const mode = $("src-mode").value;
  $("row-path").hidden = !["video", "folder", "image"].includes(mode);
  $("path-label").textContent = mode === "image" ? "Image" : mode === "folder" ? "Folder of frames" : "Video file";
  $("row-index").hidden = mode !== "camera";
  $("row-speed").hidden = !["demo", "video", "folder"].includes(mode);
  $("run-note").textContent = {
    demo: "A SortWaste test scene the models never saw in training: 195 frames at 5 frames per second.",
    video: "Every frame is processed; the annotated video and the tables are saved in the outputs folder.",
    folder: "The images are read in file-name order, so the names must sort in frame order.",
    camera: "A demonstration of the software: the models know only two industrial belts filmed from above, so on other scenes most detections will be wrong.",
    image: "One image has no time window and no tracks: the result is the objects found in it and the purity of the image.",
  }[mode];
}
async function startRun(mode) {
  $("run-error").hidden = true;
  const m = mode || $("src-mode").value;
  try {
    if (m === "image") {
      $("run-start").disabled = true;
      await post("/api/image", { path: $("src-path").value, target: $("src-target").value, cpu: $("src-cpu").checked });
      lastFrameId = 0;
    } else {
      await post("/api/start", { mode: m === "folder" ? "video" : m, path: $("src-path").value, index: Number($("src-index").value || 0),
                                 target: $("src-target").value, speed: Number($("src-speed").value), cpu: $("src-cpu").checked });
    }
    await poll(true);
  } catch (e) {
    $("run-error").textContent = String(e.message || e);
    $("run-error").hidden = false;
    if (page !== "live") banner(String(e.message || e));
  }
  render();
}

// ---------- alerts ---------- //
function renderAlerts() {
  const events = state.events || [];
  const n = (kind) => events.filter((e) => e.kind === kind).length;
  $("alerts-sub").textContent = hasRun() ? `${n("contamination")} contamination alerts, ${n("forecast")} forecast warnings and ${n("unknown")} unknown objects in this run` : "No run yet.";
  $("alerts-csv").classList.toggle("off", !hasRun());
  const body = $("alerts-table").querySelector("tbody");
  body.replaceChildren();
  const shown = events.filter((e) => alertKind === "all" || e.kind === alertKind);
  if (!shown.length) { const td = H("td", "empty", hasRun() ? "Nothing of this kind in this run." : "The alert log of the run appears here.", H("tr", null, null, body)); td.colSpan = 7; }
  for (const e of shown) {
    const tr = H("tr", null, null, body);
    const sev = H("div", `sev ${e.severity}`, null, H("td", null, null, tr));
    sev.appendChild(icon(e.kind === "info" ? "i-info" : e.kind === "forecast" ? "i-clock" : "i-alert"));
    const what = H("td", null, null, tr);
    if (e.kind === "contamination") { what.append("Contamination alert"); if (e.active) H("span", "tag on", "on now", what); if (e.window_full === false) H("span", "tag", "window not yet full", what); }
    else if (e.kind === "forecast") what.append("Forecast warning");
    else what.append(e.text);
    H("td", "mono", `${clockT(e.t)}${e.clock ? ` (${e.clock})` : ""}`, tr);
    H("td", "num", e.kind === "info" || e.kind === "unknown" ? "" : `${e.frames} frames`, tr);
    H("td", "num", e.kind === "contamination" ? pct(e.purity_start, 1) : e.kind === "forecast" ? pct(e.purity_now, 1) : "", tr);
    H("td", "num", e.kind === "contamination" ? pct(e.purity_worst, 1) : e.kind === "forecast" ? pct(e.forecast_purity, 1) : "", tr);
    const detail = H("td", null, null, tr);
    if (e.kind === "contamination") detail.textContent = e.top_contaminants.length ? e.top_contaminants.map((c) => `${classText(c.class)} ${pct(c.share)}`).join(", ") : "";
    if (e.kind === "forecast") detail.textContent = e.followed_by_alert === true ? `an alert followed ${e.frames_until_alert} frames later` : e.followed_by_alert === false ? "no alert followed within 2 s" : "not known yet";
  }
  $("alerts-note").textContent = info ? `${info.definitions.alert} A forecast warning: ${info.definitions.forecast.charAt(0).toLowerCase()}${info.definitions.forecast.slice(1)} "Detail" names the main contaminants in the window at the alert's worst frame.` : "";
}

// ---------- analytics ---------- //
function renderAnalytics() {
  const se = state.series || { t: [] };
  purityChart("chart-a-purity", "a-purity");
  const counted = se.counted || [];
  const target = counted.map((c, i) => (se.efficiency[i] === null ? 0 : Math.round(c * se.efficiency[i])));
  Charts.line($("chart-a-counted"), {
    x: counted.length ? se.t : [], series: [{ name: "Target stream", values: target, color: TARGET }, { name: "Contaminants", values: counted.map((c, i) => c - target[i]), color: CONTAM }],
    yMin: 0, yFormat: (v) => num(v), xFormat: clockT, tipTitle: (t) => `at ${clockT(t)}`, empty: "Objects counted so far appear here.",
  });
  tables["a-counted"] = { header: ["Time", "Target stream", "Contaminants"], rows: counted.map((c, i) => [clockT(se.t[i]), String(target[i]), String(c - target[i])]) };
  Charts.line($("chart-a-objects"), {
    x: se.t, series: [{ name: "Objects in the frame", values: se.objects || [], color: NEUTRAL }], yMin: 0, yFormat: (v) => num(v, v % 1 ? 1 : 0),
    xFormat: clockT, tipTitle: (t) => `at ${clockT(t)}`, empty: "Objects per frame appear here.",
  });
  tables["a-objects"] = { header: ["Time", "Objects in the frame"], rows: (se.t || []).map((t, i) => [clockT(t), num(se.objects[i], 1)]) };
  Charts.line($("chart-a-fps"), {
    x: se.t, series: [{ name: "Processing speed", values: se.fps || [], color: NEUTRAL }], yMin: 0, yFormat: (v) => num(v), xFormat: clockT,
    tipTitle: (t) => `at ${clockT(t)}`, empty: "The speed of the chain appears here.",
  });
  tables["a-fps"] = { header: ["Time", "Frames per second"], rows: (se.t || []).map((t, i) => [clockT(t), num(se.fps[i], 1)]) };
  renderHistory();
}
function renderHistory() {
  const select = $("hist-target");
  const targets = [...new Set(runs.map((r) => r.target).filter(Boolean))];
  const wanted = select.value || (state.session && state.session.target) || (info && info.default_target);
  if (select.options.length !== targets.length || [...select.options].some((o, i) => o.value !== targets[i])) {
    select.replaceChildren();
    for (const t of targets) { const o = H("option", null, t, select); o.value = t; }
  }
  if (targets.includes(wanted)) select.value = wanted;
  const list = runs.filter((r) => r.target === select.value);
  $("hist-note").textContent = runs.length ? `${list.length} of ${runs.length} saved runs measure this stream. Purity and efficiency depend on the target stream, so only these are compared.` : "No saved run yet.";
  const box = $("hist-charts");
  const charts = [
    ["Mean purity", "of the 5 s windows", (r) => (r.purity_mean === null ? null : 100 * r.purity_mean), (v) => `${Math.round(v)}%`, 100],
    ["Sorting efficiency", "target objects / objects counted", (r) => (r.efficiency === null ? null : 100 * r.efficiency), (v) => `${Math.round(v)}%`, 100],
    ["Time in alert", "share of the frames", (r) => 100 * r.alert_time_share, (v) => `${Math.round(v)}%`, 100],
    ["Objects counted", "each object once", (r) => r.objects, (v) => num(v), undefined],
  ];
  if (box.children.length !== charts.length) {
    box.replaceChildren();
    for (const [title, sub] of charts) {
      const card = H("article", "card", null, box);
      const head = H("div", null, null, H("header", "card-head", null, card));
      H("h2", null, title, head);
      H("p", "card-sub", sub, head);
      const chart = H("div", "chart", null, card);
      chart.style.height = "150px";
    }
  }
  charts.forEach(([title, _sub, get, fmt, yMax], i) => {
    Charts.line(box.children[i].querySelector(".chart"), {
      x: list.map((_, j) => j + 1), series: [{ name: title, values: list.map(get), color: TARGET }], yMin: 0, yMax, yFormat: fmt, points: true,
      xFormat: (v) => `#${v}`, tipTitle: (v) => `${list[v - 1].started} · ${list[v - 1].mode}${list[v - 1].made_by === "dashboard" ? "" : " (run.bat)"}`,
      empty: "No saved run for this stream yet.",
    });
  });
  const body = $("hist-table").querySelector("tbody");
  body.replaceChildren();
  if (!list.length) { const td = H("td", "empty", "No saved run for this stream yet.", H("tr", null, null, body)); td.colSpan = 9; }
  [...list].reverse().forEach((r) => {
    const tr = H("tr", null, null, body);
    H("td", "mono", r.started || "", tr);
    H("td", null, `${r.mode}${r.made_by === "dashboard" ? " · dashboard" : " · run.bat"}`, tr);
    H("td", null, r.target || "", tr);
    H("td", "num", num(r.frames), tr);
    H("td", "num", num(r.objects), tr);
    H("td", "num", pct(r.efficiency, 1), tr);
    H("td", "num", pct(r.purity_mean, 1), tr);
    H("td", "num", pct(r.alert_time_share), tr);
    const speed = H("td", "num", r.fps ? `${num(r.fps, 1)} fps` : "–", tr);
    speed.title = r.fps_kind === "chain" ? "the chain per frame, median" : "end to end, with reading and writing the video";
  });
}
async function loadHistory() {
  try { runs = (await api("/api/history")).runs; } catch (e) { runs = []; }
  render();
}

// ---------- reports ---------- //
const EXPORTS = [["pdf", "PDF report"], ["frames", "Per-frame data (CSV)"], ["classes", "Material counts (CSV)"], ["alerts", "Alert log (CSV)"], ["video", "Annotated video"]];
function renderReports() {
  const s = state.session, k = state.kpi || {};
  $("rep-sub").textContent = hasRun() ? `${s.source}: ${k.frames} frames, ${num(k.objects_counted)} objects counted${active() ? " so far" : ""}` : "No run yet.";
  const box = $("rep-current");
  box.replaceChildren();
  for (const [kind, label] of EXPORTS) {
    if (kind === "video" && active()) continue;                    // the file is still being written
    const a = H("a", `btn${hasRun() ? "" : " off"}`, null, box);
    a.href = `/api/export?run=current&kind=${kind}`;
    a.appendChild(icon("i-download"));
    H("span", null, label, a);
  }
  if (hasRun()) {
    const open = H("button", "btn", "Open the run's folder", box);
    open.addEventListener("click", () => post("/api/open", { run: "current" }).catch((e) => banner(e.message)));
  }
  const body = $("rep-table").querySelector("tbody");
  body.replaceChildren();
  if (!runs.length) { const td = H("td", "empty", "No saved run yet.", H("tr", null, null, body)); td.colSpan = 5; }
  [...runs].reverse().forEach((r) => {
    const tr = H("tr", null, null, body);
    H("td", "mono", r.started || "", tr);
    H("td", null, r.id, tr);
    H("td", "num", num(r.frames), tr);
    H("td", "num", num(r.objects), tr);
    const actions = H("div", "row-actions", null, H("td", null, null, tr));
    for (const [kind, label] of [["pdf", "PDF"], ["frames", "Frames"], ["classes", "Materials"], ["alerts", "Alerts"], ["video", "Video"]]) {
      if ((kind === "video" && !r.has_video) || (kind !== "video" && !r.has_frames)) continue;
      const a = H("a", "btn sm", label, actions);
      a.href = `/api/export?run=${encodeURIComponent(r.id)}&kind=${kind}`;
    }
    const open = H("button", "btn sm", "Folder", actions);
    open.addEventListener("click", () => post("/api/open", { run: r.id }).catch((e) => banner(e.message)));
  });
}
function openModels() {
  if (!info) return;
  $("models-note").hidden = info.reports.metrics;
  $("models-frame").hidden = !info.reports.metrics;
  if (info.reports.metrics && !$("models-frame").getAttribute("src")) $("models-frame").setAttribute("src", "/reports/dashboard.html");
}

// ---------- explainable AI ---------- //
function fillSelect(select, options, value) {
  select.replaceChildren();
  for (const [v, text] of options) { const o = H("option", null, text, select); o.value = v; }
  if (value !== undefined && value !== null) select.value = value;
}
function openXai() {
  if (!info) return;
  const x = info.xai;
  $("xai-unavailable").hidden = x.available;
  $("xai-body").hidden = !x.available;
  if (!x.available) { $("xai-unavailable").textContent = `Explanations are not available: ${x.reason}.`; return; }
  if (!xai.model) {
    xai.model = x.models[0].id;
    xai.stage = x.default_stage;
    fillSelect($("xai-model"), x.models.map((m) => [m.id, m.title]), xai.model);
    const any = [["", "any"]].concat(x.class_names.map((n, i) => [String(i), n]));
    fillSelect($("xai-true"), any, "");
    fillSelect($("xai-pred"), any, "");
    const seg = $("xai-stage");
    for (const st of x.stages) {
      const b = H("button", st === xai.stage ? "active" : null, STAGE_TEXT[st] || st, seg);
      b.dataset.stage = st;
      b.addEventListener("click", () => { xai.stage = st; seg.querySelectorAll("button").forEach((q) => q.classList.toggle("active", q === b)); reExplain(); });
    }
    $("xai-foot").textContent = `Source: ${x.source === "test split" ? `all ${num(x.n)} crops of the test split` : `the case bank of ${num(x.n)} test crops stored with the models`}. `
      + "A heatmap is 4 × 4 values (last stage) or 8 × 8 (stage before) enlarged to the crop, so it can say \"this part of the crop\", not \"this pixel\". "
      + "It shows where the classifier found evidence, not that the evidence is right. The heatmaps explain the crop classifiers of week 4; on the belt the objects are labelled by the detector. "
      + "How far the heatmaps can be trusted is measured in reports/explain/EXPLAIN_REPORT.md.";
  }
  const args = pageArgs;                  // read before it is cleared: the case is opened after the list has loaded
  pageArgs = {};
  if (args.tab === "frame") setXaiTab("frame");
  else if (args.case !== undefined && args.case !== "") setXaiTab("cases").then(() => explainCase(Number(args.case)));
  else if (!$("xai-thumbs").children.length) loadCases();
}
function setXaiTab(tab) {
  xai.tab = tab;
  $("xai-tabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll("#page-xai [data-for]").forEach((n) => { n.hidden = n.dataset.for !== tab; });
  document.querySelector("#page-xai .pager").hidden = tab !== "cases";
  xai.selected = null;
  $("xai-detail-sub").textContent = "Choose a crop on the left.";
  $("xai-detail-body").className = "xai-empty";
  $("xai-detail-body").textContent = "Grad-CAM marks where the classifier found evidence for a class. Choose a crop to see its heatmap and the confidence in every class.";
  return tab === "cases" ? loadCases() : loadFrameObjects();
}
function thumbButton(parent, src, ok, name, value, line2, onClick) {
  const b = H("button", "thumb", null, parent);
  const img = H("img", null, null, b);
  img.src = src; img.alt = ""; img.loading = "lazy";
  if (ok !== null) H("span", `mark ${ok ? "ok" : "bad"}`, ok ? "right" : "wrong", b);
  const cap = H("div", "cap", null, b);
  const top = H("b", null, null, cap);             // the class name may be cut short, its number never
  H("span", "n", name, top);
  H("span", "v", value, top);
  H("div", "l2", line2, cap);
  b.addEventListener("click", () => { parent.querySelectorAll(".thumb").forEach((t) => t.classList.remove("active")); b.classList.add("active"); onClick(); });
  return b;
}
async function loadCases() {
  const names = info.xai.class_names;
  const q = new URLSearchParams({ model: xai.model, kind: $("xai-kind").value, offset: String(xai.offset), limit: String(xai.limit) });
  if ($("xai-true").value !== "") q.set("true", $("xai-true").value);
  if ($("xai-pred").value !== "") q.set("predicted", $("xai-pred").value);
  const box = $("xai-thumbs");
  try {
    const res = await api(`/api/xai/cases?${q}`);
    xai.total = res.total;
    box.replaceChildren();
    $("xai-list-title").textContent = "Test crops";
    $("xai-list-sub").textContent = res.total ? `${xai.offset + 1} to ${xai.offset + res.items.length} of ${num(res.total)} crops that match` : "No crop matches these filters.";
    for (const it of res.items) {
      const b = thumbButton(box, `/api/xai/thumb?i=${it.i}`, it.correct, names[it.predicted], pct(it.confidence), `true: ${names[it.label]}`, () => explainCase(it.i));
      b.dataset.i = String(it.i);
      b.title = `Crop ${it.crop_id}, object ${it.object}` + (it.tags.length ? ` · ${it.tags.join(", ")}` : "");
    }
    $("xai-prev").disabled = xai.offset === 0;
    $("xai-next").disabled = xai.offset + xai.limit >= res.total;
  } catch (e) { box.replaceChildren(); H("div", "empty-box", String(e.message), box); }
}
async function loadFrameObjects() {
  const box = $("xai-thumbs");
  box.replaceChildren();
  $("xai-list-title").textContent = "Objects in the current frame";
  try {
    const res = await api("/api/xai/live");
    xai.frame = res;
    $("xai-list-sub").textContent = `${res.objects.length} objects of ${res.origin}, cut out as the training crops were`;
    if (!res.objects.length) H("div", "empty-box", "The detector found no object in this frame.", box);
    res.objects.forEach((o) => thumbButton(box, o.thumb, null, o.class_name, o.score.toFixed(2), `detector · track #${o.track_id}`, () => explainFrameObject(o.j)));
  } catch (e) {
    $("xai-list-sub").textContent = "";
    H("div", "empty-box", String(e.message), box);
  }
}
function reExplain() {
  if (!xai.selected) return;
  if (xai.selected.kind === "case") explainCase(xai.selected.id, xai.extra); else explainFrameObject(xai.selected.id, xai.extra);
}
async function explainCase(i, extra) {
  xai.selected = { kind: "case", id: i };
  xai.extra = extra === undefined ? null : extra;
  $("xai-thumbs").querySelectorAll(".thumb").forEach((t) => t.classList.toggle("active", t.dataset.i === String(i)));
  await showExplanation(`/api/xai/explain?i=${i}`);
}
async function explainFrameObject(j, extra) {
  xai.selected = { kind: "frame", id: j };
  xai.extra = extra === undefined ? null : extra;
  await showExplanation(`/api/xai/live_explain?j=${j}`);
}
async function showExplanation(url) {
  const body = $("xai-detail-body");
  const q = `&model=${xai.model}&stage=${xai.stage}` + (xai.extra !== null ? `&class=${xai.extra}` : "");
  body.style.opacity = "0.5";
  let r;
  try { r = await api(url + q); } catch (e) { body.style.opacity = "1"; body.className = "xai-empty"; body.textContent = String(e.message); return; }
  body.style.opacity = "1";
  body.className = "";
  body.replaceChildren();
  const names = r.class_names, title = r.titles[r.model];
  const grid = r.maps[0].grid.join(" × ");
  $("xai-detail-sub").textContent = r.case ? `Test crop ${r.case.crop_id}, object ${r.case.object} · ${title}, heatmap of ${grid} values` : `${title}, heatmap of ${grid} values`;

  const verdict = H("div", "verdict", null, body);
  if (r.case) {
    H("span", `badge ${r.case.correct ? "ok" : "bad"}`, r.case.correct ? "right" : "wrong", verdict);
    verdict.append(`${title} says ${names[r.predicted]} (${pct(r.probabilities[r.model][r.predicted])}). The label is ${names[r.label]}.`);
  } else if (r.detector) {
    H("span", `badge ${r.agrees_with_detector ? "ok" : "warn"}`, r.agrees_with_detector ? "same class" : "different class", verdict);
    verdict.append(`Detector: ${r.detector.class_name} (score ${r.detector.score.toFixed(2)}). ${title}: ${names[r.predicted]} (${pct(r.probabilities[r.model][r.predicted])}).`);
  }

  const row = H("div", "heat-row", null, body);
  const fig = (src, caption) => { const f = H("figure", "heat", null, row); const im = H("img", null, null, f); im.src = src; im.alt = ""; const c = H("figcaption", null, null, f); caption(c); };
  fig(r.crop, (c) => c.append(r.case ? "The crop as the classifier sees it" : "The object, cut out of the frame"));
  for (const m of r.maps) {
    fig(m.overlay, (c) => {
      c.append("Evidence for ", H("b", null, m.class_name), ` (${m.role === "predicted" ? "predicted" : m.role === "true" ? "the true class" : "chosen"}, ${pct(m.probability)})`);
      if (m.no_positive_evidence) c.append(". No evidence for this class anywhere in the crop.");
    });
  }
  const scale = H("div", "scale", null, body);
  scale.append("no evidence", H("span", "ramp"), "strongest in this crop");

  const models = Object.keys(r.probabilities);
  const probs = H("div", "probs", null, body);
  probs.style.setProperty("--models", String(models.length));
  H("div", "h", "class (click for its heatmap)", probs);
  models.forEach((g) => H("div", "h", r.titles[g], probs));
  const order = names.map((_, c) => c).sort((a, b) => r.probabilities[r.model][b] - r.probabilities[r.model][a]);
  for (const c of order) {
    const nameBtn = H("button", `cname${r.label === c ? " true" : ""}`, null, probs);
    nameBtn.append(names[c] + (r.label === c ? " (true)" : ""));
    nameBtn.title = `Show where ${title} finds evidence for ${names[c]}`;
    nameBtn.addEventListener("click", () => { xai.extra = c; reExplain(); });
    for (const g of models) {
      const p = r.probabilities[g][c];
      const top = Math.max(...r.probabilities[g]) === p;
      const bar = H("div", `pbar${top ? " top" : ""}`, null, probs);
      const fill = H("div", g === r.model ? null : "other", null, H("div", "t", null, bar));
      fill.style.width = `${100 * p}%`;
      H("span", "v", pct(p), bar);
    }
  }

  if (r.masking) {
    const f = H("div", "facts", null, body);
    f.append(`Check on this crop: with the ${pct(r.masking.fraction)} of the crop this heatmap ranks highest replaced by grey, the confidence in ${names[r.predicted]} goes from `,
             H("b", null, r.masking.before.toFixed(2)), " to ", H("b", null, r.masking.after_heatmap_region.toFixed(2)),
             "; with a random region of the same area replaced, to ", H("b", null, r.masking.after_random_region.toFixed(2)), ".");
  } else if (r.detector) {
    H("div", "facts", "The crop is cut from the frame as the application sees it. The classifiers were trained on crops of the full-size footage, so on smaller frames they can be less sure than in their test.", body);
  }
}

// ---------- drawing and polling ---------- //
function render() {
  renderTop();
  renderSystem();
  if (page === "overview") renderOverview();
  else if (page === "live") renderLive();
  else if (page === "alerts") renderAlerts();
  else if (page === "analytics") renderAnalytics();
  else if (page === "reports") renderReports();
  for (const key of Object.keys(tables)) {
    const box = $(`table-${key}`);
    if (box && !box.hidden) Charts.table(box, tables[key].header, tables[key].rows);
  }
}
let pollTimer = null;
async function poll(once) {
  try {
    const wasActive = active();
    state = await api("/api/state");
    const id = state.session ? state.session.id : null;
    if (id !== lastSessionId) { lastSessionId = id; lastFrameId = 0; }
    if (wasActive && !active()) loadHistory();
    render();
  } catch (e) {
    $("status-text").textContent = "The dashboard has stopped";
    $("status-pill").className = "pill bad";
  }
  if (once) return;
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, active() ? 500 : 1500);
}
async function frameLoop() {
  for (;;) {
    try {
      const response = await fetch(`/api/frame?after=${lastFrameId}`);
      if (response.status === 200) {
        lastFrameId = Number(response.headers.get("X-Frame-Id")) || lastFrameId;
        const url = URL.createObjectURL(await response.blob());
        document.querySelectorAll(".belt-img").forEach((img) => { img.src = url; img.hidden = false; });
        document.querySelectorAll(".belt-empty").forEach((n) => { n.hidden = true; });
        if (frameUrl) setTimeout(URL.revokeObjectURL, 1000, frameUrl);
        frameUrl = url;
      } else if (!active()) await sleep(900);
    } catch (e) { await sleep(1500); }
  }
}

async function start() {
  document.querySelectorAll("#nav .nav-item").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));
  document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => go(b.dataset.goto)));
  $("review-refresh").addEventListener("click", loadReview);
  document.querySelectorAll("[data-table]").forEach((b) => b.addEventListener("click", () => {
    const box = $(`table-${b.dataset.table}`);
    box.hidden = !box.hidden;
    b.classList.toggle("on", !box.hidden);
    render();
  }));
  $("alert-filters").querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    alertKind = c.dataset.kind;
    $("alert-filters").querySelectorAll(".chip").forEach((q) => q.classList.toggle("active", q === c));
    render();
  }));
  $("top-start").addEventListener("click", () => startRun("demo"));
  $("top-stop").addEventListener("click", () => post("/api/stop").then(() => poll(true)));
  $("run-start").addEventListener("click", () => startRun());
  $("run-stop").addEventListener("click", () => post("/api/stop").then(() => poll(true)));
  $("src-mode").addEventListener("change", () => { $("src-path").value = ""; updateForm(); });
  $("src-browse").addEventListener("click", async (e) => {
    e.preventDefault();
    const mode = $("src-mode").value;
    try { const r = await post("/api/pick", { kind: mode === "folder" ? "folder" : mode }); if (r.path) $("src-path").value = r.path; }
    catch (err) { $("run-error").textContent = String(err.message); $("run-error").hidden = false; }
  });
  $("live-explain").addEventListener("click", () => go("xai", { tab: "frame" }));
  $("hist-target").addEventListener("change", render);
  $("rep-open-outputs").addEventListener("click", () => post("/api/open", {}).catch((e) => banner(e.message)));
  $("xai-tabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setXaiTab(b.dataset.tab)));
  $("xai-model").addEventListener("change", () => { xai.model = $("xai-model").value; xai.offset = 0; if (xai.tab === "cases") loadCases(); reExplain(); });
  for (const id of ["xai-kind", "xai-true", "xai-pred"]) $(id).addEventListener("change", () => { xai.offset = 0; loadCases(); });
  $("xai-prev").addEventListener("click", () => { xai.offset = Math.max(0, xai.offset - xai.limit); loadCases(); });
  $("xai-next").addEventListener("click", () => { xai.offset += xai.limit; loadCases(); });
  $("xai-load-frame").addEventListener("click", loadFrameObjects);
  let codeTimer = null;
  $("code-q").addEventListener("input", () => { clearTimeout(codeTimer); codeTimer = setTimeout(renderCodeTopics, 200); });
  $("code-open").addEventListener("click", () => post("/api/code/open", { path: code.path, line: code.line }).catch((e) => banner(e.message)));
  $("quit").addEventListener("click", async () => {
    if (!window.confirm("Stop the dashboard? A run in progress is stopped and saved.")) return;
    try { await post("/api/shutdown"); } catch (e) { /* it is going down */ }
    document.body.replaceChildren(H("div", "empty-box", "The dashboard has stopped. You can close this window."));
  });
  window.addEventListener("hashchange", () => { const h = parseHash(); if (h.name !== page) go(h.name, h.args); });
  let resize = null;
  window.addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(render, 150); });

  try {
    info = await api("/api/info");
    fillSelect($("src-target"), Object.keys(info.streams).map((t) => [t, STREAM_TEXT[t] || t]), info.default_target);
    if (!info.demo_possible) $("src-mode").querySelector("option[value=demo]").disabled = true;
    if (info.cpu_only) $("src-cpu").checked = true;
  } catch (e) { banner(`The dashboard's server does not answer: ${e.message}`); }
  updateForm();
  const h = parseHash();
  await poll(true);
  await loadHistory();
  go(h.name, h.args);
  poll();
  frameLoop();
}
start();
