// The window's behaviour. Everything that touches the computer (files, Python, folders) goes through the
// Rust commands in src-tauri/src/main.rs; this file only arranges the controls and draws the result.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

// Class order and box colours of the application (wsc/app/pipeline.py, PALETTE), so the swatches match the boxes.
const CLASSES = ["pet", "pead", "mixed_plastic_soft", "ecal", "metal", "cardboard", "mixed_plastic_rigid", "pet_oleo"];
const COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"];
const NAMES = {
  pet: "PET bottles and jars", pead: "HDPE containers (pead)", mixed_plastic_soft: "soft plastic: bags, wrappers",
  ecal: "liquid-food cartons (ecal)", metal: "metal cans and tins", cardboard: "cardboard",
  mixed_plastic_rigid: "other rigid plastic", pet_oleo: "PET oil bottles (pet_oleo)",
};
// The streams of configs/streams.yaml (SortWaste).
const STREAMS = {
  plastic: ["pet", "pead", "mixed_plastic_soft", "mixed_plastic_rigid", "pet_oleo"],
  pet: ["pet"], cardboard: ["cardboard"], metal: ["metal"], cartons: ["ecal"],
};
const NOTES = {
  image: "The model marks every object it finds on the image, shown on the right.",
  demo: "Plays 39 s of belt (in a window if ticked, about 15 s on the GPU); the summary and the busiest frame appear on the right.",
  video: "Every frame is processed and saved as an annotated video; the summary and the busiest frame appear on the right.",
  folder: "The frames are read in file-name order, so the names must sort in frame order.",
  camera: "A demonstration of the software: the models know only two industrial belts filmed from above, so on other scenes most detections will be wrong. Close the video window or press Stop to end.",
};

const $ = (id) => document.getElementById(id);
let info = null;
let running = false;
let lastRun = null;

const mode = () => document.querySelector("input[name=mode]:checked").value;
const pct = (v) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : `${Math.round(100 * v)}%`);

function log(line) {
  const pre = $("log");
  pre.textContent += line + "\n";
  pre.scrollTop = pre.scrollHeight;
}

function setStatus(text, bad = false) {
  $("status").textContent = text;
  $("status").classList.toggle("bad", bad);
}

function updateControls() {
  const m = mode();
  $("path-row").hidden = !["image", "video", "folder"].includes(m);
  $("path-label").textContent = m === "image" ? "Image" : m === "video" ? "Video file" : "Folder of frames";
  $("show-row").hidden = !["demo", "video", "folder"].includes(m);
  $("mode-note").textContent = NOTES[m];
  const ready = info && !info.problem && info.detector;
  $("run").disabled = running || !ready;
  $("stop").disabled = !running;
  $("browse").disabled = running;
  document.querySelectorAll("input[name=mode], #target, #cpu, #show, #path").forEach((el) => (el.disabled = running));
}

async function start() {
  await listen("log", (event) => log(event.payload));
  document.querySelectorAll("input[name=mode]").forEach((el) => el.addEventListener("change", () => {
    $("path").value = "";
    updateControls();
  }));
  $("browse").addEventListener("click", browse);
  $("run").addEventListener("click", run);
  $("stop").addEventListener("click", async () => { await invoke("stop"); setStatus("Stopping..."); });
  $("path").addEventListener("keydown", (e) => { if (e.key === "Enter" && !$("run").disabled) run(); });
  $("open-live").addEventListener("click", openLive);
  $("open-dashboard").addEventListener("click", () => openPath("reports/dashboard.html"));
  $("open-outputs").addEventListener("click", () => openPath("outputs"));
  $("open-run").addEventListener("click", () => lastRun && openPath(lastRun.out_dir));
  $("open-media").addEventListener("click", () => lastRun && openPath(lastRun.out_dir + "\\annotated.mp4"));
  updateControls();
  try {
    info = await invoke("info");
    $("where").textContent = `Project: ${info.root}` + (info.python ? `  ·  Python: ${info.python}` : "");
    const problems = [];
    if (info.problem) problems.push(info.problem);
    if (!info.detector) problems.push("No trained detector (models\\detect\\selected.json): run train.bat first.");
    if (problems.length) { $("problem").textContent = problems.join(" "); $("problem").hidden = false; }
    $("open-dashboard").disabled = !info.dashboard;
    $("open-live").disabled = !!info.problem;
  } catch (e) {
    $("problem").textContent = String(e);
    $("problem").hidden = false;
  }
  updateControls();
}

async function browse() {
  const m = mode();
  const kind = m === "folder" ? "folder" : m;
  try {
    const picked = await invoke("pick_path", { kind });
    if (picked) $("path").value = picked;
  } catch (e) { setStatus(String(e), true); }
}

async function openLive() {
  // the dashboard's server loads in a few seconds; its page then opens in its own window
  $("open-live").disabled = true;
  setStatus("Starting the live dashboard...");
  try {
    const url = await invoke("open_live_dashboard", { cpu: $("cpu").checked });
    setStatus(url === "already open" ? "The live dashboard is open in its own window" : `Live dashboard: ${url}`);
  } catch (e) {
    setStatus(String(e), true);
    $("log-details").open = true;
  } finally {
    $("open-live").disabled = !info || !!info.problem;
  }
}

async function openPath(path) {
  try { await invoke("open_path", { path }); } catch (e) { setStatus(String(e), true); }
}

async function run() {
  const m = mode();
  running = true;
  lastRun = null;
  updateControls();
  $("log").textContent = "";
  setStatus(m === "camera" ? "Running: close the video window or press Stop to end" : "Running...");
  $("open-run").hidden = true;
  $("open-media").hidden = true;
  try {
    const outcome = await invoke("run_mode", {
      mode: m === "folder" ? "video" : m,
      path: $("path").value || null,
      show: $("show").checked,
      cpu: $("cpu").checked,
      target: $("target").value,
    });
    if (outcome.out_dir) {
      lastRun = await invoke("load_result", { outDir: outcome.out_dir });
      render(lastRun, $("target").value);
      $("open-run").hidden = false;
      $("open-media").hidden = lastRun.kind !== "stream";
    }
    if (outcome.ok) setStatus("Done");
    else { setStatus(`Stopped or failed (exit code ${outcome.code}); see the log`, true); $("log-details").open = true; }
  } catch (e) {
    setStatus(String(e), true);
    $("log-details").open = true;
  } finally {
    running = false;
    updateControls();
  }
}

function tile(label, value) {
  const div = document.createElement("div");
  div.className = "tile";
  const l = document.createElement("div"); l.className = "label"; l.textContent = label;
  const v = document.createElement("div"); v.className = "value"; v.textContent = value;
  div.append(l, v);
  return div;
}

function render(loaded, target) {
  const d = loaded.data;
  const inStream = STREAMS[target] || [];
  let counts = {};
  const tiles = $("tiles");
  tiles.replaceChildren();
  if (loaded.kind === "image") {
    for (const o of d.objects) counts[o.class] = (counts[o.class] || 0) + 1;
    $("result-title").textContent = "3. Result: one image";
    $("caption").textContent = `Every object scored at least ${d.score_threshold} by the detector, with its material, number and score.`;
    tiles.append(tile("Objects found", String(d.objects.length)),
      tile(`${d.target_stream} purity of this image`, pct(d.count_purity)),
      tile("Contaminants", String(d.objects.filter((o) => !inStream.includes(o.class)).length)));
  } else {
    counts = d.unique_objects_per_class || {};
    $("result-title").textContent = "3. Result: video";
    const p = d.preview;
    $("caption").textContent = p ? `The busiest frame of the run (${p.objects} objects). The whole run is in annotated.mp4 (Open video).`
      : "No frame was processed.";
    tiles.append(tile("Objects counted (each once)", String(d.unique_objects)),
      tile(`${d.target_stream} purity of the counted objects`, pct(d.unique_object_purity)),
      tile("Mean purity per 5 s", pct(d.mean_window_purity)),
      tile("Frames in alert", `${d.frames_in_alert} of ${d.frames}`),
      tile("Frames per second", d.frames_per_second_end_to_end === null ? "n/a" : String(d.frames_per_second_end_to_end)));
  }
  $("empty").hidden = true;
  $("figure").hidden = !loaded.image;
  if (loaded.image) $("picture").src = loaded.image;
  tiles.hidden = false;

  const body = $("classes").querySelector("tbody");
  body.replaceChildren();
  const max = Math.max(1, ...Object.values(counts));
  const rows = CLASSES.map((c, i) => [c, counts[c] || 0, COLOURS[i]]).sort((a, b) => b[1] - a[1]);
  for (const [c, n, colour] of rows) {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    const sw = document.createElement("span"); sw.className = "swatch"; sw.style.background = colour;
    name.append(sw, document.createTextNode(NAMES[c]));
    const num = document.createElement("td"); num.className = "num"; num.textContent = String(n);
    const bar = document.createElement("td");
    const meter = document.createElement("span"); meter.className = "meter";
    const fill = document.createElement("span"); fill.style.width = `${(100 * n) / max}%`;
    meter.append(fill); bar.append(meter);
    const tgt = document.createElement("td"); tgt.textContent = inStream.includes(c) ? "yes" : "no: contaminant";
    tr.append(name, num, bar, tgt);
    body.append(tr);
  }
  $("classes").hidden = false;
  $("result-note").hidden = false;
}

start();
