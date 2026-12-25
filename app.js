"use strict";
{
const VERSION = new URL(document.currentScript.src).search;   // ?v=... from index.html, passed on to the worker
// The models are on Hugging Face, at a fixed commit: after an upload, put the new commit here.
const MODELS = "https://huggingface.co/Shunqiang-Feng/BeamFormer/resolve/ad0182820df51de3f6e19a22d0be3efcb38d9aa1/";
const $ = id => document.getElementById(id);
const svgNode = (name, attributes = {}, parent) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const key in attributes) node.setAttribute(key, attributes[key]);
  if (parent) parent.append(node);
  return node;
};
const db = value => 10 * Math.log10(value);

// ---------------------------------------------------------------- playground
const ARRAYS = [["16×16", "16x16"], ["8×8", "8x8"], ["Rings", "rings"]];
const COUNTS = [64, 32];
const SIZES = { "16x16-64": 35.5 };   // MB to download; the other models have 13.6
const state = { array: "16x16", count: 64, phone: { x: 6.3, y: 5.1 }, pillar: { x: 3.4, y: 1.5 } };
const cache = {};
let current = null, shown = null, ready = null, busy = false, dirty = true;

const modelName = () => `${state.array}-${state.count}`;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
const mix = (stops, value) => {
  const t = Math.max(0, Math.min(0.9999, value)) * (stops.length - 1), i = Math.floor(t);
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * (t - i));
};
// Viridis, as in the figures of the paper.
const VIRIDIS = [[68, 1, 84], [71, 45, 123], [59, 82, 139], [44, 114, 142], [33, 145, 140], [40, 174, 128], [94, 201, 98], [173, 220, 48], [253, 231, 37]];

function choices(box, options, key) {
  $(box).replaceChildren(...options.map(([label, value]) => {
    const button = document.createElement("button");
    button.type = "button"; button.textContent = label; button.dataset.value = value;
    button.onclick = () => {
      state[key] = value;
      if (key === "array" && value !== "16x16") state.count = 64;
      choose();
    };
    return button;
  }));
}
choices("arrays", ARRAYS, "array");
choices("beams", COUNTS.map(n => [n, n]), "count");

// Nothing is downloaded before the first click on the start button.
let started = false, wanted = null, turn = 0, worker = null;   // wanted: the model on show or loading; turn: the newest load

function choose() {
  for (const b of $("arrays").children) b.setAttribute("aria-pressed", b.dataset.value === state.array);
  for (const b of $("beams").children) {
    b.setAttribute("aria-pressed", +b.dataset.value === state.count);
    b.disabled = state.array !== "16x16" && +b.dataset.value !== 64;
  }
  $("count2").textContent = state.count;
  const name = modelName();
  $("begin").textContent = `Start demo (${SIZES[name] ?? 13.6} MB)`;
  if (started && name !== wanted) load(name);
}
$("begin").onclick = () => { started = true; load(modelName()); };

async function load(name) {
  const mine = ++turn;
  wanted = name;
  clear();
  $("begin").hidden = true;
  $("status").textContent = "Loading the model";
  try {
    if (!worker) startWorker();
    worker.postMessage({ turn: mine });   // stops the download of the model before
    if (!cache[name]) {
      const response = await fetch(`${MODELS}${name}.json`);
      if (!response.ok) throw new Error(response.status);
      const m = await response.json();
      const directions = m.phis.flatMap(phi => m.thetas.map(theta => vector(theta, phi)));
      // Everything here comes from the file: the choice on the page may have changed during the download.
      cache[name] = { ...m, name, directions, beams: weightedBeams(m.phase, m.gain),
                      all: pointingBeams(m.array, directions), even: pointingBeams(m.array, evenDirections(m.phase.length)) };
    }
  } catch { if (mine === turn) fail(); return; }
  if (mine !== turn) return;
  current = cache[name]; dirty = true;
  worker.postMessage({ turn: mine, url: `${MODELS}${name}.onnx` });
}

// No result of the model before may stay on the page.
function clear() {
  current = ready = shown = null; busy = false; dirty = true;
  for (const id of ["loss", "sweep"]) { $(id).textContent = "–"; $(id).className = ""; }
  for (const id of ["bars", "predicted", "truth"]) $(id).getContext("2d").clearRect(0, 0, $(id).width, $(id).height);
  lobe.removeAttribute("d");
  $("demo").classList.add("empty");
}

function fail(message = "The model could not be loaded. Check your connection.") {
  turn++; wanted = null; started = false;
  worker?.terminate(); worker = null;
  clear();
  $("status").textContent = location.protocol === "file:"
    ? "The model cannot load from a local file. Run “python -m http.server” in this folder and open http://localhost:8000."
    : message;
  $("begin").hidden = false;
}

function startWorker() {
  worker = new Worker("worker.js" + VERSION);
  worker.onerror = () => fail("The model could not start in this browser.");
  worker.onmessage = ({ data }) => {
    if (data.turn !== turn) return;
    if (data.error) fail();
    else if (data.progress) $("status").textContent = `Loading the model: ${(data.progress / 1e6).toFixed(1)}${data.total ? ` of ${(data.total / 1e6).toFixed(1)}` : ""} MB`;
    else if (data.ready) { ready = true; $("status").textContent = ""; dirty = true; }
    else if (busy && data.id === busy.id) {
      shown = { ...busy, spectrum: data.spectrum };
      busy = false; draw();
    }
  };
}

let id = 0;
function step() {
  // One scene at a time; the newest position wins.
  if (dirty && !busy) {
    dirty = false;
    const paths = tracePaths(state.phone, state.pillar), phone = { ...state.phone };
    if (!ready) drawRays({ paths, phone }, null);
    if (current) {
      const rss = measure(current.beams, current.array, paths);
      if (ready) {
        const top = Math.max(...rss);
        busy = { model: current, paths, rss, phone, id: ++id, truth: measure(current.all, current.array, paths), sweep: Math.max(...measure(current.even, current.array, paths)) };
        worker.postMessage({ turn, id, rss: Float32Array.from(rss, v => v / top) });
      } else drawBars(rss);
    }
  }
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- drawing
const room = $("room");
const walls = svgNode("g", {}, room), rays = svgNode("g", {}, room), lobe = svgNode("path", { "fill-opacity": .7 }, room);
svgNode("rect", { x: 0, y: 0, width: ROOM.depth, height: ROOM.width, fill: "none", stroke: css("edge"), "stroke-width": .06 }, walls);
for (let i = 1; i < ROOM.depth; i++) svgNode("path", { d: `M${i} 0V${ROOM.width}`, stroke: css("edge"), "stroke-width": .015, opacity: .22 }, walls);
for (let i = 1; i < ROOM.width; i++) svgNode("path", { d: `M0 ${i}H${ROOM.depth}`, stroke: css("edge"), "stroke-width": .015, opacity: .22 }, walls);
const station = svgNode("g", {}, room);
svgNode("rect", { x: -.2, y: STATION.y - .55, width: .26, height: 1.1, rx: .05, fill: css("device") }, station);
for (let i = 0; i < 6; i++) svgNode("rect", { x: -.1, y: STATION.y - .47 + i * .17, width: .1, height: .09, fill: css("screen") }, station);
const text = (parent, x, y, value) => { const t = svgNode("text", { x, y, fill: css("stage-ink"), "font-size": .27, "text-anchor": "middle" }, parent); t.textContent = value; };
text(room, .75, STATION.y - .72, "Antenna");

function handle(label, key, limits) {
  const g = svgNode("g", { class: "handle", tabindex: 0, role: "slider", "aria-label": `${label} position`, "aria-valuemin": 0, "aria-valuemax": ROOM.depth }, room);
  svgNode("circle", { class: "halo", r: .62, fill: "transparent" }, g);
  if (key === "phone") {
    svgNode("rect", { x: -.17, y: -.3, width: .34, height: .6, rx: .07, fill: css("device") }, g);
    svgNode("rect", { x: -.12, y: -.22, width: .24, height: .42, rx: .02, fill: css("screen") }, g);
    text(g, 0, .62, label);
  } else {
    svgNode("circle", { r: PILLAR, fill: css("pillar") }, g);
    svgNode("circle", { r: PILLAR * .72, fill: css("stage"), "fill-opacity": .35 }, g);
    text(g, 0, .68, label);
  }
  const move = (x, y) => {
    const next = { x: Math.max(limits[0], Math.min(ROOM.depth - .4, x)), y: Math.max(.4, Math.min(ROOM.width - .4, y)) };
    const other = state[key === "phone" ? "pillar" : "phone"];
    if (Math.hypot(next.x - other.x, next.y - other.y) < PILLAR + .3) return;   // the phone cannot be inside the pillar
    state[key] = next;
    g.setAttribute("transform", `translate(${state[key].x} ${state[key].y})`);
    g.setAttribute("aria-valuenow", state[key].x.toFixed(1));
    g.setAttribute("aria-valuetext", `${state[key].x.toFixed(1)} m from the antenna wall, ${state[key].y.toFixed(1)} m from the side wall`);
    dirty = true;
  };
  g.onpointerdown = event => { event.preventDefault(); g.setPointerCapture(event.pointerId); g.focus({ preventScroll: true }); };
  g.onpointermove = event => {
    if (!g.hasPointerCapture(event.pointerId)) return;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(room.getScreenCTM().inverse());
    move(p.x, p.y);
  };
  g.onkeydown = event => {
    const d = { ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, -.15], ArrowDown: [0, .15] }[event.key];
    if (d) { event.preventDefault(); move(state[key].x + d[0], state[key].y + d[1]); }
  };
  move(state[key].x, state[key].y);
}
handle("Pillar", "pillar", [1.2]);
handle("Phone", "phone", [1]);

// The path that the chosen beam follows, if it follows one.
function followed(paths, chosen) {
  const near = p => p.direction[0] * chosen[0] + p.direction[1] * chosen[1] + p.direction[2] * chosen[2];
  const best = paths.reduce((a, b) => near(b) > near(a) ? b : a);
  return near(best) > .98 ? best : null;
}

function drawRays({ paths, phone }, used, color) {
  const strongest = Math.max(...paths.map(p => p.amplitude));
  rays.replaceChildren();
  for (const p of [...paths].sort((a, b) => (a === used) - (b === used))) {
    const on = p === used;
    svgNode("polyline", { points: floorPlan(p, phone).map(q => q.join()).join(" "), fill: "none", "stroke-linejoin": "round",
      stroke: on ? color : css("path"), "stroke-width": on ? .07 : .03,
      opacity: on ? 1 : p.blocked ? .5 : Math.max(.3, p.amplitude / strongest),
      ...(p.blocked ? { "stroke-dasharray": ".12 .12" } : {}) }, rays);
  }
}

// The real pattern of the chosen beam, cut at the height angle it points to.
function drawLobe(model, index) {
  const n = model.array.length, [cx, cy, cz] = model.directions[index], points = [];
  const flat = Math.hypot(cx, cz) || 1;
  for (let angle = -90; angle <= 90; angle += .5) {
    const s = Math.sin(angle * Math.PI / 180), c = Math.cos(angle * Math.PI / 180), d = [s * flat, cy, c * flat];
    let re = 0, im = 0;
    for (let a = 0; a < n; a++) {
      const p = model.array[a], phase = 2 * Math.PI * (p[0] * d[0] + p[1] * d[1] + p[2] * d[2]), o = index * n + a;
      re += model.all.re[o] * Math.cos(phase) - model.all.im[o] * Math.sin(phase);
      im += model.all.re[o] * Math.sin(phase) + model.all.im[o] * Math.cos(phase);
    }
    const r = Math.max(0, 1 + db((re * re + im * im) / n + 1e-9) / 25) * 3.1;
    points.push(`${(STATION.x + r * c).toFixed(3)} ${(STATION.y + r * s).toFixed(3)}`);
  }
  lobe.setAttribute("d", `M${STATION.x} ${STATION.y}L${points.join("L")}Z`);
}

function drawBars(rss) {
  const canvas = $("bars"), width = canvas.clientWidth, height = 56, ratio = devicePixelRatio || 1;
  canvas.width = width * ratio; canvas.height = height * ratio; canvas.style.height = `${height}px`;
  const g = canvas.getContext("2d"), top = Math.max(...rss), w = width / rss.length;
  g.scale(ratio, ratio);
  rss.forEach((value, i) => {
    const h = Math.max(2, value / top * height);
    g.fillStyle = `color-mix(in srgb, ${css("ink")} ${100 * value / top}%, ${css("quiet")})`;
    g.fillRect(i * w, height - h, Math.max(1, w - 1.5), h);
  });
}

function drawDisk(canvas, values, model, index) {
  const size = canvas.width, r = size / 2 - 6, g = canvas.getContext("2d"), image = g.createImageData(size, size);
  const T = model.thetas.length, P = model.phis.length, fov = model.thetas[T - 1] * Math.PI / 180;
  let low = Infinity, high = -Infinity;
  for (const v of values) { if (v < low) low = v; if (v > high) high = v; }
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = (x - size / 2) / r, v = (size / 2 - y) / r, rho = Math.hypot(u, v);
    if (rho > 1) continue;
    const t = rho * (T - 1), p = ((Math.atan2(v, u) / (2 * Math.PI) + 1) % 1) * P;
    const t0 = Math.min(T - 2, Math.floor(t)), p0 = Math.floor(p) % P, p1 = (p0 + 1) % P, a = t - t0, b = p - Math.floor(p);
    const value = (values[p0 * T + t0] * (1 - a) + values[p0 * T + t0 + 1] * a) * (1 - b) + (values[p1 * T + t0] * (1 - a) + values[p1 * T + t0 + 1] * a) * b;
    const o = (y * size + x) * 4;
    [image.data[o], image.data[o + 1], image.data[o + 2]] = mix(VIRIDIS, (value - low) / (high - low));
    image.data[o + 3] = Math.min(1, (1 - rho) * r) * 255;
  }
  g.putImageData(image, 0, 0);
  const rho = (index % T) / (T - 1), phi = model.phis[Math.floor(index / T)] * Math.PI / 180;
  g.beginPath(); g.arc(size / 2 + rho * r * Math.cos(phi), size / 2 - rho * r * Math.sin(phi), 15, 0, 7);
  g.lineWidth = 4; g.strokeStyle = "#fff"; g.stroke();
}

function draw() {
  const { model, truth, spectrum, rss, sweep } = shown;
  $("demo").classList.remove("empty");
  let index = 0, best = 0;
  for (let i = 1; i < spectrum.length; i++) { if (spectrum[i] > spectrum[index]) index = i; if (truth[i] > truth[best]) best = i; }
  drawBars(rss);
  drawDisk($("predicted"), spectrum, model, index);
  drawDisk($("truth"), truth, model, index);
  // The smaller loss is green, the larger red; equal as shown, both are green.
  const losses = [truth[index], sweep].map((gain) => Math.max(0, db(truth[best]) - db(gain)).toFixed(1));
  ["loss", "sweep"].forEach((id, i) => {
    $(id).textContent = `${losses[i]} dB`;
    $(id).className = +losses[i] <= +losses[1 - i] ? "better" : "worse";
  });
  // The beam has the colour of BeamFormer's loss.
  const color = css($("loss").className === "better" ? "good" : "strong");
  drawRays(shown, followed(shown.paths, model.directions[index]), color);
  drawLobe(model, index);
  lobe.setAttribute("fill", color);
}
addEventListener("resize", () => { if (shown) drawBars(shown.rss); });

// ---------------------------------------------------------------- array builder
function rings(spacing) {
  const out = [];
  for (const n of [6, 12, 19, 27]) {
    const r = n * spacing / (2 * Math.PI);
    for (let k = 0; k < n; k++) out.push([r * Math.cos(2 * Math.PI * k / n), r * Math.sin(2 * Math.PI * k / n)]);
  }
  return out;
}
function build() {
  const shape = $("shape").value;
  $("rows").parentElement.hidden = shape !== "grid"; $("cols").parentElement.hidden = shape === "rings";
  // A value that is not allowed gives an error and no configuration, never a corrected value.
  const problems = [];
  for (const [id, name, whole] of [["rows", "Rows", true], ["cols", "Columns", true], ["spacing", "Spacing"], ["fov", "Field of view"]]) {
    const input = $(id), value = input.valueAsNumber;
    const wrong = !input.parentElement.hidden && !(value >= +input.min && value <= +input.max && (!whole || Number.isInteger(value)));
    input.setAttribute("aria-invalid", wrong);
    if (wrong) problems.push(`${name} must be a ${whole ? "whole " : ""}number from ${input.min} to ${input.max}.`);
  }
  $("invalid").textContent = problems.join(" ");
  $("copy-config").disabled = problems.length > 0;
  if (problems.length) {
    $("layout").replaceChildren(); $("facts").hidden = true;
    $("snippet").textContent = "# Correct the values above to get a configuration.";
    return;
  }
  const rows = shape === "grid" ? $("rows").valueAsNumber : 1, cols = $("cols").valueAsNumber;
  const spacing = $("spacing").valueAsNumber, fov = $("fov").valueAsNumber;
  const points = shape === "rings" ? rings(spacing) : Array.from({ length: rows * cols }, (_, i) => [(i % cols) * spacing, Math.floor(i / cols) * spacing]);
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]), wide = Math.max(...xs) - Math.min(...xs), high = Math.max(...ys) - Math.min(...ys);
  const svg = $("layout"), span = Math.max(wide, high, 1), pad = span * .08 + .1;
  svg.setAttribute("viewBox", `${Math.min(...xs) - pad} ${Math.min(...ys) - pad} ${wide + 2 * pad} ${high + 2 * pad}`);
  svg.replaceChildren(...points.map(([x, y]) => svgNode("circle", { cx: x, cy: y, r: Math.min(.17 * spacing + .02, span * .03), fill: css("ink") })));
  // Grating lobes appear once the spacing exceeds 1 / (1 + sin(field of view)).
  const limit = 1 / (1 + Math.sin(fov * Math.PI / 180));
  $("facts").textContent =
    (shape !== "rings" && spacing > limit + 1e-9 ? `With this spacing a beam also points in a second direction within your field of view. Keep it at ${limit.toFixed(2)} or less to avoid that.` : "") +
    (shape === "line" ? " A line cannot tell apart directions at the same angle to it." : "");
  $("facts").hidden = !$("facts").textContent;
  const value = shape === "rings"
    ? `tuple((r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0.0)\n                                     for n in (6, 12, 19, 27) for r in [n * ${spacing} / (2 * math.pi)] for k in range(n))`
    : `rectangular_layout(${rows}, ${cols}, ${spacing})`;
  $("snippet").textContent = `${shape === "rings" ? "import math   # at the top of the file\n\n" : ""}config = SimpleNamespace(\n    bs_array_layout_wavelength=${value},\n    max_theta=${fov},\n    num_beams=64,\n    num_subcarriers=128,\n    subcarrier_spacing_hz=None,\n)`;
}
$("builder").oninput = build;
$("builder").onsubmit = event => event.preventDefault();
build();

for (const button of document.querySelectorAll("[data-copy]")) button.onclick = async () => {
  try { await navigator.clipboard.writeText($(button.dataset.copy).textContent); button.textContent = "Copied"; }
  catch { getSelection().selectAllChildren($(button.dataset.copy)); button.textContent = "Selected"; }
  setTimeout(() => { button.textContent = "Copy"; }, 1500);
};

choose();
step();
}
