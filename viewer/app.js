/* Teacher-study viewer.
 *
 * Loads viewer/data/manifest.json and renders only what the build script
 * found. Anything absent is reported as "not available" rather than filled
 * in: no value on screen is computed here except ones derived step-by-step
 * from a replay's own positions (arrived, stuck, heatmap), and those are
 * labelled as such.
 *
 * Plain ES modules, no build step, no network. Panels share one clock so
 * side-by-side replays stay in step.
 */

const DATA = "data/";
const STUCK_K = 5;          // steps without a cell change before a robot reads as stuck
const TRAIL = 8;            // cells of trail when trails are on
const SPEEDS = [1, 2, 4, 8, 16];

const $ = (sel) => document.querySelector(sel);
const el = (tag, props = {}, kids = []) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const k of [].concat(kids)) node.append(k);
  return node;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/* ------------------------------------------------------------------ state */

const state = {
  manifest: null,
  replays: new Map(),      // id -> trace
  panels: [],              // {id, trace, canvas, nodes, dropped}
  count: 2,
  step: 0,
  maxStep: 0,
  playing: false,
  speed: 2,
  trails: false,
  heat: false,
  goals: false,
  last: 0,
  frac: 0,                 // interpolation fraction between step and step+1
};

/* ------------------------------------------------------------- utilities */

async function getJSON(path) {
  const res = await fetch(DATA + path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

async function getText(path) {
  const res = await fetch(DATA + path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.text();
}

/** Minimal RFC-4180 CSV: handles the quoted "[lo, hi]" interval cells. */
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else quoted = false; }
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (c !== "\r") field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const head = rows.shift();
  return rows.filter((r) => r.length === head.length)
             .map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}

const num = (v) => (v === undefined || v === "" || v === null ? NaN : Number(v));
const fmt = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : "—");

function parseInterval(text) {
  if (!text) return null;
  const m = text.match(/-?\d+(\.\d+)?([eE][-+]?\d+)?/g);
  return m && m.length >= 2 ? [Number(m[0]), Number(m[1])] : null;
}

/** Evenly spaced hues at one lightness, so no robot reads as more important. */
function robotColour(i, n) {
  const dark = document.documentElement.getAttribute("data-theme") === "dark"
    || (!document.documentElement.getAttribute("data-theme")
        && matchMedia("(prefers-color-scheme: dark)").matches);
  return `hsl(${Math.round((360 * i) / Math.max(1, n))} 58% ${dark ? 62 : 42}%)`;
}

/* --------------------------------------------------------- replay helpers */

const posAt = (trace, t) => trace.steps[Math.min(t, trace.steps.length - 1)].positions;

function stuckAt(trace, t, k = STUCK_K) {
  const now = posAt(trace, t);
  const flags = new Array(now.length).fill(false);
  if (t < k) return flags;
  const then = posAt(trace, t - k);
  for (let i = 0; i < now.length; i++) {
    const onGoal = now[i][0] === trace.goals[i][0] && now[i][1] === trace.goals[i][1];
    flags[i] = !onGoal && now[i][0] === then[i][0] && now[i][1] === then[i][1];
  }
  return flags;
}

function arrivedAt(trace, t) {
  const now = posAt(trace, t);
  let n = 0;
  for (let i = 0; i < now.length; i++)
    if (now[i][0] === trace.goals[i][0] && now[i][1] === trace.goals[i][1]) n++;
  return n;
}

/** Cells where some robot was stuck, summed over the whole replay. */
function heatmap(trace) {
  const grid = new Map();
  for (let t = STUCK_K; t < trace.steps.length; t++) {
    const flags = stuckAt(trace, t);
    const pos = posAt(trace, t);
    for (let i = 0; i < flags.length; i++) {
      if (!flags[i]) continue;
      const key = pos[i][0] * 1000 + pos[i][1];
      grid.set(key, (grid.get(key) || 0) + 1);
    }
  }
  return grid;
}

/* ----------------------------------------------------------------- canvas */

function draw(panel) {
  const { canvas, trace } = panel;
  const ctx = canvas.getContext("2d");
  if (!trace) {
    const dpr = devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr; canvas.height = 160 * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, canvas.clientWidth, 160);
    return;
  }
  const { height: H, width: W } = trace.meta;
  const dpr = devicePixelRatio || 1;
  const cw = canvas.clientWidth || 400;
  const cell = Math.max(3, Math.floor(cw / W));
  const pxW = cell * W, pxH = cell * H;

  canvas.width = Math.round(pxW * dpr);
  canvas.height = Math.round(pxH * dpr);
  canvas.style.height = pxH + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // floor
  ctx.fillStyle = css("--cell");
  ctx.fillRect(0, 0, pxW, pxH);

  // faint grid
  if (cell >= 7) {
    ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
    ctx.beginPath();
    for (let c = 1; c < W; c++) { ctx.moveTo(c * cell + 0.5, 0); ctx.lineTo(c * cell + 0.5, pxH); }
    for (let r = 1; r < H; r++) { ctx.moveTo(0, r * cell + 0.5); ctx.lineTo(pxW, r * cell + 0.5); }
    ctx.stroke();
  }

  // shelves / walls
  ctx.fillStyle = css("--wall");
  for (const [r, c] of trace.obstacles) ctx.fillRect(c * cell, r * cell, cell, cell);

  // stuck heatmap
  if (state.heat) {
    if (!panel.heat) panel.heat = heatmap(trace);
    let peak = 0;
    for (const v of panel.heat.values()) peak = Math.max(peak, v);
    for (const [key, v] of panel.heat) {
      const r = Math.floor(key / 1000), c = key % 1000;
      ctx.globalAlpha = 0.14 + 0.5 * (v / (peak || 1));
      ctx.fillStyle = css("--danger");
      ctx.fillRect(c * cell, r * cell, cell, cell);
    }
    ctx.globalAlpha = 1;
  }

  const t = Math.min(state.step, trace.steps.length - 1);
  const nextT = Math.min(t + 1, trace.steps.length - 1);
  const a = posAt(trace, t), b = posAt(trace, nextT);
  const f = t === nextT ? 0 : state.frac;
  const n = a.length;
  const stuck = stuckAt(trace, t);
  const half = cell / 2;

  // trails
  if (state.trails && cell >= 5) {
    ctx.lineWidth = Math.max(1, cell * 0.14);
    for (let i = 0; i < n; i++) {
      ctx.strokeStyle = robotColour(i, n); ctx.globalAlpha = 0.3;
      ctx.beginPath();
      for (let k = Math.max(0, t - TRAIL); k <= t; k++) {
        const p = posAt(trace, k);
        const x = p[i][1] * cell + half, y = p[i][0] * cell + half;
        k === Math.max(0, t - TRAIL) ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  // goal rings, goal lines
  ctx.lineWidth = Math.max(1, cell * 0.1);
  for (let i = 0; i < n; i++) {
    const g = trace.goals[i];
    const gx = g[1] * cell + half, gy = g[0] * cell + half;
    ctx.strokeStyle = robotColour(i, n);
    ctx.globalAlpha = 0.85;
    ctx.beginPath(); ctx.arc(gx, gy, half * 0.52, 0, 7); ctx.stroke();
    if (state.goals) {
      const x = (a[i][1] + (b[i][1] - a[i][1]) * f) * cell + half;
      const y = (a[i][0] + (b[i][0] - a[i][0]) * f) * cell + half;
      ctx.globalAlpha = 0.22;
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(gx, gy); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  // robots
  for (let i = 0; i < n; i++) {
    const x = (a[i][1] + (b[i][1] - a[i][1]) * f) * cell + half;
    const y = (a[i][0] + (b[i][0] - a[i][0]) * f) * cell + half;
    const onGoal = a[i][0] === trace.goals[i][0] && a[i][1] === trace.goals[i][1];
    ctx.fillStyle = robotColour(i, n);
    ctx.globalAlpha = onGoal ? 0.34 : 1;          // arrived robots drawn quieter
    ctx.beginPath(); ctx.arc(x, y, half * 0.42, 0, 7); ctx.fill();
    ctx.globalAlpha = 1;
    if (stuck[i]) {
      ctx.strokeStyle = css("--danger");
      ctx.lineWidth = Math.max(1.2, cell * 0.12);
      ctx.beginPath(); ctx.arc(x, y, half * 0.68, 0, 7); ctx.stroke();
      if (panel.letter && cell >= 11) {
        ctx.fillStyle = css("--danger");
        ctx.font = `600 ${Math.round(cell * 0.6)}px ${css("--mono") || "monospace"}`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(panel.letter, x + cell * 0.75, y - cell * 0.6);
      }
    }
  }
}

/* ----------------------------------------------------------------- panels */

function panelInfo(panel) {
  const { trace, nodes, meta } = panel;
  if (!trace) { nodes.title.textContent = "no replay"; nodes.sub.textContent = ""; nodes.stats.replaceChildren(); return; }
  const t = Math.min(state.step, trace.steps.length - 1);
  const stuck = stuckAt(trace, t).filter(Boolean).length;
  nodes.title.textContent = meta?.model || trace.meta.planner || "replay";
  const teacher = meta?.teacher ? `teacher ${meta.teacher} · ` : "";
  nodes.sub.textContent = `${teacher}${trace.meta.map_name} · ${trace.meta.num_agents} robots · seed ${trace.meta.seed}`;
  nodes.stats.replaceChildren(
    el("span", { innerHTML: `step <b>${t}</b> / ${trace.steps.length - 1}` }),
    el("span", { innerHTML: `arrived <b>${arrivedAt(trace, t)}</b> / ${trace.meta.num_agents}` }),
    el("span", { className: "stuck", innerHTML: `stuck <b>${stuck}</b>` }),
    el("span", { className: "tag", textContent: meta?.source || "" }),
  );
}

function makePanel(index) {
  const title = el("div", { className: "title" });
  const sub = el("div", { className: "sub" });
  const canvas = el("canvas");
  const stats = el("div", { className: "panel-stats" });
  const pick = el("select");
  pick.addEventListener("change", () => loadInto(index, pick.value));

  const root = el("div", { className: "panel" }, [
    el("div", { className: "panel-head" }, [title, sub]),
    canvas, stats,
    el("div", { className: "panel-pick" }, [pick]),
  ]);

  root.addEventListener("dragover", (e) => { e.preventDefault(); root.classList.add("drop"); });
  root.addEventListener("dragleave", () => root.classList.remove("drop"));
  root.addEventListener("drop", async (e) => {
    e.preventDefault(); root.classList.remove("drop");
    const file = e.dataTransfer.files[0];
    if (!file) return;
    try {
      const trace = JSON.parse(await file.text());
      if (!trace.steps || !trace.goals) throw new Error("not a replay trace");
      const panel = state.panels[index];
      panel.trace = trace; panel.heat = null;
      panel.meta = { model: file.name.replace(/\.json$/, ""), source: `dropped: ${file.name}` };
      recomputeMax(); render();
    } catch (err) { alert(`Could not read ${file.name}: ${err.message}`); }
  });

  return { root, canvas, nodes: { title, sub, stats, pick }, trace: null, meta: null, heat: null, letter: null };
}

async function loadReplay(id) {
  if (state.replays.has(id)) return state.replays.get(id);
  const meta = state.manifest.replays.find((r) => r.id === id);
  if (!meta) return null;
  const trace = await getJSON(meta.file);
  state.replays.set(id, trace);
  return trace;
}

async function loadInto(index, id) {
  const panel = state.panels[index];
  if (!panel) return;
  const meta = state.manifest.replays.find((r) => r.id === id);
  panel.trace = id ? await loadReplay(id) : null;
  panel.meta = meta || null;
  panel.letter = meta?.failure_letter || null;
  panel.heat = null;
  if (panel.nodes.pick.value !== id) panel.nodes.pick.value = id;
  recomputeMax(); render();
}

function recomputeMax() {
  state.maxStep = Math.max(0, ...state.panels.map((p) => (p.trace ? p.trace.steps.length - 1 : 0)));
  const scrub = $("#scrub");
  scrub.max = String(state.maxStep);
  if (state.step > state.maxStep) state.step = state.maxStep;
}

function buildPanels(n) {
  state.count = n;
  const host = $("#panels");
  host.dataset.n = String(n);
  const options = state.manifest.replays.map((r) =>
    el("option", { value: r.id, textContent: `${r.model || "?"} — ${r.map_name} ${r.num_agents}a seed ${r.seed}${r.failure_label ? " · " + r.failure_label : ""}` }));
  while (state.panels.length < n) {
    const panel = makePanel(state.panels.length);
    panel.nodes.pick.append(el("option", { value: "", textContent: "— none —" }),
                            ...options.map((o) => o.cloneNode(true)));
    state.panels.push(panel);
  }
  host.replaceChildren(...state.panels.slice(0, n).map((p) => p.root));
  state.panels.length = Math.max(state.panels.length, n);
  recomputeMax(); render();
}

async function loadScene(sceneId) {
  const scene = state.manifest.scenes.find((s) => s.id === sceneId);
  if (!scene) return;
  const n = Math.min(3, Math.max(1, scene.replays.length));
  buildPanels(n);
  $("#panelcount").querySelectorAll("button").forEach((b) =>
    b.setAttribute("aria-pressed", String(Number(b.dataset.n) === n)));
  for (let i = 0; i < n; i++) await loadInto(i, scene.replays[i]);
  for (let i = n; i < state.panels.length; i++) state.panels[i].trace = null;
  const inst = scene.instance;
  $("#scene-note").textContent =
    `${scene.note}  —  ${inst.map_name}, ${inst.num_agents} robots, seed ${inst.seed}. `
    + `Sources: ${scene.replays.map((r) => state.manifest.replays.find((x) => x.id === r)?.source).join("  ")}`;
  state.step = 0; render();
}

/* ------------------------------------------------------------------ clock */

function tick(now) {
  requestAnimationFrame(tick);
  if (!state.playing) { state.last = now; return; }
  const dt = (now - state.last) / 1000;
  state.last = now;
  state.frac += dt * state.speed;
  while (state.frac >= 1) {
    state.frac -= 1;
    if (state.step < state.maxStep) state.step++;
    else { state.playing = false; state.frac = 0; $("#play").textContent = "Play"; break; }
  }
  render();
}

function render() {
  for (const panel of state.panels.slice(0, state.count)) { draw(panel); panelInfo(panel); }
  $("#scrub").value = String(state.step);
  $("#stepout").textContent = `${state.step} / ${state.maxStep}`;
}

/* ------------------------------------------------------- results + charts */

function svgChart({ points, xLabel, yLabel, source }) {
  const W = 420, H = 280, L = 56, B = 48, T = 14, R = 16;
  const xs = points.flatMap((p) => [p.x, p.xlo ?? p.x, p.xhi ?? p.x]);
  const ys = points.flatMap((p) => [p.y, p.ylo ?? p.y, p.yhi ?? p.y]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1;
  const y0 = Math.min(0, ...ys), y1 = Math.max(...ys) || 1;
  const padX = (x1 - x0) * 0.15 || 0.001, padY = (y1 - y0) * 0.15 || 0.001;
  const sx = (v) => L + ((v - (x0 - padX)) / ((x1 + padX) - (x0 - padX))) * (W - L - R);
  const sy = (v) => H - B - ((v - (y0 - padY)) / ((y1 + padY) - (y0 - padY))) * (H - B - T);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", "100%");
  svg.setAttribute("role", "img");
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    svg.append(node); return node;
  };
  add("line", { class: "axis", x1: L, y1: H - B, x2: W - R, y2: H - B });
  add("line", { class: "axis", x1: L, y1: T, x2: L, y2: H - B });
  for (let i = 0; i <= 4; i++) {
    const vx = (x0 - padX) + (i / 4) * ((x1 + padX) - (x0 - padX));
    const vy = (y0 - padY) + (i / 4) * ((y1 + padY) - (y0 - padY));
    add("text", { x: sx(vx), y: H - B + 14, "text-anchor": "middle" }, vx.toFixed(vx < 0.1 ? 4 : 2));
    add("text", { x: L - 6, y: sy(vy) + 3, "text-anchor": "end" }, vy.toFixed(2));
  }
  add("text", { class: "lbl", x: (L + W - R) / 2, y: H - 8, "text-anchor": "middle" }, xLabel);
  const yl = add("text", { class: "lbl", x: 12, y: (T + H - B) / 2, "text-anchor": "middle" }, yLabel);
  yl.setAttribute("transform", `rotate(-90 12 ${(T + H - B) / 2})`);
  for (const p of points) {
    if (p.xlo !== undefined) add("line", { class: "whisker", x1: sx(p.xlo), y1: sy(p.y), x2: sx(p.xhi), y2: sy(p.y) });
    if (p.ylo !== undefined) add("line", { class: "whisker", x1: sx(p.x), y1: sy(p.ylo), x2: sx(p.x), y2: sy(p.yhi) });
    add("circle", { class: "dot", cx: sx(p.x), cy: sy(p.y), r: 4 });
    add("text", { class: "lbl", x: sx(p.x) + 8, y: sy(p.y) - 7 }, p.label);
  }
  const wrap = el("div", {}, [svg]);
  wrap.append(el("p", { className: "source", textContent: source }));
  return wrap;
}

const notAvailable = (what, where) =>
  el("p", { className: "source", textContent: `not available — ${what} (${where})` });

async function buildResults() {
  const host = $("#cmp");
  const res = state.manifest.results;
  const pick = res.comparison_four || res.comparison;
  if (!pick) { host.replaceChildren(notAvailable("comparison table", "results/comparison.csv")); }
  else {
    const rows = parseCSV(await getText(pick.file));
    const table = el("table");
    table.append(el("caption", { textContent:
      "95% intervals bootstrap over maps. Primary sets shaded; warehouse is at ceiling, puzzles are 2–4 robots (out of training range)." }));
    const head = el("tr");
    for (const h of ["eval set", "model", "n", "CSR", "CSR 95%", "ISR", "ISR 95%"])
      head.append(el("th", { textContent: h, className: h.includes("CSR") || h.includes("ISR") || h === "n" ? "num" : "" }));
    table.append(el("thead", {}, head));
    const body = el("tbody");
    for (const r of rows) {
      const primary = r.eval_set === "01-random" || r.eval_set === "02-mazes";
      const note = r.eval_set === "03-warehouse" ? " at ceiling"
                 : r.eval_set === "05-puzzles" ? " 2–4 robots" : "";
      const tr = el("tr", { className: primary ? "primary" : "" });
      tr.append(el("td", {}, [r.eval_set, note ? el("span", { className: "tag", textContent: note.trim() }) : ""]));
      tr.append(el("td", { textContent: r.model }));
      tr.append(el("td", { className: "num", textContent: r.n }));
      tr.append(el("td", { className: "num", textContent: fmt(num(r.CSR)) }));
      tr.append(el("td", { className: "num", textContent: (parseInterval(r.CSR_ci) || []).map((v) => v.toFixed(3)).join(" – ") || "—" }));
      tr.append(el("td", { className: "num", textContent: fmt(num(r.ISR)) }));
      tr.append(el("td", { className: "num", textContent: (parseInterval(r.ISR_ci) || []).map((v) => v.toFixed(3)).join(" – ") || "—" }));
      body.append(tr);
    }
    table.append(body);
    host.replaceChildren(table, el("p", { className: "source", textContent: `source: ${pick.source}` }));
  }

  // student CSR = mean of the two primary sets, from the same comparison file
  const studentCSR = new Map();
  if (pick) {
    const rows = parseCSV(await getText(pick.file));
    const acc = new Map();
    for (const r of rows) {
      if (r.eval_set !== "01-random" && r.eval_set !== "02-mazes") continue;
      if (!r.model.startsWith("student-")) continue;
      const teacher = r.model.replace(/^student-/, "").replace(/-seed1$/, "");
      if (/-seed1$/.test(r.model)) continue;
      const bucket = acc.get(teacher) || [];
      bucket.push(num(r.CSR)); acc.set(teacher, bucket);
    }
    for (const [k, v] of acc) studentCSR.set(k, v.reduce((a, b) => a + b, 0) / v.length);
  }

  // chart 1: teacher quality vs student CSR
  const c1 = $("#chart1");
  if (!state.manifest.results.teacher_quality || !studentCSR.size) {
    c1.replaceChildren(notAvailable("teacher quality or student CSR",
      "results/stage2/teacher_quality_full.json + comparison table"));
  } else {
    const q = await getJSON(state.manifest.results.teacher_quality.file);
    const points = [];
    for (const [teacher, v] of Object.entries(q.per_teacher || {})) {
      const y = studentCSR.get(teacher);
      if (!Number.isFinite(y)) continue;
      const ci = v.ci95 || {};
      const lo = Array.isArray(ci) ? ci[0] : ci.low, hi = Array.isArray(ci) ? ci[1] : ci.high;
      points.push({ label: teacher, x: v.soc_over_bound_shared, y,
                    xlo: Number.isFinite(lo) ? lo : undefined, xhi: Number.isFinite(hi) ? hi : undefined });
    }
    c1.replaceChildren(points.length
      ? svgChart({ points, xLabel: "teacher SoC / lower bound (shared puzzles, lower = better)",
                   yLabel: "student CSR (mean of random, mazes)",
                   source: `sources: ${state.manifest.results.teacher_quality.source} · ${pick.source}` })
      : notAvailable("no teacher matched a student", "comparison table"));
  }

  // chart 2: unexplained moves vs student CSR
  const c2 = $("#chart2");
  const un = state.manifest.results.unexplained_vs_student || state.manifest.results.unexplained;
  if (!un) {
    c2.replaceChildren(notAvailable("unexplained-move results",
      "results/unexplained*/ — not on this branch; merge reia/unexplained-moves"));
  } else {
    const rows = parseCSV(await getText(un.file));
    const points = rows.map((r) => ({
      label: r.teacher,
      x: num(r.unexplained),
      xlo: Number.isFinite(num(r.unexplained_ci_low)) ? num(r.unexplained_ci_low) : undefined,
      xhi: Number.isFinite(num(r.unexplained_ci_high)) ? num(r.unexplained_ci_high) : undefined,
      y: Number.isFinite(num(r.csr)) ? num(r.csr) : studentCSR.get(r.teacher),
      ylo: Number.isFinite(num(r.csr_ci_low)) ? num(r.csr_ci_low) : undefined,
      yhi: Number.isFinite(num(r.csr_ci_high)) ? num(r.csr_ci_high) : undefined,
    })).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    c2.replaceChildren(points.length
      ? svgChart({ points, xLabel: "unexplained teacher moves (share of lessons)",
                   yLabel: "student CSR (mean of random, mazes)", source: `source: ${un.source}` })
      : notAvailable("unexplained-move table had no usable rows", un.source));
  }
}

/* ----------------------------------------------------------- failure view */

const FAIL_ORDER = ["deadlock", "goal_blocking", "head_on", "back_and_forth", "other"];

async function buildFailures() {
  const host = $("#fail");
  const src = state.manifest.results.failure_counts;
  if (!src) { host.replaceChildren(notAvailable("failure counts", "results/stage6/failure_analysis/counts.json")); }
  else {
    const counts = await getJSON(src.file);
    const hue = (i) => `hsl(${[6, 32, 200, 265, 220][i]} ${[62, 70, 30, 28, 8][i]}% ${[48, 46, 48, 52, 58]}%)`;
    const colours = ["var(--danger)", "var(--accent)", "hsl(205 42% 48%)", "hsl(265 26% 54%)", "var(--ink-3)"];
    const wrap = el("div", { className: "bars" });
    const peak = Math.max(...Object.values(counts).map((c) => Object.values(c).reduce((a, b) => a + b, 0)));
    for (const [key, c] of Object.entries(counts)) {
      const total = Object.values(c).reduce((a, b) => a + b, 0);
      const track = el("div", { className: "track", style: `width:${(total / peak) * 100}%` });
      FAIL_ORDER.forEach((label, i) => {
        const v = c[label] || 0;
        if (!v) return;
        track.append(el("div", { className: "seg", title: `${label}: ${v}`,
          style: `width:${(v / total) * 100}%;background:${colours[i]}` }));
      });
      wrap.append(el("div", { className: "barrow" }, [
        el("div", { className: "mono", textContent: `${key}  ${total}` }), track]));
    }
    const legend = el("div", { className: "legend" },
      FAIL_ORDER.map((label, i) => el("span", {}, [
        el("i", { style: `background:${colours[i]}` }), label.replace(/_/g, " ")])));
    host.replaceChildren(wrap, legend,
      el("p", { className: "source", textContent: `source: ${src.source}` }));
  }

  const host2 = $("#exemplars");
  const scenes = state.manifest.scenes.filter((s) => s.id.startsWith("failure-"));
  host2.replaceChildren(...(scenes.length ? scenes.map((s) =>
    el("button", { className: "btn", type: "button", textContent: s.title,
      onclick: () => { showView("replay"); $("#scene").value = s.id; loadScene(s.id); } }))
    : [notAvailable("no failure exemplar scenes were built", "viewer/data/manifest.json")]));
}

/* ------------------------------------------------------------------- shell */

function showView(name) {
  for (const key of ["replay", "results", "failures"]) {
    $(`#view-${key}`).hidden = key !== name;
    $(`#tab-${key}`).setAttribute("aria-selected", String(key === name));
  }
  if (name === "replay") render();
}

async function recordScene() {
  const button = $("#record");
  if (!window.MediaRecorder) { alert("This browser has no MediaRecorder."); return; }
  const panels = state.panels.slice(0, state.count).filter((p) => p.trace);
  if (!panels.length) return;
  const gap = 12;
  const w = panels.reduce((a, p) => a + p.canvas.width, 0) + gap * (panels.length - 1);
  const h = Math.max(...panels.map((p) => p.canvas.height));
  const out = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const ctx = out.getContext("2d");
  const type = ["video/mp4", "video/webm;codecs=vp9", "video/webm"]
    .find((t) => MediaRecorder.isTypeSupported(t)) || "";
  const rec = new MediaRecorder(out.captureStream(30), type ? { mimeType: type } : undefined);
  const chunks = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = () => {
    const blob = new Blob(chunks, { type: rec.mimeType || "video/webm" });
    const a = el("a", { href: URL.createObjectURL(blob), download:
      `scene.${(rec.mimeType || "webm").includes("mp4") ? "mp4" : "webm"}` });
    document.body.append(a); a.click(); a.remove();
    button.textContent = "Record"; button.disabled = false;
  };
  button.textContent = "Recording…"; button.disabled = true;
  state.step = 0; state.frac = 0; state.playing = true; $("#play").textContent = "Pause";
  rec.start();
  const paint = () => {
    ctx.fillStyle = css("--bg"); ctx.fillRect(0, 0, w, h);
    let x = 0;
    for (const p of panels) { ctx.drawImage(p.canvas, x, 0); x += p.canvas.width + gap; }
    if (state.playing) requestAnimationFrame(paint); else rec.stop();
  };
  requestAnimationFrame(paint);
}

function wire() {
  $("#play").onclick = () => {
    state.playing = !state.playing;
    if (state.playing && state.step >= state.maxStep) { state.step = 0; state.frac = 0; }
    $("#play").textContent = state.playing ? "Pause" : "Play";
  };
  const stepBy = (d) => { state.playing = false; $("#play").textContent = "Play";
    state.frac = 0; state.step = Math.min(state.maxStep, Math.max(0, state.step + d)); render(); };
  $("#back").onclick = () => stepBy(-1);
  $("#fwd").onclick = () => stepBy(1);
  $("#home").onclick = () => { state.step = 0; state.frac = 0; render(); };
  $("#scrub").oninput = (e) => { state.playing = false; $("#play").textContent = "Play";
    state.frac = 0; state.step = Number(e.target.value); render(); };

  const speed = $("#speed");
  speed.replaceChildren(...SPEEDS.map((s) => {
    const b = el("button", { className: "btn", type: "button", textContent: String(s) });
    b.setAttribute("aria-pressed", String(s === state.speed));
    b.onclick = () => { state.speed = s;
      speed.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); };
    return b;
  }));

  const pc = $("#panelcount");
  pc.replaceChildren(...[1, 2, 3].map((n) => {
    const b = el("button", { className: "btn", type: "button", textContent: String(n) });
    b.dataset.n = String(n);
    b.setAttribute("aria-pressed", String(n === state.count));
    b.onclick = () => { buildPanels(n);
      pc.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); };
    return b;
  }));

  for (const [id, key] of [["#t-trails", "trails"], ["#t-heat", "heat"], ["#t-goals", "goals"]]) {
    $(id).onclick = (e) => { state[key] = !state[key];
      e.currentTarget.setAttribute("aria-pressed", String(state[key]));
      if (key === "heat") for (const p of state.panels) p.heat = null;
      render(); };
  }

  $("#scene").onchange = (e) => loadScene(e.target.value);
  $("#record").onclick = recordScene;
  $("#full").onclick = () => (document.fullscreenElement
    ? document.exitFullscreen() : document.documentElement.requestFullscreen());
  $("#theme").onclick = () => {
    const now = document.documentElement.getAttribute("data-theme");
    const dark = now ? now === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.setAttribute("data-theme", dark ? "light" : "dark");
    render();
  };
  for (const key of ["replay", "results", "failures"]) $(`#tab-${key}`).onclick = () => showView(key);

  addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    const map = { " ": () => $("#play").click(), ArrowLeft: () => stepBy(-1), ArrowRight: () => stepBy(1),
                  Home: () => $("#home").click(), f: () => $("#full").click(), F: () => $("#full").click(),
                  1: () => buildPanels(1), 2: () => buildPanels(2), 3: () => buildPanels(3) };
    const fn = map[e.key];
    if (fn) { e.preventDefault(); fn(); }
  });
  addEventListener("resize", render);
}

async function main() {
  wire();
  try {
    state.manifest = await getJSON("manifest.json");
  } catch (err) {
    $("#panels").replaceChildren(el("p", { className: "empty",
      textContent: "viewer/data/manifest.json not found — run: python scripts/build_viewer_data.py" }));
    return;
  }
  const picker = $("#scene");
  picker.replaceChildren(...state.manifest.scenes.map((s) =>
    el("option", { value: s.id, textContent: s.title })));
  buildPanels(2);
  if (state.manifest.scenes.length) await loadScene(state.manifest.scenes[0].id);
  await buildResults();
  await buildFailures();
  requestAnimationFrame(tick);
}

main();
