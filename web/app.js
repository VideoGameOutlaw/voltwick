// Replays results computed by the Voltwick simulator: netlist, waveforms, Bode plots, convergence logs.
import { COLORS, Plot, eng } from "./plot.js";

const $ = (id) => document.getElementById(id);
let examples = [];
let plots = [];

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const kid of kids) e.append(kid);
  return e;
}

// ---------------------------------------------------------------- netlist
function highlightLine(line, first) {
  const span = (cls, text) => el("span", { class: cls, text });
  if (first) return [span("tok-title", line)];
  const trimmed = line.trimStart();
  if (trimmed.startsWith("*")) return [span("tok-comment", line)];
  const out = [];
  const re = /(\{[^}]*\}|'[^']*')|(;.*$)|(\s+)|([^\s(),=]+)|([(),=])/g;
  let m;
  let index = 0;
  while ((m = re.exec(line))) {
    const [tok, expr, comment, ws, word, punct] = m;
    if (expr) out.push(span("tok-expr", tok));
    else if (comment) out.push(span("tok-comment", tok));
    else if (ws) out.push(document.createTextNode(tok));
    else if (punct) out.push(span("tok-punct", tok));
    else if (word) {
      let cls = "";
      if (index === 0 && word.startsWith(".")) cls = "tok-dot";
      else if (index === 0 && word.startsWith("+")) cls = "tok-punct";
      else if (index === 0) cls = "tok-el tok-el-" + word[0].toLowerCase();
      else if (/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?(meg|mil|[tgkmunpfa])?[a-z]*$/i.test(word)) cls = "tok-num";
      else if (/^(dc|ac|pulse|sin|pwl|uic|params:|dec|oct|lin)$/i.test(word)) cls = "tok-kw";
      out.push(cls ? span(cls, word) : document.createTextNode(word));
      index++;
    }
  }
  return out;
}

function renderNetlist(ex) {
  const pre = $("netlist");
  pre.textContent = "";
  const add = (text, label) => {
    if (label) pre.append(el("span", { class: "tok-file", text: `--- ${label} ---\n` }));
    text.replace(/\n$/, "").split("\n").forEach((line, i) => {
      pre.append(...highlightLine(line, i === 0 && !label), "\n");
    });
  };
  add(ex.netlist);
  for (const [name, text] of Object.entries(ex.includes)) add(text, name);
}

// ---------------------------------------------------------------- results
const KIND_LABEL = { op: "Operating point", dc: "DC sweep", tran: "Transient", ac: "AC (Bode)" };

function renderTabs(ex) {
  const tabs = $("tabs");
  tabs.textContent = "";
  const items = ex.analyses.map((a, i) => ({ label: KIND_LABEL[a.kind], render: () => renderAnalysis(a), i }));
  items.push({ label: "Convergence log", render: () => renderLog(ex), i: items.length });
  items.forEach((it) => {
    const b = el("button", { role: "tab", type: "button", text: it.label, "aria-selected": "false" });
    b.addEventListener("click", () => select(it.i));
    tabs.append(b);
  });
  function select(i) {
    [...tabs.children].forEach((b, k) => b.setAttribute("aria-selected", String(k === i)));
    $("panel").textContent = "";
    plots = [];
    items[i].render();
  }
  select(0);
}

function seriesToggles(plot, container) {
  const box = el("div", { class: "toggles" });
  plot.series.forEach((s) => {
    const id = "s-" + Math.random().toString(36).slice(2);
    const cb = el("input", { type: "checkbox", id });
    cb.checked = !s.hidden;
    cb.addEventListener("change", () => {
      s.hidden = !cb.checked;
      plot.draw();
    });
    const lab = el("label", { for: id }, cb, el("span", { class: "swatch", style: `background:${s.color}` }), s.name);
    box.append(lab);
  });
  container.append(box);
}

function plotBlock(title, series, opts) {
  const panel = $("panel");
  const wrap = el("figure", { class: "plot" });
  const canvas = el("canvas", { role: "img", "aria-label": title });
  const readout = el("div", { class: "readout", "aria-live": "polite" });
  const controls = el("div", { class: "controls" });
  const zin = el("button", { type: "button", text: "Zoom in" });
  const zout = el("button", { type: "button", text: "Zoom out" });
  const reset = el("button", { type: "button", text: "Reset" });
  const clear = el("button", { type: "button", text: "Clear cursors" });
  controls.append(zin, zout, reset, clear);
  wrap.append(el("figcaption", { text: title }), canvas, controls, readout);
  panel.append(wrap);
  const plot = new Plot(canvas, {
    ...opts,
    series,
    onCursor: (cs) => {
      readout.textContent = "";
      if (!cs.length) return;
      const rows = cs.map((c, k) => {
        const vals = series.filter((s) => !s.hidden).map((s) => `${s.name} = ${eng(plot.valueAt(s, c), s.unit || "", 4)}`);
        return `${k === 0 ? "A" : "B"}: ${eng(c, opts.xunit, 4)}  ${vals.join(", ")}`;
      });
      if (cs.length === 2) {
        const dx = Math.abs(cs[1] - cs[0]);
        rows.push(`B - A: ${eng(dx, opts.xunit, 4)}` + (opts.xunit === "s" && dx > 0 ? ` (1/dt = ${eng(1 / dx, "Hz", 4)})` : ""));
      }
      for (const r of rows) readout.append(el("div", { text: r }));
    },
  });
  zin.addEventListener("click", () => plot.zoom(0.5));
  zout.addEventListener("click", () => plot.zoom(2));
  reset.addEventListener("click", () => plot.reset());
  clear.addEventListener("click", () => plot.clearCursors());
  seriesToggles(plot, wrap);
  plots.push(plot);
  return plot;
}

function unitOf(name) {
  return name.includes("i(") ? "A" : name.startsWith("ph(") ? "deg" : name.startsWith("db(") ? "dB" : "V";
}

function renderAnalysis(a) {
  const panel = $("panel");
  if (a.kind === "op") {
    const table = el("table", { class: "op" });
    table.append(el("tr", {}, el("th", { text: "Unknown" }), el("th", { text: "Value" })));
    a.columns.forEach((name, i) => {
      table.append(el("tr", {}, el("td", { text: name }), el("td", { text: eng(a.data[i][0], unitOf(name), 5) })));
    });
    panel.append(table);
    return;
  }
  const x = a.data[0];
  const names = a.columns.slice(1);
  if (a.kind === "ac") {
    const mags = [], phases = [];
    names.forEach((n, i) => {
      const s = { name: n.slice(3, -1), x, y: a.data[i + 1], color: "", unit: unitOf(n) };
      (n.startsWith("db(") ? mags : phases).push(s);
    });
    mags.forEach((s, k) => (s.color = COLORS[k % COLORS.length]));
    phases.forEach((s, k) => (s.color = COLORS[k % COLORS.length]));
    // Show node voltages by default; branch currents are one checkbox away. Nodes with no AC
    // response at all (the CSV writes -400 dB for an exact zero) would squash the scale, so they
    // start hidden too.
    const silent = new Set(mags.filter((s) => s.y.every((v) => v <= -400)).map((s) => s.name));
    const showFirst = (list) => list.forEach((s) => (s.hidden = s.name.startsWith("i(") || silent.has(s.name)));
    showFirst(mags);
    showFirst(phases);
    plotBlock("Magnitude (dB)", mags, { logx: true, xunit: "Hz" });
    plotBlock("Phase (degrees)", phases, { logx: true, xunit: "Hz" });
    return;
  }
  const xunit = a.kind === "tran" ? "s" : a.columns[0].startsWith("i") ? "A" : "V";
  const series = names
    .filter((n) => !(a.kind === "dc" && n === a.columns[0]))
    .map((n, k) => ({ name: n, x, y: a.data[a.columns.indexOf(n)], color: COLORS[k % COLORS.length], unit: unitOf(n) }));
  const volts = series.filter((s) => s.unit === "V");
  const amps = series.filter((s) => s.unit === "A");
  if (volts.length) plotBlock(a.kind === "tran" ? "Voltages vs time" : `Voltages vs ${a.columns[0]}`, volts, { xunit });
  if (amps.length) plotBlock(a.kind === "tran" ? "Currents vs time" : `Currents vs ${a.columns[0]}`, amps, { xunit });
}

// ---------------------------------------------------------------- convergence log
function renderLog(ex) {
  const panel = $("panel");
  let shownOp = "";
  ex.analyses.forEach((a) => {
    const sec = el("section", { class: "log" });
    sec.append(el("h3", { text: KIND_LABEL[a.kind] }));
    const log = a.log;
    const op = a.kind === "op" ? log : log.op;
    const opKey = op ? JSON.stringify(op) : "";
    if (op && op.attempts && opKey === shownOp) {
      sec.append(el("p", { text: "Same operating point as above, solved again for this analysis with the same iterations." }));
    } else if (op && op.attempts) {
      shownOp = opKey;
      sec.append(el("p", { text: `Operating point solved by ${op.strategy === "direct" ? "direct Newton-Raphson" : op.strategy + " stepping"}.` }));
      for (const at of op.attempts) {
        const t = el("table", { class: "hist" });
        t.append(el("caption", { text: `${at.strategy}: ${at.converged ? "converged" : "failed"} after ${at.iterations || at.history.length} iterations` }));
        t.append(el("tr", {}, el("th", { text: "#" }), el("th", { text: "Worst unknown" }), el("th", { text: "Step" }), el("th", { text: "Limiting" })));
        at.history.slice(0, 40).forEach((h) => {
          t.append(el("tr", {}, el("td", { text: String(h.iter) }), el("td", { text: h.worst || "all in tolerance" }), el("td", { text: eng(h.delta, "", 3) }), el("td", { text: (h.limited || []).join(" ") || "-" })));
        });
        sec.append(el("div", { class: "scroll" }, t));
      }
    }
    if (a.kind === "tran") {
      const n = log.newton_per_step;
      const mean = n.reduce((s, v) => s + v, 0) / n.length;
      sec.append(el("p", { text: `${log.accepted} steps accepted, ${log.rejected_lte} rejected by truncation error, ${log.rejected_newton} by Newton failure. ${mean.toFixed(2)} Newton iterations per step (${log.method}).` }));
      panel.append(sec);
      const t = a.data[0];
      const times = t.slice(1, log.h.length + 1);
      plotBlock("Step size h (s) vs time", [{ name: "h", x: times, y: log.h, color: COLORS[0], unit: "s" }], { xunit: "s" });
      plotBlock("Newton iterations per step", [{ name: "iterations", x: times, y: n, color: COLORS[1], unit: "" }], { xunit: "s" });
      return;
    }
    if (a.kind === "dc") {
      sec.append(el("p", { text: `${log.points} sweep points, ${log.total_iterations} Newton iterations in total (each point starts from the previous solution).` }));
      panel.append(sec);
      plotBlock("Newton iterations per sweep point", [{ name: "iterations", x: a.data[0].slice(0, log.newton_per_point.length), y: log.newton_per_point, color: COLORS[1], unit: "" }], { xunit: "V" });
      return;
    }
    if (a.kind === "ac") sec.append(el("p", { text: `${log.points} frequencies, each one complex sparse LU solve around the operating point.` }));
    panel.append(sec);
  });
}

// ---------------------------------------------------------------- wiring
function show(i) {
  const ex = examples[i];
  $("summary").textContent = `${ex.title}. ${ex.unknowns} unknowns, simulated in ${ex.seconds} s of pure Python.`;
  renderNetlist(ex);
  renderTabs(ex);
}

async function main() {
  const res = await fetch("examples.json");
  examples = await res.json();
  const sel = $("example");
  examples.forEach((ex, i) => sel.append(el("option", { value: String(i), text: ex.label })));
  sel.addEventListener("change", () => show(Number(sel.value)));
  show(0);
  let pending = 0;
  window.addEventListener("resize", () => {
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(() => plots.forEach((p) => p.draw()));
  });
}

main();
