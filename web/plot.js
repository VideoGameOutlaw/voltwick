// Canvas 2D line plot with drag-to-zoom, two measurement cursors and a log-x option.

const PREFIX = [
  [1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"], [1, ""], [1e-3, "m"],
  [1e-6, "u"], [1e-9, "n"], [1e-12, "p"], [1e-15, "f"],
];

export function eng(v, unit = "", digits = 3) {
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return "0" + (unit ? " " + unit : "");
  const a = Math.abs(v);
  for (const [scale, p] of PREFIX) {
    if (a >= scale * 0.9995) {
      return (v / scale).toPrecision(digits).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "") + (unit || p ? " " + p + unit : "");
    }
  }
  return v.toExponential(digits - 1) + (unit ? " " + unit : "");
}

export const COLORS = ["#1f6feb", "#d1495b", "#2a9d8f", "#e09f3e", "#7b2cbf", "#3d405b", "#b5179e", "#6a994e"];

function niceTicks(lo, hi, count) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  return out;
}

function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    const v = Math.pow(10, e);
    if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
  }
  return out;
}

export class Plot {
  constructor(canvas, opts) {
    this.canvas = canvas;
    this.opts = opts;
    this.series = opts.series;
    this.cursors = [];
    this.view = null;
    this.drag = null;
    const xs = this.series[0].x;
    this.full = [xs[0], xs[xs.length - 1]];
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", (e) => this.up(e));
    canvas.addEventListener("dblclick", () => this.reset());
    this.draw();
  }

  get range() {
    return this.view || this.full;
  }

  tx(x) {
    return this.opts.logx ? Math.log10(x) : x;
  }

  inv(u) {
    return this.opts.logx ? Math.pow(10, u) : u;
  }

  layout() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    const left = w < 420 ? 46 : 60;
    return { dpr, w, h, l: left, r: w - 10, t: 10, b: h - 28 };
  }

  px(e) {
    const rect = this.canvas.getBoundingClientRect();
    return e.clientX - rect.left;
  }

  xAt(px, L) {
    const [x0, x1] = this.range;
    const u0 = this.tx(x0), u1 = this.tx(x1);
    return this.inv(u0 + ((px - L.l) / (L.r - L.l)) * (u1 - u0));
  }

  down(e) {
    this.canvas.setPointerCapture(e.pointerId);
    this.drag = { start: this.px(e), now: this.px(e) };
  }

  move(e) {
    if (!this.drag) return;
    this.drag.now = this.px(e);
    this.draw();
  }

  up(e) {
    if (!this.drag) return;
    const L = this.layout();
    const a = Math.max(L.l, Math.min(this.drag.start, this.drag.now));
    const b = Math.min(L.r, Math.max(this.drag.start, this.drag.now));
    if (b - a > 6) {
      this.view = [this.xAt(a, L), this.xAt(b, L)];
    } else {
      const x = this.xAt(this.drag.now, L);
      if (this.cursors.length >= 2) this.cursors = [];
      this.cursors.push(x);
      if (this.opts.onCursor) this.opts.onCursor(this.cursors);
    }
    this.drag = null;
    this.draw();
  }

  reset() {
    this.view = null;
    this.draw();
  }

  zoom(f) {
    const [x0, x1] = this.range;
    const u0 = this.tx(x0), u1 = this.tx(x1);
    const c = (u0 + u1) / 2, half = ((u1 - u0) / 2) * f;
    const f0 = this.tx(this.full[0]), f1 = this.tx(this.full[1]);
    this.view = [this.inv(Math.max(f0, c - half)), this.inv(Math.min(f1, c + half))];
    this.draw();
  }

  clearCursors() {
    this.cursors = [];
    if (this.opts.onCursor) this.opts.onCursor(this.cursors);
    this.draw();
  }

  valueAt(s, x) {
    const xs = s.x;
    let lo = 0, hi = xs.length - 1;
    if (x <= xs[0]) return s.y[0];
    if (x >= xs[hi]) return s.y[hi];
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (xs[m] <= x) lo = m;
      else hi = m;
    }
    const f = (x - xs[lo]) / (xs[hi] - xs[lo] || 1);
    return s.y[lo] + f * (s.y[hi] - s.y[lo]);
  }

  draw() {
    const L = this.layout();
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(L.dpr, 0, 0, L.dpr, 0, 0);
    ctx.clearRect(0, 0, L.w, L.h);
    const [x0, x1] = this.range;
    const u0 = this.tx(x0), u1 = this.tx(x1);
    const visible = this.series.filter((s) => !s.hidden);
    let ymin = Infinity, ymax = -Infinity;
    for (const s of visible) {
      for (let i = 0; i < s.x.length; i++) {
        if (s.x[i] < x0 || s.x[i] > x1) continue;
        if (s.y[i] < ymin) ymin = s.y[i];
        if (s.y[i] > ymax) ymax = s.y[i];
      }
    }
    if (!Number.isFinite(ymin)) { ymin = -1; ymax = 1; }
    if (ymax - ymin < 1e-12 * Math.max(1, Math.abs(ymax))) { ymin -= 0.5; ymax += 0.5; }
    const pad = (ymax - ymin) * 0.06;
    ymin -= pad; ymax += pad;
    const X = (x) => L.l + ((this.tx(x) - u0) / (u1 - u0 || 1)) * (L.r - L.l);
    const Y = (y) => L.b - ((y - ymin) / (ymax - ymin)) * (L.b - L.t);
    const css = getComputedStyle(this.canvas);
    const grid = css.getPropertyValue("--grid") || "#ddd";
    const ink = css.getPropertyValue("--ink") || "#333";
    ctx.font = "11px " + (css.fontFamily || "sans-serif");
    ctx.lineWidth = 1;
    ctx.strokeStyle = grid;
    ctx.fillStyle = ink;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of niceTicks(ymin, ymax, 5)) {
      const y = Y(t);
      ctx.beginPath(); ctx.moveTo(L.l, y); ctx.lineTo(L.r, y); ctx.stroke();
      ctx.fillText(eng(t, "", 3), L.l - 4, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xt = this.opts.logx ? logTicks(x0, x1) : niceTicks(x0, x1, L.w < 420 ? 3 : 6);
    for (const t of xt) {
      const x = X(t);
      ctx.beginPath(); ctx.moveTo(x, L.t); ctx.lineTo(x, L.b); ctx.stroke();
      const label = eng(t, this.opts.xunit || "", 3);
      const half = ctx.measureText(label).width / 2;
      ctx.fillText(label, Math.min(Math.max(x, half + 1), L.w - half - 1), L.b + 5);
    }
    ctx.strokeStyle = ink;
    ctx.strokeRect(L.l, L.t, L.r - L.l, L.b - L.t);
    ctx.save();
    ctx.beginPath(); ctx.rect(L.l, L.t, L.r - L.l, L.b - L.t); ctx.clip();
    for (const s of visible) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let first = true;
      for (let i = 0; i < s.x.length; i++) {
        const x = X(s.x[i]);
        if (x < L.l - 50 || x > L.r + 50) { first = true; continue; }
        const y = Y(s.y[i]);
        if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.restore();
    this.cursors.forEach((c, k) => {
      const x = X(c);
      if (x < L.l || x > L.r) return;
      ctx.strokeStyle = k === 0 ? "#111" : "#888";
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(x, L.t); ctx.lineTo(x, L.b); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.textAlign = "left";
      ctx.fillText(k === 0 ? "A" : "B", x + 3, L.t + 2);
    });
    if (this.drag && Math.abs(this.drag.now - this.drag.start) > 6) {
      ctx.fillStyle = "rgba(31,111,235,0.12)";
      const a = Math.min(this.drag.start, this.drag.now);
      ctx.fillRect(a, L.t, Math.abs(this.drag.now - this.drag.start), L.b - L.t);
    }
  }
}
