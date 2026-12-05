"""Newton-Raphson on the MNA equations, operating point strategies, DC sweeps and AC."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .circuit import ACCtx, Circuit, Ctx
from .devices.linear import Source
from .errors import ConvergenceError, NetlistError, SingularMatrixError
from .sparse import LUFactor, SingularPivot, SparseSolver


@dataclass
class Result:
    """One analysis: an independent variable and named vectors (complex for AC)."""

    kind: str
    xname: str
    x: list[float] = field(default_factory=list)
    data: dict[str, list[Any]] = field(default_factory=dict)
    log: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, name: str) -> list[Any]:
        return self.data[name]


IC_CONDUCTANCE = 1e10


class Engine:
    """Owns the stamping context and the sparse solver for one circuit."""

    def __init__(self, ckt: Circuit) -> None:
        ckt.setup()
        self.ckt = ckt
        self.ctx = Ctx(ckt)
        self.solver: SparseSolver[float] = SparseSolver(ckt.size)
        self.nonlinear = ckt.nonlinear
        self.node_ids = [i for i, nm in enumerate(ckt.unknowns) if nm.startswith("v(")]
        opts = ckt.options
        self.atol = [opts.vntol if nm.startswith("v(") else opts.abstol for nm in ckt.unknowns]
        self.lu_cache: dict[tuple[object, ...], LUFactor[float]] = {}
        self.total_iterations = 0
        self.op_strategy = "auto"
        # (node index, voltage) pairs from .ic held during the transient operating point.
        self.hold: list[tuple[int, float]] = []

    # ------------------------------------------------------------------ Newton
    def factor(self, A: list[dict[int, float]]) -> LUFactor[float]:
        try:
            return self.solver.factor(A)
        except SingularPivot as exc:
            names = [self.ckt.node_name(c) for c in exc.cols][:8]
            raise SingularMatrixError(
                "singular matrix: no unique solution for " + ", ".join(names) + ". Check for floating nodes, "
                "loops of voltage sources or inductors, or cut-sets of current sources"
            ) from exc

    def newton(self, x0: list[float], maxiter: int, history: list[dict[str, Any]] | None = None) -> tuple[list[float], int]:
        ckt, ctx = self.ckt, self.ctx
        opts = ckt.options
        reltol = opts.reltol
        atol = self.atol
        x = list(x0)
        gsh = ctx.gshunt + (1.0 / opts.rshunt if opts.rshunt > 0 else 0.0)
        hist = history if history is not None else []
        for it in range(1, maxiter + 1):
            ctx.begin(x)
            try:
                for d in ckt.devices:
                    d.load(ctx)
            except OverflowError as exc:
                raise ConvergenceError(f"Newton iteration {it} overflowed: {exc}", hist) from exc
            if gsh:
                for i in self.node_ids:
                    row = ctx.A[i]
                    row[i] = row.get(i, 0.0) + gsh
            for i, v in self.hold:
                # SPICE holds .ic nodes in the transient operating point with a 1e10 S conductance.
                row = ctx.A[i]
                row[i] = row.get(i, 0.0) + IC_CONDUCTANCE
                ctx.b[i] += IC_CONDUCTANCE * v * ctx.srcfact
            if self.nonlinear:
                lu = self.factor(ctx.A)
            else:
                key = (ctx.mode, ctx.states.ag0 if ctx.mode == "tran" else 0.0, gsh, bool(self.hold))
                cached = self.lu_cache.get(key)
                if cached is None:
                    if len(self.lu_cache) > 64:
                        self.lu_cache.clear()
                    cached = self.lu_cache[key] = self.factor(ctx.A)
                lu = cached
            xn = lu.solve(ctx.b)
            self.total_iterations += 1
            if not math.isfinite(sum(xn)):
                raise ConvergenceError(f"Newton iteration {it} produced a non-finite solution", hist)
            if not self.nonlinear:
                # A linear circuit is solved exactly by one iteration; there is nothing to converge.
                hist.append({"iter": it, "worst": "", "delta": 0.0, "limited": []})
                return xn, it
            # Worst unconverged unknown, preferring node voltages over branch currents in reports.
            worst, wratio, wdelta, wnode = -1, 0.0, 0.0, False
            vntol = opts.vntol
            for i, (a, b, at) in enumerate(zip(xn, x, atol)):
                dx = abs(a - b)
                if dx <= at:
                    continue
                tol = reltol * max(abs(a), abs(b)) + at
                if dx > tol:
                    is_node = at == vntol
                    if (is_node and not wnode) or (is_node == wnode and dx / tol > wratio):
                        worst, wratio, wdelta, wnode = i, dx / tol, dx, is_node
            hist.append(
                {
                    "iter": it,
                    "worst": ckt.node_name(worst) if worst >= 0 else "",
                    "delta": wdelta,
                    "limited": sorted(set(ctx.limited))[:6],
                }
            )
            x = xn
            if worst < 0 and ctx.noncon == 0 and it > 1:
                return x, it
        last: dict[str, Any] = hist[-1] if hist else {"worst": "?", "delta": 0.0, "limited": []}
        tail = "; ".join(f"#{h['iter']}: {h['worst'] or 'all within tolerance'} moved {h['delta']:.3g}" for h in hist[-5:])
        limiting = f"; junction limiting still active in {', '.join(last['limited'])}" if last["limited"] else ""
        raise ConvergenceError(
            f"Newton did not converge in {maxiter} iterations; worst unknown {last['worst'] or '-'} "
            f"(last change {last['delta']:.3g}){limiting}. Recent history: {tail}",
            hist,
        )

    # ------------------------------------------------------- operating point
    def initial_guess(self, uic: bool = False) -> list[float]:
        """Node voltages from .nodeset and .ic (only .ic with UIC); everything else zero."""
        x = [0.0] * self.ckt.size
        for nm, v in (self.ckt.ic if uic else {**self.ckt.nodeset, **self.ckt.ic}).items():
            idx = self.ckt.node_index.get(nm)
            if idx is not None:
                x[idx] = v
        return x

    def op(self, x0: list[float] | None = None) -> tuple[list[float], dict[str, Any]]:
        """Direct Newton, then gmin stepping, then source stepping, as SPICE does."""
        ctx = self.ctx
        ctx.mode = "dc"
        ctx.srcfact = 1.0
        ctx.gshunt = 0.0
        start = x0 if x0 is not None else self.initial_guess()
        maxiter = self.ckt.options.itl1
        attempts: list[dict[str, Any]] = []
        first_error: ConvergenceError | None = None
        strategies = ["direct", "gmin", "source"] if self.op_strategy == "auto" else [self.op_strategy]
        for strategy in strategies:
            hist: list[dict[str, Any]] = []
            rec: dict[str, Any] = {"strategy": strategy, "history": hist, "converged": False, "iterations": 0}
            attempts.append(rec)
            try:
                if strategy == "direct":
                    x, n = self.newton(start, maxiter, hist)
                    rec["iterations"] = n
                elif strategy == "gmin":
                    x = self._gmin_stepping(start, maxiter, hist, rec)
                else:
                    x = self._source_stepping(start, maxiter, hist, rec)
                rec["converged"] = True
                ctx.gshunt = 0.0
                ctx.srcfact = 1.0
                # One more load at the converged solution so small-signal values match it exactly.
                ctx.begin(x)
                for d in self.ckt.devices:
                    d.load(ctx)
                return x, {"strategy": strategy, "attempts": attempts}
            except ConvergenceError as exc:
                rec["error"] = str(exc)
                first_error = first_error or exc
                ctx.gshunt = 0.0
                ctx.srcfact = 1.0
        assert first_error is not None
        raise ConvergenceError(
            f"operating point failed (tried: {', '.join(strategies)}). " + str(first_error),
            first_error.history,
        )

    def _gmin_stepping(self, x0: list[float], maxiter: int, hist: list[dict[str, Any]], rec: dict[str, Any]) -> list[float]:
        x = x0
        steps = []
        for k in range(-2, -13, -1):
            self.ctx.gshunt = 10.0**k
            x, n = self.newton(x, maxiter, hist)
            steps.append({"gshunt": 10.0**k, "iterations": n})
        self.ctx.gshunt = 0.0
        x, n = self.newton(x, maxiter, hist)
        steps.append({"gshunt": 0.0, "iterations": n})
        rec["steps"] = steps
        rec["iterations"] = sum(s["iterations"] for s in steps)
        return x

    def _source_stepping(self, x0: list[float], maxiter: int, hist: list[dict[str, Any]], rec: dict[str, Any]) -> list[float]:
        ctx = self.ctx
        x = [0.0] * len(x0)
        ctx.srcfact = 0.0
        x, n = self.newton(x, maxiter, hist)
        steps = [{"srcfact": 0.0, "iterations": n}]
        f, df = 0.0, 0.1
        while f < 1.0:
            trial = min(1.0, f + df)
            ctx.srcfact = trial
            try:
                x, n = self.newton(x, maxiter, hist)
            except ConvergenceError:
                df /= 4
                if df < 1e-5:
                    raise
                continue
            f = trial
            steps.append({"srcfact": f, "iterations": n})
            df = min(df * 2, 0.25)
        rec["steps"] = steps
        rec["iterations"] = sum(s["iterations"] for s in steps)
        return x

    # ----------------------------------------------------------------- output
    def saved(self) -> list[str]:
        ckt = self.ckt
        if ckt.saves:
            for nm in ckt.saves:
                if nm not in ckt.unknowns:
                    raise NetlistError(f"cannot save '{nm}': no such node or branch current")
            return list(ckt.saves)
        return [nm for nm in ckt.unknowns if "#" not in nm]

    def run_op(self) -> Result:
        self.ckt.check_topology()
        x, log = self.op()
        res = Result("op", "", [0.0], {nm: [x[i]] for i, nm in enumerate(self.ckt.unknowns) if "#" not in nm}, log)
        res.log["total_iterations"] = self.total_iterations
        return res

    def run_dc(self, sweeps: list[dict[str, Any]]) -> Result:
        ckt = self.ckt
        ckt.check_topology()
        srcs: list[Source] = []
        for sw in sweeps:
            dev = ckt.find(str(sw["source"]))
            if not isinstance(dev, Source):
                raise NetlistError(f".dc: '{sw['source']}' is not an independent source")
            srcs.append(dev)
        values = [_sweep_values(float(sw["start"]), float(sw["stop"]), float(sw["step"])) for sw in sweeps]
        names = self.saved()
        idx = [ckt.unknowns.index(nm) for nm in names]
        res = Result("dc", str(sweeps[0]["source"]))
        for nm in names:
            res.data[nm] = []
        outer_vals = values[1] if len(values) > 1 else [math.nan]
        if len(values) > 1:
            res.data[str(sweeps[1]["source"])] = []
        x: list[float] | None = None
        iters: list[int] = []
        for ov in outer_vals:
            if len(srcs) > 1:
                srcs[1].override = ov
            for v in values[0]:
                srcs[0].override = v
                before = self.total_iterations
                x, _log = self.op(x)
                iters.append(self.total_iterations - before)
                res.x.append(v)
                for nm, i in zip(names, idx):
                    res.data[nm].append(x[i])
                if len(srcs) > 1:
                    res.data[str(sweeps[1]["source"])].append(ov)
        for s in srcs:
            s.override = None
        res.log = {"points": len(res.x), "newton_per_point": iters, "total_iterations": sum(iters)}
        return res

    def run_ac(self, sweep: str, n: int, fstart: float, fstop: float) -> Result:
        ckt = self.ckt
        ckt.check_topology()
        x, oplog = self.op()
        freqs = ac_frequencies(sweep, n, fstart, fstop)
        names = self.saved()
        idx = [ckt.unknowns.index(nm) for nm in names]
        res = Result("ac", "frequency", list(freqs), {nm: [] for nm in names}, {"op": oplog})
        solver: SparseSolver[complex] = SparseSolver(ckt.size)
        gsh = 1.0 / ckt.options.rshunt if ckt.options.rshunt > 0 else 0.0
        for f in freqs:
            actx = ACCtx(ckt, 2 * math.pi * f, x)
            for d in ckt.devices:
                d.ac_load(actx)
            if gsh:
                for i in self.node_ids:
                    actx.add(i, i, gsh)
            try:
                sol = solver.factor(actx.A).solve(actx.b)
            except SingularPivot as exc:
                bad = ", ".join(ckt.node_name(c) for c in exc.cols[:8])
                raise SingularMatrixError(f"AC matrix singular at {f:g} Hz for {bad}") from exc
            for nm, i in zip(names, idx):
                res.data[nm].append(sol[i])
        res.log["points"] = len(freqs)
        return res


def _sweep_values(start: float, stop: float, step: float) -> list[float]:
    n = int(math.floor((stop - start) / step + 1e-9)) + 1
    return [start + k * step for k in range(max(n, 1))]


def ac_frequencies(sweep: str, n: int, fstart: float, fstop: float) -> list[float]:
    if sweep == "lin":
        if n == 1:
            return [fstart]
        return [fstart + (fstop - fstart) * k / (n - 1) for k in range(n)]
    base = 10.0 if sweep == "dec" else 2.0
    span = math.log(fstop / fstart, base)
    count = int(math.floor(span * n + 1e-9)) + 1
    return [fstart * base ** (k / n) for k in range(count)]
