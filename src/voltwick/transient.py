"""Transient analysis: trapezoidal or Gear-2 integration with local truncation error control.

Every reactive element owns a slot in the state store holding its charge (capacitors) or
flux (inductors). After Newton converges at t + h, the local truncation error of each
slot is estimated from a divided difference of its charge history:

    trapezoidal  LTE ~ h^3 / 12 * q'''      Gear-2  LTE ~ 2 h^3 / 9 * q'''
    backward Euler (first step, after breakpoints)  LTE ~ h^2 / 2 * q''

The step is rejected when the error (as a current, LTE / h) exceeds trtol times the
tolerance, and the next step is scaled by (tolerance / error) ** (1 / order).
"""

from __future__ import annotations

import math
from typing import Any

from .devices.linear import Source
from .engine import Engine, Result
from .errors import ConvergenceError, NetlistError

ERROR_CONSTANT = {"be": 0.5, "trap": 1.0 / 12.0, "gear": 2.0 / 9.0}


def divided_difference_weights(ts: list[float]) -> list[float]:
    """Weights w_j with f[t_0, ..., t_k] = sum_j w_j f(t_j); the same for every state slot."""
    return [1.0 / math.prod(ts[j] - ts[m] for m in range(len(ts)) if m != j) for j in range(len(ts))]


def lte_step(eng: Engine, method: str, order: int, h: float, t_new: float) -> float:
    """Largest step the truncation error allows, judged on every charge and flux."""
    st = eng.ckt.states
    opts = eng.ckt.options
    ts = [t_new] + st.th[: order + 1]
    # Error as a current: const * h^order * q^(order+1), with q^(k) = k! * (k-th divided difference).
    scale = ERROR_CONSTANT[method] * h**order * math.factorial(order + 1)
    w = [scale * wj for wj in divided_difference_weights(ts)]
    q, i_now, i_old = st.q, st.i, st.ih
    hist = [st.qh[k] for k in range(order + 1)]
    reltol, trtol, chgtol = opts.reltol, opts.trtol, opts.chgtol
    # Find the slot with the smallest allowed step, i.e. the largest err / tol (no powers in the loop).
    worst = 0.0
    abstol, vntol = opts.abstol, opts.vntol
    if order == 1:
        w0, w1, w2 = w
        rows = zip(st.kind, q, hist[0], hist[1], i_now, i_old)
        errs = ((kind, q0, q1, w0 * q0 + w1 * q1 + w2 * q2, a, b) for kind, q0, q1, q2, a, b in rows)
    else:
        w0, w1, w2, w3 = w
        rows3 = zip(st.kind, q, hist[0], hist[1], hist[2], i_now, i_old)
        errs = ((kind, q0, q1, w0 * q0 + w1 * q1 + w2 * q2 + w3 * q3, a, b) for kind, q0, q1, q2, q3, a, b in rows3)
    for kind, q0, q1, err, a, b in errs:
        err = abs(err)
        if err <= 0:
            continue
        atol = abstol if kind == "c" else vntol
        tol = max(atol + reltol * max(abs(a), abs(b)), reltol * max(abs(q0), abs(q1), chgtol) / h)
        if err > worst * tol:
            worst = err / tol
    if worst <= 0:
        return math.inf
    return float(h * (trtol / worst) ** (1.0 / order))


def run_tran(eng: Engine, tstep: float, tstop: float, tstart: float = 0.0, tmax: float = 0.0, uic: bool = False) -> Result:
    ckt, ctx = eng.ckt, eng.ctx
    st = ckt.states
    opts = ckt.options
    sources = [d for d in ckt.devices if isinstance(d, Source)]
    reactive = [d for d in ckt.devices if d.has_state()]
    for s in sources:
        s.wave.tstep, s.wave.tstop = tstep, tstop
    if not uic:
        ckt.check_topology()
    oplog: dict[str, Any] = {}
    if uic:
        x = eng.initial_guess(uic=True)
    else:
        # Without UIC, .ic voltages are enforced in the operating point (SPICE semantics):
        # the transient starts from them, with every other node consistent with them.
        for nm, v in ckt.ic.items():
            if nm not in ckt.node_index:
                raise NetlistError(f".ic names node '{nm}', which is not in the circuit")
            eng.hold.append((ckt.node_index[nm], v))
        try:
            x, oplog = eng.op()
        finally:
            eng.hold = []
    ctx.x = x
    ctx.mode = "tran"
    ctx.time = 0.0
    for d in ckt.devices:
        d.init_state(ctx, uic)
    st.reset_history(0.0)
    hmax = tmax if tmax > 0 else min(tstep, (tstop - tstart) / 50)
    hmin = tstop * 1e-12
    bps = sorted({t for s in sources for t in s.wave.breakpoints(tstop)} | {tstop})
    method = opts.method
    names = eng.saved()
    idx = [ckt.unknowns.index(nm) for nm in names]
    res = Result("tran", "time", [], {nm: [] for nm in names})

    def record(t: float, xs: list[float]) -> None:
        if t >= tstart - 1e-15:
            res.x.append(t)
            for nm, i in zip(names, idx):
                res.data[nm].append(xs[i])

    record(0.0, x)
    t = 0.0
    h = min(tstop / 100, tstep, hmax) / 10
    hprev = h
    order = 1
    x_prev: list[float] | None = None
    # Step-size controller memory: the previous accepted step's allowed-step ratio and size,
    # and whether the step just taken followed a truncation-error rejection.
    prev_rho = prev_h = 0.0
    after_reject = False
    newton_per_step: list[int] = []
    steps: list[float] = []
    rejected_lte = rejected_newton = 0
    bp_i = 0
    while t < tstop * (1 - 1e-12):
        while bp_i < len(bps) and bps[bp_i] <= t * (1 + 1e-12) + hmin:
            bp_i += 1
        next_bp = bps[bp_i] if bp_i < len(bps) else tstop
        hit_bp = False
        if t + h >= next_bp - hmin:
            h = next_bp - t
            hit_bp = True
        m = "be" if order == 1 else method
        st.set_coefficients(m, h, hprev)
        ctx.time = t + h
        if x_prev is not None and order > 1:
            r = h / hprev
            guess = [a + (a - b) * r for a, b in zip(x, x_prev)]
        else:
            guess = x
        try:
            xn, iters = eng.newton(guess, opts.itl4)
        except ConvergenceError as exc:
            rejected_newton += 1
            h /= 8
            order = 1
            if h < hmin:
                raise ConvergenceError(f"timestep too small at t={t:.6g} s: {exc}", exc.history) from exc
            continue
        # Re-evaluate charges at the converged solution (the last load saw the previous iterate).
        ctx.begin(xn)
        for d in reactive:
            d.update_state(ctx)
        if st.npast >= order + 1:
            hnew = lte_step(eng, m, order, h, t + h)
            if hnew < 0.9 * h:
                rejected_lte += 1
                h = max(hnew, h / 8)
                after_reject = True
                if h < hmin:
                    raise ConvergenceError(f"timestep too small at t={t:.6g} s (truncation error control)")
                continue
            rho = hnew / h
            if order == 2 and prev_rho > 0 and h > 1000 * hmin:
                # Predictive (Gustafsson-style) correction: when the error grew since the last
                # step, assume it keeps growing and shrink the next step ahead of time (at most
                # by half). Near hmin only the plain rule acts, so a run whose error keeps growing
                # still ends in a rejection and "timestep too small" instead of creeping forward.
                hnew = h * rho * min(1.0, max(0.5, (h / prev_h) * (rho / prev_rho)))
            prev_rho, prev_h = rho, h
        else:
            hnew = 2 * h
            prev_rho = 0.0
        t += h
        st.accept(t)
        x_prev, x = x, xn
        record(t, x)
        newton_per_step.append(iters)
        steps.append(h)
        hprev = h
        if hit_bp:
            order = 1
            after = bps[bp_i + 1] if bp_i + 1 < len(bps) else tstop
            h = min(hnew, hmax, max(0.1 * (after - t), hmin * 10), h)
            prev_rho = 0.0
        else:
            order = 2
            # Never grow the step right after a rejection: the error estimate just proved optimistic.
            h = min(hnew, h if after_reject else 2 * h, hmax)
        after_reject = False
        h = max(h, hmin)
    res.log = {
        "op": oplog,
        "method": method,
        "accepted": len(steps),
        "rejected_lte": rejected_lte,
        "rejected_newton": rejected_newton,
        "newton_per_step": newton_per_step,
        "h": steps,
        "total_iterations": sum(newton_per_step),
    }
    return res
