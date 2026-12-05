"""Semiconductor devices: diode, bipolar transistor and level-1 MOSFET.

Each device linearises itself around the present Newton iterate (a conductance plus an
equivalent current source), limits junction voltage steps the way SPICE does, and keeps
its small-signal parameters from the last operating-point load for AC analysis.
"""

from __future__ import annotations

import math

from ..circuit import ACCtx, Circuit, Ctx, Device, thermal_voltage

INF = float("inf")


def pnjlim(vnew: float, vold: float, vt: float, vcrit: float) -> float:
    """SPICE junction limiting: above vcrit, move along the logarithm instead of the exponential."""
    if vnew > vcrit and abs(vnew - vold) > 2 * vt:
        if vold > 0:
            arg = 1 + (vnew - vold) / vt
            vnew = vold + vt * math.log(arg) if arg > 0 else vcrit
        else:
            vnew = vt * math.log(vnew / vt)
    return vnew


def fetlim(vnew: float, vold: float, vto: float) -> float:
    """SPICE3 gate-voltage limiting for MOSFETs."""
    vtsthi = abs(2 * (vold - vto)) + 2
    vtstlo = vtsthi / 2 + 2
    vtox = vto + 3.5
    delv = vnew - vold
    if vold >= vto:
        if vold >= vtox:
            if delv <= 0:
                if vnew >= vtox:
                    if -delv > vtstlo:
                        vnew = vold - vtstlo
                else:
                    vnew = max(vnew, vto + 2)
            elif delv >= vtsthi:
                vnew = vold + vtsthi
        elif delv <= 0:
            vnew = max(vnew, vto - 0.5)
        else:
            vnew = min(vnew, vto + 4)
    elif delv <= 0:
        if -delv > vtsthi:
            vnew = vold - vtsthi
    else:
        vtemp = vto + 0.5
        if vnew <= vtemp:
            if delv > vtstlo:
                vnew = vold + vtstlo
        else:
            vnew = vtemp
    return vnew


def limvds(vnew: float, vold: float) -> float:
    """SPICE3 drain-source voltage limiting."""
    if vold >= 3.5:
        if vnew > vold:
            vnew = min(vnew, 3 * vold + 2)
        elif vnew < 3.5:
            vnew = max(vnew, 2.0)
    elif vnew > vold:
        vnew = min(vnew, 4.0)
    else:
        vnew = max(vnew, -0.5)
    return vnew


def safe_exp(x: float) -> float:
    if x > 700:
        raise OverflowError(f"exponent {x:.4g} overflows; junction voltage limiting failed")
    return math.exp(x)


def junction_charge(v: float, cj0: float, vj: float, m: float, fc: float) -> tuple[float, float]:
    """Depletion charge and capacitance, with SPICE's linear extension above fc * vj."""
    if cj0 == 0:
        return 0.0, 0.0
    # The charge integrates cj0 * (1 - v/vj) ** -m; at m = 1 the power becomes a logarithm.
    if v < fc * vj:
        arg = 1 - v / vj
        sarg = arg ** (-m)
        if m == 1.0:
            return -cj0 * vj * math.log(arg), cj0 * sarg
        return cj0 * vj * (1 - arg * sarg) / (1 - m), cj0 * sarg
    f1 = -vj * math.log(1 - fc) if m == 1.0 else vj * (1 - (1 - fc) ** (1 - m)) / (1 - m)
    f2 = (1 - fc) ** (1 + m)
    f3 = 1 - fc * (1 + m)
    vfc = fc * vj
    q = cj0 * f1 + cj0 / f2 * (f3 * (v - vfc) + m / (2 * vj) * (v * v - vfc * vfc))
    return q, cj0 / f2 * (f3 + m * v / vj)


def model_get(params: dict[str, float], key: str, default: float) -> float:
    return params.get(key, default)


def saturation_current_scale(ckt: Circuit, params: dict[str, float], n: float) -> tuple[float, float]:
    """SPICE temperature scaling of a saturation current from TNOM to TEMP.

    IS(T) = IS * exp((T/Tnom - 1) * EG / (N * Vt(T))) * (T/Tnom) ** (XTI / N), with EG = 1.11 eV
    and XTI = 3 by default. Returns (factor, T/Tnom); both are 1 when TEMP equals TNOM.
    """
    temp = ckt.options.temp
    tnom = params.get("tnom", ckt.options.tnom)
    ratio = (temp + 273.15) / (tnom + 273.15)
    if ratio == 1.0:
        return 1.0, 1.0
    eg, xti = params.get("eg", 1.11), params.get("xti", 3.0)
    return math.exp((ratio - 1) * eg / (n * thermal_voltage(temp)) + xti / n * math.log(ratio)), ratio


class Diode(Device):
    letter = "d"
    nonlinear = True

    def __init__(self, name: str, nodes: list[str], params: dict[str, float], area: float = 1.0) -> None:
        super().__init__(name, nodes)
        p = params
        self.params = p
        self.is_ = model_get(p, "is", 1e-14) * area
        self.nn = model_get(p, "n", 1.0)
        self.rs = model_get(p, "rs", 0.0) / area
        self.cjo = model_get(p, "cjo", model_get(p, "cj0", 0.0)) * area
        self.vj = model_get(p, "vj", 1.0)
        self.m = model_get(p, "m", 0.5)
        self.fc = model_get(p, "fc", 0.5)
        self.tt = model_get(p, "tt", 0.0)
        self.bv = model_get(p, "bv", INF)
        self.ibv = model_get(p, "ibv", 1e-3)
        self.vd_old = 0.0
        self.gd = 0.0
        self.id = 0.0
        self.cap = 0.0
        self.slot = -1
        self.na = -1

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        self.is_ *= saturation_current_scale(ckt, self.params, self.nn)[0]
        self.na = ckt.internal_node(self.name, "a") if self.rs > 0 else self.n[0]
        if self.cjo > 0 or self.tt > 0:
            self.slot = ckt.states.alloc("c", self.name)

    def dc_paths(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.na), (self.na, self.n[1])]

    def _iv(self, vd: float, gmin: float, vt: float) -> tuple[float, float]:
        nvt = self.nn * vt
        e = safe_exp(vd / nvt)
        i = self.is_ * (e - 1)
        g = self.is_ * e / nvt
        if self.bv < INF:
            eb = safe_exp(-(vd + self.bv) / nvt)
            i -= self.ibv * eb
            g += self.ibv * eb / nvt
        return i + gmin * vd, g + gmin

    def load(self, ctx: Ctx) -> None:
        a, c, na = self.n[0], self.n[1], self.na
        vt = ctx.vt
        nvt = self.nn * vt
        vd = ctx.v(na) - ctx.v(c)
        vold = self.vd_old
        vcrit = nvt * math.log(nvt / (math.sqrt(2) * self.is_))
        if self.bv < INF and vd < min(0.0, -self.bv + 10 * nvt):
            vtmp = pnjlim(-(vd + self.bv), -(vold + self.bv), nvt, vcrit)
            vlim = -(vtmp + self.bv)
        else:
            vlim = pnjlim(vd, vold, nvt, vcrit)
        if vlim != vd:
            ctx.limit(self.name)
        vd = vlim
        self.vd_old = vd
        i, g = self._iv(vd, ctx.gmin, vt)
        self.id, self.gd = i, g
        ctx.conductance(na, c, g)
        ctx.current(na, c, i - g * vd)
        if self.rs > 0:
            ctx.conductance(a, na, 1.0 / self.rs)
        q, cj = junction_charge(vd, self.cjo, self.vj, self.m, self.fc)
        q += self.tt * i
        self.cap = cj + self.tt * g
        if ctx.mode == "tran" and self.slot >= 0:
            st = ctx.states
            ic = st.integrate(self.slot, q)
            geq = st.ag0 * self.cap
            ctx.conductance(na, c, geq)
            ctx.current(na, c, ic - geq * vd)

    def has_state(self) -> bool:
        return self.slot >= 0

    def init_state(self, ctx: Ctx, uic: bool) -> None:
        if self.slot >= 0:
            q, _ = junction_charge(self.vd_old, self.cjo, self.vj, self.m, self.fc)
            ctx.states.q[self.slot] = q + self.tt * self.id
            ctx.states.i[self.slot] = 0.0

    def ac_load(self, ctx: ACCtx) -> None:
        ctx.admittance(self.na, self.n[1], self.gd + 1j * ctx.omega * self.cap)
        if self.rs > 0:
            ctx.admittance(self.n[0], self.na, 1.0 / self.rs)


class BJT(Device):
    """Gummel-Poon level-1 subset: transport model, Early effect, charge storage."""

    letter = "q"
    nonlinear = True

    def __init__(self, name: str, nodes: list[str], params: dict[str, float], polarity: int, area: float = 1.0) -> None:
        super().__init__(name, nodes[:3])
        g = params.get
        self.params = params
        self.p = polarity
        self.is_ = g("is", 1e-16) * area
        self.bf, self.br = g("bf", 100.0), g("br", 1.0)
        self.nf, self.nr = g("nf", 1.0), g("nr", 1.0)
        self.vaf, self.var = g("vaf", g("va", INF)), g("var", g("vb", INF))
        self.rb, self.rc, self.re = g("rb", 0.0) / area, g("rc", 0.0) / area, g("re", 0.0) / area
        self.cje, self.vje, self.mje = g("cje", 0.0) * area, g("vje", g("pe", 0.75)), g("mje", g("me", 0.33))
        self.cjc, self.vjc, self.mjc = g("cjc", 0.0) * area, g("vjc", g("pc", 0.75)), g("mjc", g("mc", 0.33))
        self.tf, self.tr, self.fc = g("tf", 0.0), g("tr", 0.0), g("fc", 0.5)
        self.vbe_old = 0.0
        self.vbc_old = 0.0
        self.ss = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._q = (0.0, 0.0)
        self.ic = 0.0
        self.ib = 0.0
        self.slots = (-1, -1)
        self.ni = (-1, -1, -1)

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        # SPICE BJT: EG / Vt without NF, and beta scaled by (T/Tnom) ** XTB.
        factor, ratio = saturation_current_scale(ckt, self.params, 1.0)
        self.is_ *= factor
        xtb = self.params.get("xtb", 0.0)
        self.bf *= ratio**xtb
        self.br *= ratio**xtb
        c, b, e = self.n
        ci = ckt.internal_node(self.name, "c") if self.rc > 0 else c
        bi = ckt.internal_node(self.name, "b") if self.rb > 0 else b
        ei = ckt.internal_node(self.name, "e") if self.re > 0 else e
        self.ni = (ci, bi, ei)
        if self.cje > 0 or self.cjc > 0 or self.tf > 0 or self.tr > 0:
            self.slots = (ckt.states.alloc("c", self.name), ckt.states.alloc("c", self.name))

    def dc_paths(self) -> list[tuple[int, int]]:
        c, b, e = self.n
        ci, bi, ei = self.ni
        return [(c, ci), (b, bi), (e, ei), (ci, bi), (bi, ei)]

    def load(self, ctx: Ctx) -> None:
        p, vt = self.p, ctx.vt
        c, b, e = self.n
        ci, bi, ei = self.ni
        for x, y, r in ((c, ci, self.rc), (b, bi, self.rb), (e, ei, self.re)):
            if r > 0:
                ctx.conductance(x, y, 1.0 / r)
        vbe = p * (ctx.v(bi) - ctx.v(ei))
        vbc = p * (ctx.v(bi) - ctx.v(ci))
        nfvt, nrvt = self.nf * vt, self.nr * vt
        vbe_l = pnjlim(vbe, self.vbe_old, nfvt, nfvt * math.log(nfvt / (math.sqrt(2) * self.is_)))
        vbc_l = pnjlim(vbc, self.vbc_old, nrvt, nrvt * math.log(nrvt / (math.sqrt(2) * self.is_)))
        if vbe_l != vbe or vbc_l != vbc:
            ctx.limit(self.name)
        vbe, vbc = vbe_l, vbc_l
        self.vbe_old, self.vbc_old = vbe, vbc
        ef = safe_exp(vbe / nfvt)
        er = safe_exp(vbc / nrvt)
        gmin = ctx.gmin
        i_f = self.is_ * (ef - 1) + gmin * vbe
        gif = self.is_ * ef / nfvt + gmin
        i_r = self.is_ * (er - 1) + gmin * vbc
        gir = self.is_ * er / nrvt + gmin
        kq = 1.0 - (vbc / self.vaf if self.vaf < INF else 0.0) - (vbe / self.var if self.var < INF else 0.0)
        kq = max(kq, 1e-2)
        ict = (i_f - i_r) * kq
        dict_dvbe = gif * kq - ((i_f - i_r) / self.var if self.var < INF else 0.0)
        dict_dvbc = -gir * kq - ((i_f - i_r) / self.vaf if self.vaf < INF else 0.0)
        gpi, gmu = gif / self.bf, gir / self.br
        gcbe, gcbc = dict_dvbe, dict_dvbc
        # Transport current from collector to emitter, a function of vbe and vbc.
        ctx.transconductance(ci, ei, bi, ei, gcbe)
        ctx.transconductance(ci, ei, bi, ci, gcbc)
        ctx.current(ci, ei, p * (ict - gcbe * vbe - gcbc * vbc))
        # Base current in two diode-like parts: If/BF into the emitter, Ir/BR into the collector.
        ctx.conductance(bi, ei, gpi)
        ctx.current(bi, ei, p * (i_f / self.bf - gpi * vbe))
        ctx.conductance(bi, ci, gmu)
        ctx.current(bi, ci, p * (i_r / self.br - gmu * vbc))
        self.ic = p * (ict - i_r / self.br)
        self.ib = p * (i_f / self.bf + i_r / self.br)
        qbe, cbe = junction_charge(vbe, self.cje, self.vje, self.mje, self.fc)
        qbc, cbc = junction_charge(vbc, self.cjc, self.vjc, self.mjc, self.fc)
        qbe += self.tf * i_f
        cbe += self.tf * gif
        qbc += self.tr * i_r
        cbc += self.tr * gir
        self.ss = (gcbe, gcbc, gpi, gmu, cbe, cbc)
        self._q = (qbe, qbc)
        if ctx.mode == "tran" and self.slots[0] >= 0:
            st = ctx.states
            for slot, q, cap, n2, v in ((self.slots[0], qbe, cbe, ei, vbe), (self.slots[1], qbc, cbc, ci, vbc)):
                i = st.integrate(slot, q)
                geq = st.ag0 * cap
                ctx.conductance(bi, n2, geq)
                ctx.current(bi, n2, p * (i - geq * v))

    def has_state(self) -> bool:
        return self.slots[0] >= 0

    def init_state(self, ctx: Ctx, uic: bool) -> None:
        if self.slots[0] >= 0:
            for slot, q in zip(self.slots, self._q):
                ctx.states.q[slot] = q
                ctx.states.i[slot] = 0.0

    def ac_load(self, ctx: ACCtx) -> None:
        c, b, e = self.n
        ci, bi, ei = self.ni
        for x, y, r in ((c, ci, self.rc), (b, bi, self.rb), (e, ei, self.re)):
            if r > 0:
                ctx.admittance(x, y, 1.0 / r)
        gcbe, gcbc, gpi, gmu, cbe, cbc = self.ss
        w = ctx.omega
        ctx.transconductance(ci, ei, bi, ei, gcbe)
        ctx.transconductance(ci, ei, bi, ci, gcbc)
        ctx.admittance(bi, ei, gpi + 1j * w * cbe)
        ctx.admittance(bi, ci, gmu + 1j * w * cbc)
