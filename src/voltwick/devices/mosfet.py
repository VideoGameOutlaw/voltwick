"""Level-1 (Shichman-Hodges) MOSFET with bulk junction diodes and a charge-based gate model.

Charge storage is written as terminal charges that are functions of the terminal voltages,
Q_d + Q_g + Q_s + Q_b = 0, so the transient conserves charge exactly (the classic Meyer
model, which integrates voltage-dependent capacitances, does not).

Intrinsic charge (only when the model gives ``tox``), with Cox = eps_ox / tox * W * L,
vgt = vgs - vth and x = min(vds, vgt):

* inversion (vgt > 0): channel charge Q_ch = -Cox (vgt - x/2 + x^2 / (12 (vgt - x/2))),
  split 50/50 between drain and source, mirrored on the gate. In saturation this gives
  the Meyer value Cgs = 2/3 Cox, and Cgd = 0.
* below threshold Meyer's piecewise-linear capacitances written as charges: gate-bulk
  capacitance from Cox at vgt <= -phi down to 0 at vgt = 0, and a gate-channel part rising
  from 0 at vgt = -phi/2 to 2/3 Cox at threshold, so the total gate capacitance is
  continuous across threshold in saturation (a jump there makes Newton cycle).

The bulk-source and bulk-drain junctions are diodes with saturation current IS (or JS
times AS/AD) and depletion charge from CBS/CBD or CJ * area + CJSW * perimeter.
"""

from __future__ import annotations

import math

from ..circuit import ACCtx, Circuit, Ctx, Device
from .linear import Capacitor
from .semis import fetlim, junction_charge, limvds, pnjlim, safe_exp

EPS_OX = 3.9 * 8.854187817e-12
_FD_STEP = 1e-6


class MOSFET(Device):
    letter = "m"
    nonlinear = True

    def __init__(
        self,
        name: str,
        nodes: list[str],
        params: dict[str, float],
        polarity: int,
        w: float,
        length: float,
        geometry: dict[str, float] | None = None,
    ) -> None:
        super().__init__(name, nodes[:4])
        g = params.get
        geo = geometry or {}
        self.p = polarity
        self.vto = g("vto", g("vt0", 0.0)) * polarity
        kp = g("kp", 2e-5)
        self.beta = kp * w / length
        self.lam = g("lambda", 0.0)
        self.gamma = g("gamma", 0.0)
        self.phi = g("phi", 0.6)
        self.cox = EPS_OX / params["tox"] * w * length if params.get("tox", 0.0) > 0 else 0.0
        self.cgso = g("cgso", 0.0) * w
        self.cgdo = g("cgdo", 0.0) * w
        self.cgbo = g("cgbo", 0.0) * length
        ad, as_ = geo.get("ad", 0.0), geo.get("as", 0.0)
        pd, ps = geo.get("pd", 0.0), geo.get("ps", 0.0)
        js = g("js", 0.0)
        self.is_d = js * ad if js > 0 and ad > 0 else g("is", 1e-14)
        self.is_s = js * as_ if js > 0 and as_ > 0 else g("is", 1e-14)
        self.pb, self.mj, self.mjsw, self.fc = g("pb", 0.8), g("mj", 0.5), g("mjsw", 0.5), g("fc", 0.5)
        cj, cjsw = g("cj", 0.0), g("cjsw", 0.0)
        # (bottom zero-bias capacitance, sidewall zero-bias capacitance) for each junction.
        self.cj_d = (g("cbd", 0.0) if "cbd" in params else cj * ad, cjsw * pd)
        self.cj_s = (g("cbs", 0.0) if "cbs" in params else cj * as_, cjsw * ps)
        self.caps: list[Capacitor] = []
        self.charged = self.cox > 0 or any(c > 0 for c in self.cj_d + self.cj_s)
        self.slots = (-1, -1, -1)
        self.vgs_old = self.vds_old = self.vbs_old = 0.0
        self.von = self.vto
        self.ss = (0.0, 0.0, 0.0, 1, 0.0, 0.0)
        self.v_lim = (0.0, 0.0, 0.0, 0.0)
        self.ids = 0.0

    # ------------------------------------------------------------------ setup
    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        d, g, s, b = self.node_names
        for suffix, (x, y), c in (("cgso", (g, s), self.cgso), ("cgdo", (g, d), self.cgdo), ("cgbo", (g, b), self.cgbo)):
            if c > 0:
                cap = Capacitor(f"{self.name}.{suffix}", [x, y], c)
                cap.setup(ckt)
                self.caps.append(cap)
        if self.charged:
            self.slots = (ckt.states.alloc("c", self.name), ckt.states.alloc("c", self.name), ckt.states.alloc("c", self.name))

    def dc_paths(self) -> list[tuple[int, int]]:
        d, _g, s, b = self.n
        return [(d, s), (b, s), (b, d)]

    def has_state(self) -> bool:
        return bool(self.caps) or self.charged

    # ------------------------------------------------------------- equations
    def _sarg(self, vbs: float) -> float:
        """sqrt(phi - vbs), continued smoothly for forward bias as SPICE level 1 does."""
        if vbs <= 0:
            return math.sqrt(self.phi - vbs)
        sp = math.sqrt(self.phi)
        return max(sp - vbs / (2 * sp), 0.0)

    def _ids(self, vgs: float, vds: float, vbs: float) -> tuple[float, float, float, float, float]:
        """Normal-mode drain current and its derivatives (vds >= 0)."""
        sarg = self._sarg(vbs)
        vth = self.vto + self.gamma * (sarg - math.sqrt(self.phi))
        vov = vgs - vth
        lam = 1 + self.lam * vds
        if vov <= 0:
            return 0.0, 0.0, 0.0, 0.0, vth
        if vds < vov:
            ids = self.beta * (vov - vds / 2) * vds * lam
            gm = self.beta * vds * lam
            gds = self.beta * (vov - vds) * lam + self.beta * self.lam * vds * (vov - vds / 2)
        else:
            ids = self.beta / 2 * vov * vov * lam
            gm = self.beta * vov * lam
            gds = self.beta / 2 * vov * vov * self.lam
        dsarg = 1 / (2 * sarg) if vbs <= 0 else 1 / (2 * math.sqrt(self.phi))
        gmbs = gm * self.gamma * dsarg if self.gamma and sarg > 0 else 0.0
        return ids, gm, gds, gmbs, vth

    def _normal_charges(self, vgs: float, vds: float, vbs: float) -> tuple[float, float, float]:
        """Intrinsic (gate, drain, source) charges for vds >= 0; the bulk takes minus their sum."""
        if self.cox <= 0:
            return 0.0, 0.0, 0.0
        cox, phi = self.cox, self.phi
        vgt = vgs - (self.vto + self.gamma * (self._sarg(vbs) - math.sqrt(phi)))
        if vgt > 0:
            x = min(vds, vgt)
            qch = -cox * (vgt - x / 2 + x * x / (12 * (vgt - x / 2)) + phi / 6)
        elif vgt > -phi / 2:
            # Meyer's gate-source ramp just below threshold: capacitance 0 at -phi/2, 2/3 Cox at 0.
            qch = -(2.0 / 3.0) * cox * (vgt + vgt * vgt / phi + phi / 4)
        else:
            qch = 0.0
        if vgt <= -phi:
            qgb = cox * (vgt + phi / 2)
        elif vgt < 0:
            qgb = -cox * vgt * vgt / (2 * phi)
        else:
            qgb = 0.0
        return qgb - qch, qch / 2, qch / 2

    def charges(self, vd: float, vg: float, vs: float, vb: float) -> tuple[float, float, float]:
        """Charges on drain, gate and source (n-type frame) for terminal voltages; Q_b = -sum."""
        if vd >= vs:
            qg, qd, qs = self._normal_charges(vg - vs, vd - vs, vb - vs)
        else:
            qg, qs, qd = self._normal_charges(vg - vd, vs - vd, vb - vd)
        qbd = junction_charge(vb - vd, self.cj_d[0], self.pb, self.mj, self.fc)[0]
        qbd += junction_charge(vb - vd, self.cj_d[1], self.pb, self.mjsw, self.fc)[0]
        qbs = junction_charge(vb - vs, self.cj_s[0], self.pb, self.mj, self.fc)[0]
        qbs += junction_charge(vb - vs, self.cj_s[1], self.pb, self.mjsw, self.fc)[0]
        return qd - qbd, qg, qs - qbs

    def capacitance_matrix(self, v: tuple[float, float, float, float]) -> list[list[float]]:
        """C[x][y] = dQ_x / dV_y for x in (d, g, s, b), y in (d, g, s, b), by central differences."""
        cols: list[list[float]] = []
        for y in range(4):
            up, dn = list(v), list(v)
            up[y] += _FD_STEP
            dn[y] -= _FD_STEP
            qu = self.charges(up[0], up[1], up[2], up[3])
            qd = self.charges(dn[0], dn[1], dn[2], dn[3])
            col = [(a - b) / (2 * _FD_STEP) for a, b in zip(qu, qd)]
            col.append(-sum(col))
            cols.append(col)
        return [[cols[y][x] for y in range(4)] for x in range(4)]

    # ----------------------------------------------------------------- load
    def load(self, ctx: Ctx) -> None:
        p = self.p
        d, g, s, b = self.n
        vs_n = p * ctx.v(s)
        vgs = p * ctx.v(g) - vs_n
        vds = p * ctx.v(d) - vs_n
        vbs = p * ctx.v(b) - vs_n
        vgd = vgs - vds
        vgs0, vds0, vbs0 = self.vgs_old, self.vds_old, self.vbs_old
        vt = ctx.vt
        if vds0 >= 0:
            vgs_l = fetlim(vgs, vgs0, self.von)
            vds_l = limvds(vgs_l - vgd, vds0)
        else:
            vgd_l = fetlim(vgd, vgs0 - vds0, self.von)
            vds_l = -limvds(-(vgs - vgd_l), -vds0)
            vgs_l = vgd_l + vds_l
        if vds_l >= 0:
            vbs_l = pnjlim(vbs, vbs0, vt, vt * math.log(vt / (math.sqrt(2) * self.is_s)))
        else:
            vbd_l = pnjlim(vbs - vds, vbs0 - vds0, vt, vt * math.log(vt / (math.sqrt(2) * self.is_d)))
            vbs_l = vbd_l + vds_l
        if abs(vgs_l - vgs) > 1e-12 or abs(vds_l - vds) > 1e-12 or abs(vbs_l - vbs) > 1e-12:
            ctx.limit(self.name)
        vgs, vds, vbs = vgs_l, vds_l, vbs_l
        self.vgs_old, self.vds_old, self.vbs_old = vgs, vds, vbs
        if vds >= 0:
            mode, dn, sn = 1, d, s
            ids, gm, gds, gmbs, vth = self._ids(vgs, vds, vbs)
            vg_, vd_, vb_ = vgs, vds, vbs
        else:
            mode, dn, sn = -1, s, d
            vg_, vd_, vb_ = vgs - vds, -vds, vbs - vds
            ids, gm, gds, gmbs, vth = self._ids(vg_, vd_, vb_)
        self.von = vth
        gds += ctx.gmin
        ids += ctx.gmin * vd_
        ctx.transconductance(dn, sn, g, sn, gm)
        ctx.conductance(dn, sn, gds)
        ctx.transconductance(dn, sn, b, sn, gmbs)
        ctx.current(dn, sn, p * (ids - gm * vg_ - gds * vd_ - gmbs * vb_))
        self.ids = p * ids * mode
        # Bulk junction diodes, bulk to source and bulk to drain.
        gj = []
        for n2, vj, isat in ((s, vbs, self.is_s), (d, vbs - vds, self.is_d)):
            e = safe_exp(vj / vt)
            gjj = isat * e / vt + ctx.gmin
            ctx.conductance(b, n2, gjj)
            ctx.current(b, n2, p * (isat * (e - 1) + ctx.gmin * vj - gjj * vj))
            gj.append(gjj)
        self.ss = (gm, gds, gmbs, mode, gj[0], gj[1])
        self.v_lim = (vs_n + vds, vs_n + vgs, vs_n, vs_n + vbs)
        for cap in self.caps:
            cap.load(ctx)
        if ctx.mode == "tran" and self.charged:
            self._load_charges(ctx)

    def _load_charges(self, ctx: Ctx) -> None:
        p, st = self.p, ctx.states
        v = self.v_lim
        q = self.charges(*v)
        cur = [st.integrate(slot, p * qx) for slot, qx in zip(self.slots, q)]
        cur.append(-sum(cur))
        cm = self.capacitance_matrix(v)
        vact = [p * vx for vx in v]
        ag0 = st.ag0
        for x, nx in enumerate(self.n):
            if nx < 0:
                continue
            lin = 0.0
            for y, ny in enumerate(self.n):
                c = ag0 * cm[x][y]
                ctx.add(nx, ny, c)
                lin += c * vact[y]
            ctx.b[nx] -= cur[x] - lin

    def init_state(self, ctx: Ctx, uic: bool) -> None:
        for cap in self.caps:
            cap.init_state(ctx, uic)
        if self.charged:
            p = self.p
            d, g, s, b = self.n
            v = (p * ctx.v(d), p * ctx.v(g), p * ctx.v(s), p * ctx.v(b))
            for slot, qx in zip(self.slots, self.charges(*v)):
                ctx.states.q[slot] = p * qx
                ctx.states.i[slot] = 0.0

    def ac_load(self, ctx: ACCtx) -> None:
        d, g, s, b = self.n
        gm, gds, gmbs, mode, gbs, gbd = self.ss
        dn, sn = (d, s) if mode == 1 else (s, d)
        ctx.transconductance(dn, sn, g, sn, gm)
        ctx.admittance(dn, sn, gds)
        ctx.transconductance(dn, sn, b, sn, gmbs)
        ctx.admittance(b, s, gbs)
        ctx.admittance(b, d, gbd)
        for cap in self.caps:
            cap.ac_load(ctx)
        if self.charged:
            cm = self.capacitance_matrix(self.v_lim)
            for x, nx in enumerate(self.n):
                for y, ny in enumerate(self.n):
                    ctx.add(nx, ny, 1j * ctx.omega * cm[x][y])
