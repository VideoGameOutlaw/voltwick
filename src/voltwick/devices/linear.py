"""Linear elements: R, C, L, independent sources and the four controlled sources."""

from __future__ import annotations

import cmath
import math

from ..circuit import ACCtx, Circuit, Ctx, Device
from ..errors import NetlistError
from ..waveforms import Waveform


class Resistor(Device):
    letter = "r"

    def __init__(self, name: str, nodes: list[str], r: float) -> None:
        super().__init__(name, nodes)
        if r == 0:
            raise NetlistError(f"resistor {name} has zero resistance; use a 0 V source for a short")
        self.r = r

    def load(self, ctx: Ctx) -> None:
        ctx.conductance(self.n[0], self.n[1], 1.0 / self.r)

    def ac_load(self, ctx: ACCtx) -> None:
        ctx.admittance(self.n[0], self.n[1], 1.0 / self.r)

    def dc_paths(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.n[1])]


class Capacitor(Device):
    letter = "c"

    def __init__(self, name: str, nodes: list[str], c: float, ic: float | None = None) -> None:
        super().__init__(name, nodes)
        self.c = c
        self.ic = ic
        self.slot = -1

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        self.slot = ckt.states.alloc("c", self.name)

    def load(self, ctx: Ctx) -> None:
        if ctx.mode != "tran":
            return
        a, b = self.n
        v = ctx.v(a) - ctx.v(b)
        st = ctx.states
        i = st.integrate(self.slot, self.c * v)
        geq = st.ag0 * self.c
        ctx.conductance(a, b, geq)
        ctx.current(a, b, i - geq * v)

    def update_state(self, ctx: Ctx) -> None:
        ctx.states.integrate(self.slot, self.c * (ctx.v(self.n[0]) - ctx.v(self.n[1])))

    def ac_load(self, ctx: ACCtx) -> None:
        ctx.admittance(self.n[0], self.n[1], 1j * ctx.omega * self.c)

    def has_state(self) -> bool:
        return True

    def init_state(self, ctx: Ctx, uic: bool) -> None:
        v = ctx.v(self.n[0]) - ctx.v(self.n[1])
        if uic and self.ic is not None:
            v = self.ic
        ctx.states.q[self.slot] = self.c * v
        ctx.states.i[self.slot] = 0.0


class Inductor(Device):
    letter = "l"

    def __init__(self, name: str, nodes: list[str], ind: float, ic: float | None = None) -> None:
        super().__init__(name, nodes)
        self.ind = ind
        self.ic = ic
        self.br = -1
        self.slot = -1

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        self.br = ckt.branch(self.name)
        self.slot = ckt.states.alloc("l", self.name)

    def load(self, ctx: Ctx) -> None:
        a, b, k = self.n[0], self.n[1], self.br
        ctx.add(a, k, 1.0)
        ctx.add(b, k, -1.0)
        ctx.add(k, a, 1.0)
        ctx.add(k, b, -1.0)
        if ctx.mode != "tran":
            return
        st = ctx.states
        cur = ctx.x[k]
        vl = st.integrate(self.slot, self.ind * cur)
        req = st.ag0 * self.ind
        ctx.add(k, k, -req)
        ctx.b[k] += vl - req * cur

    def update_state(self, ctx: Ctx) -> None:
        ctx.states.integrate(self.slot, self.ind * ctx.x[self.br])

    def ac_load(self, ctx: ACCtx) -> None:
        a, b, k = self.n[0], self.n[1], self.br
        ctx.add(a, k, 1.0)
        ctx.add(b, k, -1.0)
        ctx.add(k, a, 1.0)
        ctx.add(k, b, -1.0)
        ctx.add(k, k, -1j * ctx.omega * self.ind)

    def has_state(self) -> bool:
        return True

    def init_state(self, ctx: Ctx, uic: bool) -> None:
        cur = ctx.x[self.br]
        if uic and self.ic is not None:
            cur = self.ic
            ctx.x[self.br] = cur
        ctx.states.q[self.slot] = self.ind * cur
        ctx.states.i[self.slot] = 0.0

    def dc_paths(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.n[1])]

    def voltage_edges(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.n[1])]


class Source(Device):
    """Shared parts of V and I sources: waveform, AC magnitude and phase."""

    def __init__(self, name: str, nodes: list[str], wave: Waveform, ac_mag: float = 0.0, ac_phase: float = 0.0) -> None:
        super().__init__(name, nodes)
        self.wave = wave
        self.ac = ac_mag * cmath.exp(1j * math.radians(ac_phase))
        self.override: float | None = None

    def value(self, ctx: Ctx) -> float:
        if self.override is not None:
            base = self.override
        elif ctx.mode == "tran":
            base = self.wave.at(ctx.time)
        else:
            base = self.wave.initial()
        return base * ctx.srcfact

    def waveforms(self) -> list[Waveform]:
        return [self.wave]


class VSource(Source):
    letter = "v"
    br = -1

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        self.br = ckt.branch(self.name)

    def load(self, ctx: Ctx) -> None:
        a, b, k = self.n[0], self.n[1], self.br
        ctx.add(a, k, 1.0)
        ctx.add(b, k, -1.0)
        ctx.add(k, a, 1.0)
        ctx.add(k, b, -1.0)
        ctx.b[k] += self.value(ctx)

    def ac_load(self, ctx: ACCtx) -> None:
        a, b, k = self.n[0], self.n[1], self.br
        ctx.add(a, k, 1.0)
        ctx.add(b, k, -1.0)
        ctx.add(k, a, 1.0)
        ctx.add(k, b, -1.0)
        ctx.b[k] += self.ac

    def voltage_edges(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.n[1])]


class ISource(Source):
    letter = "i"

    def load(self, ctx: Ctx) -> None:
        ctx.current(self.n[0], self.n[1], self.value(ctx))

    def ac_load(self, ctx: ACCtx) -> None:
        ctx.current(self.n[0], self.n[1], self.ac)


class VCVS(Device):
    """E: v(n+) - v(n-) = gain * (v(nc+) - v(nc-))."""

    letter = "e"
    br = -1

    def __init__(self, name: str, nodes: list[str], gain: float) -> None:
        super().__init__(name, nodes)
        self.gain = gain

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        self.br = ckt.branch(self.name)

    def _stamp(self, ctx: Ctx | ACCtx) -> None:
        a, b, c, d = self.n
        k = self.br
        ctx.add(a, k, 1.0)
        ctx.add(b, k, -1.0)
        ctx.add(k, a, 1.0)
        ctx.add(k, b, -1.0)
        ctx.add(k, c, -self.gain)
        ctx.add(k, d, self.gain)

    def load(self, ctx: Ctx) -> None:
        self._stamp(ctx)

    def ac_load(self, ctx: ACCtx) -> None:
        self._stamp(ctx)

    def voltage_edges(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.n[1])]


class VCCS(Device):
    """G: current gm * (v(nc+) - v(nc-)) flows from n+ through the source to n-."""

    letter = "g"

    def __init__(self, name: str, nodes: list[str], gm: float) -> None:
        super().__init__(name, nodes)
        self.gm = gm

    def load(self, ctx: Ctx) -> None:
        ctx.transconductance(self.n[0], self.n[1], self.n[2], self.n[3], self.gm)

    def ac_load(self, ctx: ACCtx) -> None:
        ctx.transconductance(self.n[0], self.n[1], self.n[2], self.n[3], self.gm)


class _CurrentControlled(Device):
    def __init__(self, name: str, nodes: list[str], control: str, gain: float) -> None:
        super().__init__(name, nodes)
        self.control = control
        self.gain = gain
        self.cbr = -1

    def bind(self, ckt: Circuit) -> None:
        if self.control not in ckt.branches:
            raise NetlistError(
                f"{self.name}: controlling element '{self.control}' is not a voltage source or inductor in this circuit"
            )
        self.cbr = ckt.branches[self.control]


class CCCS(_CurrentControlled):
    """F: current gain * I(vcontrol) flows from n+ through the source to n-."""

    letter = "f"

    def _stamp(self, ctx: Ctx | ACCtx) -> None:
        a, b = self.n
        ctx.add(a, self.cbr, self.gain)
        ctx.add(b, self.cbr, -self.gain)

    def load(self, ctx: Ctx) -> None:
        self._stamp(ctx)

    def ac_load(self, ctx: ACCtx) -> None:
        self._stamp(ctx)


class CCVS(_CurrentControlled):
    """H: v(n+) - v(n-) = r * I(vcontrol)."""

    letter = "h"
    br = -1

    def setup(self, ckt: Circuit) -> None:
        super().setup(ckt)
        self.br = ckt.branch(self.name)

    def _stamp(self, ctx: Ctx | ACCtx) -> None:
        a, b = self.n
        k = self.br
        ctx.add(a, k, 1.0)
        ctx.add(b, k, -1.0)
        ctx.add(k, a, 1.0)
        ctx.add(k, b, -1.0)
        ctx.add(k, self.cbr, -self.gain)

    def load(self, ctx: Ctx) -> None:
        self._stamp(ctx)

    def ac_load(self, ctx: ACCtx) -> None:
        self._stamp(ctx)

    def voltage_edges(self) -> list[tuple[int, int]]:
        return [(self.n[0], self.n[1])]
