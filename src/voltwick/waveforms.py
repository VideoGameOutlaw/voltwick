"""Independent source waveforms: DC, PULSE, SIN and PWL, with their breakpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Waveform:
    """A source value as a function of time. ``kind`` is 'dc', 'pulse', 'sin' or 'pwl'."""

    kind: str = "dc"
    dc: float = 0.0
    args: list[float] = field(default_factory=list)
    tstep: float = 0.0
    tstop: float = 0.0

    def at(self, t: float) -> float:
        if self.kind == "dc":
            return self.dc
        if self.kind == "pulse":
            return self._pulse(t)
        if self.kind == "sin":
            return self._sin(t)
        return self._pwl(t)

    def initial(self) -> float:
        """Value used by the operating point (time zero for time-varying sources)."""
        return self.dc if self.kind == "dc" else self.at(0.0)

    def _pulse_params(self) -> tuple[float, float, float, float, float, float, float]:
        a = self.args + [0.0] * (7 - len(self.args))
        v1, v2, td, tr, tf, pw, per = a[:7]
        step = self.tstep if self.tstep > 0 else 1e-9
        tr = tr if tr > 0 else step
        tf = tf if tf > 0 else step
        if pw <= 0:
            pw = self.tstop if self.tstop > 0 else 1e30
        if per <= 0:
            per = 1e30
        return v1, v2, td, tr, tf, pw, per

    def _pulse(self, t: float) -> float:
        v1, v2, td, tr, tf, pw, per = self._pulse_params()
        if t < td:
            return v1
        tt = (t - td) % per if per < 1e29 else t - td
        if tt < tr:
            return v1 + (v2 - v1) * tt / tr
        if tt < tr + pw:
            return v2
        if tt < tr + pw + tf:
            return v2 + (v1 - v2) * (tt - tr - pw) / tf
        return v1

    def _sin(self, t: float) -> float:
        a = self.args + [0.0] * (6 - len(self.args))
        vo, va, freq, td, theta, phase = a[:6]
        if freq <= 0 and self.tstop > 0:
            freq = 1.0 / self.tstop
        if t < td:
            return vo + va * math.sin(math.radians(phase))
        x = t - td
        return vo + va * math.exp(-x * theta) * math.sin(2 * math.pi * freq * x + math.radians(phase))

    def _pwl(self, t: float) -> float:
        pts = self.args
        if t <= pts[0]:
            return pts[1]
        for k in range(2, len(pts), 2):
            t1, v1 = pts[k], pts[k + 1]
            if t <= t1:
                t0, v0 = pts[k - 2], pts[k - 1]
                if t1 == t0:
                    return v1
                return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        return pts[-1]

    def breakpoints(self, tstop: float) -> list[float]:
        """Times where the waveform has a corner; the integrator must land on them."""
        out: list[float] = []
        if self.kind == "pulse":
            _v1, _v2, td, tr, tf, pw, per = self._pulse_params()
            start = td
            while start <= tstop and len(out) < 100000:
                for dt in (0.0, tr, tr + pw, tr + pw + tf):
                    out.append(start + dt)
                if per >= 1e29:
                    break
                start += per
        elif self.kind == "pwl":
            out.extend(self.args[0::2])
        elif self.kind == "sin" and len(self.args) > 3:
            out.append(self.args[3])
        return [t for t in out if 0.0 < t <= tstop]
