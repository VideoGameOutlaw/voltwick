"""The flattened circuit, its unknowns, reactive state store and the stamping context."""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import SingularMatrixError
from .waveforms import Waveform

GROUND = -1
GROUND_NAMES = {"0", "gnd", "gnd!"}


@dataclass
class Options:
    reltol: float = 1e-3
    abstol: float = 1e-12
    vntol: float = 1e-6
    chgtol: float = 1e-14
    trtol: float = 7.0
    gmin: float = 1e-12
    itl1: int = 100
    itl4: int = 50
    method: str = "trap"
    rshunt: float = 0.0
    temp: float = 27.0
    tnom: float = 27.0

    @property
    def vt(self) -> float:
        return thermal_voltage(self.temp)


def thermal_voltage(celsius: float) -> float:
    """kT/q in volts at a temperature in degrees Celsius."""
    return 1.380649e-23 * (celsius + 273.15) / 1.602176634e-19


class StateStore:
    """Charges (capacitors) and fluxes (inductors) with their history for integration.

    Slot kinds: 'c' for charge, whose derivative is a current; 'l' for flux, whose
    derivative is a voltage. The integrator writes ``i = ag0 * q + hist``.
    """

    def __init__(self) -> None:
        self.kind: list[str] = []
        self.owner: list[str] = []
        self.q: list[float] = []
        self.i: list[float] = []
        self.qh: list[list[float]] = [[], [], []]
        self.ih: list[float] = []
        self.th: list[float] = [0.0, 0.0, 0.0]
        self.npast = 0
        self.method = "be"
        self.h = 1.0
        self.hprev = 1.0
        self.ag0 = 0.0

    def alloc(self, kind: str, owner: str) -> int:
        self.kind.append(kind)
        self.owner.append(owner)
        self.q.append(0.0)
        self.i.append(0.0)
        for h in self.qh:
            h.append(0.0)
        self.ih.append(0.0)
        return len(self.q) - 1

    def set_coefficients(self, method: str, h: float, hprev: float) -> None:
        self.method, self.h, self.hprev = method, h, hprev
        if method == "trap":
            self.ag0 = 2.0 / h
        elif method == "gear":
            w = h / hprev
            self.ag0 = (1 + 2 * w) / ((1 + w) * h)
        else:
            self.ag0 = 1.0 / h

    def integrate(self, slot: int, q: float) -> float:
        """Store charge q for this slot and return its derivative under the current method."""
        self.q[slot] = q
        h = self.h
        q1 = self.qh[0][slot]
        if self.method == "trap":
            i = self.ag0 * (q - q1) - self.ih[slot]
        elif self.method == "gear":
            w = h / self.hprev
            q2 = self.qh[1][slot]
            i = self.ag0 * q + (-(1 + w) * q1 + w * w / (1 + w) * q2) / h
        else:
            i = (q - q1) / h
        self.i[slot] = i
        return i

    def accept(self, t: float) -> None:
        self.qh[2] = self.qh[1]
        self.qh[1] = self.qh[0]
        self.qh[0] = list(self.q)
        self.ih = list(self.i)
        self.th = [t, self.th[0], self.th[1]]
        self.npast += 1

    def reset_history(self, t: float) -> None:
        """Start integration from the current q values (after the operating point)."""
        self.qh = [list(self.q), list(self.q), list(self.q)]
        self.ih = list(self.i)
        self.th = [t, t, t]
        self.npast = 1


class Ctx:
    """Everything a device needs to stamp itself for one Newton iteration."""

    def __init__(self, ckt: Circuit) -> None:
        self.ckt = ckt
        self.n = ckt.size
        self.A: list[dict[int, float]] = []
        self.b: list[float] = []
        self.x: list[float] = [0.0] * self.n
        self.mode = "dc"
        self.time = 0.0
        self.srcfact = 1.0
        self.gmin = ckt.options.gmin
        self.gshunt = 0.0
        self.noncon = 0
        self.limited: list[str] = []
        self.states = ckt.states
        self.vt = ckt.options.vt

    def begin(self, x: list[float]) -> None:
        self.x = x
        self.A = [{} for _ in range(self.n)]
        self.b = [0.0] * self.n
        self.noncon = 0
        self.limited = []

    def limit(self, device: str) -> None:
        """A device clipped its junction voltages this iteration, so it cannot be converged yet."""
        self.noncon += 1
        self.limited.append(device)

    def v(self, i: int) -> float:
        return self.x[i] if i >= 0 else 0.0

    def add(self, i: int, j: int, val: float) -> None:
        if i >= 0 and j >= 0:
            row = self.A[i]
            row[j] = row.get(j, 0.0) + val

    def conductance(self, a: int, b: int, g: float) -> None:
        if a >= 0:
            ra = self.A[a]
            ra[a] = ra.get(a, 0.0) + g
            if b >= 0:
                ra[b] = ra.get(b, 0.0) - g
        if b >= 0:
            rb = self.A[b]
            rb[b] = rb.get(b, 0.0) + g
            if a >= 0:
                rb[a] = rb.get(a, 0.0) - g

    def transconductance(self, a: int, b: int, c: int, d: int, g: float) -> None:
        """Current g * (v(c) - v(d)) flowing out of node a into node b through the element."""
        self.add(a, c, g)
        self.add(a, d, -g)
        self.add(b, c, -g)
        self.add(b, d, g)

    def current(self, a: int, b: int, i: float) -> None:
        """A current i leaving node a and entering node b through the element."""
        if a >= 0:
            self.b[a] -= i
        if b >= 0:
            self.b[b] += i


class ACCtx:
    """Complex stamping context for small-signal analysis at angular frequency omega."""

    def __init__(self, ckt: Circuit, omega: float, x_op: list[float]) -> None:
        self.ckt = ckt
        self.omega = omega
        self.x = x_op
        self.A: list[dict[int, complex]] = [{} for _ in range(ckt.size)]
        self.b: list[complex] = [0j] * ckt.size

    def add(self, i: int, j: int, val: complex) -> None:
        if i >= 0 and j >= 0:
            row = self.A[i]
            row[j] = row.get(j, 0j) + val

    def admittance(self, a: int, b: int, y: complex) -> None:
        self.add(a, a, y)
        self.add(b, b, y)
        self.add(a, b, -y)
        self.add(b, a, -y)

    def transconductance(self, a: int, b: int, c: int, d: int, g: complex) -> None:
        self.add(a, c, g)
        self.add(a, d, -g)
        self.add(b, c, -g)
        self.add(b, d, g)

    def current(self, a: int, b: int, i: complex) -> None:
        if a >= 0:
            self.b[a] -= i
        if b >= 0:
            self.b[b] += i


class Device:
    """Base class. Subclasses set ``letter`` and implement the stamping methods."""

    nonlinear = False
    letter = "?"

    def __init__(self, name: str, nodes: list[str]) -> None:
        self.name = name
        self.node_names = nodes
        self.n: list[int] = []

    def setup(self, ckt: Circuit) -> None:
        self.n = [ckt.node(nm) for nm in self.node_names]

    def bind(self, ckt: Circuit) -> None:
        """Second pass, after every device has its branches: resolve references."""

    def load(self, ctx: Ctx) -> None:
        raise NotImplementedError

    def ac_load(self, ctx: ACCtx) -> None:
        raise NotImplementedError

    def update_state(self, ctx: Ctx) -> None:
        """Recompute charges and fluxes at ctx.x without needing the stamps (default: full load)."""
        self.load(ctx)

    def has_state(self) -> bool:
        """True if the device owns charge or flux slots in the state store."""
        return False

    def init_state(self, ctx: Ctx, uic: bool) -> None:
        """Set reactive state from the operating point (or initial conditions with UIC)."""

    def dc_paths(self) -> list[tuple[int, int]]:
        """Node pairs joined by a conducting path at DC (for floating-node detection)."""
        return []

    def voltage_edges(self) -> list[tuple[int, int]]:
        """Node pairs whose voltage this device fixes (for source-loop detection)."""
        return []

    def waveforms(self) -> list[Waveform]:
        return []


@dataclass
class Analysis:
    kind: str
    args: dict[str, object] = field(default_factory=dict)


class Circuit:
    def __init__(self, title: str = "") -> None:
        self.title = title
        self.devices: list[Device] = []
        self.node_index: dict[str, int] = {}
        self.unknowns: list[str] = []
        self.branches: dict[str, int] = {}
        self.states = StateStore()
        self.options = Options()
        self.analyses: list[Analysis] = []
        self.ic: dict[str, float] = {}
        self.nodeset: dict[str, float] = {}
        self.saves: list[str] = []
        self.netlist_text = ""
        self.ready = False

    @property
    def size(self) -> int:
        return len(self.unknowns)

    @property
    def nonlinear(self) -> bool:
        return any(d.nonlinear for d in self.devices)

    def node(self, name: str) -> int:
        if name in GROUND_NAMES:
            return GROUND
        idx = self.node_index.get(name)
        if idx is None:
            idx = len(self.unknowns)
            self.node_index[name] = idx
            self.unknowns.append(f"v({name})")
        return idx

    def internal_node(self, device: str, suffix: str) -> int:
        return self.node(f"{device}#{suffix}")

    def branch(self, device: str) -> int:
        idx = len(self.unknowns)
        self.branches[device] = idx
        self.unknowns.append(f"i({device})")
        return idx

    def add(self, dev: Device) -> None:
        self.devices.append(dev)

    def find(self, name: str) -> Device | None:
        for d in self.devices:
            if d.name == name:
                return d
        return None

    def setup(self) -> None:
        if self.ready:
            return
        for d in self.devices:
            d.setup(self)
        for d in self.devices:
            d.bind(self)
        self.ready = True

    def node_name(self, idx: int) -> str:
        return self.unknowns[idx] if 0 <= idx < len(self.unknowns) else "ground"

    def check_topology(self) -> None:
        """Find floating nodes and loops of voltage-defined branches before solving."""
        parent = list(range(self.size + 1))
        g = self.size  # ground

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def key(i: int) -> int:
            return g if i < 0 else i

        vparent = list(range(self.size + 1))

        def vfind(a: int) -> int:
            while vparent[a] != a:
                vparent[a] = vparent[vparent[a]]
                a = vparent[a]
            return a

        for d in self.devices:
            for a, b in d.dc_paths() + d.voltage_edges():
                parent[find(key(a))] = find(key(b))
            for a, b in d.voltage_edges():
                ra, rb = vfind(key(a)), vfind(key(b))
                if ra == rb:
                    raise SingularMatrixError(
                        f"voltage source loop: {d.name} closes a loop of voltage sources and/or inductors "
                        f"between {self.node_name(a)} and {self.node_name(b)}; "
                        "their branch currents are undetermined (add a small series resistance)"
                    )
                vparent[ra] = rb
        if self.options.rshunt > 0:
            return
        floating = [nm for nm, i in self.node_index.items() if find(i) != find(g)]
        if floating:
            names = ", ".join(sorted(floating)[:10])
            raise SingularMatrixError(
                f"floating node(s) with no DC path to ground: {names}. "
                "Nodes reached only through capacitors, current sources or MOSFET gates have no defined "
                "DC voltage; add a resistor to ground or '.options rshunt=1e12'"
            )
