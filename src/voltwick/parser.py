"""SPICE netlist reader: lines, includes, parameters, models and subcircuit flattening."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .circuit import GROUND_NAMES, Analysis, Circuit, Device
from .devices.linear import CCCS, CCVS, VCCS, VCVS, Capacitor, Inductor, ISource, Resistor, VSource
from .devices.mosfet import MOSFET
from .devices.semis import BJT, Diode
from .errors import NetlistError
from .units import ExpressionError, value_of
from .waveforms import Waveform


@dataclass
class Line:
    text: str
    filename: str
    lineno: int
    raw: str

    def error(self, message: str) -> NetlistError:
        return NetlistError(message, self.filename, self.lineno, self.raw)


@dataclass
class Subckt:
    name: str
    ports: list[str]
    defaults: dict[str, str]
    body: list[Line] = field(default_factory=list)


@dataclass
class Model:
    name: str
    kind: str
    params: dict[str, float]


_MODEL_KINDS = {"d", "npn", "pnp", "nmos", "pmos"}


def read_lines(text: str, filename: str, depth: int = 0, top: bool = True) -> tuple[str, list[Line]]:
    """Join continuations, drop comments, expand .include. Returns (title, logical lines)."""
    if depth > 10:
        raise NetlistError(".include nested more than 10 levels deep (include loop?)", filename)
    raw_lines = text.splitlines()
    title = ""
    if top and raw_lines:
        title = raw_lines[0].strip()
        raw_lines = raw_lines[1:]
        start = 2
    else:
        start = 1
    out: list[Line] = []
    for k, raw in enumerate(raw_lines):
        lineno = k + start
        s = raw.strip()
        if not s or s.startswith("*"):
            continue
        s = re.split(r";|\$ |//", s, maxsplit=1)[0].rstrip()
        if not s:
            continue
        if s.startswith("+"):
            if not out:
                raise NetlistError("continuation line '+' with nothing to continue", filename, lineno, raw)
            prev = out[-1]
            out[-1] = Line(prev.text + " " + s[1:].strip().lower(), prev.filename, prev.lineno, prev.raw + "\n" + raw)
            continue
        low = s.lower()
        if low.startswith(".include") or low.startswith(".inc "):
            parts = s.split(None, 1)
            if len(parts) < 2:
                raise NetlistError(".include needs a file name", filename, lineno, raw)
            path = parts[1].strip().strip("'\"")
            base = os.path.dirname(filename) if os.path.exists(filename) else "."
            full = os.path.join(base, path)
            try:
                with open(full, encoding="utf-8") as fh:
                    sub = fh.read()
            except OSError as exc:
                raise NetlistError(f"cannot read include file '{path}': {exc.strerror}", filename, lineno, raw) from exc
            out.extend(read_lines(sub, full, depth + 1, top=False)[1])
            continue
        out.append(Line(low, filename, lineno, raw))
    return title, out


def tokenize(text: str) -> list[str]:
    """Split on whitespace, commas and parentheses, keeping {...} and '...' whole; join k = v."""
    tokens: list[str] = []
    cur = ""
    depth = 0
    quote = False
    for ch in text:
        if quote:
            cur += ch
            if ch == "'":
                quote = False
            continue
        if ch == "'" and depth == 0:
            quote = True
            cur += ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if depth == 0 and ch in " \t,()":
            if cur:
                tokens.append(cur)
            cur = ""
            continue
        if depth == 0 and ch == "=":
            if cur:
                tokens.append(cur)
            tokens.append("=")
            cur = ""
            continue
        cur += ch
    if cur:
        tokens.append(cur)
    merged: list[str] = []
    k = 0
    while k < len(tokens):
        if k + 2 < len(tokens) and tokens[k + 1] == "=":
            merged.append(f"{tokens[k]}={tokens[k + 2]}")
            k += 3
        else:
            merged.append(tokens[k])
            k += 1
    return merged


def split_kv(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    pos: list[str] = []
    kv: dict[str, str] = {}
    for t in tokens:
        if "=" in t and not t.startswith("{") and not t.startswith("'"):
            k, v = t.split("=", 1)
            kv[k] = v
        else:
            pos.append(t)
    return pos, kv


class Parser:
    def __init__(self) -> None:
        self.models: dict[str, Model] = {}
        self.subckts: dict[str, Subckt] = {}
        self.ckt = Circuit()
        # Node names written at top level, and names made for subcircuit-internal nodes,
        # so that a top-level node literally called 'x1.n' cannot silently merge with one.
        self.top_nodes: set[str] = set()
        self.internal_nodes: dict[str, Line] = {}

    def val(self, token: str, params: dict[str, float], line: Line, what: str) -> float:
        try:
            return value_of(token, params)
        except ExpressionError as exc:
            raise line.error(f"bad {what} '{token}': {exc}") from exc

    def parse(self, text: str, filename: str = "<netlist>") -> Circuit:
        title, lines = read_lines(text, filename)
        self.ckt.title = title
        self.ckt.netlist_text = text
        params: dict[str, float] = {}
        top: list[Line] = []
        cur_sub: Subckt | None = None
        for line in lines:
            tok = tokenize(line.text)
            head = tok[0]
            if head == ".subckt":
                if cur_sub is not None:
                    raise line.error("nested .subckt definitions are not supported; define it at top level")
                if len(tok) < 2:
                    raise line.error(".subckt needs a name")
                pos, kv = split_kv([t for t in tok[2:] if t != "params:"])
                cur_sub = Subckt(tok[1], pos, kv)
                continue
            if head == ".ends":
                if cur_sub is None:
                    raise line.error(".ends without .subckt")
                self.subckts[cur_sub.name] = cur_sub
                cur_sub = None
                continue
            if cur_sub is not None:
                if head == ".model":
                    self.model(tok, params, line)
                else:
                    cur_sub.body.append(line)
                continue
            if head == ".param":
                _, kv = split_kv(tok[1:])
                for k, v in kv.items():
                    params[k] = self.val(v, params, line, f"parameter {k}")
                continue
            if head == ".model":
                self.model(tok, params, line)
                continue
            top.append(line)
        if cur_sub is not None:
            raise NetlistError(f".subckt {cur_sub.name} is missing its .ends", filename)
        for line in top:
            tok = tokenize(line.text)
            if tok[0].startswith("."):
                self.control(tok, params, line)
            else:
                self.element(tok, line, "", {}, params, 0)
        if not self.ckt.devices:
            raise NetlistError("the netlist contains no elements", filename)
        clash = sorted(self.top_nodes & self.internal_nodes.keys())
        if clash:
            raise self.internal_nodes[clash[0]].error(
                f"node '{clash[0]}' is both a top-level node and an internal node of a subcircuit instance; rename it"
            )
        return self.ckt

    def model(self, tok: list[str], params: dict[str, float], line: Line) -> None:
        if len(tok) < 3:
            raise line.error(".model needs a name and a type")
        name, kind = tok[1], tok[2]
        if kind not in _MODEL_KINDS:
            raise line.error(f"unsupported model type '{kind}' (supported: {', '.join(sorted(_MODEL_KINDS))})")
        pos, kv = split_kv(tok[3:])
        if pos:
            raise line.error(f"model parameters must be name=value, found '{pos[0]}'")
        values = {k: self.val(v, params, line, f"model parameter {k}") for k, v in kv.items()}
        level = values.get("level", 1)
        if kind in ("nmos", "pmos") and level != 1:
            raise line.error(f"MOSFET level {level:g} is not implemented; only level 1 (Shichman-Hodges)")
        self.models[name] = Model(name, kind, values)

    def control(self, tok: list[str], params: dict[str, float], line: Line) -> None:
        head = tok[0]
        ckt = self.ckt

        def v(t: str, what: str) -> float:
            return self.val(t, params, line, what)

        if head == ".end":
            return
        if head == ".op":
            ckt.analyses.append(Analysis("op"))
        elif head == ".tran":
            pos = [t for t in tok[1:] if t != "uic"]
            if len(pos) < 2:
                raise line.error(".tran needs at least tstep and tstop")
            vals = [v(t, ".tran value") for t in pos]
            if vals[1] <= 0 or vals[0] <= 0:
                raise line.error(".tran tstep and tstop must be positive")
            ckt.analyses.append(
                Analysis(
                    "tran",
                    {
                        "tstep": vals[0],
                        "tstop": vals[1],
                        "tstart": vals[2] if len(vals) > 2 else 0.0,
                        "tmax": vals[3] if len(vals) > 3 else 0.0,
                        "uic": "uic" in tok,
                    },
                )
            )
        elif head == ".ac":
            if len(tok) != 5 or tok[1] not in ("dec", "oct", "lin"):
                raise line.error(".ac syntax is: .ac dec|oct|lin points fstart fstop")
            n = int(v(tok[2], "point count"))
            f1, f2 = v(tok[3], "start frequency"), v(tok[4], "stop frequency")
            if n < 1 or f1 <= 0 or f2 < f1:
                raise line.error(".ac needs points >= 1 and 0 < fstart <= fstop")
            ckt.analyses.append(Analysis("ac", {"sweep": tok[1], "n": n, "fstart": f1, "fstop": f2}))
        elif head == ".dc":
            args = tok[1:]
            if len(args) not in (4, 8):
                raise line.error(".dc syntax is: .dc src start stop step [src2 start2 stop2 step2]")
            sweeps = []
            for k in range(0, len(args), 4):
                vals = [v(t, ".dc value") for t in args[k + 1 : k + 4]]
                if vals[2] == 0 or (vals[1] - vals[0]) / vals[2] < 0:
                    raise line.error(".dc step must be non-zero and point from start to stop")
                sweeps.append({"source": args[k], "start": vals[0], "stop": vals[1], "step": vals[2]})
            ckt.analyses.append(Analysis("dc", {"sweeps": sweeps}))
        elif head in (".options", ".option", ".opt"):
            _, kv = split_kv(tok[1:])
            for key, raw in kv.items():
                if key == "method":
                    if raw not in ("trap", "trapezoidal", "gear"):
                        raise line.error(f"unknown integration method '{raw}' (use trap or gear)")
                    ckt.options.method = "gear" if raw == "gear" else "trap"
                elif hasattr(ckt.options, key) and key not in ("method", "vt"):
                    cur = getattr(ckt.options, key)
                    val = v(raw, f"option {key}")
                    setattr(ckt.options, key, int(val) if isinstance(cur, int) else val)
                else:
                    raise line.error(f"unknown option '{key}'")
        elif head == ".temp":
            ckt.options.temp = v(tok[1], "temperature")
        elif head in (".ic", ".nodeset"):
            target = ckt.ic if head == ".ic" else ckt.nodeset
            body = line.text.split(None, 1)[1] if " " in line.text else ""
            pairs = re.findall(r"v\(\s*([^)\s]+)\s*\)\s*=\s*(\{[^}]*\}|\S+)", body)
            if not pairs:
                raise line.error(f"{head} expects v(node)=value")
            for nm, raw in pairs:
                target[nm] = v(raw, f"{head} value")
        elif head in (".save", ".print", ".plot", ".probe"):
            found = re.findall(r"([vi])\(\s*([^)]+?)\s*\)", line.text)
            for kind, inner in found:
                ckt.saves.append(f"{kind}({inner.replace(' ', '')})")
        elif head == ".noise":
            raise line.error(".noise analysis is not implemented")
        elif head in (".global", ".width", ".title"):
            return
        else:
            raise line.error(f"unknown control line '{head}'")

    def element(
        self, tok: list[str], line: Line, prefix: str, nodemap: dict[str, str], params: dict[str, float], depth: int
    ) -> None:
        local = tok[0]
        letter = local[0]
        name = prefix + local

        def node(nm: str) -> str:
            if nm in GROUND_NAMES:
                return "0"
            if nm in nodemap:
                return nodemap[nm]
            if prefix:
                self.internal_nodes.setdefault(prefix + nm, line)
            else:
                self.top_nodes.add(nm)
            return prefix + nm

        def need(count: int, syntax: str) -> None:
            if len(tok) < count:
                raise line.error(f"{local}: too few fields; syntax is '{syntax}'")

        def num(t: str, what: str) -> float:
            return self.val(t, params, line, f"{what} of {local}")

        if letter in "rcl":
            need(4, f"{letter}name n1 n2 value")
            pos, kv = split_kv(tok[1:])
            if len(pos) < 3:
                key = {"r": "r", "c": "c", "l": "l"}[letter]
                if key not in kv:
                    raise line.error(f"{local}: missing value")
                pos.append(kv[key])
            value = num(pos[2], "value")
            nodes = [node(pos[0]), node(pos[1])]
            ic = num(kv["ic"], "ic") if "ic" in kv else None
            dev: Device
            if letter == "r":
                if value == 0:
                    raise line.error(f"{local}: zero resistance; use a 0 V source for a short")
                dev = Resistor(name, nodes, value)
            elif letter == "c":
                dev = Capacitor(name, nodes, value, ic)
            else:
                dev = Inductor(name, nodes, value, ic)
            self.ckt.add(dev)
        elif letter in "vi":
            need(3, f"{letter}name n+ n- [dc v] [ac mag [phase]] [pulse|sin|pwl(...)]")
            wave, mag, phase = self.source_spec(tok[3:], params, line, local)
            cls = VSource if letter == "v" else ISource
            self.ckt.add(cls(name, [node(tok[1]), node(tok[2])], wave, mag, phase))
        elif letter in "eg":
            need(6, f"{letter}name n+ n- nc+ nc- gain")
            if len(tok) > 6 or "=" in tok[5]:
                raise line.error(f"{local}: only linear controlled sources 'n+ n- nc+ nc- gain' are supported")
            nodes = [node(t) for t in tok[1:5]]
            gain = num(tok[5], "gain")
            self.ckt.add(VCVS(name, nodes, gain) if letter == "e" else VCCS(name, nodes, gain))
        elif letter in "fh":
            need(5, f"{letter}name n+ n- vcontrol gain")
            nodes = [node(tok[1]), node(tok[2])]
            ctrl = prefix + tok[3]
            gain = num(tok[4], "gain")
            self.ckt.add(CCCS(name, nodes, ctrl, gain) if letter == "f" else CCVS(name, nodes, ctrl, gain))
        elif letter == "d":
            need(4, "dname anode cathode model [area]")
            m = self.lookup_model(tok[3], ("d",), line)
            area = num(tok[4], "area") if len(tok) > 4 else 1.0
            self.ckt.add(Diode(name, [node(tok[1]), node(tok[2])], m.params, area))
        elif letter == "q":
            need(5, "qname c b e [substrate] model [area]")
            pos, _kv = split_kv(tok[1:])
            idx = 3 if pos[3] in self.models else 4
            if idx >= len(pos):
                raise line.error(f"{local}: no model found among '{' '.join(pos[3:])}'")
            m = self.lookup_model(pos[idx], ("npn", "pnp"), line)
            area = num(pos[idx + 1], "area") if len(pos) > idx + 1 else 1.0
            pol = 1 if m.kind == "npn" else -1
            self.ckt.add(BJT(name, [node(t) for t in pos[:3]], m.params, pol, area))
        elif letter == "m":
            need(6, "mname d g s b model [w=..] [l=..]")
            pos, kv = split_kv(tok[1:])
            if len(pos) < 5:
                raise line.error(f"{local}: needs four nodes and a model")
            m = self.lookup_model(pos[4], ("nmos", "pmos"), line)
            w = num(kv["w"], "w") if "w" in kv else 100e-6
            length = num(kv["l"], "l") if "l" in kv else 100e-6
            if w <= 0 or length <= 0:
                raise line.error(f"{local}: w and l must be positive")
            pol = 1 if m.kind == "nmos" else -1
            geometry: dict[str, float] = {k: num(kv[k], k) for k in ("ad", "as", "pd", "ps") if k in kv}
            self.ckt.add(MOSFET(name, [node(t) for t in pos[:4]], m.params, pol, w, length, geometry))
        elif letter == "x":
            self.instance(tok, line, prefix, node, params, depth)
        else:
            raise line.error(f"unknown element type '{letter}' in '{local}'")

    def lookup_model(self, name: str, kinds: tuple[str, ...], line: Line) -> Model:
        m = self.models.get(name)
        if m is None:
            raise line.error(f"model '{name}' is not defined (.model {name} ...)")
        if m.kind not in kinds:
            raise line.error(f"model '{name}' is type {m.kind}, expected {' or '.join(kinds)}")
        return m

    def instance(self, tok: list[str], line: Line, prefix: str, node: object, params: dict[str, float], depth: int) -> None:
        if depth > 20:
            raise line.error("subcircuits nested more than 20 deep (recursive definition?)")
        pos, kv = split_kv([t for t in tok[1:] if t != "params:"])
        if not pos:
            raise line.error(f"{tok[0]}: missing subcircuit name")
        subname = pos[-1]
        sub = self.subckts.get(subname)
        if sub is None:
            raise line.error(f"subcircuit '{subname}' is not defined")
        actual = pos[:-1]
        if len(actual) != len(sub.ports):
            raise line.error(f"{tok[0]}: subcircuit {subname} has {len(sub.ports)} ports, {len(actual)} given")
        assert callable(node)
        nodemap = {port: node(a) for port, a in zip(sub.ports, actual)}
        local: dict[str, float] = dict(params)
        for k, v in sub.defaults.items():
            local[k] = self.val(v, local, line, f"default of parameter {k}")
        for k, v in kv.items():
            if k not in sub.defaults:
                raise line.error(f"{tok[0]}: subcircuit {subname} has no parameter '{k}'")
            local[k] = self.val(v, params, line, f"parameter {k}")
        inner = prefix + tok[0] + "."
        for body in sub.body:
            btok = tokenize(body.text)
            if btok[0].startswith("."):
                if btok[0] == ".param":
                    _, pkv = split_kv(btok[1:])
                    for k, v in pkv.items():
                        local[k] = self.val(v, local, body, f"parameter {k}")
                    continue
                raise body.error(f"'{btok[0]}' is not allowed inside a subcircuit")
            self.element(btok, body, inner, nodemap, local, depth + 1)

    def source_spec(self, tok: list[str], params: dict[str, float], line: Line, local: str) -> tuple[Waveform, float, float]:
        wave = Waveform()
        mag = 0.0
        phase = 0.0
        k = 0

        def num(t: str) -> float:
            return self.val(t, params, line, f"value in {local}")

        def is_num(t: str) -> bool:
            try:
                value_of(t, params)
                return True
            except ExpressionError:
                return False

        while k < len(tok):
            t = tok[k]
            if t == "dc":
                if k + 1 >= len(tok):
                    raise line.error(f"{local}: 'dc' needs a value")
                wave.dc = num(tok[k + 1])
                k += 2
            elif t == "ac":
                mag = 1.0
                k += 1
                if k < len(tok) and is_num(tok[k]):
                    mag = num(tok[k])
                    k += 1
                    if k < len(tok) and is_num(tok[k]):
                        phase = num(tok[k])
                        k += 1
            elif t in ("pulse", "sin", "pwl"):
                k += 1
                args: list[float] = []
                while k < len(tok) and tok[k] not in ("dc", "ac", "pulse", "sin", "pwl") and is_num(tok[k]):
                    args.append(num(tok[k]))
                    k += 1
                if t == "pulse" and len(args) < 2:
                    raise line.error(f"{local}: PULSE needs at least v1 and v2")
                if t == "sin" and len(args) < 2:
                    raise line.error(f"{local}: SIN needs at least vo and va")
                if t == "pwl":
                    if len(args) < 2 or len(args) % 2:
                        raise line.error(f"{local}: PWL needs time/value pairs")
                    times = args[0::2]
                    if any(b < a for a, b in zip(times, times[1:])):
                        raise line.error(f"{local}: PWL times must not decrease")
                dc = wave.dc
                wave = Waveform(t, dc, args)
                if dc == 0.0:
                    wave.dc = wave.at(0.0)
            elif k == 0:
                wave.dc = num(t)
                k += 1
            else:
                raise line.error(f"{local}: unexpected '{t}' in source specification")
        return wave, mag, phase


def parse_netlist(text: str, filename: str = "<netlist>") -> Circuit:
    return Parser().parse(text, filename)


def parse_file(path: str) -> Circuit:
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        raise NetlistError(f"cannot read netlist: {exc.strerror}", path) from exc
    return Parser().parse(text, path)
