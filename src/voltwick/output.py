"""CSV, SPICE-style ASCII raw and JSON writers for analysis results."""

from __future__ import annotations

import cmath
import json
import math
from typing import Any

from .engine import Result


def columns(res: Result) -> tuple[list[str], list[list[float]]]:
    """Real-valued columns; AC vectors become magnitude in dB and phase in degrees."""
    names: list[str] = [res.xname] if res.xname else []
    cols: list[list[float]] = [list(res.x)] if res.xname else []
    for nm, vec in res.data.items():
        if res.kind == "ac":
            names += [f"db({nm})", f"ph({nm})"]
            cols.append([20 * math.log10(abs(v)) if abs(v) > 0 else -400.0 for v in vec])
            cols.append([math.degrees(cmath.phase(v)) for v in vec])
        else:
            names.append(nm)
            cols.append([float(v) for v in vec])
    return names, cols


def to_csv(res: Result) -> str:
    names, cols = columns(res)
    lines = [",".join(names)]
    for row in zip(*cols):
        lines.append(",".join(f"{v:.9g}" for v in row))
    return "\n".join(lines) + "\n"


def to_raw(res: Result, title: str) -> str:
    """ASCII raw file in the layout SPICE uses (complex values as re,im)."""
    xname = res.xname or "point"
    xs = res.x if res.xname else [0.0]
    names = [xname] + list(res.data)
    complex_data = res.kind == "ac"
    plot = {"op": "Operating Point", "dc": "DC transfer characteristic", "tran": "Transient Analysis", "ac": "AC Analysis"}
    out = [
        f"Title: {title}",
        f"Plotname: {plot[res.kind]}",
        f"Flags: {'complex' if complex_data else 'real'}",
        f"No. Variables: {len(names)}",
        f"No. Points: {len(xs)}",
        "Variables:",
    ]
    for k, nm in enumerate(names):
        kind = {"time": "time", "frequency": "frequency"}.get(nm, "current" if nm.startswith("i(") else "voltage")
        out.append(f"\t{k}\t{nm}\t{kind}")
    out.append("Values:")
    for p, xv in enumerate(xs):
        vals = [complex(xv)] + [complex(res.data[nm][p]) for nm in res.data]
        for k, v in enumerate(vals):
            cell = f"{v.real:.12e},{v.imag:.12e}" if complex_data else f"{v.real:.12e}"
            out.append(f"{p if k == 0 else ''}\t{cell}")
    return "\n".join(out) + "\n"


def to_jsonable(res: Result) -> dict[str, Any]:
    names, cols = columns(res)
    return {"kind": res.kind, "columns": names, "data": cols, "log": res.log}


def dump_json(results: list[Result], extra: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = dict(extra or {})
    payload["analyses"] = [to_jsonable(r) for r in results]
    return json.dumps(payload, separators=(",", ":"))
