"""Run every analysis in a netlist and collect the results."""

from __future__ import annotations

from typing import Any

from .circuit import Circuit
from .engine import Engine, Result
from .parser import parse_file, parse_netlist
from .transient import run_tran


def run_circuit(ckt: Circuit) -> list[Result]:
    """Run the analyses in netlist order; a circuit with none gets an operating point."""
    analyses = ckt.analyses or []
    results: list[Result] = []
    if not analyses:
        return [Engine(ckt).run_op()]
    for an in analyses:
        eng = Engine(ckt)
        a: dict[str, Any] = an.args
        if an.kind == "op":
            results.append(eng.run_op())
        elif an.kind == "dc":
            results.append(eng.run_dc(a["sweeps"]))
        elif an.kind == "ac":
            results.append(eng.run_ac(a["sweep"], a["n"], a["fstart"], a["fstop"]))
        elif an.kind == "tran":
            results.append(run_tran(eng, a["tstep"], a["tstop"], a["tstart"], a["tmax"], a["uic"]))
    return results


def simulate(text: str, filename: str = "<netlist>") -> list[Result]:
    """Parse netlist text and run it."""
    return run_circuit(parse_netlist(text, filename))


def simulate_file(path: str) -> list[Result]:
    return run_circuit(parse_file(path))
