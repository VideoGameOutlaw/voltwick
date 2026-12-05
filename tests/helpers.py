from __future__ import annotations

import os

from voltwick import Result, simulate

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def run(netlist: str) -> list[Result]:
    return simulate("test\n" + netlist.strip() + "\n")


def run1(netlist: str) -> Result:
    return run(netlist)[0]


def crossings(xs: list[float], ys: list[float], level: float) -> list[float]:
    """Rising crossings of a level, linearly interpolated."""
    out = []
    for k in range(1, len(ys)):
        if ys[k - 1] < level <= ys[k]:
            out.append(xs[k - 1] + (xs[k] - xs[k - 1]) * (level - ys[k - 1]) / (ys[k] - ys[k - 1]))
    return out
