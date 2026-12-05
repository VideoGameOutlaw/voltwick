"""Measure simulator throughput: a 500-node RC ladder and Newton effort on nonlinear circuits.

python bench/perf.py [--nodes 500]
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from voltwick import simulate, simulate_file  # noqa: E402

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def ladder(n: int) -> str:
    lines = [f"RC ladder with {n} nodes", "V1 n0 0 pulse(0 1 0 1u 1u 1 2)"]
    for k in range(1, n + 1):
        lines.append(f"R{k} n{k - 1} n{k} 100")
        lines.append(f"C{k} n{k} 0 1n")
    lines += ["* tstep 100n, 2000 steps at most", ".tran 100n 200u", f".save v(n{n // 2}) v(n{n})", ".end"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=500)
    args = ap.parse_args()
    print(f"Python {platform.python_version()} on {platform.machine()} ({platform.system()})")
    t0 = time.perf_counter()
    res = simulate(ladder(args.nodes))[0]
    dt = time.perf_counter() - t0
    pts = len(res.x)
    print(
        f"RC ladder, {args.nodes} nodes: {pts} timepoints in {dt:.2f} s = {pts / dt:.0f} points/s "
        f"({res.log['rejected_lte']} LTE rejections, 1 Newton iteration per step: linear circuit)"
    )
    for name in ("ring_oscillator", "wien_bridge", "bjt_amplifier"):
        t0 = time.perf_counter()
        results = simulate_file(os.path.join(EXAMPLES, f"{name}.cir"))
        dt = time.perf_counter() - t0
        tran = next(r for r in results if r.kind == "tran")
        steps = tran.log["newton_per_step"]
        mean = sum(steps) / len(steps)
        print(
            f"{name}: {len(steps)} accepted steps, {tran.log['rejected_lte']} LTE rejections, "
            f"{mean:.2f} Newton iterations per accepted step (max {max(steps)}), {dt:.2f} s"
        )


if __name__ == "__main__":
    main()
