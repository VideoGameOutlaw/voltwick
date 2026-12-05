"""Plant realistic simulator bugs one at a time and check that the test suite catches each.

Each bug is a single text substitution in a copy of the project. The listed tests must
fail with the bug in place (and the full suite must pass without it).
Run from anywhere: python bench/planted_bugs.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BUGS = [
    (
        "capacitor companion model: wrong sign of the history current in trapezoidal",
        "src/voltwick/circuit.py",
        "i = self.ag0 * (q - q1) - self.ih[slot]",
        "i = self.ag0 * (q - q1) + self.ih[slot]",
        ["tests/test_linear.py::test_lc_tank_trapezoidal_conserves_energy", "tests/test_linear.py::test_rc_step_response"],
    ),
    (
        "pnjlim disabled: junction voltages jump along the exponential",
        "src/voltwick/devices/semis.py",
        "if vnew > vcrit and abs(vnew - vold) > 2 * vt:",
        "if False:",
        ["tests/test_nonlinear.py::test_pnjlim_keeps_newton_short"],
    ),
    (
        "AC analysis uses the large-signal conductance Id/Vd instead of dId/dVd",
        "src/voltwick/devices/semis.py",
        "ctx.admittance(self.na, self.n[1], self.gd + 1j * ctx.omega * self.cap)",
        "ctx.admittance(self.na, self.n[1], self.id / self.vd_old + 1j * ctx.omega * self.cap)",
        ["tests/test_nonlinear.py::test_diode_ac_uses_small_signal_conductance"],
    ),
    (
        "LTE timestep control skips inductor fluxes",
        "src/voltwick/transient.py",
        "        err = abs(err)\n",
        "        if kind == 'l':\n            continue\n        err = abs(err)\n",
        ["tests/test_linear.py::test_rl_step_response_with_free_step_size"],
    ),
    (
        "F (CCCS) source drives its current in the wrong direction",
        "src/voltwick/devices/linear.py",
        "ctx.add(a, self.cbr, self.gain)\n        ctx.add(b, self.cbr, -self.gain)",
        "ctx.add(a, self.cbr, -self.gain)\n        ctx.add(b, self.cbr, self.gain)",
        ["tests/test_linear.py::test_controlled_sources"],
    ),
    (
        "Gear-2 leading coefficient written for a constant step only",
        "src/voltwick/circuit.py",
        "self.ag0 = (1 + 2 * w) / ((1 + w) * h)",
        "self.ag0 = 1.5 / h",
        ["tests/test_linear.py::test_lc_tank_gear_damps", "tests/test_linear.py::test_rl_step_response_with_free_step_size"],
    ),
    (
        "Early effect with the wrong sign (collector current falls as VCE rises)",
        "src/voltwick/devices/semis.py",
        "kq = 1.0 - (vbc / self.vaf if self.vaf < INF else 0.0)",
        "kq = 1.0 + (vbc / self.vaf if self.vaf < INF else 0.0)",
        ["tests/test_nonlinear.py::test_pnp_mirror_of_npn"],
    ),
]


def run_tests(where: str, tests: list[str]) -> bool:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=where,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def main() -> int:
    caught = 0
    for title, path, old, new, tests in BUGS:
        with tempfile.TemporaryDirectory() as tmp:
            for part in ("src", "tests", "examples", "pyproject.toml"):
                src = os.path.join(ROOT, part)
                dst = os.path.join(tmp, part)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
                else:
                    shutil.copy(src, dst)
            target = os.path.join(tmp, path)
            with open(target, encoding="utf-8") as fh:
                text = fh.read()
            if text.count(old) != 1:
                print(f"SETUP ERROR  {title}: pattern found {text.count(old)} times in {path}")
                return 2
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(text.replace(old, new))
            passed = run_tests(tmp, tests)
        status = "missed" if passed else "caught"
        caught += 0 if passed else 1
        print(f"{status:<7} {title}")
    print(f"{caught}/{len(BUGS)} planted bugs caught")
    return 0 if caught == len(BUGS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
