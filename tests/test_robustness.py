import os
import subprocess
import sys

import pytest
from helpers import EXAMPLES, run1

from voltwick import ConvergenceError, Engine, SingularMatrixError, parse_netlist

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
ENV = {**os.environ, "PYTHONPATH": SRC}


def test_floating_node_is_named() -> None:
    with pytest.raises(SingularMatrixError) as info:
        run1("V1 a 0 1\nR1 a 0 1k\nC1 a float 1u\nR2 float other 1k\n.op")
    msg = str(info.value)
    assert "floating" in msg and "float" in msg and "other" in msg


def test_floating_mos_gate() -> None:
    with pytest.raises(SingularMatrixError, match="g"):
        run1("V1 d 0 1\nM1 d g 0 0 nm\n.model nm nmos vto=1\n.op")


def test_rshunt_rescues_floating_node() -> None:
    res = run1(".options rshunt=1e12\nV1 a 0 1\nC1 a b 1u\nR1 b c 1k\n.op")
    assert res["v(b)"][0] == pytest.approx(0.0, abs=1e-9)


def test_voltage_source_loop() -> None:
    with pytest.raises(SingularMatrixError) as info:
        run1("V1 a 0 1\nV2 a 0 2\nR1 a 0 1k\n.op")
    assert "voltage source loop" in str(info.value) and "v2" in str(info.value)


def test_inductor_source_loop() -> None:
    with pytest.raises(SingularMatrixError, match="loop"):
        run1("V1 a 0 1\nL1 a 0 1m\n.op")


def test_convergence_failure_reports_node_and_history() -> None:
    ckt = parse_netlist("t\nV1 a 0 20\nR1 a k 1k\nD1 k 0 dm\n.model dm d is=1e-14\n.options itl1=3\n.op\n")
    eng = Engine(ckt)
    eng.op_strategy = "direct"
    with pytest.raises(ConvergenceError) as info:
        eng.op()
    msg = str(info.value)
    # The diode is still being limited, which is what keeps Newton from converging.
    assert "junction limiting still active in d1" in msg
    assert len(info.value.history) == 3
    assert info.value.history[0]["worst"] == "v(a)"
    assert info.value.history[-1]["limited"] == ["d1"]


def test_cli_writes_csv_and_raw(tmp_path) -> None:
    out = tmp_path / "out.csv"
    raw = tmp_path / "out.raw"
    cmd = [sys.executable, "-m", "voltwick", "run", f"{EXAMPLES}/rc_lowpass.cir", "-o", str(out), "--raw", str(raw)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=ENV)
    assert "tran" in proc.stdout
    files = sorted(p.name for p in tmp_path.iterdir())
    assert any(f.endswith(".tran.csv") for f in files) and any(f.endswith(".ac.csv") for f in files)
    tran = next(tmp_path.glob("*.tran.csv")).read_text().splitlines()
    assert tran[0].startswith("time,")
    ac_raw = next(tmp_path.glob("*.ac.raw")).read_text()
    assert "Flags: complex" in ac_raw and "No. Points" in ac_raw


def test_cli_reports_errors(tmp_path) -> None:
    bad = tmp_path / "bad.cir"
    bad.write_text("t\nV1 a 0 1\nR1 a b\n")
    proc = subprocess.run([sys.executable, "-m", "voltwick", "run", str(bad)], capture_output=True, text=True, env=ENV)
    assert proc.returncode == 1
    assert "bad.cir:3" in proc.stderr
