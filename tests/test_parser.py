import math

import pytest
from helpers import run1

from voltwick import NetlistError, parse_netlist
from voltwick.units import evaluate, parse_number


@pytest.mark.parametrize(
    "text,value",
    [
        ("4.7k", 4700.0),
        ("10meg", 1e7),
        ("10M", 1e-2),
        ("1u", 1e-6),
        ("3n", 3e-9),
        ("2p", 2e-12),
        ("5f", 5e-15),
        ("1e3", 1000.0),
        ("2.5ms", 2.5e-3),
        ("100nF", 1e-7),
        ("-3.3", -3.3),
        (".5", 0.5),
        ("1mil", 25.4e-6),
    ],
)
def test_engineering_numbers(text: str, value: float) -> None:
    assert parse_number(text) == pytest.approx(value, rel=1e-12)


def test_not_a_number() -> None:
    assert parse_number("abc") is None
    assert parse_number("k1") is None


def test_expressions() -> None:
    p = {"r": 1000.0, "c": 1e-9}
    assert evaluate("1/(2*pi*r*c)", p) == pytest.approx(1 / (2 * math.pi * 1e-6))
    assert evaluate("2k*3 + r", p) == pytest.approx(7000.0)
    assert evaluate("sqrt(16)^2", p) == pytest.approx(16.0)
    assert evaluate("max(1, 2u)", p) == 1.0


def test_param_subckt_continuation_and_comments() -> None:
    res = run1(
        """
* a comment line
.param rtop=1k rbot={rtop*3}
.subckt div a b params: k=1
R1 a b {rtop*k} ; inline comment
.ends
V1 in 0 dc
+ 8
X1 in out div k=1
Rb out 0 {rbot}
.op
"""
    )
    assert res["v(out)"][0] == pytest.approx(6.0, rel=1e-12)


def test_nested_subcircuits_scope_internal_nodes() -> None:
    res = run1(
        """
.subckt half a b
R1 a m 1k
R2 m b 1k
.ends
.subckt quarter a b
X1 a m half
X2 m b half
.ends
V1 1 0 4
X1 1 2 quarter
X2 2 0 quarter
.op
"""
    )
    assert res["v(2)"][0] == pytest.approx(2.0, rel=1e-12)
    assert res["v(x1.m)"][0] == pytest.approx(3.0, rel=1e-12)


def test_include(tmp_path) -> None:
    (tmp_path / "parts.lib").write_text(".model dx d is=1e-14\n.param rv=2k\n")
    main = tmp_path / "main.cir"
    main.write_text("t\n.include parts.lib\nV1 1 0 1\nR1 1 0 {rv}\n.op\n")
    from voltwick import simulate_file

    res = simulate_file(str(main))[0]
    assert res["i(v1)"][0] == pytest.approx(-0.5e-3)


@pytest.mark.parametrize(
    "netlist,fragment",
    [
        ("V1 1 0 1\nR1 1 0\n.op", "too few fields"),
        ("V1 1 0 1\nR1 1 0 1k\nD1 1 0 nomodel\n.op", "model 'nomodel' is not defined"),
        ("V1 1 0 1\nZ1 1 0 1k\n.op", "unknown element type 'z'"),
        ("V1 1 0 1\nR1 1 0 {2*}\n.op", "cannot parse expression"),
        ("V1 1 0 1\nR1 1 0 {q*2}\n.op", "unknown parameter 'q'"),
        ("V1 1 0 1\nR1 1 0 1k\n.tran 1u", ".tran needs at least"),
        ("V1 1 0 1\nX1 1 0 nosuch\n.op", "subcircuit 'nosuch' is not defined"),
        ("V1 1 0 1\nR1 1 0 1k\n.foo", "unknown control line"),
        ("V1 1 0 1\nF1 1 0 vx 2\n.op", "controlling element 'vx'"),
    ],
)
def test_error_messages(netlist: str, fragment: str) -> None:
    with pytest.raises(NetlistError) as info:
        run1(netlist)
    assert fragment in str(info.value)


def test_error_reports_line_number() -> None:
    with pytest.raises(NetlistError) as info:
        parse_netlist("title\nV1 1 0 1\nR1 1 0 1k\nQ1 1 0\n", "amp.cir")
    assert "amp.cir:4" in str(info.value)
