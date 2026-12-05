"""Regressions from an independent review: each test failed before its fix."""

from __future__ import annotations

import math

import pytest
from helpers import EXAMPLES, run1

from voltwick import NetlistError, simulate_file
from voltwick.devices.semis import junction_charge
from voltwick.units import ExpressionError, evaluate

K_OVER_Q = 1.380649e-23 / 1.602176634e-19


def bisect(f, lo: float, hi: float) -> float:  # type: ignore[no-untyped-def]
    for _ in range(200):
        mid = (lo + hi) / 2
        if (f(lo) < 0) == (f(mid) < 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- netlist reading
def test_continuation_lines_are_case_insensitive() -> None:
    # '+ IS=1e-10 N=2' used to keep its capitals and the diode silently kept IS=1e-14, N=1.
    res = run1("I1 0 a 1m\nD1 a 0 dm\n.model dm d\n+ IS=1e-10 N=2\n.op")
    vt = K_OVER_Q * 300.15
    assert res["v(a)"][0] == pytest.approx(2 * vt * math.log(1e-3 / 1e-10 + 1), rel=1e-6)


@pytest.mark.parametrize("expr", ["exp(1000)", "10^400", "9**9**9", "pow(10, 400)"])
def test_expression_overflow_is_a_netlist_error(expr: str) -> None:
    with pytest.raises(ExpressionError):
        evaluate(expr, {})
    with pytest.raises(NetlistError, match="too large|not a finite|range error"):
        run1(f"V1 a 0 {{{expr}}}\nR1 a 0 1\n.op")


def test_subcircuit_node_cannot_alias_a_top_level_node() -> None:
    netlist = ".subckt s a\nR1 a n 1k\nR2 n 0 1k\n.ends\nV1 in 0 1\nX1 in s\nR3 x1.n 0 1k\nR4 in x1.n 1k\n.op"
    with pytest.raises(NetlistError, match="x1.n"):
        run1(netlist)


# ---------------------------------------------------------------- temperature
@pytest.mark.parametrize("temp", [-40.0, 27.0, 127.0])
def test_diode_saturation_current_follows_temperature(temp: float) -> None:
    res = run1(f"I1 0 a 1m\nD1 a 0 dm\n.model dm d is=1e-14 n=1.5\n.temp {temp}\n.op")
    t, tnom = temp + 273.15, 300.15
    vt = K_OVER_Q * t
    is_t = 1e-14 * math.exp((t / tnom - 1) * 1.11 / (1.5 * vt)) * (t / tnom) ** (3 / 1.5)
    vd = bisect(lambda v: is_t * (math.exp(v / (1.5 * vt)) - 1) + 1e-12 * v - 1e-3, 0.0, 2.0)
    # Newton stops within reltol of the last step, which leaves microvolts; the scaling is worth 100s of mV.
    assert res["v(a)"][0] == pytest.approx(vd, abs=2e-5)


def test_diode_voltage_falls_about_2mv_per_kelvin() -> None:
    v = [run1(f"I1 0 a 1m\nD1 a 0 dm\n.model dm d is=1e-14\n.temp {t}\n.op")["v(a)"][0] for t in (27, 77)]
    slope = (v[1] - v[0]) / 50
    assert -2.6e-3 < slope < -1.4e-3


def test_bjt_saturation_current_and_beta_follow_temperature() -> None:
    netlist = "V1 b 0 0.65\nV2 c 0 5\nQ1 c b 0 qn\n.model qn npn is=1e-16 bf=100 xtb=1.5\n.temp 100\n.op"
    res = run1(netlist)
    t, tnom = 373.15, 300.15
    vt = K_OVER_Q * t
    is_t = 1e-16 * math.exp((t / tnom - 1) * 1.11 / vt + 3 * math.log(t / tnom))
    bf_t = 100 * (t / tnom) ** 1.5
    i_f = is_t * (math.exp(0.65 / vt) - 1) + 1e-12 * 0.65
    i_r = is_t * (math.exp(-4.35 / vt) - 1) - 1e-12 * 4.35
    assert -res["i(v2)"][0] == pytest.approx((i_f - i_r) - i_r / 1.0, rel=1e-6)
    assert -res["i(v1)"][0] == pytest.approx(i_f / bf_t + i_r / 1.0, rel=1e-6)


# ---------------------------------------------------------------- junction model
def test_grading_coefficient_is_not_capped() -> None:
    # Hyperabrupt varactor, m = 1.5: the small-signal capacitance must be cj0 * (1 - v/vj) ** -m.
    res = run1("V1 a 0 dc -2 ac 1\nD1 a 0 dv\n.model dv d cjo=10p vj=0.7 m=1.5\n.ac lin 1 1meg 1meg")
    cap = res["i(v1)"][0].imag / (2 * math.pi * 1e6)
    assert -cap == pytest.approx(10e-12 * (1 + 2 / 0.7) ** -1.5, rel=1e-6, abs=0)


@pytest.mark.parametrize("m", [0.5, 1.0, 1.3])
def test_junction_charge_integrates_capacitance(m: float) -> None:
    # dq/dv equals the capacitance on both sides of fc*vj, including the m = 1 logarithm.
    for v in (-3.0, -0.2, 0.3, 0.6):
        dq = (junction_charge(v + 1e-6, 1e-12, 0.8, m, 0.5)[0] - junction_charge(v - 1e-6, 1e-12, 0.8, m, 0.5)[0]) / 2e-6
        assert dq == pytest.approx(junction_charge(v, 1e-12, 0.8, m, 0.5)[1], rel=1e-6, abs=0)


# ---------------------------------------------------------------- MOSFET charge and bulk junctions
EPS_OX = 3.9 * 8.854187817e-12


def gate_cap(vg: float, vd: float) -> float:
    res = run1(
        f"VG g 0 dc {vg} ac 1\nVD d 0 {vd}\nM1 d g 0 0 nm w=10u l=2u\n.model nm nmos vto=1 kp=50u tox=20n\n.ac lin 1 1meg 1meg"
    )
    return float(-res["i(vg)"][0].imag / (2 * math.pi * 1e6))


@pytest.mark.parametrize("vg,vd,fraction", [(2.0, 5.0, 2 / 3), (5.0, 0.0, 1.0), (-2.0, 0.0, 1.0), (0.85, 0.0, 7 / 12)])
def test_mosfet_gate_capacitance_by_region(vg: float, vd: float, fraction: float) -> None:
    # Saturation 2/3 Cox, triode at vds = 0 and accumulation Cox; 0.15 V below threshold Meyer gives
    # Cgb = 0.15/phi Cox plus Cgs = 2/3 Cox (1 - 2 * 0.15/phi), 7/12 Cox in all.
    cox = EPS_OX / 20e-9 * 10e-6 * 2e-6
    assert gate_cap(vg, vd) / cox == pytest.approx(fraction, rel=1e-6)


def test_mosfet_bulk_drain_junction_conducts() -> None:
    res = run1("V1 a 0 -2\nR1 a d 1k\nM1 d 0 0 0 nm w=10u l=2u\n.model nm nmos vto=1 kp=50u is=1e-14\n.op")
    vt = K_OVER_Q * 300.15
    vd = bisect(lambda v: 1e-14 * (math.exp(-v / vt) - 1) + 1e-12 * -v - (v + 2) / 1e3, -2.0, 0.0)
    assert res["v(d)"][0] == pytest.approx(vd, abs=5e-5)


def test_switching_inverter_conserves_gate_charge() -> None:
    res = run1(
        """
VDD vdd 0 5
VIN in 0 pulse(0 5 1n 0.2n 0.2n 4n 10n)
M1 out in 0 0 nm w=4u l=1u ad=8p as=8p pd=12u ps=12u
M2 out in vdd vdd pm w=10u l=1u ad=20p as=20p pd=24u ps=24u
CL out 0 20f
.model nm nmos vto=0.8 kp=100u tox=20n cj=2e-4 cjsw=5e-10
.model pm pmos vto=-0.8 kp=40u tox=20n cj=2e-4 cjsw=5e-10
.tran 0.01n 20n
"""
    )
    t, i = res.x, res["i(vin)"]

    def charge(a: float, b: float) -> float:
        return sum((i[k] + i[k - 1]) / 2 * (t[k] - t[k - 1]) for k in range(1, len(t)) if a <= t[k - 1] and t[k] <= b)

    edge = abs(charge(0.0, 3e-9))
    assert edge > 1e-13  # the input really moves gate charge on the rising edge
    # The gate conducts no DC current, so a full cycle that returns every node must return all of it
    # (the small residual is this test's trapezoidal quadrature of sampled currents across Euler steps).
    assert abs(charge(0.0, 10e-9)) < 5e-3 * edge
    assert abs(charge(0.0, 20e-9)) < 5e-3 * edge


# ---------------------------------------------------------------- transient
def test_ic_without_uic_is_enforced_in_the_operating_point() -> None:
    res = run1("V1 a 0 0\nR1 a b 1k\nC1 b 0 1u\n.ic v(b)=1\n.tran 0.1m 3m")
    assert res["v(b)"][0] == pytest.approx(1.0, abs=1e-6)
    for tt, v in zip(res.x, res["v(b)"]):
        assert v == pytest.approx(math.exp(-tt / 1e-3), abs=2e-4)


def test_uic_ignores_nodeset() -> None:
    res = run1("R1 a 0 1k\nC1 a 0 1u\n.nodeset v(a)=3\n.tran 0.1m 1m uic")
    assert res["v(a)"][0] == 0.0


def test_ring_oscillator_rejects_few_steps() -> None:
    # The controller used to accept a step, grow it, have it rejected, and repeat (345 of 953 tries).
    log = simulate_file(f"{EXAMPLES}/ring_oscillator.cir")[0].log
    assert log["rejected_lte"] < 0.35 * log["accepted"]
