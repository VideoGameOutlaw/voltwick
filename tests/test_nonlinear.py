import math

import pytest
from helpers import EXAMPLES, crossings, run, run1

from voltwick import Engine, parse_netlist
from voltwick.simulate import simulate_file

VT = 1.380649e-23 * 300.15 / 1.602176634e-19


def bisect(f, lo: float, hi: float) -> float:  # type: ignore[no-untyped-def]
    flo = f(lo)
    for _ in range(200):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == (flo > 0):
            lo, flo = mid, f(mid)
        else:
            hi = mid
    return (lo + hi) / 2


def test_diode_iv_matches_shockley() -> None:
    res = run1("V1 a 0 0\nD1 a 0 dm\n.model dm d is=2e-14 n=1.5\n.dc V1 -1 0.8 0.05")
    for v, i in zip(res.x, res["i(v1)"]):
        ref = 2e-14 * (math.exp(v / (1.5 * VT)) - 1) + 1e-12 * v
        assert -i == pytest.approx(ref, rel=1e-6, abs=1e-18)


def test_diode_series_resistance_and_breakdown() -> None:
    res = run1("V1 a 0 5\nR1 a k 1k\nD1 k 0 dm\n.model dm d is=1e-14 rs=10\n.op")
    i = (5 - res["v(k)"][0]) / 1e3
    vj = res["v(k)"][0] - 10 * i
    assert i == pytest.approx(1e-14 * (math.exp(vj / VT) - 1) + 1e-12 * vj, rel=1e-6)
    zen = run1("V1 a 0 10\nR1 a k 1k\nD1 0 k dz\n.model dz d bv=5.1 ibv=1m\n.op")
    # Past the knee the reverse current grows as IBV * exp((V - BV) / VT).
    vz = zen["v(k)"][0]
    assert vz == pytest.approx(5.1 + VT * math.log((10 - vz) / 1e3 / 1e-3), abs=1e-4)


def test_pnjlim_keeps_newton_short() -> None:
    res = run1("V1 a 0 20\nR1 a k 1k\nD1 k 0 dm\n.model dm d is=1e-14\n.op")
    assert res.log["strategy"] == "direct"
    assert res.log["attempts"][0]["iterations"] <= 15
    i = (20 - res["v(k)"][0]) / 1e3
    assert i == pytest.approx(1e-14 * (math.exp(res["v(k)"][0] / VT) - 1), rel=1e-5)


def test_diode_ac_uses_small_signal_conductance() -> None:
    res = run("V1 a 0 dc 2 ac 1\nR1 a k 1k\nD1 k 0 dm\n.model dm d is=1e-14\n.op\n.ac dec 1 1 10")
    vk = res[0]["v(k)"][0]
    gd = 1e-14 * math.exp(vk / VT) / VT + 1e-12
    expected = 1 / (1 + 1e3 * gd)
    for h in res[1]["v(k)"]:
        assert abs(h) == pytest.approx(expected, rel=1e-6)


def test_bjt_common_emitter_bias_against_hand_solution() -> None:
    res = run1(
        """
VCC vcc 0 12
R1 vcc b 47k
R2 b 0 10k
RC vcc c 2.2k
RE e 0 470
Q1 c b e qn
.model qn npn is=1e-15 bf=100
.op
"""
    )
    # Thevenin base network; solve IB from VTH = IB*RTH + VBE(IC) + (BF+1)*IB*RE with IC = BF*IB.
    vth, rth = 12 * 10 / 57, 47e3 * 10e3 / 57e3
    is_, bf = 1e-15, 100

    def f(ib: float) -> float:
        ic = bf * ib
        vbe = VT * math.log(ic / is_ + 1)
        return ib * rth + vbe + (bf + 1) * ib * 470 - vth

    ib = bisect(f, 1e-9, 1e-4)
    ic = bf * ib
    assert (12 - res["v(c)"][0]) / 2.2e3 == pytest.approx(ic, rel=1e-4)
    assert res["v(e)"][0] == pytest.approx((bf + 1) * ib * 470, rel=1e-4)


def test_pnp_mirror_of_npn() -> None:
    npn = run1("V1 c 0 5\nVB b 0 0.65\nQ1 c b 0 qn\n.model qn npn is=1e-15 bf=50 vaf=80\n.op")
    pnp = run1("V1 c 0 -5\nVB b 0 -0.65\nQ1 c b 0 qp\n.model qp pnp is=1e-15 bf=50 vaf=80\n.op")
    assert pnp["i(v1)"][0] == pytest.approx(-npn["i(v1)"][0], rel=1e-9)
    ic_ideal = 1e-15 * (math.exp(0.65 / VT) - 1)
    # Forward active with Early effect: IC = IS*exp(VBE/VT) * (1 - VBC/VAF) (+ the tiny reverse terms).
    assert -npn["i(v1)"][0] == pytest.approx(ic_ideal * (1 + 4.35 / 80), rel=1e-4)


def test_nmos_common_source_against_quadratic() -> None:
    res = run1("VDD vdd 0 5\nVG g 0 2\nRD vdd d 10k\nM1 d g 0 0 nm w=10u l=1u\n.model nm nmos vto=1 kp=50u lambda=0.02\n.op")
    beta = 50e-6 * 10
    # Saturation: ID = beta/2 (VGS-VT)^2 (1 + lambda VDS), VDS = 5 - RD ID: linear in ID.
    k = beta / 2 * 1.0
    idd = k * (1 + 0.02 * 5) / (1 + k * 0.02 * 10e3)
    assert res["v(d)"][0] == pytest.approx(5 - 10e3 * idd, rel=1e-6)


def test_nmos_body_effect_and_triode() -> None:
    res = run1(
        "VDD vdd 0 5\nVG g 0 5\nVB b 0 -2\nRD vdd d 100k\nM1 d g 0 b nm w=2u l=1u\n"
        ".model nm nmos vto=0.7 kp=100u gamma=0.5 phi=0.7\n.op"
    )
    vth = 0.7 + 0.5 * (math.sqrt(0.7 + 2) - math.sqrt(0.7))
    beta = 200e-6
    vd = res["v(d)"][0]
    triode = beta * ((5 - vth) * vd - vd * vd / 2)
    assert triode == pytest.approx((5 - vd) / 100e3, rel=1e-6)


def test_cmos_inverter_switching_threshold() -> None:
    res = run1(
        "VDD vdd 0 3.3\nVIN in 0 0\nM1 out in 0 0 nm w=4u l=1u\nM2 out in vdd vdd pm w=6u l=1u\n"
        ".model nm nmos vto=0.6 kp=120u\n.model pm pmos vto=-0.7 kp=40u\n.dc VIN 0 3.3 0.005"
    )
    r = math.sqrt((120e-6 * 4) / (40e-6 * 6))
    vm = (3.3 - 0.7 + 0.6 * r) / (1 + r)
    diff = [o - i for i, o in zip(res.x, res["v(out)"])]
    k = next(k for k in range(1, len(diff)) if diff[k] < 0 <= diff[k - 1])
    assert res.x[k] == pytest.approx(vm, abs=0.006)
    assert res["v(out)"][0] == pytest.approx(3.3, abs=1e-6)
    assert res["v(out)"][-1] == pytest.approx(0.0, abs=1e-6)


def test_ring_oscillator_period() -> None:
    res = simulate_file(f"{EXAMPLES}/ring_oscillator.cir")[0]
    ups = crossings(res.x, res["v(n1)"], 2.5)
    assert len(ups) >= 8
    periods = [b - a for a, b in zip(ups[2:], ups[3:])]
    mean = sum(periods) / len(periods)
    assert max(abs(p - mean) for p in periods) < 0.02 * mean
    # Step-input delay of a level-1 inverter discharging C from VDD to VDD/2:
    # tp = C / (beta (VDD - VT)) * (2 VT / (VDD - VT) + ln(4 (VDD - VT) / VDD - 1)).
    c, beta, vdd, vt = 50e-15, 200e-6, 5.0, 0.8
    tp = c / (beta * (vdd - vt)) * (2 * vt / (vdd - vt) + math.log(4 * (vdd - vt) / vdd - 1))
    estimate = 2 * 5 * tp
    # Real inputs are ramps, not steps, so the ring is slower than the step estimate, but not wildly.
    assert 1.0 < mean / estimate < 2.5


def test_wien_bridge_oscillates_near_f0() -> None:
    res = simulate_file(f"{EXAMPLES}/wien_bridge.cir")[0]
    v = res["v(out)"]
    ups = crossings(res.x, v, 0.0)
    late = [b - a for a, b in zip(ups[-6:], ups[-5:])]
    f = 1 / (sum(late) / len(late))
    f0 = 1 / (2 * math.pi * 10e3 * 10e-9)
    assert f == pytest.approx(f0, rel=0.03)
    assert 5.0 < max(v) < 6.5


@pytest.mark.parametrize("strategy", ["direct", "gmin", "source"])
def test_operating_point_strategies_agree(strategy: str) -> None:
    ckt = parse_netlist(open(f"{EXAMPLES}/bjt_amplifier.cir").read())
    eng = Engine(ckt)
    eng.op_strategy = strategy
    x, log = eng.op()
    ref_eng = Engine(parse_netlist(open(f"{EXAMPLES}/bjt_amplifier.cir").read()))
    ref, _ = ref_eng.op()
    assert log["strategy"] == strategy
    assert x == pytest.approx(ref, rel=2e-4, abs=1e-6)
