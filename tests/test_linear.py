import cmath
import math

import pytest
from helpers import crossings, run1


def test_wheatstone_bridge_exact() -> None:
    # Unbalanced bridge solved by hand with nodal analysis (exact rationals).
    res = run1(
        """
V1 top 0 10
R1 top a 1k
R2 a 0 2k
R3 top b 3k
R4 b 0 1k
R5 a b 5k
.op
"""
    )
    # Nodal equations: (1/1k+1/2k+1/5k) va - vb/5k = 10/1k ; -va/5k + (1/3k+1/1k+1/5k) vb = 10/3k
    a11, a12, a22 = 1 / 1e3 + 1 / 2e3 + 1 / 5e3, -1 / 5e3, 1 / 3e3 + 1 / 1e3 + 1 / 5e3
    b1, b2 = 10 / 1e3, 10 / 3e3
    det = a11 * a22 - a12 * a12
    va = (b1 * a22 - a12 * b2) / det
    vb = (a11 * b2 - a12 * b1) / det
    assert res["v(a)"][0] == pytest.approx(va, rel=1e-12)
    assert res["v(b)"][0] == pytest.approx(vb, rel=1e-12)


def test_current_source_direction() -> None:
    res = run1("I1 0 1 1m\nR1 1 0 1k\n.op")
    assert res["v(1)"][0] == pytest.approx(1.0)


def test_controlled_sources() -> None:
    res = run1(
        """
V1 1 0 1
R1 1 2 1k
Vs 2 0 0
E1 e 0 1 0 3
Re e 0 1k
G1 0 g 1 0 2m
Rg g 0 1k
F1 0 f Vs 2
Rf f 0 1k
H1 h 0 Vs 500
Rh h 0 1k
.op
"""
    )
    assert res["i(vs)"][0] == pytest.approx(1e-3)
    assert res["v(e)"][0] == pytest.approx(3.0)
    assert res["v(g)"][0] == pytest.approx(2.0)
    assert res["v(f)"][0] == pytest.approx(2.0)
    assert res["v(h)"][0] == pytest.approx(0.5)


def test_rc_step_response() -> None:
    res = run1("V1 in 0 pulse(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n.tran 10u 5m")
    tau = 1e-3
    err = max(abs(v - (1 - math.exp(-(t - 1e-9) / tau))) for t, v in zip(res.x, res["v(out)"]) if t > 2e-9)
    assert err < 2e-4


@pytest.mark.parametrize("method", ["trap", "gear"])
def test_rl_step_response_with_free_step_size(method: str) -> None:
    # tmax = tstop leaves the step size entirely to truncation-error control of the inductor.
    res = run1(f".options method={method}\nV1 in 0 pulse(0 1 0 1n 1n 1 2)\nR1 in out 1k\nL1 out 0 1\n.tran 10u 5m 0 5m")
    err = max(abs(v - math.exp(-(t - 1e-9) / 1e-3)) for t, v in zip(res.x, res["v(out)"]) if t > 2e-9)
    assert err < 0.02
    assert res.log["accepted"] > 15


def test_series_rlc_ringing_frequency_and_decay() -> None:
    R, L, C = 20.0, 1e-3, 1e-6
    res = run1(f"V1 in 0 pulse(0 1 0 1n 1n 1 2)\nR1 in a {R}\nL1 a out {L}\nC1 out 0 {C}\n.tran 0.5u 1.5m")
    alpha = R / (2 * L)
    w0 = 1 / math.sqrt(L * C)
    wd = math.sqrt(w0 * w0 - alpha * alpha)

    def exact(t: float) -> float:
        return 1 - math.exp(-alpha * t) * (math.cos(wd * t) + alpha / wd * math.sin(wd * t))

    err = max(abs(v - exact(t - 1e-9)) for t, v in zip(res.x, res["v(out)"]) if t > 2e-9)
    assert err < 5e-3
    ups = crossings(res.x, res["v(out)"], 1.0)
    period = (ups[-1] - ups[0]) / (len(ups) - 1)
    assert period == pytest.approx(2 * math.pi / wd, rel=2e-3)


def _lc_amplitude(method: str) -> list[float]:
    res = run1(f".options method={method}\nC1 a 0 1u ic=1\nL1 a 0 1m\n.tran 2u 4m 0 5u uic")
    v = res["v(a)"]
    period = 2 * math.pi * math.sqrt(1e-9)
    peaks = []
    for k in range(int(4e-3 / period)):
        window = [abs(y) for t, y in zip(res.x, v) if k * period <= t < (k + 1) * period]
        peaks.append(max(window))
    return peaks


def test_lc_tank_trapezoidal_conserves_energy() -> None:
    peaks = _lc_amplitude("trap")
    assert len(peaks) >= 15
    assert min(peaks) > 0.99 and max(peaks) <= 1.0 + 1e-9


def test_lc_tank_gear_damps() -> None:
    peaks = _lc_amplitude("gear")
    assert peaks[-1] < 0.97 * peaks[0]
    assert all(b <= a + 1e-9 for a, b in zip(peaks, peaks[1:]))


def test_rc_lowpass_ac() -> None:
    res = run1("V1 in 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n.ac dec 10 1 100k")
    rc = 1e-3
    for f, h in zip(res.x, res["v(out)"]):
        ref = 1 / (1 + 2j * math.pi * f * rc)
        assert abs(h - ref) < 1e-12
        assert math.degrees(cmath.phase(h)) == pytest.approx(-math.degrees(math.atan(2 * math.pi * f * rc)), abs=1e-9)
    assert len(res.x) == 51


def test_rlc_bandpass_ac() -> None:
    R, L, C = 100.0, 10e-3, 100e-9
    res = run1(f"V1 in 0 ac 2 30\nL1 in a {L}\nC1 a out {C}\nR1 out 0 {R}\n.ac oct 8 100 1meg")
    for f, h in zip(res.x, res["v(out)"]):
        w = 2 * math.pi * f
        ref = 2 * cmath.exp(1j * math.radians(30)) * R / (R + 1j * w * L + 1 / (1j * w * C))
        assert abs(h - ref) < 1e-9 * max(1.0, abs(ref))
    peak_f = res.x[max(range(len(res.x)), key=lambda k: abs(res["v(out)"][k]))]
    assert peak_f == pytest.approx(1 / (2 * math.pi * math.sqrt(L * C)), rel=0.05)


def test_dc_nested_sweep() -> None:
    res = run1("V1 a 0 0\nV2 b 0 0\nR1 a m 1k\nR2 b m 1k\nR3 m 0 1k\n.dc V1 0 2 0.5 V2 0 1 1")
    assert len(res.x) == 10
    for v1, v2, vm in zip(res.x, res["v2"], res["v(m)"]):
        assert vm == pytest.approx((v1 + v2) / 3)


def test_pwl_and_sin_sources() -> None:
    res = run1("V1 a 0 pwl(0 0 1m 1 2m 1 3m 0)\nR1 a 0 1k\nV2 b 0 sin(0.5 1 1k)\nR2 b 0 1k\n.tran 10u 3m")
    for t, v in zip(res.x, res["v(a)"]):
        ref = t / 1e-3 if t < 1e-3 else (1.0 if t < 2e-3 else (3e-3 - t) / 1e-3)
        assert v == pytest.approx(ref, abs=1e-9)
    for t, v in zip(res.x, res["v(b)"]):
        assert v == pytest.approx(0.5 + math.sin(2 * math.pi * 1e3 * t), abs=1e-9)
    # Breakpoints at the PWL corners are hit exactly.
    for corner in (1e-3, 2e-3):
        assert min(abs(t - corner) for t in res.x) < 1e-15
