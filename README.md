# Voltwick

Voltwick is a SPICE-style analog circuit simulator written in pure Python: it reads a practical subset of SPICE netlists and runs operating point, DC sweep, transient and AC analyses with its own sparse LU solver.

[Open the live demo](https://videogameoutlaw.github.io/voltwick/)

![The demo page: a five-stage CMOS ring oscillator netlist with syntax highlighting next to its transient waveforms.](docs/page.png)

> Built by Claude Opus 5.5, published as an experiment.

Python 3.12 or later. The simulator imports nothing outside the standard library; there is no NumPy anywhere, not even in the tests.

## Features

- **Netlist parser** for R, C, L (with `ic=`), independent V and I sources (DC, PULSE, SIN, PWL, `AC mag phase`), controlled sources E, F, G and H, diodes, bipolar transistors and level-1 MOSFETs. Also `.subckt` with default parameters and nested instances, `.param` expressions in `{}` or quotes, `.model`, `.include`, `+` continuations, `*` and `;` comments, and engineering suffixes (`meg`, `k`, `m`, `u`, `n`, `p`, `f`, `mil`). Errors name the file, the line and what was expected.
- **Devices**: Shockley diode with series resistance, depletion and diffusion capacitance and reverse breakdown; a Gummel-Poon level-1 subset BJT (transport model, Early voltages VAF/VAR, RB/RC/RE, junction and transit-time charge, NPN and PNP); Shichman-Hodges MOSFET with body effect, channel-length modulation, source/drain swapping, bulk-drain and bulk-source junction diodes (`is` or `js`, `cbd`/`cbs` or `cj`/`cjsw` with `ad`, `as`, `pd`, `ps`) and a charge-conserving gate charge model that reproduces Meyer's capacitances.
- **Temperature**: `.temp` and `.options tnom=` (or a model's `tnom`) scale diode and BJT saturation currents with `EG` and `XTI`, and BJT beta with `XTB`, as SPICE does.
- **Analyses**: `.op`, nested `.dc` sweeps, `.tran` with trapezoidal or Gear-2 integration, and `.ac` with `dec`, `oct` or `lin` sweeps.
- **Convergence aids**: SPICE junction limiting (`pnjlim`, `fetlim`, `limvds`), gmin stepping and source stepping, tried in that order after direct Newton fails.
- **Diagnostics**: floating nodes and loops of voltage sources or inductors are found before solving and reported by name. A Newton failure reports the worst node, the devices still being limited and the last iterations.
- **Output**: CSV, a SPICE-style ASCII raw file and JSON with the convergence log of every analysis.
- **A static page** that replays results computed by the simulator for eight example circuits: highlighted netlist, waveform plots with zoom and two cursors, Bode plots and a convergence log viewer.

## Quick start

```
pip install -e .
voltwick run examples/rc_lowpass.cir -o rc.csv
voltwick run examples/bjt_amplifier.cir --raw amp.raw --json amp.json
```

A netlist with several analyses writes one file per analysis (`rc.1.tran.csv`, `rc.2.ac.csv`). AC results are written as magnitude in dB and phase in degrees.

From Python:

```python
from voltwick import simulate

op, ac = simulate("""divider
V1 in 0 dc 5 ac 1
R1 in out 1k
C1 out 0 1u
.op
.ac dec 10 1 10k
""")
print(op["v(out)"][0])   # 5.0
print(abs(ac["v(out)"][0]))  # complex AC values
```

## How it works

**Modified nodal analysis.** Every node voltage is an unknown, and so is the current through each voltage source, inductor and E or H source. Each device adds its contribution ("stamp") to a sparse matrix stored as one dictionary per row. Nonlinear devices are replaced at each Newton iteration by their tangent: a conductance and an equivalent current source at the present iterate.

**Sparse LU.** The first factorisation chooses pivots by the Markowitz criterion: among entries that pass a partial-pivoting threshold (`|a| >= 0.001 * max|column|`), take the one with the smallest product of the other entries in its row and column, which keeps fill-in low. The pivot sequence is then reused for later matrices with the same structure. If a reused pivot fails the threshold test, the ordering is searched again. The same code factors real and complex matrices. For linear circuits the factorisation is cached per integration coefficient, so a transient run at constant step size factors once.

**Newton-Raphson.** An iteration converges when every unknown moves less than `reltol * |x| + vntol` (or `abstol` for currents) and no device limited its junction voltages in that iteration. `pnjlim` keeps diode and BJT junction voltages from jumping along the exponential: above the critical voltage a step follows the logarithm instead. MOSFETs use the SPICE3 `fetlim` and `limvds` rules. If direct Newton fails, gmin stepping adds a shunt conductance from every node to ground, from 1e-2 S down to 1e-12 S and then zero, each solve starting from the last. If that fails too, source stepping ramps every independent source up from zero with an adaptive step.

**Transient.** Capacitors and inductors store a charge or a flux in a shared state store, and the integrator turns it into a current or voltage: `i = 2/h (q - q_prev) - i_prev` for the trapezoidal rule, and the variable-step BDF2 formula for Gear-2. The first step and the step after every source corner use backward Euler. After Newton converges, the local truncation error of every charge and flux is estimated from a divided difference over the last three or four time points (`h^3/12 * q'''` for trapezoidal, `2h^3/9 * q'''` for Gear-2, with `q''' = 3! * f[t0..t3]`). SPICE's `CKTterr` uses the same coefficients but multiplies them by the bare divided difference, without the `(order+1)!`, so at the same `trtol` Voltwick asks for a six times smaller trapezoidal error than SPICE; this is deliberate and makes its steps about 2.4 times shorter. A step whose error exceeds `trtol` times the tolerance is rejected, and the next step is scaled by `(tolerance / error)^(1/order)`, growing at most twice per step. Two controller rules keep rejections down on switching circuits, where the error grows from one step to the next: a predictive (Gustafsson-style) factor `(h_n / h_n-1) * (rho_n / rho_n-1)` shrinks the next step by up to half when the error has been rising, and a step never grows right after a rejection. Corners of PULSE and PWL sources are breakpoints that the time steps land on exactly. Without `uic`, `.ic` node voltages are held by a 1e10 S conductance during the transient operating point, as SPICE does; with `uic`, the operating point is skipped and `.ic` and element `ic=` values are the starting state.

**AC.** After the operating point, each device stamps its small-signal admittance (for example `gd + jwC` for a diode, `gm`, `gds`, `gmbs` for a MOSFET) into a complex matrix, and one complex LU solve gives every node at each frequency.

## Correctness

`pytest` runs 97 tests that compare against known answers rather than checking that nothing crashes:

- Resistor bridge against the exact nodal solution (1e-12 relative); E, F, G and H sources against hand results.
- RC and RL step responses against the exponential; series RLC ringing against the closed form, and its period against `2 pi / w_d` within 0.2 %.
- An LC tank started with 1 V on the capacitor keeps its amplitude within 1 % for 15 periods with trapezoidal integration, and decays monotonically with Gear-2.
- RC low-pass and RLC band-pass AC response against the transfer function (1e-9 or better).
- Diode current against the Shockley equation; series resistance and breakdown voltage; diode AC conductance against `dI/dV`.
- BJT common-emitter bias against the hand solution of the same model equations; PNP mirrors NPN; NMOS common-source and triode with body effect against the square law.
- CMOS inverter switching threshold against the level-1 formula within one 5 mV sweep step.
- A five-stage ring oscillator has a steady period within 2 %, between 1 and 2.5 times the step-input delay estimate. A Wien-bridge oscillator runs within 3 % of `1 / (2 pi R C)`.
- Diode voltage at -40, 27 and 127 °C against the SPICE temperature-scaled Shockley equation (about -2 mV/K); BJT currents at 100 °C with `XTI` and `XTB`.
- MOSFET gate capacitance from AC against Meyer's values in saturation (2/3 Cox), triode and accumulation (Cox) and just below threshold; bulk-drain diode current against Shockley; a switching CMOS inverter returns all the gate charge its input source delivered over each full cycle (within 0.5 % of one edge's charge, the error of the test's own quadrature).
- `.ic` without `uic` is enforced at t = 0 and the RC decay that follows matches `exp(-t/RC)`; depletion charge is the integral of the capacitance for `m` = 0.5, 1 and 1.3.
- Floating nodes, voltage-source loops, non-convergence and netlist mistakes produce the documented messages, including `+` continuation lines in any case, overflowing `.param` expressions and a top-level node name that collides with a subcircuit-internal one.

`python bench/planted_bugs.py` plants seven realistic bugs, one at a time, and checks that the tests catch each: a wrong history-current sign in the trapezoidal companion model, `pnjlim` disabled, the AC diode model using `Id/Vd` instead of `dId/dVd`, truncation-error control that skips inductors, an F source driving current the wrong way, a constant-step Gear-2 coefficient, and an Early effect with the wrong sign. All seven are caught.

ngspice was not installed on the machine this was built on, so there is no cross-check against it.

## Performance

`python bench/perf.py`, on an Intel Xeon E5-1680 v2 (2013) with CPython 3.14:

| Circuit | Result |
| --- | --- |
| RC ladder, 500 nodes, 2031 time points | 4.9 s, about 420 points per second |
| Ring oscillator, 5 CMOS stages | 2.62 Newton iterations per accepted step, 152 LTE rejections for 603 accepted steps |
| Wien-bridge oscillator with a behavioural op-amp | 2.23 Newton iterations per step |
| BJT amplifier transient | 2.00 Newton iterations per step |

Skipping the convergence scan for linear circuits and a leaner truncation-error loop took the 200-node ladder from 2.34 s to 1.98 s in back-to-back runs; the step controller cut the ring oscillator's rejections from 345 to 152 at the same period accuracy (0.3 % from a tight-tolerance reference). This is still slow. A compiled SPICE does the same ladder hundreds of times faster. Every stamp, every truncation-error estimate and every LU operation is an interpreted Python loop.

## Tests and checks

```
pip install -e ".[dev]"
python -m pytest -q
ruff check src tests bench tools && mypy
python bench/planted_bugs.py
python bench/perf.py
```

The page:

```
python tools/build_page.py           # simulates the examples into web/dist/
cd web && npm ci && npx playwright test
```

The Playwright tests open every example and every tab at 375 px and 1280 px with Verdana forced on, check that every canvas has drawn something and that nothing overflows sideways.

## Limitations

- No `.noise`, `.tf`, `.sens`, `.four`, `.meas` or temperature sweeps. Temperature scales only saturation currents and BJT beta: junction potentials, capacitances, resistances and every MOSFET parameter stay at their nominal values.
- MOSFETs are level 1 only; there is no level 3 or EKV model. The gate charge model gives Meyer's capacitances with a 50/50 drain/source split of the channel charge, which is charge-conserving but not a physical partition; its total gate capacitance still jumps along the line vds = 0 at threshold. Capacitance derivatives are taken by central differences of the charges.
- The BJT has no high-injection (`IKF`, `IKR`) or base-width modulation of the transit time, and the base resistance does not vary with current.
- E and G sources are linear only (no `value=` or polynomial forms); there are no switches, transmission lines or behavioural sources.
- `.nodeset` is only a Newton starting point; SPICE also holds the nodes for the first iterations.
- Subcircuit parameters are scoped dynamically: a nested instance sees the parameters of the instance that contains it, not only the global ones.
- The truncation-error control still rejects about one step in five on the ring oscillator, because the error estimate looks back over the last steps and lags a fast edge.
- Pure Python: expect hundreds of time points per second on a few hundred nodes, not millions.

## License

MIT
