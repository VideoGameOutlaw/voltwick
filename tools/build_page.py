"""Run every example through the real simulator and write the static page to web/dist/.

python tools/build_page.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from voltwick import parse_file, run_circuit  # noqa: E402
from voltwick.output import to_jsonable  # noqa: E402

EXAMPLES = [
    ("rc_lowpass", "RC low-pass"),
    ("rlc_ringing", "RLC ringing"),
    ("rlc_bandpass", "RLC band-pass"),
    ("diode_iv", "Diode I-V"),
    ("bjt_amplifier", "BJT amplifier"),
    ("cmos_inverter", "CMOS inverter"),
    ("ring_oscillator", "Ring oscillator"),
    ("wien_bridge", "Wien bridge"),
]


def sig(v: float) -> float:
    return float(f"{v:.6g}")


def compact(obj: object) -> object:
    if isinstance(obj, float):
        return sig(obj)
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    return obj


def main() -> None:
    web = os.path.join(ROOT, "web")
    dist = os.path.join(web, "dist")
    shutil.rmtree(dist, ignore_errors=True)
    os.makedirs(dist)
    for name in ("index.html", "app.js", "plot.js", "style.css"):
        shutil.copy(os.path.join(web, name), dist)
    out = []
    for key, label in EXAMPLES:
        path = os.path.join(ROOT, "examples", f"{key}.cir")
        t0 = time.perf_counter()
        ckt = parse_file(path)
        results = run_circuit(ckt)
        elapsed = time.perf_counter() - t0
        with open(path, encoding="utf-8") as fh:
            netlist = fh.read()
        includes = {}
        for inc in re.findall(r"^\.include\s+(\S+)", netlist, flags=re.M | re.I):
            with open(os.path.join(ROOT, "examples", inc), encoding="utf-8") as fh:
                includes[inc] = fh.read()
        out.append(
            {
                "key": key,
                "label": label,
                "title": ckt.title,
                "netlist": netlist,
                "includes": includes,
                "unknowns": len(ckt.unknowns),
                "seconds": round(elapsed, 3),
                "analyses": [compact(to_jsonable(r)) for r in results],
            }
        )
        print(f"{key}: {elapsed:.2f} s")
    with open(os.path.join(dist, "examples.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"wrote {dist}")


if __name__ == "__main__":
    main()
