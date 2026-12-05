"""Command line: voltwick run circuit.cir [-o out.csv] [--raw out.raw] [--json out.json]."""

from __future__ import annotations

import argparse
import os
import sys

from .errors import VoltwickError
from .output import dump_json, to_csv, to_raw
from .parser import parse_file
from .simulate import run_circuit


def _numbered(path: str, kind: str, k: int, many: bool) -> str:
    if not many:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.{k + 1}.{kind}{ext}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voltwick", description="SPICE-style circuit simulator in pure Python")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="simulate a netlist")
    run.add_argument("netlist")
    run.add_argument("-o", "--output", help="CSV file (one per analysis if the netlist has several)")
    run.add_argument("--raw", help="SPICE-style ASCII raw file")
    run.add_argument("--json", help="JSON with every analysis and its convergence log")
    args = ap.parse_args(argv)
    try:
        ckt = parse_file(args.netlist)
        results = run_circuit(ckt)
    except VoltwickError as exc:
        print(f"voltwick: error: {exc}", file=sys.stderr)
        return 1
    many = len(results) > 1
    for k, res in enumerate(results):
        if args.output:
            with open(_numbered(args.output, res.kind, k, many), "w", encoding="utf-8") as fh:
                fh.write(to_csv(res))
        if args.raw:
            with open(_numbered(args.raw, res.kind, k, many), "w", encoding="utf-8") as fh:
                fh.write(to_raw(res, ckt.title))
        if res.kind == "op":
            print(f"Operating point ({res.log['strategy']}):")
            for nm, vec in res.data.items():
                print(f"  {nm:<20} {vec[0]: .6g}")
        else:
            extra = ""
            if res.kind == "tran":
                extra = f", {res.log['rejected_lte']} steps rejected by LTE, {res.log['total_iterations']} Newton iterations"
            print(f"{res.kind}: {len(res.x)} points{extra}")
        if not args.output and not args.raw and not args.json and res.kind != "op":
            sys.stdout.write(to_csv(res))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(dump_json(results, {"title": ckt.title, "netlist": ckt.netlist_text}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
