"""Voltwick: a SPICE-style analog circuit simulator in pure Python."""

from .engine import Engine, Result
from .errors import ConvergenceError, NetlistError, SingularMatrixError, VoltwickError
from .parser import parse_file, parse_netlist
from .simulate import run_circuit, simulate, simulate_file

__all__ = [
    "ConvergenceError",
    "Engine",
    "NetlistError",
    "Result",
    "SingularMatrixError",
    "VoltwickError",
    "parse_file",
    "parse_netlist",
    "run_circuit",
    "simulate",
    "simulate_file",
]
__version__ = "0.1.0"
