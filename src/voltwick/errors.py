"""Exceptions raised by Voltwick, each carrying enough context to act on."""

from __future__ import annotations


class VoltwickError(Exception):
    """Base class for every error Voltwick raises on purpose."""


class NetlistError(VoltwickError):
    """A problem in the netlist text, reported with file, line and the line itself."""

    def __init__(self, message: str, filename: str = "<netlist>", lineno: int = 0, line: str = "") -> None:
        self.filename = filename
        self.lineno = lineno
        self.line = line
        where = f"{filename}:{lineno}: " if lineno else f"{filename}: "
        text = where + message
        if line:
            text += f"\n    {line.strip()}"
        super().__init__(text)


class SingularMatrixError(VoltwickError):
    """The circuit equations have no unique solution (floating node, source loop...)."""


class ConvergenceError(VoltwickError):
    """Newton-Raphson did not converge; carries the iteration history."""

    def __init__(self, message: str, history: list[dict[str, object]] | None = None) -> None:
        self.history = history or []
        super().__init__(message)
