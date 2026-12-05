"""Engineering-suffix numbers and the safe .param expression evaluator."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping

SUFFIXES: dict[str, float] = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "mil": 25.4e-6,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
    "a": 1e-18,
}

_NUMBER = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|mil|[tgkmunpfa])?([a-z]*)$")
# A number with a suffix inside an expression, not preceded by a letter, digit, underscore or dot.
_EXPR_NUMBER = re.compile(r"(?<![\w.])((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|mil|[tgkmunpfa])[a-z]*(?![\w(])")


def parse_number(text: str) -> float | None:
    """Parse '4.7k', '10meg', '1e-3', '5ns' (unit letters after the suffix are ignored).

    Returns None if the text is not a number.
    """
    m = _NUMBER.match(text.strip().lower())
    if not m:
        return None
    value = float(m.group(1))
    suffix = m.group(2)
    if suffix:
        value *= SUFFIXES[suffix]
    return value


_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "atan": math.atan,
    "asin": math.asin,
    "acos": math.acos,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "abs": abs,
    "min": min,
    "max": max,
    "pow": math.pow,
    "floor": math.floor,
    "ceil": math.ceil,
}

_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}

_BINOPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


class ExpressionError(ValueError):
    pass


def evaluate(expr: str, params: Mapping[str, float]) -> float:
    """Evaluate an arithmetic expression with engineering suffixes and named parameters."""
    text = expr.strip().lower().replace("^", "**")
    text = _EXPR_NUMBER.sub(lambda m: repr(float(m.group(1)) * SUFFIXES[m.group(2)]), text)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"cannot parse expression '{expr}'") from exc
    value = float(_eval(tree.body, params, expr))
    if not math.isfinite(value):
        raise ExpressionError(f"'{expr}' is not a finite number")
    return value


def _eval(node: ast.AST, params: Mapping[str, float], src: str) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in params:
            return params[node.id]
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ExpressionError(f"unknown parameter '{node.id}' in '{src}'")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval(node.left, params, src)
        right = _eval(node.right, params, src)
        try:
            return _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ExpressionError(f"division by zero in '{src}'") from exc
        except OverflowError as exc:
            raise ExpressionError(f"result too large in '{src}'") from exc
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, params, src)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_eval(a, params, src) for a in node.args]
        try:
            return float(_FUNCS[node.func.id](*args))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ExpressionError(f"bad call to {node.func.id}() in '{src}': {exc}") from exc
    raise ExpressionError(f"unsupported syntax in expression '{src}'")


def value_of(token: str, params: Mapping[str, float]) -> float:
    """A netlist value: a number with suffix, {expression}, 'expression' or a bare parameter name."""
    t = token.strip()
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("'") and t.endswith("'")):
        return evaluate(t[1:-1], params)
    num = parse_number(t)
    if num is not None:
        return num
    return evaluate(t, params)
