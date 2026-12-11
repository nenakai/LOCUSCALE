import ast
import re
from dataclasses import dataclass

import sympy as sp

X = sp.Symbol("x", real=True)
CONSTANTS = {"x": X, "pi": sp.pi, "e": sp.E}
FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "sqrt": sp.sqrt, "cbrt": sp.real_root, "abs": sp.Abs,
    "floor": sp.floor, "ceil": sp.ceiling, "sign": sp.sign,
}
TOKEN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[a-z][a-z0-9]*|\*\*|[()+*/,-]")
SUPERSCRIPTS = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")


class FormulaError(ValueError):
    pass


@dataclass(frozen=True)
class Formula:
    text: str
    expression: sp.Expr
    breaks_at: tuple[sp.Expr, ...]


def normalize(text):
    text = text.strip().lower().replace("−", "-").replace("×", "*").replace("·", "*")
    text = re.sub(r"[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda match: "^(" + match[0].translate(SUPERSCRIPTS) + ")", text)
    text = re.sub(r"^\s*y\s*=\s*", "", text.replace("π", "pi").replace("√", "sqrt"))
    text = re.sub(r"\s+", "", text).replace("^", "**")
    tokens = TOKEN.findall(text)
    if not text or len(text) > 256 or "".join(tokens) != text:
        raise FormulaError("В формуле можно использовать x, числа и математические функции.")

    result = []
    previous = ""
    for token in tokens:
        previous_value = previous == ")" or previous in CONSTANTS or bool(previous and (previous[0].isdigit() or previous.startswith(".")))
        next_factor = token == "(" or token in CONSTANTS or token in FUNCTIONS or token in {"log2", "log10"}
        if previous_value and next_factor:
            result.append("*")
        result.append(token)
        previous = token
    return "".join(result)


def parse_formula(text):
    source = normalize(text)
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        raise FormulaError("Не удалось прочитать формулу. Пример записи — x^2 + 2*x.") from error
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise FormulaError("Формула слишком длинная для построения.")

    breaks_at = []

    def mark_zeros(expression):
        if expression.is_Mul:
            for factor in expression.args:
                mark_zeros(factor)
        elif expression.is_Pow:
            mark_zeros(expression.base)
        elif expression.has(X):
            breaks_at.append(expression)

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) <= 1e12:
                return sp.Float(node.value)
        if isinstance(node, ast.Name) and node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if isinstance(node, ast.UnaryOp):
            value = convert(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value if value.is_Number else sp.Mul(-1, value, evaluate=False)
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Add):
                return sp.Add(left, right, evaluate=False)
            if isinstance(node.op, ast.Sub):
                return sp.Add(left, sp.Mul(-1, right, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Mult):
                return sp.Mul(left, right, evaluate=False)
            if isinstance(node.op, ast.Div):
                mark_zeros(right)
                return sp.Mul(left, sp.Pow(right, -1, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Pow):
                if right.is_Number and abs(right) > 1000:
                    raise FormulaError("Показатель степени слишком велик.")
                if right.is_Number and right.is_negative:
                    mark_zeros(left)
                return sp.Pow(left, right, evaluate=False)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in FUNCTIONS and len(node.args) == 1:
                arg = convert(node.args[0])
                if name in {"tan", "cot"}:
                    separator = sp.cos if name == "tan" else sp.sin
                    breaks_at.append(separator(arg, evaluate=False))
                if name == "sqrt":
                    return sp.Pow(arg, sp.Rational(1, 2), evaluate=False)
                if name == "cbrt":
                    # The real cube root is defined on both sides of zero.
                    magnitude = sp.Pow(sp.Abs(arg, evaluate=False), sp.Rational(1, 3), evaluate=False)
                    return sp.Mul(sp.sign(arg, evaluate=False), magnitude, evaluate=False)
                return FUNCTIONS[name](arg, evaluate=False)
            if name in {"log", "ln"} and len(node.args) == 2:
                arg, base = (convert(value) for value in node.args)
                return sp.Mul(sp.log(arg, evaluate=False), sp.Pow(sp.log(base, evaluate=False), -1, evaluate=False), evaluate=False)
            if name in {"log2", "log10"} and len(node.args) == 1:
                base = 2 if name == "log2" else 10
                return sp.Mul(sp.log(convert(node.args[0]), evaluate=False), 1 / sp.log(base), evaluate=False)
        raise FormulaError("Поддерживаются формулы с x, числами и стандартными математическими функциями.")

    return Formula(source.replace("**", "^"), convert(tree.body), tuple(breaks_at))
