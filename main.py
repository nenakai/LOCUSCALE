import numpy as np
import plotly.express as px
import sympy as sp

from formulas import X, Formula, FormulaError, parse_formula


def evaluate(expression, x):
    function = sp.lambdify(X, expression, "numpy", docstring_limit=0)
    with np.errstate(all="ignore"):
        try:
            values = np.asarray(function(x), dtype=complex)
        except (ArithmeticError, ValueError):
            return np.full_like(x, np.nan)

    values = np.broadcast_to(values, x.shape)
    return np.where((values.imag == 0) & np.isfinite(values), values.real, np.nan)


def sample_formula(formula, start, end, points=1001):
    x = np.linspace(start, end, points)
    y = evaluate(formula.expression, x)
    for boundary in formula.breaks_at:
        values = evaluate(boundary, x)
        crossing = (np.signbit(values[:-1]) != np.signbit(values[1:]))
        crossing &= np.isfinite(values[:-1]) & np.isfinite(values[1:])
        y[values == 0] = np.nan
        y[1:][crossing] = np.nan

    if not np.isfinite(y).any():
        raise FormulaError("На этом интервале у функции нет действительных значений.")
    return x, y


def graph_builder(formula, start, end, points):
    if not isinstance(formula, Formula):
        formula = parse_formula(formula)
    x, y = sample_formula(formula, start, end, points)
    graph = px.line(x=x, y=y, labels={"x": "x", "y": "y"})
    graph.update_traces(connectgaps=False)
    return graph


def scatter_builder(x, y):
    graph = px.scatter(x=x, y=y, labels={"x": "x", "y": "y"})
    graph.update_traces(name="Исходные точки", marker={"size": 9, "color": "#244997"})
    return graph


def rmse_calculator(y, y_new):
    y = np.asarray(y)
    y_new = np.asarray(y_new)
    return np.sqrt(np.mean((y_new - y) ** 2))


def r2_calculator(y, y_new):
    y = np.asarray(y)
    y_new = np.asarray(y_new)
    if y.size == 0 or np.all(y == y.flat[0]):
        return np.nan
    residual_sum = np.sum((y - y_new) ** 2)
    total_sum = np.sum((y - np.mean(y)) ** 2)
    return 1 - residual_sum / total_sum if total_sum else np.nan


def approximation_builder(x, y, degree):
    graph = scatter_builder(x, y)
    fit, (_, rank, _, _) = np.polynomial.Polynomial.fit(x, y, degree, full=True)
    if rank <= degree:
        raise ValueError("Недостаточный ранг для аппроксимации")
    x_new = np.linspace(min(x), max(x), 300)
    y_pred = fit(np.asarray(x))
    graph.update_traces(showlegend=True)
    graph.add_scatter(
        x=x_new, y=fit(x_new), mode="lines", name="Аппроксимация",
        line={"color": "#dc7136", "width": 3},
    )
    graph.update_layout(
        legend={"orientation": "h", "x": 0, "xanchor": "left", "y": 1.04, "yanchor": "bottom"},
        margin={"l": 57, "r": 24, "t": 58, "b": 52},
    )
    graph.update_xaxes(title_standoff=8)
    return graph, rmse_calculator(y, y_pred), r2_calculator(y, y_pred)
