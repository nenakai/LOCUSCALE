import re
from collections import Counter
from html import escape
from math import fsum
from typing import Literal
from urllib.parse import urlencode

import plotly.graph_objects as go
from pydantic import BaseModel, Field, FiniteFloat

MAX_ROWS = 30
MAX_LABEL = 60
MAX_VALUE = 1e12
ChartType = Literal["bar", "line", "pie"]
NUMBER = re.compile(r"[+−-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?")
DATA_REQUEST = re.compile(r"таблиц|статистик|средне[егм]|столбчат|кругов|продаж|сводк|динамик", re.IGNORECASE)
NAMED_VALUE = re.compile(r"\b[^\W\d_][\w -]{0,40}\s*[—–:=]\s*[+−-]?\d", re.IGNORECASE)
SUMMARY_REQUEST = re.compile(r"статистик|сводк|средне[егм]|сумм|минимум|максимум|итоги", re.IGNORECASE)
TABLE_REQUEST = re.compile(r"таблиц", re.IGNORECASE)
CHART_REQUEST = re.compile(r"график|диаграм", re.IGNORECASE)
NO_CHART = re.compile(r"\bбез\s+(?:графика|диаграммы)|\bтолько\s+(?:таблиц|статистик)", re.IGNORECASE)
COLORS = ("#244997", "#da7138", "#56888c", "#876aa6", "#d4a450", "#5a8e68")
CHART_NAMES = {"bar": "Столбчатая диаграмма.", "line": "Линейный график.", "pie": "Круговая диаграмма."}
NEED_DATA = "Добавь исходные данные числами. Например, январь — 12, февраль — 18, март — 15."


class DatasetError(ValueError):
    pass


class Dataset(BaseModel):
    rows: list[tuple[str, FiniteFloat]] = Field(max_length=MAX_ROWS)
    category: str = "Категория"
    measure: str = "Значение"
    chart: ChartType | None = None


def validate_dataset(rows, category, measure):
    if not rows:
        raise DatasetError(NEED_DATA)
    labels = [label.strip() for label, _ in rows]
    if any(not label or len(label) > MAX_LABEL for label in [*labels, category, measure]):
        raise DatasetError(f"Используй названия длиной от 1 до {MAX_LABEL} символов.")
    if len(set(labels)) != len(labels):
        raise DatasetError("Для каждой категории укажи одно значение или дай строкам разные названия.")
    if any(abs(value) > MAX_VALUE for _, value in rows):
        raise DatasetError(f"Значения по модулю должны быть не больше {MAX_VALUE:g}.")
    return labels, [value for _, value in rows]


def is_dataset_request(text):
    return bool(DATA_REQUEST.search(text) or len(NAMED_VALUE.findall(text)) >= 2)


def chart_type(text, dataset, table, summary):
    if NO_CHART.search(text):
        return None
    if re.search(r"кругов|дол[июя]", text, re.IGNORECASE):
        return "pie"
    if re.search(r"столбчат|столбик", text, re.IGNORECASE):
        return "bar"
    if re.search(r"линейн\w*\s+график|динамик", text, re.IGNORECASE):
        return "line"
    if CHART_REQUEST.search(text) or not (table or summary):
        return dataset.chart or "bar"
    return None


def dataset_reply(dataset, text):
    labels, values = validate_dataset(dataset.rows, dataset.category, dataset.measure)
    supplied = Counter(
        float(match[0].replace(",", ".").replace("−", "-")) for match in NUMBER.finditer(text)
    )
    if Counter(values) - supplied:
        raise DatasetError(NEED_DATA)

    summary = bool(SUMMARY_REQUEST.search(text))
    table = bool(TABLE_REQUEST.search(text)) and not re.search(r"\bбез\s+таблиц", text, re.IGNORECASE)
    kind = chart_type(text, dataset, table, summary)
    if kind == "pie" and (min(values) < 0 or fsum(values) == 0):
        raise DatasetError("Для круговой диаграммы нужны неотрицательные значения с суммой больше нуля.")

    reply = {"answer": f"Строк в наборе данных — {len(labels)}."}
    if kind is not None:
        query = urlencode({
            "label": labels, "value": values, "category": dataset.category,
            "measure": dataset.measure, "kind": kind,
        }, doseq=True)
        reply["graph_url"] = f"/api/graph/dataset?{query}"
        reply["answer"] += f" {CHART_NAMES[kind]}"
    if table:
        reply["table"] = {"columns": [dataset.category, dataset.measure], "rows": list(zip(labels, values))}
    if summary:
        total = fsum(values)
        summary_values = (
            ("Сумма", total), ("Среднее", total / len(values)),
            ("Минимум", min(values)), ("Максимум", max(values)),
        )
        reply["answer"] += "\n" + " ".join(
            f"{name} — {format(value, '.8g').replace('.', ',')}."
            for name, value in summary_values
        )
    return reply


def dataset_graph(rows, category, measure, kind):
    labels, values = validate_dataset(rows, category, measure)
    labels = [escape(label) for label in labels]
    if kind == "pie":
        if min(values) < 0 or fsum(values) == 0:
            raise DatasetError("Для круговой диаграммы нужны неотрицательные значения с суммой больше нуля.")
        chart = go.Pie(labels=labels, values=values, sort=False, marker={"colors": COLORS})
    elif kind == "line":
        chart = go.Scatter(x=labels, y=values, mode="lines+markers", line={"color": COLORS[0], "width": 3})
    else:
        chart = go.Bar(x=labels, y=values, marker={"color": COLORS[0]})

    figure = go.Figure(chart)
    figure.update_layout(
        template="plotly_white", margin={"l": 57, "r": 24, "t": 28, "b": 58},
        plot_bgcolor="#f5f7fb",
    )
    if kind != "pie":
        figure.update_xaxes(title_text=escape(category), type="category", automargin=True)
        figure.update_yaxes(title_text=escape(measure), automargin=True)
    return figure
