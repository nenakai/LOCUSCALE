import json
import os
import re
from math import isfinite, pi
from pathlib import Path
from typing import Annotated
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, FiniteFloat

from datasets import (
    MAX_LABEL, MAX_ROWS, ChartType, Dataset, DatasetError,
    dataset_graph, dataset_reply, is_dataset_request,
)
from formulas import Formula, FormulaError, parse_formula
from main import graph_builder, sample_formula
from points import (
    FIT_EXCLUDED, MAX_DEGREE, MAX_POINTS, POINT_INTENT, PointError,
    build_point_graph, read_points, requested_degree,
)

app = FastAPI(title="LOCUSCALE")
FRONTEND = Path(__file__).with_name("frontend")
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("LOCUSCALE_MODEL", "qwen3:4b-instruct")
LIMIT = 10000
POINTS = 1001
LEGACY_FORMULAS = {"sin": "sin(x)", "cos": "cos(x)", "square": "x^2"}
NUMBER = r"[+-]?(?:\d+(?:[.,]\d+)?|\d*[.,]\d+)"
INTERVAL = re.compile(
    rf"\b(?:от|с)\s+({NUMBER})\s+до\s+({NUMBER})(?![\wπ]|[.,]\d)",
    re.IGNORECASE,
)
DATA_PROMPT = """Извлеки данные и способ их отображения из запроса.
Верни JSON с полями rows, category, measure, chart.
rows — все исходные пары [название, число] по порядку. Второй элемент — число, не строка.
Сохрани все значения, включая минусы и дроби. Десятичную запятую преобразуй в точку.
Если в тексте нет исходных значений, верни пустой список rows. Не придумывай данные.
category и measure — короткие названия двух столбцов.
В chart выбери bar для сравнения, line для динамики, pie для долей или null,
если диаграмму не просят.
«Сделай таблицу и график динамики температуры, посчитай среднее: пн −5, вт 1, ср 3»
-> {"rows":[["Пн",-5],["Вт",1],["Ср",3]],"category":"День","measure":"Температура","chart":"line"}
"""
PROMPT = """Разбери запрос на график функции или на диаграмму по числовым точкам.
Верни JSON с полями formula, start, end, points, degree.
Для точечной диаграммы перенеси заданные числовые пары [x, y] в points в исходном порядке,
formula, start, end оставь null. Не добавляй и не округляй точки.
Для аппроксимации верни степень полинома в degree: для прямой 1, для квадратичной 2,
для кубической 3. Для диаграммы без аппроксимации degree оставь null.
«Точки: x равны 1 и 2, а y равны 3 и 4» -> {"formula":null,"start":null,"end":null,"points":[[1,3],[2,4]],"degree":null}
Для графика функции оставь points и degree равными null.
В formula запиши только выражение от x,
используй десятичную точку, круглые скобки и знак умножения *.
Доступны +, -, *, /, ^, pi, e, sin, cos, tan, cot, asin, acos, atan, sinh, cosh,
tanh, sqrt, cbrt, abs, exp, log, log2, log10, floor, ceil, sign.
log(x) — натуральный логарифм, log(x, 3) — логарифм по основанию 3.
Парабола без формулы — x^2, гипербола — 1/x, корень — sqrt(x), прямая — x.
Если задана формула или коэффициенты, сохрани их. Если нельзя определить функцию,
верни null в formula. Не добавляй формулу к просьбам, где функции нет.
Для start и end распознавай границы числами и словами, pi = 3.141592653589793.
Если границу не задали, верни null именно для этой границы. Не выдумывай интервал.
«Нарисуй параболу» -> {"formula":"x^2","start":null,"end":null}
«Покажи логарифм до десяти» -> {"formula":"log(x)","start":null,"end":10}
«Построй модуль икса от минус трёх до трёх» -> {"formula":"abs(x)","start":-3,"end":3}
«Покажи синус на положительных иксах» -> {"formula":"sin(x)","start":0,"end":null}
«Нарисуй тангенс около нуля» -> {"formula":"tan(x)","start":-2,"end":2}
"""


class ChatRequest(BaseModel):
    message: str


class GraphParameters(BaseModel):
    formula: str | None
    start: FiniteFloat | None
    end: FiniteFloat | None
    points: list[tuple[FiniteFloat, FiniteFloat]] | None = None
    degree: int | None = None


def read_model(text, prompt, parameters):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ],
        "format": parameters.model_json_schema(),
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 1024},
    }
    api_request = Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(api_request, timeout=90) as reply:
        content = json.load(reply)["message"]["content"]
    return parameters.model_validate_json(content)


def valid_interval(start: float, end: float) -> bool:
    return -LIMIT <= start < end <= LIMIT


def choose_interval(formula: Formula, start: float | None, end: float | None):
    if start is not None and end is not None:
        if not valid_interval(start, end):
            raise FormulaError("Укажи границы от −10000 до 10000, от меньшей к большей.")
        sample_formula(formula, start, end, POINTS)
        return start, end

    for radius in (10, 100, 1000, LIMIT):
        if start is not None:
            left, right = start, min(LIMIT, start + 2 * radius)
        elif end is not None:
            left, right = max(-LIMIT, end - 2 * radius), end
        else:
            left, right = -radius, radius
        if not valid_interval(left, right):
            raise FormulaError("Укажи границы от −10000 до 10000, от меньшей к большей.")
        try:
            sample_formula(formula, left, right, POINTS)
        except FormulaError:
            continue
        return left, right
    raise FormulaError("Не нашла действительных значений. Попробуй указать другой интервал.")


def point_reply(points, degree):
    _, rmse, r2 = build_point_graph(points, degree)
    x, y = zip(*points)
    query = {"x": x, "y": y}
    answer = f"Точечная диаграмма. Всего точек: {len(points)}."
    if degree is not None:
        query["degree"] = degree
        method = "Линейная аппроксимация." if degree == 1 else f"Аппроксимация полиномом степени {degree}."
        score = f"R² = {r2:.4f}." if isfinite(r2) else "R² не определён для одинаковых значений y."
        answer += f"\n{method} RMSE = {rmse:.4f}. {score}"
    return {"answer": answer, "graph_url": f"/api/graph/points?{urlencode(query, doseq=True)}"}


@app.get("/")
def index():
    return RedirectResponse("/frontend/")


@app.get("/api/test")
def test():
    return {"answer": "Python на связи!"}


@app.post("/api/chat")
def chat(request: ChatRequest):
    text = request.message.strip()
    if not text or len(text) > 1000:
        return {"answer": "Введи запрос длиной от 1 до 1000 символов."}

    start = end = None
    try:
        points = read_points(text)
        if points is not None:
            return point_reply(points, requested_degree(text))
        if is_dataset_request(text):
            return dataset_reply(read_model(text, DATA_PROMPT, Dataset), text)

        try:
            formula = parse_formula(text)
        except FormulaError:
            params = read_model(text, PROMPT, GraphParameters)
            if params.points is not None:
                degree = requested_degree(text)
                if degree is None and not FIT_EXCLUDED.search(text):
                    degree = params.degree
                return point_reply(params.points, degree)
            if params.formula is None:
                if POINT_INTENT.search(text):
                    return point_reply([], None)
                return {"answer": "Укажи функцию или числа для диаграммы. Например, «нарисуй параболу»."}
            formula = parse_formula(params.formula)
            start, end = params.start, params.end

            interval = INTERVAL.search(text.replace("−", "-"))
            if interval:
                start, end = (float(value.replace(",", ".")) for value in interval.groups())

        automatic = start is None or end is None
        start, end = choose_interval(formula, start, end)
    except (DatasetError, FormulaError, PointError) as error:
        return {"answer": str(error)}
    except HTTPError as error:
        if error.code == 404:
            return {"answer": f"Модель {MODEL} не найдена. Установи её командой ollama pull {MODEL}."}
        return {"answer": f"Ollama вернула ошибку HTTP {error.code}."}
    except (URLError, TimeoutError):
        return {"answer": "Не удалось связаться с Ollama. Проверь, запущена ли она."}
    except (ValueError, KeyError, TypeError):
        return {"answer": "Модель вернула параметры, которые не удалось прочитать."}

    query = urlencode({"formula": formula.text, "start": start, "end": end})
    description = f"График y = {formula.text} на интервале [{start:g}, {end:g}]"
    if automatic:
        description += ". Интервал подобран автоматически."
    return {"answer": description, "graph_url": f"/api/graph?{query}"}


@app.get("/api/graph")
def show_graph(
    start: FiniteFloat,
    end: FiniteFloat,
    formula: str | None = Query(default=None, max_length=256),
    function: str | None = Query(default=None, max_length=32),
):
    if not valid_interval(start, end):
        raise HTTPException(422, "Некорректный интервал")
    formula = formula or LEGACY_FORMULAS.get(function)
    if formula is None:
        raise HTTPException(422, "Укажи формулу")
    try:
        figure = graph_builder(formula, start, end, POINTS)
    except FormulaError as error:
        raise HTTPException(422, str(error)) from error
    return HTMLResponse(figure.to_html())


@app.get("/api/graph/test")
def test_graph():
    graph = graph_builder("sin(x)", -pi, pi, POINTS)
    return HTMLResponse(graph.to_html())


@app.get("/api/graph/points")
def show_points(
    x: Annotated[list[FiniteFloat], Query(min_length=1, max_length=MAX_POINTS)],
    y: Annotated[list[FiniteFloat], Query(min_length=1, max_length=MAX_POINTS)],
    degree: int | None = Query(default=None, ge=1, le=MAX_DEGREE),
):
    if len(x) != len(y):
        raise HTTPException(422, "Для каждого x нужно указать y.")
    try:
        graph, _, _ = build_point_graph(list(zip(x, y)), degree)
    except PointError as error:
        raise HTTPException(422, str(error)) from error
    return HTMLResponse(graph.to_html())


@app.get("/api/graph/dataset")
def show_dataset(
    label: Annotated[list[str], Query(min_length=1, max_length=MAX_ROWS)],
    value: Annotated[list[FiniteFloat], Query(min_length=1, max_length=MAX_ROWS)],
    category: Annotated[str, Query(min_length=1, max_length=MAX_LABEL)],
    measure: Annotated[str, Query(min_length=1, max_length=MAX_LABEL)],
    kind: ChartType,
):
    if len(label) != len(value):
        raise HTTPException(422, "Для каждой категории нужно указать значение.")
    try:
        graph = dataset_graph(list(zip(label, value)), category, measure, kind)
    except DatasetError as error:
        raise HTTPException(422, str(error)) from error
    return HTMLResponse(graph.to_html())


app.mount("/frontend", StaticFiles(directory=FRONTEND, html=True), name="frontend")
