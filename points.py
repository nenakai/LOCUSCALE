import re
from math import isfinite

from numpy.linalg import LinAlgError

from main import approximation_builder, scatter_builder

MAX_POINTS = 40
MAX_DEGREE = 5
NUMBER = r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?"
DOT_NUMBER = NUMBER.replace("[.,]", r"\.")
PAIR = re.compile(rf"\s*({NUMBER})\s*;\s*({NUMBER})\s*|\s*({DOT_NUMBER})\s*,\s*({DOT_NUMBER})\s*")
POINT_INTENT = re.compile(r"точеч|точк|диаграм|аппроксим|регресси|тренд", re.IGNORECASE)
FIT_INTENT = re.compile(r"аппроксим|регресси|тренд|подбери\s+(?:прямую|полином)", re.IGNORECASE)
FIT_EXCLUDED = re.compile(r"\bбез\s+(?:\w+\s+)?(?:аппроксимации|регрессии|тренда)\b", re.IGNORECASE)
DEGREE = re.compile(r"\b(?:степен\w*\s+(\d+)|(\d+)(?:-й|ой)?\s+степен\w*)\b", re.IGNORECASE)


class PointError(ValueError):
    pass


def read_points(text):
    """Keep the original coordinates when the request contains explicit pairs."""
    if not POINT_INTENT.search(text):
        return None

    groups = re.findall(r"\(([^()]*)\)", text.replace("−", "-"))
    matches = [PAIR.fullmatch(group) for group in groups]
    if not any(matches):
        return None
    if not all(matches):
        raise PointError("Запиши каждую точку как (x; y). Например, (1; 2,5).")

    return [
        tuple(float(value.replace(",", ".")) for value in match.groups() if value is not None)
        for match in matches
    ]


def requested_degree(text):
    if FIT_EXCLUDED.search(text):
        return None
    text = text.lower()
    match = DEGREE.search(text)
    if match:
        return int(match[1] or match[2])
    if "квадратич" in text:
        return 2
    if "кубическ" in text:
        return 3
    return 1 if FIT_INTENT.search(text) else None


def build_point_graph(points, degree=None):
    if not points:
        raise PointError("Укажи координаты точек, например (1; 2), (2; 4), (3; 5).")
    if len(points) > MAX_POINTS:
        raise PointError(f"За один запрос можно построить до {MAX_POINTS} точек.")
    if any(not isfinite(value) or abs(value) > 1e9 for pair in points for value in pair):
        raise PointError("Координаты должны быть числами от −1 000 000 000 до 1 000 000 000.")

    x, y = zip(*points)
    if degree is None:
        return scatter_builder(x, y), None, None
    if not 1 <= degree <= MAX_DEGREE:
        raise PointError(f"Для аппроксимации укажи степень от 1 до {MAX_DEGREE}.")
    if len(set(x)) <= degree:
        raise PointError(f"Для степени {degree} нужно хотя бы {degree + 1} разных значений x.")

    try:
        figure, rmse, r2 = approximation_builder(x, y, degree)
    except (LinAlgError, ValueError, FloatingPointError) as error:
        raise PointError("Не удалось рассчитать аппроксимацию. Проверь координаты точек.") from error
    if not isfinite(rmse):
        raise PointError("Не удалось рассчитать аппроксимацию. Проверь координаты точек.")
    return figure, rmse, r2
