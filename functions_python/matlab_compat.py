"""Тонкий слой совместимости с MATLAB.

Здесь собраны операции, у которых в MATLAB и NumPy разная семантика. Держим их
в одном месте, чтобы остальной код читался как построчный перевод .m-файлов и
чтобы каждое расхождение было явным, а не спрятанным в теле формулы.

Главные ловушки, ради которых существует модуль:

* ``A\\B`` и ``B/A`` — левое и правое деление матриц (MATLAB решает систему, а не
  умножает на явную обратную; для неквадратных матриц это МНК).
* ``M(:)`` — разворачивание матрицы по СТОЛБЦАМ (Fortran-порядок), тогда как
  ``ndarray.flatten()`` по умолчанию идёт по строкам.
* ``chol`` в MATLAB возвращает ВЕРХНЮЮ треугольную ``R`` с ``A = R'R``; в NumPy
  ``cholesky`` сразу отдаёт нижнюю. В оригинале пишут ``chol(A)'`` — это ровно
  ``numpy.linalg.cholesky(A)``.

Собственного .m-файла у модуля нет: в MATLAB всё это встроенные операторы.
"""

from __future__ import annotations

import numpy as np

__all__ = ["mldivide", "mrdivide", "vec", "rcond", "chol_lower", "col"]


def col(x) -> np.ndarray:
    """Привести к столбцу-вектору формы (n, 1)."""
    return np.asarray(x, dtype=float).reshape(-1, 1)


def mldivide(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """MATLAB ``A\\B``: решение ``A @ X = B``.

    Для квадратной невырожденной ``A`` — точное решение системы; для
    прямоугольной — МНК-решение (как ``\\`` в MATLAB).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2:
        raise ValueError("A должна быть матрицей")
    if A.shape[0] == A.shape[1]:
        return np.linalg.solve(A, B)
    return np.linalg.lstsq(A, B, rcond=None)[0]


def mrdivide(B: np.ndarray, A: np.ndarray) -> np.ndarray:
    """MATLAB ``B/A``: решение ``X @ A = B``, то есть ``B @ inv(A)``."""
    return mldivide(np.asarray(A, dtype=float).T, np.asarray(B, dtype=float).T).T


def vec(M: np.ndarray) -> np.ndarray:
    """MATLAB ``M(:)`` — развернуть по столбцам в вектор формы (n, 1)."""
    return np.asarray(M, dtype=float).flatten(order="F").reshape(-1, 1)


def rcond(M: np.ndarray) -> float:
    """Оценка обратного числа обусловленности (аналог MATLAB ``rcond``).

    MATLAB использует 1-норму и LAPACK-оценку; здесь берём точное
    ``1 / cond(M, 1)``. Значения различаются в пределах пары процентов, а
    применяется величина только для порогового отсева вырожденных матриц.
    """
    M = np.asarray(M, dtype=float)
    try:
        c = np.linalg.cond(M, 1)
    except np.linalg.LinAlgError:
        return 0.0
    if not np.isfinite(c) or c == 0.0:
        return 0.0
    return float(1.0 / c)


def chol_lower(A: np.ndarray) -> np.ndarray:
    """MATLAB ``chol(A)'`` — нижний треугольный множитель Холецкого."""
    return np.linalg.cholesky(np.asarray(A, dtype=float))
