"""МНК-регрессия. Перевод ``ols.m``.

Первый шаг Hamilton-Wu — оценка НЕОГРАНИЧЕННОЙ приведённой формы. Из раздела 3.1
статьи следует, что правдоподобие (28) максимизируется набором обычных МНК-регрессий,
отдельных для каждой недели месяца ``j = 1..4``.

Расширенный вариант с t-статистиками и R² — в :mod:`functions_estimation.ols_`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from functions_python.matlab_compat import mldivide

from .var_OLS import var_OLS

__all__ = ["OLSResult", "ols"]


class OLSResult(NamedTuple):
    """Результат МНК-регрессии ``y = b0 + b1 @ x + u``.

    Attributes
    ----------
    b0 : (Ny, 1) свободный член.
    b1 : (Ny, Nx) матрица наклонов, строки — уравнения.
    omega : (Ny, Ny) ковариация остатков с делителем ``T``.
    u : (T, Ny) остатки.
    """

    b0: np.ndarray
    b1: np.ndarray
    omega: np.ndarray
    u: np.ndarray


def ols(y: np.ndarray, x: np.ndarray, addconstant: bool = True) -> OLSResult:
    """МНК-регрессия ``y`` на ``x``.

    Parameters
    ----------
    y : (T, Ny) зависимые переменные.
    x : (T, Nx) регрессоры БЕЗ константы, если ``addconstant=True``.
    addconstant : добавить ли столбец единиц слева.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if x.ndim == 1:
        x = x.reshape(-1, 1)

    if addconstant:
        x = np.hstack([np.ones((x.shape[0], 1)), x])

    para = mldivide(x, y)  # (1 + Nx, Ny), столбцы — уравнения
    b0 = para[0:1, :].T
    b1 = para[1:, :].T
    u = y - x @ para
    return OLSResult(b0=b0, b1=b1, omega=var_OLS(u), u=u)
