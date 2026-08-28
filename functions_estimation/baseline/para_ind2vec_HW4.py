"""Структурные параметры -> плоский вектор. Перевод ``para_ind2vec_HW4.m``.

Оптимизатор работает с одним вектором длины 12. Раскладка (0-based)::

    [0:2]   xi                собственные значения rho^Q (нормировка JSZ)
    [2]     alpha_0 * 10
    [3:5]   c * 10            (или lam * 10 в лямбда-параметризации)
    [5:9]   rho по СТОЛБЦАМ   (или LAM)
    [9:12]  vech(Sigma) * 10

Множители 10 — из оригинала: они выравнивают масштаб, чтобы квазиньютоновский
оптимизатор с общим шагом не «проскакивал» мелкие коэффициенты. Их обязательно
учитывать при пересчёте стандартных ошибок (см. ``risk_price_std``).

Одна и та же раскладка обслуживает две параметризации: ``(xi, alpha_0, c, rho,
Sigma)`` и ``(xi, alpha_0, lam, LAM, Sigma)``, где ``lam = c - c^Q`` и
``LAM = rho - rho^Q`` — цена риска из уравнений (14)-(15) статьи.
"""

from __future__ import annotations

import numpy as np

from functions_python.matlab_compat import col

from ..ltvec import ltvec

__all__ = ["para_ind2vec_HW4"]


def para_ind2vec_HW4(
    xi: np.ndarray,
    alpha_0: float,
    c: np.ndarray,
    rho: np.ndarray,
    Sigma: np.ndarray,
) -> np.ndarray:
    """Упаковать параметры в вектор длины 12.

    Parameters
    ----------
    xi : (2,) собственные значения ``rho^Q``.
    alpha_0 : константа контракта нулевой срочности.
    c : (2, 1) снос VAR — либо ``lam``.
    rho : (2, 2) персистентность — либо ``LAM``.
    Sigma : (2, 2) нижняя треугольная матрица шоков.
    """
    return np.concatenate(
        [
            np.asarray(xi, dtype=float).ravel(),
            np.atleast_1d(np.asarray(alpha_0, dtype=float)).ravel() * 10.0,
            col(c).ravel() * 10.0,
            np.asarray(rho, dtype=float).flatten(order="F"),
            ltvec(Sigma).ravel() * 10.0,
        ]
    )
