"""Ковариация остатков МНК. Перевод ``var_OLS.m``."""

from __future__ import annotations

import numpy as np

__all__ = ["var_OLS"]


def var_OLS(u: np.ndarray) -> np.ndarray:
    """Ковариация остатков ``u' u / T``.

    Делитель ``T``, а не ``T - k``: это ML-оценка, и именно она согласована с
    информационной матрицей в :func:`functions_estimation.information_matrix`.
    Оценка ``sigma_e`` в статье (уравнение 31) тоже получается с делителем ``T``.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u.reshape(-1, 1)
    T = u.shape[0]
    return (u.T @ u) / T
