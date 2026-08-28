"""Асимптотические стандартные ошибки: сборка ``R`` и ``(G' R G)^{-1}``.

Это блок «calculate asymptotic standard errors» из ``estimation_baseline.m`` и
``estimation_seasonal_xi_invariant.m``. Отдельного ``.m``-файла у него нет —
в MATLAB он написан прямо в скрипте, поэтому в питоновской версии живёт здесь,
а не в зеркальной папке ``functions_asymptoticSTD``.

Hamilton-Wu (2012b) показывают, что ковариация MCS-оценки равна::

    Var(theta_hat) = (G' R G)^{-1},    G = dg(theta)/dtheta' в точке оптимума

Это обычная асимптотика ММП, но без вторых производных правдоподобия: ``R`` —
блочно-диагональная информационная матрица МНК-оценок, а ``G`` — численный
якобиан отображения «структура -> приведённая форма».

Множитель ``T`` нигде не появляется явно, потому что уже сидит внутри блоков
``R`` (там стоит ``x' x``, а не ``x' x / T``).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag

from functions_asymptoticSTD.numgrad import numgrad
from functions_asymptoticSTD.papa_str2redu_vec import papa_str2redu_vec
from functions_asymptoticSTD.papa_str2redu_vec_lam import papa_str2redu_vec_lam
from functions_estimation.baseline.MCS_HW4 import ReducedFormEstimates
from functions_estimation.baseline.papa_str2redu import (
    H1_DEFAULT,
    H2_DEFAULT,
    N_MATURITY,
)
from functions_python.params import StructuralParams

__all__ = ["weighting_matrix", "asymptotic_cov", "param_std"]


def weighting_matrix(est: ReducedFormEstimates) -> np.ndarray:
    """Блочно-диагональная матрица ``R`` (48 x 48).

    Перевод строки ``R = blkdiag(H_11, Hv_11, ...)`` из ``estimation_baseline.m``.
    Порядок блоков ОБЯЗАН совпадать с порядком элементов в
    :func:`functions_asymptoticSTD.papa_str2redu_vec.papa_str2redu_vec`::

        H1_j (6x6), Hv_j (3x3) для j = 1..4,   затем   H2_j (3x3) для j = 1..4
    """
    blocks: list[np.ndarray] = []
    for j in range(4):
        blocks.append(est.H1_info[j])
        blocks.append(est.Hv_info[j])
    for j in range(4):
        blocks.append(est.H2_info[j])
    return block_diag(*blocks)


def asymptotic_cov(
    param_vector: np.ndarray,
    est: ReducedFormEstimates,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    parameterization: str = "P",
    alpha_terms: int = N_MATURITY - 1,
    delta: float = 1e-5,
    scheme: str = "forward",
) -> np.ndarray:
    """Ковариационная матрица (12 x 12) вектора параметров.

    ВАЖНО: матрица относится к вектору В ЕГО ВНУТРЕННЕЙ ШКАЛЕ, где ``alpha_0``,
    снос и ``vech(Sigma)`` умножены на 10. Поэтому :func:`param_std` делит корни
    из диагонали обратно, а линейные комбинации (как в
    :func:`functions_python.riskprem.risk_price_std`) обязаны учитывать множитель.

    Parameters
    ----------
    parameterization : ``"P"`` даёт ошибки для ``(c, rho)``, ``"lambda"`` — для
        цены риска ``(lam, LAM)``. В статье таблицы 2-3 показывают обе панели,
        и вторая получена именно перепараметризацией.
    """
    if parameterization == "P":
        g_fun = papa_str2redu_vec
    elif parameterization == "lambda":
        g_fun = papa_str2redu_vec_lam
    else:
        raise ValueError(
            f"parameterization должно быть 'P' или 'lambda', получено {parameterization!r}"
        )

    g = numgrad(
        lambda v: g_fun(v, H1=H1, H2=H2, alpha_terms=alpha_terms),
        param_vector,
        delta=delta,
        scheme=scheme,
    )
    R = weighting_matrix(est)
    return np.linalg.inv(g.T @ R @ g)


def param_std(cov: np.ndarray) -> StructuralParams:
    """Стандартные ошибки из ковариационной матрицы, разложенные по параметрам.

    Корни диагонали упаковываются той же раскладкой, что и сами оценки, поэтому
    деление на 10 внутри :meth:`StructuralParams.from_vector` автоматически
    переводит ошибки в шкалу исходных параметров.
    """
    return StructuralParams.from_vector(np.sqrt(np.diag(np.asarray(cov, dtype=float))))
