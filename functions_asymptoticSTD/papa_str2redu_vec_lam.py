"""То же, но в параметризации цены риска. Перевод ``papa_str2redu_vec_lam.m``.

Вектор параметров тот же самой длины и раскладки, но позиции ``c`` и ``rho``
читаются как ``lam`` и ``LAM``, а физическая мера восстанавливается из
риск-нейтральной::

    c   = c^Q   + lam
    rho = rho^Q + LAM

Благодаря этому те же ``(G' R G)^{-1}`` дают стандартные ошибки прямо для цены
риска — панель B таблиц 2-3 статьи.
"""

from __future__ import annotations

import numpy as np

from functions_estimation.baseline.papa_str2redu import (
    H1_DEFAULT,
    H2_DEFAULT,
    N_MATURITY,
)

from ._vec_common import reduced_form_vector

__all__ = ["papa_str2redu_vec_lam"]


def papa_str2redu_vec_lam(
    paraSTR_vec: np.ndarray,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    alpha_terms: int = N_MATURITY - 1,
) -> np.ndarray:
    """``g(theta)`` для вектора ``(xi, alpha_0, lam, LAM, Sigma)``."""
    return reduced_form_vector(
        paraSTR_vec, H1=H1, H2=H2, parameterization="lambda", alpha_terms=alpha_terms
    )
