"""Приведённая форма одним вектором, P-параметризация. Перевод ``papa_str2redu_vec.m``.

Нужен только для численного якобиана ``G = dg(theta)/dtheta'``, из которого
получается ковариация MCS-оценки ``(G' R G)^{-1}``.

Отличается от :func:`~functions_estimation.baseline.papa_str2redu.papa_str2redu`
двумя вещами:

* результат — плоский вектор, а не структура;
* цикл по ``alpha`` в оригинале идёт до 11, а не до 12, поэтому ``alpha[11]``
  остаётся нулём. Это расхождение самого оригинала; оно не влияет на оценки,
  только на стандартные ошибки (см. ``stderr.alpha_terms`` в конфигурации).
"""

from __future__ import annotations

import numpy as np

from functions_estimation.baseline.papa_str2redu import (
    H1_DEFAULT,
    H2_DEFAULT,
    N_MATURITY,
)

from ._vec_common import reduced_form_vector

__all__ = ["papa_str2redu_vec"]


def papa_str2redu_vec(
    paraSTR_vec: np.ndarray,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    alpha_terms: int = N_MATURITY - 1,
) -> np.ndarray:
    """``g(theta)`` для вектора ``(xi, alpha_0, c, rho, Sigma)``.

    Порядок элементов ЖЁСТКО согласован с блочной структурой матрицы ``R``
    (:func:`functions_python.stderr.weighting_matrix`) — менять нельзя::

        [vec([phi_j'; Phi_j']), vech(Omega_j)] для j = 1..4,   затем
        [vec([gamma_j'; Gamma_j'])]            для j = 1..4
    """
    return reduced_form_vector(
        paraSTR_vec, H1=H1, H2=H2, parameterization="P", alpha_terms=alpha_terms
    )
