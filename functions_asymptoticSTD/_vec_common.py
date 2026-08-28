"""Общее тело ``papa_str2redu_vec.m`` и ``papa_str2redu_vec_lam.m``.

Два оригинальных файла различаются ровно тремя строками — тем, читать ли
позиции вектора как ``(c, rho)`` или как ``(lam, LAM)``. Дублировать ради этого
восемьдесят строк формул значило бы завести две копии, которые разойдутся при
первой же правке, поэтому тело вынесено сюда, а ``.m``-файлам соответствуют
две тонкие обёртки рядом.

Своего ``.m``-файла у модуля нет — отсюда подчёркивание в имени.
"""

from __future__ import annotations

import numpy as np

from functions_estimation.baseline.papa_str2redu import (
    H1_DEFAULT,
    H2_DEFAULT,
    N_MATURITY,
    maturity_rows,
    q_measure,
)
from functions_estimation.baseline.para_vec2ind_HW4 import para_vec2ind_HW4
from functions_estimation.ltvec import ltvec
from functions_python.matlab_compat import mrdivide, vec

__all__ = ["reduced_form_vector"]


def reduced_form_vector(
    param_vector: np.ndarray,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    parameterization: str = "P",
    alpha_terms: int = N_MATURITY - 1,
) -> np.ndarray:
    """Сложить предсказанную приведённую форму в один вектор ``g(theta)``."""
    xi, alpha_0, drift, persistence, Sigma = para_vec2ind_HW4(param_vector)
    Sigma_sq = Sigma @ Sigma.T

    q = q_measure(xi, Sigma, alpha_0, H1=H1, alpha_terms=alpha_terms)

    if parameterization == "P":
        c, rho = drift, persistence
    elif parameterization == "lambda":
        c = q.cQ + drift
        rho = q.rhoQ + persistence
    else:
        raise ValueError(
            f"parameterization должно быть 'P' или 'lambda', получено {parameterization!r}"
        )

    B = [q.beta_transpose[maturity_rows(j), :] for j in (1, 2, 3, 4)]
    A = [q.alpha[maturity_rows(j)].reshape(-1, 1) for j in (1, 2, 3, 4)]

    blocks: list[np.ndarray] = []
    for j in (1, 2, 3, 4):
        HB_j = H1 @ B[j - 1]
        HB_prev = H1 @ B[(j - 2) % 4]
        A_prev = A[(j - 2) % 4]

        Omega_j = HB_j @ Sigma_sq @ HB_j.T
        Phi_j = mrdivide(HB_j @ rho, HB_prev)
        phi_j = H1 @ A[j - 1] + HB_j @ c - Phi_j @ (H1 @ A_prev)

        blocks.append(vec(np.vstack([phi_j.T, Phi_j.T])))
        blocks.append(ltvec(Omega_j))

    for j in (1, 2, 3, 4):
        HB_j = H1 @ B[j - 1]
        Gamma_j = mrdivide(H2 @ B[j - 1], HB_j)
        gamma_j = H2 @ A[j - 1] - Gamma_j @ (H1 @ A[j - 1])
        blocks.append(vec(np.vstack([gamma_j.T, Gamma_j.T])))

    return np.vstack(blocks).ravel()
