"""Рекурсии коэффициентов цен с произвольной мерой. Перевод ``ab_baseline.m``."""

from __future__ import annotations

import numpy as np

__all__ = ["ab_baseline", "N_MATURITY"]

N_MATURITY = 12
"""Число рассматриваемых срочностей: n = 0, 1, ..., 11 недель."""


def ab_baseline(
    c_like: np.ndarray,
    rho_like: np.ndarray,
    Sigma: np.ndarray,
    alpha_0: float,
    beta_0: np.ndarray,
    n_maturity: int = N_MATURITY,
) -> tuple[np.ndarray, np.ndarray]:
    """Рекурсии (10)-(11) с произвольной парой ``(снос, персистентность)``::

        beta_n' = beta_{n-1}' rho_like
        alpha_n = alpha_{n-1} + beta_{n-1}' c_like + 0.5 beta_{n-1}' SS' beta_{n-1}

    Используется для контрфактических цен: если подставить P-меру ``(c, rho)``
    вместо Q-меры ``(c^Q, rho^Q)``, получатся цены ``f~_nt``, которые
    наблюдались бы при нулевой компенсации за риск. Разность ``f~_nt - f_nt`` —
    премия за риск (Figure 4 статьи).

    Returns
    -------
    alpha : (n_maturity,) свободные члены.
    beta_transpose : (n_maturity, 2) строка ``i`` равна ``beta_i'``.
    """
    Sigma = np.asarray(Sigma, dtype=float)
    Sigma_sq = Sigma @ Sigma.T
    c_like = np.asarray(c_like, dtype=float).reshape(-1, 1)
    rho_like = np.asarray(rho_like, dtype=float)

    beta_transpose = np.zeros((n_maturity, 2))
    beta_transpose[0, :] = np.asarray(beta_0, dtype=float).ravel()
    for i in range(1, n_maturity):
        beta_transpose[i, :] = beta_transpose[i - 1, :] @ rho_like

    bsb = np.einsum("ij,jk,ik->i", beta_transpose, Sigma_sq, beta_transpose)

    c_flat = c_like.ravel()
    alpha = np.zeros(n_maturity)
    alpha[0] = alpha_0
    for i in range(1, n_maturity):
        alpha[i] = alpha[i - 1] + float(beta_transpose[i - 1, :] @ c_flat) + 0.5 * bsb[i - 1]

    return alpha, beta_transpose
