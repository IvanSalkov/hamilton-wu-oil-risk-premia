"""Информационные матрицы МНК-оценок. Перевод ``information_matrix.m``."""

from __future__ import annotations

import numpy as np

from .duplication import duplication

__all__ = ["information_matrix"]


def information_matrix(
    x: np.ndarray, omega: np.ndarray, addconstant: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Информационные матрицы МНК-оценок VAR.

    Returns
    -------
    H : информация для ``vec([b0 b1]')`` — ``kron(inv(Omega), x' x)``.
    Hv : информация для ``vech(Omega)`` — ``T/2 * D' kron(inv(O), inv(O)) D``.

    Эти блоки собираются в блочно-диагональную взвешивающую матрицу ``R`` из
    формулы (36) статьи: минимизируемый критерий равен
    ``[pi_hat - g(theta)]' R [pi_hat - g(theta)]``.

    Множитель ``T`` уже сидит внутри ``x' x``, поэтому отдельно нигде не
    появляется — это важно помнить при расчёте стандартных ошибок.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if addconstant:
        x = np.hstack([np.ones((x.shape[0], 1)), x])

    omega = np.atleast_2d(np.asarray(omega, dtype=float))
    T = x.shape[0]
    omega_inv = np.linalg.inv(omega)

    H = np.kron(omega_inv, x.T @ x)
    d = duplication(omega.shape[0])
    Hv = (T / 2.0) * d.T @ np.kron(omega_inv, omega_inv) @ d
    return H, Hv
