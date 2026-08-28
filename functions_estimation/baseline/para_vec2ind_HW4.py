"""Плоский вектор -> структурные параметры. Перевод ``para_vec2ind_HW4.m``.

Обратная к :func:`functions_estimation.baseline.para_ind2vec_HW4.para_ind2vec_HW4`;
раскладка вектора описана там же.
"""

from __future__ import annotations

import numpy as np

from ..veclt import veclt

__all__ = ["para_vec2ind_HW4", "N_FACTORS", "N_PARAMS"]

N_FACTORS = 2
"""Число латентных факторов (уровень и наклон кривой) — ``x_t`` в уравнении (3)."""

N_PARAMS = 12
"""Длина плоского вектора параметров: 2 + 1 + 2 + 4 + 3."""


def para_vec2ind_HW4(
    parameters: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Распаковать вектор длины 12.

    Returns
    -------
    ``(xi, alpha_0, c, rho, Sigma)``. В лямбда-параметризации те же позиции
    читаются как ``(xi, alpha_0, lam, LAM, Sigma)`` — вектор один и тот же.
    """
    v = np.asarray(parameters, dtype=float).ravel()
    if v.size != N_PARAMS:
        raise ValueError(f"ожидался вектор длины {N_PARAMS}, получено {v.size}")

    n = N_FACTORS
    i1, i2, i3, i4 = n, n + 1, n + 1 + n, n + 1 + n + n * n
    return (
        v[0:i1].copy(),
        float(v[i1:i2][0] / 10.0),
        v[i2:i3].reshape(-1, 1) / 10.0,
        v[i3:i4].reshape((n, n), order="F").copy(),
        veclt(v[i4:] / 10.0),
    )
