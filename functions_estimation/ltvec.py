"""Нижний треугольник матрицы -> вектор. Перевод ``ltvec.m``."""

from __future__ import annotations

import numpy as np

__all__ = ["ltvec"]


def ltvec(m: np.ndarray) -> np.ndarray:
    """MATLAB ``ltvec``: нижний треугольник (с диагональю) в вектор-столбец.

    Для матрицы ``p x p`` результат равен ``[M[:, 0]; M[1:, 1]; M[2:, 2]; ...]``.
    Это привычная половинная векторизация ``vech``.

    Обратная функция — :func:`functions_estimation.veclt.veclt`.

    Examples
    --------
    >>> import numpy as np
    >>> ltvec(np.array([[1.0, 9.0], [2.0, 3.0]])).ravel()
    array([1., 2., 3.])
    """
    m = np.asarray(m, dtype=float)
    p = m.shape[0]
    if p == 0:
        return np.zeros((0, 1))
    return np.concatenate([m[ic:p, ic] for ic in range(p)]).reshape(-1, 1)
