"""Вектор -> нижняя треугольная матрица. Перевод ``veclt.m``."""

from __future__ import annotations

import numpy as np

__all__ = ["veclt"]


def veclt(v: np.ndarray) -> np.ndarray:
    """MATLAB ``veclt``: обратная к :func:`functions_estimation.ltvec.ltvec`.

    Размер восстанавливается как ``p = floor(sqrt(2 * len(v)))`` — ровно как в
    оригинале, поэтому длина ``v`` должна быть ``p (p + 1) / 2``.

    Examples
    --------
    >>> import numpy as np
    >>> veclt(np.array([1.0, 2.0, 3.0]))
    array([[1., 0.],
           [2., 3.]])
    """
    v = np.asarray(v, dtype=float).ravel()
    ll = v.size
    p = int(np.floor(np.sqrt(2 * ll)))
    m = np.zeros((p, p))
    ix = 0
    il = p
    for ic in range(p):
        m[ic:p, ic] = v[ix : ix + il]
        ix += il
        il -= 1
    return m
