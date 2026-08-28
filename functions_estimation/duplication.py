"""Дупликационная матрица Магнуса-Нойдекера. Перевод ``duplication.m``."""

from __future__ import annotations

import numpy as np

__all__ = ["duplication"]


def duplication(n: int) -> np.ndarray:
    """Дупликационная матрица ``D_n``: ``vec(A) = D_n @ vech(A)``.

    Строится точно так же, как в MATLAB-оригинале (второй метод), результат —
    массив формы ``(n * n, n * (n + 1) / 2)``.

    Нужна для информационной матрицы ковариаций: параметров в ``Omega`` не
    ``n^2``, а ``n(n+1)/2``, и ``D_n`` переводит между двумя представлениями.
    """
    a = np.tril(np.ones((n, n)))
    flat = a.flatten(order="F")
    idx = np.flatnonzero(flat)
    flat[idx] = np.arange(1, idx.size + 1)
    a = flat.reshape((n, n), order="F")
    a = a + np.tril(a, -1).T
    j = a.flatten(order="F").astype(int)

    m = n * (n + 1) // 2
    d = np.zeros((n * n, m))
    for r in range(n * n):
        d[r, j[r] - 1] = 1.0
    return d
