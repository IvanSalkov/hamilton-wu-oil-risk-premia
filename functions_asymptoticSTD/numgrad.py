"""Численный якобиан. Перевод ``numgrad.m``."""

from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["numgrad"]


def numgrad(
    fcn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    delta: float = 1e-5,
    scheme: str = "forward",
) -> np.ndarray:
    """Численный якобиан вектор-функции.

    Parameters
    ----------
    fcn : отображение (n,) -> (m,).
    x : (n,) точка дифференцирования.
    delta : АБСОЛЮТНЫЙ шаг (как в оригинале, не относительный).
    scheme : ``"forward"`` воспроизводит ``numgrad.m`` буквально;
        ``"central"`` вдвое дороже, но точнее (ошибка ``O(delta^2)`` вместо
        ``O(delta)``) — разумный выбор, если не нужна побитовая сверка с MATLAB.

    Returns
    -------
    (m, n) якобиан.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    f0 = np.asarray(fcn(x), dtype=float).ravel()
    g = np.zeros((f0.size, n))

    for i in range(n):
        step = np.zeros(n)
        step[i] = delta
        if scheme == "forward":
            g[:, i] = (np.asarray(fcn(x + step)).ravel() - f0) / delta
        elif scheme == "central":
            fp = np.asarray(fcn(x + step)).ravel()
            fm = np.asarray(fcn(x - step)).ravel()
            g[:, i] = (fp - fm) / (2.0 * delta)
        else:
            raise ValueError(f"scheme должно быть 'forward' или 'central', получено {scheme!r}")

    return g
