"""Панель по контрактам -> панель по срочности. Перевод ``convert_contr2matu.m``."""

from __future__ import annotations

import numpy as np

__all__ = ["contracts_to_maturity"]


def contracts_to_maturity(
    data_weekly: np.ndarray, week_index: np.ndarray, j: int, m: int
) -> np.ndarray:
    """Выровнять панель недели ``j`` по срочности вместо контракта.

    Строка ``i`` результата берёт из контрактной панели столбцы ``i .. i + m``:
    по мере продвижения по месяцам «ближайший контракт» сдвигается ровно на
    один столбец.

    Parameters
    ----------
    data_weekly : ``(4T, N)`` панель, выровненная по контрактам.
    week_index : ``(4T,)`` номера недель (1..4).
    j : какая неделя месяца нужна.
    m : сколько месяцев срочности брать: ``0, 1, ..., m``.

    Returns
    -------
    ``(T', m + 1)``, где ``T' = min(T, N - m)``.

    Строк получается столько, на сколько хватает столбцов: последней строке нужен
    столбец ``T - 1 + m``. В оригинале контрактов ровно ``T``, поэтому последние
    ``m`` месяцев всегда терялись. Если оставить ``m`` «лишних» контрактов
    (``daily_to_pseudoweekly(..., n_extra_contracts=m)``), выходит полная панель
    на все ``T`` месяцев.
    """
    y_contr = data_weekly[week_index == j, :]
    T, N = y_contr.shape
    n_rows = min(T, N - m)
    out = np.zeros((n_rows, m + 1))
    for i in range(n_rows):
        out[i, :] = y_contr[i, i : i + m + 1]
    return out
