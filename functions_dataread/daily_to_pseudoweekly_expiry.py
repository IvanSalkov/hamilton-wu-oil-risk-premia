"""Дневные данные -> псевдонедельные. Перевод ``daily_to_pseudoweekly_expiry.m``.

Календарь модели нестандартный и полностью определяется экспирациями NYMEX.
«Месяц», ведущий к экспирации ближнего контракта, делится на четыре
«псевдонедели» (раздел 2.3 статьи)::

    неделя 1 — последний торговый день ПРЕДЫДУЩЕГО календарного месяца
    неделя 2 — 5-й торговый день текущего месяца
    неделя 3 — 10-й торговый день текущего месяца
    неделя 4 — день экспирации ближнего контракта

Такое деление сохраняет календарную структуру сырых данных и объясняет, почему
параметры приведённой формы «сезонны» по ``j``: с каждой новой неделей число
недель до экспирации наблюдаемых контрактов меняется.
"""

from __future__ import annotations

import numpy as np

from .month_add import month_add

__all__ = ["daily_to_pseudoweekly"]


def daily_to_pseudoweekly(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m_begin: int,
    m_end: int,
    n_extra_contracts: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Дневные данные -> псевдонедельные, выровненные по КОНТРАКТАМ.

    Parameters
    ----------
    date_daily : ``(T_d,)`` даты ``YYYYMMDD`` (торговые дни).
    contracts_all : ``(N,)`` месяцы экспирации контрактов, формат ``YYYYMM``.
    data_daily : ``(T_d, N)`` цены закрытия; ``NaN`` — контракт не торгуется.
    m_begin, m_end : границы выборки, формат ``YYYYMM`` (включительно).
    n_extra_contracts : сколько контрактов оставить СВЕРХ минимально нужного
        набора. ``0`` — как в оригинале: ровно ``T`` контрактов, из-за чего
        последние ``m`` месяцев потом теряются в :func:`contracts_to_maturity`.
        ``m`` — хватит на полную панель по всем ``T`` месяцам.

    Returns
    -------
    date_weekly ``(4T,)``, data_weekly ``(4T, N')``, contracts ``(N',)``,
    week_index ``(4T,)`` со значениями 1..4.

    Notes
    -----
    День экспирации внутри месяца определяется не из календаря, а из данных:
    отбрасываем контракты, уже не торговавшиеся в первый день месяца, и берём
    последний день, когда ближайший из оставшихся ещё котировался.

    Из-за недели 1 функции нужен хотя бы один торговый день ДО ``m_begin``.
    """
    date_daily = np.asarray(date_daily).astype(np.int64).ravel()
    contracts_all = np.asarray(contracts_all).astype(np.int64).ravel()
    data_daily = np.asarray(data_daily, dtype=float)

    ym_daily = date_daily // 100
    months = np.unique(ym_daily)
    months = months[(months >= m_begin) & (months <= m_end)]

    T = months.size
    N = data_daily.shape[1]
    date_weekly = np.zeros(4 * T, dtype=np.int64)
    data_weekly = np.zeros((4 * T, N))
    week_index = np.tile(np.arange(1, 5), T)

    for i, ym in enumerate(months):
        in_month = np.flatnonzero(ym_daily == ym)
        prev_day = in_month[0] - 1
        if prev_day < 0:
            raise ValueError(
                f"нет торгового дня перед {ym}: неделя 1 требует последний день "
                "предыдущего месяца, начните выборку хотя бы на месяц позже"
            )

        temp_date = date_daily[in_month]
        temp_data = data_daily[in_month, :]

        # Контракты, живые в первый день месяца; первый из них — ближайший.
        alive = ~np.isnan(temp_data[0, :])
        nearest = temp_data[:, alive][:, 0]
        idx_expiry = int(np.flatnonzero(~np.isnan(nearest))[-1])

        rows = [4, 9, idx_expiry]  # 5-й и 10-й торговые дни (0-based), затем экспирация
        date_weekly[i * 4 : (i + 1) * 4] = np.concatenate(
            [[date_daily[prev_day]], temp_date[rows]]
        )
        data_weekly[i * 4 : (i + 1) * 4, :] = np.vstack(
            [data_daily[prev_day, :], temp_data[rows, :]]
        )

    # Оставляем только те контракты, которые наблюдаются на всём горизонте:
    # от «первый месяц + 2» до «последний месяц + 1» (+ запас, если запрошен).
    # Для месяца M ближайший живой контракт экспирируется в M + 1, поэтому
    # строке месяца M нужны контракты M+1, ..., M+1+m.
    lo = month_add(int(date_weekly[0] // 100), 2)
    hi = month_add(int(date_weekly[-1] // 100), 1 + int(n_extra_contracts))
    keep = (contracts_all >= lo) & (contracts_all <= hi)

    return date_weekly, data_weekly[:, keep], contracts_all[keep], week_index
