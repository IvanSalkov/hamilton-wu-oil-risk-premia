"""Экспирации контрактов и второй, «привязанный к экспирации», календарь.

Зачем это понадобилось. Календарь Hamilton & Wu привязан к КАЛЕНДАРНОМУ месяцу:
последний день предыдущего месяца, 5-й торговый день, 10-й торговый день,
экспирация. Он подогнан под WTI, у которой торги прекращаются за три рабочих дня
до 25-го числа предыдущего месяца — то есть примерно на 14-м торговом дне.
Четыре наблюдения ложатся почти равномерно, по одному в неделю.

С другими товарами так не выходит. У Brent (`QA` — NYMEX BZ, денежный расчёт по
ICE Brent) правило другое, и оно ещё и менялось:

* до контракта март-2016 — рабочий день, непосредственно предшествующий 15-му
  календарному дню до 1-го числа месяца поставки. Экспирация приходится на
  6-18-й торговый день, медиана 11. В 134 месяцах из 314 она попадает НЕ ПОЗЖЕ
  10-го торгового дня, то есть псевдонеделя 4 совпадает с 3-й или идёт раньше неё;
* с марта-2016 — последний рабочий день второго месяца перед месяцем поставки.
  Экспирация ложится на последний торговый день месяца, и от 10-го дня до неё
  остаётся не пять торговых дней, а десять с лишним.

Поэтому здесь второй календарь, **привязанный к экспирации**: четыре наблюдения
отсчитываются НАЗАД от дня экспирации с шагом :data:`PSEUDOWEEK_STEP` торговых
дней::

    неделя 1 — экспирация - 15 торговых дней
    неделя 2 — экспирация - 10 торговых дней
    неделя 3 — экспирация -  5 торговых дней
    неделя 4 — день экспирации

Шаг 5 выбран потому, что в торговом месяце около 20-22 дней: четыре псевдонедели
покрывают ровно месяц, как в статье. Для WTI оба календаря почти совпадают —
это видно в ноутбуке, — а для любого другого товара привязанный к экспирации
работает независимо от биржевого правила и переживает смену правила посреди
выборки.

Сам день экспирации берётся ИЗ ДАННЫХ: это последний день, когда контракт ещё
котировался. Биржевое правило нужно только для контрактов, которые ещё живы, —
их экспирация не состоялась, и взять её неоткуда (:func:`rule_expiry`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "PSEUDOWEEK_STEP",
    "PAPER",
    "BY_EXPIRY",
    "observed_expiry",
    "wti_expiry",
    "brent_expiry",
    "rule_expiry",
    "product_of",
    "resolve_calendar",
    "expiry_rows",
    "daily_to_pseudoweekly_by_expiry",
    "available_sample_by_expiry",
]

PSEUDOWEEK_STEP = 5
"""Сколько торговых дней между псевдонеделями в календаре, привязанном к экспирации."""

PAPER = "paper"
"""Календарь статьи: последний день пред. месяца, 5-й, 10-й торговый день, экспирация."""

BY_EXPIRY = "expiry"
"""Календарь, привязанный к экспирации: экспирация -15, -10, -5, 0 торговых дней."""


# ---------------------------------------------------------------------------
# Экспирация из данных
# ---------------------------------------------------------------------------

def observed_expiry(
    date_daily: np.ndarray, contracts_all: np.ndarray, data_daily: np.ndarray
) -> pd.DataFrame:
    """День экспирации каждого контракта, вычитанный из самих котировок.

    Экспирация — последний день, когда контракт ещё котировался. Календарь для
    этого не нужен, поэтому способ работает для любого товара и переживает смену
    биржевого правила посреди выборки.

    Контракты, которые торгуются прямо сейчас, распознаются по тому, что их
    котировки доходят до последнего дня файла: там «последний день» значит
    «данные кончились», а не «контракт погас». Такие строки помечены
    ``expired = False`` — в панель они не попадают, а для графика их экспирацию
    считает :func:`rule_expiry`.

    Returns
    -------
    Таблица, индексированная месяцем контракта ``YYYYMM``, со столбцами
    ``столбец`` (номер столбца в «лесенке»), ``строка`` (номер торгового дня),
    ``день`` (``YYYYMMDD``) и ``expired``.
    """
    date_daily = np.asarray(date_daily).astype(np.int64).ravel()
    contracts_all = np.asarray(contracts_all).astype(np.int64).ravel()
    alive = ~np.isnan(np.asarray(data_daily, dtype=float))

    last_row = date_daily.size - 1
    rows = []
    for j, contract in enumerate(contracts_all):
        quoted = np.flatnonzero(alive[:, j])
        if quoted.size == 0:
            continue
        r = int(quoted[-1])
        rows.append((int(contract), j, r, int(date_daily[r]), r < last_row))

    out = pd.DataFrame(rows, columns=["контракт", "столбец", "строка", "день", "expired"])
    return out.set_index("контракт")


# ---------------------------------------------------------------------------
# Биржевые правила — только для ещё не погасших контрактов
# ---------------------------------------------------------------------------

def _add_months(ym: int, k: int) -> int:
    """Прибавить ``k`` месяцев к дате ``YYYYMM`` (шаг любой, в отличие от ``month_add``)."""
    year, month = divmod(int(ym), 100)
    total = year * 12 + (month - 1) + int(k)
    return (total // 12) * 100 + (total % 12) + 1


def _to_int(day: np.datetime64) -> int:
    return int(str(day)[:10].replace("-", ""))


def wti_expiry(delivery: int) -> int:
    """WTI (`CL`): три торговых дня до 25-го числа месяца перед месяцем поставки.

    Праздники США не учитываются, поэтому дата может разойтись с фактической на
    день-другой. Для уже погасших контрактов это не нужно — там берётся
    :func:`observed_expiry`.

    Examples
    --------
    >>> wti_expiry(202603)          # поставка март-2026
    20260220
    """
    year, month = divmod(_add_months(delivery, -1), 100)
    return _to_int(
        np.busday_offset(np.datetime64(f"{year:04d}-{month:02d}-25"), -3, roll="backward")
    )


BRENT_NEW_RULE_FROM = 201603
"""Первый контракт Brent, погасший по новому правилу ICE (29 января 2016 года).

ICE поменял календарь Brent в январе 2016-го: до этого экспирация была примерно
за полтора месяца до поставки и приходилась на середину месяца, после — на
последний рабочий день второго месяца перед поставкой."""


def brent_expiry(delivery: int) -> int:
    """Brent (`QA` — NYMEX BZ, зеркало ICE Brent). Оба правила, старое и новое.

    * с контракта :data:`BRENT_NEW_RULE_FROM` — последний рабочий день второго
      месяца перед месяцем поставки;
    * до него — последний рабочий день СТРОГО перед 15-м календарным днём до
      1-го числа месяца поставки.

    Праздники Лондона не учитываются — только выходные.

    Examples
    --------
    >>> brent_expiry(201512)        # старое правило
    20151113
    >>> brent_expiry(201603)        # новое правило, первый контракт
    20160129
    """
    delivery = int(delivery)
    if delivery >= BRENT_NEW_RULE_FROM:
        year, month = divmod(_add_months(delivery, -1), 100)
        first_next = np.datetime64(f"{year:04d}-{month:02d}-01")
        return _to_int(np.busday_offset(first_next, -1, roll="forward"))

    year, month = divmod(delivery, 100)
    cutoff = np.datetime64(f"{year:04d}-{month:02d}-01") - np.timedelta64(15, "D")
    # roll="forward" + смещение -1 даёт «последний рабочий день строго раньше cutoff»
    # и когда cutoff рабочий, и когда он выпал на выходные.
    return _to_int(np.busday_offset(cutoff, -1, roll="forward"))


PRODUCTS = {
    "WTI": (("WTI", "CL"), wti_expiry, PAPER),
    "Brent": (("BRENT", "QA"), brent_expiry, BY_EXPIRY),
}
"""Что мы знаем про товар: по каким кускам имени файла его узнавать, биржевое
правило экспирации и календарь псевдонедель по умолчанию.

Календарь статьи оставлен только за WTI — именно под неё он подогнан. Всё
остальное считается по экспирациям из данных."""


def product_of(name: str | Path) -> str | None:
    """Угадать товар по имени файла: ``ladder_WTI`` -> ``"WTI"``.

    Имя файла ищется среди опознавательных кусков из :data:`PRODUCTS` — годится
    и название товара, и биржевой тикер. ``None``, если ничего не нашлось: тогда
    календарь берётся привязанный к экспирации, а прогнозная экспирация не
    считается вовсе.

    Examples
    --------
    >>> product_of("data/ladder_WTI.xlsx")
    'WTI'
    >>> product_of("matrices/ladder_QAZ27.xlsx")
    'Brent'
    >>> product_of("brent_daily.csv")
    'Brent'
    """
    stem = Path(str(name)).stem.upper()
    for product, (aliases, _rule, _calendar) in PRODUCTS.items():
        if any(alias in stem for alias in aliases):
            return product
    return None


def rule_expiry(delivery: int, product: str | None) -> int | None:
    """Экспирация по биржевому правилу; ``None``, если правило неизвестно."""
    if product is None or product not in PRODUCTS:
        return None
    return PRODUCTS[product][1](delivery)


def resolve_calendar(calendar: str, product: str | None) -> str:
    """Разобрать значение ручки ``CALENDAR``: ``"auto"``, ``"paper"`` или ``"expiry"``.

    ``"auto"`` — календарь статьи для WTI, привязанный к экспирации для всего
    остального.
    """
    if calendar in (PAPER, BY_EXPIRY):
        return calendar
    if calendar != "auto":
        raise ValueError(
            f"неизвестный календарь {calendar!r}: ожидается "
            f"'auto', {PAPER!r} или {BY_EXPIRY!r}"
        )
    return PRODUCTS[product][2] if product in PRODUCTS else BY_EXPIRY


# ---------------------------------------------------------------------------
# Календарь, привязанный к экспирации
# ---------------------------------------------------------------------------

def expiry_rows(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m: int = 2,
    step: int = PSEUDOWEEK_STEP,
) -> pd.DataFrame:
    """Строки будущей панели: по одной на каждую состоявшуюся экспирацию.

    Строка ``i`` — это «месяц», ведущий к экспирации ``i``-го контракта. Её
    четыре псевдонедели стоят на ``step`` торговых дней друг от друга, последняя
    приходится на день экспирации.

    «Торговый день» здесь — день, когда торговался САМ контракт, а не просто
    строка файла. Иначе счёт сбивают дни, которые торговым днём не были:
    в ``data/ladder_CLZ27.xlsx`` есть строка 26.11.1992 (День благодарения) с
    единственной случайной котировкой контракта на три года вперёд, а в
    ``data/ladder_QAZ27.xlsx`` контракт январь-2003 не котировался шесть дней
    подряд перед самой экспирацией.

    Отбираются только те контракты, которые

    * уже погасли внутри файла (иначе дня экспирации мы не знаем);
    * идут подряд по месяцам — на этом держится переход к срочностям;
    * успели наторговать ``3 * step`` дней до экспирации;
    * котировались вместе с ``m`` следующими контрактами во все четыре дня.

    Returns
    -------
    Таблица со столбцами ``контракт``, ``столбец``, ``месяц`` (метка строки) и
    ``нед1``..``нед4`` (номера торговых дней в ``date_daily``).
    """
    date_daily = np.asarray(date_daily).astype(np.int64).ravel()
    contracts_all = np.asarray(contracts_all).astype(np.int64).ravel()
    data_daily = np.asarray(data_daily, dtype=float)

    seen = observed_expiry(date_daily, contracts_all, data_daily)
    seen = seen[seen["expired"]]
    alive = ~np.isnan(data_daily)

    rows = []
    for contract, rec in seen.iterrows():
        j = int(rec["столбец"])
        quoted = np.flatnonzero(alive[:, j])            # дни, когда торговался сам контракт
        if quoted.size < 3 * step + 1:
            continue                                    # контракт прожил слишком мало
        week = [int(quoted[-1 - k * step]) for k in (3, 2, 1, 0)]
        if j + m >= contracts_all.size:
            continue                                    # не хватает дальних контрактов
        # Контракты обязаны идти подряд по месяцам: столбец i + k панели срочностей
        # это контракт «на k месяцев дальше», а не «k-й по счёту из оставшихся».
        if any(
            int(contracts_all[j + k]) != _add_months(int(contract), k)
            for k in range(1, m + 1)
        ):
            continue
        if np.isnan(data_daily[np.ix_(week, range(j, j + m + 1))]).any():
            continue
        rows.append(
            (int(contract), j, int(date_daily[week[2]] // 100), *week)
        )

    out = pd.DataFrame(
        rows, columns=["контракт", "столбец", "месяц", "нед1", "нед2", "нед3", "нед4"]
    )
    if out.empty:
        raise ValueError(
            "ни одна экспирация не годится в панель: нужны погасший контракт, "
            f"{3 * step} торговых дней до него и {m} следующих контрактов рядом"
        )

    # Метка строки — месяц псевдонедели 3, а не месяц экспирации. Разница видна,
    # когда в котировках остался лишний день ПОСЛЕ экспирации (у Brent таких
    # контрактов 32 из 460): экспирация тогда числится 1-м числом следующего
    # месяца. Псевдонеделя 3 отстоит от экспирации на неделю и от такого сдвига
    # не страдает.
    #
    # Уникальной метка всё равно не будет. В январе 2016-го у Brent было ДВЕ
    # экспирации — 15-го по старому правилу ICE и 29-го по новому, — и обе строки
    # честно получают метку 201601, а их наблюдения частично приходятся на одни и
    # те же дни. Это не сбой, а сама смена правила; ноутбук про такие места
    # предупреждает. На переход к срочностям это не влияет: строки по-прежнему
    # идут по контрактам подряд.
    return out


def _consecutive_block(rows: pd.DataFrame) -> pd.DataFrame:
    """Оставить самый длинный кусок, где контракты идут подряд без пропусков."""
    j = rows["столбец"].to_numpy()
    breaks = np.flatnonzero(np.diff(j) != 1) + 1
    pieces = np.split(np.arange(len(rows)), breaks)
    longest = max(pieces, key=len)
    return rows.iloc[longest]


def available_sample_by_expiry(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m: int = 2,
    step: int = PSEUDOWEEK_STEP,
) -> tuple[int, int]:
    """Самая широкая выборка ``(m_begin, m_end)`` для календаря по экспирациям.

    Границы — метки первой и последней пригодной строки, формат ``YYYYMM``.
    """
    rows = _consecutive_block(expiry_rows(date_daily, contracts_all, data_daily, m, step))
    return int(rows["месяц"].iloc[0]), int(rows["месяц"].iloc[-1])


def daily_to_pseudoweekly_by_expiry(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m_begin: int,
    m_end: int,
    n_extra_contracts: int = 0,
    m: int = 2,
    step: int = PSEUDOWEEK_STEP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Дневные данные -> псевдонедельные по календарю, привязанному к экспирации.

    Возвращает то же самое, что и
    :func:`functions_dataread.daily_to_pseudoweekly`, — ``date_weekly (4T,)``,
    ``data_weekly (4T, N')``, ``contracts (N',)``, ``week_index (4T,)``, — так
    что дальше конвейер не различает, каким календарём собрана панель.

    Parameters
    ----------
    m_begin, m_end : границы выборки ``YYYYMM`` (включительно) по метке строки —
        месяцу псевдонедели 3.
    n_extra_contracts : сколько контрактов оставить сверх минимально нужного.
    m : сколько месяцев срочности понадобится дальше.
    step : шаг между псевдонеделями в торговых днях.
    """
    date_daily = np.asarray(date_daily).astype(np.int64).ravel()
    contracts_all = np.asarray(contracts_all).astype(np.int64).ravel()
    data_daily = np.asarray(data_daily, dtype=float)

    rows = expiry_rows(date_daily, contracts_all, data_daily, m=m, step=step)
    chosen = rows[(rows["месяц"] >= m_begin) & (rows["месяц"] <= m_end)]
    if chosen.empty:
        raise ValueError(
            f"в выборке {m_begin}..{m_end} нет ни одной пригодной экспирации; "
            f"файл даёт {int(rows['месяц'].iloc[0])}..{int(rows['месяц'].iloc[-1])}"
        )
    chosen = _consecutive_block(chosen)

    week_rows = chosen[["нед1", "нед2", "нед3", "нед4"]].to_numpy().ravel()
    date_weekly = date_daily[week_rows]
    week_index = np.tile(np.arange(1, 5), len(chosen))

    # Столбец k панели должен быть контрактом строки k: строка i берёт столбцы
    # i..i+m, поэтому набор начинается с контракта первой строки.
    first = int(chosen["столбец"].iloc[0])
    last = int(chosen["столбец"].iloc[-1]) + int(n_extra_contracts)
    keep = slice(first, min(last + 1, contracts_all.size))

    return date_weekly, data_daily[week_rows, keep], contracts_all[keep], week_index
