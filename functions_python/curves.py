"""Фьючерсные кривые: таблица «спот + срочности» и «волосатый» график.

**Фьючерсная кривая** — это цены всех контрактов, наблюдаемые в ОДИН день, но
относящиеся к разным датам поставки. В каждый торговый день рынок показывает не
одно число, а целую кривую: столько-то за нефть через месяц, столько-то через
полгода, столько-то через два года.

Кривую естественно читать как прогноз: цена контракта с поставкой через год —
это то, во что рынок сегодня оценивает нефть через год. Отсюда и **«волосатый»
график**: чёрная линия — как цена шла на самом деле, а из неё торчат «волосы» —
что рынок ожидал в тот момент. Расхождение между волосом и чёрной линией — это и
есть ошибка ожиданий, из-за которой возникает вопрос о премии за риск.

Где волос лежит на оси времени. Контракт гасится в свой день экспирации, и
именно туда ставится соответствующая точка волоса: цена контракта с поставкой в
месяце ``C`` — это ожидание рынка на день, когда этот контракт экспирируется.
Первая точка волоса — сам спот в день наблюдения, поэтому волос растёт прямо из
чёрной линии.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from functions_python.expiry import observed_expiry, rule_expiry

__all__ = [
    "N_CURVE_MONTHS",
    "add_months",
    "load_spot",
    "expiry_by_contract",
    "curve_table",
    "plot_hairs",
]

N_CURVE_MONTHS = 24
"""Сколько месяцев кривой сохранять: срочности ``0..24``, то есть 25 контрактов.

Дальше двух лет контракты торгуются редко, и цены по ним ненадёжны."""


def add_months(ym: int, k: int) -> int:
    """Прибавить ``k`` месяцев к дате формата ``YYYYMM``.

    В отличие от :func:`functions_dataread.month_add` (перевод оригинала, где
    ``|k| <= 12``), здесь шаг любой — кривая уходит на два года вперёд.

    Examples
    --------
    >>> add_months(199011, 3)
    199102
    """
    year, month = divmod(int(ym), 100)
    total = year * 12 + (month - 1) + int(k)
    return (total // 12) * 100 + (total % 12) + 1


def load_spot(path: str | Path) -> pd.Series:
    """Прочитать спот-цену из ``.csv`` вида ``CLY00.csv``.

    Ожидаются столбцы ``date`` (``ГГГГ-ММ-ДД``) и ``close``. Возвращается ряд
    цен, индексированный датой в формате ``YYYYMMDD`` — том же, в котором даты
    приходят из «лесенки», поэтому ряды сопоставляются напрямую.
    """
    raw = pd.read_csv(path)
    missing = {"date", "close"} - set(raw.columns)
    if missing:
        raise ValueError(
            f"в {Path(path).name} нет столбцов {', '.join(sorted(missing))}; "
            f"есть: {', '.join(raw.columns)}"
        )
    dates = pd.to_datetime(raw["date"]).dt.strftime("%Y%m%d").astype(np.int64)
    return pd.Series(raw["close"].to_numpy(dtype=float), index=dates, name="спот")


def expiry_by_contract(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    product: str | None = None,
) -> pd.Series:
    """Дата экспирации каждого контракта: ``{месяц поставки: день YYYYMMDD}``.

    Берётся из самих данных: день экспирации — последний, когда контракт ещё
    котировался (:func:`~functions_python.expiry.observed_expiry`). Календарь
    для этого не нужен, поэтому способ работает для любого товара.

    Исключение — контракты, которые торгуются прямо сейчас: их котировки
    доходят до конца файла, и последний день там означает «данные кончились», а
    не «контракт погас». Для них дата считается по биржевому правилу товара
    (:func:`~functions_python.expiry.rule_expiry`) — иначе волос, смотрящий в
    будущее, некуда положить. Если товар не распознан, такие контракты просто
    выпадают: последний волос станет короче, но врать о датах не будет.

    Parameters
    ----------
    product : товар из :data:`~functions_python.expiry.PRODUCTS` (``"WTI"``,
        ``"Brent"``); ``None`` — правило неизвестно.
    """
    seen = observed_expiry(date_daily, contracts_all, data_daily)

    expiry: dict[int, int] = {}
    for contract, rec in seen.iterrows():
        if rec["expired"]:
            expiry[int(contract)] = int(rec["день"])
            continue
        forecast = rule_expiry(int(contract), product)
        if forecast is not None:
            expiry[int(contract)] = forecast

    return pd.Series(expiry, name="экспирация")


def curve_table(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    spot: pd.Series | None = None,
    n_maturity: int = N_CURVE_MONTHS,
) -> pd.DataFrame:
    """Собрать фьючерсные кривые на КАЖДЫЙ торговый день.

    Строка — один день, столбец ``k мес.`` — цена контракта, до экспирации
    которого ``k`` месяцев. «Ближний» контракт определяется по самим данным: это
    первый контракт, который в этот день ещё котируется. Поэтому в день
    экспирации кривая автоматически сдвигается на следующий контракт — никакого
    календаря для этого не нужно.

    Parameters
    ----------
    date_daily, contracts_all, data_daily : дневная «лесенка», как её отдаёт
        :func:`~functions_python.panel.load_daily_panel`.
    spot : ряд спот-цен из :func:`load_spot`. ``None`` — столбца не будет.
    n_maturity : до какой срочности брать контракты, включительно.

    Returns
    -------
    Таблица со столбцами ``день``, ``ближний контракт``, ``спот`` и ``0 мес.``..``{n_maturity} мес.``. Пусто там, где контракт в этот
    день не торговался, — в хвосте выборки это обычное дело.
    """
    date_daily = np.asarray(date_daily).astype(np.int64).ravel()
    contracts_all = np.asarray(contracts_all).astype(np.int64).ravel()
    data_daily = np.asarray(data_daily, dtype=float)

    n_days = date_daily.size
    prices = np.full((n_days, n_maturity + 1), np.nan)
    nearest = np.zeros(n_days, dtype=np.int64)

    alive = ~np.isnan(data_daily)
    position = {int(c): j for j, c in enumerate(contracts_all)}
    for t in range(n_days):
        live = np.flatnonzero(alive[t])
        if live.size == 0:
            continue
        nearest[t] = contracts_all[live[0]]
        # Столбец «k мес.» — это контракт с поставкой ровно через k месяцев после
        # ближнего, а НЕ k-й по счёту из живых. Разница существенная: дальние
        # контракты торгуются не каждый месяц (у WTI — квартальные и декабрьские),
        # и счёт «по порядку» приписал бы декабрьской цене срок в полгода.
        for k in range(n_maturity + 1):
            column = position.get(add_months(int(nearest[t]), k))
            if column is not None and alive[t, column]:
                prices[t, k] = data_daily[t, column]

    table = pd.DataFrame({"день": date_daily})
    # Целочисленный тип с пропусками (``Int64``, а не ``float``): месяц контракта —
    # это метка вроде 202603, и печатать её как 202603.00 незачем.
    table["ближний контракт"] = pd.Series(nearest, dtype="Int64").where(nearest > 0, pd.NA)
    if spot is not None:
        table["спот"] = table["день"].map(spot)
    for k in range(n_maturity + 1):
        table[f"{k} мес."] = prices[:, k]

    return table


# ---------------------------------------------------------------------------
# «Волосатый» график
# ---------------------------------------------------------------------------

def _as_time(days) -> pd.Series:
    """Даты ``YYYYMMDD`` -> ось времени matplotlib."""
    return pd.to_datetime(pd.Series(np.asarray(days)).astype(str), format="%Y%m%d")


def _hair(row: pd.Series, expiry: pd.Series, length: int) -> tuple[list, list]:
    """Точки одного волоса: спот в день наблюдения, дальше цены по экспирациям."""
    days = [int(row["день"])]
    prices = [float(row["спот"])]

    nearest = row["ближний контракт"]
    if pd.isna(nearest):
        return days, prices

    for k in range(length + 1):
        price = row.get(f"{k} мес.")
        day = expiry.get(add_months(int(nearest), k))
        if price is None or pd.isna(price) or day is None or pd.isna(day):
            continue
        days.append(int(day))
        prices.append(float(price))
    return days, prices


def plot_hairs(
    table: pd.DataFrame,
    expiry: pd.Series,
    name: str = "",
    length: int = 12,
    year_from: int | None = None,
    year_to: int | None = None,
    ax=None,
):
    """Нарисовать спот и фьючерсные кривые поверх него.

    Каждый волос — одна кривая: начинается на чёрной линии в день наблюдения и
    тянется вправо, ставя цену каждого контракта на его день экспирации. Волосы
    выпускаются из ПЕРВОГО торгового дня каждого месяца — примерно один волос в
    месяц, иначе картинка превращается в кашу.

    Последний волос выходит из **последнего доступного спота** — какой бы день
    это ни был — и рисуется жирным с подписью даты. Это «сегодняшний» взгляд
    рынка: единственный волос, про который ещё неизвестно, сбудется он или нет.

    Parameters
    ----------
    table : результат :func:`curve_table`.
    expiry : даты экспирации из :func:`expiry_by_contract`.
    name : название товара — попадёт в заголовок.
    length : длина волоса в месяцах.
    year_from, year_to : границы по годам; ``None`` — без ограничения. Обрезается
        только начало волос — правый край всегда показывает волос целиком.
    ax : на чём рисовать; ``None`` — создать новый график.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    shown = table
    if year_from is not None:
        shown = shown[shown["день"] // 10000 >= year_from]
    if year_to is not None:
        shown = shown[shown["день"] // 10000 <= year_to]
    shown = shown[shown["спот"].notna()]
    if shown.empty:
        raise ValueError(f"в диапазоне {year_from}..{year_to} нет дней со спотом")

    if ax is None:
        _, ax = plt.subplots(figsize=(13, 6.5))

    hair_color = "#5b8ff9"
    # Последний волос — того же цвета, что остальные, но жирный и без прозрачности:
    # он не другая величина, а такая же кривая, просто ещё не проверенная временем.
    accent = hair_color

    # Волосы: из первого торгового дня каждого месяца, плюс самый последний день.
    first_days = shown.groupby(shown["день"] // 100)["день"].min()
    hairs = shown[shown["день"].isin(first_days)]
    last = shown.iloc[-1]
    hair_line = None
    for _, row in hairs.iterrows():
        if int(row["день"]) == int(last["день"]):
            continue
        days, prices = _hair(row, expiry, length)
        if len(days) < 2:
            continue
        line, = ax.plot(_as_time(days), prices, color=hair_color, alpha=0.35,
                        linewidth=1.1, solid_capstyle="round", zorder=2)
        hair_line = hair_line or line

    # Спот — что было на самом деле.
    spot_line, = ax.plot(_as_time(shown["день"]), shown["спот"], color="#111111",
                         linewidth=1.6, zorder=4)

    # Последний волос — то, чего рынок ждёт прямо сейчас. В легенде его нет:
    # дата стоит прямо на нём, подписью с выноской.
    days, prices = _hair(last, expiry, length)
    day = int(last["день"])
    stamp = f"{day % 100:02d}.{day // 100 % 100:02d}.{day // 10000}"
    ax.plot(_as_time(days), prices, color=accent, linewidth=2.8,
            solid_capstyle="round", zorder=5)
    ax.plot(_as_time([day]), [float(last["спот"])], "o", color="#111111",
            markersize=6, zorder=6)
    ax.annotate(
        stamp, xy=(_as_time([day])[0], float(last["спот"])),
        xytext=(14, 16), textcoords="offset points", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#111111", linewidth=0.9),
        arrowprops=dict(arrowstyle="-", color="#111111", linewidth=0.9,
                        shrinkA=2, shrinkB=4),
        zorder=7,
    )

    ax.set_title(name, fontsize=13, pad=14)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(color="#d9d9d9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(length=0, labelsize=10)

    # Порядок легенды задаём вручную: спот — главное, волосы — фон.
    handles = [spot_line] + ([hair_line] if hair_line is not None else [])
    labels = ["спот"] + (["фьючерсные кривые"] if hair_line is not None else [])
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=2, frameon=False, fontsize=10)

    # Слева поля нет: график начинается с 1 января первого года, чтобы подпись
    # года осталась на оси, а пустоты перед первой точкой не было.
    first_day = _as_time(shown["день"]).iloc[0]
    ax.set_xlim(left=pd.Timestamp(year=year_from, month=1, day=1)
                if year_from is not None else first_day)
    ax.set_xlabel("")
    return ax
