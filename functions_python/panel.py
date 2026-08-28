"""Чтение файла с котировками и сборка панели лог-цен.

Это верхний уровень подготовки данных — шаг 1 проекта. Сами преобразования
лежат в :mod:`functions_dataread` (перевод одноимённых функций MATLAB), а здесь
они складываются в один конвейер::

    файл-«лесенка»
      -> daily_to_pseudoweekly   выбрать 4 псевдонедели каждого месяца
      -> contracts_to_maturity   переложить контракты в срочности
      -> log                     модель работает с логарифмами цен
      -> WeeklyPanel             y[j] для j = 1..4, каждая (T, m+1)

Никаких настроек здесь нет: файл читается целиком, панель строится на всей
выборке, которую он вытягивает. Границы выборки и структурные сдвиги — вопрос
уже не данных, а оценки модели, и задаются на шаге 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from functions_dataread.convert_contr2matu import contracts_to_maturity
from functions_dataread.daily_to_pseudoweekly_expiry import daily_to_pseudoweekly
from functions_dataread.month_add import month_add
from functions_python.expiry import (
    BY_EXPIRY,
    PAPER,
    available_sample_by_expiry,
    daily_to_pseudoweekly_by_expiry,
    product_of,
    resolve_calendar,
)

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "SUPPORTED_SUFFIXES",
    "N_MATURITY_MONTHS",
    "WeeklyPanel",
    "data_file",
    "load_daily_panel",
    "to_pseudoweekly",
    "label_week_of",
    "choose_calendar",
    "available_sample",
    "build_panel_from_daily",
    "panel_from_table",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
"""Корень проекта — папка, где лежат ноутбуки.

Вычисляется от этого файла, поэтому не зависит от того, откуда запущен код."""

DATA_DIR = "data"
"""Папка с исходными файлами котировок."""

SUPPORTED_SUFFIXES = (".xlsx", ".xlsm", ".csv")
"""Форматы, которые умеет читать :func:`load_daily_panel`.

Порядок важен: по голому имени файл ищется именно в этом порядке."""

N_MATURITY_MONTHS = 2
"""Сколько месяцев срочности берём: ``0, 1, 2`` — три ближайших контракта.

Так в статье. Модель на этом не завязана, но все таблицы и число моментов
рассчитаны именно на три контракта."""


@dataclass
class WeeklyPanel:
    """Панель лог-цен, выровненная по СРОЧНОСТИ, по неделям месяца.

    Attributes
    ----------
    y : список из 4 таблиц ``(T, m + 1)``. ``y[j-1][i, k]`` — логарифм цены
        контракта, до экспирации которого ``k`` месяцев, в псевдонеделю ``j``
        месяца ``i``.
    dates : список из 4 массивов ``(T,)`` с датами формата ``YYYYMMDD``.
    months : ``(T,)`` метка месяца каждой строки в формате ``YYYYMM``.
    """

    y: list[np.ndarray]
    dates: list[np.ndarray]
    months: np.ndarray

    @property
    def n_months(self) -> int:
        """Число месяцев ``T`` в панели."""
        return self.y[0].shape[0]

    def chronological_dates(self) -> np.ndarray:
        """``(4T,)`` даты в хронологическом порядке (месяц 1 нед. 1-4, месяц 2 ...)."""
        T = self.n_months
        out = np.zeros(4 * T, dtype=np.int64)
        for i in range(T):
            for j in range(4):
                out[i * 4 + j] = self.dates[j][i]
        return out

    def slice_months(self, start: int, stop: int) -> "WeeklyPanel":
        """Подвыборка по индексам строк ``[start, stop)`` (0-based, полуинтервал)."""
        return WeeklyPanel(
            y=[a[start:stop, :].copy() for a in self.y],
            dates=[d[start:stop].copy() for d in self.dates],
            months=self.months[start:stop].copy(),
        )


# ---------------------------------------------------------------------------
# Чтение файла
# ---------------------------------------------------------------------------

def data_file(name: str, folder: str | Path = DATA_DIR) -> Path:
    """Найти файл с котировками по имени.

    Имя пишут без расширения (``"ladder_CLZ27"``) — файл ищется в папке
    ``data/`` среди :data:`SUPPORTED_SUFFIXES`. Путь или имя с расширением
    берутся как есть.

    Raises
    ------
    ValueError
        если файла нет — со списком того, что лежит в папке.
    """
    p = Path(name)
    if p.suffix.lower() in SUPPORTED_SUFFIXES or p.parent != Path("."):
        path = p if p.is_absolute() else (PROJECT_ROOT / p)
        if not path.exists():
            raise ValueError(f"файла с данными нет: {path}")
        return path.resolve()

    folder_path = Path(folder)
    if not folder_path.is_absolute():
        folder_path = PROJECT_ROOT / folder_path
    for suffix in SUPPORTED_SUFFIXES:
        candidate = folder_path / f"{name}{suffix}"
        if candidate.exists():
            return candidate.resolve()

    available = (
        sorted(
            f.stem for f in folder_path.glob("*")
            if f.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if folder_path.is_dir()
        else []
    )
    raise ValueError(
        f"в папке {folder_path} нет файла {name!r} "
        f"с расширением из {', '.join(SUPPORTED_SUFFIXES)}.\n"
        + (f"Есть: {', '.join(available)}" if available else "Папка пуста.")
    )


def load_daily_panel(
    path: str | Path, sheet: str | int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Прочитать дневные цены закрытия из ``.xlsx``, ``.xlsm`` или ``.csv``.

    Раскладка «лесенкой» одна для всех форматов: строка 0 — месяцы экспирации
    контрактов (``YYYYMM``), столбец 0 — даты (``YYYYMMDD``), ячейка [0, 0] не
    используется, пустые значения означают «контракт не торгуется».

    Parameters
    ----------
    path : путь к файлу; обычно результат :func:`data_file`.
    sheet : лист книги Excel — номер (0 — первый) или имя.

    Returns
    -------
    ``date_daily (T_d,)``, ``contracts (N,)``, ``data (T_d, N)``.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"неизвестный формат {suffix!r}: поддерживаются "
            f"{', '.join(SUPPORTED_SUFFIXES)}"
        )

    import pandas as pd

    if suffix == ".csv":
        raw = pd.read_csv(path, header=0)
    else:
        raw = pd.read_excel(path, sheet_name=sheet, header=0)

    contracts = np.asarray(raw.columns[1:], dtype=np.int64)
    dates = raw.iloc[:, 0].to_numpy(dtype=np.int64)
    data = raw.iloc[:, 1:].to_numpy(dtype=float)
    return dates, contracts, data


# ---------------------------------------------------------------------------
# Какой календарь
# ---------------------------------------------------------------------------

def to_pseudoweekly(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m_begin: int,
    m_end: int,
    n_extra_contracts: int = 0,
    calendar: str = PAPER,
):
    """Дневные данные -> псевдонедельные тем календарём, который выбран.

    Тонкая обёртка: ``"paper"`` зовёт
    :func:`functions_dataread.daily_to_pseudoweekly` (перевод оригинала),
    ``"expiry"`` — :func:`~functions_python.expiry.daily_to_pseudoweekly_by_expiry`.
    Возвращают обе одно и то же: ``date_weekly``, ``data_weekly``,
    ``contracts``, ``week_index``.
    """
    if calendar == PAPER:
        return daily_to_pseudoweekly(
            date_daily, contracts_all, data_daily, m_begin, m_end,
            n_extra_contracts=n_extra_contracts,
        )
    if calendar == BY_EXPIRY:
        return daily_to_pseudoweekly_by_expiry(
            date_daily, contracts_all, data_daily, m_begin, m_end,
            n_extra_contracts=n_extra_contracts,
        )
    raise ValueError(f"неизвестный календарь {calendar!r}: ожидается "
                     f"{PAPER!r} или {BY_EXPIRY!r}")


def label_week_of(calendar: str) -> int:
    """Какая псевдонеделя даёт метку месяца строки: ``1`` (0-based) или ``2``.

    В календаре статьи это неделя 2 — 5-й торговый день, он всегда внутри своего
    календарного месяца, тогда как неделя 1 это уже предыдущий месяц. В
    календаре по экспирации — неделя 3: сам день экспирации иногда числится
    1-м числом следующего месяца, если в котировках остался лишний день.
    """
    return 1 if calendar == PAPER else 2


def choose_calendar(name: str | Path, calendar: str = "auto") -> str:
    """Разобрать ручку ``CALENDAR`` и рассказать, что выбрано и почему.

    Календарь статьи (:data:`~functions_python.expiry.PAPER`) подогнан под WTI:
    её экспирация приходится примерно на 14-й торговый день, и четыре
    наблюдения — последний день предыдущего месяца, 5-й день, 10-й день,
    экспирация — ложатся почти по одному в неделю. У других товаров правило
    другое, поэтому им достаётся календарь, привязанный к экспирации
    (:data:`~functions_python.expiry.BY_EXPIRY`), — см. :mod:`functions_python.expiry`.

    Parameters
    ----------
    name : имя или путь файла с котировками — по нему угадывается товар.
    calendar : ``"auto"``, ``"paper"`` или ``"expiry"``.
    """
    product = product_of(name)
    chosen = resolve_calendar(calendar, product)
    known = product if product is not None else "не распознан"
    how = "выбран автоматически" if calendar == "auto" else "задан вручную"
    print(f"товар: {known}   календарь: {chosen} ({how})")
    return chosen


# ---------------------------------------------------------------------------
# Какие месяцы файл вообще может дать
# ---------------------------------------------------------------------------

def available_sample(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m: int = N_MATURITY_MONTHS,
    calendar: str = PAPER,
) -> tuple[int, int]:
    """Самая широкая выборка ``(m_begin, m_end)``, которую вытягивает файл.

    При ``calendar = "expiry"`` работа передаётся
    :func:`~functions_python.expiry.available_sample_by_expiry`: там строка
    панели — не календарный месяц, а экспирация, и условия свои.

    Ниже — про календарь статьи. Не всякий месяц из файла годится в панель.
    Месяц подходит, только если

    * началу есть торговый день ДО него — псевдонеделя 1 берётся из предыдущего
      месяца;
    * в месяце не меньше 10 торговых дней — псевдонедели 2 и 3 это 5-й и 10-й дни;
    * концу видна состоявшаяся экспирация — ближний контракт перестал
      котироваться ДО конца месяца, иначе псевдонеделя 4 не определена;
    * есть контракты, которых требует строка месяца ``M``: ``M+1`` в начале и
      ``M + 1 + m`` в конце.

    Returns
    -------
    ``(m_begin, m_end)`` в формате ``YYYYMM``, включительно.
    """
    if calendar == BY_EXPIRY:
        return available_sample_by_expiry(date_daily, contracts_all, data_daily, m=m)

    date_daily = np.asarray(date_daily).astype(np.int64).ravel()
    contracts_all = np.asarray(contracts_all).astype(np.int64).ravel()
    data_daily = np.asarray(data_daily, dtype=float)

    ym = date_daily // 100
    months = np.unique(ym)
    have_contract = set(int(c) for c in contracts_all)

    # Первый месяц файла отпадает всегда: неделе 1 нужен день предыдущего месяца.
    m_begin = None
    for month in months[1:]:
        month = int(month)
        if int((ym == month).sum()) >= 10 and month_add(month, 1) in have_contract:
            m_begin = month
            break
    if m_begin is None:
        raise ValueError(
            "в файле нет ни одного пригодного месяца: нужны месяц с 10 торговыми "
            "днями, торговый день перед ним и контракт, экспирирующийся месяцем позже"
        )

    m_end = None
    for month in months[::-1]:
        month = int(month)
        if month < m_begin:
            break
        if int((ym == month).sum()) < 10:
            continue
        if month_add(month, 1 + m) not in have_contract:
            continue
        if _expiry_seen(date_daily, data_daily, month):
            m_end = month
            break
    if m_end is None:
        raise ValueError(
            f"после {m_begin} нет ни одного ПОЛНОГО месяца: нужны 10 торговых дней, "
            f"состоявшаяся экспирация ближнего контракта и контракты по "
            f"{month_add(m_begin, 1 + m)} включительно"
        )

    return m_begin, m_end


_EXPIRY_EARLIEST_DAY = 15
"""Раньше какого числа экспирация ближнего контракта заведомо не бывает.

Контракты NYMEX экспирируются за три торговых дня до 25-го числа, то есть между
17-м и 22-м. Число нужно только для последнего месяца файла — см. :func:`_expiry_seen`."""


def _expiry_seen(date_daily: np.ndarray, data_daily: np.ndarray, month: int) -> bool:
    """Успел ли ближний контракт экспирировать ВНУТРИ месяца ``month``.

    Обычный признак экспирации — контракт замолчал, а торги в месяце
    продолжились. Он не работает ровно в одном случае: файл заканчивается днём
    экспирации. Отличить «контракт экспирировал» от «данные просто оборвались»
    тут нечем, кроме календаря: до 15-го числа экспирации не бывает.
    """
    ym = date_daily // 100
    rows = np.flatnonzero(ym == month)
    block = data_daily[rows, :]
    alive = ~np.isnan(block[0, :])
    if not alive.any():
        return False

    nearest = block[:, alive][:, 0]
    quoted = np.flatnonzero(~np.isnan(nearest))
    if quoted.size == 0:
        return False

    last = int(quoted[-1])
    if last < rows.size - 1:                    # замолчал, а месяц продолжился
        return True
    if int(rows[-1]) < date_daily.size - 1:     # месяц кончился, а файл — нет
        return False
    return int(date_daily[rows[last]]) % 100 >= _EXPIRY_EARLIEST_DAY


# ---------------------------------------------------------------------------
# Сборка панели
# ---------------------------------------------------------------------------

def build_panel_from_daily(
    date_daily: np.ndarray,
    contracts_all: np.ndarray,
    data_daily: np.ndarray,
    m_begin: int | None = None,
    m_end: int | None = None,
    m: int = N_MATURITY_MONTHS,
    calendar: str = PAPER,
) -> WeeklyPanel:
    """Полный конвейер подготовки данных: «лесенка» -> :class:`WeeklyPanel`.

    Делает разом шаги 2-4 ноутбука ``01_data_read``: псевдонедели, срочности,
    логарифмы.

    Parameters
    ----------
    m_begin, m_end : границы выборки ``YYYYMM``, включительно. ``None`` (по
        умолчанию) — вся выборка, которую вытягивает файл (:func:`available_sample`).
    m : сколько месяцев срочности оставить: ``0, 1, ..., m``.
    calendar : ``"paper"`` — четыре псевдонедели внутри календарного месяца, как
        в статье; ``"expiry"`` — отсчёт назад от дня экспирации. Что выбрать для
        своего файла, подскажет :func:`choose_calendar`.
    """
    if calendar not in (PAPER, BY_EXPIRY):
        raise ValueError(f"неизвестный календарь {calendar!r}: ожидается "
                         f"{PAPER!r} или {BY_EXPIRY!r}")

    if m_begin is None or m_end is None:
        auto_begin, auto_end = available_sample(
            date_daily, contracts_all, data_daily, m=m, calendar=calendar
        )
        m_begin = auto_begin if m_begin is None else m_begin
        m_end = auto_end if m_end is None else m_end

    label_week = label_week_of(calendar)
    date_weekly, data_weekly, _contracts, week_index = to_pseudoweekly(
        date_daily, contracts_all, data_daily, m_begin, m_end,
        # строке месяца M нужны контракты по M+1+m, поэтому просим m «запасных»
        n_extra_contracts=m,
        calendar=calendar,
    )

    levels = [contracts_to_maturity(data_weekly, week_index, j, m) for j in (1, 2, 3, 4)]

    # Строк получается меньше запрошенного, если в файле не хватает контрактов
    # на конце. Молчаливое укорачивание панели — ровно то, из-за чего потом
    # гадают, почему выборка кончилась не там, где задано.
    n_target = date_weekly.size // 4
    if levels[0].shape[0] < n_target:
        # неделя 2 в календаре статьи, неделя 3 в календаре по экспирации —
        # та же псевдонеделя, по которой считается метка месяца
        last_month = int(date_weekly[-4 + label_week] // 100)
        raise ValueError(
            f"панель короче запрошенной: {levels[0].shape[0]} мес. вместо {n_target}. "
            f"Последней строке ({last_month}) нужны ещё {m} контрактов подряд, "
            "а в файле их нет. Сдвиньте конец выборки назад."
        )

    # Модель работает с ЛОГАРИФМАМИ цен, поэтому неположительная котировка
    # (20 апреля 2020 года ближний контракт WTI закрылся на -37.63) превратилась
    # бы в тихий NaN, который разошёлся бы по всем оценкам. Лучше упасть сразу.
    for j, lv in enumerate(levels, start=1):
        bad = ~(lv > 0)
        if bad.any():
            r, k = (int(v[0]) for v in np.where(bad))
            raise ValueError(
                f"неположительная или отсутствующая цена в псевдонеделе {j}: строка {r}, "
                f"срочность {k} мес., значение {lv[r, k]!r}. Логарифм не определён — "
                "сузьте выборку или почините исходные данные."
            )

    y = [np.log(lv) for lv in levels]
    T = y[0].shape[0]
    dates = [date_weekly[j - 1 :: 4][:T].copy() for j in (1, 2, 3, 4)]

    months = (dates[label_week] // 100).astype(np.int64)

    return WeeklyPanel(y=y, dates=dates, months=months)


def panel_from_table(
    table,
    m_begin: int | None = None,
    m_end: int | None = None,
) -> WeeklyPanel:
    """Собрать :class:`WeeklyPanel` из таблицы, которую записал шаг 1.

    Ноутбук ``01_data_read`` кладёт готовую панель в ``workspace/`` листом
    «все наблюдения»: строка — одно наблюдение, столбцы ``псевдонеделя``,
    ``день``, ``месяц`` и по столбцу на каждую срочность. Здесь эта таблица
    разворачивается обратно в четыре матрицы «месяцы x срочности», с которыми
    работает оценка.

    Порядок строк — хронологический (месяц 1 псевдонедели 1-4, месяц 2
    псевдонедели 1-4, ...), поэтому месяц восстанавливается по позиции строки,
    а не по метке. Это важно: у Brent в январе 2016 две строки честно носят одну
    и ту же метку месяца, потому что биржа поменяла правило экспирации.

    Parameters
    ----------
    table : лист «все наблюдения» как ``DataFrame``.
    m_begin, m_end : границы выборки ``YYYYMM`` включительно; ``None`` — не
        ограничивать.

    Raises
    ------
    ValueError
        если строк не кратно четырём (таблица испорчена) или выборка пуста.
    """
    import pandas as pd

    need = {"псевдонеделя", "день", "месяц"}
    missing = need - set(table.columns)
    if missing:
        raise ValueError(
            f"в таблице нет столбцов {', '.join(sorted(missing))}; "
            f"есть: {', '.join(map(str, table.columns))}"
        )
    if len(table) % 4:
        raise ValueError(
            f"строк {len(table)}, а должно быть кратно четырём: "
            "на каждый месяц ровно четыре псевдонедели"
        )

    maturities = [c for c in table.columns if str(c).endswith("мес.")]
    if not maturities:
        raise ValueError("в таблице нет столбцов со срочностями вида '0 мес.'")

    months = table["месяц"].to_numpy(dtype=np.int64)[::4]
    keep = np.ones(months.size, dtype=bool)
    if m_begin is not None:
        keep &= months >= int(m_begin)
    if m_end is not None:
        keep &= months <= int(m_end)
    if not keep.any():
        raise ValueError(
            f"в выборке {m_begin}..{m_end} нет ни одного месяца; "
            f"файл покрывает {int(months[0])}..{int(months[-1])}"
        )

    values = table[maturities].to_numpy(dtype=float).reshape(-1, 4, len(maturities))
    days = table["день"].to_numpy(dtype=np.int64).reshape(-1, 4)

    return WeeklyPanel(
        y=[values[keep, j, :].copy() for j in range(4)],
        dates=[days[keep, j].copy() for j in range(4)],
        months=months[keep].copy(),
    )
