"""Выгрузка промежуточных результатов в Excel.

Расчёт легко превращается в чёрный ящик: на входе файл котировок, на выходе
число. Чтобы этого не было, каждый шаг ноутбука кладёт то, что у него
получилось, в папку ``workspace/`` — одна книга Excel на шаг, один лист на
таблицу. Эти файлы можно открыть и посмотреть глазами, что именно произошло.

Папка **временная**: она перезаписывается при каждом запуске, и обратно её
никто не читает. Удалите — ничего не сломается.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["save", "load", "save_figure", "clear"]

WORKSPACE = "workspace"
"""Папка по умолчанию — рядом с ноутбуками."""

_MAX_SHEET_NAME = 31          # ограничение самого формата .xlsx
_BAD_IN_SHEET_NAME = ':\\/?*[]'


def _as_frame(value: object) -> pd.DataFrame:
    """Привести таблицу к ``DataFrame``: 1-D массив становится столбцом."""
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, pd.Series):
        return value.to_frame()
    arr = np.asarray(value)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim > 2:
        raise ValueError(f"ожидалась таблица, получен {arr.ndim}-мерный массив")
    return pd.DataFrame(arr)


def _sheet_name(name: str) -> str:
    """Привести имя листа к тому, что допускает Excel."""
    clean = "".join("_" if ch in _BAD_IN_SHEET_NAME else ch for ch in name)
    return clean[:_MAX_SHEET_NAME]


def _human(n_bytes: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n_bytes < 1024 or unit == "ГБ":
            return f"{n_bytes:.0f} {unit}" if unit == "Б" else f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return ""


def clear(root: str | Path = WORKSPACE, only: str | None = None) -> None:
    """Стереть прежние результаты, чтобы не путать их с новыми.

    Parameters
    ----------
    root : папка рабочей области.
    only : стирать только те файлы, в имени которых встречается эта строка.
        Так результаты по одному товару не сносят результаты по другому:
        запустив шаг 1 сначала для WTI, а потом для Brent, вы получите в папке
        оба комплекта. ``None`` — стереть всё.
    """
    folder = Path(root)
    if not folder.exists():
        return
    for pattern in ("*.xlsx", "*.png"):
        for old in folder.glob(pattern):
            if only is not None and only not in old.stem:
                continue
            try:
                old.unlink()
            except PermissionError:
                raise PermissionError(_BUSY.format(path=old)) from None


_BUSY = (
    "файл {path} занят другой программой.\n"
    "Скорее всего он открыт в Excel — закройте его и запустите ячейку заново."
)
"""Windows не даёт перезаписать открытый файл, а его штатное сообщение
(``WinError 32``) ничего не говорит о том, что нужно сделать."""


def save(
    name: str,
    sheets: dict[str, object],
    root: str | Path = WORKSPACE,
    verbose: bool = True,
) -> None:
    """Записать таблицы шага в книгу ``root/name.xlsx`` — по листу на таблицу.

    Ничего не возвращает: в ноутбуке от записи нужна одна строка «Записано»,
    а не таблица с описью, которая только отвлекает от результата шага.

    Parameters
    ----------
    name : имя книги без расширения, например ``"futures_curves"``.
    sheets : ``{имя листа: таблица}``. Таблица — ``DataFrame`` (индекс и
        заголовки сохраняются), ``Series`` или массив numpy.
    root : папка рабочей области.
    verbose : напечатать путь к файлу.

    Examples
    --------
    >>> import numpy as np, tempfile
    >>> from pathlib import Path
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     save("шаг", {"числа": np.zeros((3, 2))}, root=tmp, verbose=False)
    ...     (Path(tmp) / "шаг.xlsx").exists()
    True
    """
    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.xlsx"

    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet, value in sheets.items():
                frame = _as_frame(value)
                # Индекс пишем, только если он что-то значит. Обычная нумерация
                # строк 0, 1, 2, ... — это лишний столбец без заголовка, который
                # в Excel только мешает.
                keep_index = isinstance(value, (pd.DataFrame, pd.Series)) and not (
                    isinstance(frame.index, pd.RangeIndex) and frame.index.name is None
                )
                frame.to_excel(writer, sheet_name=_sheet_name(sheet), index=keep_index)
    except PermissionError:
        raise PermissionError(_BUSY.format(path=path)) from None

    if verbose:
        print(f"Записано: {path}   ({_human(path.stat().st_size)})")


def save_figure(
    fig, name: str, root: str | Path = WORKSPACE, dpi: int = 140, verbose: bool = True
) -> None:
    """Сохранить рисунок в ``root/name.png`` — рядом с таблицами шага.

    Ноутбук показывает график сам, но в ``workspace/`` он нужен отдельным файлом:
    картинку можно открыть, отправить, вставить в текст, не запуская код.
    """
    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    except PermissionError:
        raise PermissionError(_BUSY.format(path=path)) from None

    if verbose:
        print(f"Записано: {path}   ({_human(path.stat().st_size)})")


def load(name: str, root: str | Path = WORKSPACE) -> dict[str, pd.DataFrame]:
    """Прочитать книгу ``root/name.xlsx`` обратно — по таблице на лист.

    Обратная сторона :func:`save`. Нужна для передачи результата между шагами:
    ноутбук ``02_estimation`` берёт панель ровно из того файла, который записал
    ``01_data_read``, и ничего не пересчитывает заново.

    Raises
    ------
    FileNotFoundError
        со списком того, что в папке есть, — обычно ошибка в имени файла или
        шаг 1 просто ещё не запускали.
    """
    folder = Path(root)
    path = folder / f"{name}.xlsx"
    if not path.exists():
        available = (
            sorted(p.stem for p in folder.glob("*.xlsx")) if folder.is_dir() else []
        )
        hint = (
            f"В папке есть: {', '.join(available)}"
            if available
            else "Папка пуста — сначала запустите 01_data_read.ipynb."
        )
        raise FileNotFoundError(f"нет файла {path}. {hint}")
    return pd.read_excel(path, sheet_name=None)
