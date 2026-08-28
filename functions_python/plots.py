"""Графики шага 2: факторы и премия за риск.

Рисование вынесено сюда, чтобы в ноутбуке остались только настройки — что именно
рисовать, — а не полтора экрана вызовов matplotlib. Так же устроен «волосатый»
график шага 1 в :mod:`functions_python.curves`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["plot_factors", "plot_risk_premium"]


def _time(days) -> pd.Series:
    """Даты ``YYYYMMDD`` -> ось времени matplotlib."""
    return pd.to_datetime(pd.Series(np.asarray(days)).astype(str), format="%Y%m%d")


def _mark_breaks(ax, breaks) -> None:
    """Вертикальный пунктир на датах структурных сдвигов."""
    for b in breaks or []:
        ax.axvline(
            pd.Timestamp(f"{int(b) // 100}-{int(b) % 100:02d}-01"),
            color="0.5", linestyle="--", linewidth=0.9,
        )


def _tidy(ax, breaks) -> None:
    ax.grid(alpha=0.25, linewidth=0.5)
    _mark_breaks(ax, breaks)


def plot_factors(factors: pd.DataFrame, name: str = "", breaks=None):
    """Уровень (в долларах) и наклон — два фактора модели.

    Parameters
    ----------
    factors : таблица из :func:`~functions_python.estimation.factors_table`.
    name : название товара для заголовка.
    breaks : даты структурных сдвигов, ``YYYYMM``.
    """
    import matplotlib.pyplot as plt

    t = _time(factors["день"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    axes[0].plot(t, np.exp(factors["уровень"]), linewidth=1.0)
    axes[0].set_title("Уровень: средняя цена 2-го и 3-го контрактов, $/барр.")

    axes[1].plot(t, factors["наклон"], linewidth=1.0, color="tab:orange")
    axes[1].axhline(0, color="0.6", linewidth=0.8)
    axes[1].set_title("Наклон: лог-цена дальнего контракта минус ближнего")

    for ax in axes:
        _tidy(ax, breaks)
    fig.suptitle(name, y=1.01)
    fig.tight_layout()
    return fig


def plot_risk_premium(
    premium: pd.DataFrame, maturities, name: str = "", breaks=None, clip: float = 0.005
):
    """Премия за риск для нескольких срочностей.

    Parameters
    ----------
    premium : таблица из :func:`~functions_python.estimation.premium_table`.
    maturities : какие срочности рисовать, в неделях.
    clip : какой хвост обрезать при выборе шкалы. Если месяцы-выбросы исключены
        из оценки (``OUTLIERS``), премия в них может улететь очень далеко —
        модель под них больше не подстраивается. ``0`` — не обрезать.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for k, n in enumerate(maturities):
        first = True
        for _, part in premium.groupby("подвыборка", sort=False):
            ax.plot(_time(part["день"]), part[f"{n} нед."], linewidth=1.0,
                    color=f"C{k}", label=f"{n} нед." if first else None)
            first = False

    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_title(f"Премия за риск в контракте, {name}" if name else "Премия за риск")
    ax.legend(frameon=False)
    _tidy(ax, breaks)
    if clip:
        shown = premium[[f"{n} нед." for n in maturities]].to_numpy().ravel()
        lo, hi = np.quantile(shown, [clip, 1 - clip])
        ax.set_ylim(lo - (hi - lo), hi + (hi - lo))
    fig.tight_layout()
    return fig
