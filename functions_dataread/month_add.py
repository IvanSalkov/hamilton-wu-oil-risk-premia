"""Арифметика месяцев в формате YYYYMM. Перевод ``month_add.m``."""

from __future__ import annotations

__all__ = ["month_add"]


def month_add(m1: int, mm: int) -> int:
    """Прибавить ``mm`` месяцев к дате формата ``YYYYMM``.

    Как и в оригинале, ``|mm| <= 12``: перенос через год обрабатывается ровно
    один раз.
    """
    total = m1 + mm
    if total % 100 > 12:
        return total + 100 - 12
    if total % 100 < 1:
        return total - 100 + 12
    return total
