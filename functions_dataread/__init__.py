"""Подготовка данных — зеркало папки ``functions_dataread`` MATLAB-проекта.

Один ``.m`` — один ``.py`` с тем же именем::

    month_add.py                     <- month_add.m
    daily_to_pseudoweekly_expiry.py  <- daily_to_pseudoweekly_expiry.m
    convert_contr2matu.py            <- convert_contr2matu.m

Загрузка и сборка панели (в MATLAB это команда ``load`` плюс верхний уровень
``data_read.m``) живёт в :mod:`functions_python.panel`.
"""

from .convert_contr2matu import contracts_to_maturity
from .daily_to_pseudoweekly_expiry import daily_to_pseudoweekly
from .month_add import month_add

__all__ = ["contracts_to_maturity", "daily_to_pseudoweekly", "month_add"]
