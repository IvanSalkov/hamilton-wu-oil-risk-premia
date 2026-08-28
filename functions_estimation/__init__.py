"""Общие функции оценки — зеркало папки ``functions_estimation`` MATLAB-проекта.

Один ``.m`` — один ``.py`` с тем же именем::

    duplication.py         <- duplication.m
    information_matrix.py  <- information_matrix.m
    ltvec.py               <- ltvec.m
    veclt.py               <- veclt.m
    ols.py                 <- ols.m
    var_OLS.py             <- var_OLS.m

Сама спецификация модели — в подпапке :mod:`~functions_estimation.baseline`,
ровно как в оригинале. Сезонная спецификация из раздела 5 статьи здесь не
воспроизводится, поэтому относящиеся только к ней файлы оригинала не переносились.
"""

from .duplication import duplication
from .information_matrix import information_matrix
from .ltvec import ltvec
from .ols import OLSResult, ols
from .var_OLS import var_OLS
from .veclt import veclt

__all__ = [
    "duplication",
    "information_matrix",
    "ltvec",
    "veclt",
    "OLSResult",
    "ols",
    "var_OLS",
]
