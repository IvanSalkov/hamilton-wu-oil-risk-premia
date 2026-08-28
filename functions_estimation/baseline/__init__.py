"""Базовая спецификация — зеркало ``functions_estimation/baseline`` MATLAB-проекта.

Один ``.m`` — один ``.py`` с тем же именем::

    para_ind2vec_HW4.py  <- para_ind2vec_HW4.m
    para_vec2ind_HW4.py  <- para_vec2ind_HW4.m
    papa_str2redu.py     <- papa_str2redu.m
    ab_baseline.py       <- ab_baseline.m
    MCS_HW4.py           <- MCS_HW4.m
"""

from .ab_baseline import N_MATURITY, ab_baseline
from .MCS_HW4 import MCS_HW4, ReducedFormEstimates
from .papa_str2redu import (
    H1_DEFAULT,
    H2_DEFAULT,
    N_WEEKS,
    QMeasure,
    ReducedForm,
    maturity_rows,
    papa_str2redu,
    q_measure,
)
from .para_ind2vec_HW4 import para_ind2vec_HW4
from .para_vec2ind_HW4 import N_FACTORS, N_PARAMS, para_vec2ind_HW4

__all__ = [
    "N_MATURITY",
    "ab_baseline",
    "MCS_HW4",
    "ReducedFormEstimates",
    "H1_DEFAULT",
    "H2_DEFAULT",
    "N_WEEKS",
    "QMeasure",
    "ReducedForm",
    "maturity_rows",
    "papa_str2redu",
    "q_measure",
    "para_ind2vec_HW4",
    "para_vec2ind_HW4",
    "N_FACTORS",
    "N_PARAMS",
]
