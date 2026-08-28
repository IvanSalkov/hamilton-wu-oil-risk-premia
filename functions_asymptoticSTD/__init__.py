"""Асимптотические ст. ошибки — зеркало ``functions_asymptoticSTD`` MATLAB-проекта.

Один ``.m`` — один ``.py`` с тем же именем::

    numgrad.py               <- numgrad.m
    papa_str2redu_vec.py     <- papa_str2redu_vec.m
    papa_str2redu_vec_lam.py <- papa_str2redu_vec_lam.m

Сборка матрицы ``R`` и ковариации ``(G'RG)^{-1}`` — это блок из
``estimation_baseline.m``, он живёт в :mod:`functions_python.stderr`.
"""

from .numgrad import numgrad
from .papa_str2redu_vec import papa_str2redu_vec
from .papa_str2redu_vec_lam import papa_str2redu_vec_lam

__all__ = [
    "numgrad",
    "papa_str2redu_vec",
    "papa_str2redu_vec_lam",
]
