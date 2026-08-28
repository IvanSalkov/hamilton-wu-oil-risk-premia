"""Критерий minimum-chi-square. Перевод ``MCS_HW4.m``.

Второй шаг процедуры Hamilton-Wu (2012b), формула (36) статьи::

    F(theta) = [pi_hat - g(theta)]' R [pi_hat - g(theta)]

где ``pi_hat`` — МНК-оценки неограниченной приведённой формы (шаг 1),
``g(theta)`` — то же самое, предсказанное структурной моделью
(:func:`~functions_estimation.baseline.papa_str2redu.papa_str2redu`), а ``R`` —
блочно-диагональная информационная матрица.

Оценка асимптотически эквивалентна полному ММП, но не требует ни фильтра
Калмана, ни численного правдоподобия. Бонус: минимум критерия сам по себе —
статистика теста спецификации с распределением ``chi^2(36)``.

Сами МНК-регрессии (шаг 1) и запуск оптимизатора — это верхний уровень
``estimation_baseline.m``; в питоновской версии они лежат в
:mod:`functions_python.steps`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from functions_python.matlab_compat import vec

from ..ltvec import ltvec
from .papa_str2redu import H1_DEFAULT, H2_DEFAULT, N_MATURITY, ReducedForm, papa_str2redu
from .para_vec2ind_HW4 import para_vec2ind_HW4

__all__ = ["ReducedFormEstimates", "MCS_HW4"]


@dataclass
class ReducedFormEstimates:
    """МНК-оценки неограниченной приведённой формы (``pi_hat`` и блоки ``R``).

    В MATLAB это россыпь переменных ``phi1..phi4``, ``Phi1..Phi4``, ``H_11..H_24``,
    которые передаются в ``MCS_HW4`` двадцатью аргументами. Здесь они собраны в
    один объект — списки индексируются как ``[j - 1]`` для недели месяца ``j = 1..4``.
    """

    phi: list[np.ndarray] = field(default_factory=list)
    """(2, 1) свободные члены регрессии уровня/наклона."""
    Phi: list[np.ndarray] = field(default_factory=list)
    """(2, 2) наклоны той же регрессии."""
    Omega: list[np.ndarray] = field(default_factory=list)
    """(2, 2) ковариации остатков."""
    gamma: list[np.ndarray] = field(default_factory=list)
    """(1, 1) свободные члены регрессии ближайшего контракта."""
    Gamma: list[np.ndarray] = field(default_factory=list)
    """(1, 2) наклоны той же регрессии."""
    sigma_e2: list[float] = field(default_factory=list)
    """Дисперсии ошибки измерения ближайшего контракта, ``sigma_ej^2``."""

    H1_info: list[np.ndarray] = field(default_factory=list)
    """(6, 6) информация для ``vec([phi_j'; Phi_j'])`` — ``H_1j`` оригинала."""
    Hv_info: list[np.ndarray] = field(default_factory=list)
    """(3, 3) информация для ``vech(Omega_j)`` — ``Hv_1j`` оригинала."""
    H2_info: list[np.ndarray] = field(default_factory=list)
    """(3, 3) информация для ``vec([gamma_j'; Gamma_j'])`` — ``H_2j`` оригинала."""

    n_obs: int = 0
    """Число наблюдений в каждой блочной регрессии (месяцев минус один)."""

    @property
    def sigma_e(self) -> np.ndarray:
        """(4,) стандартные отклонения ошибки измерения ``sigma_ej``."""
        return np.sqrt(np.asarray(self.sigma_e2, dtype=float))

    @property
    def sigma_e_std(self) -> np.ndarray:
        """(4,) стандартные ошибки оценок ``sigma_ej``.

        Дельта-метод: если ``Var(sigma^2) = 2 sigma^4 / T``, то
        ``Var(sigma) = sigma^2 / (2T)``. Совпадает со строкой
        ``sqrt(Sigma_e / (2 * diff(tt)))`` оригинала.
        """
        return np.sqrt(np.asarray(self.sigma_e2, dtype=float) / (2.0 * self.n_obs))


def MCS_HW4(
    parameters: np.ndarray,
    est: ReducedFormEstimates,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    alpha_terms: int = N_MATURITY,
    return_model: bool = False,
) -> float | tuple[float, ReducedForm]:
    """Значение критерия (36) в точке ``parameters``.

    Складывает квадратичные формы расхождений между МНК-оценками и предсказаниями
    модели, взвешенные соответствующими информационными блоками.

    Блок ``sigma_e`` в критерий не входит: ``R`` по нему блочно-диагональна,
    поэтому MCS-оценка ``sigma_ej`` совпадает с МНК-оценкой (31).

    Parameters
    ----------
    parameters : (12,) плоский вектор структурных параметров.
    est : МНК-оценки приведённой формы (аргументы ``phi1..H_24`` оригинала).
    return_model : вернуть ли вместе с ``F`` саму приведённую форму (в MATLAB
        это дополнительные выходы ``A1..B4, cQ, rhoQ, alpha, beta_transpose``).
    """
    xi, alpha_0, c, rho, Sigma = para_vec2ind_HW4(parameters)
    rf = papa_str2redu(xi, Sigma, c, rho, alpha_0, H1=H1, H2=H2, alpha_terms=alpha_terms)

    if rf.penalty > 0:
        return (rf.penalty, rf) if return_model else rf.penalty

    F = 0.0
    for j in range(4):
        d = vec(
            np.vstack([est.phi[j].T, est.Phi[j].T])
            - np.vstack([rf.phi[j].T, rf.Phi[j].T])
        )
        F += (d.T @ est.H1_info[j] @ d).item()

        dv = ltvec(est.Omega[j] - rf.Omega[j])
        F += (dv.T @ est.Hv_info[j] @ dv).item()

    for j in range(4):
        d = vec(
            np.vstack([est.gamma[j].T, est.Gamma[j].T])
            - np.vstack([rf.gamma[j].T, rf.Gamma[j].T])
        )
        F += (d.T @ est.H2_info[j] @ d).item()

    # BFGS не умеет отступать от NaN — подменяем его штрафом, чтобы шаг был
    # просто отвергнут как неудачный.
    if not np.isfinite(F):
        F = float(rf.penalty) if rf.penalty > 0 else 1e50

    return (F, rf) if return_model else F
