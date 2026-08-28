"""Шаги оценки: МНК приведённой формы и запуск оптимизатора.

Это верхний уровень ``estimation_baseline.m`` — та его часть, которая в MATLAB
написана прямо в скрипте, а не вынесена в функцию. Отдельного ``.m``-файла у
неё нет, поэтому она и живёт здесь, а не в зеркальных папках ``functions_*``.

Что здесь есть:

* :func:`estimate_reduced_form` — блок «OLS regressions» (шаг 1 процедуры);
* :func:`default_start` — закомментированный блок «initial condition»;
* :func:`fit_mcs` — цикл ``for j = 1:3  fminunc(...)`` (шаг 2).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize

from functions_estimation.baseline.MCS_HW4 import MCS_HW4, ReducedFormEstimates
from functions_estimation.baseline.papa_str2redu import (
    H1_DEFAULT,
    H2_DEFAULT,
    N_MATURITY,
    ReducedForm,
)
from functions_estimation.baseline.para_vec2ind_HW4 import N_PARAMS
from functions_estimation.information_matrix import information_matrix
from functions_estimation.ols import ols
from functions_python.matlab_compat import chol_lower
from functions_python.params import StructuralParams

__all__ = [
    "estimate_factor_var",
    "estimate_measurement",
    "default_start",
    "MCSFit",
    "fit_mcs",
]


def _all_rows(keep, n_rows: int) -> list[np.ndarray]:
    """``None`` -> «берём все строки»: по маске из единиц на каждую псевдонеделю."""
    if keep is None:
        return [np.ones(n_rows, dtype=bool)] * 4
    if len(keep) != 4:
        raise ValueError("keep — четыре маски, по одной на псевдонеделю")
    return [np.asarray(k, dtype=bool) for k in keep]


def estimate_factor_var(
    y1: list[np.ndarray], keep: list[np.ndarray] | None = None
) -> ReducedFormEstimates:
    """Шаг 2.1: VAR(1) для факторов, отдельно по каждой псевдонеделе.

    Уровень и наклон объясняются их же значениями в предыдущую псевдонеделю:
    ``(уровень, наклон)_j = phi_j + Phi_j (уровень, наклон)_{j-1} + шок``.

    Parameters
    ----------
    y1 : список из 4 массивов (T, 2). ``y1[j-1]`` — точно ценообразованные
        комбинации ``H1 y_t`` (уровень и наклон) в неделю ``j`` каждого месяца.
    keep : четыре булевы маски по строкам регрессий (``T - 1`` штук каждая):
        ``False`` — строку в регрессию не брать. Так исключают выбросы, не
        разрывая выборку. ``None`` — брать все строки.

    Notes
    -----
    Регрессор — наблюдение ПРЕДЫДУЩЕЙ недели. Для ``j = 1`` предыдущая неделя
    лежит в предыдущем месяце, поэтому берётся ``y1[3]`` со сдвигом на строку;
    для остальных ``j`` — ``y1[j-2]`` того же месяца. Из-за сдвига первый месяц
    выпадает из всех регрессий, что и даёт ``n_obs = T - 1``.
    """
    if len(y1) != 4:
        raise ValueError("ожидается список из 4 элементов (недели j = 1..4)")

    keep = _all_rows(keep, y1[0].shape[0] - 1)
    est = ReducedFormEstimates()
    est.n_obs = int(keep[0].sum())

    for j in (1, 2, 3, 4):
        lhs = y1[j - 1][1:, :][keep[j - 1]]
        rhs = (y1[3][:-1, :] if j == 1 else y1[j - 2][1:, :])[keep[j - 1]]

        r = ols(lhs, rhs, addconstant=True)
        H, Hv = information_matrix(rhs, r.omega, addconstant=True)

        est.phi.append(r.b0)
        est.Phi.append(r.b1)
        est.Omega.append(r.omega)
        est.H1_info.append(H)
        est.Hv_info.append(Hv)

    return est


def estimate_measurement(
    est: ReducedFormEstimates,
    y1: list[np.ndarray],
    y2: list[np.ndarray],
    keep: list[np.ndarray] | None = None,
) -> ReducedFormEstimates:
    """Шаг 2.2: ближний контракт на факторы того же дня.

    ``ближний контракт_j = gamma_j + Gamma_j (уровень, наклон)_j + ошибка``.
    Дисперсия остатка — это ``sigma_e^2``, размер ошибки измерения.

    Возвращает КОПИЮ ``est``, дополненную результатами этих четырёх регрессий:
    исходный объект остаётся нетронутым.
    """
    if len(y1) != 4 or len(y2) != 4:
        raise ValueError("ожидаются списки из 4 элементов (недели j = 1..4)")

    keep = _all_rows(keep, y1[0].shape[0] - 1)
    est = deepcopy(est)
    for j in (1, 2, 3, 4):
        lhs = y2[j - 1][1:, :][keep[j - 1]]
        rhs = y1[j - 1][1:, :][keep[j - 1]]

        r = ols(lhs, rhs, addconstant=True)
        H, _ = information_matrix(rhs, r.omega, addconstant=True)

        est.gamma.append(r.b0)
        est.Gamma.append(r.b1)
        est.sigma_e2.append(float(r.omega[0, 0]))
        est.H2_info.append(H)

    return est


def default_start(
    est: ReducedFormEstimates, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Стартовая точка оптимизации (блок «initial condition» оригинала).

    ``c = 0``, ``alpha_0 = 0``, ``Sigma`` — фактор Холецкого усреднённой по
    неделям ковариации остатков, а ``rho`` (диагональная) и ``xi`` берутся
    случайно из ``U(0.85, 1.05)``: факторы заведомо очень персистентны, и старт
    вблизи единичного корня экономит оптимизатору много шагов.
    """
    rng = np.random.default_rng() if rng is None else rng

    omega_bar = sum(est.Omega) / 4.0
    Sigma = chol_lower(omega_bar)
    rho = np.diagflat(rng.random(2) * 0.2 + 0.85)
    xi = rng.random(2) * 0.2 + 0.85

    return StructuralParams(
        xi=xi, alpha_0=0.0, drift=np.zeros((2, 1)), persistence=rho, Sigma=Sigma
    ).to_vector()


@dataclass
class MCSFit:
    """Итог оценки одной подвыборки."""

    params: StructuralParams
    """Оценённые структурные параметры."""
    param_vector: np.ndarray
    """Те же параметры в плоском виде (нужны для численного якобиана)."""
    objective: float
    """Минимум критерия (36) — статистика теста спецификации."""
    dof: int
    """Число степеней свободы = избыточные ограничения (48 моментов - 12 параметров)."""
    reduced_form: ReducedForm
    """Приведённая форма, предсказанная в точке оптимума."""
    n_obs: int
    """Число наблюдений в блочных регрессиях."""
    success: bool
    """Сошёлся ли последний запуск оптимизатора."""
    message: str
    """Сообщение оптимизатора."""


def fit_mcs(
    est: ReducedFormEstimates,
    start: np.ndarray,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    alpha_terms: int = N_MATURITY,
    n_restarts: int = 3,
    tol: float = 1e-12,
    max_iter: int = 5000,
    callback: Callable[[int, float], None] | None = None,
) -> MCSFit:
    """Шаг 2: минимизировать критерий (36).

    Оптимизатор — BFGS с численным градиентом, прямой аналог
    ``fminunc(..., 'LargeScale', 'off')`` из оригинала. Как и там, минимизация
    перезапускается ``n_restarts`` раз из предыдущего решения: перезапуск
    обнуляет накопленное приближение гессиана и часто сдвигает точку ещё
    заметно вниз после «ложной» сходимости.
    """
    x = np.asarray(start, dtype=float).ravel().copy()
    if x.size != N_PARAMS:
        raise ValueError(
            f"стартовый вектор должен иметь длину {N_PARAMS}, получено {x.size}"
        )

    def fun(v: np.ndarray) -> float:
        return MCS_HW4(v, est, H1=H1, H2=H2, alpha_terms=alpha_terms)

    res = None
    for k in range(max(1, n_restarts)):
        res = minimize(fun, x, method="BFGS", tol=tol, options={"maxiter": max_iter})
        x = res.x
        if callback is not None:
            callback(k + 1, float(res.fun))

    F, rf = MCS_HW4(x, est, H1=H1, H2=H2, alpha_terms=alpha_terms, return_model=True)

    return MCSFit(
        params=StructuralParams.from_vector(x),
        param_vector=x,
        objective=float(F),
        dof=48 - N_PARAMS,
        reduced_form=rf,
        n_obs=est.n_obs,
        success=bool(res.success),
        message=str(res.message),
    )
