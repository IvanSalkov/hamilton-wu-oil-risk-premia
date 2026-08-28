"""Извлечение премии за риск: факторы, цена риска, премия по срочности.

Это финальный шаг — ради него и строилась вся модель. Перевод блоков
«back out factors», «plot price of risk» и «risk premium» из
``estimation_baseline.m``.

Три величины:

1. **Факторы** ``x_t`` (:func:`extract_factors`). Модель считает уровень и наклон
   точно ценообразованными, поэтому уравнение (22) ``y_1t = A_{1,j} + B_{1,j} x_t``
   обращается напрямую: фильтр Калмана не нужен, факторы наблюдаемы.

2. **Цена риска** ``lambda_t = lam + LAM x_t`` (:func:`risk_price`) — уравнение (9).
   Первый элемент интерпретируется как ожидаемая доходность позиции лонг с
   равными весами во 2-м и 3-м контрактах, второй — как доходность спреда
   «лонг 3-й контракт, шорт 2-й». Это Figure 3 статьи.

3. **Премия за риск по контракту** ``f~_nt - f_nt`` (:func:`risk_premium`), где
   ``f~`` — цена, которая наблюдалась бы при нулевой компенсации за риск
   (``lam = 0``, ``LAM = 0``). Это Figure 4 статьи.
"""

from __future__ import annotations

import numpy as np

from functions_estimation.baseline.ab_baseline import ab_baseline
from functions_estimation.baseline.papa_str2redu import (
    H1_DEFAULT,
    N_WEEKS,
    ReducedForm,
)
from functions_python.matlab_compat import mrdivide
from functions_python.params import StructuralParams

__all__ = [
    "extract_factors",
    "risk_price_std",
    "risk_premium_all",
]


def extract_factors(
    y1: list[np.ndarray], rf: ReducedForm, H1: np.ndarray = H1_DEFAULT
) -> np.ndarray:
    """Восстановить факторы ``x_t`` из точно ценообразованных комбинаций.

    Обращение уравнения (22): ``x_t = (y_1t - H1 A_j) (H1 B_j)^{-1}`` для недели
    ``j``, к которой относится наблюдение.

    Parameters
    ----------
    y1 : список из 4 массивов (T, 2) — уровень и наклон по неделям месяца.
    rf : приведённая форма в точке оптимума (нужны ``A`` и ``B``).

    Returns
    -------
    (4T, 2) факторы в ХРОНОЛОГИЧЕСКОМ порядке: месяц 1 недели 1-4, месяц 2
    недели 1-4, и так далее.
    """
    T = y1[0].shape[0]
    per_week = []
    for j in (1, 2, 3, 4):
        A_j = H1 @ rf.A[j - 1]  # (2, 1)
        B_j = H1 @ rf.B[j - 1]  # (2, 2)
        per_week.append(mrdivide(y1[j - 1] - A_j.T, B_j.T))

    x = np.zeros((N_WEEKS * T, 2))
    for i in range(T):
        for j in range(N_WEEKS):
            x[i * N_WEEKS + j, :] = per_week[j][i, :]
    return x


def risk_price_std(x: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Стандартные ошибки ``lambda_t`` дельта-методом.

    ``lambda_t`` линейна по ``(lam, LAM)``, поэтому для каждой даты достаточно
    собрать вектор частных производных ``d`` и взять ``sqrt(d' V d)``.

    Позиции во внутреннем 12-векторе (см. :mod:`functions_estimation.baseline.para_ind2vec_HW4`)::

        [3], [4]        lam_1 * 10,  lam_2 * 10      -> производная 1/10
        [5], [6]        LAM_11, LAM_21              -> множитель x_1
        [7], [8]        LAM_12, LAM_22              -> множитель x_2

    Множитель ``1/10`` — расплата за масштабирование сноса при упаковке: без
    него ошибки цены риска оказались бы завышены ровно в 10 раз.

    Parameters
    ----------
    x : (4T, 2) факторы.
    cov : (12, 12) ковариация ЛЯМБДА-параметризации (``parameterization="lambda"``).

    Returns
    -------
    (4T, 2) стандартные ошибки.
    """
    x = np.asarray(x, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = x.shape[0]
    out = np.zeros((n, 2))

    for i in range(n):
        d = np.zeros(12)
        d[3] = 1.0 / 10.0  # lam_1
        d[5] = x[i, 0]  # LAM_11
        d[7] = x[i, 1]  # LAM_12
        out[i, 0] = np.sqrt(d @ cov @ d)

        d = np.zeros(12)
        d[4] = 1.0 / 10.0  # lam_2
        d[6] = x[i, 0]  # LAM_21
        d[8] = x[i, 1]  # LAM_22
        out[i, 1] = np.sqrt(d @ cov @ d)

    return out


def risk_premium_all(
    x: np.ndarray,
    params: StructuralParams,
    rf: ReducedForm,
) -> np.ndarray:
    """Премия за риск СРАЗУ ПО ВСЕМ срочностям ``0..11`` недель.

    То же, что :func:`risk_premium`, но контрфактические рекурсии прогоняются
    один раз, а не заново на каждую срочность. Оригинал считал только одну
    срочность за прогон (в ``estimation_baseline.m`` строка с ``alpha(9)``
    правилась вручную на ``alpha(5)``), из-за чего сравнить кривые между собой
    можно было только вручную склеивая результаты.

    Returns
    -------
    (4T, 12): столбец ``n`` — премия для контракта срочности ``n`` недель.
    Столбец 0 тождественно нулевой (в момент экспирации премии нет) — это
    удобная проверка: если он не ноль, что-то сломано.
    """
    q = rf.q
    if q is None:
        raise ValueError("rf.q отсутствует: передайте приведённую форму из papa_str2redu")

    alpha_tilde, beta_tilde = ab_baseline(
        params.c, params.rho, params.Sigma, params.alpha_0, q.beta_0,
        n_maturity=q.alpha.size,
    )

    x = np.asarray(x, dtype=float)
    f = q.alpha[None, :] + x @ q.beta_transpose.T
    f_tilde = alpha_tilde[None, :] + x @ beta_tilde.T
    return f_tilde - f
