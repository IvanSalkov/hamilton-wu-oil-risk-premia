"""Отображение «структурные параметры -> приведённая форма».

Сердце модели. Перевод ``papa_str2redu.m``.

Экономика в двух абзацах
------------------------
Логарифмы цен фьючерсов аффинны по двум латентным факторам (уравнение 4):
``f_nt = alpha_n + beta_n' x_t``, где ``n`` — число НЕДЕЛЬ до экспирации, а
факторы следуют гауссовскому VAR(1) (уравнение 3): ``x_{t+1} = c + rho x_t + Sigma u``.

Арбитражёры требуют компенсацию за риск ``lambda_t = lam + LAM x_t``
(уравнение 9). Условия равновесия (10)-(11) дают рекурсии::

    beta_n' = beta_{n-1}' rho^Q                                              (10)
    alpha_n = alpha_{n-1} + beta_{n-1}' c^Q + 0.5 beta_{n-1}' SS' beta_{n-1}  (11)

где ``c^Q = c - lam`` и ``rho^Q = rho - LAM`` — параметры риск-нейтральной меры
(уравнения 13-15). Именно РАЗНИЦА между P- и Q-мерами и есть премия за риск.

Нормировка
----------
Система не идентифицирована без нормировки факторов. Следуя Joslin-Singleton-Zhu,
``xi = (xi_1, xi_2)`` объявляются собственными значениями ``rho^Q``, а факторы
нормируются как уровень и наклон на дату экспирации (уравнение 32), что даёт
условия (34)-(35)::

    H1 [beta_0'; beta_4'; beta_8'] = I_2
    H1 [alpha_0;  alpha_4;  alpha_8] = 0

Первое условие определяет ``beta_0`` и ``rho^Q`` через ``xi``, второе — ``c^Q``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from functions_python.matlab_compat import mldivide, mrdivide, rcond
from .ab_baseline import N_MATURITY

__all__ = [
    "H1_DEFAULT",
    "H2_DEFAULT",
    "N_MATURITY",
    "N_WEEKS",
    "maturity_rows",
    "QMeasure",
    "ReducedForm",
    "q_measure",
    "papa_str2redu",
]

N_WEEKS = 4
"""Недель в «месяце» модели (см. определение псевдонедель в ``functions_dataread``)."""

H1_DEFAULT = np.array([[0.0, 0.5, 0.5], [0.0, -1.0, 1.0]])
"""``H1`` из уравнения (21): извлекает уровень (среднее 2- и 3-го контрактов)
и наклон (их разность). Эти две комбинации модель считает точно ценообразованными."""

H2_DEFAULT = np.array([[1.0, 0.0, 0.0]])
"""``H2`` из уравнения (25): ближайший контракт, который наблюдается с ошибкой."""

_PENALTY = 1e50
"""Штраф при вырожденной ``H1 @ B_j``: делает точку непривлекательной для оптимизатора."""

_RCOND_TOL = 1e-15


def maturity_rows(j: int) -> list[int]:
    """Срочности (в неделях) трёх наблюдаемых контрактов в неделю месяца ``j``.

    Из определения ``y_t`` в разделе 2.3: для ``j = 1..4`` наблюдаются контракты
    со срочностями ``4 - j``, ``8 - j`` и ``12 - j`` недель. Эти же числа служат
    индексами строк в ``beta_transpose`` и ``alpha``.
    """
    if j not in (1, 2, 3, 4):
        raise ValueError(f"j должно быть 1..4, получено {j}")
    return [4 - j, 8 - j, 12 - j]


@dataclass
class QMeasure:
    """Величины риск-нейтральной меры, выведенные из ``(xi, Sigma, alpha_0)``."""

    rhoQ: np.ndarray
    """(2, 2) ``rho^Q`` — персистентность факторов под мерой Q."""
    cQ: np.ndarray
    """(2, 1) ``c^Q`` — снос под мерой Q."""
    beta_0: np.ndarray
    """(2, 1) загрузки контракта нулевой срочности."""
    beta_transpose: np.ndarray
    """(12, 2) строка ``i`` равна ``beta_i'`` (срочность ``i`` недель)."""
    beta_sigsig_beta: np.ndarray
    """(12,) значения ``beta_i' Sigma Sigma' beta_i`` — выпуклостная поправка."""
    alpha: np.ndarray
    """(12,) свободные члены ``alpha_i`` из рекурсии (11)."""


def q_measure(
    xi: np.ndarray,
    Sigma: np.ndarray,
    alpha_0: float,
    H1: np.ndarray = H1_DEFAULT,
    alpha_terms: int = N_MATURITY,
) -> QMeasure:
    """Развернуть рекурсии (10)-(11) под нормировкой (34)-(35).

    Parameters
    ----------
    xi : (2,) собственные значения ``rho^Q``.
    Sigma : (2, 2) нижняя треугольная матрица шоков.
    alpha_0 : константа контракта нулевой срочности.
    H1 : (2, 3) матрица нормировки из уравнения (21).
    alpha_terms : сколько членов ``alpha`` вычислять. Значение по умолчанию 12
        (все) соответствует ``papa_str2redu.m``. Значение 11 воспроизводит
        ``papa_str2redu_vec.m``, где цикл в оригинале идёт до 11 и ``alpha[11]``
        остаётся нулём — см. ``stderr.alpha_terms`` в конфигурации.

    Notes
    -----
    ``K_xi`` — матрица (2, 3) со строками ``[1, xi_i^4, xi_i^8]``. В собственном
    базисе ``rho^Q`` загрузки контрактов 0/4/8 недель равны столбцам ``K_xi'``,
    поэтому ``M = K_xi @ H1'`` — это в точности ``(H1 [beta_0'; beta_4'; beta_8'])'``
    до поворота. Требование (34) даёт ``rho^Q = M' diag(xi) (M')^{-1}`` и
    ``beta_0 = M^{-1} 1``.
    """
    xi = np.asarray(xi, dtype=float).reshape(-1, 1)
    Sigma = np.asarray(Sigma, dtype=float)
    Sigma_sq = Sigma @ Sigma.T

    K_xi = np.hstack([xi**0, xi**4, xi**8])  # (2, 3)
    M = K_xi @ H1.T  # (2, 2)

    rhoQ = mldivide(M, np.diagflat(xi) @ M).T
    beta_0 = mldivide(M, np.ones((2, 1)))

    # beta_i' = beta_{i-1}' rho^Q  — рекурсия (10)
    beta_transpose = np.zeros((N_MATURITY, 2))
    beta_transpose[0, :] = beta_0.ravel()
    for i in range(1, N_MATURITY):
        beta_transpose[i, :] = beta_transpose[i - 1, :] @ rhoQ

    beta_sigsig_beta = np.einsum("ij,jk,ik->i", beta_transpose, Sigma_sq, beta_transpose)

    # Нормировка (35): H1 [alpha_0; alpha_4; alpha_8] = 0 определяет c^Q.
    lhs = H1 @ np.vstack(
        [
            np.zeros((1, 2)),
            beta_transpose[0:4, :].sum(axis=0),
            beta_transpose[0:8, :].sum(axis=0),
        ]
    )
    rhs = H1 @ np.array(
        [
            [alpha_0],
            [alpha_0 + 0.5 * beta_sigsig_beta[0:4].sum()],
            [alpha_0 + 0.5 * beta_sigsig_beta[0:8].sum()],
        ]
    )
    cQ = -mldivide(lhs, rhs)

    # alpha_i = alpha_{i-1} + beta_{i-1}' c^Q + 0.5 beta_{i-1}' SS' beta_{i-1}  — (11)
    cQ_flat = cQ.ravel()
    alpha = np.zeros(N_MATURITY)
    alpha[0] = alpha_0
    for i in range(1, alpha_terms):
        alpha[i] = (
            alpha[i - 1]
            + float(beta_transpose[i - 1, :] @ cQ_flat)
            + 0.5 * beta_sigsig_beta[i - 1]
        )

    return QMeasure(
        rhoQ=rhoQ,
        cQ=cQ,
        beta_0=beta_0,
        beta_transpose=beta_transpose,
        beta_sigsig_beta=beta_sigsig_beta,
        alpha=alpha,
    )


@dataclass
class ReducedForm:
    """Коэффициенты приведённой формы, предсказанные моделью.

    Списки индексируются как ``[j - 1]`` для недели месяца ``j = 1..4``.
    Сопоставление с уравнениями (24), (26)-(27) статьи прямое.
    """

    penalty: float = 0.0
    """> 0, если ``H1 @ B_j`` вырождена — приведённая форма не определена."""

    phi: list[np.ndarray] = field(default_factory=list)
    """(2, 1) свободные члены VAR наблюдаемого ``y_1t``."""
    Phi: list[np.ndarray] = field(default_factory=list)
    """(2, 2) матрицы автопереноса ``Phi_j = B_{1,j} rho B_{1,j-1}^{-1}``."""
    Omega: list[np.ndarray] = field(default_factory=list)
    """(2, 2) ковариации ``Omega_j = B_{1,j} Sigma Sigma' B_{1,j}'``."""
    gamma: list[np.ndarray] = field(default_factory=list)
    """(1, 1) свободные члены уравнения ближайшего контракта."""
    Gamma: list[np.ndarray] = field(default_factory=list)
    """(1, 2) наклоны ``Gamma_j = B_{2,j} B_{1,j}^{-1}`` — уравнение (27)."""

    A: list[np.ndarray] = field(default_factory=list)
    """(3, 1) свободные члены цен трёх наблюдаемых контрактов."""
    B: list[np.ndarray] = field(default_factory=list)
    """(3, 2) факторные загрузки тех же контрактов."""

    q: QMeasure | None = None
    """Величины Q-меры, из которых всё выведено."""


def papa_str2redu(
    xi: np.ndarray,
    Sigma: np.ndarray,
    c: np.ndarray,
    rho: np.ndarray,
    alpha_0: float,
    H1: np.ndarray = H1_DEFAULT,
    H2: np.ndarray = H2_DEFAULT,
    alpha_terms: int = N_MATURITY,
) -> ReducedForm:
    """Структурные параметры -> коэффициенты приведённой формы.

    Возвращаемые ``phi_j, Phi_j, Omega_j, gamma_j, Gamma_j`` — это ``g(theta)``
    из формулы (36): то, чему ДОЛЖНЫ равняться МНК-оценки, если структурная
    модель верна.
    """
    c = np.asarray(c, dtype=float).reshape(-1, 1)
    rho = np.asarray(rho, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    Sigma_sq = Sigma @ Sigma.T

    # При совпадающих xi матрица K_xi @ H1' вырождается. MATLAB в этом месте
    # выдаёт предупреждение и Inf/NaN, NumPy — исключение; и то и другое означает
    # «здесь модель не определена», поэтому одинаково отвечаем штрафом. Без
    # этого перехвата случайный шаг оптимизатора уронил бы всю оценку.
    try:
        q = q_measure(xi, Sigma, alpha_0, H1=H1, alpha_terms=alpha_terms)
    except np.linalg.LinAlgError:
        return ReducedForm(penalty=_PENALTY)

    if not (np.all(np.isfinite(q.beta_transpose)) and np.all(np.isfinite(q.alpha))):
        return ReducedForm(penalty=_PENALTY, q=q)

    # B_j (3, 2) и A_j (3, 1): строки — три наблюдаемых контракта недели j.
    B = [q.beta_transpose[maturity_rows(j), :] for j in (1, 2, 3, 4)]
    A = [q.alpha[maturity_rows(j)].reshape(-1, 1) for j in (1, 2, 3, 4)]

    if min(rcond(H1 @ Bj) for Bj in B) < _RCOND_TOL:
        # Оригинал здесь возвращает пустые матрицы (и падает на опечатке
        # `panelty`). Возвращаем сам штраф — оптимизатор просто уйдёт из точки.
        return ReducedForm(penalty=_PENALTY, q=q)

    out = ReducedForm(penalty=0.0, A=A, B=B, q=q)

    # Уравнение (24): динамика точно ценообразованных комбинаций y_1t = H1 y_t.
    # Индексы «предыдущей недели»: для j = 1 предыдущая неделя — это j = 4.
    for j in (1, 2, 3, 4):
        HB_j = H1 @ B[j - 1]
        HB_prev = H1 @ B[(j - 2) % 4]  # j=1 -> B4, j=2 -> B1, ...
        A_prev = A[(j - 2) % 4]

        Omega_j = HB_j @ Sigma_sq @ HB_j.T
        Phi_j = mrdivide(HB_j @ rho, HB_prev)
        phi_j = H1 @ A[j - 1] + HB_j @ c - Phi_j @ (H1 @ A_prev)

        out.Omega.append(Omega_j)
        out.Phi.append(Phi_j)
        out.phi.append(phi_j)

    # Уравнения (26)-(27): ближайший контракт как функция уровня и наклона.
    for j in (1, 2, 3, 4):
        HB_j = H1 @ B[j - 1]
        Gamma_j = mrdivide(H2 @ B[j - 1], HB_j)
        gamma_j = H2 @ A[j - 1] - Gamma_j @ (H1 @ A[j - 1])
        out.Gamma.append(Gamma_j)
        out.gamma.append(gamma_j)

    return out
