"""Служебное для шага 2: подвыборки, мультистарт, сборка таблиц.

В ноутбуке должны остаться содержательные строки — «оценили», «посчитали
ошибки», «нашли премию». Всё, что к сути не относится (разложить результат по
столбцам, перебрать стартовые точки, нарезать выборку по датам), живёт здесь.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from functions_dataread.month_add import month_add
from functions_python.params import StructuralParams
from functions_python.riskprem import (
    extract_factors,
    risk_premium_all,
    risk_price_std,
)
from functions_python.steps import MCSFit, default_start, fit_mcs
from functions_python.stderr import asymptotic_cov, param_std

__all__ = [
    "month_label",
    "subsample_slices",
    "subsamples",
    "outlier_months",
    "outlier_masks",
    "fit_best",
    "price_of_risk",
    "covariances",
    "factors_table",
    "reduced_form_table",
    "specification_table",
    "params_table",
    "premium_table",
]

OUTLIER_WINDOW = 1
"""Сколько соседних месяцев прихватывать вокруг каждого месяца-выброса.

Названный месяц редко исчерпывает событие: обвал апреля 2020 года начался в
марте и доигрывался в мае."""

ALPHA_TERMS = 11
"""Сколько членов ``alpha`` брать в якобиане стандартных ошибок.

``11`` воспроизводит оригинал, ``12`` даёт согласованный якобиан. На сами
оценки не влияет — только на стандартные ошибки."""


def month_label(ym: int) -> str:
    """``199001`` -> ``"1990-01"``.

    Examples
    --------
    >>> month_label(200412)
    '2004-12'
    """
    return f"{int(ym) // 100:04d}-{int(ym) % 100:02d}"


# ---------------------------------------------------------------------------
# Подвыборки
# ---------------------------------------------------------------------------

def subsample_slices(
    months: np.ndarray, breaks: list[int] | None
) -> list[tuple[int, int]]:
    """Разбить выборку на подвыборки по датам структурных сдвигов.

    Parameters
    ----------
    months : ``(T,)`` метки месяцев панели, формат ``YYYYMM``.
    breaks : даты сдвигов ``YYYYMM``; каждая — ПЕРВЫЙ месяц новой подвыборки.
        Пусто или ``None`` — одна выборка целиком.

    Returns
    -------
    Список пар ``(start, stop)`` — полуинтервалы индексов строк, 0-based.

    Examples
    --------
    >>> import numpy as np
    >>> months = np.array([199001, 199002, 200501, 200502])
    >>> subsample_slices(months, [200501])
    [(0, 2), (2, 4)]
    >>> subsample_slices(months, None)
    [(0, 4)]
    """
    months = np.asarray(months).astype(np.int64).ravel()
    T = months.size
    if not breaks:
        return [(0, T)]

    cuts = []
    for b in sorted(int(x) for x in breaks):
        pos = int(np.searchsorted(months, b, side="left"))
        if pos <= 0 or pos >= T:
            raise ValueError(
                f"дата сдвига {b} вне выборки {int(months[0])}..{int(months[-1])} "
                "или отрезает пустой кусок"
            )
        cuts.append(pos)

    edges = [0, *sorted(set(cuts)), T]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def subsamples(panel, breaks: list[int] | None) -> dict:
    """Нарезать панель по датам сдвигов: ``{"1990-01..2004-12": панель, ...}``.

    Ключ — человекочитаемая метка, она же попадёт во все таблицы и легенды.
    """
    out = {}
    for a, b in subsample_slices(panel.months, breaks):
        label = f"{month_label(panel.months[a])}..{month_label(panel.months[b - 1])}"
        out[label] = panel.slice_months(a, b)
    return out


def outlier_months(outliers: list[int] | None, window: int = OUTLIER_WINDOW) -> list[int]:
    """Развернуть указанные месяцы в окно ``±window`` месяцев вокруг каждого.

    Событие редко укладывается ровно в один календарный месяц: обвал апреля
    2020 года начался в марте и доигрывался в мае. Поэтому называют один месяц —
    тот, в который случилось главное, — а код берёт и соседние.

    Examples
    --------
    >>> outlier_months([202004])
    [202003, 202004, 202005]
    >>> outlier_months([202004], window=0)
    [202004]
    >>> outlier_months(None)
    []
    """
    if not outliers:
        return []
    out = {
        month_add(int(m), k)
        for m in outliers
        for k in range(-int(window), int(window) + 1)
    }
    return sorted(out)


def outlier_masks(
    months: np.ndarray, outliers: list[int] | None, window: int = OUTLIER_WINDOW
) -> list[np.ndarray]:
    """Маски строк для регрессий шага 2: какие наблюдения в них не брать.

    Выброс — это месяцы, которые модель заведомо не может описать (у нефти это
    апрель 2020 года: обвал спроса и отрицательная цена ближнего контракта WTI
    20-го числа). Их исключают ИЗ РЕГРЕССИЙ, но не из выборки: ряд не
    разрывается, а сами наблюдения остаются на графиках.

    Исключение наблюдения даёт для коэффициентов ровно то же, что импульсная
    фиктивная переменная на этот месяц (теорема Фриша-Во).

    Месяц ``m`` участвует в регрессиях дважды: как зависимая переменная во всех
    четырёх псевдонеделях и как регрессор — в неделях 2-4 того же месяца и в
    неделе 1 месяца ``m + 1``. Убираются обе роли.

    Parameters
    ----------
    months : ``(T,)`` метки месяцев подвыборки, формат ``YYYYMM``.
    outliers : список месяцев ``YYYYMM``; пусто или ``None`` — ничего не исключать.
    window : сколько соседних месяцев прихватить с каждой стороны
        (:func:`outlier_months`).

    Returns
    -------
    Четыре булевы маски длины ``T - 1`` — по одной на псевдонеделю.

    Examples
    --------
    >>> import numpy as np
    >>> months = np.array([202001, 202002, 202003, 202004, 202005, 202006])
    >>> [m.astype(int).tolist() for m in outlier_masks(months, [202004])]
    [[1, 0, 0, 0, 0], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1]]
    """
    months = np.asarray(months).astype(np.int64).ravel()
    drop_months = outlier_months(outliers, window)
    if not drop_months:
        return [np.ones(months.size - 1, dtype=bool)] * 4

    drop = np.isin(months[1:], drop_months)
    first_dropped = bool(np.isin(months[0], drop_months))

    masks = []
    for j in (1, 2, 3, 4):
        keep = ~drop
        if j == 1:
            # регрессор недели 1 — неделя 4 ПРЕДЫДУЩЕГО месяца
            prev = np.concatenate([[first_dropped], drop[:-1]])
            keep = keep & ~prev
        masks.append(keep)
    return masks


# ---------------------------------------------------------------------------
# Оценка
# ---------------------------------------------------------------------------

def fit_best(est, n_starts: int = 10, seed: int | None = None, **kw) -> MCSFit:
    """Мультистарт: запустить оптимизатор из разных точек и взять лучшую.

    Дно критерия очень плоское, и один запуск может застрять заметно выше
    глобального минимума. Вырожденные старты пропускаются.
    """
    rng = np.random.default_rng(seed)

    best: MCSFit | None = None
    for _ in range(max(1, int(n_starts))):
        try:
            cand = fit_mcs(est, default_start(est, rng), **kw)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if best is None or cand.objective < best.objective:
            best = cand

    if best is None:
        raise RuntimeError(
            "ни один случайный старт не сошёлся — попробуйте увеличить n_starts"
        )
    return best


def price_of_risk(fit: MCSFit) -> tuple[np.ndarray, np.ndarray]:
    """``lam = c - cQ`` и ``LAM = rho - rhoQ`` — вся плата за риск."""
    q = fit.reduced_form.q
    return fit.params.c - q.cQ, fit.params.rho - q.rhoQ


def covariances(fit: MCSFit, est, alpha_terms: int = ALPHA_TERMS) -> tuple:
    """Ковариации оценок в двух параметризациях: ``(c, rho)`` и ``(lam, LAM)``.

    Обе получаются как ``(G' R G)^-1``, где ``R`` — точность МНК-оценок
    приведённой формы, а ``G`` — численная производная отображения
    «структурные параметры -> приведённая форма».
    """
    p = fit.params
    lam, LAM = price_of_risk(fit)
    lam_vector = StructuralParams(
        xi=p.xi, alpha_0=p.alpha_0, drift=lam, persistence=LAM, Sigma=p.Sigma
    ).to_vector()
    return (
        asymptotic_cov(fit.param_vector, est, parameterization="P",
                       alpha_terms=alpha_terms),
        asymptotic_cov(lam_vector, est, parameterization="lambda",
                       alpha_terms=alpha_terms),
    )


# ---------------------------------------------------------------------------
# Таблицы
# ---------------------------------------------------------------------------

def factors_table(subs: dict, y1: dict, y2: dict) -> pd.DataFrame:
    """Уровень, наклон и ближний контракт в хронологическом порядке.

    Принимает уже посчитанные ``y1`` и ``y2`` — умножение на ``H1`` и ``H2``
    делается в ноутбуке один раз и здесь не повторяется.
    """
    frames = []
    for label, sub in subs.items():
        level_slope = np.stack(y1[label], axis=1).reshape(-1, 2)
        near = np.stack(y2[label], axis=1).reshape(-1)
        frames.append(pd.DataFrame({
            "день": sub.chronological_dates(),
            "месяц": np.repeat(sub.months, 4),
            "псевдонеделя": np.tile([1, 2, 3, 4], sub.n_months),
            "подвыборка": label,
            "уровень": level_slope[:, 0],
            "наклон": level_slope[:, 1],
            "ближний контракт": near,
        }))
    return pd.concat(frames, ignore_index=True)


def reduced_form_table(ols: dict) -> pd.DataFrame:
    """Коэффициенты приведённой формы: по строке на псевдонеделю каждой подвыборки."""
    rows = []
    for label, est in ols.items():
        for j in range(4):
            rows.append({
                "подвыборка": label,
                "псевдонеделя": j + 1,
                "φ уровень": est.phi[j][0, 0],
                "φ наклон": est.phi[j][1, 0],
                "Φ уровень←уровень": est.Phi[j][0, 0],
                "Φ уровень←наклон": est.Phi[j][0, 1],
                "Φ наклон←уровень": est.Phi[j][1, 0],
                "Φ наклон←наклон": est.Phi[j][1, 1],
                "sigma_e": est.sigma_e[j],
            })
    return pd.DataFrame(rows)


def specification_table(fits: dict) -> pd.DataFrame:
    """Критерий, степени свободы, p-значение и инерция факторов по подвыборкам."""
    rows = []
    for label, fit in fits.items():
        eig = np.sort(np.abs(np.linalg.eigvals(fit.params.rho)))[::-1]
        rows.append({
            "подвыборка": label,
            "критерий χ²": fit.objective,
            "степеней свободы": fit.dof,
            "p-значение": f"{stats.chi2.sf(fit.objective, fit.dof):.1e}",
            "инерция ρ": f"{eig[0]:.4f}, {eig[1]:.4f}",
        })
    return pd.DataFrame(rows)


def params_table(label: str, fit: MCSFit, est, cov_P, cov_lam, y1) -> pd.DataFrame:
    """Оценки и стандартные ошибки одной подвыборки — панели A и B таблиц 2-3."""
    p, lam, LAM = fit.params, *price_of_risk(fit)
    x = extract_factors(y1, fit.reduced_form)
    std_P, std_lam = param_std(cov_P), param_std(cov_lam)
    rows: list[dict] = []

    def add(panel: str, name: str, value: float, std: float) -> None:
        rows.append({
            "подвыборка": label, "панель": panel, "параметр": name,
            "оценка": float(value), "ст. ошибка": float(std),
            "t": float(value / std) if std > 0 else np.nan,
        })

    for i in range(2):
        add("A. структурные", f"xi_{i + 1}", p.xi[i], std_P.xi[i])
    add("A. структурные", "alpha_0", p.alpha_0, std_P.alpha_0)
    for i in range(2):
        add("A. структурные", f"c_{i + 1}", p.c[i, 0], std_P.c[i, 0])
    for j in range(2):
        for i in range(2):
            add("A. структурные", f"rho_{i + 1}{j + 1}", p.rho[i, j], std_P.rho[i, j])
    for j in range(2):
        for i in range(j, 2):
            add("A. структурные", f"Sigma_{i + 1}{j + 1}",
                p.Sigma[i, j], std_P.Sigma[i, j])
    for j in range(4):
        add("A. структурные", f"sigma_e{j + 1}", est.sigma_e[j], est.sigma_e_std[j])

    for i in range(2):
        add("B. цена риска", f"lam_{i + 1}", lam[i, 0], std_lam.lam[i, 0])
    for j in range(2):
        for i in range(2):
            add("B. цена риска", f"LAM_{i + 1}{j + 1}", LAM[i, j], std_lam.LAM[i, j])

    # Средняя цена риска за подвыборку: lam + LAM * x_bar, дельта-метод в x_bar.
    x_bar = np.asarray(x, dtype=float).mean(axis=0).reshape(-1, 1)
    mean_price = (lam + LAM @ x_bar).ravel()
    mean_std = risk_price_std(x_bar.reshape(1, 2), cov_lam).ravel()
    for i in range(2):
        add("B. цена риска", f"(lam + LAM xбар)_{i + 1}", mean_price[i], mean_std[i])

    return pd.DataFrame(rows)


def premium_table(subs: dict, y1: dict, fits: dict) -> pd.DataFrame:
    """Премия за риск по всем срочностям ``0..11`` недель.

    Премия — разница между ценой, которая была бы при нулевой плате за риск, и
    настоящей. Столбец ``0 нед.`` тождественно нулевой: в момент экспирации
    рисковать уже нечем.
    """
    frames = []
    for label, sub in subs.items():
        fit = fits[label]
        x = extract_factors(y1[label], fit.reduced_form)
        prem = risk_premium_all(x, fit.params, fit.reduced_form)
        frame = pd.DataFrame({"день": sub.chronological_dates(), "подвыборка": label})
        for n in range(prem.shape[1]):
            frame[f"{n} нед."] = prem[:, n]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
