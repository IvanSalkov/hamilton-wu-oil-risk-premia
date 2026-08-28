"""Удобная обёртка над парой ``para_ind2vec_HW4`` / ``para_vec2ind_HW4``.

Сами преобразования лежат в :mod:`functions_estimation.baseline` — там они
построчно повторяют ``.m``-файлы. Здесь только объект, с которым приятнее
работать в ноутбуках: у него есть имена полей и алиасы под обе параметризации.

Своего ``.m``-файла у модуля нет: в MATLAB роль такого объекта играет набор
переменных в Workspace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from functions_estimation.baseline.para_ind2vec_HW4 import para_ind2vec_HW4
from functions_estimation.baseline.para_vec2ind_HW4 import (
    N_FACTORS,
    N_PARAMS,
    para_vec2ind_HW4,
)

__all__ = ["StructuralParams", "N_FACTORS", "N_PARAMS"]


@dataclass
class StructuralParams:
    """Структурные параметры модели.

    Attributes
    ----------
    xi : (2,) собственные значения ``rho^Q``. Нормировка Joslin-Singleton-Zhu:
        задав ``xi``, ``Sigma`` и ``alpha_0``, получаем ``rho^Q``, ``c^Q`` и все
        ``(alpha_n, beta_n)``.
    alpha_0 : скаляр, константа в цене контракта нулевой срочности.
    drift : (2, 1) вектор ``c`` из VAR (3) — либо ``lam`` в лямбда-параметризации.
    persistence : (2, 2) матрица ``rho`` — либо ``LAM``.
    Sigma : (2, 2) нижняя треугольная; ``Sigma @ Sigma.T`` — ковариация шоков.
    """

    xi: np.ndarray
    alpha_0: float
    drift: np.ndarray
    persistence: np.ndarray
    Sigma: np.ndarray

    # --- алиасы, чтобы код читался по-разному в двух параметризациях ---
    @property
    def c(self) -> np.ndarray:
        """Синоним :attr:`drift` для P-параметризации."""
        return self.drift

    @property
    def rho(self) -> np.ndarray:
        """Синоним :attr:`persistence` для P-параметризации."""
        return self.persistence

    @property
    def lam(self) -> np.ndarray:
        """Синоним :attr:`drift` для лямбда-параметризации (цена риска)."""
        return self.drift

    @property
    def LAM(self) -> np.ndarray:
        """Синоним :attr:`persistence` для лямбда-параметризации."""
        return self.persistence

    def to_vector(self) -> np.ndarray:
        """Упаковать в плоский вектор длины 12."""
        return para_ind2vec_HW4(
            self.xi, self.alpha_0, self.drift, self.persistence, self.Sigma
        )

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "StructuralParams":
        """Распаковать плоский вектор длины 12."""
        xi, alpha_0, drift, persistence, Sigma = para_vec2ind_HW4(v)
        return cls(
            xi=xi, alpha_0=alpha_0, drift=drift, persistence=persistence, Sigma=Sigma
        )
