"""Hipervolume com escala fixada pelas restrições da grade."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt

import numpy as np
from pymoo.indicators.hv import HV

from src.algorithms.path_problem import Objectives
from src.environment.grid import Grid


@dataclass(frozen=True, slots=True)
class HypervolumeScale:
    upper: Objectives
    reference: Objectives = (1.1, 1.1, 1.1)

    @classmethod
    def from_grid(cls, grid: Grid) -> "HypervolumeScale":
        cells = grid.width * grid.height
        return cls((sqrt(2) * max(1, cells - 1), 0.5, 4.0 * max(1, cells - 2)))

    def measure(self, points: Sequence[Objectives]) -> float:
        if not points:
            return 0.0
        normalized = np.asarray(points, dtype=float) / self.upper
        if not np.all(np.isfinite(normalized) & (normalized >= 0) & (normalized <= 1 + 1e-12)):
            raise ValueError("objetivos fora dos limites analíticos do hipervolume")
        return float(HV(ref_point=np.asarray(self.reference))(normalized))
