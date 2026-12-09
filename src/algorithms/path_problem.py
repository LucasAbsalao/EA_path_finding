"""Objetivos compartilhados pelo NSGA-II e pela rota de referência A*."""

from collections.abc import Sequence
from itertools import pairwise
from math import fsum
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from src.environment.grid import OBSTACLES, Grid, Point
from src.pathfinding.path import path_length

Route: TypeAlias = tuple[Point, ...]
Objectives: TypeAlias = tuple[float, float, float]
DIRECTIONS = {
    direction: index
    for index, direction in enumerate(
        ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    )
}


def obstacle_penalties(grid: Grid) -> NDArray[np.float64]:
    """Constrói a matriz 1 / (1 + distância euclidiana ao obstáculo mais próximo)."""
    free = np.array([[symbol not in OBSTACLES for symbol in row] for row in grid.rows])
    if free.all():
        return np.zeros(free.shape)
    return 1.0 / (1.0 + distance_transform_edt(free))


def evaluate_route(route: Sequence[Point], penalties: NDArray[np.float64]) -> Objectives:
    """Avalia uma rota previamente validada."""
    length = path_length(route)
    exposure = fsum(float(penalties[y, x]) for x, y in route) / len(route)
    directions = [DIRECTIONS[bx - ax, by - ay] for (ax, ay), (bx, by) in pairwise(route)]
    turns = sum(min(abs(first - second), 8 - abs(first - second))
                for first, second in pairwise(directions))
    return length, exposure, float(turns)
