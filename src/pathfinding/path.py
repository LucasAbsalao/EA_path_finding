"""Verificação de rotas e custos geométricos."""

from collections.abc import Sequence
from itertools import pairwise
from math import fsum, sqrt

from src.environment.grid import Grid, Point

DIAGONAL_COST = sqrt(2)


def step_length(origin: Point, destination: Point) -> float:
    dx = abs(destination[0] - origin[0])
    dy = abs(destination[1] - origin[1])
    if max(dx, dy) != 1:
        raise ValueError(f"passo entre células não adjacentes: {origin} -> {destination}")
    return DIAGONAL_COST if dx and dy else 1.0


def path_length(path: Sequence[Point]) -> float:
    """Soma os custos de uma rota não vazia, independentemente do terreno."""
    if not path:
        raise ValueError("o caminho está vazio")
    return fsum(step_length(origin, destination) for origin, destination in pairwise(path))


def validate_path(grid: Grid, path: Sequence[Point], start: Point, goal: Point) -> bool:
    """Confere os extremos e a legalidade de cada passo."""
    return (
        bool(path)
        and path[0] == start
        and path[-1] == goal
        and grid.is_traversable(start)
        and all(grid.can_step(origin, destination) for origin, destination in pairwise(path))
    )


def path_violation(grid: Grid, path: Sequence[Point], start: Point, goal: Point) -> int:
    """Conta quantos passos violam o mapa; retorna 0 se e somente se a rota for válida."""
    if not path or path[0] != start or path[-1] != goal or not grid.is_traversable(start):
        return max(len(path), 1)
    return sum(1 for origin, destination in pairwise(path) if not grid.can_step(origin, destination))
