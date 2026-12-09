"""Decodificação por A* e problema multiobjetivo para o pymoo."""

from collections.abc import Sequence
from functools import cached_property, lru_cache
from itertools import pairwise
from math import fsum
from time import perf_counter
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pymoo.core.problem import ElementwiseProblem
from scipy.ndimage import distance_transform_edt

from src.environment.grid import OBSTACLES, Grid, Point
from src.pathfinding.astar import astar
from src.pathfinding.path import path_length, validate_path

WAYPOINT_COUNT = 3
Route: TypeAlias = tuple[Point, ...]
Objectives: TypeAlias = tuple[float, float, float]
DIRECTIONS = {
    direction: index
    for index, direction in enumerate(
        ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    )
}


class RouteDecoder:
    def __init__(self, grid: Grid, start: Point, goal: Point) -> None:
        self.grid = grid
        self.start = start
        self.goal = goal
        self._cached_segment = lru_cache(maxsize=8192)(self._segment)
        self._cached_route = lru_cache(maxsize=8192)(self._route)
        self.astar_calls = 0
        started = perf_counter()
        baseline = self._cached_segment(start, goal)
        self.decode_seconds = perf_counter() - started
        if baseline is None:
            raise ValueError("origem e destino estão desconectados")
        self.baseline = baseline

    @cached_property
    def connected_points(self) -> list[Point]:
        points = [self.start]
        visited = set(points)
        for point in points:
            for neighbor in self.grid.neighbors(point):
                if neighbor not in visited:
                    visited.add(neighbor)
                    points.append(neighbor)
        return points

    def decode(self, chromosome: ArrayLike) -> Route | None:
        started = perf_counter()
        try:
            values = np.asarray(chromosome)
            if values.shape != (2 * WAYPOINT_COUNT,) or values.dtype.kind not in "iuf":
                return None
            if not np.all(np.isfinite(values)) or not np.all(values == np.trunc(values)):
                return None
            waypoints = tuple((int(x), int(y)) for x, y in values.reshape(-1, 2))
            return self._cached_route(waypoints)
        finally:
            self.decode_seconds += perf_counter() - started

    def _segment(self, start: Point, goal: Point) -> Route | None:
        self.astar_calls += 1
        path = astar(self.grid, start, goal)
        return tuple(path) if path is not None else None

    def _route(self, waypoints: tuple[Point, ...]) -> Route | None:
        if not all(self.grid.is_traversable(point) for point in waypoints):
            return None
        path = [self.start]
        for start, goal in pairwise((self.start, *waypoints, self.goal)):
            segment = self._cached_segment(start, goal)
            if segment is None:
                return None
            path.extend(segment[1:])
        if len(set(path)) != len(path) or not validate_path(self.grid, path, self.start, self.goal):
            return None
        return tuple(path)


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


class PathProblem(ElementwiseProblem):
    def __init__(self, grid: Grid, start: Point, goal: Point) -> None:
        super().__init__(
            n_var=2 * WAYPOINT_COUNT,
            n_obj=3,
            n_ieq_constr=1,
            xl=np.zeros(2 * WAYPOINT_COUNT, dtype=int),
            xu=np.tile((grid.width - 1, grid.height - 1), WAYPOINT_COUNT),
            vtype=int,
        )
        self.decoder = RouteDecoder(grid, start, goal)
        self.penalties = obstacle_penalties(grid)
        self.objectives = lru_cache(maxsize=8192)(self._objectives)

    def update_grid(self, grid: Grid) -> None:
        old = self.decoder
        if (grid.width, grid.height) != (old.grid.width, old.grid.height):
            raise ValueError("o tamanho da grade deve permanecer fixo durante a evolução")
        decoder = RouteDecoder(grid, old.start, old.goal)
        penalties = obstacle_penalties(grid)
        self.decoder, self.penalties = decoder, penalties
        self.objectives.cache_clear()

    def _objectives(self, route: Route) -> Objectives:
        return evaluate_route(route, self.penalties)

    def _evaluate(self, x: NDArray[np.int_], out: dict[str, Any], **kwargs: Any) -> None:
        route = self.decoder.decode(x)
        if route is None:
            out["F"], out["G"] = (np.inf, np.inf, np.inf), (1.0,)
        else:
            out["F"], out["G"] = self.objectives(route), (0.0,)
