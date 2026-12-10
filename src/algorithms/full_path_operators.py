"""Amostragem, cruzamento e mutação de rotas completas."""

from collections.abc import Callable
from random import Random
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_cdt

from src.environment.grid import OBSTACLES, Grid, Point
from src.pathfinding.astar import astar

from .path_problem import Route, obstacle_penalties

CLEARANCE_WEIGHTS = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0)


class RouteSearch:
    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.penalties = obstacle_penalties(grid)
        free = np.array([[symbol not in OBSTACLES for symbol in row] for row in grid.rows])
        if free.all():
            self.search_penalties = np.full(free.shape, 1.0 / max(free.shape))
        else:
            self.search_penalties = 1.0 / np.maximum(distance_transform_cdt(free, metric="taxicab"), 1)
        self.calls = 0
        self.seconds = 0.0

    def shortest(self, start: Point, goal: Point) -> Route | None:
        return self._search(start, goal)

    def weighted(self, start: Point, goal: Point, weight: float, noise: float, rng: Random) -> Route | None:
        if not weight and not noise:
            return self.shortest(start, goal)

        def extra_cost(point: Point) -> float:
            x, y = point
            return weight * float(self.search_penalties[y, x]) + (rng.random() * noise if noise else 0.0)

        return self._search(start, goal, extra_cost)

    def _search(
        self, start: Point, goal: Point, extra_cost: Callable[[Point], float] | None = None,
    ) -> Route | None:
        self.calls += 1
        started = perf_counter()
        path = astar(self.grid, start, goal, extra_cost=extra_cost)
        self.seconds += perf_counter() - started
        return tuple(path) if path is not None else None


def sample_routes(
    search: RouteSearch, baseline: Route, count: int, rng: Random, *, extra_noise: float = 0,
) -> list[Route]:
    routes = []
    for index in range(count):
        if index < len(CLEARANCE_WEIGHTS):
            weight, noise = CLEARANCE_WEIGHTS[index], rng.uniform(0, 0.25)
        else:
            weight, noise = rng.uniform(0, 25), rng.uniform(0.2, 2)
        routes.append(search.weighted(baseline[0], baseline[-1], weight, noise + extra_noise, rng) or baseline)
    return routes


def remove_loops(path: Route) -> Route:
    route: list[Point] = []
    indices: dict[Point, int] = {}
    for point in path:
        if point in indices:
            cut = indices[point] + 1
            for removed in route[cut:]:
                del indices[removed]
            del route[cut:]
        else:
            indices[point] = len(route)
            route.append(point)
    return tuple(route)


def crossover(
    first: Route, second: Route, search: RouteSearch, rng: Random, *, coincident_only: bool = False,
) -> tuple[Route, Route]:
    if min(len(first), len(second)) <= 2:
        return first, second
    second_indices = {point: i for i, point in enumerate(second[1:-1], start=1)}
    common = [(i, second_indices[point]) for i, point in enumerate(first[1:-1], start=1)
              if point in second_indices]
    if common:
        i, j = rng.choice(common)
        return remove_loops(first[:i] + second[j:]), remove_loops(second[:j] + first[i:])
    if coincident_only:
        return first, second

    i = rng.randrange(1, len(first) - 1)
    j = rng.randrange(1, len(second) - 1)
    outward = search.weighted(first[i], second[j], rng.uniform(0, 5), 0, rng)
    inward = search.weighted(second[j], first[i], rng.uniform(0, 5), 0, rng)
    return (
        remove_loops(first[:i] + outward + second[j + 1:]) if outward is not None else first,
        remove_loops(second[:j] + inward + first[i + 1:]) if inward is not None else second,
    )


def mutate(path: Route, search: RouteSearch, rng: Random, *, noise_only: bool = False) -> Route:
    if len(path) <= 3:
        return path
    span = rng.randint(2, min(len(path) - 1, max(6, len(path) // 3)))
    i = rng.randrange(len(path) - span)
    j = i + span
    if not (search.grid.is_traversable(path[i]) and search.grid.is_traversable(path[j])):
        traversable = [idx for idx, point in enumerate(path) if search.grid.is_traversable(point)]
        if len(traversable) < 2:
            return path
        pos = rng.randrange(len(traversable) - 1)
        max_end = min(len(traversable) - 1, pos + max(2, len(traversable) // 3))
        end = rng.randint(pos + 1, max_end)
        i, j = traversable[pos], traversable[end]
    mode = rng.random() if not noise_only else 1.0
    if noise_only:
        weight, noise = 0.0, rng.uniform(0.5, 2.5)
    elif mode < 0.35:
        weight, noise = 0.0, 0.0
    elif mode < 0.70:
        weight, noise = rng.uniform(1, 20), rng.uniform(0, 0.5)
    else:
        weight, noise = rng.uniform(0, 8), rng.uniform(0.5, 2.5)
    segment = search.weighted(path[i], path[j], weight, noise, rng)
    return remove_loops(path[:i] + segment + path[j + 1:]) if segment is not None else path
