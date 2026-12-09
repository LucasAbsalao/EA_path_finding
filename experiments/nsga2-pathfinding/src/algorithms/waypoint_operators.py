"""Amostragem e operadores evolutivos para os pares inteiros (x, y)."""

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray
from pymoo.core.crossover import Crossover
from pymoo.core.mating import Mating
from pymoo.core.mutation import Mutation
from pymoo.core.population import Population
from pymoo.core.sampling import Sampling

from .path_problem import WAYPOINT_COUNT, PathProblem


def prefer_distinct(
    problem: PathProblem,
    candidates: NDArray[np.int_],
    count: int,
    existing: Iterable[NDArray[np.int_]] = (),
) -> list[int]:
    chromosomes = set()
    routes = set()
    for x in existing:
        chromosomes.add(tuple(x))
        routes.add(problem.decoder.decode(x))

    new_routes: list[int] = []
    new_chromosomes: list[int] = []
    duplicates: list[int] = []
    infeasible: list[int] = []
    for index, x in enumerate(candidates):
        chromosome = tuple(x)
        route = problem.decoder.decode(x)
        if route is None:
            infeasible.append(index)
        elif route not in routes:
            new_routes.append(index)
            routes.add(route)
            if len(new_routes) == count:
                return new_routes
        elif chromosome not in chromosomes:
            new_chromosomes.append(index)
        else:
            duplicates.append(index)
        chromosomes.add(chromosome)

    return (new_routes + new_chromosomes + duplicates + infeasible)[:count]


class HybridSampling(Sampling):
    def _do(
        self, problem: PathProblem, n_samples: int, *, random_state: Generator,
        existing: Iterable[NDArray[np.int_]] = (), **kwargs: Any,
    ) -> NDArray[np.int_]:
        baseline = problem.decoder.baseline
        connected = np.asarray(problem.decoder.connected_points, dtype=int)
        anchors = tuple(baseline[(len(baseline) - 1) * i // (WAYPOINT_COUNT + 1)]
                        for i in range(1, WAYPOINT_COUNT + 1))
        candidates = [np.asarray(anchors)]
        sx, sy = problem.decoder.start
        gx, gy = problem.decoder.goal
        direction = np.array((gx - sx, gy - sy))

        # Escolhe os pontos da rota A* em ordem crescente para preservar a direção.
        for _ in range(2 * n_samples):
            indices = np.sort(random_state.integers(len(baseline), size=WAYPOINT_COUNT))
            candidates.append(np.asarray([baseline[i] for i in indices]))
            points = connected[random_state.integers(len(connected), size=WAYPOINT_COUNT)]
            candidates.append(points[np.argsort(points @ direction, kind="stable")])

        chromosomes = np.asarray(candidates).reshape(-1, problem.n_var)
        return chromosomes[prefer_distinct(problem, chromosomes, n_samples, existing)]


class WaypointCrossover(Crossover):
    def __init__(self) -> None:
        super().__init__(n_parents=2, n_offsprings=2, prob=0.9)

    def _do(
        self, problem: PathProblem, x: NDArray[np.int_], *,
        random_state: Generator, **kwargs: Any,
    ) -> NDArray[np.int_]:
        parents = x.reshape(2, -1, WAYPOINT_COUNT, 2)
        swap = random_state.random(parents.shape[1:3]) < 0.5
        return np.where(swap[None, :, :, None], parents[::-1], parents).reshape(x.shape)


class WaypointMutation(Mutation):
    def __init__(self) -> None:
        super().__init__(prob=1.0)

    def _do(
        self, problem: PathProblem, x: NDArray[np.int_], *,
        random_state: Generator, **kwargs: Any,
    ) -> NDArray[np.int_]:
        children = x.copy().reshape(-1, WAYPOINT_COUNT, 2)
        changed = random_state.random(children.shape[:2]) < 1.0 / WAYPOINT_COUNT
        connected = problem.decoder.connected_points
        for row, column in np.argwhere(changed):
            px, py = children[row, column]
            nearby = tuple(problem.decoder.grid.neighbors((int(px), int(py))))
            choices = nearby if nearby and random_state.random() < 0.75 else connected
            children[row, column] = choices[random_state.integers(len(choices))]
        return children.reshape(x.shape)


class RouteMating(Mating):
    def _do(
        self, problem: PathProblem, pop: Population, n_offsprings: int, *,
        random_state: Generator, **kwargs: Any,
    ) -> Population:
        candidates = super()._do(
            problem, pop, 2 * n_offsprings, random_state=random_state, **kwargs
        )
        keep = prefer_distinct(problem, candidates.get("X"), n_offsprings, pop.get("X"))
        return candidates[keep]
