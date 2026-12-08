"""Execução do NSGA-II e acompanhamento das soluções por geração."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.core.callback import Callback
from pymoo.core.population import Population
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from .path_problem import Objectives, PathProblem, Route
from .waypoint_operators import (
    HybridSampling,
    RouteMating,
    WaypointCrossover,
    WaypointMutation,
)


@dataclass(frozen=True, slots=True)
class Solution:
    chromosome: tuple[int, ...]
    route: Route
    objectives: Objectives


@dataclass(frozen=True, slots=True)
class Generation:
    generation: int
    population: int
    feasible_population: int
    unique_population_routes: int
    duplicate_population_routes: int
    route_diversity: float
    evaluations: int
    astar_calls: int
    feasible_evaluations: int
    unique_evaluated_routes: int
    duplicate_evaluated_routes: int
    new_evaluated_routes: int
    pareto_routes: int
    f1_min: float | None
    f2_min: float | None
    f3_min: float | None
    f1_mean: float | None
    f2_mean: float | None
    f3_mean: float | None


def nondominated(solutions: Sequence[Solution]) -> list[Solution]:
    if not solutions:
        return []
    objectives = np.asarray([solution.objectives for solution in solutions])
    indices = NonDominatedSorting().do(objectives, only_non_dominated_front=True)
    return [solutions[index] for index in indices]


class RunMonitor(Callback):
    def __init__(self, problem: PathProblem, *, record_fronts: bool = False) -> None:
        super().__init__()
        self.problem = problem
        self.front: list[Solution] = []
        self.history: list[Generation] = []
        self.front_history: list[tuple[Solution, ...]] | None = [] if record_fronts else None
        self.seen_routes: set[Route] = set()
        self.feasible_evaluations = 0
        self.previous_unique_routes = 0
        self.previous_astar_calls = 0
        self.new_routes = 0

    def reset_environment(self, previous_decoder_calls: int) -> None:
        self.previous_unique_routes += len(self.seen_routes)
        self.previous_astar_calls += previous_decoder_calls
        self.seen_routes.clear()
        self.front.clear()

    def record_evaluations(self, evaluated: Population) -> None:
        new_solutions = []
        for chromosome in evaluated.get("X"):
            route = self.problem.decoder.decode(chromosome)
            if route is None:
                continue
            self.feasible_evaluations += 1
            if route not in self.seen_routes:
                self.seen_routes.add(route)
                new_solutions.append(
                    Solution(tuple(map(int, chromosome)), route, self.problem.objectives(route))
                )
        self.front = nondominated([*self.front, *new_solutions])
        self.new_routes += len(new_solutions)

    def notify(self, algorithm: NSGA2) -> None:
        self.record_evaluations(algorithm.off)
        population = algorithm.pop
        feasible = population[population.get("FEAS").ravel()]
        population_routes = {self.problem.decoder.decode(x) for x in feasible.get("X")}
        viable = len(feasible)
        distinct = len(population_routes)
        unique_evaluated = self.previous_unique_routes + len(self.seen_routes)
        f1_min = f2_min = f3_min = f1_mean = f2_mean = f3_mean = None
        if viable:
            objectives = feasible.get("F")
            f1_min, f2_min, f3_min = objectives.min(axis=0).tolist()
            f1_mean, f2_mean, f3_mean = objectives.mean(axis=0).tolist()
        self.history.append(Generation(
            generation=algorithm.n_gen,
            population=len(population),
            feasible_population=viable,
            unique_population_routes=distinct,
            duplicate_population_routes=viable - distinct,
            route_diversity=distinct / viable if viable else 0.0,
            evaluations=algorithm.evaluator.n_eval,
            astar_calls=self.previous_astar_calls + self.problem.decoder.astar_calls,
            feasible_evaluations=self.feasible_evaluations,
            unique_evaluated_routes=unique_evaluated,
            duplicate_evaluated_routes=self.feasible_evaluations - unique_evaluated,
            new_evaluated_routes=self.new_routes,
            pareto_routes=len(self.front),
            f1_min=f1_min, f2_min=f2_min, f3_min=f3_min,
            f1_mean=f1_mean, f2_mean=f2_mean, f3_mean=f3_mean,
        ))
        if self.front_history is not None:
            self.front_history.append(tuple(self.front))
        self.new_routes = 0

    def sort_front(self) -> None:
        self.front.sort(key=lambda solution: (solution.objectives, solution.route))


def make_nsga2(population: int, monitor: RunMonitor) -> NSGA2:
    mating = RouteMating(
        TournamentSelection(func_comp=binary_tournament),
        WaypointCrossover(),
        WaypointMutation(),
    )
    return NSGA2(
        pop_size=population,
        sampling=HybridSampling(),
        mating=mating,
        eliminate_duplicates=False,
        callback=monitor,
    )


def run_nsga2(
    problem: PathProblem, population: int = 40, generations: int = 30, seed: int = 42
) -> RunMonitor:
    if population < 2 or generations < 1 or seed < 0:
        raise ValueError("population deve ser ≥ 2, generations ≥ 1 e seed ≥ 0")
    monitor = RunMonitor(problem)
    algorithm = make_nsga2(population, monitor)
    minimize(problem, algorithm, ("n_gen", generations), seed=seed, copy_algorithm=False)
    monitor.sort_front()
    return monitor
