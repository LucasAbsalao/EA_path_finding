"""Soluções, frentes e métricas das execuções do NSGA-II."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from .path_problem import Objectives, Route


@dataclass(frozen=True, slots=True)
class Solution:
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
    auxiliary_evaluations: int = 0


def nondominated(solutions: Sequence[Solution]) -> list[Solution]:
    if not solutions:
        return []
    objectives = np.asarray([solution.objectives for solution in solutions])
    indices = NonDominatedSorting().do(objectives, only_non_dominated_front=True)
    return [solutions[index] for index in indices]


@dataclass(frozen=True, slots=True)
class ChangeMetrics:
    generation: int
    action: str
    intensity: str
    candidate_cells: int
    target_cells: int
    changed_obstacles: int
    added_obstacles: int
    removed_obstacles: int
    actual_cell_fraction: float
    old_distinct_routes: int
    blocked_old_routes: int
    blocked_old_route_rate: float | None
    old_front_routes: int
    blocked_front_routes: int
    front_impact: float
    replacement_rate: float
    replaced_individuals: int
    actual_replacement_rate: float
    offspring_budget: int
    reevaluated: int
    feasible_solutions: int
    population_size: int
    repair_seconds: float
    repair_astar_calls: int
    processing_seconds: float
    old_population_routes: int | None = None
    blocked_population_routes: int | None = None
    replacement_impact: float | None = None
    reference_candidates: int = 0


def candidate_counts(
    history: Sequence[Generation], changes: Sequence[ChangeMetrics], quota: int | None, run_id: str,
) -> list[tuple[int, int]]:
    by_generation = {change.generation: change.reevaluated for change in changes}
    counts = []
    previous = 0
    for point in history:
        reevaluated = by_generation.get(point.generation, 0)
        new = point.evaluations - previous - reevaluated
        if quota is not None and new != quota:
            raise RuntimeError(f"{run_id}: cota de novos candidatos divergente na geração {point.generation}")
        counts.append((new, reevaluated))
        previous = point.evaluations
    return counts
