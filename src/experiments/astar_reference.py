"""Referência A* compartilhada pelas execuções de um cenário."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose
from time import perf_counter

from src.algorithms.path_problem import Objectives, Route, evaluate_route, obstacle_penalties
from src.algorithms.run_metrics import Solution
from src.environment.dynamic import DynamicEnvironment
from src.pathfinding.astar import SearchStats, astar

from .metrics import HypervolumeScale
from .validation import REFERENCE_ABS_TOLERANCE


@dataclass(frozen=True, slots=True)
class AStarReference:
    generation: int
    route: Route
    objectives: Objectives
    hypervolume: float
    search_seconds: float
    nodes_expanded: int
    movingai_optimal_length: float | None
    movingai_match: bool | None


def build_references(
    environment: DynamicEnvironment, scale: HypervolumeScale, optimal_length: float,
) -> tuple[AStarReference, ...]:
    snapshots = [(1, environment.initial)]
    snapshots.extend((event.spec.generation, event.after) for event in environment.changes if event.edits)
    references = []
    for generation, grid in snapshots:
        stats = SearchStats()
        started = perf_counter()
        path = astar(grid, environment.start, environment.goal, stats=stats)
        elapsed = perf_counter() - started
        if path is None:
            raise ValueError(f"sem rota A* para o cenário na geração {generation}")
        route = tuple(path)
        objectives = evaluate_route(route, obstacle_penalties(grid))
        expected = optimal_length if generation == 1 else None
        match = None if expected is None else isclose(
            objectives[0], expected, rel_tol=0.0, abs_tol=REFERENCE_ABS_TOLERANCE,
        )
        references.append(AStarReference(
            generation, route, objectives, scale.measure([objectives]),
            elapsed, stats.nodes_expanded, expected, match,
        ))
    return tuple(references)


@dataclass(frozen=True, slots=True)
class FrontComparison:
    minimum_length: float | None = None
    length_delta: float | None = None
    best_smoothness_turns: float | None = None
    best_smoothness_reduction_pct: float | None = None
    best_smoothness_length_delta: float | None = None
    best_clearance_penalty: float | None = None
    best_clearance_reduction_pct: float | None = None
    best_clearance_length_delta: float | None = None
    dominates: bool = False


def compare_front(front: Sequence[Solution], reference: AStarReference) -> FrontComparison:
    if not front:
        return FrontComparison()
    length, exposure, turns = reference.objectives
    shortest = min(solution.objectives[0] for solution in front)
    smoothest = min((s.objectives for s in front), key=lambda f: (f[2], f[0], f[1]))
    safest = min((s.objectives for s in front), key=lambda f: (f[1], f[0], f[2]))
    dominates = any(
        all(value <= baseline + 1e-9 for value, baseline in zip(s.objectives, reference.objectives))
        and any(value < baseline - 1e-9 for value, baseline in zip(s.objectives, reference.objectives))
        for s in front
    )
    return FrontComparison(
        minimum_length=shortest,
        length_delta=shortest - length,
        best_smoothness_turns=smoothest[2],
        best_smoothness_reduction_pct=100 * (turns - smoothest[2]) / turns if turns else None,
        best_smoothness_length_delta=smoothest[0] - length,
        best_clearance_penalty=safest[1],
        best_clearance_reduction_pct=100 * (exposure - safest[1]) / exposure if exposure else None,
        best_clearance_length_delta=safest[0] - length,
        dominates=dominates,
    )
