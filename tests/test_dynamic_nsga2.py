from dataclasses import asdict

import pytest

from src.algorithms.full_path_nsga2 import run_full_path
from src.algorithms.path_problem import evaluate_route, obstacle_penalties
from src.algorithms.response import AdaptiveRestart, ContinuousResponse, FixedRestart, ResponseStrategy
from src.algorithms.run_metrics import candidate_counts
from src.environment.dynamic import ChangeSpec, DynamicEnvironment
from src.environment.grid import Grid
from src.environment.movingai import load_map
from src.main import DEMO_DIR
from src.pathfinding.path import validate_path


@pytest.mark.parametrize("strategy", [ContinuousResponse(), FixedRestart(), AdaptiveRestart()])
def test_dynamic_run_refreshes_objectives_and_is_reproducible(
    strategy: ResponseStrategy,
) -> None:
    grid = load_map(DEMO_DIR / "demo.map")
    start, goal = (1, 1), (10, 2)
    plan = DynamicEnvironment.generate(grid, start, goal, [
        ChangeSpec(2, "add", "moderada"), ChangeSpec(3, "toggle", "forte", (2, 1, 10, 7))
    ], seed=123)
    first, metrics = run_full_path(plan, population=20, generations=5, seed=42, strategy=strategy,
                                   record_fronts=True)
    second, repeated = run_full_path(plan, population=20, generations=5, seed=42, strategy=strategy,
                                      record_fronts=True)
    assert first.history == second.history and first.front == second.front
    timings = {"processing_seconds", "repair_seconds"}
    assert [{k: v for k, v in asdict(m).items() if k not in timings} for m in metrics] == [
        {k: v for k, v in asdict(m).items() if k not in timings} for m in repeated
    ]
    assert [m.reevaluated for m in metrics] == [20 - m.blocked_population_routes for m in metrics]
    assert all(m.replaced_individuals + m.offspring_budget == 20 for m in metrics)
    assert [new for new, _ in candidate_counts(first.history, metrics, 20, "teste")] == [20] * 5
    assert all(h.population == 20 for h in first.history)
    assert first.front_history == second.front_history and first.front_history is not None
    snapshots = [grid, plan.changes[0].after, *([plan.changes[-1].after] * 3)]
    for snapshot, front in zip(snapshots, first.front_history, strict=True):
        penalties = obstacle_penalties(snapshot)
        assert front
        for solution in front:
            assert validate_path(snapshot, solution.route, start, goal)
            assert solution.objectives == evaluate_route(solution.route, penalties)


@pytest.mark.parametrize("strategy", [ContinuousResponse(), FixedRestart(), AdaptiveRestart()])
def test_noop_change_does_not_affect_evolution(strategy: ResponseStrategy) -> None:
    grid = Grid(("." * 30,))
    start, goal = (0, 0), (29, 0)
    plan = DynamicEnvironment.generate(grid, start, goal, [ChangeSpec(2, "add", "forte")], 0)
    dynamic, metrics = run_full_path(plan, population=6, generations=3, strategy=strategy)
    static, _ = run_full_path(DynamicEnvironment(grid, start, goal, 0, ()), population=6, generations=3)
    assert metrics[0].reevaluated == 0
    assert metrics[0].replaced_individuals == 0
    assert dynamic.history == static.history and dynamic.front == static.front
