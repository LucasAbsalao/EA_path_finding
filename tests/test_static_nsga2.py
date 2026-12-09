from math import sqrt

import pytest

from src.algorithms.full_path_nsga2 import run_full_path
from src.algorithms.path_problem import evaluate_route, obstacle_penalties
from src.algorithms.run_metrics import Solution, nondominated
from src.environment.dynamic import DynamicEnvironment
from src.environment.grid import Grid
from src.environment.movingai import load_map
from src.main import DEMO_DIR
from src.pathfinding.path import validate_path


def test_disconnected_endpoints_rejected() -> None:
    with pytest.raises(ValueError, match="desconectados"):
        run_full_path(DynamicEnvironment(Grid((".T.",)), (0, 0), (2, 0), 0, ()))


def test_evaluate_known_routes() -> None:
    penalties = obstacle_penalties(Grid(("T...", "....", "....")))
    straight = ((0, 1), (1, 1), (2, 1))
    diagonal_and_turn = ((0, 1), (1, 2), (2, 2))

    assert evaluate_route(straight, penalties) == pytest.approx(
        (2.0, (1 / 2 + 1 / (1 + sqrt(2)) + 1 / (1 + sqrt(5))) / 3, 0.0)
    )
    assert evaluate_route(diagonal_and_turn, penalties) == pytest.approx(
        (1 + sqrt(2), (1 / 2 + 1 / (1 + sqrt(5)) + 1 / (1 + sqrt(8))) / 3, 1.0)
    )
    assert evaluate_route(((0, 0),), obstacle_penalties(Grid((".",)))) == (0.0, 0.0, 0.0)


def test_dominance_uses_all_three_minimization_objectives() -> None:
    values = [
        (1.0, 4.0, 2.0), (2.0, 3.0, 1.0), (1.0, 5.0, 2.0),
        (1.0, 4.0, 3.0), (3.0, 3.0, 1.0), (1.0, 4.0, 2.0),
    ]
    solutions = [Solution(((i, 0),), value) for i, value in enumerate(values)]

    assert nondominated(solutions) == [solutions[0], solutions[1], solutions[5]]


def test_seed_reproduces_evolution_and_preserves_valid_archive() -> None:
    grid = load_map(DEMO_DIR / "demo.map")
    start, goal = (1, 1), (10, 2)
    environment = DynamicEnvironment(grid, start, goal, 0, ())
    initial, _ = run_full_path(environment, generations=1, seed=42)
    evolved, _ = run_full_path(environment, generations=8, seed=42)
    repeated, _ = run_full_path(environment, generations=8, seed=42)

    assert evolved.history == repeated.history
    assert evolved.front == repeated.front
    assert evolved.history[0] == initial.history[0]
    assert evolved.history[-1].generation == 8
    assert evolved.history[-1].evaluations == 320
    assert evolved.history[-1].unique_evaluated_routes > initial.history[0].unique_evaluated_routes
    assert all(validate_path(grid, solution.route, start, goal) for solution in evolved.front)
    assert len({solution.route for solution in evolved.front}) == len(evolved.front)
    assert all(len(set(solution.route)) == len(solution.route) for solution in evolved.front)
    for i in range(3):
        assert min(s.objectives[i] for s in evolved.front) <= min(s.objectives[i] for s in initial.front)


def test_small_search_space_keeps_population_and_counts_duplicates() -> None:
    environment = DynamicEnvironment(Grid(("..",)), (0, 0), (1, 0), 0, ())
    run, _ = run_full_path(environment, population=6, generations=4)

    assert len(run.front) == 1
    assert len(run.history) == 4
    assert run.history[-1].feasible_population == 6
    assert run.history[-1].duplicate_population_routes == 5
    assert run.history[-1].route_diversity == pytest.approx(1 / 6)
