from math import sqrt

import numpy as np
import pytest

from src.algorithms.path_problem import PathProblem, evaluate_route, obstacle_penalties
from src.algorithms.static_nsga2 import Solution, nondominated, run_nsga2
from src.algorithms.waypoint_operators import prefer_distinct
from src.environment.grid import Grid
from src.environment.movingai import load_map
from src.main import DEMO_DIR
from src.pathfinding.path import validate_path


def test_decode_respects_waypoints_in_order_and_terrain() -> None:
    grid = Grid(("...T..", "......", "......"))
    start, goal = (0, 0), (5, 0)
    problem = PathProblem(grid, start, goal)
    waypoints = ((1, 1), (2, 1), (4, 1))

    route = problem.decoder.decode([1, 1, 2, 1, 4, 1])

    assert problem.n_var == 6
    assert route is not None and validate_path(grid, route, start, goal)
    assert [point for point in route if point in waypoints] == list(waypoints)
    assert len(set(route)) == len(route)


@pytest.mark.parametrize(
    "chromosome",
    [
        [1, 0, 2, 0, 2, 0],  # árvore
        [0, 0, 2, 2, 2, 0],  # água isolada do solo
        [2, 0, 0, 0, 0, 0],  # percurso com retorno à origem
        [0, 0, 3, 0, 2, 0],  # coordenada fora da grade
        [0, 0, 0.5, 1, 2, 0],
        [0, 0, np.nan, 1, 2, 0],
    ],
)
def test_infeasible_chromosome_has_positive_violation(chromosome: list[float]) -> None:
    problem = PathProblem(Grid((".T.", "...", "TTW")), (0, 0), (2, 0))

    objectives, constraints = problem.evaluate(np.asarray(chromosome), return_values_of=["F", "G"])

    assert problem.decoder.decode(chromosome) is None
    assert constraints.tolist() == [1.0]
    assert np.isposinf(objectives).all()


def test_disconnected_endpoints_rejected() -> None:
    with pytest.raises(ValueError, match="desconectados"):
        PathProblem(Grid((".T.",)), (0, 0), (2, 0))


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
    solutions = [Solution((), ((i, 0),), value) for i, value in enumerate(values)]

    assert nondominated(solutions) == [solutions[0], solutions[1], solutions[5]]


def test_prefers_new_routes_over_new_encodings_of_existing_routes() -> None:
    problem = PathProblem(Grid(("....", "....", "....")), (0, 0), (3, 0))
    candidates = np.array([[1, 0, 2, 0, 2, 0], [1, 1, 2, 1, 2, 1]])
    existing = np.array([[1, 0, 1, 0, 2, 0]])

    assert prefer_distinct(problem, candidates, 1, existing) == [1]
    assert prefer_distinct(problem, candidates, 2, existing) == [1, 0]


def test_seed_reproduces_evolution_and_all_objectives_vary() -> None:
    grid = load_map(DEMO_DIR / "demo.map")
    start, goal = (1, 1), (10, 2)
    initial = run_nsga2(PathProblem(grid, start, goal), generations=1, seed=42)
    evolved = run_nsga2(PathProblem(grid, start, goal), generations=8, seed=42)
    repeated = run_nsga2(PathProblem(grid, start, goal), generations=8, seed=42)

    assert evolved.history == repeated.history
    assert evolved.front == repeated.front
    assert evolved.history[0] == initial.history[0]
    assert evolved.history[-1].generation == 8
    assert evolved.history[-1].evaluations == 320
    assert evolved.history[-1].unique_evaluated_routes > initial.history[0].unique_evaluated_routes
    assert evolved.history[-1].f2_min < initial.history[0].f2_min
    assert evolved.history[-1].f3_min < initial.history[0].f3_min
    assert any(solution.route not in initial.seen_routes for solution in evolved.front)
    assert all(validate_path(grid, solution.route, start, goal) for solution in evolved.front)
    assert len({solution.route for solution in evolved.front}) == len(evolved.front)
    assert all(np.ptp([solution.objectives[i] for solution in evolved.front]) > 0 for i in range(3))


def test_small_search_space_keeps_population_and_counts_duplicates() -> None:
    run = run_nsga2(PathProblem(Grid(("..",)), (0, 0), (1, 0)), population=6, generations=4)

    assert len(run.front) == 1
    assert len(run.history) == 4
    assert run.history[-1].feasible_population == 6
    assert run.history[-1].duplicate_population_routes == 5
    assert run.history[-1].route_diversity == pytest.approx(1 / 6)
