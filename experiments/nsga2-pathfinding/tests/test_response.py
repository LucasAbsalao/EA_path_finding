from fractions import Fraction

import numpy as np
import pytest

from src.algorithms.dynamic_nsga2 import apply_environment_change
from src.algorithms.path_problem import PathProblem
from src.algorithms.response import AdaptiveRestart, ContinuousResponse, FixedRestart, ResponseStrategy
from src.algorithms.static_nsga2 import RunMonitor, make_nsga2
from src.environment.dynamic import CellEdit, ChangeSpec, EnvironmentChange
from src.environment.grid import Grid, Point


def test_replacement_rates() -> None:
    assert AdaptiveRestart().replacement_rate(Fraction(0)) == Fraction(1, 10)
    assert AdaptiveRestart().replacement_rate(Fraction(1)) == Fraction(3, 5)
    assert FixedRestart().replacement_rate(Fraction(0)) == Fraction(3, 10)
    assert FixedRestart().replacement_rate(Fraction(1)) == Fraction(3, 10)


@pytest.mark.parametrize(
    ("strategy", "obstacle", "impact", "replacement", "feasible"),
    [
        (ContinuousResponse(), (2, 2), 1.0, 0, 7),
        (FixedRestart(), (2, 2), 1.0, 3, 10),
        (AdaptiveRestart(), (2, 2), 1.0, 6, 10),
        (AdaptiveRestart(), (4, 4), 0.0, 1, 10),
    ],
)
def test_response_uses_old_first_front_but_selects_by_new_values(
    strategy: ResponseStrategy, obstacle: Point, impact: float, replacement: int, feasible: int,
) -> None:
    before = Grid((".....",) * 5)
    after = Grid(tuple("".join("T" if (x, y) == obstacle else "." for x in range(5))
                       for y in range(5)))
    start, goal = (0, 2), (4, 2)
    problem = PathProblem(before, start, goal)
    monitor = RunMonitor(problem)
    algorithm = make_nsga2(10, monitor)
    rerouted, blocked, unaffected = (0, 2) * 3, (2, 2) * 3, (0, 0, 2, 0, 4, 0)
    algorithm.initialization.sampling = np.array([rerouted] * 3 + [blocked] * 3 + [unaffected] * 4)
    algorithm.setup(problem, termination=("n_gen", 2), seed=0)
    algorithm.next()

    change = EnvironmentChange(ChangeSpec(2, "add", "forte"), 23,
                               (CellEdit(obstacle, ".", "T"),), before, after)
    metrics = apply_environment_change(algorithm, monitor, change, strategy)

    # A rota dominada permanece transitável e os seis clones da frente contam como uma rota.
    assert metrics.old_distinct_routes == 2
    assert metrics.old_front_routes == 1 and metrics.front_impact == impact
    assert metrics.blocked_front_routes == metrics.blocked_old_routes == int(impact)
    assert metrics.replaced_individuals == replacement and metrics.reevaluated == 10
    assert metrics.offspring_budget == 10 - replacement
    assert algorithm.evaluator.n_eval == 20 + replacement
    assert metrics.repair_astar_calls > 0 and metrics.repair_seconds > 0
    assert metrics.feasible_solutions == feasible and len(algorithm.pop) == 10
    fresh = PathProblem(after, start, goal)
    f, g = fresh.evaluate(algorithm.pop.get("X"), return_values_of=["F", "G"])
    np.testing.assert_array_equal(algorithm.pop.get("F"), f)
    np.testing.assert_array_equal(algorithm.pop.get("CV"), g)
    if replacement == 0:
        assert sorted(map(tuple, algorithm.pop.get("X"))) == sorted(
            [rerouted] * 3 + [blocked] * 3 + [unaffected] * 4
        )
