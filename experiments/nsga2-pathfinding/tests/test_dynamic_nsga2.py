from dataclasses import asdict
from typing import Any

import numpy as np
import pytest
from pymoo.core.population import Population
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from src.algorithms.dynamic_nsga2 import apply_environment_change, run_dynamic_nsga2
from src.algorithms.path_problem import PathProblem
from src.algorithms.response import AdaptiveRestart, ContinuousResponse, FixedRestart, ResponseStrategy
from src.algorithms.static_nsga2 import RunMonitor, make_nsga2, run_nsga2
from src.algorithms.waypoint_operators import RouteMating
from src.environment.dynamic import CellEdit, ChangeSpec, DynamicEnvironment, EnvironmentChange
from src.environment.grid import Grid
from src.environment.movingai import load_map
from src.main import DEMO_DIR
from src.pathfinding.path import validate_path


def test_transition_refreshes_objectives_feasibility_and_survival_metadata() -> None:
    before = Grid((".....",) * 5)
    after = Grid((".....", ".....", "..T..", ".....", "....."))
    start, goal = (0, 2), (4, 2)
    problem = PathProblem(before, start, goal)
    monitor = RunMonitor(problem)
    rerouted, blocked, unaffected = (0, 2) * 3, (2, 2) * 3, (0, 0, 2, 0, 4, 0)
    old_route = problem.decoder.decode(unaffected)
    assert old_route is not None
    assert problem.objectives(old_route)[1] == 0
    assert (2, 2) in problem.decoder.connected_points
    algorithm = make_nsga2(3, monitor)
    algorithm.initialization.sampling = np.array([rerouted, blocked, unaffected])
    algorithm.setup(problem, termination=("n_gen", 2), seed=0)
    algorithm.next()
    for individual in algorithm.pop:
        assert individual.CV[0] == 0
        individual.set("rank", -1)
        individual.set("crowding", -1)

    change = EnvironmentChange(ChangeSpec(2, "add", "forte"), 23,
                               (CellEdit((2, 2), ".", "T"),), before, after)
    metrics = apply_environment_change(algorithm, monitor, change)
    expected = PathProblem(after, start, goal)
    evaluated = {tuple(ind.X): ind for ind in algorithm.pop}

    assert algorithm.off is None
    assert metrics.reevaluated == 3 and algorithm.evaluator.n_eval == 6
    assert metrics.old_distinct_routes == 2 and metrics.blocked_old_route_rate == 0.5
    assert metrics.feasible_solutions == 2
    assert problem.decoder.decode(blocked) is None
    assert (2, 2) not in problem.decoder.connected_points
    assert problem.decoder.decode(unaffected) == old_route
    assert problem.objectives(old_route)[1] > 0
    assert evaluated[rerouted].F[0] > 4 and evaluated[rerouted].F[2] > 0
    assert evaluated[blocked].CV[0] == 1 and not evaluated[blocked].FEAS[0]
    assert evaluated[blocked].get("rank") is None
    for chromosome, individual in evaluated.items():
        objectives = expected.evaluate(np.asarray(chromosome), return_values_of=["F"])
        np.testing.assert_array_equal(individual.F, objectives)
        if individual.FEAS[0]:
            assert individual.get("rank") >= 0 and individual.get("crowding") >= 0
    assert all(ind.FEAS[0] and ind.get("rank") == 0 for ind in algorithm.opt)

    # Um segundo mapa com a célula aberta volta a tornar o mesmo cromossomo viável.
    reverse = EnvironmentChange(ChangeSpec(3, "remove", "forte"), 20,
                                (CellEdit((2, 2), "T", "."),), after, before)
    apply_environment_change(algorithm, monitor, reverse)
    recovered = next(ind for ind in algorithm.pop if tuple(ind.X) == blocked)
    assert recovered.CV[0] == 0 and recovered.FEAS[0]
    np.testing.assert_array_equal(recovered.F, (4.0, 0.0, 0.0))


@pytest.mark.parametrize("strategy", [ContinuousResponse(), FixedRestart(), AdaptiveRestart()])
def test_dynamic_run_refreshes_parents_before_tournament_and_is_reproducible(
    monkeypatch: pytest.MonkeyPatch, strategy: ResponseStrategy,
) -> None:
    grid = load_map(DEMO_DIR / "demo.map")
    start, goal = (1, 1), (10, 2)
    plan = DynamicEnvironment.generate(grid, start, goal, [
        ChangeSpec(2, "add", "moderada"), ChangeSpec(3, "toggle", "forte", (2, 1, 10, 7))
    ], seed=123)
    by_generation = {event.spec.generation: event for event in plan.changes}
    checked: list[int] = []
    mate = RouteMating._do

    def check_then_mate(
        operator: RouteMating, problem: PathProblem, pop: Population, n_offsprings: int,
        **kwargs: Any,
    ) -> Population:
        algorithm = kwargs["algorithm"]
        if algorithm.n_gen in by_generation:
            event = by_generation[algorithm.n_gen]
            assert problem.decoder.grid == event.after
            assert algorithm.off is None
            expected = PathProblem(event.after, start, goal)
            f, g = expected.evaluate(pop.get("X"), return_values_of=["F", "G"])
            np.testing.assert_array_equal(pop.get("F"), f)
            np.testing.assert_array_equal(pop.get("G"), g)
            np.testing.assert_array_equal(pop.get("CV"), g)
            feasible = pop[pop.get("FEAS").ravel()]
            for rank, front in enumerate(NonDominatedSorting().do(feasible.get("F"))):
                assert all(feasible[i].get("rank") == rank for i in front)
                assert all(feasible[i].get("crowding") >= 0 for i in front)
            assert algorithm.evaluator.n_eval > (algorithm.n_gen - 1) * len(pop)
            checked.append(algorithm.n_gen)
        return mate(operator, problem, pop, n_offsprings, **kwargs)

    monkeypatch.setattr(RouteMating, "_do", check_then_mate)
    first, metrics = run_dynamic_nsga2(plan, population=20, generations=5, seed=42, strategy=strategy)
    second, repeated = run_dynamic_nsga2(plan, population=20, generations=5, seed=42, strategy=strategy)

    assert checked == [2, 3, 2, 3]
    assert first.history == second.history and first.front == second.front
    timings = {"processing_seconds", "repair_seconds"}
    assert [{k: v for k, v in asdict(m).items() if k not in timings} for m in metrics] == [
        {k: v for k, v in asdict(m).items() if k not in timings} for m in repeated
    ]
    assert all(m.reevaluated == 20 for m in metrics)
    assert all(m.replaced_individuals + m.offspring_budget == 20 for m in metrics)
    assert [h.evaluations for h in first.history] == [20, 60, 100, 120, 140]
    assert all(h.population == 20 for h in first.history)
    assert first.front
    final_grid = plan.changes[-1].after
    final_problem = PathProblem(final_grid, start, goal)
    for solution in first.front:
        assert validate_path(final_grid, solution.route, start, goal)
        assert solution.objectives == final_problem.objectives(solution.route)


@pytest.mark.parametrize("strategy", [ContinuousResponse(), FixedRestart(), AdaptiveRestart()])
def test_noop_change_does_not_affect_evolution(strategy: ResponseStrategy) -> None:
    grid = Grid(("." * 30,))
    start, goal = (0, 0), (29, 0)
    plan = DynamicEnvironment.generate(grid, start, goal, [ChangeSpec(2, "add", "forte")], 0)
    dynamic, metrics = run_dynamic_nsga2(plan, population=6, generations=3, strategy=strategy)
    static = run_nsga2(PathProblem(grid, start, goal), population=6, generations=3)
    assert metrics[0].reevaluated == 0
    assert metrics[0].replaced_individuals == 0
    assert dynamic.history == static.history and dynamic.front == static.front
