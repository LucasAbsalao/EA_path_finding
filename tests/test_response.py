from fractions import Fraction

import pytest

from src.algorithms import ccmo, full_path_common, full_path_nsga2
from src.algorithms.response import AdaptiveRestart, ContinuousResponse, FixedRestart, ResponseStrategy
from src.algorithms.run_metrics import candidate_counts
from src.environment.dynamic import CellEdit, ChangeSpec, DynamicEnvironment, EnvironmentChange
from src.environment.grid import Grid, Point
from src.pathfinding.path import validate_path


def test_replacement_rates() -> None:
    assert AdaptiveRestart().replacement_rate(Fraction(0)) == Fraction(1, 10)
    assert AdaptiveRestart().replacement_rate(Fraction(1)) == Fraction(3, 5)
    assert FixedRestart().replacement_rate(Fraction(0)) == Fraction(3, 10)
    assert FixedRestart().replacement_rate(Fraction(1)) == Fraction(3, 10)


@pytest.mark.parametrize(
    ("strategy", "obstacle", "blocked", "renewed"),
    [
        (ContinuousResponse(), (2, 2), 6, 0),
        (FixedRestart(), (2, 2), 6, 3),
        (AdaptiveRestart(), (2, 2), 6, 4),
        (AdaptiveRestart(), (4, 4), 0, 1),
    ],
)
def test_replacement_uses_individuals_including_clones(
    monkeypatch: pytest.MonkeyPatch, strategy: ResponseStrategy, obstacle: Point, blocked: int, renewed: int,
) -> None:
    before = Grid((".....",) * 5)
    after = Grid(tuple("".join("T" if (x, y) == obstacle else "." for x in range(5))
                       for y in range(5)))
    start, goal = (0, 2), (4, 2)
    detour = (start, (0, 1), (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), goal)
    sample = full_path_common.sample_routes

    def initial_with_clones(search, baseline, count, rng):
        if search.grid == before:
            assert count == 9
            return [baseline] * 5 + [detour] * 4
        return sample(search, baseline, count, rng)

    monkeypatch.setattr(full_path_common, "sample_routes", initial_with_clones)
    change = EnvironmentChange(ChangeSpec(2, "add", "forte"), 23,
                               (CellEdit(obstacle, ".", "T"),), before, after)
    environment = DynamicEnvironment(before, start, goal, 0, (change,))
    run, (metrics,) = full_path_nsga2.run_full_path(environment, 10, 2, seed=0, strategy=strategy)

    assert metrics.old_distinct_routes == 2 and metrics.old_front_routes == 1
    assert metrics.blocked_front_routes == metrics.blocked_old_routes == int(bool(blocked))
    assert metrics.replacement_impact == blocked / 10
    assert metrics.blocked_population_routes == blocked
    assert metrics.replaced_individuals == renewed
    assert metrics.offspring_budget == 10 - renewed
    assert candidate_counts(run.history, [metrics], 10, "teste") == [(10, 0), (10, 10 - blocked)]


def test_ccmo_filters_crossed_routes_and_restores_parents_before_tournaments(monkeypatch: pytest.MonkeyPatch) -> None:
    before = Grid((".....", "..T..", ".....", ".....", "....."))
    after = Grid((".....", ".....", "..T..", ".....", "....."))
    start, goal = (0, 2), (4, 2)
    change = EnvironmentChange(ChangeSpec(2, "toggle", "forte"), 25, (
        CellEdit((2, 1), "T", "."), CellEdit((2, 2), ".", "T"),
    ), before, after)
    environment = DynamicEnvironment(before, start, goal, 0, (change,))
    original_route = tuple((x, 2) for x in range(5))
    current_route = (start, *((x, 1) for x in range(5)), goal)
    noise_levels = []
    offspring_maps = []

    def sample(search, baseline, count, rng, *, extra_noise=0):
        noise_levels.append(extra_noise)
        return [baseline] * count

    def offspring(parents, search, count, baseline, rng):
        assert len(parents) == 4 and count == 2
        assert all(validate_path(search.grid, parent.route, start, goal) for parent in parents.get("solution"))
        offspring_maps.append(search.grid)
        return [original_route if search.grid == before else current_route] * count

    monkeypatch.setattr(full_path_common, "sample_routes", sample)
    monkeypatch.setattr(ccmo, "sample_routes", sample)
    monkeypatch.setattr(ccmo, "_offspring", offspring)
    run, (metrics,) = ccmo.run_ccmo(environment, 4, 2)

    assert noise_levels[1] > noise_levels[0]
    assert offspring_maps == [after, before]
    assert metrics.blocked_population_routes == 4 and metrics.feasible_solutions == 4
    assert run.history[-1].evaluations == 10
    assert run.history[-1].auxiliary_evaluations == 6
    assert len(run.final_population) == 4
    assert all(validate_path(after, solution.route, start, goal) for solution in run.final_population)
