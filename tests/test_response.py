from fractions import Fraction

from random import Random

import pytest

from src.algorithms import ccmo, full_path_common, full_path_nsga2
from src.algorithms.full_path_operators import RouteSearch, mutate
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


def test_ccmo_evaluates_all_offspring_and_ranks_infeasible_by_cv(monkeypatch: pytest.MonkeyPatch) -> None:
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
        offspring_maps.append(search.grid)
        return [original_route if search.grid == before else current_route] * count

    monkeypatch.setattr(full_path_common, "sample_routes", sample)
    monkeypatch.setattr(ccmo, "sample_routes", sample)
    monkeypatch.setattr(ccmo, "_offspring", offspring)
    run, (metrics,) = ccmo.run_ccmo(environment, 4, 2)

    assert noise_levels[1] > noise_levels[0]
    assert offspring_maps == [after, before]
    # Na mudança (Opção A), reavalia todos os 4 pais no novo mapa sem restart; todos ficam bloqueados (CV > 0).
    assert metrics.blocked_population_routes == 4
    assert metrics.reevaluated == 4 and metrics.replaced_individuals == 0
    assert metrics.feasible_solutions == 0
    # 4 (g1) + 4 (reavaliação g2) + 4 (off1 U off2 na g2) = 12; auxiliar: 4 (g1) + 4 (g2) = 8.
    assert run.history[-1].evaluations == 12
    assert run.history[-1].feasible_evaluations == 6
    assert run.history[-1].auxiliary_evaluations == 8
    # População final mantém as 2 viáveis (maior prioridade) + 2 inviáveis (menor prioridade).
    assert len(run.final_population) == 4
    assert run.history[-1].feasible_population == 2
    assert sum(validate_path(after, s.route, start, goal) for s in run.final_population) == 2
    # Arquivo de Pareto contém apenas rotas viáveis.
    assert run.front and all(validate_path(after, s.route, start, goal) for s in run.front)


def test_ccmo_prefers_lower_cv_and_mutates_infeasible_route() -> None:
    grid = Grid((".....", ".TTT.", "....."))
    start, goal = (0, 1), (4, 1)
    low_cv = (start, (1, 0), (2, 0), (3, 0), (4, 0), goal)  # CV = 1 (quina em (1,1))
    high_cv = (start, (1, 1), (2, 1), (3, 1), goal)         # CV = 4 (3 células T)

    search = RouteSearch(grid)
    run = full_path_common.FullPathRun()
    evaluated = run.evaluate(search, [high_cv, low_cv], start=start, goal=goal)
    assert run.front == []
    assert run.feasible_evaluations == 0

    from pymoo.core.problem import Problem
    from pymoo.operators.survival.rank_and_crowding import RankAndCrowding

    survivors = RankAndCrowding().do(Problem(n_obj=2, n_ieq_constr=1), evaluated, n_survive=1)
    assert survivors.get("solution")[0].route == low_cv

    # Mutação em rota inviável escolhe nós transitáveis e não lança ValueError.
    mutated = mutate(high_cv, search, Random(0), noise_only=True)
    assert mutated[0] == start and mutated[-1] == goal
