"""CCMO de rotas completas com populações nos mapas atual e original."""

from fractions import Fraction
from random import Random

from pymoo.core.population import Population

from src.environment.dynamic import DynamicEnvironment

from .full_path_common import FullPathRun, PopulationRenewal, apply_change, parent_tournament, prepare_run
from .full_path_operators import RouteSearch, crossover, mutate, sample_routes
from .path_problem import Route
from .run_metrics import ChangeMetrics


def _offspring(
    parents: Population, search: RouteSearch, count: int, baseline: Route, rng: Random,
) -> list[Route]:
    select = parent_tournament(parents, rng)
    selected = [select() for _ in range(count)]
    paths = []
    for index in range(0, count, 2):
        pair = selected[index:index + 2]
        children = (crossover(pair[0], pair[1], search, rng, coincident_only=True)
                    if len(pair) == 2 and rng.random() < 0.8 else pair)
        for child in children:
            if rng.random() < 0.5:
                child = mutate(child, search, rng, noise_only=True)
            paths.append(child)
    return paths


def run_ccmo(
    environment: DynamicEnvironment, population: int = 40, generations: int = 30, seed: int = 42,
    *, record_fronts: bool = False,
) -> tuple[FullPathRun, list[ChangeMetrics]]:
    """Evolui duas populações com dominância por restrição (CV) no mapa atual e original."""
    if population >= 2 and population % 2:
        raise ValueError("population deve ser par para ccmo")
    rng = Random(seed)
    run, search, baseline, parents, rank = prepare_run(
        environment, population, generations, seed, rng, record_fronts=record_fronts, constrained=True,
    )
    start, goal = environment.start, environment.goal

    def renew_population(
        current_search: RouteSearch, _current_baseline: Route, _valid: list[Route], _impact: Fraction,
    ) -> PopulationRenewal:
        # Reavalia toda a população atual no novo mapa; rotas bloqueadas permanecem com CV > 0.
        all_routes = [solution.route for solution in parents.get("solution")]
        renewed = rank(run.evaluate(current_search, all_routes, start=start, goal=goal), population)
        return PopulationRenewal(renewed, population, reevaluated=len(all_routes))

    # O mapa original permanece fixo para manter uma fonte de rotas durante as mudanças.
    original_search = RouteSearch(environment.initial)
    original_baseline = baseline
    auxiliary_rng = Random(seed + 1)
    auxiliary = FullPathRun()
    initial = [original_baseline, *sample_routes(
        original_search, original_baseline, population - 1, auxiliary_rng, extra_noise=1.0,
    )]
    original_parents = rank(
        auxiliary.evaluate(original_search, initial, track_front=False, start=start, goal=goal),
        population,
    )
    run.record_generation(1, parents, search.calls + original_search.calls,
                          auxiliary_evaluations=auxiliary.evaluations)
    schedule = {event.spec.generation: event for event in environment.changes}
    transitions = []
    previous_calls = 0
    for generation in range(2, generations + 1):
        if generation in schedule:
            prior_search = search
            # Reavalia a população principal no novo mapa antes dos torneios (mantendo inviáveis com CV > 0).
            search, baseline, parents, metrics = apply_change(
                schedule[generation], search, baseline, parents, run, renew_population,
            )
            transitions.append(metrics)
            if search is not prior_search:
                previous_calls += prior_search.calls

        current_children = _offspring(parents, search, population // 2, baseline, rng)
        original_children = _offspring(original_parents, original_search, population // 2, original_baseline,
                                       auxiliary_rng)
        # Os dois lotes competem integralmente nos dois mapas; rotas inviáveis entram com CV > 0.
        offspring = current_children + original_children
        parents = rank(Population.merge(
            parents, run.evaluate(search, offspring, start=start, goal=goal),
        ), population)
        original_parents = rank(Population.merge(
            original_parents,
            auxiliary.evaluate(original_search, offspring, track_front=False, start=start, goal=goal),
        ), population)
        run.record_generation(generation, parents, previous_calls + search.calls + original_search.calls,
                              auxiliary_evaluations=auxiliary.evaluations)
    run.final_population = tuple(parents.get("solution"))
    run.front.sort(key=lambda solution: (solution.objectives, solution.route))
    return run, transitions
