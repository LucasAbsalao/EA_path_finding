"""CCMO de rotas completas com populações nos mapas atual e original."""

from fractions import Fraction
from random import Random

from pymoo.core.population import Population

from src.environment.dynamic import DynamicEnvironment
from src.pathfinding.path import validate_path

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
        for child, parent in zip(children, pair, strict=True):
            if rng.random() < 0.5:
                child = mutate(child, search, rng, noise_only=True)
            valid = validate_path(search.grid, child, baseline[0], baseline[-1])
            paths.append(child if valid else parent)
    return paths


def run_ccmo(
    environment: DynamicEnvironment, population: int = 40, generations: int = 30, seed: int = 42,
    *, record_fronts: bool = False,
) -> tuple[FullPathRun, list[ChangeMetrics]]:
    """Evolui duas populações e registra a qualidade da população no mapa atual."""
    if population >= 2 and population % 2:
        raise ValueError("population deve ser par para ccmo")
    rng = Random(seed)
    renewal_rng = Random(seed)
    run, search, baseline, parents, rank = prepare_run(
        environment, population, generations, seed, rng, record_fronts=record_fronts,
    )

    def renew_population(
        current_search: RouteSearch, current_baseline: Route, valid: list[Route], _impact: Fraction,
    ) -> PopulationRenewal:
        # As rotas ainda válidas são reavaliadas porque a proximidade dos obstáculos pode ter mudado.
        survivors = rank(run.evaluate(current_search, valid), population)
        missing = population - len(survivors)
        # A nova rota de referência do A* ocupa uma vaga disponível se ainda estiver ausente.
        reference_candidates = int(missing > 0 and current_baseline not in valid)
        immigrants = missing - reference_candidates
        newcomers = [current_baseline] if reference_candidates else []
        newcomers.extend(sample_routes(current_search, current_baseline, immigrants, renewal_rng))
        renewed = rank(Population.merge(survivors, run.evaluate(current_search, newcomers)), population)
        return PopulationRenewal(renewed, population, immigrants=immigrants, reference_candidates=reference_candidates)

    start, goal = environment.start, environment.goal
    # O mapa original permanece fixo para manter uma fonte de rotas durante as mudanças.
    original_search = RouteSearch(environment.initial)
    original_baseline = baseline
    auxiliary_rng = Random(seed + 1)
    auxiliary = FullPathRun()
    initial = [original_baseline, *sample_routes(
        original_search, original_baseline, population - 1, auxiliary_rng, extra_noise=1.0,
    )]
    original_parents = rank(auxiliary.evaluate(original_search, initial, track_front=False), population)
    run.record_generation(1, parents, search.calls + original_search.calls,
                          auxiliary_evaluations=auxiliary.evaluations)
    schedule = {event.spec.generation: event for event in environment.changes}
    transitions = []
    previous_calls = 0
    for generation in range(2, generations + 1):
        if generation in schedule:
            prior_search = search
            # Atualize a população principal antes dos torneios para que os pais sejam válidos no mapa atual.
            search, baseline, parents, metrics = apply_change(
                schedule[generation], search, baseline, parents, run, renew_population,
            )
            transitions.append(metrics)
            if search is not prior_search:
                previous_calls += prior_search.calls

        current_children = _offspring(parents, search, population // 2, baseline, rng)
        original_children = _offspring(original_parents, original_search, population // 2, original_baseline,
                                       auxiliary_rng)
        # Os dois lotes concorrem nos dois mapas. Uma rota bloqueada no destino ainda pode competir na origem.
        current_paths = current_children + [
            route for route in original_children if validate_path(search.grid, route, start, goal)
        ]
        original_paths = original_children + [
            route for route in current_children if validate_path(original_search.grid, route, start, goal)
        ]
        # Cada população calcula os objetivos dos descendentes no seu mapa antes da seleção.
        parents = rank(Population.merge(parents, run.evaluate(search, current_paths)), population)
        original_parents = rank(Population.merge(
            original_parents, auxiliary.evaluate(original_search, original_paths, track_front=False),
        ), population)
        run.record_generation(generation, parents, previous_calls + search.calls + original_search.calls,
                              auxiliary_evaluations=auxiliary.evaluations)
    run.final_population = tuple(parents.get("solution"))
    run.front.sort(key=lambda solution: (solution.objectives, solution.route))
    return run, transitions
