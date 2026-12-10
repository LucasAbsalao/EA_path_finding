"""NSGA-II de rotas completas com uma população."""

from fractions import Fraction
from random import Random

from pymoo.core.population import Population

from src.environment.dynamic import DynamicEnvironment
from src.pathfinding.path import validate_path

from .ccmo import run_ccmo
from .full_path_common import FullPathRun, PopulationRenewal, apply_change, parent_tournament, prepare_run
from .full_path_operators import RouteSearch, crossover, mutate, sample_routes
from .path_problem import Route
from .response import CCMOResponse, ContinuousResponse, ResponseStrategy
from .run_metrics import ChangeMetrics


def _offspring(
    parents: Population, search: RouteSearch, count: int, baseline: Route, rng: Random,
) -> list[Route]:
    if not count:
        return []
    select = parent_tournament(parents, rng)
    paths = []
    while len(paths) < count:
        first, second = select(), select()
        children = crossover(first, second, search, rng) if rng.random() < 0.8 else (first, second)
        for child, parent in zip(children, (first, second), strict=True):
            if rng.random() < 0.5:
                child = mutate(child, search, rng)
            valid = validate_path(search.grid, child, baseline[0], baseline[-1])
            paths.append(child if valid else parent)
            if len(paths) == count:
                break
    return paths


def run_full_path(
    environment: DynamicEnvironment, population: int = 40, generations: int = 30, seed: int = 42,
    *, strategy: ResponseStrategy | CCMOResponse = ContinuousResponse(), record_fronts: bool = False,
) -> tuple[FullPathRun, list[ChangeMetrics]]:
    """Executa o NSGA-II ou encaminha a opção CCMO ao motor de duas populações."""
    if isinstance(strategy, CCMOResponse):
        return run_ccmo(environment, population, generations, seed, record_fronts=record_fronts)

    rng = Random(seed)
    renewal_rng = Random(seed)
    run, search, baseline, parents, rank = prepare_run(
        environment, population, generations, seed, rng, record_fronts=record_fronts,
    )

    def renew_population(
        current_search: RouteSearch, current_baseline: Route, valid: list[Route], impact: Fraction,
    ) -> PopulationRenewal:
        # O impacto conta indivíduos anteriores com rotas bloqueadas, incluindo cópias.
        rate = strategy.replacement_rate(impact)
        immigrants = int(population * rate + Fraction(1, 2))
        # Reavalie as rotas válidas no mapa atualizado antes de reservar vagas para os imigrantes.
        survivors = rank(run.evaluate(current_search, valid), population - immigrants)
        newcomers = sample_routes(current_search, current_baseline, immigrants, renewal_rng)
        reference_candidates = 0
        if current_baseline not in newcomers and all(s.route != current_baseline for s in survivors.get("solution")):
            newcomers.append(current_baseline)
            reference_candidates = 1
        renewed = rank(Population.merge(survivors, run.evaluate(current_search, newcomers)), population)
        return PopulationRenewal(renewed, population - immigrants, rate, immigrants, reference_candidates)

    run.record_generation(1, parents, search.calls)
    schedule = {event.spec.generation: event for event in environment.changes}
    transitions = []
    previous_calls = 0
    for generation in range(2, generations + 1):
        count = population
        if generation in schedule:
            prior_search = search
            # A transição descarta rotas bloqueadas e atualiza a classificação antes dos torneios.
            search, baseline, parents, metrics = apply_change(
                schedule[generation], search, baseline, parents, run, renew_population,
            )
            transitions.append(metrics)
            if search is not prior_search:
                previous_calls += prior_search.calls
            # Imigrantes e a rota de referência, quando inserida, ocupam parte da cota de novos candidatos.
            count = metrics.offspring_budget - metrics.reference_candidates
        children = run.evaluate(search, _offspring(parents, search, count, baseline, rng))
        parents = rank(Population.merge(parents, children), population)
        run.record_generation(generation, parents, previous_calls + search.calls)
    run.front.sort(key=lambda solution: (solution.objectives, solution.route))
    return run, transitions
