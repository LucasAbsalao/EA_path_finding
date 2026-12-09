"""NSGA-II em que cada indivíduo contém uma rota completa."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from random import Random
from time import perf_counter

import numpy as np
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding

from src.environment.dynamic import DynamicEnvironment, EnvironmentChange
from src.environment.grid import OBSTACLES
from src.pathfinding.path import validate_path

from .full_path_operators import RouteSearch, crossover, mutate, sample_routes
from .path_problem import Route, evaluate_route
from .response import ContinuousResponse, ResponseStrategy
from .run_metrics import ChangeMetrics, Generation, Solution, nondominated


@dataclass(slots=True)
class FullPathRun:
    front: list[Solution] = field(default_factory=list)
    history: list[Generation] = field(default_factory=list)
    front_history: list[tuple[Solution, ...]] | None = None
    _seen: set[Route] = field(default_factory=set)
    _evaluations: int = 0
    _previous_unique: int = 0
    _new_routes: int = 0

    def reset_environment(self) -> None:
        self._previous_unique += len(self._seen)
        self._seen.clear()
        self.front.clear()

    def evaluate(self, search: RouteSearch, paths: Sequence[Route]) -> Population:
        if not paths:
            return Population.empty()
        solutions = [Solution(route, evaluate_route(route, search.penalties)) for route in paths]
        self._evaluations += len(solutions)
        new_solutions = []
        for solution in solutions:
            if solution.route not in self._seen:
                self._seen.add(solution.route)
                new_solutions.append(solution)
        self._new_routes += len(new_solutions)
        if new_solutions:
            self.front = nondominated([*self.front, *new_solutions])
        return Population.new("F", [solution.objectives for solution in solutions], "solution", solutions)

    def record_generation(self, generation: int, population: Population, calls: int) -> None:
        unique = self._previous_unique + len(self._seen)
        distinct = len({solution.route for solution in population.get("solution")})
        size = len(population)
        objectives = population.get("F")
        minima = objectives.min(axis=0).tolist()
        means = objectives.mean(axis=0).tolist()
        self.history.append(Generation(
            generation=generation, population=size, feasible_population=size,
            unique_population_routes=distinct, duplicate_population_routes=size - distinct,
            route_diversity=distinct / size, evaluations=self._evaluations, astar_calls=calls,
            feasible_evaluations=self._evaluations, unique_evaluated_routes=unique,
            duplicate_evaluated_routes=self._evaluations - unique, new_evaluated_routes=self._new_routes,
            pareto_routes=len(self.front), f1_min=minima[0], f2_min=minima[1], f3_min=minima[2],
            f1_mean=means[0], f2_mean=means[1], f3_mean=means[2],
        ))
        if self.front_history is not None:
            self.front_history.append(tuple(self.front))
        self._new_routes = 0


def _offspring(
    parents: Population, search: RouteSearch, count: int, baseline: Route, rng: Random,
) -> list[Route]:
    if not count:
        return []
    ranks, crowding, solutions = parents.get("rank", "crowding", "solution")

    def select() -> Route:
        first = rng.randrange(len(parents))
        second = rng.randrange(len(parents))
        winner = min((first, second), key=lambda i: (ranks[i], -crowding[i]))
        return solutions[winner].route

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


def _apply_change(
    event: EnvironmentChange, search: RouteSearch, baseline: Route, parents: Population,
    run: FullPathRun, strategy: ResponseStrategy, renewal_rng: Random, rank: Callable[[Population, int], Population],
) -> tuple[RouteSearch, Route, Population, ChangeMetrics]:
    started = perf_counter()
    if search.grid != event.before:
        raise ValueError("o mapa atual não corresponde ao estado anterior da mudança")
    size = len(parents)
    solutions = parents.get("solution")
    previous = {solution.route for solution in solutions}
    first_front = {solution.route for solution, level in zip(solutions, parents.get("rank"), strict=True)
                   if level == 0}
    old_routes = previous | {solution.route for solution in run.front}
    blocked = {route for route in old_routes if not validate_path(event.after, route, baseline[0], baseline[-1])}
    blocked_front = len(first_front & blocked)
    valid = [solution.route for solution in solutions if solution.route not in blocked]
    impact = Fraction(size - len(valid), size)
    rate = Fraction(0)
    immigrants = 0
    reference_candidates = 0
    reevaluated = 0
    repair_seconds = 0.0
    repair_calls = 0
    if event.edits:
        rate = strategy.replacement_rate(impact)
        immigrants = int(size * rate + Fraction(1, 2))
        search = RouteSearch(event.after)
        updated_baseline = search.shortest(baseline[0], baseline[-1])
        if updated_baseline is None:
            raise ValueError("a mudança desconectou origem e destino")
        baseline = updated_baseline
        run.reset_environment()
        survivors = rank(run.evaluate(search, valid), size - immigrants)
        reevaluated = len(valid)
        newcomers = sample_routes(search, baseline, immigrants, renewal_rng)
        if baseline not in newcomers and all(s.route != baseline for s in survivors.get("solution")):
            newcomers.append(baseline)
            reference_candidates = 1
        parents = rank(Population.merge(survivors, run.evaluate(search, newcomers)), size)
        repair_seconds = search.seconds
        repair_calls = search.calls
    added = sum(edit.after in OBSTACLES for edit in event.edits)
    changed = len(event.edits)
    return search, baseline, parents, ChangeMetrics(
        generation=event.spec.generation, action=event.spec.action, intensity=event.spec.intensity,
        candidate_cells=event.candidate_count, target_cells=event.spec.target(event.candidate_count),
        changed_obstacles=changed, added_obstacles=added, removed_obstacles=changed - added,
        actual_cell_fraction=changed / event.candidate_count if event.candidate_count else 0.0,
        old_distinct_routes=len(old_routes), blocked_old_routes=len(blocked),
        blocked_old_route_rate=len(blocked) / len(old_routes) if old_routes else None,
        old_front_routes=len(first_front), blocked_front_routes=blocked_front,
        front_impact=blocked_front / len(first_front) if first_front else 0.0,
        replacement_rate=float(rate), replaced_individuals=immigrants, actual_replacement_rate=immigrants / size,
        offspring_budget=size - immigrants, reevaluated=reevaluated, feasible_solutions=len(parents),
        population_size=size, repair_seconds=repair_seconds, repair_astar_calls=repair_calls,
        processing_seconds=perf_counter() - started, old_population_routes=size,
        blocked_population_routes=size - len(valid), replacement_impact=float(impact),
        reference_candidates=reference_candidates,
    )


def run_full_path(
    environment: DynamicEnvironment, population: int = 40, generations: int = 30, seed: int = 42,
    *, strategy: ResponseStrategy = ContinuousResponse(), record_fronts: bool = False,
) -> tuple[FullPathRun, list[ChangeMetrics]]:
    if population < 2 or generations < 1 or seed < 0:
        raise ValueError("population deve ser ≥ 2, generations ≥ 1 e seed ≥ 0")
    if environment.changes and environment.changes[-1].spec.generation > generations:
        raise ValueError("há mudanças programadas além da última geração")
    rng = Random(seed)
    renewal_rng = Random(seed)
    selection_rng = np.random.default_rng(seed)
    run = FullPathRun(front_history=[] if record_fronts else None)
    search = RouteSearch(environment.initial)
    baseline = search.shortest(environment.start, environment.goal)
    if baseline is None:
        raise ValueError("origem e destino estão desconectados")
    survival = RankAndCrowding()
    problem = Problem(n_obj=3)

    def rank(candidates: Population, limit: int) -> Population:
        return survival.do(problem, candidates, n_survive=limit, random_state=selection_rng)

    initial = [baseline, *sample_routes(search, baseline, population - 1, rng)]
    parents = rank(run.evaluate(search, initial), population)
    run.record_generation(1, parents, search.calls)
    schedule = {event.spec.generation: event for event in environment.changes}
    transitions = []
    previous_calls = 0
    for generation in range(2, generations + 1):
        count = population
        if generation in schedule:
            prior_search = search
            search, baseline, parents, metrics = _apply_change(
                schedule[generation], search, baseline, parents, run, strategy, renewal_rng, rank,
            )
            transitions.append(metrics)
            if search is not prior_search:
                previous_calls += prior_search.calls
            count = metrics.offspring_budget - metrics.reference_candidates
        children = run.evaluate(search, _offspring(parents, search, count, baseline, rng))
        parents = rank(Population.merge(parents, children), population)
        run.record_generation(generation, parents, previous_calls + search.calls)
    run.front.sort(key=lambda solution: (solution.objectives, solution.route))
    return run, transitions
