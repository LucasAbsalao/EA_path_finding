"""Avaliação, seleção e transições compartilhadas pelos motores de rotas completas."""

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
from src.environment.grid import OBSTACLES, Point
from src.pathfinding.path import path_violation, validate_path

from .full_path_operators import RouteSearch, sample_routes
from .path_problem import Route, evaluate_route
from .run_metrics import ChangeMetrics, Generation, Solution, nondominated


@dataclass(slots=True)
class FullPathRun:
    front: list[Solution] = field(default_factory=list)
    history: list[Generation] = field(default_factory=list)
    front_history: list[tuple[Solution, ...]] | None = None
    final_population: tuple[Solution, ...] = ()
    _seen: set[Route] = field(default_factory=set)
    evaluations: int = 0
    feasible_evaluations: int = 0
    _previous_unique: int = 0
    _new_routes: int = 0

    def reset_environment(self) -> None:
        self._previous_unique += len(self._seen)
        self._seen.clear()
        self.front.clear()

    def evaluate(
        self, search: RouteSearch, paths: Sequence[Route], *,
        track_front: bool = True, start: Point | None = None, goal: Point | None = None,
    ) -> Population:
        if not paths:
            return Population.empty()
        solutions = [Solution(route, evaluate_route(route, search.penalties)) for route in paths]
        if start is not None and goal is not None:
            cvs = [float(path_violation(search.grid, route, start, goal)) for route in paths]
        else:
            cvs = [0.0] * len(solutions)
        self.evaluations += len(solutions)
        self.feasible_evaluations += sum(1 for cv in cvs if cv == 0.0)
        if track_front:
            new_solutions = []
            for solution, cv in zip(solutions, cvs, strict=True):
                if cv == 0.0 and solution.route not in self._seen:
                    self._seen.add(solution.route)
                    new_solutions.append(solution)
            self._new_routes += len(new_solutions)
            if new_solutions:
                self.front = nondominated([*self.front, *new_solutions])
        return Population.new(
            "F", [solution.objectives for solution in solutions],
            "CV", np.array([[cv] for cv in cvs], dtype=float),
            "solution", solutions,
        )

    def record_generation(
        self, generation: int, population: Population, calls: int, *, auxiliary_evaluations: int = 0,
    ) -> None:
        unique = self._previous_unique + len(self._seen)
        distinct = len({solution.route for solution in population.get("solution")})
        size = len(population)
        feasible_mask = np.asarray(population.get("CV"), dtype=float).ravel() <= 0.0
        feasible_count = int(feasible_mask.sum())
        if feasible_count:
            objectives = population.get("F")[feasible_mask]
            minima = objectives.min(axis=0).tolist()
            means = objectives.mean(axis=0).tolist()
        else:
            minima = [None, None]
            means = [None, None]
        self.history.append(Generation(
            generation=generation, population=size, feasible_population=feasible_count,
            unique_population_routes=distinct, duplicate_population_routes=size - distinct,
            route_diversity=distinct / size, evaluations=self.evaluations, astar_calls=calls,
            feasible_evaluations=self.feasible_evaluations, unique_evaluated_routes=unique,
            duplicate_evaluated_routes=self.evaluations - unique, new_evaluated_routes=self._new_routes,
            pareto_routes=len(self.front), f1_min=minima[0], f2_min=minima[1],
            f1_mean=means[0], f2_mean=means[1],
            auxiliary_evaluations=auxiliary_evaluations,
        ))
        if self.front_history is not None:
            self.front_history.append(tuple(self.front))
        self._new_routes = 0


RankPopulation = Callable[[Population, int], Population]


def prepare_run(
    environment: DynamicEnvironment, population: int, generations: int, seed: int,
    rng: Random, *, record_fronts: bool, constrained: bool = False,
) -> tuple[FullPathRun, RouteSearch, Route, Population, RankPopulation]:
    if population < 2 or generations < 1 or seed < 0:
        raise ValueError("population deve ser ≥ 2, generations ≥ 1 e seed ≥ 0")
    if environment.changes and environment.changes[-1].spec.generation > generations:
        raise ValueError("há mudanças programadas além da última geração")
    selection_rng = np.random.default_rng(seed)
    run = FullPathRun(front_history=[] if record_fronts else None)
    search = RouteSearch(environment.initial)
    baseline = search.shortest(environment.start, environment.goal)
    if baseline is None:
        raise ValueError("origem e destino estão desconectados")
    survival = RankAndCrowding()
    problem = Problem(n_obj=2, n_ieq_constr=1) if constrained else Problem(n_obj=2)

    def rank(candidates: Population, limit: int) -> Population:
        return survival.do(problem, candidates, n_survive=limit, random_state=selection_rng)

    initial = [baseline, *sample_routes(search, baseline, population - 1, rng)]
    parents = rank(run.evaluate(search, initial), population)
    return run, search, baseline, parents, rank


def parent_tournament(parents: Population, rng: Random) -> Callable[[], Route]:
    cvs = parents.get("CV")
    ranks, crowding, solutions = parents.get("rank", "crowding", "solution")

    def score(i: int) -> tuple[bool, float, float, float]:
        cv = float(cvs[i][0]) if cvs is not None and cvs[i] is not None else 0.0
        if cv > 0.0:
            return (True, cv, float("inf"), 0.0)
        return (False, 0.0, float(ranks[i]), -float(crowding[i]))

    def select() -> Route:
        first = rng.randrange(len(parents))
        second = rng.randrange(len(parents))
        winner = min((first, second), key=score)
        return solutions[winner].route

    return select


@dataclass(frozen=True, slots=True)
class PopulationRenewal:
    parents: Population
    offspring_budget: int
    rate: Fraction = Fraction(0)
    immigrants: int = 0
    reference_candidates: int = 0
    reevaluated: int | None = None


def apply_change(
    event: EnvironmentChange, search: RouteSearch, baseline: Route, parents: Population, run: FullPathRun,
    renew_population: Callable[[RouteSearch, Route, list[Route], Fraction], PopulationRenewal],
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
    renewal = PopulationRenewal(parents, size)
    reevaluated = 0
    repair_seconds = 0.0
    repair_calls = 0
    if event.edits:
        search = RouteSearch(event.after)
        updated_baseline = search.shortest(baseline[0], baseline[-1])
        if updated_baseline is None:
            raise ValueError("a mudança desconectou origem e destino")
        baseline = updated_baseline
        run.reset_environment()
        renewal = renew_population(search, baseline, valid, impact)
        parents = renewal.parents
        reevaluated = len(valid) if renewal.reevaluated is None else renewal.reevaluated
        repair_seconds = search.seconds
        repair_calls = search.calls
    added = sum(edit.after in OBSTACLES for edit in event.edits)
    changed = len(event.edits)
    feasible_solutions = int((np.asarray(parents.get("CV"), dtype=float).ravel() <= 0.0).sum())
    return search, baseline, parents, ChangeMetrics(
        generation=event.spec.generation, action=event.spec.action, intensity=event.spec.intensity,
        candidate_cells=event.candidate_count, target_cells=event.spec.target(event.candidate_count),
        changed_obstacles=changed, added_obstacles=added, removed_obstacles=changed - added,
        actual_cell_fraction=changed / event.candidate_count if event.candidate_count else 0.0,
        old_distinct_routes=len(old_routes), blocked_old_routes=len(blocked),
        blocked_old_route_rate=len(blocked) / len(old_routes) if old_routes else None,
        old_front_routes=len(first_front), blocked_front_routes=blocked_front,
        front_impact=blocked_front / len(first_front) if first_front else 0.0,
        replacement_rate=float(renewal.rate), replaced_individuals=renewal.immigrants,
        actual_replacement_rate=renewal.immigrants / size,
        offspring_budget=renewal.offspring_budget,
        reevaluated=reevaluated, feasible_solutions=feasible_solutions,
        population_size=size, repair_seconds=repair_seconds, repair_astar_calls=repair_calls,
        processing_seconds=perf_counter() - started, old_population_routes=size,
        blocked_population_routes=size - len(valid), replacement_impact=float(impact),
        reference_candidates=renewal.reference_candidates,
    )
