"""Transições ambientais do NSGA-II entre duas gerações."""

from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.population import Population

from src.environment.dynamic import DynamicEnvironment, EnvironmentChange
from src.environment.grid import OBSTACLES
from src.pathfinding.path import validate_path

from .path_problem import PathProblem
from .response import ContinuousResponse, ResponseStrategy
from .static_nsga2 import RunMonitor, make_nsga2
from .waypoint_operators import HybridSampling


@dataclass(frozen=True, slots=True)
class ChangeMetrics:
    generation: int
    action: str
    intensity: str
    candidate_cells: int
    target_cells: int
    changed_obstacles: int
    added_obstacles: int
    removed_obstacles: int
    actual_cell_fraction: float
    old_distinct_routes: int
    blocked_old_routes: int
    blocked_old_route_rate: float | None
    old_front_routes: int
    blocked_front_routes: int
    front_impact: float
    replacement_rate: float
    replaced_individuals: int
    actual_replacement_rate: float
    offspring_budget: int
    reevaluated: int
    feasible_solutions: int
    population_size: int
    repair_seconds: float
    repair_astar_calls: int
    processing_seconds: float


def apply_environment_change(
    algorithm: NSGA2, monitor: RunMonitor, change: EnvironmentChange,
    strategy: ResponseStrategy = ContinuousResponse(),
) -> ChangeMetrics:
    started = perf_counter()
    problem = monitor.problem
    parents = algorithm.pop
    if problem.decoder.grid != change.before:
        raise ValueError("o mapa atual não corresponde ao estado anterior da mudança")
    old_routes = {solution.route for solution in monitor.front}
    first_front = set()
    for individual in parents:
        route = problem.decoder.decode(individual.X)
        if route is not None:
            old_routes.add(route)
            if individual.get("rank") == 0:
                first_front.add(route)
    blocked = {
        route for route in old_routes
        if not validate_path(change.after, route, problem.decoder.start, problem.decoder.goal)
    }
    blocked_front = len(first_front & blocked)
    impact = Fraction(blocked_front, len(first_front)) if first_front else Fraction(0)
    reevaluated = 0
    replaced = 0
    rate = Fraction(0)
    repair_seconds = 0.0
    repair_astar_calls = 0
    size = len(parents)
    if change.edits:
        rate = strategy.replacement_rate(impact)
        replaced = int(size * rate + Fraction(1, 2))
        previous_decoder_calls = problem.decoder.astar_calls
        problem.update_grid(change.after)
        monitor.reset_environment(previous_decoder_calls)

        # Novos objetos descartam F/G/H, CV em cache, rank e crowding da grade antiga.
        parents = Population.new("X", parents.get("X"))
        algorithm.evaluator.eval(problem, parents)
        monitor.record_evaluations(parents)
        reevaluated = size
        if replaced:
            kept = algorithm.survival.do(
                problem, parents, n_survive=size - replaced, algorithm=algorithm,
                random_state=algorithm.random_state,
            )
            newcomers = HybridSampling().do(
                problem, replaced, random_state=algorithm.random_state, existing=kept.get("X")
            )
            algorithm.evaluator.eval(problem, newcomers)
            monitor.record_evaluations(newcomers)
            parents = Population.merge(kept, newcomers)

        algorithm.pop = algorithm.survival.do(
            problem, parents, n_survive=size, algorithm=algorithm,
            random_state=algorithm.random_state,
        )
        algorithm.off = None
        algorithm._set_optimum()
        repair_seconds = problem.decoder.decode_seconds
        repair_astar_calls = problem.decoder.astar_calls

    added = sum(edit.after in OBSTACLES for edit in change.edits)
    changed = len(change.edits)
    return ChangeMetrics(
        generation=change.spec.generation,
        action=change.spec.action,
        intensity=change.spec.intensity,
        candidate_cells=change.candidate_count,
        target_cells=change.spec.target(change.candidate_count),
        changed_obstacles=changed,
        added_obstacles=added,
        removed_obstacles=changed - added,
        actual_cell_fraction=changed / change.candidate_count if change.candidate_count else 0.0,
        old_distinct_routes=len(old_routes),
        blocked_old_routes=len(blocked),
        blocked_old_route_rate=len(blocked) / len(old_routes) if old_routes else None,
        old_front_routes=len(first_front),
        blocked_front_routes=blocked_front,
        front_impact=float(impact),
        replacement_rate=float(rate),
        replaced_individuals=replaced,
        actual_replacement_rate=replaced / size,
        offspring_budget=size - replaced,
        reevaluated=reevaluated,
        feasible_solutions=int(algorithm.pop.get("FEAS").sum()),
        population_size=size,
        repair_seconds=repair_seconds,
        repair_astar_calls=repair_astar_calls,
        processing_seconds=perf_counter() - started,
    )


def run_dynamic_nsga2(
    environment: DynamicEnvironment, population: int = 40, generations: int = 30, seed: int = 42,
    *, strategy: ResponseStrategy = ContinuousResponse(), record_fronts: bool = False,
) -> tuple[RunMonitor, list[ChangeMetrics]]:
    if population < 2 or generations < 1 or seed < 0:
        raise ValueError("population deve ser ≥ 2, generations ≥ 1 e seed ≥ 0")
    if environment.changes and environment.changes[-1].spec.generation > generations:
        raise ValueError("há mudanças programadas além da última geração")
    problem = PathProblem(environment.initial, environment.start, environment.goal)
    monitor = RunMonitor(problem, record_fronts=record_fronts)
    algorithm = make_nsga2(population, monitor)
    algorithm.setup(problem, termination=("n_gen", generations), seed=seed)
    schedule = {change.spec.generation: change for change in environment.changes}
    transitions = []
    while algorithm.has_next():
        # n_gen é a próxima geração após next() concluir a anterior.
        if algorithm.n_gen in schedule:
            change = apply_environment_change(algorithm, monitor, schedule[algorithm.n_gen], strategy)
            transitions.append(change)
            # Imigrantes usam a cota de novos indivíduos da própria geração.
            algorithm.n_offsprings = change.offspring_budget
        algorithm.next()
        algorithm.n_offsprings = population
    monitor.sort_front()
    return monitor, transitions
