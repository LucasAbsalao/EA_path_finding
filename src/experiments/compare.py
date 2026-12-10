"""Comparação das estratégias sob o mesmo plano e cota de novos candidatos."""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from time import perf_counter

from src.algorithms.full_path_nsga2 import run_full_path
from src.algorithms.response import CCMOResponse, STRATEGIES, parse_strategy
from src.algorithms.run_metrics import candidate_counts

from .dynamic import load_environment, write_run_outputs
from .static import parse_run_config, read_yaml_config


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    algorithm: str
    seed: int
    environment_seed: int
    generations: int
    population: int
    evaluation_budget: int | None
    evaluations: int
    new_candidates: int
    reevaluations: int
    feasible_final: int
    pareto_routes_final: int
    f1_min_final: float | None
    f2_min_final: float | None
    f3_min_final: float | None
    replaced_individuals: int
    repair_astar_calls: int
    repair_seconds: float
    run_seconds: float
    auxiliary_evaluations: int
    total_evaluations: int


def run_compare(config_path: Path) -> int:
    values = read_yaml_config(config_path)
    config = parse_run_config(config_path, values)
    names = values.get("algorithms", list(STRATEGIES))
    if not isinstance(names, list) or not names:
        raise ValueError("algorithms deve ser uma lista de estratégias")
    strategies = [parse_strategy(name) for name in names]
    if len({strategy.name for strategy in strategies}) != len(strategies):
        raise ValueError("algorithms deve conter estratégias distintas")
    environment = load_environment(config_path, config, values.get("environment"))
    output = config.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment.save(output / "schedule.json")

    rows = []
    for strategy in strategies:
        started = perf_counter()
        monitor, changes = run_full_path(
            environment, config.population, config.generations, config.seed, strategy=strategy
        )
        elapsed = perf_counter() - started
        final = monitor.history[-1]
        quota = None if isinstance(strategy, CCMOResponse) else config.population
        counts = candidate_counts(monitor.history, changes, quota, strategy.name)
        new_candidates = sum(new for new, _ in counts)
        reevaluations = sum(reevaluated for _, reevaluated in counts)
        minima = [min((solution.objectives[i] for solution in monitor.front), default=None)
                  for i in range(3)]
        rows.append(ComparisonRow(
            algorithm=strategy.name, seed=config.seed, environment_seed=environment.seed,
            generations=final.generation, population=final.population,
            evaluation_budget=None if quota is None else quota * config.generations + reevaluations,
            evaluations=final.evaluations, new_candidates=new_candidates, reevaluations=reevaluations,
            feasible_final=final.feasible_population, pareto_routes_final=len(monitor.front),
            f1_min_final=minima[0], f2_min_final=minima[1], f3_min_final=minima[2],
            replaced_individuals=sum(change.replaced_individuals for change in changes),
            repair_astar_calls=sum(change.repair_astar_calls for change in changes),
            repair_seconds=sum(change.repair_seconds for change in changes),
            run_seconds=elapsed,
            auxiliary_evaluations=final.auxiliary_evaluations,
            total_evaluations=final.evaluations + final.auxiliary_evaluations,
        ))
        write_run_outputs(output / strategy.name, monitor, changes)
        print(f"{strategy.name}: {rows[-1].total_evaluations} avaliações no total, {final.feasible_population} viáveis "
              f"na população final, {len(monitor.front)} rotas na fronteira final.")

    summary = output / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(ComparisonRow)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"Resultados em {output}")
    return 0
