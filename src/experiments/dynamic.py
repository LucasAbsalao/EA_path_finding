"""CLI e artefatos do experimento com mudanças pré-programadas."""

import csv
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path

from src.algorithms.full_path_nsga2 import FullPathRun, run_full_path
from src.algorithms.response import parse_strategy
from src.algorithms.run_metrics import ChangeMetrics
from src.environment.dynamic import ChangeSpec, DynamicEnvironment, EnvironmentChange
from src.environment.grid import Grid, Point
from src.environment.movingai import load_map

from .static import StaticConfig, parse_run_config, read_yaml_config, write_history, write_solutions


def write_change_metrics(path: Path, changes: Sequence[ChangeMetrics]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(ChangeMetrics)])
        writer.writeheader()
        writer.writerows(asdict(change) for change in changes)


def plan_environment(grid: Grid, config: StaticConfig, options: dict) -> DynamicEnvironment:
    records = options.get("changes")
    if not isinstance(records, list):
        raise ValueError("environment.changes deve ser uma lista de mudanças")
    specs = [ChangeSpec.from_mapping(record) for record in records]
    seed = options.get("seed", 123)
    placement = options.get("placement", "random")
    if placement not in ("random", "targeted"):
        raise ValueError("environment.placement deve ser random ou targeted")
    if placement == "random" and "reference_seed" in options:
        raise ValueError("environment.reference_seed só se aplica a targeted")
    reference_seed = options.get("reference_seed", 0)
    if type(reference_seed) is not int or reference_seed < 0:
        raise ValueError("environment.reference_seed deve ser um inteiro não negativo")

    def previous_front(
        generation: int, earlier_changes: tuple[EnvironmentChange, ...],
    ) -> list[tuple[Point, ...]]:
        if generation > config.generations:
            raise ValueError("há mudanças programadas além da última geração")
        prefix = DynamicEnvironment(grid, config.start, config.goal, seed, earlier_changes)
        # A referência contínua reproduz as mudanças já fixadas até a geração anterior.
        monitor, _ = run_full_path(
            prefix, config.population, generation - 1, reference_seed
        )
        return [solution.route for solution in monitor.front]

    environment = DynamicEnvironment.generate(
        grid, config.start, config.goal, specs, seed,
        reference_routes=previous_front if placement == "targeted" else None,
    )
    if environment.changes and environment.changes[-1].spec.generation > config.generations:
        raise ValueError("há mudanças programadas além da última geração")
    return environment


def load_environment(config_path: Path, config: StaticConfig, options: object) -> DynamicEnvironment:
    if not isinstance(options, dict):
        raise ValueError("environment deve conter changes ou schedule")
    grid = load_map(config.map_path)
    if "schedule" in options:
        path = options["schedule"]
        if (not isinstance(path, str) or not path.strip()
                or any(key in options for key in ("changes", "seed", "placement", "reference_seed"))):
            raise ValueError("environment.schedule deve ser um caminho e substitui as opções de geração")
        environment = DynamicEnvironment.load(config_path.parent / path, grid, config.start, config.goal)
    else:
        return plan_environment(grid, config, options)
    if environment.changes and environment.changes[-1].spec.generation > config.generations:
        raise ValueError("há mudanças programadas além da última geração")
    return environment


def write_run_outputs(output: Path, monitor: FullPathRun, metrics: Sequence[ChangeMetrics]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_change_metrics(output / "changes.csv", metrics)
    write_history(output / "history.csv", monitor.history)
    write_solutions(output / "solutions.csv", monitor.front)
    if monitor.final_population:
        write_solutions(output / "population.csv", monitor.final_population)


def run_dynamic(config_path: Path) -> int:
    from src.visualization.plot import plot_routes

    values = read_yaml_config(config_path)
    config = parse_run_config(config_path, values)
    strategy = parse_strategy(values.get("algorithm", "continuous"))
    environment = load_environment(config_path, config, values.get("environment"))
    output = config.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment.save(output / "schedule.json")
    monitor, metrics = run_full_path(
        environment, config.population, config.generations, config.seed, strategy=strategy
    )
    write_run_outputs(output, monitor, metrics)
    for change in environment.changes:
        generation = change.spec.generation
        points = [edit.point for edit in change.edits]
        for name, snapshot, label in (
            ("before", change.before, "antes"), ("after", change.after, "depois")
        ):
            plot_routes(snapshot, [], config.start, config.goal, output / f"g{generation:03d}_{name}.png",
                        title=f"Geração {generation} · Mapa {label} da mudança", changed_cells=points)
    for change in metrics:
        print(f"Geração {change.generation}: {change.changed_obstacles} obstáculo(s) alterado(s), "
              f"{change.blocked_old_routes}/{change.old_distinct_routes} rotas antigas bloqueadas, "
              f"{change.replaced_individuals} indivíduos renovados, "
              f"{change.feasible_solutions}/{change.population_size} viáveis após a transição.")
    final = monitor.history[-1]
    print(f"{final.generation} gerações concluídas, {len(monitor.front)} rotas não dominadas "
          f"no ambiente final. Resultados em {output}")
    return 0
