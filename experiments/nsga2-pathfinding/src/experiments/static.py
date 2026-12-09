"""Configuração e artefatos do experimento estático NSGA-II."""

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from src.algorithms.path_problem import PathProblem
from src.algorithms.static_nsga2 import Generation, Solution, run_nsga2
from src.environment.grid import Point
from src.environment.movingai import load_map


@dataclass(frozen=True, slots=True)
class StaticConfig:
    map_path: Path
    start: Point
    goal: Point
    output_dir: Path
    population: int = 40
    generations: int = 30
    seed: int = 42


def read_yaml_config(path: Path) -> dict[str, Any]:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: YAML inválido: {error}") from error
    if not isinstance(values, dict):
        raise ValueError(f"{path}: esperado um objeto YAML")
    return values


def parse_run_config(path: Path, values: dict[str, Any]) -> StaticConfig:
    coordinates: list[Point] = []
    for key in ("start", "goal"):
        point = values.get(key)
        if not isinstance(point, list) or len(point) != 2 or any(type(x) is not int for x in point):
            raise ValueError(f"{path}: {key} deve conter dois inteiros [x, y]")
        coordinates.append((point[0], point[1]))

    paths: list[Path] = []
    for key in ("map", "output_dir"):
        value = values.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: {key} deve ser um caminho")
        paths.append(path.parent / value)

    options = {}
    for key, default, minimum in (("population", 40, 2), ("generations", 30, 1), ("seed", 42, 0)):
        value = values.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{path}: {key} deve ser um inteiro ≥ {minimum}")
        options[key] = value
    start, goal = coordinates
    return StaticConfig(paths[0], start, goal, paths[1], **options)


def load_static_config(path: Path) -> StaticConfig:
    return parse_run_config(path, read_yaml_config(path))


def write_solutions(path: Path, solutions: Sequence[Solution]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("route_id", "f1_length", "f2_obstacle_proximity", "f3_turns",
                         "waypoints", "route"))
        for index, solution in enumerate(solutions, start=1):
            chromosome = solution.chromosome
            waypoints = list(zip(chromosome[::2], chromosome[1::2]))
            writer.writerow((index, *solution.objectives, json.dumps(waypoints),
                             json.dumps(solution.route)))


def write_history(path: Path, history: Sequence[Generation]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        rows = [asdict(generation) for generation in history]
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def representative_indices(solutions: Sequence[Solution]) -> list[int]:
    if len(solutions) <= 3:
        return list(range(len(solutions)))
    indices: list[int] = []
    for objective in range(3):
        best = min(range(len(solutions)), key=lambda i: solutions[i].objectives[objective])
        if best not in indices:
            indices.append(best)
    remaining = [i for i in range(len(solutions)) if i not in indices]
    return (indices + remaining)[:3]


def run_static(config_path: Path) -> int:
    from src.visualization.pareto import plot_pareto
    from src.visualization.plot import plot_routes

    config = load_static_config(config_path)
    grid = load_map(config.map_path)
    problem = PathProblem(grid, config.start, config.goal)
    run = run_nsga2(problem, config.population, config.generations, config.seed)
    output = config.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_solutions(output / "solutions.csv", run.front)
    write_history(output / "history.csv", run.history)
    selected = representative_indices(run.front)
    routes = [(f"Rota {index + 1}", run.front[index].route) for index in selected]
    plot_routes(grid, routes, config.start, config.goal, output / "routes.png",
                title="Rotas não dominadas do NSGA-II")
    plot_pareto([solution.objectives for solution in run.front], selected, output / "pareto.png")

    final = run.history[-1]
    print(f"NSGA-II | seed {config.seed} | {final.generation} gerações")
    print(f"População final: {final.feasible_population}/{final.population} viáveis, "
          f"{final.unique_population_routes} rotas distintas, "
          f"{final.duplicate_population_routes} duplicatas.")
    print(f"Avaliações: {final.feasible_evaluations}/{final.evaluations} viáveis, "
          f"{final.unique_evaluated_routes} rotas distintas.")
    print(f"Fronteira: {len(run.front)} rotas distintas. "
          f"{len(selected)} representadas no mapa.")
    print(f"Resultados salvos em {output}")
    return 0
