"""Execução em lote de cenários Moving AI com seeds pareadas."""

import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
from os.path import relpath
from pathlib import Path, PureWindowsPath
from shutil import copyfile
from tempfile import mkdtemp
from time import perf_counter

import yaml

from src.algorithms.full_path_nsga2 import run_full_path
from src.algorithms.response import STRATEGIES, parse_strategy
from src.environment.dynamic import DynamicEnvironment
from src.environment.movingai import load_map, load_scenarios

from .astar_reference import build_references
from .benchmark_results import RunID, RunResult, combine_tables, write_csv, write_report, write_run_tables
from .dynamic import plan_environment
from .metrics import HypervolumeScale
from .static import parse_run_config, read_yaml_config, representative_indices


def _int_list(value: object, key: str, minimum: int) -> list[int]:
    if not isinstance(value, list) or not value or any(type(x) is not int or x < minimum for x in value):
        raise ValueError(f"{key} deve ser uma lista de inteiros maiores ou iguais a {minimum}")
    if len(set(value)) != len(value):
        raise ValueError(f"{key} deve conter valores distintos")
    return value


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _source_sha256() -> str:
    source = Path(__file__).resolve().parents[1]
    digest = sha256()
    for file in sorted(source.rglob("*.py")):
        digest.update(file.relative_to(source).as_posix().encode("utf-8") + b"\0")
        digest.update(sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def _plot_group(
    output: Path, environment: DynamicEnvironment, runs: Sequence[RunResult],
    algorithms: Sequence[str], line: int,
) -> None:
    from src.visualization.benchmark import plot_benchmark_pareto, plot_quality
    from src.visualization.plot import plot_routes

    output.mkdir(parents=True)
    for event in environment.changes:
        generation = event.spec.generation
        changed = [edit.point for edit in event.edits]
        for label, grid, title in (("before", event.before, "antes"), ("after", event.after, "depois")):
            plot_routes(grid, [], environment.start, environment.goal, output / f"g{generation:03d}_{label}.png",
                        title=f"Linha {line} · Geração {generation} · {title}", changed_cells=changed)
    generations = [event.spec.generation for event in environment.changes]
    for measure in ("hypervolume", "feasible_rate"):
        plot_quality(runs, algorithms, generations, output / f"{measure}.png",
                     scenario_line=line, measure=measure)
    plot_benchmark_pareto(runs, algorithms, output / "pareto.png", scenario_line=line)


def run_benchmark(config_path: Path) -> int:
    from src.visualization.benchmark import plot_times
    from src.visualization.plot import plot_routes

    values = read_yaml_config(config_path)
    scenario_name = values.get("scenario")
    if not isinstance(scenario_name, str) or not scenario_name.strip():
        raise ValueError("scenario deve ser o caminho de um arquivo .scen")
    scenario_path = config_path.parent / scenario_name
    scenario_lines = _int_list(values.get("scenario_lines"), "scenario_lines", 2)
    seeds = _int_list(values.get("seeds"), "seeds", 0)
    if values.get("engines", ["full_path"]) != ["full_path"]:
        raise ValueError("engines deve conter apenas full_path")
    mode = values.get("mode", "dynamic")
    if mode not in ("static", "dynamic"):
        raise ValueError("mode deve ser static ou dynamic")
    if mode == "static":
        if "environment" in values or values.get("algorithms", ["nsga2"]) != ["nsga2"]:
            raise ValueError("mode static usa apenas nsga2 e dispensa environment")
        runs_by_algorithm = {"nsga2": parse_strategy("continuous")}
    else:
        names = values.get("algorithms", list(STRATEGIES))
        if not isinstance(names, list) or not names:
            raise ValueError("algorithms deve ser uma lista de estratégias")
        strategies = [parse_strategy(name) for name in names]
        runs_by_algorithm = {strategy.name: strategy for strategy in strategies}
        if len(runs_by_algorithm) != len(strategies):
            raise ValueError("algorithms deve conter estratégias distintas")
    algorithms = list(runs_by_algorithm)

    scenarios = {case.line_number: case for case in load_scenarios(scenario_path)}
    if any(line not in scenarios for line in scenario_lines):
        raise ValueError("scenario_lines deve apontar para linhas de dados no arquivo .scen")
    first = scenarios[scenario_lines[0]]
    config = parse_run_config(config_path, {**values, "start": list(first.start), "goal": list(first.goal)})
    grid = load_map(config.map_path)
    source = values.get("benchmark_source")
    if source is not None and (not isinstance(source, str) or not source.startswith(("https://", "http://"))):
        raise ValueError("benchmark_source deve ser uma URL HTTP(S)")
    environment_settings = None
    placement = None
    if mode == "dynamic":
        options = values.get("environment")
        if not isinstance(options, dict) or not isinstance(options.get("changes"), list) or "schedule" in options:
            raise ValueError("o lote usa environment.changes para gerar um plano por cenário")
        placement = options.get("placement", "random")
        environment_settings = {"seed": options.get("seed", 123), **options, "placement": placement}
        if placement == "targeted":
            environment_settings.setdefault("reference_seed", 0)
    environments = {}
    for line in scenario_lines:
        case = scenarios[line]
        if (PureWindowsPath(case.map_name).name.casefold() != config.map_path.name.casefold()
                or (case.width, case.height) != (grid.width, grid.height)):
            raise ValueError(f"linha {line}: nome ou dimensões incompatíveis com o mapa do lote")
        case_config = replace(config, start=case.start, goal=case.goal)
        environments[line] = (
            plan_environment(grid, case_config, environment_settings) if environment_settings is not None
            else DynamicEnvironment(grid, case.start, case.goal, 0, ())
        )
    scale = HypervolumeScale.from_grid(grid)
    references_by_line = {
        line: build_references(environment, scale, scenarios[line].optimal_length)
        for line, environment in environments.items()
    }

    timestamp = datetime.now(timezone.utc)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=timestamp.strftime("%Y%m%dT%H%M%SZ-"), dir=config.output_dir.resolve()))
    inputs = output / "inputs"
    plans = output / "schedules"
    inputs.mkdir()
    plans.mkdir()
    saved_map = Path(copyfile(config.map_path, inputs / config.map_path.name))
    saved_scenarios = Path(copyfile(scenario_path, inputs / scenario_path.name))
    copyfile(config_path, output / "requested_config.yaml")
    batch_config = {
        **values, "map": saved_map.relative_to(output).as_posix(),
        "scenario": saved_scenarios.relative_to(output).as_posix(), "output_dir": "repeated_runs",
        "mode": mode, "population": config.population, "generations": config.generations,
        "algorithms": algorithms, "engines": ["full_path"],
    }
    if environment_settings is not None:
        batch_config["environment"] = environment_settings
    (output / "config.yaml").write_text(yaml.safe_dump(batch_config, sort_keys=False), encoding="utf-8")
    versions = dict(sorted((package.metadata["Name"], package.version) for package in distributions()
                           if package.metadata["Name"]))
    source_digest = _source_sha256()
    common_metadata = {
        "format_version": 4, "mode": mode, "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": versions, "source_sha256": source_digest,
        "map": {"name": saved_map.name, "width": grid.width, "height": grid.height,
                "sha256": sha256(saved_map.read_bytes()).hexdigest(), "source": source},
        "scenario_file": {"name": saved_scenarios.name,
                          "sha256": sha256(saved_scenarios.read_bytes()).hexdigest()},
        "hypervolume": {"method": "analytic-grid-bounds", "lower": [0, 0, 0], **asdict(scale)},
        "environment_placement": placement,
    }
    if placement == "targeted":
        common_metadata["environment_reference"] = {
            "engine": "full_path", "algorithm": "continuous", "seed": environment_settings["reference_seed"],
            "front": "previous-generation",
        }
    results: list[RunResult] = []
    folders: list[Path] = []
    case_metadata = []
    reference_rows = []
    print(f"Lote em {output}", flush=True)
    for line, environment in environments.items():
        scenario = scenarios[line]
        schedule = plans / f"line-{line}.json"
        environment.save(schedule)
        schedule_hash = sha256(schedule.read_bytes()).hexdigest()
        references = references_by_line[line]
        for revision, reference in enumerate(references):
            length, proximity, turns = reference.objectives
            reference_rows.append({
                "scenario_line": line, "schedule_sha256": schedule_hash,
                "environment_revision": revision, "generation": reference.generation,
                "f1_length": length, "f2_obstacle_proximity": proximity, "f3_turns": turns,
                "hypervolume": reference.hypervolume, "search_seconds": reference.search_seconds,
                "nodes_expanded": reference.nodes_expanded,
                "movingai_optimal_length": reference.movingai_optimal_length,
                "movingai_match": reference.movingai_match,
                "route": json.dumps(reference.route, separators=(",", ":")),
            })
        case_data = {
            **asdict(scenario), "environment_seed": environment.seed, "schedule_sha256": schedule_hash,
            "schedule": schedule.relative_to(output).as_posix(),
            "new_candidate_budget": config.population * config.generations,
        }
        case_metadata.append(case_data)
        group = []
        for seed in seeds:
            for name, strategy in runs_by_algorithm.items():
                run_id = f"line-{line}-full_path-{name}-seed-{seed}"
                identity = RunID(run_id, line, name, seed, schedule_hash)
                folder = output / "runs" / run_id
                folder.mkdir(parents=True)
                copyfile(schedule, folder / "schedule.json")
                effective = {
                    "map": Path(relpath(saved_map, folder)).as_posix(), "start": list(scenario.start),
                    "goal": list(scenario.goal), "population": config.population, "generations": config.generations,
                    "seed": seed, "engine": "full_path", "output_dir": "replay",
                }
                if mode == "dynamic":
                    effective.update(algorithm=name, environment={"schedule": "schedule.json"})
                (folder / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
                started = perf_counter()
                monitor, metrics = run_full_path(
                    environment, config.population, config.generations, seed,
                    strategy=strategy, record_fronts=True,
                )
                elapsed = perf_counter() - started
                result = write_run_tables(
                    folder, identity, elapsed, monitor, metrics, scale, config.population, references,
                )
                group.append(result)
                folders.append(folder)
                final_grid = environment.changes[-1].after if environment.changes else environment.initial
                selection = representative_indices(result.final_front)
                routes = [(f"Rota {i + 1}", result.final_front[i].route) for i in selection]
                plot_routes(final_grid, routes,
                            scenario.start, scenario.goal, folder / "routes.png", title=run_id)
                _write_json(folder / "metadata.json", {
                    **common_metadata, **asdict(identity), "scenario": case_data,
                    "algorithm_version": {
                        "implementation": type(strategy).__name__ if mode == "dynamic" else "NSGA2",
                        "source_sha256": source_digest,
                        "project": versions.get("nsga2-pathfinding"),
                    },
                })
                print(f"{run_id} concluída · {monitor.history[-1].evaluations} avaliações · {elapsed:.2f} s",
                      flush=True)
        series = [run.identity.series for run in group if run.identity.seed == seeds[0]]
        _plot_group(output / "figures" / f"line-{line}", environment, group, series, line)
        results.extend(group)

    combine_tables(output, folders)
    write_csv(output / "astar_reference.csv", list(reference_rows[0]), reference_rows)
    plot_times(results, scenario_lines, series, output / "figures" / "runtime.png")
    write_report(output / "report.md", saved_map.name, source, scale, results, scenario_lines, series)
    _write_json(output / "metadata.json", {
        **common_metadata, "created_at_utc": timestamp.isoformat(), "population": config.population,
        "generations": config.generations, "algorithms": algorithms, "engines": ["full_path"], "seeds": seeds,
        "scenarios": case_metadata, "runs": [asdict(run.identity) for run in results],
    })
    print(f"Relatório em {output / 'report.md'}")
    return 0
