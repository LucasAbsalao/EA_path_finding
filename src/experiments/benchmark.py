"""Execução em lote de cenários Moving AI com seeds pareadas."""

import json
import platform
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
from multiprocessing import get_context
from os.path import relpath
from pathlib import Path, PureWindowsPath
from shutil import copyfile
from tempfile import mkdtemp
from time import perf_counter

import yaml

from src.algorithms.full_path_common import FullPathRun
from src.algorithms.full_path_nsga2 import run_full_path
from src.algorithms.response import CCMOResponse, STRATEGIES, ResponseStrategy, parse_strategy
from src.algorithms.run_metrics import ChangeMetrics
from src.environment.dynamic import DynamicEnvironment
from src.environment.movingai import load_map, load_scenarios

from .astar_reference import build_references
from .benchmark_baseline import BaselineRun, PairedResult, load_baseline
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


def _execute_run(
    environment: DynamicEnvironment, population: int, generations: int, seed: int,
    strategy: ResponseStrategy | CCMOResponse,
) -> tuple[FullPathRun, list[ChangeMetrics], float]:
    started = perf_counter()
    monitor, metrics = run_full_path(
        environment, population, generations, seed,
        strategy=strategy, record_fronts=True,
    )
    return monitor, metrics, perf_counter() - started


def _plot_group(
    output: Path, environment: DynamicEnvironment, runs: Sequence[RunResult],
    algorithms: Sequence[str], line: int, baseline: dict[str, BaselineRun],
) -> None:
    from src.visualization.benchmark import plot_benchmark_pareto, plot_objectives, plot_quality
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
    plot_objectives(runs, algorithms, generations, output / "objectives.png", scenario_line=line)
    plot_benchmark_pareto(runs, algorithms, output / "pareto.png", scenario_line=line,
                          baseline={run_id: ref.front for run_id, ref in baseline.items()})


def run_benchmark(config_path: Path) -> int:
    import matplotlib

    matplotlib.use("Agg")
    from src.visualization.benchmark import plot_paired_results, plot_run_pareto, plot_times
    from src.visualization.plot import plot_routes

    values = read_yaml_config(config_path)
    baseline_name = values.get("comparison_baseline")
    if "comparison_baseline" in values and (not isinstance(baseline_name, str) or not baseline_name.strip()):
        raise ValueError("comparison_baseline deve ser o caminho de um lote anterior")
    baseline_path = (config_path.parent / baseline_name).resolve() if baseline_name else None
    scenario_name = values.get("scenario")
    if not isinstance(scenario_name, str) or not scenario_name.strip():
        raise ValueError("scenario deve ser o caminho de um arquivo .scen")
    scenario_path = config_path.parent / scenario_name
    scenario_lines = _int_list(values.get("scenario_lines"), "scenario_lines", 2)
    seeds = _int_list(values.get("seeds"), "seeds", 0)
    workers = values.get("workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers deve ser um inteiro maior ou igual a 1")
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
    saved_plans: dict[int, Path] = {}
    placement = None
    if mode == "dynamic":
        options = values.get("environment")
        if not isinstance(options, dict) or "schedule" in options:
            raise ValueError("o lote exige environment.changes ou environment.schedules")
        if "schedules" in options:
            paths = options["schedules"]
            if (set(options) - {"schedules", "placement"} or not isinstance(paths, dict)
                    or any(type(line) is not int for line in paths) or set(paths) != set(scenario_lines)
                    or any(not isinstance(path, str) or not path.strip() for path in paths.values())):
                raise ValueError("environment.schedules exige um caminho de plano para cada linha do lote")
            placement = options.get("placement")
            if placement not in (None, "random", "targeted"):
                raise ValueError("environment.placement deve ser random ou targeted")
            saved_plans = {line: config_path.parent / path for line, path in paths.items()}
        else:
            if not isinstance(options.get("changes"), list):
                raise ValueError("o lote exige environment.changes ou environment.schedules")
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
        if saved_plans:
            environment = DynamicEnvironment.load(saved_plans[line], grid, case.start, case.goal)
            if environment.changes and environment.changes[-1].spec.generation > config.generations:
                raise ValueError("há mudanças programadas além da última geração")
        elif environment_settings is not None:
            environment = plan_environment(grid, case_config, environment_settings)
        else:
            environment = DynamicEnvironment(grid, case.start, case.goal, 0, ())
        environments[line] = environment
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
    map_hash = sha256(saved_map.read_bytes()).hexdigest()
    schedules = {}
    for line, environment in environments.items():
        schedule = plans / f"line-{line}.json"
        if saved_plans:
            copyfile(saved_plans[line], schedule)
        else:
            environment.save(schedule)
        schedules[line] = (schedule, sha256(schedule.read_bytes()).hexdigest())
    baseline = {}
    if baseline_path is not None:
        expected = {(line, name, seed): schedules[line][1]
                    for line in scenario_lines for name in algorithms for seed in seeds}
        baseline = load_baseline(baseline_path, expected, scale=scale, map_hash=map_hash,
                                 population=config.population, generations=config.generations)

    copyfile(config_path, output / "requested_config.yaml")
    batch_config = {
        **values, "map": saved_map.relative_to(output).as_posix(),
        "scenario": saved_scenarios.relative_to(output).as_posix(), "output_dir": "repeated_runs",
        "mode": mode, "population": config.population, "generations": config.generations,
        "algorithms": algorithms, "engines": ["full_path"],
    }
    if saved_plans:
        batch_config["environment"] = {
            **values["environment"], "schedules": {line: f"schedules/line-{line}.json" for line in scenario_lines},
        }
    elif environment_settings is not None:
        batch_config["environment"] = environment_settings
    if baseline_path is not None:
        batch_config["comparison_baseline"] = baseline_path.as_posix()
    (output / "config.yaml").write_text(yaml.safe_dump(batch_config, sort_keys=False), encoding="utf-8")
    versions = dict(sorted((package.metadata["Name"], package.version) for package in distributions()
                           if package.metadata["Name"]))
    source_digest = _source_sha256()
    common_metadata = {
        "format_version": 5, "mode": mode, "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": versions, "source_sha256": source_digest,
        "map": {"name": saved_map.name, "width": grid.width, "height": grid.height,
                "sha256": map_hash, "source": source},
        "scenario_file": {"name": saved_scenarios.name,
                          "sha256": sha256(saved_scenarios.read_bytes()).hexdigest()},
        "hypervolume": {"method": "analytic-grid-bounds", "lower": [0, 0], **asdict(scale)},
        "environment_placement": placement,
    }
    if saved_plans:
        common_metadata["environment_replayed"] = True
    elif placement == "targeted":
        common_metadata["environment_reference"] = {
            "engine": "full_path", "algorithm": "continuous", "seed": environment_settings["reference_seed"],
            "front": "previous-generation",
        }
    if baseline_path is not None:
        common_metadata["comparison_baseline"] = baseline_path.as_posix()
    results: list[RunResult] = []
    folders: list[Path] = []
    case_metadata = []
    reference_rows = []
    paired_results = []
    print(f"Lote em {output} (workers={workers})", flush=True)
    pool_context = (
        ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
        if workers > 1 else nullcontext()
    )
    with pool_context as executor:
        for line, environment in environments.items():
            scenario = scenarios[line]
            schedule, schedule_hash = schedules[line]
            references = references_by_line[line]
            for revision, reference in enumerate(references):
                length, proximity = reference.objectives
                reference_rows.append({
                    "scenario_line": line, "schedule_sha256": schedule_hash,
                    "environment_revision": revision, "generation": reference.generation,
                    "f1_length": length, "f2_obstacle_proximity": proximity,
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
            jobs = [(seed, name, strategy) for seed in seeds for name, strategy in runs_by_algorithm.items()]

            def finalize_run(
                seed: int, name: str, strategy: ResponseStrategy | CCMOResponse,
                monitor: FullPathRun, metrics: list[ChangeMetrics], elapsed: float,
            ) -> tuple[RunResult, Path, BaselineRun | None, PairedResult | None]:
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
                result = write_run_tables(
                    folder, identity, elapsed, monitor, metrics, scale, config.population, references,
                )
                reference_run = baseline.get((line, name, seed))
                selection = representative_indices(result.final_front)
                plot_run_pareto(result, folder / "pareto.svg",
                                baseline=reference_run.front if reference_run else (),
                                selected=selection)
                paired = None
                if reference_run:
                    hv = result.generations[-1].hypervolume
                    paired = PairedResult(
                        line, name, seed, schedule_hash, reference_run.hypervolume, hv,
                        hv - reference_run.hypervolume, reference_run.seconds, elapsed,
                        100 * (elapsed / reference_run.seconds - 1),
                    )
                final_grid = environment.changes[-1].after if environment.changes else environment.initial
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
                return result, folder, reference_run, paired

            completed: dict[tuple[int, str], tuple[RunResult, Path, BaselineRun | None, PairedResult | None]] = {}
            if executor is None:
                for seed, name, strategy in jobs:
                    monitor, metrics, elapsed = _execute_run(
                        environment, config.population, config.generations, seed, strategy,
                    )
                    completed[(seed, name)] = finalize_run(seed, name, strategy, monitor, metrics, elapsed)
            else:
                futures = {
                    executor.submit(
                        _execute_run, environment, config.population, config.generations, seed, strategy,
                    ): (seed, name, strategy)
                    for seed, name, strategy in jobs
                }
                for future in as_completed(futures):
                    seed, name, strategy = futures[future]
                    monitor, metrics, elapsed = future.result()
                    completed[(seed, name)] = finalize_run(seed, name, strategy, monitor, metrics, elapsed)

            group = []
            group_baseline = {}
            for seed, name, _ in jobs:
                result, folder, reference_run, paired = completed[(seed, name)]
                group.append(result)
                folders.append(folder)
                if reference_run is not None:
                    group_baseline[result.identity.run_id] = reference_run
                if paired is not None:
                    paired_results.append(paired)
            series = [run.identity.series for run in group if run.identity.seed == seeds[0]]
            _plot_group(output / "figures" / f"line-{line}", environment, group, series, line, group_baseline)
            results.extend(group)

    combine_tables(output, folders)
    write_csv(output / "astar_reference.csv", list(reference_rows[0]), reference_rows)
    plot_times(results, scenario_lines, series, output / "figures" / "runtime.png")
    if paired_results:
        rows = [asdict(result) for result in paired_results]
        write_csv(output / "paired_comparison.csv", list(rows[0]), rows)
        plot_paired_results(paired_results, algorithms, output / "figures" / "paired-hv-runtime.png")
    write_report(output / "report.md", saved_map.name, source, scale, results, scenario_lines, series,
                 paired=bool(paired_results))
    _write_json(output / "metadata.json", {
        **common_metadata, "created_at_utc": timestamp.isoformat(), "population": config.population,
        "generations": config.generations, "algorithms": algorithms, "engines": ["full_path"], "seeds": seeds,
        "scenarios": case_metadata, "runs": [asdict(run.identity) for run in results],
    })
    print(f"Relatório em {output / 'report.md'}")
    return 0
