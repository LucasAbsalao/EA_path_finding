import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

import pytest
import yaml
from PIL import Image
from matplotlib.figure import Figure

from src.algorithms.full_path_nsga2 import run_full_path
from src.algorithms.path_problem import evaluate_route, obstacle_penalties
from src.algorithms.run_metrics import Solution
from src.environment.dynamic import ChangeSpec, DynamicEnvironment
from src.environment.movingai import load_map, load_scenarios
from src.experiments.astar_reference import AStarReference, compare_front
from src.experiments.metrics import HypervolumeScale
from src.main import DEMO_DIR, main
from src.pathfinding.astar import astar
from src.pathfinding.path import validate_path


def read_table(folder: Path, name: str) -> list[dict[str, str]]:
    with (folder / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_hypervolume_uses_common_scale_and_ignores_dominated_points() -> None:
    scale = HypervolumeScale((10.0, 0.5))
    first = (5.0, 0.25)
    second = (2.0, 0.4)
    dominated = (6.0, 0.3)

    assert scale.measure([]) == 0
    assert scale.measure([first]) == pytest.approx(0.6**2)
    assert scale.measure([first, dominated, first]) == pytest.approx(0.6**2)
    assert scale.measure([first, second]) == pytest.approx(0.6**2 + 0.3 * 0.3)
    with pytest.raises(ValueError, match="limites analíticos"):
        scale.measure([(11.0, 0.25)])


def test_astar_comparison_pairs_each_improvement_with_its_route_length() -> None:
    reference = AStarReference(1, (), (10.0, 0.4), 0.0, 0.0, 0, None, None)
    same = Solution((), reference.objectives)
    farther = Solution((), (11.0, 0.3))
    comparison = compare_front([same, farther], reference)

    assert comparison.length_delta == 0
    assert comparison.best_clearance_reduction_pct == pytest.approx(25)
    assert comparison.best_clearance_length_delta == 1
    assert not comparison.dominates
    assert compare_front([Solution((), (10.0, 0.35))], reference).dominates
    assert compare_front([], reference).length_delta is None


@pytest.mark.parametrize("placement", ["random", "targeted"])
def test_benchmark_artifacts_share_schedule_and_reproduce_plotted_hv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    curves: dict[str, list[float]] = {}
    savefig = Figure.savefig

    def capture_hv(figure: Figure, path: Path, **kwargs: Any) -> None:
        if path.name == "hypervolume.png":
            for line in figure.axes[0].lines:
                if line.get_label() in ("full_path / continuous", "full_path / fixed", "full_path / adaptive"):
                    curves[line.get_label().split(" / ")[1]] = line.get_ydata().tolist()
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_hv)
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({
        "map": str(DEMO_DIR / "demo.map"), "scenario": str(DEMO_DIR / "demo.scen"),
        "scenario_lines": [2], "seeds": [11, 42], "population": 8, "generations": 8,
        "output_dir": "bench", "environment": {"seed": 123, "placement": placement, "changes": [
            {"generation": 2, "action": "add", "intensity": "moderada"},
            {"generation": 3, "action": "toggle", "intensity": "forte", "region": [2, 1, 10, 7]},
        ]},
    }), encoding="utf-8")

    assert main(["experiment", "--config", str(config)]) == 0
    batch, = (tmp_path / "bench").iterdir()
    assert (batch / "report.md").is_file()
    metadata = json.loads((batch / "metadata.json").read_text(encoding="utf-8"))
    assert len(metadata["runs"]) == 6 and "pymoo" in metadata["dependencies"]
    assert metadata["environment_placement"] == placement
    if placement == "targeted":
        assert metadata["environment_reference"] == {
            "engine": "full_path", "algorithm": "continuous", "seed": 0, "front": "previous-generation",
        }
    scenario, = metadata["scenarios"]
    schedule = batch / scenario["schedule"]
    digest = sha256(schedule.read_bytes()).hexdigest()
    assert digest == scenario["schedule_sha256"]
    start, goal = tuple(scenario["start"]), tuple(scenario["goal"])
    grid = load_map(batch / "inputs" / "demo.map")
    env = DynamicEnvironment.load(schedule, grid, start, goal)
    grids = [grid, *(event.after for event in env.changes)]
    penalties = [obstacle_penalties(snapshot) for snapshot in grids]
    scale = HypervolumeScale.from_grid(grid)
    assert list(scale.reference) == metadata["hypervolume"]["reference"]

    references = read_table(batch, "astar_reference.csv")
    assert [row["generation"] for row in references] == ["1", "2", "3"]
    for revision, row in enumerate(references):
        route = tuple(tuple(point) for point in json.loads(row["route"]))
        assert route == tuple(astar(grids[revision], start, goal))
        objectives = evaluate_route(route, penalties[revision])
        assert [float(row[key]) for key in ("f1_length", "f2_obstacle_proximity")] == pytest.approx(
            objectives
        )
        assert float(row["hypervolume"]) == pytest.approx(scale.measure([objectives]))
        assert row["environment_revision"] == str(revision)
        assert row["schedule_sha256"] == digest
        assert row["movingai_match"] == ("True" if revision == 0 else "")

    summaries = read_table(batch, "summary.csv")
    assert len(summaries) == 6
    assert {row["engine"] for row in summaries} == {"full_path"}
    assert all(int(r["evaluations"]) == 64 + int(r["reevaluations"]) for r in summaries)
    assert {row["schedule_sha256"] for row in summaries} == {digest}
    for run in metadata["runs"]:
        folder = batch / "runs" / run["run_id"]
        assert (folder / "schedule.json").read_bytes() == schedule.read_bytes()
        assert (folder / "config.yaml").is_file()
        local = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        assert local["algorithm_version"]["source_sha256"] == metadata["source_sha256"]

    fronts: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in read_table(batch, "pareto_solutions.csv"):
        route = tuple(tuple(point) for point in json.loads(row["route"]))
        revision = int(row["environment_revision"])
        assert validate_path(grids[revision], route, start, goal)
        objectives = (float(row["f1_length"]), float(row["f2_obstacle_proximity"]))
        assert evaluate_route(route, penalties[revision]) == pytest.approx(objectives)
        fronts[(row["run_id"], row["generation"])].append(objectives)

    samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    history = read_table(batch, "generations.csv")
    assert len(history) == 48
    for row in history:
        objectives = fronts[(row["run_id"], row["generation"])]
        hv = float(row["hypervolume"])
        assert hv == pytest.approx(scale.measure(objectives))
        assert int(row["pareto_routes"]) == len(objectives)
        reference = references[int(row["environment_revision"])]
        assert row["astar_hypervolume"] == reference["hypervolume"]
        if objectives:
            assert float(row["vs_astar_length_delta"]) == pytest.approx(
                min(f[0] for f in objectives) - float(reference["f1_length"])
            )
        samples[row["algorithm"]][row["generation"]].append(hv)
    changes = read_table(batch, "changes.csv")
    assert len(changes) == 12
    for row in changes:
        revision = int(row["generation"]) - 1
        assert row["astar_hypervolume_before"] == references[revision - 1]["hypervolume"]
        assert row["astar_hypervolume_after_generation"] == references[revision]["hypervolume"]
        assert row["astar_hypervolume_after_5_generations"] == (
            "" if revision == 1 else references[revision]["hypervolume"]
        )
    assert len(curves) == 3
    for algorithm, curve in curves.items():
        assert curve == pytest.approx([median(samples[algorithm][str(g)]) for g in range(1, 9)])
    plots = list(batch.rglob("*.png"))
    assert len(plots) == 14
    for plot in plots:
        with Image.open(plot) as image:
            image.verify()
    assert (batch / "figures/line-2/pareto.svg").is_file()
    index = (batch / "pareto-index.md").read_text(encoding="utf-8")
    for run in metadata["runs"]:
        relative = f"runs/{run['run_id']}/pareto.svg"
        assert "<svg" in (batch / relative).read_text(encoding="utf-8")
        assert relative in index


def test_benchmark_replays_exact_saved_plan_for_each_scenario(tmp_path: Path) -> None:
    grid = load_map(DEMO_DIR / "demo.map")
    scenarios = load_scenarios(DEMO_DIR / "demo.scen")
    paths = {}
    for case in scenarios:
        path = tmp_path / f"plan-{case.line_number}.json"
        DynamicEnvironment.generate(
            grid, case.start, case.goal, [ChangeSpec(2, "add", "moderada")], case.line_number,
        ).save(path)
        path.write_bytes(path.read_bytes() + b"\n")
        paths[case.line_number] = path.name

    config = tmp_path / "replay.yaml"
    config.write_text(yaml.safe_dump({
        "map": str(DEMO_DIR / "demo.map"), "scenario": str(DEMO_DIR / "demo.scen"),
        "scenario_lines": list(paths), "seeds": [42], "population": 4, "generations": 2,
        "algorithms": ["ccmo"], "output_dir": "replayed",
        "environment": {"placement": "targeted", "schedules": paths},
    }), encoding="utf-8")

    assert main(["experiment", "--config", str(config)]) == 0
    batch, = (tmp_path / "replayed").iterdir()
    effective = yaml.safe_load((batch / "config.yaml").read_text(encoding="utf-8"))
    for row in read_table(batch, "summary.csv"):
        line = int(row["scenario_line"])
        saved = batch / effective["environment"]["schedules"][line]
        assert saved.read_bytes() == (tmp_path / paths[line]).read_bytes()
        assert row["schedule_sha256"] == sha256(saved.read_bytes()).hexdigest()

    effective.update(comparison_baseline=".", output_dir="with-baseline")
    paired_config = batch / "with-baseline.yaml"
    paired_config.write_text(yaml.safe_dump(effective), encoding="utf-8")
    assert main(["experiment", "--config", str(paired_config)]) == 0
    compared, = (batch / "with-baseline").iterdir()
    paired = read_table(compared, "paired_comparison.csv")
    assert len(paired) == 2
    assert all(float(row["hypervolume_delta"]) == pytest.approx(0) for row in paired)
    assert all(float(row["baseline_seconds"]) > 0 and float(row["current_seconds"]) > 0 for row in paired)
    assert (compared / "figures/paired-hv-runtime.svg").is_file()
    run_plot, *_ = sorted(compared.glob("runs/*/pareto.svg"))
    assert "Lote de referência (f1 e f2)" in run_plot.read_text(encoding="utf-8")

    changed = batch / effective["environment"]["schedules"][scenarios[0].line_number]
    changed.write_bytes(changed.read_bytes() + b"\n")
    assert main(["experiment", "--config", str(paired_config)]) == 2


def test_static_benchmark_shares_astar_and_preserves_nsga2_front(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({
        "mode": "static",
        "map": str(DEMO_DIR / "demo.map"), "scenario": str(DEMO_DIR / "demo.scen"),
        "scenario_lines": [2], "seeds": [11, 42], "population": 8, "generations": 4,
        "output_dir": "bench",
    }), encoding="utf-8")
    assert main(["experiment", "--config", str(config)]) == 0
    batch, = (tmp_path / "bench").iterdir()
    reference, = read_table(batch, "astar_reference.csv")
    assert reference["environment_revision"] == "0"
    assert reference["movingai_match"] == "True"
    assert int(reference["nodes_expanded"]) > 0
    assert not read_table(batch, "changes.csv")
    summaries = read_table(batch, "summary.csv")
    assert {row["algorithm"] for row in summaries} == {"nsga2"}
    assert {row["engine"] for row in summaries} == {"full_path"}
    assert {row["evaluations"] for row in summaries} == {"32"}
    assert {row["new_candidates"] for row in summaries} == {"32"}
    assert {row["astar_hypervolume"] for row in summaries} == {reference["hypervolume"]}
    grid = load_map(DEMO_DIR / "demo.map")
    start, goal = (1, 1), (10, 2)
    environment = DynamicEnvironment(grid, start, goal, 0, ())
    rows = read_table(batch, "pareto_solutions.csv")
    for seed in (11, 42):
        expected, _ = run_full_path(environment, 8, 4, seed, record_fronts=True)
        final_routes = {
            tuple(tuple(point) for point in json.loads(row["route"]))
            for row in rows if row["seed"] == str(seed) and row["generation"] == "4"
        }
        assert final_routes == {solution.route for solution in expected.front}
    assert rows and "waypoints" not in rows[0]


def test_dynamic_benchmark_preserves_the_same_candidate_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({
        "engines": ["full_path"],
        "map": str(DEMO_DIR / "demo.map"), "scenario": str(DEMO_DIR / "demo.scen"),
        "scenario_lines": [2], "seeds": [42], "population": 8, "generations": 4,
        "output_dir": "bench", "environment": {"seed": 123, "changes": [
            {"generation": 2, "action": "add", "intensity": "moderada"},
            {"generation": 3, "action": "toggle", "intensity": "forte", "region": [2, 1, 10, 7]},
        ]},
    }), encoding="utf-8")
    assert main(["experiment", "--config", str(config)]) == 0
    batch, = (tmp_path / "bench").iterdir()
    summaries = read_table(batch, "summary.csv")
    assert len(summaries) == 3
    assert len({row["schedule_sha256"] for row in summaries}) == 1
    assert len({row["astar_hypervolume"] for row in summaries}) == 1
    assert {row["new_candidates"] for row in summaries} == {"32"}
    assert {row["engine"] for row in summaries} == {"full_path"}
    for row in summaries:
        assert int(row["evaluations"]) == 32 + int(row["reevaluations"])
    assert {row["new_candidates"] for row in read_table(batch, "generations.csv")} == {"8"}
    changes = [row for row in read_table(batch, "changes.csv") if row["engine"] == "full_path"]
    assert len(changes) == 6
    for row in changes:
        assert sum(int(row[name]) for name in ("generated_offspring", "replaced_individuals",
                                               "reference_candidates")) == 8
        assert int(row["reevaluated"]) == 8 - int(row["blocked_population_routes"])
        if row["algorithm"] == "adaptive":
            assert float(row["replacement_rate"]) == pytest.approx(
                0.1 + int(row["blocked_population_routes"]) / 16
            )
    assert any(int(row["reference_candidates"]) for row in changes)
    assert any(not int(row["reevaluated"]) for row in changes)
    assert len(read_table(batch, "astar_reference.csv")) == 3
    environment = DynamicEnvironment.load(
        batch / "schedules" / "line-2.json", load_map(DEMO_DIR / "demo.map"), (1, 1), (10, 2),
    )
    maps = [environment.initial, *(event.after for event in environment.changes if event.edits)]
    for row in read_table(batch, "pareto_solutions.csv"):
        if row["engine"] == "full_path":
            route = tuple(tuple(point) for point in json.loads(row["route"]))
            assert len(set(route)) == len(route)
            assert validate_path(maps[int(row["environment_revision"])], route, environment.start, environment.goal)

    replay = batch / "runs" / "line-2-full_path-adaptive-seed-42" / "config.yaml"
    assert main(["dynamic", "--config", str(replay)]) == 0
    assert read_table(replay.parent / "replay", "history.csv")[-1]["evaluations"] == next(
        row["evaluations"] for row in summaries if row["engine"] == "full_path" and row["algorithm"] == "adaptive"
    )


def test_parallel_workers_matches_sequential_results(tmp_path: Path) -> None:
    base = {
        "map": str(DEMO_DIR / "demo.map"), "scenario": str(DEMO_DIR / "demo.scen"),
        "scenario_lines": [2], "algorithms": ["continuous", "adaptive", "ccmo"],
        "population": 6, "generations": 3, "seeds": [1, 2],
        "environment": {"seed": 7, "changes": [{"generation": 2, "action": "add", "intensity": "forte"}]},
    }
    seq_cfg = tmp_path / "seq.yaml"
    par_cfg = tmp_path / "par.yaml"
    bad_cfg = tmp_path / "bad.yaml"
    seq_cfg.write_text(yaml.safe_dump({**base, "output_dir": "seq", "workers": 1}), encoding="utf-8")
    par_cfg.write_text(yaml.safe_dump({**base, "output_dir": "par", "workers": 2}), encoding="utf-8")
    bad_cfg.write_text(yaml.safe_dump({**base, "output_dir": "bad", "workers": 0}), encoding="utf-8")

    assert main(["experiment", "--config", str(bad_cfg)]) == 2
    assert main(["experiment", "--config", str(seq_cfg)]) == 0
    assert main(["experiment", "--config", str(par_cfg)]) == 0

    seq_batch, = (tmp_path / "seq").iterdir()
    par_batch, = (tmp_path / "par").iterdir()
    seq_rows = read_table(seq_batch, "summary.csv")
    par_rows = read_table(par_batch, "summary.csv")
    fields_to_match = ("run_id", "evaluations", "auxiliary_evaluations", "pareto_routes", "hypervolume")
    assert [{k: r[k] for k in fields_to_match} for r in par_rows] == [
        {k: r[k] for k in fields_to_match} for r in seq_rows
    ]
