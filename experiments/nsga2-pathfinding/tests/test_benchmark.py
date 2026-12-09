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

from src.algorithms.path_problem import evaluate_route, obstacle_penalties
from src.environment.dynamic import DynamicEnvironment
from src.environment.movingai import load_map
from src.experiments.metrics import HypervolumeScale
from src.main import DEMO_DIR, main
from src.pathfinding.path import validate_path


def test_hypervolume_uses_common_scale_and_ignores_dominated_points() -> None:
    scale = HypervolumeScale((10.0, 0.5, 20.0))
    first = (5.0, 0.25, 10.0)
    second = (2.0, 0.4, 10.0)
    dominated = (6.0, 0.3, 15.0)

    assert scale.measure([]) == 0
    assert scale.measure([first]) == pytest.approx(0.6**3)
    assert scale.measure([first, dominated, first]) == pytest.approx(0.6**3)
    assert scale.measure([first, second]) == pytest.approx(0.6**3 + 0.3 * 0.3 * 0.6)
    with pytest.raises(ValueError, match="limites analíticos"):
        scale.measure([(11.0, 0.25, 10.0)])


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
                if line.get_label() in ("continuous", "fixed", "adaptive"):
                    curves[line.get_label()] = line.get_ydata().tolist()
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_hv)
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump({
        "map": str(DEMO_DIR / "demo.map"), "scenario": str(DEMO_DIR / "demo.scen"),
        "scenario_lines": [2], "seeds": [11, 42], "population": 8, "generations": 4,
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
            "algorithm": "continuous", "seed": 0, "front": "previous-generation",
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

    def read_table(name: str) -> list[dict[str, str]]:
        with (batch / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    summaries = read_table("summary.csv")
    assert len(summaries) == 6
    assert {row["evaluations"] for row in summaries} == {"48"}
    assert {row["schedule_sha256"] for row in summaries} == {digest}
    for run in metadata["runs"]:
        folder = batch / "runs" / run["run_id"]
        assert (folder / "schedule.json").read_bytes() == schedule.read_bytes()
        assert (folder / "config.yaml").is_file()
        local = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        assert local["algorithm_version"]["source_sha256"] == metadata["source_sha256"]

    fronts: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    for row in read_table("pareto_solutions.csv"):
        route = tuple(tuple(point) for point in json.loads(row["route"]))
        revision = int(row["environment_revision"])
        assert validate_path(grids[revision], route, start, goal)
        objectives = (float(row["f1_length"]), float(row["f2_obstacle_proximity"]), float(row["f3_turns"]))
        assert evaluate_route(route, penalties[revision]) == pytest.approx(objectives)
        fronts[(row["run_id"], row["generation"])].append(objectives)

    samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    history = read_table("generations.csv")
    assert len(history) == 24
    for row in history:
        objectives = fronts[(row["run_id"], row["generation"])]
        hv = float(row["hypervolume"])
        assert hv == pytest.approx(scale.measure(objectives))
        assert int(row["pareto_routes"]) == len(objectives)
        samples[row["algorithm"]][row["generation"]].append(hv)
    assert len(read_table("changes.csv")) == 12
    assert len(curves) == 3
    for algorithm, curve in curves.items():
        assert curve == pytest.approx([median(samples[algorithm][str(g)]) for g in range(1, 5)])
    plots = list(batch.rglob("*.png"))
    assert len(plots) == 14
    for plot in plots:
        with Image.open(plot) as image:
            image.verify()
