import csv
import json
from pathlib import Path

import pytest
import yaml

from src.main import DEMO_DIR, main


def test_demo_generates_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    output = tmp_path / "plots" / "demo.png"

    assert main(["demo", "--output", str(output)]) == 0
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_validate_demo(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([
        "validate", "--map", str(DEMO_DIR / "demo.map"),
        "--scenario", str(DEMO_DIR / "demo.scen"),
    ]) == 0
    assert "2 compatível(is), 0 falha(s), 0 ignorado(s)" in capsys.readouterr().out


def test_validate_scales_map_and_reports_each_outcome(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    grid = tmp_path / "scaled.map"
    grid.write_text("type octile\nheight 2\nwidth 2\nmap\n.O\n..\n", encoding="utf-8")
    scenario = tmp_path / "sample.scen"
    scenario.write_text(
        "version 1\n"
        "0 nested/scaled.map 4 2 0 0 3 1 3.41421\n"
        "0 other.map 4 2 0 0 3 1 7\n"
        "0 scaled.map 4 2 0 0 3 1 3\n"
        "0 scaled.map 4 2 3 0 3 1 1\n",
        encoding="utf-8",
    )

    assert main(["validate", "--map", str(grid), "--scenario", str(scenario)]) == 1
    output = capsys.readouterr().out
    assert "Linha 2 OK" in output
    assert "Linha 3 IGNORADO" in output
    assert "Linha 4 DIVERGENTE" in output
    assert "Linha 5 FALHA" in output


def test_validate_reports_file_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([
        "validate", "--map", str(tmp_path / "missing.map"),
        "--scenario", str(tmp_path / "missing.scen"),
    ]) == 2
    assert "Erro:" in capsys.readouterr().err


def test_static_writes_experiment_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    config = tmp_path / "static.yaml"
    config.write_text(yaml.safe_dump({
        "map": str(DEMO_DIR / "demo.map"), "start": [1, 1], "goal": [10, 2],
        "output_dir": "run", "generations": 4,
    }), encoding="utf-8")

    assert main(["static", "--config", str(config)]) == 0

    output = tmp_path / "run"
    with (output / "solutions.csv").open(encoding="utf-8", newline="") as file:
        solutions = list(csv.DictReader(file))
    with (output / "history.csv").open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    assert solutions and "waypoints" not in solutions[0]
    assert all(json.loads(solution["route"])[0] == [1, 1] for solution in solutions)
    assert len({solution["route"] for solution in solutions}) == len(solutions)
    assert [int(row["generation"]) for row in history] == [1, 2, 3, 4]
    assert history[-1]["evaluations"] == "160"
    assert f"{min(len(solutions), 3)} representadas no mapa" in capsys.readouterr().out
    for name in ("routes.png", "pareto.png"):
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_static_rejects_invalid_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "static.yaml"
    config.write_text("start: [1, 1]\ngoal: [2, 1]\nmap: demo.map\n"
                      "output_dir: run\npopulation: true\n", encoding="utf-8")

    assert main(["static", "--config", str(config)]) == 2
    assert "population deve ser um inteiro" in capsys.readouterr().err


def test_dynamic_writes_snapshots_and_replays_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    config_path = tmp_path / "dynamic.yaml"
    config = {
        "map": str(DEMO_DIR / "demo.map"), "start": [1, 1], "goal": [10, 2],
        "population": 12, "generations": 4, "seed": 42, "output_dir": "run",
        "environment": {"seed": 123, "changes": [
            {"generation": 2, "action": "add", "intensity": "moderada"},
            {"generation": 3, "action": "toggle", "intensity": "forte", "region": [2, 1, 10, 7]},
        ]},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    command = ["dynamic", "--config", str(config_path)]
    assert main(command) == 0

    output = tmp_path / "run"
    assert "4 gerações concluídas" in capsys.readouterr().out
    with (output / "changes.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["generation"]) for row in rows] == [2, 3]
    assert [int(row["changed_obstacles"]) for row in rows] == [3, 2]
    assert [int(row["removed_obstacles"]) for row in rows] == [0, 1]
    for row in rows:
        assert 0 <= float(row["blocked_old_route_rate"]) <= 1
        assert 0 <= int(row["feasible_solutions"]) <= 12
        assert float(row["processing_seconds"]) >= 0
    for generation in (2, 3):
        for label in ("before", "after"):
            image = output / f"g{generation:03d}_{label}.png"
            assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (output / "history.csv").is_file() and (output / "solutions.csv").is_file()

    config.update(output_dir="replay", seed=99, algorithm="fixed",
                  environment={"schedule": "run/schedule.json"})
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(command) == 0
    assert (output / "schedule.json").read_bytes() == (tmp_path / "replay/schedule.json").read_bytes()
    with (tmp_path / "replay/changes.csv").open(encoding="utf-8", newline="") as file:
        assert [int(row["replaced_individuals"]) for row in csv.DictReader(file)] == [4, 4]


def test_compare_shares_schedule_and_evaluation_budget(tmp_path: Path) -> None:
    config = tmp_path / "compare.yaml"
    config.write_text(yaml.safe_dump({
        "map": str(DEMO_DIR / "demo.map"), "start": [1, 1], "goal": [10, 2],
        "output_dir": "compare", "population": 20, "generations": 4, "seed": 42,
        "algorithms": ["continuous", "fixed", "adaptive", "ccmo"],
        "environment": {"seed": 123, "changes": [
            {"generation": 2, "action": "add", "intensity": "moderada"},
            {"generation": 3, "action": "toggle", "intensity": "forte", "region": [2, 1, 10, 7]},
        ]},
    }), encoding="utf-8")

    assert main(["compare", "--config", str(config)]) == 0
    output = tmp_path / "compare"
    with (output / "summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    schedule = json.loads((output / "schedule.json").read_text(encoding="utf-8"))["changes"]
    assert [row["algorithm"] for row in rows] == ["continuous", "fixed", "adaptive", "ccmo"]
    assert [len(event["edits"]) for event in schedule] == [3, 2]
    for row in rows[:3]:
        assert row["new_candidates"] == "80"
        assert int(row["evaluations"]) == int(row["evaluation_budget"]) == 80 + int(row["reevaluations"])
        metrics_path = output / row["algorithm"] / "changes.csv"
        with metrics_path.open(encoding="utf-8", newline="") as file:
            metrics = list(csv.DictReader(file))
        assert sum(int(m["reevaluated"]) for m in metrics) == int(row["reevaluations"])
        assert [m["changed_obstacles"] for m in metrics] == ["3", "2"]
        assert all(int(m["replaced_individuals"]) + int(m["offspring_budget"]) == 20 for m in metrics)
    ccmo = rows[-1]
    assert ccmo["evaluation_budget"] == ""
    assert int(ccmo["auxiliary_evaluations"]) > 0
    assert int(ccmo["total_evaluations"]) == int(ccmo["evaluations"]) + int(ccmo["auxiliary_evaluations"])
    with (output / "ccmo/population.csv").open(encoding="utf-8", newline="") as file:
        assert len(list(csv.DictReader(file))) == 20
