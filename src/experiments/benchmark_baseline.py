"""Carrega um benchmark anterior para comparar frentes e tempos pareados."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from src.algorithms.path_problem import Objectives

from .metrics import HypervolumeScale

RunKey = tuple[int, str, int]


@dataclass(frozen=True, slots=True)
class BaselineRun:
    front: tuple[Objectives, ...]
    hypervolume: float
    seconds: float


@dataclass(frozen=True, slots=True)
class PairedResult:
    scenario_line: int
    algorithm: str
    seed: int
    schedule_sha256: str
    baseline_hypervolume: float
    current_hypervolume: float
    hypervolume_delta: float
    baseline_seconds: float
    current_seconds: float
    time_change_pct: float


def load_baseline(
    folder: Path, expected: dict[RunKey, str], *, scale: HypervolumeScale, map_hash: str,
    population: int, generations: int,
) -> dict[RunKey, BaselineRun]:
    def run_key(row: dict[str, str]) -> RunKey:
        return int(row["scenario_line"]), row["algorithm"], int(row["seed"])

    try:
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if (metadata["map"]["sha256"] != map_hash or metadata["population"] != population
                or metadata["generations"] != generations
                or tuple(metadata["hypervolume"]["lower"][:2]) != (0, 0)
                or tuple(metadata["hypervolume"]["upper"][:2]) != scale.upper
                or tuple(metadata["hypervolume"]["reference"][:2]) != scale.reference):
            raise ValueError("mapa, população, gerações ou escala de hipervolume incompatíveis")

        times = {}
        with (folder / "summary.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = run_key(row)
                if key not in expected:
                    continue
                seconds = float(row["run_seconds"])
                if (key in times or row["schedule_sha256"] != expected[key]
                        or not isfinite(seconds) or seconds <= 0):
                    raise ValueError(f"plano, tempo ou identificação incompatível para {key}")
                times[key] = seconds

        fronts = defaultdict(list)
        with (folder / "pareto_solutions.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = run_key(row)
                if key in expected and int(row["generation"]) == generations:
                    if row["schedule_sha256"] != expected[key]:
                        raise ValueError(f"plano incompatível na fronteira de {key}")
                    fronts[key].append((float(row["f1_length"]), float(row["f2_obstacle_proximity"])))

        if times.keys() != expected.keys() or fronts.keys() != expected.keys():
            raise ValueError("faltam execuções ou frentes finais correspondentes")
        return {key: BaselineRun(tuple(fronts[key]), scale.measure(fronts[key]), times[key]) for key in expected}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"comparison_baseline ({folder}): {exc}") from exc
