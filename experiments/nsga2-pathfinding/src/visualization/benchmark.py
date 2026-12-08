"""Gráficos a partir das métricas efetivamente exportadas pelo benchmark."""

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.experiments.benchmark_results import RunResult

from .pareto import OBJECTIVE_LABELS

STYLES = {
    "continuous": ("#126584", "o"),
    "fixed": ("#ae481f", "s"),
    "adaptive": ("#5a4497", "^"),
}


def plot_quality(
    runs: Sequence[RunResult], algorithms: Sequence[str], changes: Sequence[int],
    output: Path, *, scenario_line: int, measure: str,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    try:
        generations = [point.stats.generation for point in runs[0].generations]
        for name in algorithms:
            color, _ = STYLES[name]
            sample = np.asarray([[getattr(point, measure) for point in run.generations]
                                 for run in runs if run.identity.algorithm == name])
            axis.fill_between(generations, sample.min(axis=0), sample.max(axis=0), color=color, alpha=0.12)
            axis.plot(generations, np.median(sample, axis=0), color=color, linewidth=1.8, label=name)
        for index, change in enumerate(changes):
            axis.axvline(change, color="#78828a", linestyle="--", linewidth=1,
                         label="Mudança programada" if index == 0 else None)
        label = "Hipervolume" if measure == "hypervolume" else "Indivíduos viáveis"
        axis.set(title=f"{label} por geração · Cenário da linha {scenario_line}",
                 xlabel="Geração", ylabel=label)
        if measure == "feasible_rate":
            axis.set_ylim(0, 1.03)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.18)
        axis.legend()
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)


def plot_benchmark_pareto(
    runs: Sequence[RunResult], algorithms: Sequence[str], output: Path, *, scenario_line: int,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    try:
        figure.suptitle(f"Frentes finais por seed · Cenário da linha {scenario_line}")
        for axis, (i, j) in zip(axes, combinations(range(3), 2)):
            for name in algorithms:
                color, marker = STYLES[name]
                points = sorted({solution.objectives for run in runs if run.identity.algorithm == name
                                 for solution in run.final_front})
                axis.scatter([p[i] for p in points], [p[j] for p in points], label=name, color=color,
                             marker=marker, s=24, alpha=0.6)
            axis.set(xlabel=OBJECTIVE_LABELS[i], ylabel=OBJECTIVE_LABELS[j])
            axis.grid(alpha=0.18)
        axes[0].legend()
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)


def plot_times(
    runs: Sequence[RunResult], scenarios: Sequence[int], algorithms: Sequence[str], output: Path,
) -> None:
    figure, axes = plt.subplots(1, len(scenarios), figsize=(4.5 * len(scenarios), 4.2),
                                sharey=True, squeeze=False, layout="constrained")
    try:
        figure.suptitle("Tempo de execução por algoritmo")
        for axis, line in zip(axes[0], scenarios):
            for index, name in enumerate(algorithms):
                elapsed = [run.elapsed for run in runs
                           if run.identity.algorithm == name and run.identity.scenario_line == line]
                color, marker = STYLES[name]
                offsets = np.linspace(-0.12, 0.12, len(elapsed)) if len(elapsed) > 1 else [0]
                axis.scatter(index + np.asarray(offsets), elapsed, color=color, marker=marker, s=35)
                axis.hlines(np.median(elapsed), index - 0.23, index + 0.23, color=color, linewidth=2)
            axis.set(title=f"Cenário da linha {line}", ylim=(0, None))
            axis.set_xticks(range(len(algorithms)), algorithms)
            axis.grid(axis="y", alpha=0.18)
        axes[0][0].set_ylabel("Tempo (s)")
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)
