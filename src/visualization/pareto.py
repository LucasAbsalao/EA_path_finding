"""Projeções da fronteira de Pareto tridimensional."""

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt

from src.algorithms.path_problem import Objectives

from .plot import ROUTE_STYLES

OBJECTIVE_LABELS = (
    "Comprimento (f1)",
    "Proximidade a obstáculos (f2)",
    "Mudanças de direção (f3)",
)


def plot_pareto(
    objectives: Sequence[Objectives], selected: Sequence[int], output: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    try:
        figure.suptitle("Fronteira de Pareto do NSGA-II")
        for axis, (i, j) in zip(axes, combinations(range(3), 2)):
            axis.scatter([obj[i] for obj in objectives], [obj[j] for obj in objectives],
                         color="#4c5d6d", alpha=0.55, s=20)
            for index, (color, _) in zip(selected, ROUTE_STYLES):
                axis.scatter(objectives[index][i], objectives[index][j], color=color,
                             edgecolors="white", linewidths=0.8, s=60, zorder=3)
            axis.set(xlabel=OBJECTIVE_LABELS[i], ylabel=OBJECTIVE_LABELS[j])
            axis.grid(alpha=0.2)
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)
