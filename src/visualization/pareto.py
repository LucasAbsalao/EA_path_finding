"""Visualização da fronteira de Pareto de comprimento e exposição."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt

from src.algorithms.path_problem import Objectives

from .plot import ROUTE_STYLES

OBJECTIVE_LABELS = (
    "Comprimento (f1)",
    "Proximidade a obstáculos (f2)",
)


def plot_pareto(
    objectives: Sequence[Objectives], selected: Sequence[int], output: Path
) -> None:
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    try:
        figure.suptitle("Fronteira de Pareto do NSGA-II")
        axis.scatter([obj[0] for obj in objectives], [obj[1] for obj in objectives],
                     color="#4c5d6d", alpha=0.55, s=20)
        for index, (color, _) in zip(selected, ROUTE_STYLES):
            label = f"Rota {index + 1}"
            axis.scatter(*objectives[index], color=color, edgecolors="white", linewidths=0.8,
                         s=65, zorder=3, label=label)
            axis.annotate(label, xy=objectives[index], xytext=(5, 5), textcoords="offset points",
                          fontsize=8, color=color, fontweight="bold", zorder=4)
        axis.set(xlabel=OBJECTIVE_LABELS[0], ylabel=OBJECTIVE_LABELS[1])
        if selected:
            axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)
