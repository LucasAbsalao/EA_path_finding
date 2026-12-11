"""Gráficos a partir das métricas efetivamente exportadas pelo benchmark."""

from collections.abc import Sequence
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.algorithms.path_problem import Objectives
from src.experiments.benchmark_baseline import PairedResult
from src.experiments.benchmark_results import RunResult

from .pareto import OBJECTIVE_LABELS
from .plot import ROUTE_STYLES

CURRENT = "#215eac"
BASELINE = "#a34d13"
ASTAR = "#292e35"

STYLES = {
    "full_path / nsga2": ("#ab527b", "D"),
    "full_path / continuous": ("#277862", "D"),
    "full_path / fixed": ("#a07319", "P"),
    "full_path / adaptive": ("#ab527b", "v"),
    "full_path / ccmo": ("#2e63a3", "s"),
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
                                 for run in runs if run.identity.series == name])
            axis.fill_between(generations, sample.min(axis=0), sample.max(axis=0), color=color, alpha=0.12)
            axis.plot(generations, np.median(sample, axis=0), color=color, linewidth=1.8, label=name)
        if measure == "hypervolume":
            axis.step(generations, [point.reference.hypervolume for point in runs[0].generations],
                      where="post", color="#2c3439", linestyle=":", label="Referência A*")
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


def plot_objectives(
    runs: Sequence[RunResult], algorithms: Sequence[str], changes: Sequence[int],
    output: Path, *, scenario_line: int,
) -> None:
    """Plota a evolução de f1 e f2 (mínimo e média da população viável) por geração."""
    panels = (
        ("f1_min", OBJECTIVE_LABELS[0], "Mínimo da população", 0),
        ("f1_mean", OBJECTIVE_LABELS[0], "Média da população", None),
        ("f2_min", OBJECTIVE_LABELS[1], "Mínimo da população", 1),
        ("f2_mean", OBJECTIVE_LABELS[1], "Média da população", None),
    )
    figure = plt.figure(figsize=(11, 6.8), layout="constrained")
    try:
        figure.suptitle(f"Evolução das funções objetivo por geração · Cenário da linha {scenario_line}")
        layout = figure.add_gridspec(3, 2, height_ratios=(0.14, 1, 1))
        legend_axis = figure.add_subplot(layout[0, :])
        legend_axis.set_axis_off()
        axes = layout[1:, :].subgridspec(2, 2).subplots(sharex=True, squeeze=False)
        generations = np.asarray([point.stats.generation for point in runs[0].generations])
        handles: list[Line2D] = []
        for name in algorithms:
            color, _ = STYLES[name]
            handles.append(Line2D([], [], color=color, linewidth=1.8, label=name))
        handles.append(Line2D([], [], color=ASTAR, linestyle=":", label="Referência A*"))
        if changes:
            handles.append(Line2D([], [], color="#78828a", linestyle="--", linewidth=1, label="Mudança programada"))
        legend_axis.legend(handles=handles, loc="center", frameon=False, ncols=min(len(handles), 6))

        for axis, (field_name, ylabel, subtitle, ref_index) in zip(axes.flat, panels, strict=True):
            for name in algorithms:
                color, _ = STYLES[name]
                sample = np.asarray(
                    [[np.nan if getattr(point.stats, field_name) is None else float(getattr(point.stats, field_name))
                      for point in run.generations]
                     for run in runs if run.identity.series == name],
                    dtype=float,
                )
                valid = np.any(~np.isnan(sample), axis=0)
                if np.any(valid):
                    gens = generations[valid]
                    med = np.nanmedian(sample[:, valid], axis=0)
                    low = np.nanmin(sample[:, valid], axis=0)
                    high = np.nanmax(sample[:, valid], axis=0)
                    axis.fill_between(gens, low, high, color=color, alpha=0.12)
                    axis.plot(gens, med, color=color, linewidth=1.8)
            if ref_index is not None:
                axis.step(
                    generations, [point.reference.objectives[ref_index] for point in runs[0].generations],
                    where="post", color=ASTAR, linestyle=":",
                )
            for change in changes:
                axis.axvline(change, color="#78828a", linestyle="--", linewidth=1)
            axis.set_title(f"{ylabel} · {subtitle}", fontsize=10)
            axis.set_ylabel(ylabel)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=0.18)
        for axis in axes[1, :]:
            axis.set_xlabel("Geração")
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)


def _front(points: Sequence[Objectives]) -> np.ndarray:
    selected = []
    best_exposure = np.inf
    for length, exposure in sorted(set(points)):
        if exposure < best_exposure:
            selected.append((length, exposure))
            best_exposure = exposure
    return np.asarray(selected, dtype=float).reshape(-1, 2)


def _attainment(fronts: Sequence[np.ndarray], lengths: np.ndarray) -> np.ndarray:
    """Menor exposição atingida por pelo menos metade das sementes."""
    exposures = np.full((len(fronts), len(lengths)), np.inf)
    for values, front in zip(exposures, fronts, strict=True):
        indices = np.searchsorted(front[:, 0], lengths, side="right") - 1
        covered = indices >= 0
        values[covered] = front[indices[covered], 1]
    index = (len(fronts) - 1) // 2
    selected = np.partition(exposures, index, axis=0)[index]
    finite = np.isfinite(selected)
    return np.column_stack((lengths[finite], selected[finite]))


def _draw_front(axis: Axes, front: np.ndarray, right: float, *, baseline: bool = False, points: bool = False) -> None:
    if not len(front):
        return
    color = BASELINE if baseline else CURRENT
    axis.step(np.r_[front[:, 0], right], np.r_[front[:, 1], front[-1, 1]], where="post",
              color=color, linestyle="--" if baseline else "-", linewidth=1.6, zorder=2.2 if baseline else 2)
    if points:
        axis.scatter(*front.T, color=color, marker="o" if baseline else "+", s=22, linewidth=1, zorder=3)


def _pareto_legend(baseline: bool) -> list[Line2D]:
    handles = [
        Line2D([], [], color=CURRENT, label="Lote atual"),
        Line2D([], [], color=ASTAR, marker="x", linestyle="", label="A* no mapa final"),
    ]
    if baseline:
        handles.insert(0, Line2D([], [], color=BASELINE, linestyle="--", label="Lote de referência (f1 e f2)"))
    return handles


def _pareto_axes(axis: Axes, points: np.ndarray, reference: Objectives) -> float:
    lower, upper = points.min(axis=0), points.max(axis=0)
    margin = np.maximum((upper - lower) * 0.07, (0.1, 0.001))
    axis.set_xlim(max(0, lower[0] - margin[0]), upper[0] + margin[0])
    axis.set_ylim(max(0, lower[1] - margin[1]), upper[1] + margin[1])
    axis.scatter(*reference, color=ASTAR, marker="x", s=45, zorder=4)
    axis.grid(alpha=0.2)
    axis.set_axisbelow(True)
    return axis.get_xlim()[1]


def plot_run_pareto(
    run: RunResult, output: Path, *, baseline: Sequence[Objectives] = (),
    selected: Sequence[int] = (),
) -> None:
    current, previous = _front([s.objectives for s in run.final_front]), _front(baseline)
    reference = run.generations[-1].reference.objectives
    figure, axis = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    try:
        _pareto_axes(axis, np.vstack((current, previous, reference)), reference)
        handles: list[Line2D] = []
        if len(previous):
            axis.scatter(*previous.T, color=BASELINE, marker="^", alpha=0.6, s=24, zorder=2.5)
            handles.append(Line2D([], [], color=BASELINE, marker="^", linestyle="",
                                  markersize=6, label="Lote de referência (f1 e f2)"))
        if len(current):
            axis.scatter(*current.T, color=CURRENT, alpha=0.75, s=26, zorder=3)
            handles.append(Line2D([], [], color=CURRENT, marker="o", linestyle="",
                                  markersize=5, label="Fronteira de Pareto"))
        handles.append(Line2D([], [], color=ASTAR, marker="x", linestyle="", label="A* no mapa final"))
        for index, (color, _) in zip(selected, cycle(ROUTE_STYLES)):
            if 0 <= index < len(run.final_front):
                obj = run.final_front[index].objectives
                label = f"Rota {index + 1}"
                axis.scatter(*obj, color=color, edgecolors="white", linewidths=0.9, s=75, zorder=5)
                axis.annotate(label, xy=obj, xytext=(5, 5), textcoords="offset points",
                              fontsize=7.5, color=color, fontweight="bold", zorder=6)
                handles.append(Line2D([], [], color=color, marker="o", linestyle="",
                                      markeredgecolor="white", markersize=7, label=label))
        identity = run.identity
        axis.set(title=f"{identity.algorithm} · Linha {identity.scenario_line} · Semente {identity.seed}",
                 xlabel=OBJECTIVE_LABELS[0], ylabel=OBJECTIVE_LABELS[1])
        axis.legend(handles=handles, fontsize=8)
        figure.savefig(output)
    finally:
        plt.close(figure)


def plot_benchmark_pareto(
    runs: Sequence[RunResult], algorithms: Sequence[str], output: Path, *, scenario_line: int,
    baseline: dict[str, tuple[Objectives, ...]] | None = None,
) -> None:
    current = {run.identity.run_id: _front([s.objectives for s in run.final_front]) for run in runs}
    previous = {run_id: _front(front) for run_id, front in (baseline or {}).items()}
    reference = runs[0].generations[-1].reference.objectives
    points = np.vstack((reference, *current.values(), *previous.values()))
    lengths = np.unique(points[:, 0])
    columns = min(len(algorithms), 2)
    rows = (len(algorithms) + columns - 1) // columns
    figure = plt.figure(figsize=(5 * columns, 3 * rows + 0.8), layout="constrained")
    try:
        figure.suptitle(f"Fronteiras de atingimento de 50% · Linha {scenario_line}")
        layout = figure.add_gridspec(rows + 1, columns, height_ratios=(0.16, *([1] * rows)))
        legend = figure.add_subplot(layout[0, :])
        legend.set_axis_off()
        legend.legend(handles=_pareto_legend(bool(previous)), loc="center", frameon=False,
                      ncols=3 if previous else 2)
        axes = layout[1:, :].subgridspec(rows, columns).subplots(sharex=True, sharey=True, squeeze=False)
        for axis, algorithm in zip(axes.flat, algorithms):
            run_ids = [run.identity.run_id for run in runs if run.identity.series == algorithm]
            right = _pareto_axes(axis, points, reference)
            _draw_front(axis, _attainment([current[run_id] for run_id in run_ids], lengths), right)
            if previous:
                _draw_front(axis, _attainment([previous[run_id] for run_id in run_ids], lengths),
                            right, baseline=True)
            axis.set_title(algorithm.split(" / ")[-1])
        for axis in list(axes.flat)[len(algorithms):]:
            axis.set_axis_off()
        figure.supxlabel(OBJECTIVE_LABELS[0])
        figure.supylabel(OBJECTIVE_LABELS[1])
        figure.savefig(output, dpi=150)
        figure.savefig(output.with_suffix(".svg"))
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
                           if run.identity.series == name and run.identity.scenario_line == line]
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


def plot_paired_results(samples: Sequence[PairedResult], algorithms: Sequence[str], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, max(3.2, len(algorithms) * 0.48 + 1.5)),
                                sharey=True, layout="constrained")
    try:
        figure.suptitle("Diferenças pareadas · lote atual em relação à referência")
        for axis, (field, label) in zip(axes, (
            ("hypervolume_delta", "Diferença de hipervolume final em 2D"),
            ("time_change_pct", "Variação do tempo por execução (%)"),
        ), strict=True):
            for row, algorithm in enumerate(algorithms):
                values = [getattr(sample, field) for sample in samples if sample.algorithm == algorithm]
                lower, center, upper = np.percentile(values, (25, 50, 75))
                axis.hlines(row, lower, upper, color=CURRENT, linewidth=2)
                axis.scatter(center, row, color=CURRENT, s=25, zorder=3)
            axis.axvline(0, color=ASTAR, linewidth=0.9, linestyle="--")
            axis.grid(axis="x", alpha=0.2)
            axis.set_xlabel(label)
        axes[0].set_yticks(range(len(algorithms)), algorithms)
        axes[0].invert_yaxis()
        figure.savefig(output, dpi=150)
        figure.savefig(output.with_suffix(".svg"))
    finally:
        plt.close(figure)
