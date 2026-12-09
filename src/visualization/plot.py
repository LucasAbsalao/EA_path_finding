"""Renderização de grade e rota com Matplotlib."""

from collections.abc import Sequence
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from src.environment.grid import Grid, Point

COLORS = ("#f1f5ed", "#34404d", "#b8cb86", "#9cc9e5")
TERRAIN_CODES = {".": 0, "G": 0, "@": 1, "O": 1, "T": 1, "S": 2, "W": 3}
ROUTE_STYLES = (("#ca491f", "-"), ("#1674a4", "--"), ("#504394", ":"))


def plot_route(
    grid: Grid, route: Sequence[Point], start: Point, goal: Point, output: Path, show: bool
) -> None:
    plot_routes(grid, [("Rota A*", route)], start, goal, output,
                title="A* no mapa de demonstração", show=show)


def plot_routes(
    grid: Grid, routes: Sequence[tuple[str, Sequence[Point]]],
    start: Point, goal: Point, output: Path, *, title: str, show: bool = False,
    changed_cells: Sequence[Point] = (),
) -> None:
    cells = [[TERRAIN_CODES[symbol] for symbol in row] for row in grid.rows]
    figure, axes = plt.subplots(figsize=(8, 5), layout="constrained")
    try:
        axes.imshow(cells, cmap=ListedColormap(COLORS), vmin=0, vmax=3,
                    origin="upper", interpolation="nearest")
        for (label, route), (color, style) in zip(routes, cycle(ROUTE_STYLES)):
            path_x, path_y = zip(*route)
            axes.plot(path_x, path_y, color=color, linestyle=style, linewidth=2.5, label=label)
        if changed_cells:
            xs, ys = zip(*changed_cells)
            axes.scatter(xs, ys, facecolors="none", edgecolors="#d17911", marker="s",
                         s=140, linewidths=2.2, label="Célula alterada")
        axes.scatter(*start, color="#176d42", marker="o", s=100,
                     edgecolors="white", label="Origem", zorder=3)
        axes.scatter(*goal, color="#722da0", marker="*", s=160,
                     edgecolors="white", label="Destino", zorder=4)
        axes.set(title=title, xlabel="x (coluna)", ylabel="y (linha)")
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        handles, _ = axes.get_legend_handles_labels()
        axes.legend(handles=[*handles, Patch(facecolor=COLORS[1], label="Obstáculo")],
                    loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=4)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=150)
        if show:
            plt.show()
    finally:
        plt.close(figure)
