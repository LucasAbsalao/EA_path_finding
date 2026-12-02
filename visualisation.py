from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from moving_ai import MapScenarioPair
from solvers import PathSolution


def plot_map_scenario(
    pair: MapScenarioPair,
    task_index: int = 0,
    *,
    solution: PathSolution | None = None,
    solutions: Sequence[PathSolution] | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> tuple[Figure, Axes]:
    """Plot a validated Moving AI map in black & white with start (green) and goal (red).

    Unpassable cells (0) are rendered in black and passable cells (1) in white.
    Optionally overlays a single `solution` or a sequence of `solutions` (e.g. an
    NSGA-II Pareto front).
    """
    map_data = pair.map_data
    task = pair.scenario[task_index]

    grid = [
        map_data.bits[y * map_data.width : (y + 1) * map_data.width]
        for y in range(map_data.height)
    ]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(grid, cmap="gray", vmin=0, vmax=1, origin="upper", interpolation="nearest")

    title_extra = ""
    if solution is not None and solution.found and solution.path:
        xs = [c.x for c in solution.path]
        ys = [c.y for c in solution.path]
        ax.plot(
            xs,
            ys,
            color="dodgerblue",
            linewidth=1.8,
            label=f"{solution.algorithm} (len {solution.cost:.2f})",
            zorder=2,
        )
        title_extra = f" | {solution.algorithm}: {solution.cost:.2f}"
    elif solutions:
        valid = [s for s in solutions if s.found and s.path]
        cmap = plt.get_cmap("turbo")
        n = len(valid)
        for idx, sol in enumerate(valid):
            xs = [c.x for c in sol.path]
            ys = [c.y for c in sol.path]
            color = cmap(idx / max(n - 1, 1)) if n > 1 else "dodgerblue"
            label = None
            if n <= 6:
                if sol.objectives is not None:
                    o = sol.objectives
                    label = (
                        f"P{idx + 1} (len={o.length:.1f}, "
                        f"turn={o.smoothness:.1f}, obs={o.obstacle_penalty:.2f})"
                    )
                else:
                    label = f"P{idx + 1} (len={sol.cost:.1f})"
            elif idx == 0:
                label = f"Pareto front ({n} paths)"
            ax.plot(xs, ys, color=color, linewidth=1.4, alpha=0.85, label=label, zorder=2)
        title_extra = f" | Pareto front: {n} paths"

    ax.scatter(
        task.start.x,
        task.start.y,
        c="green",
        s=60,
        marker="o",
        label=f"Start ({task.start.x}, {task.start.y})",
        zorder=4,
    )
    ax.scatter(
        task.goal.x,
        task.goal.y,
        c="red",
        s=60,
        marker="o",
        label=f"Goal ({task.goal.x}, {task.goal.y})",
        zorder=4,
    )

    ax.set_title(
        f"{map_data.name} — task #{task_index} "
        f"(bucket {task.bucket}, opt dist {task.dist:.2f}){title_extra}"
    )
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")
    ax.legend(loc="upper right", fontsize="small")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax
