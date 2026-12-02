from __future__ import annotations

import argparse
from pathlib import Path

from moving_ai import ScenarioLoader, load_pair
from solvers import astar, nsga2
from visualisation import plot_map_scenario


def find_map_path(scen_path: Path, map_name: str, maps_dir: Path | None = None) -> Path:
    """Locate the `.map` file corresponding to a `.scen` file."""
    candidates: list[Path] = []
    if maps_dir is not None:
        candidates.append(maps_dir / map_name)
    else:
        candidates.append(scen_path.parent / map_name)
        if scen_path.parent.name.endswith("-scen"):
            sibling_map_dir = (
                scen_path.parent.parent
                / f"{scen_path.parent.name.removesuffix('-scen')}-map"
            )
            candidates.append(sibling_map_dir / map_name)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"could not find map {map_name!r} (searched: {searched}); pass --maps-dir explicitly"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load a Moving AI .scen file, pair it with its .map, optionally solve, and plot."
    )
    parser.add_argument("scen_path", type=Path, help="Path to a Moving AI .scen file")
    parser.add_argument(
        "--maps-dir",
        type=Path,
        default=None,
        help="Optional directory containing the corresponding .map file",
    )
    parser.add_argument(
        "-t",
        "--task",
        type=int,
        default=0,
        help="Scenario task index to plot (default: 0)",
    )
    parser.add_argument(
        "--solve",
        choices=("astar", "nsga2"),
        default=None,
        help="Optional pathfinding solver to run before plotting",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=20,
        help="NSGA-II population size (default: 20)",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=15,
        help="NSGA-II number of generations (default: 15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for NSGA-II",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the plotted image (e.g. out.png)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open an interactive matplotlib window",
    )
    args = parser.parse_args()

    scen_path = args.scen_path.resolve()
    scenario = ScenarioLoader(scen_path)
    if len(scenario) == 0:
        raise ValueError(f"scenario file has no tasks: {scen_path}")

    task = scenario[args.task]
    map_path = find_map_path(scen_path, task.map_name, maps_dir=args.maps_dir)
    pair = load_pair(map_path, scen_path, validate=True)

    if args.solve == "astar":
        sol = astar(pair.map_data, task.start, task.goal)
        print(
            f"A*: found={sol.found} cost={sol.cost:.6f} (opt={task.dist:.6f}) "
            f"expanded={sol.nodes_expanded} time={sol.runtime_s:.4f}s"
        )
        plot_map_scenario(
            pair,
            task_index=args.task,
            solution=sol,
            save_path=args.output,
            show=not args.no_show,
        )
    elif args.solve == "nsga2":
        result = nsga2(
            pair.map_data,
            task.start,
            task.goal,
            population_size=args.pop_size,
            generations=args.generations,
            seed=args.seed,
        )
        print(
            f"NSGA-II: pareto_front={len(result.pareto_front)} "
            f"generations={result.generations} time={result.runtime_s:.4f}s"
        )
        for i, sol in enumerate(result.pareto_front):
            assert sol.objectives is not None
            o = sol.objectives
            print(
                f"  [{i}] length={o.length:.4f} (opt={task.dist:.4f}) "
                f"smoothness={o.smoothness:.4f}rad obstacle_penalty={o.obstacle_penalty:.4f}"
            )
        plot_map_scenario(
            pair,
            task_index=args.task,
            solutions=result.pareto_front,
            save_path=args.output,
            show=not args.no_show,
        )
    else:
        plot_map_scenario(
            pair,
            task_index=args.task,
            save_path=args.output,
            show=not args.no_show,
        )


if __name__ == "__main__":
    main()
