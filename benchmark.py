from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import statistics
import time

import matplotlib.pyplot as plt
import numpy as np

from main import find_map_path
from moving_ai import MapData, load_pair
from solvers import (
    astar,
    compute_obstacle_distance_map,
    dominates,
    evaluate_path,
    nsga2,
)


@dataclass(frozen=True, slots=True)
class ExperimentComparison:
    task_idx: int
    bucket: int
    opt_dist: float
    astar_length: float
    astar_smoothness: float
    astar_obs_penalty: float
    astar_nodes: int
    astar_time_s: float
    nsga2_front_size: int
    nsga2_time_s: float
    nsga2_min_length: float
    nsga2_min_smoothness: float
    nsga2_min_obs_penalty: float
    best_smooth_len_overhead_pct: float
    best_obs_len_overhead_pct: float
    smoothness_reduction_pct: float
    obs_penalty_reduction_pct: float
    nsga2_dominates_astar: bool
    nsga2_matches_astar_len: bool


# Worker globals (populated once per process via initializer to avoid re-pickling the map)
_WORKER_MAP: MapData | None = None
_WORKER_OBS_DIST: np.ndarray | None = None


def _init_worker(map_path: Path) -> None:
    global _WORKER_MAP, _WORKER_OBS_DIST
    from moving_ai import parse_map

    _WORKER_MAP = parse_map(map_path)
    _WORKER_OBS_DIST = compute_obstacle_distance_map(_WORKER_MAP)


def _run_single_task(
    args: tuple[int, int, float, int, int, int, int, int, int, int | None],
) -> ExperimentComparison:
    (
        task_idx,
        bucket,
        opt_dist,
        sx,
        sy,
        gx,
        gy,
        pop_size,
        generations,
        seed,
    ) = args
    from moving_ai import Coord2D

    assert _WORKER_MAP is not None and _WORKER_OBS_DIST is not None
    start = Coord2D(sx, sy)
    goal = Coord2D(gx, gy)

    a_sol = astar(_WORKER_MAP, start, goal)
    a_obj = evaluate_path(a_sol.path, _WORKER_OBS_DIST)

    task_seed = None if seed is None else seed + task_idx
    n_res = nsga2(
        _WORKER_MAP,
        start,
        goal,
        population_size=pop_size,
        generations=generations,
        seed=task_seed,
        obstacle_dist=_WORKER_OBS_DIST,
    )

    front = n_res.pareto_front
    best_len = n_res.best_by_length()
    best_smooth = n_res.best_by_smoothness()
    best_obs = n_res.best_by_clearance()
    assert best_len is not None and best_len.objectives is not None
    assert best_smooth is not None and best_smooth.objectives is not None
    assert best_obs is not None and best_obs.objectives is not None

    a_tuple = a_obj.as_tuple()
    any_dominates = any(
        dominates(s.objectives.as_tuple(), a_tuple)
        for s in front
        if s.objectives is not None
    )
    matches_len = abs(best_len.objectives.length - a_obj.length) <= 1e-5

    smooth_overhead = (
        100.0 * (best_smooth.objectives.length - a_obj.length) / a_obj.length
        if a_obj.length > 0
        else 0.0
    )
    obs_overhead = (
        100.0 * (best_obs.objectives.length - a_obj.length) / a_obj.length
        if a_obj.length > 0
        else 0.0
    )
    smooth_reduction = (
        100.0 * (a_obj.smoothness - best_smooth.objectives.smoothness) / a_obj.smoothness
        if a_obj.smoothness > 1e-9
        else 0.0
    )
    obs_reduction = (
        100.0 * (a_obj.obstacle_penalty - best_obs.objectives.obstacle_penalty) / a_obj.obstacle_penalty
        if a_obj.obstacle_penalty > 1e-9
        else 0.0
    )

    return ExperimentComparison(
        task_idx=task_idx,
        bucket=bucket,
        opt_dist=opt_dist,
        astar_length=a_obj.length,
        astar_smoothness=a_obj.smoothness,
        astar_obs_penalty=a_obj.obstacle_penalty,
        astar_nodes=a_sol.nodes_expanded,
        astar_time_s=a_sol.runtime_s,
        nsga2_front_size=len(front),
        nsga2_time_s=n_res.runtime_s,
        nsga2_min_length=best_len.objectives.length,
        nsga2_min_smoothness=best_smooth.objectives.smoothness,
        nsga2_min_obs_penalty=best_obs.objectives.obstacle_penalty,
        best_smooth_len_overhead_pct=smooth_overhead,
        best_obs_len_overhead_pct=obs_overhead,
        smoothness_reduction_pct=smooth_reduction,
        obs_penalty_reduction_pct=obs_reduction,
        nsga2_dominates_astar=any_dominates,
        nsga2_matches_astar_len=matches_len,
    )


def save_csv(rows: list[ExperimentComparison], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def plot_comparison(rows: list[ExperimentComparison], out_path: Path, title: str) -> None:
    buckets = np.array([r.bucket for r in rows])
    opt_dists = np.array([r.opt_dist for r in rows])
    a_times = np.array([r.astar_time_s * 1000.0 for r in rows])
    n_times = np.array([r.nsga2_time_s * 1000.0 for r in rows])
    obs_red = np.array([r.obs_penalty_reduction_pct for r in rows])
    obs_ovh = np.array([r.best_obs_len_overhead_pct for r in rows])
    sm_red = np.array([r.smoothness_reduction_pct for r in rows])
    sm_ovh = np.array([r.best_smooth_len_overhead_pct for r in rows])
    front_sizes = np.array([r.nsga2_front_size for r in rows])

    unique_buckets = sorted(set(buckets.tolist()))

    def bucket_mean(values: np.ndarray) -> np.ndarray:
        return np.array([values[buckets == b].mean() for b in unique_buckets])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # 1. Runtime vs Optimal Path Length (log scale)
    ax = axes[0, 0]
    ax.scatter(opt_dists, a_times, s=10, alpha=0.5, label="A*", color="tab:blue")
    ax.scatter(opt_dists, n_times, s=10, alpha=0.5, label="NSGA-II", color="tab:orange")
    ax.set_yscale("log")
    ax.set_title("Runtime vs. Optimal Path Length")
    ax.set_xlabel("Optimal Octile Distance")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Obstacle Penalty Reduction vs Length Overhead by Bucket
    ax = axes[0, 1]
    ax.plot(unique_buckets, bucket_mean(obs_red), color="tab:green", label="Obstacle penalty reduction (%)")
    ax.plot(unique_buckets, bucket_mean(obs_ovh), color="tab:red", linestyle="--", label="Length overhead (%)")
    ax.set_title("Best-Clearance Trade-off vs. A* (Bucket Mean)")
    ax.set_xlabel("Scenario Bucket")
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Smoothness Reduction vs Length Overhead by Bucket
    ax = axes[1, 0]
    ax.plot(unique_buckets, bucket_mean(sm_red), color="tab:purple", label="Turning angle reduction (%)")
    ax.plot(unique_buckets, bucket_mean(sm_ovh), color="tab:red", linestyle="--", label="Length overhead (%)")
    ax.set_title("Best-Smoothness Trade-off vs. A* (Bucket Mean)")
    ax.set_xlabel("Scenario Bucket")
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Pareto Front Size by Bucket
    ax = axes[1, 1]
    ax.plot(unique_buckets, bucket_mean(front_sizes), color="tab:cyan", linewidth=1.8)
    ax.fill_between(
        unique_buckets,
        [front_sizes[buckets == b].min() for b in unique_buckets],
        [front_sizes[buckets == b].max() for b in unique_buckets],
        color="tab:cyan",
        alpha=0.2,
        label="Min–Max range",
    )
    ax.set_title("NSGA-II Pareto Front Size by Bucket")
    ax.set_xlabel("Scenario Bucket")
    ax.set_ylabel("Non-dominated Solutions")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(rows: list[ExperimentComparison], wall_s: float) -> None:
    n = len(rows)
    a_times = [r.astar_time_s * 1000.0 for r in rows]
    n_times = [r.nsga2_time_s * 1000.0 for r in rows]
    front_sizes = [r.nsga2_front_size for r in rows]
    obs_reds = [r.obs_penalty_reduction_pct for r in rows]
    obs_ovhs = [r.best_obs_len_overhead_pct for r in rows]
    sm_reds = [r.smoothness_reduction_pct for r in rows if r.astar_smoothness > 1e-9]
    sm_ovhs = [r.best_smooth_len_overhead_pct for r in rows if r.astar_smoothness > 1e-9]

    dom_count = sum(r.nsga2_dominates_astar for r in rows)
    match_len_count = sum(r.nsga2_matches_astar_len for r in rows)
    improved_obs_count = sum(r.obs_penalty_reduction_pct > 1e-6 for r in rows)
    improved_sm_count = sum(r.smoothness_reduction_pct > 1e-6 for r in rows)

    print(f"\n=== Benchmark Summary ({n} experiments, wall time {wall_s:.2f}s) ===")
    print(f"A* exact match to Moving AI opt_dist: {sum(abs(r.astar_length - r.opt_dist) <= 1e-5 for r in rows)}/{n}")
    print(f"NSGA-II matches A* optimal length:    {match_len_count}/{n} ({100.0*match_len_count/n:.1f}%)")
    print(f"NSGA-II strictly dominates A*:        {dom_count}/{n} ({100.0*dom_count/n:.1f}%)")
    print(f"NSGA-II improves obstacle clearance:  {improved_obs_count}/{n} ({100.0*improved_obs_count/n:.1f}%)")
    print(f"NSGA-II improves smoothness:          {improved_sm_count}/{n} ({100.0*improved_sm_count/n:.1f}%)")
    print()
    print(f"A* runtime (ms):      mean={statistics.mean(a_times):.2f}  median={statistics.median(a_times):.2f}  max={max(a_times):.2f}")
    print(f"NSGA-II runtime (ms): mean={statistics.mean(n_times):.2f}  median={statistics.median(n_times):.2f}  max={max(n_times):.2f}")
    print(f"Pareto front size:    mean={statistics.mean(front_sizes):.2f}  median={statistics.median(front_sizes):.1f}  max={max(front_sizes)}")
    print(
        f"Obstacle penalty red: mean={statistics.mean(obs_reds):.2f}%  median={statistics.median(obs_reds):.2f}%  "
        f"(mean len overhead={statistics.mean(obs_ovhs):.2f}%)"
    )
    if sm_reds:
        print(
            f"Smoothness red (non-straight A*): mean={statistics.mean(sm_reds):.2f}%  "
            f"median={statistics.median(sm_reds):.2f}%  (mean len overhead={statistics.mean(sm_ovhs):.2f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark A* vs NSGA-II across every experiment in a Moving AI .scen file."
    )
    parser.add_argument(
        "scen_path",
        type=Path,
        nargs="?",
        default=Path("data/street-scen/Berlin_0_256.map.scen"),
        help="Path to a Moving AI .scen file",
    )
    parser.add_argument("--maps-dir", type=Path, default=None)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 10),
        help="Number of worker processes",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results"),
        help="Default directory for CSV and plot outputs (default: results/)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Output CSV path (default: <out-dir>/<map_stem>_comparison.csv)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Output comparison PNG path (default: <out-dir>/<map_stem>_comparison.png)",
    )
    args = parser.parse_args()

    scen_path = args.scen_path.resolve()
    from moving_ai import ScenarioLoader

    scenario = ScenarioLoader(scen_path)
    map_path = find_map_path(scen_path, scenario[0].map_name, maps_dir=args.maps_dir)
    pair = load_pair(map_path, scen_path, validate=True)

    map_stem = map_path.stem
    csv_path = args.csv if args.csv is not None else args.out_dir / f"{map_stem}_comparison.csv"
    plot_path = args.plot if args.plot is not None else args.out_dir / f"{map_stem}_comparison.png"

    task_args = [
        (
            idx,
            exp.bucket,
            exp.dist,
            exp.start.x,
            exp.start.y,
            exp.goal.x,
            exp.goal.y,
            args.pop_size,
            args.generations,
            args.seed,
        )
        for idx, exp in enumerate(pair.scenario)
    ]

    t0 = time.perf_counter()
    if args.workers <= 1:
        _init_worker(map_path)
        rows = [_run_single_task(ta) for ta in task_args]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(map_path,),
        ) as ex:
            rows = list(ex.map(_run_single_task, task_args, chunksize=8))
    wall_s = time.perf_counter() - t0

    rows.sort(key=lambda r: r.task_idx)
    print_summary(rows, wall_s)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    save_csv(rows, csv_path)
    print(f"Saved CSV to {csv_path}")

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(
        rows,
        plot_path,
        title=f"A* vs NSGA-II (pop={args.pop_size}, gen={args.generations}) — {pair.map_data.name} ({len(rows)} tasks)",
    )
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
