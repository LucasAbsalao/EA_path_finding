# A* vs. NSGA-II Comparative Analysis (`Berlin_0_256`)

## Overview
This document summarizes the benchmark comparing single-objective **A\*** against multi-objective **NSGA-II** across all **930 experiments** in `data/street-scen/Berlin_0_256.map.scen` on `data/street-map/Berlin_0_256.map` (256×256 grid, 73.47% passable).

- **A\***: 8-neighbor octile grid search without corner-cutting (minimizes path length only).
- **NSGA-II** (`population_size=12`, `generations=8`, `seed=42 + task_idx`): simultaneously minimizes three objectives:
  1. **Octile path length** (`1.0` cardinal, `√2` diagonal).
  2. **Smoothness** — total turning angle in radians along consecutive path segments (`0` for a straight line).
  3. **Obstacle proximity penalty** — `mean(1 / d(cell))` over all cells in the path, where `d(cell)` is the BFS distance to the nearest unpassable cell (lower = farther from obstacles).

To reproduce these results:
```bash
.venv/bin/python benchmark.py data/street-scen/Berlin_0_256.map.scen --pop-size 12 --generations 8 --seed 42
```

---

## Overall Summary (930 Experiments)

| Metric | A* | NSGA-II (`pop=12, gen=8`) |
|---|---:|---:|
| Exact match to Moving AI `opt_dist` (`≤ 1e-5`) | **930 / 930 (100.0%)** | **930 / 930 (100.0%)** *(best-length path)* |
| Strictly Pareto-dominates A* | — | **613 / 930 (65.9%)** |
| Improves obstacle clearance vs. A* | — | **923 / 930 (99.2%)** |
| Improves smoothness vs. A* | — | **670 / 930 (72.0%)** |
| Runtime per task (mean / median / max) | `39.63 ms` / `24.24 ms` / `285.40 ms` | `2290.95 ms` / `1915.95 ms` / `11994.93 ms` |
| Pareto front size (mean / median / max) | `1` | `9.28` / `10.0` / `12` |
| Best-clearance obstacle penalty reduction | `0%` | **−59.79% mean** (`−66.51%` median) at **+16.27%** mean length |
| Best-smoothness turning angle reduction *(non-straight A\*)* | `0%` | **−29.99% mean** (`−29.63%` median) at **+4.37%** mean length |

---

## Breakdown by Scenario Bucket

In Moving AI `.scen` files, **bucket `b`** groups 10 tasks whose optimal octile length falls in `[4b, 4(b+1))` (from bucket `0` with lengths `0–4` up to bucket `92` with lengths `368–372`).

| Bucket Range | Tasks | A* Mean (ms) | NSGA-II Mean (ms) | Mean Front Size | NSGA-II Dominates A* | Obstacle Penalty Red. (Len Overhead) | Smoothness Red. (Len Overhead) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0–19` (`0–80`) | 200 | 1.23 | 222.0 | 6.5 | 64.5% | −34.4% (+19.3%) | −31.6% (+1.4%) |
| `20–39` (`80–160`) | 200 | 10.56 | 1080.2 | 9.7 | 64.0% | −60.2% (+15.9%) | −30.7% (+3.2%) |
| `40–59` (`160–240`) | 200 | 34.77 | 2443.5 | 10.2 | 61.0% | −64.5% (+15.7%) | −24.5% (+4.1%) |
| `60–79` (`240–320`) | 200 | 75.28 | 3949.5 | 10.2 | 70.0% | −69.2% (+15.7%) | −29.3% (+6.8%) |
| `80–92` (`320–372`) | 130 | 96.10 | 4550.2 | 10.1 | 72.3% | −76.6% (+13.9%) | −35.9% (+7.4%) |

---

## Comparison Graphs

![A* vs NSGA-II Comparison on Berlin_0_256](Berlin_0_256_comparison.png)

### How to Read Each Graph

1. **Top-left — *Runtime vs. Optimal Path Length***
   - **Axes**: x = Moving AI optimal octile distance; y = runtime in milliseconds (log scale).
   - **Meaning**: Each dot is one of the 930 tasks (blue = A*, orange = NSGA-II). It shows how runtime scales with path length and highlights the ~58× compute cost of evolving a population of multi-objective paths versus running a single A* search.

2. **Top-right — *Best-Clearance Trade-off vs. A\* (Bucket Mean)***
   - **Axes**: x = scenario bucket (`0` = shortest, `92` = longest); y = percentage (`%`).
   - **Green line (*Obstacle penalty reduction %*)**: For the safest (lowest obstacle-penalty) path on NSGA-II's Pareto front, how much lower its obstacle proximity penalty is compared to A*'s path. Higher means staying much farther from walls/obstacles.
   - **Red dashed line (*Length overhead %*)**: How much longer that safest path is relative to A*'s shortest path.
   - **Takeaway**: The wide separation between the two curves shows large clearance gains (up to ~76% penalty reduction on long routes) for modest extra distance (~14–16%).

3. **Bottom-left — *Best-Smoothness Trade-off vs. A\* (Bucket Mean)***
   - **Axes**: x = scenario bucket; y = percentage (`%`).
   - **Purple line (*Turning angle reduction %*)**: For the smoothest path on NSGA-II's Pareto front, how much it reduces total turning angle (radians) compared to A*.
   - **Red dashed line (*Length overhead %*)**: The extra path length required by that smoothest path relative to A*.
   - **Takeaway**: Turning angles drop by ~25–36% across buckets while adding very little distance (~1–7%).

4. **Bottom-right — *NSGA-II Pareto Front Size by Bucket***
   - **Axes**: x = scenario bucket; y = number of distinct non-dominated solutions returned by NSGA-II (solid line = bucket mean; shaded band = min–max range).
   - **Meaning**: Measures the diversity of trade-offs discovered per task. Very short tasks (`buckets 0–10`) have few distinct legal routes (~1–6 solutions), whereas medium and long tasks (`buckets 20+`) consistently yield ~10–12 distinct Pareto-optimal paths.

---

## Key Takeaways
- **No optimality loss on length**: Because NSGA-II is seeded with A* and uses elitist non-dominated sorting, it retains the exact optimal path length on **100%** of tasks.
- **Free improvements over A\***: On **65.9%** of tasks, NSGA-II finds a path with the **same optimal length as A\*** that is strictly smoother and/or farther from obstacles (exploiting the many equal-length shortest paths on octile grids).
- **Strong multi-objective scaling**: The longer the route, the larger the obstacle-clearance and smoothness gains per unit of extra distance.

---

## Raw Data (`Berlin_0_256_comparison.csv`)
Each row in [Berlin_0_256_comparison.csv](Berlin_0_256_comparison.csv) corresponds to one experiment in `Berlin_0_256.map.scen`:
- `task_idx`, `bucket`, `opt_dist`: experiment index, Moving AI bucket, and ground-truth optimal octile distance.
- `astar_length`, `astar_smoothness`, `astar_obs_penalty`, `astar_nodes`, `astar_time_s`: A* objectives, expanded nodes, and runtime.
- `nsga2_front_size`, `nsga2_time_s`: number of non-dominated paths found and runtime.
- `nsga2_min_length`, `nsga2_min_smoothness`, `nsga2_min_obs_penalty`: best value achieved on the Pareto front for each objective.
- `best_smooth_len_overhead_pct`, `best_obs_len_overhead_pct`: percentage length increase over A* for the smoothest and safest Pareto solutions.
- `smoothness_reduction_pct`, `obs_penalty_reduction_pct`: percentage reduction in turning angle and obstacle penalty relative to A*.
- `nsga2_dominates_astar`, `nsga2_matches_astar_len`: boolean flags indicating strict Pareto dominance over A* and exact optimal length match.
