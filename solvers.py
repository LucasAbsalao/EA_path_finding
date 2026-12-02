from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import heapq
import math
import random
import time

import numpy as np

from moving_ai import Coord2D, MapData


SQRT2 = math.sqrt(2.0)
CARDINAL_MOVES: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL_MOVES: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass(frozen=True, slots=True)
class PathObjectives:
    """Multi-objective metrics for a grid path (all minimized)."""

    length: float
    smoothness: float
    obstacle_penalty: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.length, self.smoothness, self.obstacle_penalty)


@dataclass(frozen=True, slots=True)
class PathSolution:
    """Result of a single pathfinding solution."""

    algorithm: str
    path: tuple[Coord2D, ...]
    cost: float
    found: bool
    nodes_expanded: int
    runtime_s: float
    objectives: PathObjectives | None = None


@dataclass(frozen=True)
class NSGA2Result:
    """Result of an NSGA-II multi-objective pathfinding run."""

    pareto_front: tuple[PathSolution, ...]
    population: tuple[PathSolution, ...]
    generations: int
    runtime_s: float
    seed: int | None = None

    def best_by_length(self) -> PathSolution | None:
        if not self.pareto_front:
            return None
        return min(
            self.pareto_front,
            key=lambda s: s.objectives.length if s.objectives else s.cost,
        )

    def best_by_smoothness(self) -> PathSolution | None:
        if not self.pareto_front:
            return None
        return min(
            self.pareto_front,
            key=lambda s: s.objectives.smoothness if s.objectives else math.inf,
        )

    def best_by_clearance(self) -> PathSolution | None:
        if not self.pareto_front:
            return None
        return min(
            self.pareto_front,
            key=lambda s: s.objectives.obstacle_penalty if s.objectives else math.inf,
        )


def octile_distance(a: Coord2D, b: Coord2D) -> float:
    """Exact octile distance heuristic for 8-neighbor grids."""
    dx = abs(a.x - b.x)
    dy = abs(a.y - b.y)
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


def octile_neighbors(map_data: MapData, coord: Coord2D) -> Iterator[tuple[Coord2D, float]]:
    """Yield passable 8-neighbor coordinates and step costs without corner-cutting."""
    x, y = coord.x, coord.y
    for dx, dy in CARDINAL_MOVES:
        nx, ny = x + dx, y + dy
        if map_data.is_passable(nx, ny):
            yield Coord2D(nx, ny), 1.0
    for dx, dy in DIAGONAL_MOVES:
        nx, ny = x + dx, y + dy
        if (
            map_data.is_passable(nx, ny)
            and map_data.is_passable(x + dx, y)
            and map_data.is_passable(x, y + dy)
        ):
            yield Coord2D(nx, ny), SQRT2


def compute_obstacle_distance_map(map_data: MapData) -> np.ndarray:
    """Compute grid distance from each cell to the nearest unpassable cell via multi-source BFS.

    Unpassable cells have distance 0.0; passable cells adjacent to an obstacle
    have distance 1.0, increasing outward. If the map has no obstacles, all
    cells receive `float(max(width, height))`.
    """
    w, h = map_data.width, map_data.height
    bits = map_data.bits
    dist = np.full((h, w), -1.0, dtype=np.float64)
    queue: deque[tuple[int, int]] = deque()

    for y in range(h):
        row_offset = y * w
        for x in range(w):
            if bits[row_offset + x] == 0:
                dist[y, x] = 0.0
                queue.append((x, y))

    if not queue:
        dist.fill(float(max(w, h)))
        return dist

    while queue:
        x, y = queue.popleft()
        next_d = dist[y, x] + 1.0
        if x > 0 and dist[y, x - 1] < 0.0:
            dist[y, x - 1] = next_d
            queue.append((x - 1, y))
        if x + 1 < w and dist[y, x + 1] < 0.0:
            dist[y, x + 1] = next_d
            queue.append((x + 1, y))
        if y > 0 and dist[y - 1, x] < 0.0:
            dist[y - 1, x] = next_d
            queue.append((x, y - 1))
        if y + 1 < h and dist[y + 1, x] < 0.0:
            dist[y + 1, x] = next_d
            queue.append((x, y + 1))

    return dist


def evaluate_path(
    path: Sequence[Coord2D],
    obstacle_dist: np.ndarray,
) -> PathObjectives:
    """Compute (length, smoothness, obstacle_penalty) for a valid grid path.

    - length: sum of octile step lengths (1.0 cardinal, sqrt(2) diagonal).
    - smoothness: sum of turning angles in radians between consecutive segments.
    - obstacle_penalty: mean of `1 / d(cell)` over all cells in the path, where
      `d(cell)` is the distance to the nearest obstacle.
    """
    if not path:
        return PathObjectives(math.inf, math.inf, math.inf)

    length = 0.0
    smoothness = 0.0

    prev_dx = 0
    prev_dy = 0
    prev_norm = 0.0

    for i in range(1, len(path)):
        dx = path[i].x - path[i - 1].x
        dy = path[i].y - path[i - 1].y
        norm = SQRT2 if (dx != 0 and dy != 0) else math.hypot(dx, dy)
        length += norm

        if i >= 2 and prev_norm > 0.0 and norm > 0.0:
            cos_theta = (prev_dx * dx + prev_dy * dy) / (prev_norm * norm)
            cos_theta = max(-1.0, min(1.0, cos_theta))
            smoothness += math.acos(cos_theta)

        prev_dx, prev_dy, prev_norm = dx, dy, norm

    inv_clearance_sum = 0.0
    for c in path:
        d = float(obstacle_dist[c.y, c.x])
        inv_clearance_sum += 1.0 / max(d, 1e-6)
    obstacle_penalty = inv_clearance_sum / len(path)

    return PathObjectives(
        length=length,
        smoothness=smoothness,
        obstacle_penalty=obstacle_penalty,
    )


def _astar_core(
    map_data: MapData,
    start: Coord2D,
    goal: Coord2D,
    *,
    obstacle_dist: np.ndarray | None = None,
    obstacle_weight: float = 0.0,
    noise_scale: float = 0.0,
    rng: random.Random | None = None,
    max_expansions: int | None = None,
) -> tuple[tuple[Coord2D, ...], float, bool, int]:
    """Internal 8-neighbor no-corner-cutting A* with optional clearance/noise weights.

    Returns `(path, octile_cost, found, nodes_expanded)`.
    """
    if not map_data.is_passable(start.x, start.y) or not map_data.is_passable(goal.x, goal.y):
        return (), math.inf, False, 0

    if start == goal:
        return (start,), 0.0, True, 0

    w = map_data.width
    h = map_data.height
    bits = map_data.bits

    start_idx = start.y * w + start.x
    goal_idx = goal.y * w + goal.x
    gx_goal, gy_goal = goal.x, goal.y

    use_obs = obstacle_weight > 0.0 and obstacle_dist is not None
    use_noise = noise_scale > 0.0 and rng is not None

    def heuristic(x: int, y: int) -> float:
        dx = abs(x - gx_goal)
        dy = abs(y - gy_goal)
        return (dx + dy) + (SQRT2 - 2.0) * (dx if dx < dy else dy)

    g_score: dict[int, float] = {start_idx: 0.0}
    came_from: dict[int, int] = {}
    closed: set[int] = set()

    open_heap: list[tuple[float, float, int]] = [(heuristic(start.x, start.y), 0.0, start_idx)]
    nodes_expanded = 0

    while open_heap:
        _, neg_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)

        if current == goal_idx:
            # Reconstruct path
            rev_path: list[Coord2D] = []
            node = goal_idx
            while node != start_idx:
                ny, nx = divmod(node, w)
                rev_path.append(Coord2D(nx, ny))
                node = came_from[node]
            rev_path.append(start)
            rev_path.reverse()
            path_tuple = tuple(rev_path)
            # Compute true octile cost (independent of any search weights)
            true_cost = 0.0
            for i in range(1, len(path_tuple)):
                dx = abs(path_tuple[i].x - path_tuple[i - 1].x)
                dy = abs(path_tuple[i].y - path_tuple[i - 1].y)
                true_cost += SQRT2 if (dx == 1 and dy == 1) else 1.0
            return path_tuple, true_cost, True, nodes_expanded

        nodes_expanded += 1
        if max_expansions is not None and nodes_expanded >= max_expansions:
            return (), math.inf, False, nodes_expanded

        cy, cx = divmod(current, w)
        cur_g = -neg_g

        # Cardinal neighbors
        for dx, dy in CARDINAL_MOVES:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h:
                n_idx = ny * w + nx
                if bits[n_idx] == 1 and n_idx not in closed:
                    step_cost = 1.0
                    if use_obs:
                        d = float(obstacle_dist[ny, nx])  # type: ignore[index]
                        step_cost += obstacle_weight / max(d, 1e-6)
                    if use_noise:
                        step_cost += rng.random() * noise_scale  # type: ignore[union-attr]
                    tentative_g = cur_g + step_cost
                    if tentative_g < g_score.get(n_idx, math.inf):
                        g_score[n_idx] = tentative_g
                        came_from[n_idx] = current
                        f = tentative_g + heuristic(nx, ny)
                        heapq.heappush(open_heap, (f, -tentative_g, n_idx))

        # Diagonal neighbors (no corner-cutting)
        for dx, dy in DIAGONAL_MOVES:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h:
                n_idx = ny * w + nx
                if (
                    bits[n_idx] == 1
                    and n_idx not in closed
                    and bits[cy * w + nx] == 1
                    and bits[ny * w + cx] == 1
                ):
                    step_cost = SQRT2
                    if use_obs:
                        d = float(obstacle_dist[ny, nx])  # type: ignore[index]
                        step_cost += obstacle_weight / max(d, 1e-6)
                    if use_noise:
                        step_cost += rng.random() * noise_scale  # type: ignore[union-attr]
                    tentative_g = cur_g + step_cost
                    if tentative_g < g_score.get(n_idx, math.inf):
                        g_score[n_idx] = tentative_g
                        came_from[n_idx] = current
                        f = tentative_g + heuristic(nx, ny)
                        heapq.heappush(open_heap, (f, -tentative_g, n_idx))

    return (), math.inf, False, nodes_expanded


def astar(map_data: MapData, start: Coord2D, goal: Coord2D) -> PathSolution:
    """Solve shortest path on a Moving AI octile grid using A* (no corner-cutting)."""
    t0 = time.perf_counter()
    path, cost, found, nodes_expanded = _astar_core(map_data, start, goal)
    elapsed = time.perf_counter() - t0
    return PathSolution(
        algorithm="astar",
        path=path,
        cost=cost,
        found=found,
        nodes_expanded=nodes_expanded,
        runtime_s=elapsed,
    )


# ---------------------------------------------------------------------------
# NSGA-II Multi-Objective Pathfinding
# ---------------------------------------------------------------------------

def dominates(
    a: Sequence[float],
    b: Sequence[float],
    eps: float = 1e-9,
) -> bool:
    """Return True if objective vector `a` Pareto-dominates `b` (minimization)."""
    strictly_better = False
    for x, y in zip(a, b):
        if x > y + eps:
            return False
        if x < y - eps:
            strictly_better = True
    return strictly_better


def fast_non_dominated_sort(
    objectives: Sequence[Sequence[float]],
) -> list[list[int]]:
    """Deb et al. (2002) fast non-dominated sort returning fronts as index lists."""
    n = len(objectives)
    if n == 0:
        return []

    dominated_by: list[list[int]] = [[] for _ in range(n)]
    domination_count = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        obj_p = objectives[p]
        for q in range(n):
            if p == q:
                continue
            obj_q = objectives[q]
            if dominates(obj_p, obj_q):
                dominated_by[p].append(q)
            elif dominates(obj_q, obj_p):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1

    return fronts


def crowding_distance(
    front: Sequence[int],
    objectives: Sequence[Sequence[float]],
) -> dict[int, float]:
    """Compute NSGA-II crowding distance for each individual index in `front`."""
    distances: dict[int, float] = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            distances[idx] = math.inf
        return distances

    num_objectives = len(objectives[front[0]])
    for m in range(num_objectives):
        sorted_front = sorted(front, key=lambda idx: objectives[idx][m])
        distances[sorted_front[0]] = math.inf
        distances[sorted_front[-1]] = math.inf

        min_val = objectives[sorted_front[0]][m]
        max_val = objectives[sorted_front[-1]][m]
        span = max_val - min_val
        if span == 0.0:
            continue

        for k in range(1, len(sorted_front) - 1):
            prev_val = objectives[sorted_front[k - 1]][m]
            next_val = objectives[sorted_front[k + 1]][m]
            distances[sorted_front[k]] += (next_val - prev_val) / span

    return distances


def remove_loops(path: Sequence[Coord2D]) -> tuple[Coord2D, ...]:
    """Remove any self-intersecting cycles from a grid path in O(n) time."""
    if len(path) <= 2:
        return tuple(path)

    cleaned: list[Coord2D] = []
    seen_index: dict[Coord2D, int] = {}
    for node in path:
        if node in seen_index:
            cut_idx = seen_index[node]
            for removed in cleaned[cut_idx + 1 :]:
                del seen_index[removed]
            del cleaned[cut_idx + 1 :]
        else:
            seen_index[node] = len(cleaned)
            cleaned.append(node)
    return tuple(cleaned)


def _path_crossover(
    parent1: tuple[Coord2D, ...],
    parent2: tuple[Coord2D, ...],
    map_data: MapData,
    obstacle_dist: np.ndarray,
    rng: random.Random,
) -> tuple[tuple[Coord2D, ...], tuple[Coord2D, ...]]:
    """Common-node crossover between two valid grid paths (with local bridge fallback)."""
    if len(parent1) <= 2 or len(parent2) <= 2:
        return parent1, parent2

    p2_indices: dict[Coord2D, int] = {
        node: idx for idx, node in enumerate(parent2[1:-1], start=1)
    }
    common: list[tuple[int, int]] = [
        (i, p2_indices[node])
        for i, node in enumerate(parent1[1:-1], start=1)
        if node in p2_indices
    ]

    if common:
        i, j = rng.choice(common)
        child1 = remove_loops(parent1[:i] + parent2[j:])
        child2 = remove_loops(parent2[:j] + parent1[i:])
        return child1, child2

    # Fallback: bridge random internal nodes using local A*
    i = rng.randrange(1, len(parent1) - 1)
    j = rng.randrange(1, len(parent2) - 1)
    bridge1, _, ok1, _ = _astar_core(
        map_data,
        parent1[i],
        parent2[j],
        obstacle_dist=obstacle_dist,
        obstacle_weight=rng.uniform(0.0, 5.0),
    )
    child1 = (
        remove_loops(parent1[:i] + bridge1 + parent2[j + 1 :])
        if ok1
        else parent1
    )

    bridge2, _, ok2, _ = _astar_core(
        map_data,
        parent2[j],
        parent1[i],
        obstacle_dist=obstacle_dist,
        obstacle_weight=rng.uniform(0.0, 5.0),
    )
    child2 = (
        remove_loops(parent2[:j] + bridge2 + parent1[i + 1 :])
        if ok2
        else parent2
    )
    return child1, child2


def _path_mutate(
    path: tuple[Coord2D, ...],
    map_data: MapData,
    obstacle_dist: np.ndarray,
    rng: random.Random,
) -> tuple[Coord2D, ...]:
    """Mutate a valid grid path by re-routing a random subpath with weighted/noisy A*."""
    n = len(path)
    if n <= 3:
        return path

    max_span = max(2, min(n - 1, max(6, n // 3)))
    span = rng.randint(2, max_span)
    i = rng.randint(0, n - 1 - span)
    j = i + span

    # Mix of pure shortest shortcutting (smoothing/length) and clearance/noisy detours
    mode = rng.random()
    if mode < 0.35:
        obs_w = 0.0
        noise = 0.0
    elif mode < 0.70:
        obs_w = rng.uniform(1.0, 20.0)
        noise = rng.uniform(0.0, 0.5)
    else:
        obs_w = rng.uniform(0.0, 8.0)
        noise = rng.uniform(0.5, 2.5)

    subpath, _, ok, _ = _astar_core(
        map_data,
        path[i],
        path[j],
        obstacle_dist=obstacle_dist,
        obstacle_weight=obs_w,
        noise_scale=noise,
        rng=rng,
    )
    if not ok:
        return path

    return remove_loops(path[:i] + subpath + path[j + 1 :])


def _make_solution(
    path: tuple[Coord2D, ...],
    obstacle_dist: np.ndarray,
    runtime_s: float,
    nodes_expanded: int = 0,
) -> PathSolution:
    obj = evaluate_path(path, obstacle_dist)
    return PathSolution(
        algorithm="nsga2",
        path=path,
        cost=obj.length,
        found=bool(path),
        nodes_expanded=nodes_expanded,
        runtime_s=runtime_s,
        objectives=obj,
    )


def nsga2(
    map_data: MapData,
    start: Coord2D,
    goal: Coord2D,
    *,
    population_size: int = 20,
    generations: int = 15,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.5,
    seed: int | None = None,
    obstacle_dist: np.ndarray | None = None,
) -> NSGA2Result:
    """Multi-objective grid pathfinding using NSGA-II.

    Minimizes three objectives simultaneously:
    1. Octile path length
    2. Total turning angle in radians (smoothness)
    3. Mean obstacle proximity penalty (`mean(1 / d(cell))`)
    """
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if generations < 0:
        raise ValueError("generations must be non-negative")

    t0 = time.perf_counter()
    rng = random.Random(seed)
    if obstacle_dist is None:
        obstacle_dist = compute_obstacle_distance_map(map_data)

    # First check reachability with exact shortest A*
    base_path, _, found, _ = _astar_core(map_data, start, goal)
    if not found:
        return NSGA2Result(
            pareto_front=(),
            population=(),
            generations=0,
            runtime_s=time.perf_counter() - t0,
            seed=seed,
        )

    if start == goal:
        sol = _make_solution(base_path, obstacle_dist, time.perf_counter() - t0)
        return NSGA2Result(
            pareto_front=(sol,),
            population=(sol,),
            generations=0,
            runtime_s=time.perf_counter() - t0,
            seed=seed,
        )

    # Initialize diverse valid population using clearance-weighted & noisy A*
    pop_paths: list[tuple[Coord2D, ...]] = [base_path]
    weight_schedule = [
        0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0,
    ]
    for k in range(1, population_size):
        if k - 1 < len(weight_schedule):
            obs_w = weight_schedule[k - 1]
            noise = rng.uniform(0.0, 0.25)
        else:
            obs_w = rng.uniform(0.0, 25.0)
            noise = rng.uniform(0.2, 2.0)

        cand_path, _, ok, _ = _astar_core(
            map_data,
            start,
            goal,
            obstacle_dist=obstacle_dist,
            obstacle_weight=obs_w,
            noise_scale=noise,
            rng=rng,
        )
        pop_paths.append(cand_path if ok else base_path)

    pop_objs: list[PathObjectives] = [evaluate_path(p, obstacle_dist) for p in pop_paths]

    def assign_ranks_and_crowding(
        objs: Sequence[PathObjectives],
    ) -> tuple[list[list[int]], list[int], list[float]]:
        obj_tuples = [o.as_tuple() for o in objs]
        fronts = fast_non_dominated_sort(obj_tuples)
        ranks = [0] * len(objs)
        crowds = [0.0] * len(objs)
        for rank_idx, front in enumerate(fronts):
            cd = crowding_distance(front, obj_tuples)
            for idx in front:
                ranks[idx] = rank_idx
                crowds[idx] = cd[idx]
        return fronts, ranks, crowds

    def tournament_select(ranks: Sequence[int], crowds: Sequence[float]) -> int:
        a = rng.randrange(len(ranks))
        b = rng.randrange(len(ranks))
        if ranks[a] < ranks[b]:
            return a
        if ranks[b] < ranks[a]:
            return b
        return a if crowds[a] >= crowds[b] else b

    _, ranks, crowds = assign_ranks_and_crowding(pop_objs)

    for _ in range(generations):
        offspring_paths: list[tuple[Coord2D, ...]] = []
        while len(offspring_paths) < population_size:
            p1_idx = tournament_select(ranks, crowds)
            p2_idx = tournament_select(ranks, crowds)
            p1, p2 = pop_paths[p1_idx], pop_paths[p2_idx]

            if rng.random() < crossover_rate:
                c1, c2 = _path_crossover(p1, p2, map_data, obstacle_dist, rng)
            else:
                c1, c2 = p1, p2

            if rng.random() < mutation_rate:
                c1 = _path_mutate(c1, map_data, obstacle_dist, rng)
            if rng.random() < mutation_rate:
                c2 = _path_mutate(c2, map_data, obstacle_dist, rng)

            offspring_paths.append(c1)
            if len(offspring_paths) < population_size:
                offspring_paths.append(c2)

        combined_paths = pop_paths + offspring_paths
        combined_objs = pop_objs + [evaluate_path(p, obstacle_dist) for p in offspring_paths]

        fronts, _, _ = assign_ranks_and_crowding(combined_objs)
        combined_tuples = [o.as_tuple() for o in combined_objs]

        next_paths: list[tuple[Coord2D, ...]] = []
        next_objs: list[PathObjectives] = []

        for front in fronts:
            if len(next_paths) + len(front) <= population_size:
                for idx in front:
                    next_paths.append(combined_paths[idx])
                    next_objs.append(combined_objs[idx])
            else:
                cd = crowding_distance(front, combined_tuples)
                sorted_front = sorted(front, key=lambda idx: cd[idx], reverse=True)
                remaining = population_size - len(next_paths)
                for idx in sorted_front[:remaining]:
                    next_paths.append(combined_paths[idx])
                    next_objs.append(combined_objs[idx])
                break

        pop_paths = next_paths
        pop_objs = next_objs
        _, ranks, crowds = assign_ranks_and_crowding(pop_objs)

    total_time = time.perf_counter() - t0
    final_fronts, _, _ = assign_ranks_and_crowding(pop_objs)

    population = tuple(
        PathSolution(
            algorithm="nsga2",
            path=p,
            cost=o.length,
            found=True,
            nodes_expanded=0,
            runtime_s=total_time,
            objectives=o,
        )
        for p, o in zip(pop_paths, pop_objs)
    )

    # Deduplicate identical paths in the Pareto front and sort by length
    seen_paths: set[tuple[Coord2D, ...]] = set()
    front_solutions: list[PathSolution] = []
    for idx in final_fronts[0]:
        sol = population[idx]
        if sol.path not in seen_paths:
            seen_paths.add(sol.path)
            front_solutions.append(sol)
    front_solutions.sort(key=lambda s: s.objectives.length if s.objectives else s.cost)

    return NSGA2Result(
        pareto_front=tuple(front_solutions),
        population=population,
        generations=generations,
        runtime_s=total_time,
        seed=seed,
    )
