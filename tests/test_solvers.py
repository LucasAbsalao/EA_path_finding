from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from moving_ai import Coord2D, MapData, load_pair, parse_map
from solvers import (
    SQRT2,
    astar,
    compute_obstacle_distance_map,
    crowding_distance,
    dominates,
    evaluate_path,
    fast_non_dominated_sort,
    nsga2,
    octile_distance,
    octile_neighbors,
    remove_loops,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STREET_MAP_DIR = REPO_ROOT / "data" / "street-map"
STREET_SCEN_DIR = REPO_ROOT / "data" / "street-scen"


def _make_map(rows: list[str], name: str = "synthetic.map") -> MapData:
    content = "\n".join([
        "type octile",
        f"height {len(rows)}",
        f"width {len(rows[0])}",
        "map",
        *rows,
    ])
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / name
        p.write_text(content, encoding="ascii")
        return parse_map(p)


def _assert_valid_octile_path(
    test_case: unittest.TestCase,
    map_data: MapData,
    path: tuple[Coord2D, ...],
    start: Coord2D,
    goal: Coord2D,
) -> None:
    test_case.assertGreaterEqual(len(path), 1)
    test_case.assertEqual(path[0], start)
    test_case.assertEqual(path[-1], goal)
    for c in path:
        test_case.assertTrue(map_data.is_passable(c.x, c.y), f"cell {c} not passable")
    for a, b in zip(path, path[1:]):
        dx = b.x - a.x
        dy = b.y - a.y
        test_case.assertIn(abs(dx), (0, 1))
        test_case.assertIn(abs(dy), (0, 1))
        test_case.assertNotEqual((dx, dy), (0, 0))
        if abs(dx) == 1 and abs(dy) == 1:
            # Verify no corner-cutting
            test_case.assertTrue(map_data.is_passable(a.x + dx, a.y))
            test_case.assertTrue(map_data.is_passable(a.x, a.y + dy))


class TestOctileAndMetrics(unittest.TestCase):
    def test_octile_distance(self) -> None:
        self.assertAlmostEqual(octile_distance(Coord2D(0, 0), Coord2D(0, 0)), 0.0)
        self.assertAlmostEqual(octile_distance(Coord2D(0, 0), Coord2D(3, 0)), 3.0)
        self.assertAlmostEqual(octile_distance(Coord2D(0, 0), Coord2D(2, 2)), 2.0 * SQRT2)
        self.assertAlmostEqual(octile_distance(Coord2D(0, 0), Coord2D(3, 1)), 2.0 + SQRT2)

    def test_octile_neighbors_no_corner_cutting(self) -> None:
        m = _make_map([
            ".@",
            "..",
        ])
        nbrs = {c for c, _ in octile_neighbors(m, Coord2D(0, 0))}
        # (1, 1) cannot be reached diagonally because (1, 0) is '@'
        self.assertEqual(nbrs, {Coord2D(0, 1)})

    def test_obstacle_distance_map_and_evaluate_path(self) -> None:
        m = _make_map([
            "@@@@@",
            "@...@",
            "@...@",
            "@...@",
            "@@@@@",
        ])
        dist_map = compute_obstacle_distance_map(m)
        self.assertEqual(dist_map[0, 0], 0.0)
        self.assertEqual(dist_map[1, 1], 1.0)
        self.assertEqual(dist_map[2, 2], 2.0)

        # Straight horizontal path through center: length=2.0, smoothness=0.0
        straight = (Coord2D(1, 2), Coord2D(2, 2), Coord2D(3, 2))
        obj_straight = evaluate_path(straight, dist_map)
        self.assertAlmostEqual(obj_straight.length, 2.0)
        self.assertAlmostEqual(obj_straight.smoothness, 0.0)
        # Distances along straight: [1, 2, 1] -> mean(1/d) = (1 + 0.5 + 1) / 3 = 2.5/3
        self.assertAlmostEqual(obj_straight.obstacle_penalty, 2.5 / 3.0)

        # 90-degree bend: smoothness = pi / 2
        bent = (Coord2D(1, 1), Coord2D(2, 1), Coord2D(2, 2))
        obj_bent = evaluate_path(bent, dist_map)
        self.assertAlmostEqual(obj_bent.length, 2.0)
        self.assertAlmostEqual(obj_bent.smoothness, math.pi / 2.0)

    def test_remove_loops(self) -> None:
        p = [Coord2D(0, 0), Coord2D(1, 0), Coord2D(1, 1), Coord2D(1, 0), Coord2D(2, 0)]
        self.assertEqual(remove_loops(p), (Coord2D(0, 0), Coord2D(1, 0), Coord2D(2, 0)))


class TestAStar(unittest.TestCase):
    def test_trivial_start_equals_goal(self) -> None:
        m = _make_map(["...", "...", "..."])
        sol = astar(m, Coord2D(1, 1), Coord2D(1, 1))
        self.assertTrue(sol.found)
        self.assertEqual(sol.path, (Coord2D(1, 1),))
        self.assertAlmostEqual(sol.cost, 0.0)

    def test_no_corner_cutting_detour(self) -> None:
        m = _make_map([
            ".@",
            "..",
        ])
        sol = astar(m, Coord2D(0, 0), Coord2D(1, 1))
        self.assertTrue(sol.found)
        _assert_valid_octile_path(self, m, sol.path, Coord2D(0, 0), Coord2D(1, 1))
        self.assertAlmostEqual(sol.cost, 2.0)

    def test_unreachable_goal(self) -> None:
        m = _make_map([
            ".@.",
            "@@@",
            "...",
        ])
        sol = astar(m, Coord2D(0, 0), Coord2D(2, 2))
        self.assertFalse(sol.found)
        self.assertEqual(sol.path, ())
        self.assertTrue(math.isinf(sol.cost))

    def test_matches_moving_ai_optimal_distances_on_berlin_256(self) -> None:
        pair = load_pair(
            STREET_MAP_DIR / "Berlin_0_256.map",
            STREET_SCEN_DIR / "Berlin_0_256.map.scen",
            validate=True,
        )
        for task_idx in (0, 50, 250, 500, 900):
            task = pair.scenario[task_idx]
            sol = astar(pair.map_data, task.start, task.goal)
            self.assertTrue(sol.found, f"task {task_idx} should be solvable")
            self.assertAlmostEqual(sol.cost, task.dist, places=5)
            _assert_valid_octile_path(self, pair.map_data, sol.path, task.start, task.goal)


class TestNSGA2Core(unittest.TestCase):
    def test_dominates_and_fast_non_dominated_sort(self) -> None:
        self.assertTrue(dominates((1.0, 2.0, 3.0), (1.0, 2.5, 3.0)))
        self.assertFalse(dominates((1.0, 2.0, 3.0), (1.0, 2.0, 3.0)))
        self.assertFalse(dominates((1.0, 3.0, 2.0), (2.0, 1.0, 2.0)))

        objs = [
            (1.0, 5.0, 5.0),  # 0: F0
            (2.0, 3.0, 4.0),  # 1: F0
            (5.0, 1.0, 3.0),  # 2: F0
            (3.0, 4.0, 5.0),  # 3: dominated by 1 -> F1
            (4.0, 5.0, 6.0),  # 4: dominated by 1 and 3 -> F2
        ]
        fronts = fast_non_dominated_sort(objs)
        self.assertEqual([sorted(f) for f in fronts], [[0, 1, 2], [3], [4]])

        cd = crowding_distance(fronts[0], objs)
        self.assertTrue(math.isinf(cd[0]))
        self.assertTrue(math.isinf(cd[2]))
        self.assertGreater(cd[1], 0.0)

    def test_nsga2_synthetic_tradeoff(self) -> None:
        # Narrow wall-hugging shortcut on top vs wider open corridor below
        m = _make_map([
            "@@@@@@@@@@",
            "@........@",
            "@.@@@@@@.@",
            "@........@",
            "@........@",
            "@........@",
            "@........@",
            "@@@@@@@@@@",
        ])
        start, goal = Coord2D(1, 2), Coord2D(8, 2)
        result = nsga2(m, start, goal, population_size=12, generations=6, seed=42)
        self.assertGreaterEqual(len(result.pareto_front), 1)
        for sol in result.pareto_front:
            self.assertTrue(sol.found)
            self.assertIsNotNone(sol.objectives)
            _assert_valid_octile_path(self, m, sol.path, start, goal)

        # Verify Pareto front members are mutually non-dominated
        front_objs = [s.objectives.as_tuple() for s in result.pareto_front if s.objectives]
        for i, a in enumerate(front_objs):
            for j, b in enumerate(front_objs):
                if i != j:
                    self.assertFalse(dominates(a, b), f"{a} should not dominate {b}")

    def test_nsga2_reproducible_on_berlin_256(self) -> None:
        pair = load_pair(
            STREET_MAP_DIR / "Berlin_0_256.map",
            STREET_SCEN_DIR / "Berlin_0_256.map.scen",
            validate=True,
        )
        task = pair.scenario[250]
        r1 = nsga2(
            pair.map_data,
            task.start,
            task.goal,
            population_size=12,
            generations=4,
            seed=7,
        )
        r2 = nsga2(
            pair.map_data,
            task.start,
            task.goal,
            population_size=12,
            generations=4,
            seed=7,
        )
        self.assertGreaterEqual(len(r1.pareto_front), 1)
        self.assertEqual(
            [s.objectives for s in r1.pareto_front],
            [s.objectives for s in r2.pareto_front],
        )
        best_len = r1.best_by_length()
        assert best_len is not None
        self.assertAlmostEqual(best_len.cost, task.dist, places=5)
        for sol in r1.pareto_front:
            _assert_valid_octile_path(self, pair.map_data, sol.path, task.start, task.goal)


if __name__ == "__main__":
    unittest.main()
