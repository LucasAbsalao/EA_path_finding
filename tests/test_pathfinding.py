from math import sqrt

import pytest

from src.environment.grid import Grid, Point
from src.pathfinding.astar import astar, octile_distance
from src.pathfinding.path import path_length, path_violation, validate_path


def test_eight_neighbors_and_map_bounds() -> None:
    grid = Grid(("...", "...", "..."))

    assert set(grid.neighbors((1, 1))) == {
        (0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2), (2, 2)
    }
    assert set(grid.neighbors((0, 0))) == {(0, 1), (1, 0), (1, 1)}


def test_terrain_transitions() -> None:
    grid = Grid((".GSWW@OT",))

    assert grid.can_step((0, 0), (1, 0))
    assert grid.can_step((1, 0), (2, 0))
    assert grid.can_step((2, 0), (1, 0))
    assert grid.can_step((3, 0), (4, 0))
    assert not grid.can_step((2, 0), (3, 0))
    assert not grid.can_step((3, 0), (2, 0))
    assert all(not grid.is_traversable((x, 0)) for x in (5, 6, 7))


@pytest.mark.parametrize("rows", [(".@", ".."), ("..", "@."), (".W", "..")])
def test_diagonal_requires_both_side_cells(rows: tuple[str, ...]) -> None:
    grid = Grid(rows)

    assert not grid.can_step((0, 0), (1, 1))
    route = astar(grid, (0, 0), (1, 1))
    assert route is not None
    assert path_length(route) == 2.0


def test_disconnected_map() -> None:
    assert astar(Grid((".@", "@.")), (0, 0), (1, 1)) is None


@pytest.mark.parametrize("goal", [(1, 0), (2, 0), (-1, 0)])
def test_invalid_endpoint(goal: Point) -> None:
    with pytest.raises(ValueError, match="destino"):
        astar(Grid((".T",)), (0, 0), goal)


@pytest.mark.parametrize(
    ("rows", "start", "goal", "expected"),
    [
        (("...", "..."), (0, 0), (0, 0), 0.0),
        (("....", "....", "...."), (0, 0), (3, 2), 1 + 2 * sqrt(2)),
        ((".T.", ".T.", "..."), (0, 0), (2, 0), 6.0),
    ],
)
def test_optimal_path(
    rows: tuple[str, ...], start: Point, goal: Point, expected: float
) -> None:
    grid = Grid(rows)
    route = astar(grid, start, goal)

    assert route is not None
    assert validate_path(grid, route, start, goal)
    assert path_length(route) == pytest.approx(expected)
    assert octile_distance(start, goal) <= expected


def test_path_validation_rejects_bad_endpoints_and_steps() -> None:
    grid = Grid((".@.", "..."))
    start, goal = (0, 0), (2, 1)

    assert not validate_path(grid, [], start, goal)
    assert not validate_path(grid, [(0, 1), (1, 1), goal], start, goal)
    assert not validate_path(grid, [start, (1, 1), goal], start, goal)
    assert not validate_path(grid, [start, goal], start, goal)
    assert not validate_path(grid, [(1, 0)], (1, 0), (1, 0))
    with pytest.raises(ValueError, match="não adjacentes"):
        path_length([start, goal])
    with pytest.raises(ValueError, match="vazio"):
        path_length([])


def test_path_violation_counts_invalid_steps_and_matches_validate_path() -> None:
    grid = Grid((".....", ".TTT.", "....."))
    start, goal = (0, 1), (4, 1)
    valid = (start, (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), goal)
    one_corner_cut = (start, (1, 0), (2, 0), (3, 0), (4, 0), goal)  # (0,1)->(1,0) corta quina de (1,1)=T
    one_obstacle = (start, (1, 1), (2, 0), (3, 0), (4, 0), goal)
    three_obstacles = (start, (1, 1), (2, 1), (3, 1), goal)

    assert path_violation(grid, valid, start, goal) == 0
    assert validate_path(grid, valid, start, goal)
    assert path_violation(grid, one_corner_cut, start, goal) == 1
    assert not validate_path(grid, one_corner_cut, start, goal)
    assert 0 < path_violation(grid, one_obstacle, start, goal) < path_violation(grid, three_obstacles, start, goal)
