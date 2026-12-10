import json
from pathlib import Path

import pytest

from src.environment.dynamic import ChangeSpec, DynamicEnvironment
from src.environment.grid import Grid
from src.pathfinding.astar import astar


def test_seed_generates_reusable_add_remove_and_regional_changes(tmp_path: Path) -> None:
    grid = Grid(("T" * 20, *("." * 20 for _ in range(9))))
    start, goal = (0, 2), (19, 8)
    specs = [
        ChangeSpec(10, "remove", "forte", (0, 0, 20, 1)),
        ChangeSpec(20, "add", "leve"),
        ChangeSpec(25, "toggle", "moderada", (5, 4, 10, 10)),
    ]
    plan = DynamicEnvironment.generate(grid, start, goal, specs, seed=123)
    assert plan == DynamicEnvironment.generate(grid, start, goal, specs, seed=123)
    assert plan.changes != DynamicEnvironment.generate(grid, start, goal, specs, seed=124).changes
    removed, added, regional = plan.changes
    assert (removed.candidate_count, added.candidate_count, regional.candidate_count) == (20, 179, 30)
    assert [len(change.edits) for change in plan.changes] == [1, 2, 1]
    assert (removed.edits[0].before, removed.edits[0].after) == ("T", ".")
    assert all((edit.before, edit.after) == (".", "T") for edit in added.edits)
    x, y = regional.edits[0].point
    assert 5 <= x < 10 and 4 <= y < 10
    assert added.before is removed.after and regional.before is added.after
    for change in plan.changes:
        assert all(change.after.in_bounds(edit.point) and edit.point not in (start, goal)
                   for edit in change.edits)
        assert astar(change.after, start, goal) is not None

    schedule = tmp_path / "schedule.json"
    plan.save(schedule)
    assert DynamicEnvironment.load(schedule, grid, start, goal) == plan
    with pytest.raises(ValueError, match="incompatível"):
        DynamicEnvironment.load(schedule, grid, goal, start)
    payload = json.loads(schedule.read_text(encoding="utf-8"))
    payload["changes"][1]["edits"][0]["point"] = list(goal)
    schedule.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="não elegível"):
        DynamicEnvironment.load(schedule, grid, start, goal)


def test_connectivity_can_reduce_actual_intensity() -> None:
    grid = Grid(("." * 30,))
    plan = DynamicEnvironment.generate(grid, (0, 0), (29, 0), [ChangeSpec(10, "add", "forte")], 1)
    change, = plan.changes

    assert change.candidate_count == 28
    assert change.spec.target(change.candidate_count) == 1
    assert change.edits == ()
    assert change.after is grid


def test_targeted_placement_prefers_shared_cells_then_routes_still_open() -> None:
    grid = Grid(("." * 9,) * 9)
    start, goal = (0, 4), (8, 4)
    direct = tuple((x, 4) for x in range(9))
    upper = (start, (1, 4), (2, 4), *((x, 3) for x in range(3, 8)), goal)
    lower = (start, *((x, 5) for x in range(9)), goal)
    spec = ChangeSpec(3, "add", "forte")

    def reference_routes(generation, earlier_changes):
        assert generation == 3
        assert earlier_changes == ()
        return [direct, upper, lower, lower]

    plan = DynamicEnvironment.generate(
        grid, start, goal, [spec], 123, reference_routes=reference_routes
    )
    change, = plan.changes
    first, second, *_ = [edit.point for edit in change.edits]
    assert first in {(1, 4), (2, 4)}
    assert second in lower[1:-1]
    assert len(change.edits) == spec.target(change.candidate_count) == 4
    assert astar(change.after, start, goal) is not None


@pytest.mark.parametrize(
    "specs",
    [
        [ChangeSpec(1, "add", "leve")],
        [ChangeSpec(10, "add", "leve"), ChangeSpec(10, "remove", "forte")],
        [ChangeSpec(10, "add", "leve", (0, 0, 6, 3))],
        [ChangeSpec(10, "paint", "leve")],
        [ChangeSpec(10, "add", "extrema")],
        [ChangeSpec(10, "add", "leve", block_size=0)],
        [ChangeSpec(10, "add", "leve", block_size=-2)],
        [ChangeSpec(10, "add", "leve", block_size=True)],
    ],
)
def test_invalid_environment_schedule_is_rejected(specs: list[ChangeSpec]) -> None:
    with pytest.raises(ValueError):
        DynamicEnvironment.generate(Grid((".....", ".....", ".....")), (0, 0), (4, 2), specs, 0)


def test_block_size_creates_contiguous_3x3_obstacles_and_round_trips(tmp_path: Path) -> None:
    grid = Grid(("." * 20,) * 15)
    start, goal = (0, 0), (19, 14)
    spec = ChangeSpec(2, "add", "moderada", region=(2, 2, 18, 13), block_size=3)
    plan = DynamicEnvironment.generate(grid, start, goal, [spec], seed=7)
    change, = plan.changes

    assert change.candidate_count == 16 * 11
    assert len(change.edits) == spec.target(change.candidate_count) == 5
    edited = {edit.point for edit in change.edits}
    assert all(2 <= x < 18 and 2 <= y < 13 for x, y in edited)
    xs = [x for x, _ in edited]
    ys = [y for _, y in edited]
    assert max(xs) - min(xs) <= 2 and max(ys) - min(ys) <= 2
    assert astar(change.after, start, goal) is not None

    schedule = tmp_path / "schedule_blocks.json"
    plan.save(schedule)
    assert DynamicEnvironment.load(schedule, grid, start, goal) == plan


def test_block_size_3x3_full_block_and_remaining_trim() -> None:
    grid = Grid(("." * 20,) * 20)
    start, goal = (0, 0), (19, 19)
    # 398 candidatas * 3% = 12 células -> 1 bloco 3x3 completo (9) + 3 células compactas restantes
    spec = ChangeSpec(2, "add", "moderada", block_size=3)
    plan = DynamicEnvironment.generate(grid, start, goal, [spec], seed=12)
    change, = plan.changes

    assert len(change.edits) == 12
    first_block = {edit.point for edit in change.edits[:9]}
    fx = [x for x, _ in first_block]
    fy = [y for _, y in first_block]
    assert max(fx) - min(fx) == 2 and max(fy) - min(fy) == 2
    assert astar(change.after, start, goal) is not None


def test_block_size_targeted_centers_on_shared_route_cell() -> None:
    grid = Grid(("." * 15,) * 15)
    start, goal = (0, 7), (14, 7)
    direct = tuple((x, 7) for x in range(15))
    upper = (start, (1, 7), (2, 7), *((x, 6) for x in range(3, 14)), goal)
    spec = ChangeSpec(3, "add", "forte", block_size=3)

    plan = DynamicEnvironment.generate(
        grid, start, goal, [spec], seed=5, reference_routes=lambda _g, _c: [direct, upper],
    )
    change, = plan.changes
    first_block = {edit.point for edit in change.edits[:9]}
    assert any(cell in first_block for cell in ((1, 7), (2, 7)))
    assert len(change.edits) == spec.target(change.candidate_count) == 11
    assert astar(change.after, start, goal) is not None


def test_block_size_rolls_back_atomically_when_disconnecting() -> None:
    # Corredor horizontal de altura 3: qualquer bloco 3x3 centrado na linha do meio (y=1) bloqueia tudo.
    grid = Grid(("." * 15,) * 3)
    start, goal = (0, 1), (14, 1)
    # Restringe a região à linha central (y=1) e força block_size=3: todo bloco 3x3 centrado em y=1
    # só tem candidatos na própria região (y=1), mas no corredor 3x15 sem region, todo bloco 3x3
    # centrado em (x, 1) ocupa y=0,1,2 e desconecta start de goal.
    spec = ChangeSpec(2, "add", "forte", block_size=3)
    plan = DynamicEnvironment.generate(grid, start, goal, [spec], seed=0)
    change, = plan.changes

    assert astar(change.after, start, goal) is not None
    # Nenhuma coluna deve ficar totalmente bloqueada em y=0, 1 e 2 simultaneamente.
    for x in range(15):
        assert not all(change.after.rows[y][x] == "T" for y in range(3))


def test_change_spec_from_mapping_rejects_invalid_block_size() -> None:
    for invalid in (0, -1, True, "3", 2.5):
        with pytest.raises(ValueError, match="block_size"):
            ChangeSpec.from_mapping({"generation": 2, "action": "add", "intensity": "leve", "block_size": invalid})
