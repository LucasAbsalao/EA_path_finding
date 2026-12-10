"""Planejamento e reprodução determinística de mudanças em grades."""

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from random import Random
from typing import Any

from src.pathfinding.astar import astar

from .grid import OBSTACLES, Grid, Point

INTENSITIES = {"leve": 1, "moderada": 3, "forte": 5}
Region = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class ChangeSpec:
    generation: int
    action: str
    intensity: str
    region: Region | None = None
    block_size: int = 1

    @classmethod
    def from_mapping(cls, value: Any) -> "ChangeSpec":
        if not isinstance(value, dict):
            raise ValueError("cada mudança deve ser um objeto com geração, ação e intensidade")
        region = value.get("region")
        if region is not None:
            if not isinstance(region, list) or len(region) != 4 or any(type(x) is not int for x in region):
                raise ValueError("region deve conter quatro inteiros [x0, y0, x1, y1]")
            region = tuple(region)
        block_size = value.get("block_size", 1)
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size deve ser um inteiro ≥ 1")
        return cls(value.get("generation"), value.get("action"), value.get("intensity"), region, block_size)

    def candidates(self, grid: Grid, start: Point, goal: Point) -> list[Point]:
        if self.action not in ("add", "remove", "toggle"):
            raise ValueError("action deve ser add, remove ou toggle")
        if self.intensity not in tuple(INTENSITIES):
            raise ValueError("intensity deve ser leve, moderada ou forte")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("block_size deve ser um inteiro ≥ 1")
        x0, y0, x1, y1 = self.region or (0, 0, grid.width, grid.height)
        if not (0 <= x0 < x1 <= grid.width and 0 <= y0 < y1 <= grid.height):
            raise ValueError("region deve ser não vazia e estar dentro do mapa")
        points = []
        for y in range(y0, y1):
            for x in range(x0, x1):
                point = (x, y)
                blocked = grid.rows[y][x] in OBSTACLES
                if point != start and point != goal and (
                    self.action == "toggle" or blocked == (self.action == "remove")
                ):
                    points.append(point)
        return points

    def target(self, candidate_count: int) -> int:
        return (candidate_count * INTENSITIES[self.intensity] + 50) // 100


@dataclass(frozen=True, slots=True)
class CellEdit:
    point: Point
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class EnvironmentChange:
    spec: ChangeSpec
    candidate_count: int
    edits: tuple[CellEdit, ...]
    before: Grid
    after: Grid


def _fingerprint(grid: Grid) -> str:
    return sha256("\n".join(grid.rows).encode("ascii")).hexdigest()


def _required_cells(route: Sequence[Point]) -> set[Point]:
    cells = set(route)
    for (x, y), (nx, ny) in pairwise(route):
        if x != nx and y != ny:
            cells.update(((nx, y), (x, ny)))
    return cells


def _route_coverage(
    routes: Sequence[Sequence[Point]],
) -> tuple[dict[Point, set[int]], dict[Point, set[int]], set[int]]:
    on_route: dict[Point, set[int]] = defaultdict(set)
    required: dict[Point, set[int]] = defaultdict(set)
    active = set()
    for index, route in enumerate(dict.fromkeys(map(tuple, routes))):
        active.add(index)
        for cell in route:
            on_route[cell].add(index)
        for cell in _required_cells(route):
            required[cell].add(index)
    return on_route, required, active


def _apply_cell(rows: list[str], point: Point, symbol: str) -> None:
    x, y = point
    row = rows[y]
    rows[y] = row[:x] + symbol + row[x + 1:]


def _replacement(symbol: str) -> str:
    return "." if symbol in OBSTACLES else "T"


def _block_cells(center: Point, size: int) -> tuple[Point, ...]:
    if size == 1:
        return (center,)
    cx, cy = center
    offset = size // 2
    return tuple(
        (x, y)
        for y in range(cy - offset, cy - offset + size)
        for x in range(cx - offset, cx - offset + size)
    )


def _check_generations(specs: Sequence[ChangeSpec]) -> None:
    previous = 1
    for spec in specs:
        if type(spec.generation) is not int or spec.generation <= previous:
            raise ValueError("gerações de mudança devem ser inteiras, crescentes e maiores que 1")
        previous = spec.generation


@dataclass(frozen=True, slots=True)
class DynamicEnvironment:
    initial: Grid
    start: Point
    goal: Point
    seed: int
    changes: tuple[EnvironmentChange, ...]

    @classmethod
    def generate(
        cls, grid: Grid, start: Point, goal: Point, specs: Sequence[ChangeSpec], seed: int,
        *, reference_routes: Callable[[int, tuple[EnvironmentChange, ...]],
                                     Sequence[Sequence[Point]]] | None = None,
    ) -> "DynamicEnvironment":
        _check_generations(specs)
        if type(seed) is not int or seed < 0:
            raise ValueError("a seed ambiental deve ser um inteiro não negativo")
        route = astar(grid, start, goal)
        if route is None:
            raise ValueError("o mapa inicial precisa conectar origem e destino")
        required = _required_cells(route)
        rng = Random(seed)
        current = grid
        changes = []
        for spec in specs:
            candidates = spec.candidates(current, start, goal)
            target = spec.target(len(candidates))
            rng.shuffle(candidates)
            rows = list(current.rows)
            edits = []
            routes = (reference_routes(spec.generation, tuple(changes))
                      if reference_routes is not None and target and spec.action != "remove" else ())
            on_route, affected, active = _route_coverage(routes)
            priority = {point: on_route[point] for point in candidates if point in on_route}
            pending = set(candidates)
            fallback = iter(candidates)
            while pending and len(edits) < target:
                point = max(priority, key=lambda cell: len(priority[cell] & active), default=None)
                if point is None or not priority[point] & active:
                    point = next(cell for cell in fallback if cell in pending)
                priority.pop(point, None)
                pending.remove(point)
                block = [cell for cell in _block_cells(point, spec.block_size)
                         if cell == point or cell in pending]
                remaining = target - len(edits)
                if len(block) > remaining:
                    cx, cy = point
                    block.sort(key=lambda cell: (abs(cell[0] - cx) + abs(cell[1] - cy), cell[1], cell[0]))
                    block = block[:remaining]
                changes_in_block = []
                needs_check = False
                for cell in block:
                    x, y = cell
                    before = rows[y][x]
                    after = _replacement(before)
                    _apply_cell(rows, cell, after)
                    changes_in_block.append((cell, before, after))
                    if after in OBSTACLES and cell in required:
                        needs_check = True
                if needs_check:
                    route = astar(Grid(tuple(rows)), start, goal)
                    if route is None:
                        for cell, before, _ in changes_in_block:
                            _apply_cell(rows, cell, before)
                        continue
                    required = _required_cells(route)
                for cell, before, after in changes_in_block:
                    priority.pop(cell, None)
                    pending.discard(cell)
                    edits.append(CellEdit(cell, before, after))
                    if after in OBSTACLES:
                        active.difference_update(affected.get(cell, ()))
            updated = Grid(tuple(rows)) if edits else current
            changes.append(EnvironmentChange(spec, len(candidates), tuple(edits), current, updated))
            current = updated
        return cls(grid, start, goal, seed, tuple(changes))

    def save(self, path: Path) -> None:
        data = {
            "version": 1,
            "initial_sha256": _fingerprint(self.initial),
            "start": self.start,
            "goal": self.goal,
            "seed": self.seed,
            "changes": [
                {**asdict(event.spec), "edits": [asdict(edit) for edit in event.edits]}
                for event in self.changes
            ],
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path, grid: Grid, start: Point, goal: Point) -> "DynamicEnvironment":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("esperado plano ambiental JSON versão 1")
        if (data.get("initial_sha256") != _fingerprint(grid)
                or data.get("start") != list(start) or data.get("goal") != list(goal)):
            raise ValueError("plano ambiental incompatível com o mapa inicial ou seus extremos")
        seed, records = data.get("seed"), data.get("changes")
        if type(seed) is not int or seed < 0 or not isinstance(records, list):
            raise ValueError("seed ou lista de mudanças inválida no plano")
        specs = [ChangeSpec.from_mapping(record) for record in records]
        _check_generations(specs)
        if astar(grid, start, goal) is None:
            raise ValueError("o mapa inicial precisa conectar origem e destino")
        changes = []
        current = grid
        for spec, record in zip(specs, records):
            candidates = set(spec.candidates(current, start, goal))
            raw_edits = record.get("edits")
            if not isinstance(raw_edits, list) or len(raw_edits) > spec.target(len(candidates)):
                raise ValueError(f"edições inválidas na geração {spec.generation}")
            rows = list(current.rows)
            edits = []
            for edit in raw_edits:
                point = edit.get("point") if isinstance(edit, dict) else None
                if not isinstance(point, list) or len(point) != 2 or any(type(x) is not int for x in point):
                    raise ValueError(f"célula inválida na geração {spec.generation}")
                cell = point[0], point[1]
                if cell not in candidates:
                    raise ValueError(f"célula repetida ou não elegível na geração {spec.generation}: {cell}")
                candidates.remove(cell)
                before = rows[cell[1]][cell[0]]
                after = _replacement(before)
                if edit.get("before") != before or edit.get("after") != after:
                    raise ValueError(f"terreno incompatível na geração {spec.generation}: {cell}")
                _apply_cell(rows, cell, after)
                edits.append(CellEdit(cell, before, after))
            updated = Grid(tuple(rows)) if edits else current
            if astar(updated, start, goal) is None:
                raise ValueError(f"a mudança na geração {spec.generation} desconecta os extremos")
            changes.append(
                EnvironmentChange(spec, len(candidates) + len(edits), tuple(edits), current, updated)
            )
            current = updated
        return cls(grid, start, goal, seed, tuple(changes))
