"""Grade retangular e regras de conectividade octile."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeAlias

Point: TypeAlias = tuple[int, int]
GROUND = frozenset(".GS")
WATER = frozenset("W")
OBSTACLES = frozenset("@OT")
TERRAIN = GROUND | WATER | OBSTACLES
OFFSETS: tuple[Point, ...] = (
    (1, 0), (0, 1), (-1, 0), (0, -1),
    (1, 1), (-1, 1), (-1, -1), (1, -1),
)


@dataclass(frozen=True, slots=True)
class Grid:
    rows: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.rows or not self.rows[0]:
            raise ValueError("a grade deve ter largura e altura positivas")
        for y, row in enumerate(self.rows):
            if len(row) != self.width:
                raise ValueError(f"linha da grade {y + 1}: largura esperada {self.width}")
            for x, symbol in enumerate(row):
                if symbol not in TERRAIN:
                    raise ValueError(f"terreno desconhecido {symbol!r} em ({x}, {y})")

    @property
    def width(self) -> int:
        return len(self.rows[0])

    @property
    def height(self) -> int:
        return len(self.rows)

    def in_bounds(self, point: Point) -> bool:
        x, y = point
        return 0 <= x < self.width and 0 <= y < self.height

    def is_traversable(self, point: Point) -> bool:
        x, y = point
        return self.in_bounds(point) and self.rows[y][x] not in OBSTACLES

    def can_step(self, origin: Point, destination: Point) -> bool:
        x, y = origin
        nx, ny = destination
        dx, dy = abs(nx - x), abs(ny - y)
        if max(dx, dy) != 1 or not self.is_traversable(origin):
            return False

        compatible = WATER if self.rows[y][x] in WATER else GROUND
        required = (destination, (nx, y), (x, ny)) if dx and dy else (destination,)
        for px, py in required:
            if not self.in_bounds((px, py)) or self.rows[py][px] not in compatible:
                return False
        return True

    def neighbors(self, origin: Point) -> Iterator[Point]:
        x, y = origin
        for dx, dy in OFFSETS:
            destination = (x + dx, y + dy)
            if self.can_step(origin, destination):
                yield destination

    def scaled(self, width: int, height: int) -> "Grid":
        """Redimensiona por cópia de células, com o mapeamento do HOG2."""
        if width <= 0 or height <= 0:
            raise ValueError("a escala deve ter largura e altura positivas")
        if (width, height) == (self.width, self.height):
            return self
        columns = [x * self.width // width for x in range(width)]
        scaled_rows = []
        for y in range(height):
            row = self.rows[y * self.height // height]
            scaled_rows.append("".join(row[x] for x in columns))
        return Grid(tuple(scaled_rows))
