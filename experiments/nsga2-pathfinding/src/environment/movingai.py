"""Leitores dos formatos públicos Moving AI."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .grid import Grid, Point


@dataclass(frozen=True, slots=True)
class Scenario:
    bucket: int
    map_name: str
    width: int
    height: int
    start: Point
    goal: Point
    optimal_length: float
    line_number: int


def load_map(path: str | Path) -> Grid:
    source = Path(path)
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 4:
        raise ValueError(f"{source}: cabeçalho .map incompleto")

    map_type, height_field, width_field, marker = [line.split() for line in lines[:4]]
    if map_type != ["type", "octile"] or marker != ["map"]:
        raise ValueError(f"{source}: esperado cabeçalho type octile e marcador map")
    if (len(height_field) != 2 or height_field[0] != "height"
            or len(width_field) != 2 or width_field[0] != "width"):
        raise ValueError(f"{source}: esperado height seguido de width no cabeçalho")
    try:
        width, height = int(width_field[1]), int(height_field[1])
    except ValueError as error:
        raise ValueError(f"{source}: largura e altura devem ser inteiros") from error
    if width <= 0 or height <= 0:
        raise ValueError(f"{source}: largura e altura devem ser positivas")

    rows = tuple(lines[4:])
    if len(rows) != height:
        raise ValueError(f"{source}: altura esperada {height}, recebida {len(rows)}")
    for number, row in enumerate(rows, start=5):
        if len(row) != width:
            raise ValueError(f"{source}:{number}: largura esperada {width}, recebida {len(row)}")
    try:
        return Grid(rows)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


def load_scenarios(path: str | Path) -> list[Scenario]:
    source = Path(path)
    scenarios: list[Scenario] = []
    with source.open(encoding="utf-8-sig") as file:
        if file.readline().split() not in (["version", "1"], ["version", "1.0"]):
            raise ValueError(f"{source}:1: esperado version 1 ou version 1.0")
        for number, line in enumerate(file, start=2):
            fields = line.split()
            if not fields:
                continue
            location = f"{source}:{number}"
            if len(fields) != 9:
                raise ValueError(f"{location}: esperados 9 campos de cenário")
            bucket_field, name, width_field, height_field, sx, sy, gx, gy, length = fields
            try:
                bucket = int(bucket_field)
                width, height = int(width_field), int(height_field)
                start, goal = (int(sx), int(sy)), (int(gx), int(gy))
                optimal_length = float(length)
            except ValueError as error:
                raise ValueError(f"{location}: campo numérico inválido") from error
            if bucket < 0 or width <= 0 or height <= 0:
                raise ValueError(f"{location}: bucket negativo ou dimensões inválidas")
            if not all(0 <= x < width and 0 <= y < height for x, y in (start, goal)):
                raise ValueError(f"{location}: origem ou destino fora das dimensões declaradas")
            if not isfinite(optimal_length) or optimal_length < 0:
                raise ValueError(f"{location}: comprimento de referência deve ser finito e não negativo")
            scenarios.append(Scenario(bucket, name, width, height, start, goal, optimal_length, number))

    if not scenarios:
        raise ValueError(f"{source}: arquivo sem cenários")
    return scenarios
