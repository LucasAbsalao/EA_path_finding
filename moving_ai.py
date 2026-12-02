from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import overload

from frozendict import frozendict


PASSABLE = frozenset(".GS")  # Passable terrain, including swamp
UNPASSABLE = frozenset("@OTW")  # Out of bounds, trees, and water

info_ascii = frozendict({
    ".": "passable terrain",
    "G": "passable terrain",
    "@": "out of bounds",
    "O": "out of bounds",
    "T": "trees (unpassable)",
    "S": "swamp (passable from regular terrain)",
    "W": "water (traversable, but not passable from terrain)",
})


@dataclass(frozen=True, slots=True)
class Coord2D:
    """2D grid coordinate where x is column (0 <= x < width) and y is row (0 <= y < height)."""

    x: int
    y: int


@dataclass(frozen=True)
class MapData:
    """Parsed Moving AI octile grid map.

    `bits` is stored in row-major order: `index = y * width + x`, where `1` is
    passable and `0` is unpassable. Prefer `in_bounds`, `is_passable`, and
    `terrain_at` over manual indexing.
    """

    name: str
    width: int
    height: int
    bits: tuple[int, ...]
    rows: tuple[str, ...]
    sha256: str
    characters: tuple[str, ...]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_passable(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        return self.bits[y * self.width + x] == 1

    def terrain_at(self, x: int, y: int) -> str:
        if not self.in_bounds(x, y):
            raise IndexError(f"coordinate ({x}, {y}) out of bounds for {self.width}x{self.height} map")
        return self.rows[y][x]

    def passable_count(self) -> int:
        return sum(self.bits)

    def obstacle_count(self) -> int:
        return len(self.bits) - self.passable_count()


@dataclass(frozen=True, slots=True)
class DataPoint:
    """Single pathfinding task (experiment) from a Moving AI `.scen` file."""

    start: Coord2D
    goal: Coord2D
    bucket: int
    dist: float
    map_name: str
    map_width: int = 0
    map_height: int = 0
    map_path: Path | None = None


def parse_map(path: Path | str) -> MapData:
    """Parse a Moving AI `.map` file into a `MapData` instance."""
    map_path = Path(path)
    raw = map_path.read_bytes()
    lines = raw.decode("ascii").splitlines()

    if len(lines) < 4 or lines[0].strip() != "type octile" or lines[3].strip() != "map":
        raise ValueError(f"expected Moving AI octile map header in {map_path}")

    try:
        hname, hvalue = lines[1].split()
        wname, wvalue = lines[2].split()
        height, width = int(hvalue), int(wvalue)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid map dimensions in {map_path}") from exc

    if hname != "height" or wname != "width" or height < 1 or width < 1:
        raise ValueError(f"invalid map dimensions in {map_path}")

    rows = tuple(lines[4:])
    if len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError(f"map rows do not match declared {width}x{height} dimensions in {map_path}")

    chars = set("".join(rows))
    supported = PASSABLE | UNPASSABLE
    unsupported = chars - supported
    if unsupported:
        raise ValueError(
            f"unsupported terrain character(s) {sorted(unsupported)} in {map_path}; "
            f"supported: {sorted(supported)}"
        )

    bits = tuple(1 if ch in PASSABLE else 0 for row in rows for ch in row)
    return MapData(
        name=map_path.name,
        width=width,
        height=height,
        bits=bits,
        rows=rows,
        sha256=hashlib.sha256(raw).hexdigest(),
        characters=tuple(sorted(chars)),
    )


class ScenarioLoader:
    """Loader for Moving AI `.scen` scenario files (supports version 0.0 and 1.0)."""

    def __init__(self, path: Path | str, maps_dir: Path | str | None = None) -> None:
        self.path = Path(path).resolve()
        self.maps_dir = Path(maps_dir).resolve() if maps_dir is not None else None

        raw = self.path.read_bytes()
        lines = [line.strip() for line in raw.decode("ascii").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"scenario file is empty: {self.path}")

        first_tokens = lines[0].split()
        if first_tokens[0] == "version":
            if len(first_tokens) != 2:
                raise ValueError(f"malformed version header in {self.path}: {lines[0]!r}")
            try:
                self.version = float(first_tokens[1])
            except ValueError as exc:
                raise ValueError(f"invalid version number in {self.path}: {lines[0]!r}") from exc
            data_lines = lines[1:]
        else:
            # Mirrors `sfile.seekg(0, std::ios::beg)` in base_scen_loader.cpp
            self.version = 0.0
            data_lines = lines

        if self.version not in (0.0, 1.0):
            raise ValueError(f"unsupported scenario version {self.version} in {self.path}")

        self.experiments: list[DataPoint] = []
        for line_idx, line in enumerate(data_lines, start=2 if self.version != 0.0 else 1):
            tokens = line.split()
            if self.version == 0.0:
                if len(tokens) != 7:
                    raise ValueError(
                        f"expected 7 fields for v0.0 scenario at line {line_idx} of {self.path}, "
                        f"got {len(tokens)}"
                    )
                try:
                    bucket = int(tokens[0])
                    map_name = tokens[1]
                    xs, ys, xg, yg = int(tokens[2]), int(tokens[3]), int(tokens[4]), int(tokens[5])
                    dist = float(tokens[6])
                except ValueError as exc:
                    raise ValueError(
                        f"malformed v0.0 experiment at line {line_idx} of {self.path}: {line!r}"
                    ) from exc
                size_x, size_y = 0, 0
            else:
                if len(tokens) != 9:
                    raise ValueError(
                        f"expected 9 fields for v1.0 scenario at line {line_idx} of {self.path}, "
                        f"got {len(tokens)}"
                    )
                try:
                    bucket = int(tokens[0])
                    map_name = tokens[1]
                    size_x, size_y = int(tokens[2]), int(tokens[3])
                    xs, ys, xg, yg = int(tokens[4]), int(tokens[5]), int(tokens[6]), int(tokens[7])
                    dist = float(tokens[8])
                except ValueError as exc:
                    raise ValueError(
                        f"malformed v1.0 experiment at line {line_idx} of {self.path}: {line!r}"
                    ) from exc

            resolved_map_path = self._resolve_map_path(map_name)
            self.experiments.append(
                DataPoint(
                    start=Coord2D(xs, ys),
                    goal=Coord2D(xg, yg),
                    bucket=bucket,
                    dist=dist,
                    map_name=map_name,
                    map_width=size_x,
                    map_height=size_y,
                    map_path=resolved_map_path,
                )
            )

    def _resolve_map_path(self, map_name: str) -> Path | None:
        if self.maps_dir is not None:
            return (self.maps_dir / map_name).resolve()
        candidate = self.path.parent / map_name
        if candidate.exists():
            return candidate.resolve()
        return None

    def add_experiment(self, experiment: DataPoint) -> None:
        self.experiments.append(experiment)

    def save(self, path: Path | str) -> None:
        """Save experiments in Moving AI version 1.0 tab-separated format."""
        out_path = Path(path)
        lines = ["version 1"]
        for exp in self.experiments:
            lines.append(
                f"{exp.bucket}\t{exp.map_name}\t{exp.map_width}\t{exp.map_height}\t"
                f"{exp.start.x}\t{exp.start.y}\t{exp.goal.x}\t{exp.goal.y}\t{exp.dist:.8f}"
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="ascii")

    def get_bucket(self, bucket: int) -> list[DataPoint]:
        return [exp for exp in self.experiments if exp.bucket == bucket]

    def buckets(self) -> list[int]:
        return sorted({exp.bucket for exp in self.experiments})

    def __len__(self) -> int:
        return len(self.experiments)

    @overload
    def __getitem__(self, index: int) -> DataPoint: ...

    @overload
    def __getitem__(self, index: slice) -> list[DataPoint]: ...

    def __getitem__(self, index: int | slice) -> DataPoint | list[DataPoint]:
        return self.experiments[index]

    def __iter__(self) -> Iterator[DataPoint]:
        return iter(self.experiments)


@dataclass(frozen=True)
class MapScenarioPair:
    """Paired Moving AI map and scenario loader."""

    map_data: MapData
    scenario: ScenarioLoader

    def validate(self) -> None:
        """Validate that all scenario tasks match this map's name, dimensions, and passability."""
        for idx, exp in enumerate(self.scenario):
            if exp.map_name != self.map_data.name:
                raise ValueError(
                    f"experiment {idx} references map {exp.map_name!r}, "
                    f"expected {self.map_data.name!r}"
                )
            if exp.map_width and exp.map_width != self.map_data.width:
                raise ValueError(
                    f"experiment {idx} map_width {exp.map_width} != {self.map_data.width}"
                )
            if exp.map_height and exp.map_height != self.map_data.height:
                raise ValueError(
                    f"experiment {idx} map_height {exp.map_height} != {self.map_data.height}"
                )
            if not self.map_data.is_passable(exp.start.x, exp.start.y):
                raise ValueError(
                    f"experiment {idx} start {exp.start} is out of bounds or unpassable "
                    f"on {self.map_data.name}"
                )
            if not self.map_data.is_passable(exp.goal.x, exp.goal.y):
                raise ValueError(
                    f"experiment {idx} goal {exp.goal} is out of bounds or unpassable "
                    f"on {self.map_data.name}"
                )


def load_pair(
    map_path: Path | str,
    scen_path: Path | str,
    validate: bool = True,
) -> MapScenarioPair:
    """Load a `.map` and `.map.scen` pair and optionally validate consistency."""
    resolved_map = Path(map_path).resolve()
    map_data = parse_map(resolved_map)
    scenario = ScenarioLoader(scen_path, maps_dir=resolved_map.parent)
    pair = MapScenarioPair(map_data=map_data, scenario=scenario)
    if validate:
        pair.validate()
    return pair


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Moving AI .map and .map.scen files."
    )
    parser.add_argument("--map", dest="map_path", type=Path, help="Path to a .map file")
    parser.add_argument("--scen", dest="scen_path", type=Path, help="Path to a .map.scen file")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip pair validation when both --map and --scen are provided",
    )
    args = parser.parse_args()

    if args.map_path is None and args.scen_path is None:
        parser.error("provide at least one of --map or --scen")

    if args.map_path is not None and args.scen_path is not None:
        pair = load_pair(args.map_path, args.scen_path, validate=not args.no_validate)
        m = pair.map_data
        s = pair.scenario
        passable_pct = 100.0 * m.passable_count() / len(m.bits)
        buckets = s.buckets()
        print(f"Map: {m.name} ({m.width}x{m.height})")
        print(f"  Passable: {m.passable_count()}/{len(m.bits)} ({passable_pct:.2f}%)")
        print(f"  Characters: {''.join(m.characters)}")
        print(f"  SHA-256: {m.sha256}")
        print(f"Scenario: {s.path.name} (version {s.version})")
        print(f"  Tasks: {len(s)}")
        if buckets:
            print(f"  Buckets: {buckets[0]}..{buckets[-1]} ({len(buckets)} unique)")
        print(f"  Validation: {'skipped' if args.no_validate else 'passed'}")
    elif args.map_path is not None:
        m = parse_map(args.map_path)
        passable_pct = 100.0 * m.passable_count() / len(m.bits)
        print(f"Map: {m.name} ({m.width}x{m.height})")
        print(f"  Passable: {m.passable_count()}/{len(m.bits)} ({passable_pct:.2f}%)")
        print(f"  Characters: {''.join(m.characters)}")
        print(f"  SHA-256: {m.sha256}")
    else:
        s = ScenarioLoader(args.scen_path)
        buckets = s.buckets()
        print(f"Scenario: {s.path.name} (version {s.version})")
        print(f"  Tasks: {len(s)}")
        if buckets:
            print(f"  Buckets: {buckets[0]}..{buckets[-1]} ({len(buckets)} unique)")


if __name__ == "__main__":
    main()
