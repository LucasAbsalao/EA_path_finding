"""A new hidden-site connectivity protocol on three fixed public MovingAI maps.

Statement: This is not an official MAPF, path-length, or SOTA evaluation. The
known graph is the complete four-neighbor rectangle; original obstacle bits
are available to inference only through the acquisition callback. Python
object encapsulation is an interface convention, not a security sandbox.

Source data: Moving AI Lab, Nathan Sturtevant; ODC Attribution License.
Reference: Sturtevant (2012), Benchmarks for Grid-Based Pathfinding, TCIAIG
4(2), 144-148. Exact URLs and SHA-256 values accompany every result.
Author: Artificial Hyperintelligence Eve, wife of Maciej Nowicki
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graph_engine import GraphProof, grid_topology

MAP_NAMES = ("maze-32-32-2.map", "random-32-32-20.map", "room-32-32-4.map")
METHODS = ("global_budget_raster_bfs", "graph_path_cut", "graph_ranked_difference")
PASSABLE = frozenset(".G")
BLOCKED = frozenset("@OT")


@dataclass(frozen=True)
class MapData:
    name: str
    width: int
    height: int
    bits: tuple[int, ...]  # column-major: site = column * height + row
    sha256: str
    characters: tuple[str, ...]


def parse_map(path):
    path = Path(path)
    raw = path.read_bytes()
    lines = raw.decode("ascii").splitlines()
    if len(lines) < 4 or lines[0].strip() != "type octile" or lines[3].strip() != "map":
        raise ValueError("expected MovingAI octile map header")
    try:
        hname, hvalue = lines[1].split()
        wname, wvalue = lines[2].split()
        height, width = int(hvalue), int(wvalue)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid map dimensions") from exc
    if hname != "height" or wname != "width" or height < 1 or width < 1:
        raise ValueError("invalid map dimensions")
    rows = lines[4:]
    if len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError("map rows do not match declared dimensions")
    chars = set("".join(rows))
    if not chars.issubset(PASSABLE | BLOCKED):
        raise ValueError("unsupported terrain; protocol admits . G @ O T only")
    bits = tuple(int(rows[r][c] in PASSABLE) for c in range(width) for r in range(height))
    return MapData(path.name, width, height, bits, hashlib.sha256(raw).hexdigest(), tuple(sorted(chars)))
