"""A* com distância octile e fila de prioridade."""

from collections.abc import Callable
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf

from src.environment.grid import Grid, Point

from .path import DIAGONAL_COST, step_length


def octile_distance(origin: Point, destination: Point) -> float:
    dx = abs(destination[0] - origin[0])
    dy = abs(destination[1] - origin[1])
    return abs(dx - dy) + min(dx, dy) * DIAGONAL_COST


@dataclass(slots=True)
class SearchStats:
    nodes_expanded: int = 0


def astar(
    grid: Grid, start: Point, goal: Point, *, stats: SearchStats | None = None,
    extra_cost: Callable[[Point], float] | None = None,
) -> list[Point] | None:
    """Busca uma rota com custos octile e uma penalidade opcional não negativa por passo."""
    if not grid.is_traversable(start):
        raise ValueError(f"origem bloqueada ou fora do mapa: {start}")
    if not grid.is_traversable(goal):
        raise ValueError(f"destino bloqueado ou fora do mapa: {goal}")

    if stats is not None:
        stats.nodes_expanded = 0
    frontier = [(octile_distance(start, goal), 0.0, start)]
    best_cost = {start: 0.0}
    parent: dict[Point, Point] = {}
    while frontier:
        _, cost, current = heappop(frontier)
        if cost != best_cost[current]:
            continue
        if current == goal:
            path = [goal]
            while current != start:
                current = parent[current]
                path.append(current)
            path.reverse()
            return path

        if stats is not None:
            stats.nodes_expanded += 1
        for neighbor in grid.neighbors(current):
            candidate = cost + step_length(current, neighbor)
            if extra_cost is not None:
                candidate += extra_cost(neighbor)
            if candidate < best_cost.get(neighbor, inf):
                best_cost[neighbor] = candidate
                parent[neighbor] = current
                priority = candidate + octile_distance(neighbor, goal)
                heappush(frontier, (priority, candidate, neighbor))
    return None
