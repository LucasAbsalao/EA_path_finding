"""A* com distância octile e fila de prioridade."""

from heapq import heappop, heappush
from math import inf

from src.environment.grid import Grid, Point

from .path import DIAGONAL_COST, step_length


def octile_distance(origin: Point, destination: Point) -> float:
    dx = abs(destination[0] - origin[0])
    dy = abs(destination[1] - origin[1])
    return abs(dx - dy) + min(dx, dy) * DIAGONAL_COST


def astar(grid: Grid, start: Point, goal: Point) -> list[Point] | None:
    """Retorna a rota ótima, ou None quando os extremos válidos estão desconectados."""
    if not grid.is_traversable(start):
        raise ValueError(f"origem bloqueada ou fora do mapa: {start}")
    if not grid.is_traversable(goal):
        raise ValueError(f"destino bloqueado ou fora do mapa: {goal}")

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

        for neighbor in grid.neighbors(current):
            candidate = cost + step_length(current, neighbor)
            if candidate < best_cost.get(neighbor, inf):
                best_cost[neighbor] = candidate
                parent[neighbor] = current
                priority = candidate + octile_distance(neighbor, goal)
                heappush(frontier, (priority, candidate, neighbor))
    return None
