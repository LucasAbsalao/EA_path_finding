"""Comparação de rotas A* com os comprimentos fornecidos pelos cenários."""

from math import isclose
from pathlib import Path, PureWindowsPath

from src.environment.movingai import load_map, load_scenarios
from src.pathfinding.astar import astar
from src.pathfinding.path import path_length, validate_path

# A documentação mostra referências arredondadas a cinco casas decimais.
REFERENCE_ABS_TOLERANCE = 5.000001e-6


def validate_scenarios(map_path: Path, scenario_path: Path) -> int:
    grid = load_map(map_path)
    scenarios = load_scenarios(scenario_path)
    scaled_grids = {(grid.width, grid.height): grid}
    matched = failed = skipped = 0

    for scenario in scenarios:
        label = f"Linha {scenario.line_number}"
        if PureWindowsPath(scenario.map_name).name.casefold() != map_path.name.casefold():
            print(f"{label} IGNORADO (outro mapa: {scenario.map_name})")
            skipped += 1
            continue

        size = scenario.width, scenario.height
        if size not in scaled_grids:
            scaled_grids[size] = grid.scaled(*size)
        scenario_grid = scaled_grids[size]
        try:
            route = astar(scenario_grid, scenario.start, scenario.goal)
        except ValueError as error:
            print(f"{label} FALHA ({error})")
            failed += 1
            continue
        if route is None or not validate_path(scenario_grid, route, scenario.start, scenario.goal):
            print(f"{label} FALHA (sem rota válida)")
            failed += 1
            continue

        length = path_length(route)
        matches = isclose(length, scenario.optimal_length, rel_tol=0.0,
                          abs_tol=REFERENCE_ABS_TOLERANCE)
        status = "OK" if matches else "DIVERGENTE"
        print(f"{label} {status}  A*={length:.8f}  referência={scenario.optimal_length:.8f}")
        matched += int(matches)
        failed += int(not matches)

    print(f"{matched} compatível(is), {failed} falha(s), {skipped} ignorado(s).")
    return 0 if matched > 0 and failed == 0 else 1
