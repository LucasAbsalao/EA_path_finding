"""Comandos de demonstração, validação e otimização de rotas."""

import argparse
import sys
from pathlib import Path

from src.environment.movingai import load_map, load_scenarios
from src.experiments.validation import validate_scenarios
from src.pathfinding.astar import astar
from src.pathfinding.path import path_length, validate_path

DEMO_DIR = Path(__file__).resolve().parents[1] / "data" / "demo"


def run_demo(output: Path, show: bool) -> int:
    from src.visualization.plot import plot_route

    grid = load_map(DEMO_DIR / "demo.map")
    scenario = load_scenarios(DEMO_DIR / "demo.scen")[0]
    route = astar(grid, scenario.start, scenario.goal)
    if route is None or not validate_path(grid, route, scenario.start, scenario.goal):
        print("A demonstração não encontrou uma rota válida.", file=sys.stderr)
        return 1
    plot_route(grid, route, scenario.start, scenario.goal, output, show)
    print(f"A* de {scenario.start} até {scenario.goal}: "
          f"{len(route) - 1} movimentos, comprimento {path_length(route):.8f}.")
    print(f"Figura salva em {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Planejamento de rotas em mapas Moving AI")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="executa e renderiza o exemplo incluído")
    demo.add_argument("--output", type=Path, default=Path("results/demo.png"),
                      help="arquivo da figura (padrão: results/demo.png)")
    demo.add_argument("--show", action="store_true", help="também abre a janela do Matplotlib")
    validation = commands.add_parser("validate", help="compara o A* com o arquivo de cenários")
    validation.add_argument("--map", required=True, type=Path, dest="map_path")
    validation.add_argument("--scenario", required=True, type=Path, dest="scenario_path")
    static = commands.add_parser("static", help="executa o NSGA-II em um mapa estático")
    static.add_argument("--config", required=True, type=Path, help="configuração YAML")
    dynamic = commands.add_parser("dynamic", help="executa o NSGA-II com mudanças programadas")
    dynamic.add_argument("--config", required=True, type=Path, help="configuração YAML")
    compare = commands.add_parser("compare", help="compara as estratégias de resposta do NSGA-II")
    compare.add_argument("--config", required=True, type=Path, help="configuração YAML")
    experiment = commands.add_parser("experiment", help="executa um lote reproduzível de cenários e seeds")
    experiment.add_argument("--config", required=True, type=Path, help="configuração YAML")
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            return run_demo(args.output, args.show)
        if args.command == "static":
            from src.experiments.static import run_static

            return run_static(args.config)
        if args.command == "dynamic":
            from src.experiments.dynamic import run_dynamic

            return run_dynamic(args.config)
        if args.command == "compare":
            from src.experiments.compare import run_compare

            return run_compare(args.config)
        if args.command == "experiment":
            from src.experiments.benchmark import run_benchmark

            return run_benchmark(args.config)
        return validate_scenarios(args.map_path, args.scenario_path)
    except (OSError, ValueError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
