"""Métricas e artefatos tabulares das repetições do benchmark."""

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import median
from typing import Any

from src.algorithms.dynamic_nsga2 import ChangeMetrics
from src.algorithms.static_nsga2 import Generation, RunMonitor, Solution

from .metrics import HypervolumeScale

RUN_TABLES = ("summary.csv", "generations.csv", "changes.csv", "pareto_solutions.csv")


@dataclass(frozen=True, slots=True)
class RunID:
    run_id: str
    scenario_line: int
    algorithm: str
    seed: int
    schedule_sha256: str


@dataclass(frozen=True, slots=True)
class GenerationPoint:
    stats: Generation
    hypervolume: float
    feasible_rate: float
    environment_revision: int
    generations_since_change: int | None


@dataclass(frozen=True, slots=True)
class RunResult:
    identity: RunID
    elapsed: float
    generations: tuple[GenerationPoint, ...]
    changes: tuple[ChangeMetrics, ...]
    final_front: tuple[Solution, ...]


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_run_tables(
    output: Path, identity: RunID, elapsed: float, monitor: RunMonitor,
    changes: Sequence[ChangeMetrics], scale: HypervolumeScale, budget: int,
) -> RunResult:
    fronts = monitor.front_history
    if fronts is None or len(fronts) != len(monitor.history):
        raise RuntimeError("faltam frentes registradas por geração")
    key = asdict(identity)
    real_changes = {change.generation for change in changes if change.changed_obstacles}
    revision = 0
    last_change = None
    points = []
    for generation, front in zip(monitor.history, fronts, strict=True):
        if generation.generation in real_changes:
            revision += 1
            last_change = generation.generation
        points.append(GenerationPoint(
            generation, scale.measure([solution.objectives for solution in front]),
            generation.feasible_population / generation.population, revision,
            generation.generation - last_change if last_change is not None else None,
        ))

    final = points[-1]
    summary = {
        **key, "generations": len(points), "population": final.stats.population,
        "evaluation_budget": budget, "evaluations": final.stats.evaluations,
        "astar_calls": final.stats.astar_calls, "run_seconds": elapsed,
        "feasible_population": final.stats.feasible_population,
        "unique_population_routes": final.stats.unique_population_routes,
        "feasible_rate": final.feasible_rate, "pareto_routes": len(monitor.front),
        "hypervolume": final.hypervolume,
        **{f"f{i + 1}_min_final": min((s.objectives[i] for s in monitor.front), default=None)
           for i in range(3)},
        "repair_astar_calls": sum(change.repair_astar_calls for change in changes),
        "repair_seconds": sum(change.repair_seconds for change in changes),
    }
    write_csv(output / "summary.csv", list(summary), [summary])
    generations = [
        {**key, **asdict(point.stats), "hypervolume": point.hypervolume,
         "feasible_rate": point.feasible_rate, "environment_revision": point.environment_revision,
         "generations_since_change": point.generations_since_change}
        for point in points
    ]
    write_csv(output / "generations.csv", list(generations[0]), generations)

    change_columns = [*key, *(field.name for field in fields(ChangeMetrics)),
                      "hv_before", "hv_after_generation", "hv_after_5_generations"]
    change_rows = []
    for event in changes:
        index = event.generation - 1
        after = points[index]
        later = points[index + 5] if index + 5 < len(points) else None
        change_rows.append({
            **key, **asdict(event), "hv_before": points[index - 1].hypervolume,
            "hv_after_generation": after.hypervolume,
            "hv_after_5_generations": later.hypervolume
            if later is not None and later.environment_revision == after.environment_revision else None,
        })
    write_csv(output / "changes.csv", change_columns, change_rows)

    columns = [*key, "generation", "environment_revision", "route_id", "f1_length",
               "f2_obstacle_proximity", "f3_turns", "waypoints", "route"]

    def solution_rows() -> Iterable[dict[str, Any]]:
        for point, front in zip(points, fronts, strict=True):
            ordered = sorted(front, key=lambda solution: (solution.objectives, solution.route))
            for index, solution in enumerate(ordered, start=1):
                x = solution.chromosome
                f1, f2, f3 = solution.objectives
                yield {
                    **key, "generation": point.stats.generation,
                    "environment_revision": point.environment_revision, "route_id": index,
                    "f1_length": f1, "f2_obstacle_proximity": f2, "f3_turns": f3,
                    "waypoints": json.dumps(list(zip(x[::2], x[1::2])), separators=(",", ":")),
                    "route": json.dumps(solution.route, separators=(",", ":")),
                }

    write_csv(output / "pareto_solutions.csv", columns, solution_rows())
    return RunResult(identity, elapsed, tuple(points), tuple(changes), tuple(monitor.front))


def combine_tables(output: Path, run_dirs: Sequence[Path]) -> None:
    for name in RUN_TABLES:
        with (output / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            header = None
            for folder in run_dirs:
                with (folder / name).open(encoding="utf-8", newline="") as source:
                    rows = csv.reader(source)
                    columns = next(rows)
                    if header is None:
                        header = columns
                        writer.writerow(header)
                    elif columns != header:
                        raise RuntimeError(f"cabeçalhos incompatíveis em {name}")
                    writer.writerows(rows)


def write_report(
    path: Path, map_name: str, source: str | None, scale: HypervolumeScale,
    results: Sequence[RunResult], scenarios: Sequence[int], algorithms: Sequence[str],
) -> None:
    def display_median(values: Iterable[float], digits: int) -> str:
        sample = list(values)
        return f"{median(sample):.{digits}f}" if sample else "—"

    lines = [
        "# Comparação experimental do NSGA-II", "",
        f"Foram concluídas **{len(results)} execuções** sobre `{map_name}`. "
        "Cada linha abaixo resume as seeds de uma combinação de cenário e algoritmo.",
    ]
    if source:
        lines.append(f" [Fonte do mapa e dos cenários]({source})".strip())
    lines += [
        "", "## Resultados finais", "",
        "Os valores da tabela são medianas. Os mínimos de f1, f2 e f3 são obtidos "
        "separadamente em cada frente final. As chamadas ao A* contam buscas efetivas.",
        "",
        "| Linha do cenário | Estratégia | HV | f1 mínimo | f2 mínimo | f3 mínimo | "
        "Rotas viáveis distintas na população | Avaliações | A* | Tempo (s) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in scenarios:
        for name in algorithms:
            group = [run for run in results
                     if run.identity.scenario_line == case and run.identity.algorithm == name]
            finals = [run.generations[-1] for run in group]
            objectives = [
                display_median((min(s.objectives[i] for s in run.final_front)
                                for run in group if run.final_front), 5)
                for i in range(3)
            ]
            values = [
                str(case), name, display_median((g.hypervolume for g in finals), 6), *objectives,
                display_median((g.stats.unique_population_routes for g in finals), 1),
                display_median((g.stats.evaluations for g in finals), 0),
                display_median((g.stats.astar_calls for g in finals), 0),
                display_median((run.elapsed for run in group), 3),
            ]
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "", "## Mudanças e recuperação", "",
        "O hipervolume anterior usa o arquivo da geração anterior. O valor após a mudança "
        "usa o arquivo do mapa novo ao fim da geração da mudança. A coluna +5 fica vazia "
        "quando o acompanhamento termina ou há outra alteração antes desse ponto.",
        "",
        "| Linha | Estratégia | Geração | Bloqueadas (%) | HV anterior | HV após | HV +5 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in scenarios:
        for name in algorithms:
            group = [run for run in results
                     if run.identity.scenario_line == case and run.identity.algorithm == name]
            for event in group[0].changes:
                i = event.generation - 1
                rates = (100 * change.blocked_old_route_rate for run in group for change in run.changes
                         if change.generation == event.generation and change.blocked_old_route_rate is not None)
                later = (run.generations[i + 5].hypervolume for run in group
                         if i + 5 < len(run.generations) and
                         run.generations[i + 5].environment_revision == run.generations[i].environment_revision)
                values = [str(case), name, str(event.generation), display_median(rates, 1),
                          display_median((run.generations[i - 1].hypervolume for run in group), 6),
                          display_median((run.generations[i].hypervolume for run in group), 6),
                          display_median(later, 6)]
                lines.append("| " + " | ".join(values) + " |")
    lines += [
        "", "## Método e limites", "",
        f"- O hipervolume divide f1, f2 e f3 por `{scale.upper}`, respectivamente, "
        f"e usa a referência normalizada `{scale.reference}` em toda a rodada. "
        "As frentes são aproximações obtidas pelas execuções.",
        "- O orçamento conta avaliações de objetivos. A contagem de buscas A* inclui a "
        "decodificação durante amostragem e acasalamento, o que pode diferir mesmo sob o mesmo orçamento.",
        "- Os cenários e as seeds são pareados entre algoritmos. As tabelas são descritivas. "
        "As repetições compartilham o mesmo mapa e os planos por cenário, e os tempos dependem da máquina.",
        "- A mudança de ambiente redefine as rotas disponíveis. Saltos na série de hipervolume "
        "podem refletir a alteração do problema e a expiração do arquivo, além da resposta do algoritmo.",
        "", "## Figuras", "",
        "- [Tempo por algoritmo](figures/runtime.png)",
    ]
    for case in scenarios:
        lines.append(
            f"- Linha {case} · [hipervolume](figures/line-{case}/hypervolume.png) · "
            f"[viabilidade](figures/line-{case}/feasible_rate.png) · [frentes](figures/line-{case}/pareto.png)"
        )
    lines += [
        "", "[Métricas por execução](summary.csv) · [Histórico por geração](generations.csv) · "
        "[Mudanças](changes.csv) · [Frentes observadas](pareto_solutions.csv) · [Metadados](metadata.json)", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
