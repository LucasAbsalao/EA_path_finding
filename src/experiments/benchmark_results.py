"""Métricas e artefatos tabulares das repetições do benchmark."""

import csv
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import median
from typing import Any

from src.algorithms.full_path_nsga2 import FullPathRun
from src.algorithms.run_metrics import ChangeMetrics, Generation, Solution, candidate_counts

from .astar_reference import AStarReference, FrontComparison, compare_front
from .metrics import HypervolumeScale
from .static import write_solutions

RUN_TABLES = ("summary.csv", "generations.csv", "changes.csv", "pareto_solutions.csv")


@dataclass(frozen=True, slots=True)
class RunID:
    run_id: str
    scenario_line: int
    algorithm: str
    seed: int
    schedule_sha256: str
    engine: str = field(default="full_path", init=False)

    @property
    def series(self) -> str:
        return f"{self.engine} / {self.algorithm}"


@dataclass(frozen=True, slots=True)
class GenerationPoint:
    stats: Generation
    hypervolume: float
    feasible_rate: float
    environment_revision: int
    generations_since_change: int | None
    reference: AStarReference
    comparison: FrontComparison
    new_candidates: int
    reevaluations: int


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
    output: Path, identity: RunID, elapsed: float, monitor: FullPathRun,
    changes: Sequence[ChangeMetrics], scale: HypervolumeScale, candidate_quota: int,
    references: Sequence[AStarReference],
) -> RunResult:
    fronts = monitor.front_history
    if fronts is None or len(fronts) != len(monitor.history):
        raise RuntimeError("faltam frentes registradas por geração")
    key = asdict(identity)
    real_changes = {change.generation for change in changes if change.changed_obstacles}
    quota = candidate_quota if identity.algorithm != "ccmo" else None
    counts = candidate_counts(monitor.history, changes, quota, identity.run_id)
    total_reevaluations = sum(reevaluated for _, reevaluated in counts)
    revision = 0
    last_change = None
    points = []
    for generation, front, (new_candidates, reevaluated) in zip(monitor.history, fronts, counts, strict=True):
        if generation.generation in real_changes:
            revision += 1
            last_change = generation.generation
        points.append(GenerationPoint(
            generation, scale.measure([solution.objectives for solution in front]),
            generation.feasible_population / generation.population, revision,
            generation.generation - last_change if last_change is not None else None,
            references[revision], compare_front(front, references[revision]),
            new_candidates, reevaluated,
        ))

    final = points[-1]
    summary = {
        **key, "generations": len(points), "population": final.stats.population,
        "evaluation_budget": None if quota is None else quota * len(points) + total_reevaluations,
        "evaluations": final.stats.evaluations, "new_candidate_budget": None if quota is None else quota * len(points),
        "auxiliary_evaluations": final.stats.auxiliary_evaluations,
        "total_evaluations": final.stats.evaluations + final.stats.auxiliary_evaluations,
        "new_candidates": sum(point.new_candidates for point in points),
        "reevaluations": total_reevaluations,
        "astar_calls": final.stats.astar_calls, "run_seconds": elapsed,
        "feasible_population": final.stats.feasible_population,
        "unique_population_routes": final.stats.unique_population_routes,
        "feasible_rate": final.feasible_rate, "pareto_routes": len(monitor.front),
        "hypervolume": final.hypervolume,
        **{f"f{i + 1}_min_final": min((s.objectives[i] for s in monitor.front), default=None)
           for i in range(2)},
        "repair_astar_calls": sum(change.repair_astar_calls for change in changes),
        "repair_seconds": sum(change.repair_seconds for change in changes),
        "environment_revision": final.environment_revision,
        "astar_hypervolume": final.reference.hypervolume,
        **{f"vs_astar_{name}": value for name, value in asdict(final.comparison).items()},
    }
    write_csv(output / "summary.csv", list(summary), [summary])
    if monitor.final_population:
        write_solutions(output / "population.csv", monitor.final_population)
    generations = [
        {**key, **asdict(point.stats), "hypervolume": point.hypervolume,
         "feasible_rate": point.feasible_rate, "environment_revision": point.environment_revision,
         "generations_since_change": point.generations_since_change,
         "new_candidates": point.new_candidates, "reevaluations": point.reevaluations,
         "astar_hypervolume": point.reference.hypervolume,
         **{f"vs_astar_{name}": value for name, value in asdict(point.comparison).items()}}
        for point in points
    ]
    write_csv(output / "generations.csv", list(generations[0]), generations)

    phases = ("before", "after_generation", "after_5_generations")
    comparison_columns = ("environment_revision", "astar_hypervolume",
                          *(f"vs_astar_{field.name}" for field in fields(FrontComparison)))
    change_columns = [
        *key, *(field.name for field in fields(ChangeMetrics)), *(f"hv_{phase}" for phase in phases),
        "new_candidates", "generated_offspring",
        *(f"{column}_{phase}" for phase in phases for column in comparison_columns),
    ]
    change_rows = []
    for event in changes:
        index = event.generation - 1
        after = points[index]
        later = points[index + 5] if index + 5 < len(points) else None
        if later is not None and later.environment_revision != after.environment_revision:
            later = None
        row = {
            **key, **asdict(event), "new_candidates": after.new_candidates,
            "generated_offspring": (event.offspring_budget if quota is None
                                    else after.new_candidates - event.replaced_individuals - event.reference_candidates),
        }
        for phase, point in zip(phases, (points[index - 1], after, later), strict=True):
            if point is not None:
                row.update({
                    f"hv_{phase}": point.hypervolume,
                    f"environment_revision_{phase}": point.environment_revision,
                    f"astar_hypervolume_{phase}": point.reference.hypervolume,
                    **{f"vs_astar_{name}_{phase}": value
                       for name, value in asdict(point.comparison).items()},
                })
        change_rows.append(row)
    write_csv(output / "changes.csv", change_columns, change_rows)

    columns = [*key, "generation", "environment_revision", "route_id", "f1_length",
               "f2_obstacle_proximity", "route"]

    def solution_rows() -> Iterable[dict[str, Any]]:
        for point, front in zip(points, fronts, strict=True):
            ordered = sorted(front, key=lambda solution: (solution.objectives, solution.route))
            for index, solution in enumerate(ordered, start=1):
                f1, f2 = solution.objectives
                yield {
                    **key, "generation": point.stats.generation,
                    "environment_revision": point.environment_revision, "route_id": index,
                    "f1_length": f1, "f2_obstacle_proximity": f2,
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
    results: Sequence[RunResult], scenarios: Sequence[int], algorithms: Sequence[str], *, paired: bool = False,
) -> None:
    def display_median(values: Iterable[float], digits: int) -> str:
        sample = list(values)
        return f"{median(sample):.{digits}f}" if sample else "—"

    groups = {
        (case, name): [run for run in results
                       if run.identity.scenario_line == case and run.identity.series == name]
        for case in scenarios for name in algorithms
    }
    lines = [
        "# Comparação experimental do NSGA-II", "",
        f"Foram concluídas **{len(results)} execuções** sobre `{map_name}`. "
        "Cada linha abaixo resume as seeds de uma combinação de cenário e algoritmo.",
    ]
    if source:
        lines.append(f" [Fonte do mapa e dos cenários]({source})".strip())
    lines += [
        "", "## Referência A*", "",
        "A mesma busca é compartilhada entre as sementes e estratégias de cada cenário. "
        "O tempo informado cobre a busca, e os nós expandidos contam os nós cujos vizinhos foram examinados.",
        "",
        "| Linha | Geração inicial da revisão | Comprimento | Proximidade | HV | Tempo (s) | "
        "Nós expandidos | Referência Moving AI | Confere |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for case in scenarios:
        run = groups[case, algorithms[0]][0]
        for point in run.generations:
            reference = point.reference
            if point.stats.generation != reference.generation:
                continue
            length, proximity = reference.objectives
            expected = reference.movingai_optimal_length
            match = "—" if reference.movingai_match is None else ("Sim" if reference.movingai_match else "Não")
            expected_text = "—" if expected is None else f"{expected:.5f}"
            lines.append(
                f"| {case} | {reference.generation} | {length:.5f} | {proximity:.5f} | "
                f"{reference.hypervolume:.6f} | {reference.search_seconds:.6f} | {reference.nodes_expanded} | "
                f"{expected_text} | {match} |"
            )
    lines += [
        "", "## Resultados finais", "",
        "Os valores da tabela são medianas. Os mínimos de f1 e f2 são obtidos "
        "separadamente em cada frente final. As chamadas ao A* contam buscas efetivas.",
        "",
        "| Linha do cenário | Motor / estratégia | HV | f1 mínimo | f2 mínimo | "
        "Rotas viáveis distintas na população | Candidatos novos | Reavaliações | Avaliações | A* | Tempo (s) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in scenarios:
        for name in algorithms:
            group = groups[case, name]
            finals = [run.generations[-1] for run in group]
            objectives = [
                display_median((min(s.objectives[i] for s in run.final_front)
                                for run in group if run.final_front), 5)
                for i in range(2)
            ]
            values = [
                str(case), name, display_median((g.hypervolume for g in finals), 6), *objectives,
                display_median((g.stats.unique_population_routes for g in finals), 1),
                display_median((sum(p.new_candidates for p in run.generations) for run in group), 0),
                display_median((sum(p.reevaluations for p in run.generations) for run in group), 0),
                display_median((g.stats.evaluations for g in finals), 0),
                display_median((g.stats.astar_calls for g in finals), 0),
                display_median((run.elapsed for run in group), 3),
            ]
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "", "## Comparação final com o A*", "",
        "As diferenças de comprimento são medidas em unidades da grade. "
        "Cada ganho percentual usa a rota que minimiza aquele objetivo e sua diferença de comprimento. "
        "As colunas numéricas resumem as seeds por mediana. A dominância é uma contagem de execuções.",
        "",
        "| Linha | Estratégia | Diferença do menor comprimento | Redução da proximidade (%) | "
        "Diferença de comprimento da mais afastada | Dominou A* |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    metrics = (
        ("length_delta", 5),
        ("best_clearance_reduction_pct", 2), ("best_clearance_length_delta", 5),
    )
    for (case, name), group in groups.items():
        comparisons = [run.generations[-1].comparison for run in group]
        values = [
            display_median((value for item in comparisons if (value := getattr(item, metric)) is not None), digits)
            for metric, digits in metrics
        ]
        dominated = sum(item.dominates for item in comparisons)
        lines.append("| " + " | ".join([str(case), name, *values, f"{dominated}/{len(group)}"]) + " |")
    if any(run.changes for run in results):
        write_recovery_report(lines, groups, display_median)
    lines += [
        "", "## Método e limites", "",
        f"- O hipervolume divide f1 e f2 por `{scale.upper}`, respectivamente, "
        f"e usa a referência normalizada `{scale.reference}` em toda a rodada. "
        "O hipervolume do A* usa apenas a sua rota de menor comprimento.",
        "- Os percentuais ficam vazios quando o objetivo de referência vale zero. "
        "O confronto usa as mesmas funções objetivo para todas as rotas.",
        "- As estratégias de uma população recebem a mesma cota de novos candidatos por geração. "
        "O CCMO avalia rotas em duas populações. A contagem de buscas A* inclui a "
        "amostragem, cruzamento e mutação, o que pode diferir mesmo sob o mesmo orçamento. "
        "As buscas de referência são medidas separadamente.",
        "- Os cenários e as seeds são pareados entre estratégias. As tabelas são descritivas. "
        "As repetições compartilham o mesmo mapa e os planos por cenário, e os tempos dependem da máquina.",
        "", "## Figuras", "",
        "- [Tempo por algoritmo](figures/runtime.png)",
        "- [Fronteira de Pareto de cada execução](pareto-index.md)",
    ]
    if paired:
        lines.append("- [Diferenças pareadas de hipervolume e tempo](figures/paired-hv-runtime.svg) · "
                     "[Dados pareados](paired_comparison.csv)")
    for case in scenarios:
        lines.append(
            f"- Linha {case} · [hipervolume](figures/line-{case}/hypervolume.png) · "
            f"[viabilidade](figures/line-{case}/feasible_rate.png) · "
            f"[objetivos](figures/line-{case}/objectives.png) · "
            f"[frentes de atingimento de 50%](figures/line-{case}/pareto.svg)"
        )
    lines += [
        "", "[Rotas e custos da referência A*](astar_reference.csv) · "
        "[Métricas por execução](summary.csv) · [Histórico por geração](generations.csv) · "
        "[Mudanças](changes.csv) · [Frentes observadas](pareto_solutions.csv) · [Metadados](metadata.json)", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    index = [
        "# Fronteiras de Pareto por execução", "",
        "| Linha do cenário | Estratégia | Semente | Gráfico |",
        "| ---: | --- | ---: | --- |",
    ]
    for run in results:
        identity = run.identity
        index.append(f"| {identity.scenario_line} | {identity.algorithm} | {identity.seed} | "
                     f"[Pareto final](runs/{identity.run_id}/pareto.svg) |")
    path.with_name("pareto-index.md").write_text("\n".join(index) + "\n", encoding="utf-8")


def write_recovery_report(
    lines: list[str], groups: dict[tuple[int, str], list[RunResult]],
    display_median: Callable[[Iterable[float], int], str],
) -> None:
    lines += [
        "", "## Mudanças e recuperação", "",
        "O hipervolume anterior usa o arquivo da geração anterior. O valor após a mudança "
        "usa o arquivo do mapa novo ao fim da geração da mudança. A coluna +5 fica vazia "
        "quando o acompanhamento termina ou há outra alteração antes desse ponto. "
        "As colunas de diferença medem o menor comprimento da frente menos o A* da revisão correspondente. "
        "O CSV de mudanças inclui as demais métricas relativas ao A* nos mesmos pontos.",
        "",
        "| Linha | Estratégia | Geração | Bloqueadas (%) | HV anterior | HV após | HV +5 | "
        "Dif. anterior | Dif. após | Dif. +5 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (case, name), group in groups.items():
        for event in group[0].changes:
            i = event.generation - 1
            rates = (100 * change.blocked_old_route_rate for run in group for change in run.changes
                     if change.generation == event.generation and change.blocked_old_route_rate is not None)
            before = [run.generations[i - 1] for run in group]
            after = [run.generations[i] for run in group]
            later = [run.generations[i + 5] for run in group if i + 5 < len(run.generations) and
                     run.generations[i + 5].environment_revision == run.generations[i].environment_revision]
            values = [str(case), name, str(event.generation), display_median(rates, 1)]
            values.extend(display_median((p.hypervolume for p in sample), 6) for sample in (before, after, later))
            values.extend(display_median((p.comparison.length_delta for p in sample
                                          if p.comparison.length_delta is not None), 5)
                          for sample in (before, after, later))
            lines.append("| " + " | ".join(values) + " |")
