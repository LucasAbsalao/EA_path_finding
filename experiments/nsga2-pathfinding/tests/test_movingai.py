from pathlib import Path

import pytest

from src.environment.movingai import load_map, load_scenarios


def test_rectangular_map_preserves_xy_and_terrain(tmp_path: Path) -> None:
    source = tmp_path / "sample.map"
    source.write_bytes(b"type octile\r\nheight 2\r\nwidth 4\r\nmap\r\n.GST\r\n@OW.\r\n")

    grid = load_map(source)

    assert (grid.width, grid.height) == (4, 2)
    assert grid.rows == (".GST", "@OW.")
    assert grid.is_traversable((3, 1))
    assert not grid.is_traversable((3, 0))
    assert not grid.in_bounds((1, 3))
    assert not grid.in_bounds((-1, 0))


@pytest.mark.parametrize(
    ("header", "rows", "message"),
    [
        ("type other\nheight 1\nwidth 2\nmap\n", "..", "type octile"),
        ("type octile\nheight 1\nwidth 0\nmap\n", "", "positivas"),
        ("type octile\nheight 2\nwidth 2\nmap\n", "..", "altura esperada"),
        ("type octile\nheight 1\nwidth 2\nmap\n", "...", "largura esperada"),
        ("type octile\nheight 1\nwidth 2\nmap\n", ".?", "terreno desconhecido"),
    ],
)
def test_invalid_map(tmp_path: Path, header: str, rows: str, message: str) -> None:
    source = tmp_path / "invalid.map"
    source.write_text(header + rows, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_map(source)


@pytest.mark.parametrize("version", ["1", "1.0"])
def test_scenario_fields(tmp_path: Path, version: str) -> None:
    source = tmp_path / "sample.scen"
    source.write_text(
        f"version {version}\n\n3\tmaps/sample.map\t12\t4\t9\t2\t1\t3\t8.41421356\n",
        encoding="utf-8",
    )

    scenario, = load_scenarios(source)

    assert (scenario.width, scenario.height) == (12, 4)
    assert (scenario.start, scenario.goal) == ((9, 2), (1, 3))
    assert scenario.map_name == "maps/sample.map"
    assert scenario.bucket == 3
    assert scenario.line_number == 3
    assert scenario.optimal_length == pytest.approx(8.41421356)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("version 2\n", "version 1"),
        ("version 1\n", "sem cenários"),
        ("version 1\n0 demo.map 3 2 0 0 2 1\n", "9 campos"),
        ("version 1\n0 demo.map 3 2 0 0 1 2 2\n", "fora das dimensões"),
        ("version 1\n0 demo.map 3 2 0 0 2 1 nan\n", "finito"),
        ("version 1\n0 demo.map 3 2 0 0 2 1 -1\n", "não negativo"),
    ],
)
def test_invalid_scenario(tmp_path: Path, contents: str, message: str) -> None:
    source = tmp_path / "invalid.scen"
    source.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_scenarios(source)
