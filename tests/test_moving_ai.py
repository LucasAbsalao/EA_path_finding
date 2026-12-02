from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from moving_ai import (
    Coord2D,
    DataPoint,
    MapData,
    MapScenarioPair,
    PASSABLE,
    ScenarioLoader,
    UNPASSABLE,
    load_pair,
    parse_map,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STREET_MAP_DIR = REPO_ROOT / "data" / "street-map"
STREET_SCEN_DIR = REPO_ROOT / "data" / "street-scen"


class TestParseMap(unittest.TestCase):
    def test_parse_real_berlin_map(self) -> None:
        map_data = parse_map(STREET_MAP_DIR / "Berlin_0_256.map")
        self.assertIsInstance(map_data, MapData)
        self.assertEqual(map_data.name, "Berlin_0_256.map")
        self.assertEqual(map_data.width, 256)
        self.assertEqual(map_data.height, 256)
        self.assertEqual(len(map_data.bits), 256 * 256)
        self.assertEqual(len(map_data.rows), 256)
        self.assertEqual(map_data.characters, (".", "@"))
        self.assertEqual(len(map_data.sha256), 64)
        self.assertEqual(
            map_data.passable_count() + map_data.obstacle_count(),
            256 * 256,
        )
        # First cell of Berlin_0_256.map is '.' (passable)
        self.assertTrue(map_data.in_bounds(0, 0))
        self.assertTrue(map_data.is_passable(0, 0))
        self.assertEqual(map_data.terrain_at(0, 0), ".")
        # Out-of-bounds checks
        self.assertFalse(map_data.in_bounds(-1, 0))
        self.assertFalse(map_data.in_bounds(256, 0))
        self.assertFalse(map_data.is_passable(256, 256))
        with self.assertRaises(IndexError):
            map_data.terrain_at(256, 0)

    def test_parse_all_supported_terrain_characters(self) -> None:
        content = "\n".join([
            "type octile",
            "height 2",
            "width 4",
            "map",
            ".GS@",
            "OTW.",
        ])
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "all_terrain.map"
            p.write_text(content, encoding="ascii")
            m = parse_map(p)

        self.assertEqual(m.width, 4)
        self.assertEqual(m.height, 2)
        self.assertEqual(set(m.characters), PASSABLE | UNPASSABLE)
        # Row 0: . G S @ -> passable, passable, passable, unpassable
        self.assertTrue(m.is_passable(0, 0))
        self.assertTrue(m.is_passable(1, 0))
        self.assertTrue(m.is_passable(2, 0))
        self.assertFalse(m.is_passable(3, 0))
        # Row 1: O T W . -> unpassable, unpassable, unpassable, passable
        self.assertFalse(m.is_passable(0, 1))
        self.assertFalse(m.is_passable(1, 1))
        self.assertFalse(m.is_passable(2, 1))
        self.assertTrue(m.is_passable(3, 1))
        self.assertEqual(m.terrain_at(2, 1), "W")
        self.assertEqual(m.passable_count(), 4)
        self.assertEqual(m.obstacle_count(), 4)

    def test_parse_map_invalid_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_header.map"
            p.write_text("type hex\nheight 1\nwidth 1\nmap\n.\n", encoding="ascii")
            with self.assertRaises(ValueError):
                parse_map(p)

    def test_parse_map_dimension_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_dims.map"
            p.write_text("type octile\nheight 2\nwidth 3\nmap\n...\n..\n", encoding="ascii")
            with self.assertRaises(ValueError):
                parse_map(p)

    def test_parse_map_unsupported_character(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_char.map"
            p.write_text("type octile\nheight 1\nwidth 2\nmap\n.X\n", encoding="ascii")
            with self.assertRaises(ValueError):
                parse_map(p)


class TestScenarioLoader(unittest.TestCase):
    def test_load_real_berlin_scenario(self) -> None:
        scen_path = STREET_SCEN_DIR / "Berlin_0_256.map.scen"
        loader = ScenarioLoader(scen_path, maps_dir=STREET_MAP_DIR)

        self.assertEqual(loader.version, 1.0)
        self.assertEqual(len(loader), 930)

        first = loader[0]
        self.assertEqual(first.bucket, 0)
        self.assertEqual(first.map_name, "Berlin_0_256.map")
        self.assertEqual(first.map_width, 256)
        self.assertEqual(first.map_height, 256)
        self.assertEqual(first.start, Coord2D(248, 165))
        self.assertEqual(first.goal, Coord2D(249, 164))
        self.assertAlmostEqual(first.dist, 2.0, places=8)
        self.assertEqual(first.map_path, (STREET_MAP_DIR / "Berlin_0_256.map").resolve())

        self.assertEqual(len(loader.get_bucket(0)), 10)
        self.assertEqual(loader.buckets()[0], 0)
        self.assertEqual(loader.buckets()[-1], 92)

    def test_load_version_0_without_header(self) -> None:
        content = "\n".join([
            "0\ttest.map\t1\t2\t3\t4\t2.82842712",
            "1\ttest.map\t0\t0\t5\t5\t7.07106781",
        ])
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "v0.scen"
            p.write_text(content, encoding="ascii")
            loader = ScenarioLoader(p)

        self.assertEqual(loader.version, 0.0)
        self.assertEqual(len(loader), 2)
        self.assertEqual(loader[0].start, Coord2D(1, 2))
        self.assertEqual(loader[0].goal, Coord2D(3, 4))
        self.assertEqual(loader[0].map_width, 0)
        self.assertEqual(loader[0].map_height, 0)
        self.assertIsNone(loader[0].map_path)
        self.assertAlmostEqual(loader[1].dist, 7.07106781, places=8)

    def test_add_experiment_and_save_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "src.scen"
            dst = Path(tmpdir) / "dst.scen"
            src.write_text(
                "version 1\n0\tdemo.map\t10\t10\t1\t1\t2\t2\t1.41421356\n",
                encoding="ascii",
            )
            loader = ScenarioLoader(src)
            extra = DataPoint(
                start=Coord2D(3, 4),
                goal=Coord2D(5, 6),
                bucket=1,
                dist=2.82842712,
                map_name="demo.map",
                map_width=10,
                map_height=10,
            )
            loader.add_experiment(extra)
            loader.save(dst)

            reloaded = ScenarioLoader(dst)
            self.assertEqual(reloaded.version, 1.0)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded[0], loader[0])
            self.assertEqual(reloaded[1], extra)

    def test_invalid_version_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_ver.scen"
            p.write_text("version 2\n0\tdemo.map\t1\t1\t0\t0\t0\t0\t0.0\n", encoding="ascii")
            with self.assertRaises(ValueError):
                ScenarioLoader(p)

    def test_malformed_line_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_line.scen"
            p.write_text("version 1\n0\tdemo.map\t256\t256\n", encoding="ascii")
            with self.assertRaises(ValueError):
                ScenarioLoader(p)


class TestMapScenarioPair(unittest.TestCase):
    def test_load_pair_validates_all_256_street_maps(self) -> None:
        maps_256 = sorted(STREET_MAP_DIR.glob("*_256.map"))
        self.assertGreater(len(maps_256), 0)
        for map_path in maps_256:
            scen_path = STREET_SCEN_DIR / f"{map_path.name}.scen"
            pair = load_pair(map_path, scen_path, validate=True)
            self.assertIsInstance(pair, MapScenarioPair)
            self.assertGreater(len(pair.scenario), 0)

    def test_validate_rejects_unpassable_coordinate(self) -> None:
        map_content = "type octile\nheight 2\nwidth 2\nmap\n.@\n..\n"
        scen_content = "version 1\n0\ttiny.map\t2\t2\t0\t0\t1\t0\t1.0\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            mp = Path(tmpdir) / "tiny.map"
            sp = Path(tmpdir) / "tiny.map.scen"
            mp.write_text(map_content, encoding="ascii")
            sp.write_text(scen_content, encoding="ascii")
            with self.assertRaises(ValueError):
                load_pair(mp, sp, validate=True)


if __name__ == "__main__":
    unittest.main()
