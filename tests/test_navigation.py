"""Run the public navigation pipeline on synthetic geometry with no game data."""

import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
zones = runpy.run_path(str(TOOLS / "zone_table.py"))

# A deliberately tiny topology for checking gate and spawn identifiers.
TABLE = """
global = 42

[[zone]]
id = "west"
area = 100
spots = [100, 102]
polys = [[[-256, -128], [0, -128], [0, 128], [-256, 128]]]
[zone.pen]
spots = [200, 202]
poly = [[-200, -32], [-128, -32], [-128, 32], [-200, 32]]
doors = [{tag = 1, shut = 0, open = 128}]

[[zone]]
id = "east"
area = 100
spots = [300, 302]
polys = [[[0, -128], [256, -128], [256, 128], [0, 128]]]

[[border]]
zones = ["west", "east"]
gates = [{tag = 2, shut = 0, open = 128}]
"""


def room(path: Path) -> None:
    """Write four walls and one floor in a temporary UDMF container."""
    lines = ['namespace = "ZDoom";', "sector {heightfloor=0;heightceiling=128;}"]
    for i, (x, y) in enumerate(((0, 0), (0, 512), (768, 512), (768, 0))):
        lines.append(f"vertex {{x={x};y={y};}}")
        lines.append("sidedef {sector=0;}")
        lines.append(
            f"linedef {{v1={i};v2={(i + 1) % 4};sidefront={i};blocking=true;}}"
        )
    lines.append("thing {x=128;y=128;type=11;}")
    body = "\n".join(lines).encode("ascii")
    directory = b"".join(
        struct.pack("<ii8s", 12, size, name)
        for name, size in ((b"TEST", 0), (b"TEXTMAP", len(body)), (b"ENDMAP", 0))
    )
    path.write_bytes(
        struct.pack("<4sii", b"PWAD", 3, 12 + len(body)) + body + directory
    )


def run_tool(name: str, *args: str | Path) -> str:
    """Run a single build step and include diagnostic output in failures."""
    result = subprocess.run(
        [sys.executable, "-IB", TOOLS / name, *args],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise AssertionError(f"{name}: {result.stdout}\n{result.stderr}")
    return result.stdout


def generate(root: Path) -> None:
    """Produce navigation, search and zone includes in a disposable tree."""
    (root / "maps").mkdir()
    (root / "maps/maps.toml").write_text("map = []\n")
    room(root / "test.wad")
    nav = root / "nav"
    run_tool("nav-build.py", "map", root / "test.wad", "TEST", nav)
    run_tool("nav-build.py", "index", nav, "NVTEST=TEST")
    run_tool("seek-build.py", root, nav, root / "skdata.acs")
    (root / "test.toml").write_text(TABLE)
    run_tool("zone_table.py", root / "test.toml", "-o", root)


class NavigationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.table = self.root / "test.toml"
        self.table.write_text(TABLE)

    def test_route_tables_and_coverage(self) -> None:
        generate(self.root)
        nav = self.root / "nav"
        report = (nav / "NVTEST.txt").read_text()
        self.assertIn("3000 arrive", report)
        self.assertIn("0 loop, 0 hit a missing link", report)
        self.assertIn("skSpot", (self.root / "skdata.acs").read_text())
        check = run_tool(
            "nav-coverage.py",
            "map",
            self.root / "test.wad",
            "TEST",
            nav / "NVTEST.acs",
            self.root / "coverage",
        )
        self.assertIn("TEST: gaps 0 ", check)

    def test_connected_zones_and_pen_precedence(self) -> None:
        table = zones["load"](self.table)
        self.assertEqual(zones["connected"](table), [{0, 1}])
        for x, expected in (
            (-175, "pen:west"),
            (-60, "west"),
            (60, "east"),
            (300, "nowhere"),
        ):
            self.assertEqual(zones["where"](table, x, 0), expected)
        table["borders"].clear()
        self.assertEqual(zones["connected"](table), [{0}, {1}])

    def test_conflicting_identifiers(self) -> None:
        for before, after, reason in (
            ("300, 302", "102, 103", "share hider spot"),
            ("300, 302", "1000, 1002", "players"),
            ("tag = 2", "tag = 1", "already"),
        ):
            self.table.write_text(TABLE.replace(before, after))
            with (
                self.subTest(change=after),
                self.assertRaisesRegex(zones["TableError"], reason),
            ):
                zones["load"](self.table)


if __name__ == "__main__":
    unittest.main()
