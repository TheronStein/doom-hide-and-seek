#!/usr/bin/env python3
# tools/zone_table.py
# System: chaoscore-hns
# Turns a map's zone table (maps/<name>-zones.toml) into the ACS include "zonetable.acs" that the shared zone script maps/lib/zones.acs is compiled with, and checks the table (against the map's wad too).
"""Zone table of a Hide and Seek map -> the ACS include of maps/lib/zones.acs.

Usage:
  zone_table.py <table.toml>                 check the table and print what it holds
  zone_table.py <table.toml> -o <dir>        write <dir>/zonetable.acs as well
  zone_table.py <table.toml> --wad <wad> [--map <lump>]
                                             check the table against a UDMF map too: every spot TID is a
                                             thing inside its zone's (or pen's) polygons, every gate, door
                                             and lamp tag is a sector's, every sight point lies in the zone
                                             (or pen) it is said to be on the side of

The table format, the rules it drives and how a map is prepared for it: docs/maps/zones.md.
Other tools use `stage()`: it writes the include into a directory and returns the include
directories to give acc (`-i`), so a map script that says `#include "zones.acs"` compiles.
"""

from __future__ import annotations

import os
import re
import struct
import sys
import tomllib
import urllib.parse
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "maps" / "lib"
INCLUDE = "zonetable.acs"
MAX_ZONES = 31                # an ACS int holds the open zones as bits
MAX_SPOTS = 64                # spots read per zone and per pen
MAX_COORD = 32767             # map units (16.16 fixed point)
MAX_AREA = 30_000_000         # zones.acs multiplies an area by a zone's hiders (64 at most) in 32 bits
GLOBALS = range(0, 64)        # ACS global array numbers (p_acs.h NUM_GLOBALVARS)
GLOBAL_HNSQUAD = 41           # maps/hnsquad.acs
TEST_FLOOR = -32768           # zones.acs ZN_TEST_FLOOR: a sight point at the height of the floor there
# TIDs the gameplay code and the zone script's own tests use (src/acs/DEFINITIONS.acs, GLOBAL.acs,
# classes/Tactician.acs; zones.acs ZN_TEST_TID).
RESERVED_TIDS = ((990, 991, "the zone script's sight test"), (1000, 1063, "players"),
                 (2050, 2081, "teleporter projectiles"), (3000, 3031, "teleporter portals"),
                 (3400, 3999, "decoys, translocators, mines, sentries, grapple hooks"),
                 (6000, 6191, "health markers"), (10000, 10263, "dead, spectating and gone players"),
                 (13997, 16123, "tripbombs"))
COLOURS = "abcdefghijklmnopqrstuv"
ID = re.compile(r"[a-z0-9_]+\Z")


class TableError(SystemExit):
    """A zone table that cannot be used; the message names the table and the fault."""


def fail(path: Path, message: str) -> None:
    """Raise TableError for the table at `path`."""
    raise TableError(f"zone_table: {path}: {message}")


def read_slabs(path: Path, what: str, rows: list, tags: dict[int, str]) -> list[dict]:
    """Return the gates or doors of one border or pen as checked dicts.

    Args:
        path: The table, for messages.
        what: Whose they are, for messages.
        rows: The table's `gates` / `doors` list.
        tags: Tag -> owner of every slab read so far; a tag may move one sector plane only.

    Raises:
        TableError: A row lacks a key, has a bad value, or repeats a tag.
    """
    slabs = []
    for row in rows:
        for key in ("tag", "shut", "open"):
            if not isinstance(row.get(key), int):
                fail(path, f"{what}: every gate / door needs whole numbers tag, shut and open (got {row})")
        plane = row.get("plane", "ceiling")
        if plane not in ("ceiling", "floor"):
            fail(path, f"{what}: plane is \"ceiling\" or \"floor\", not {plane!r}")
        if not 1 <= row["tag"] <= 32767:
            fail(path, f"{what}: tag {row['tag']} is not 1-32767")
        if row["tag"] in tags:
            fail(path, f"{what}: tag {row['tag']} is already {tags[row['tag']]}'s (one mover per sector plane and tic)")
        if row["shut"] == row["open"] or max(abs(row["shut"]), abs(row["open"])) > MAX_COORD:
            fail(path, f"{what}: tag {row['tag']} needs two different heights within {MAX_COORD}")
        tags[row["tag"]] = what
        slabs.append({"tag": row["tag"], "floor": int(plane == "floor"), "shut": row["shut"], "open": row["open"],
                      "lamp": int(row.get("lamp", 0))})
    return slabs


def read_poly(path: Path, what: str, points: list) -> list[tuple[int, int]]:
    """Return one polygon as whole-number points.

    Raises:
        TableError: Fewer than three points, a point that is not two whole numbers in range, or no area.
    """
    if not isinstance(points, list) or len(points) < 3:
        fail(path, f"{what}: a polygon is three or more [x, y] points")
    poly = []
    for point in points:
        if (not isinstance(point, list) or len(point) != 2 or not all(isinstance(v, int) for v in point)
                or max(abs(v) for v in point) > MAX_COORD):
            fail(path, f"{what}: {point} is not a whole-number [x, y] within {MAX_COORD}")
        poly.append((point[0], point[1]))
    twice = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))
    if twice == 0:
        fail(path, f"{what}: a polygon has no area")
    return poly


def read_spots(path: Path, what: str, pair: object) -> tuple[int, int]:
    """Return a spot TID range as (first TID, count).

    Raises:
        TableError: Not [first, last], too many, or inside a range the gameplay code uses.
    """
    if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, int) for v in pair) or pair[0] > pair[1]:
        fail(path, f"{what}: spots is [first TID, last TID]")
    first, last = pair
    if first < 1 or last - first + 1 > MAX_SPOTS:
        fail(path, f"{what}: spots {first}-{last}: TIDs start at 1 and a range holds {MAX_SPOTS} at most")
    for low, high, use in RESERVED_TIDS:
        if first <= high and last >= low:
            fail(path, f"{what}: spots {first}-{last} overlap TIDs {low}-{high} ({use})")
    return first, last - first + 1


def read_sights(path: Path, what: str, rows: list) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Return sight pairs as ((x, y, z), (x, y, z)); z is TEST_FLOOR when the table gives none.

    Raises:
        TableError: A row is not two points of two or three whole numbers.
    """
    sights = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            fail(path, f"{what}: a sight is two points, one on each side: [[x, y], [x, y]]")
        pair = []
        for point in row:
            if (not isinstance(point, list) or len(point) not in (2, 3) or not all(isinstance(v, int) for v in point)
                    or max(abs(v) for v in point) > MAX_COORD):
                fail(path, f"{what}: sight point {point} is not [x, y] or [x, y, z] in whole numbers")
            pair.append((point[0], point[1], point[2] if len(point) == 3 else TEST_FLOOR))
        sights.append((pair[0], pair[1]))
    return sights


def load(path: Path) -> dict:
    """Read and check a zone table.

    Args:
        path: The table (toml).

    Returns:
        {"path", "global", "zones": [...], "borders": [...]} with every optional key filled in:
        a zone has id, name, colour, area, home (can be a home), spots (first TID, count), polys,
        pen (None or name, spots, poly, doors, sights); a border has a, b (zone indexes), gates, sights.

    Raises:
        TableError: The table breaks a rule; the message says which.
    """
    data = tomllib.loads(path.read_text())
    number = data.get("global")
    if not isinstance(number, int) or number not in GLOBALS or number == GLOBAL_HNSQUAD:
        fail(path, f"global = <the map's own ACS global array number>: 0-63, not {GLOBAL_HNSQUAD} (HNSQUAD's)")
    rows = data.get("zone", [])
    if not 1 <= len(rows) <= MAX_ZONES:
        fail(path, f"{len(rows)} zones: a table holds 1 to {MAX_ZONES}")
    zones, tags, ranges = [], {}, []
    for row in rows:
        zid = row.get("id", "")
        if not isinstance(zid, str) or not ID.match(zid) or zid in [z["id"] for z in zones]:
            fail(path, f"zone id {zid!r}: one word of a-z, 0-9 and _, used once")
        what = f"zone {zid}"
        colour = row.get("colour", "j")
        if not isinstance(colour, str) or len(colour) != 1 or colour not in COLOURS:
            fail(path, f"{what}: colour is one letter a-v (the letter after \\c), not {colour!r}")
        if not isinstance(row.get("area"), int) or not 1 <= row["area"] <= MAX_AREA:
            fail(path, f"{what}: area = <reachable floor in 1000 square units>, a whole number from 1 to {MAX_AREA}")
        polys = [read_poly(path, what, points) for points in row.get("polys", [])]
        if not polys:
            fail(path, f"{what}: polys = [[[x, y], ...], ...]: at least one polygon says where the zone is")
        spots = read_spots(path, what, row.get("spots"))
        ranges.append((spots[0], spots[0] + spots[1] - 1, what))
        pen = None
        if "pen" in row:
            prow = row["pen"]
            pen = {"name": prow.get("name", row.get("name", zid)),
                   "spots": read_spots(path, f"{what}'s pen", prow.get("spots")),
                   "poly": read_poly(path, f"{what}'s pen", prow.get("poly")),
                   "doors": read_slabs(path, f"{what}'s pen", prow.get("doors", []), tags),
                   "sights": read_sights(path, f"{what}'s pen", prow.get("sights", []))}
            if not pen["doors"]:
                fail(path, f"{what}'s pen: doors = [{{tag, shut, open}}]: a pen without a door holds nobody")
        zones.append({"id": zid, "name": row.get("name", zid), "colour": colour, "area": row["area"],
                      "home": bool(row.get("home", True)) and pen is not None, "spots": spots, "polys": polys,
                      "pen": pen})
    for i, (low, high, what) in enumerate(ranges):
        for low2, high2, what2 in ranges[i + 1:]:
            if low <= high2 and high >= low2:
                fail(path, f"{what} and {what2} share hider spot TIDs")
        for zone in zones:
            pen = zone["pen"]
            if pen and low <= pen["spots"][0] + pen["spots"][1] - 1 and high >= pen["spots"][0]:
                fail(path, f"{what}'s hider spots and zone {zone['id']}'s pen spots share TIDs")
    if not any(zone["home"] for zone in zones):
        fail(path, "no zone can be a home: at least one needs a [zone.pen] (and not home = false)")
    index = {zone["id"]: i for i, zone in enumerate(zones)}
    borders, pairs = [], set()
    for row in data.get("border", []):
        ends = row.get("zones")
        if (not isinstance(ends, list) or len(ends) != 2 or ends[0] == ends[1]
                or any(end not in index for end in ends)):
            fail(path, f"border {ends}: zones = [\"<id>\", \"<id>\"], two different zones of this table")
        pair = tuple(sorted(index[end] for end in ends))
        if pair in pairs:
            fail(path, f"border {ends[0]}|{ends[1]} is in the table twice (give one border all its gates)")
        pairs.add(pair)
        what = f"border {ends[0]}|{ends[1]}"
        borders.append({"a": index[ends[0]], "b": index[ends[1]],
                        # no `gates`, or a gate with tag 0: a border nothing shuts (the script says so in the log)
                        "gates": read_slabs(path, what, [g for g in row.get("gates", []) if g.get("tag") != 0], tags),
                        "sights": read_sights(path, what, row.get("sights", []))})
    return {"path": path, "global": number, "zones": zones, "borders": borders}


def connected(table: dict) -> list[set[int]]:
    """Return the table's zones as groups joined by borders (one group when every zone can open)."""
    left = set(range(len(table["zones"])))
    groups = []
    while left:
        group, edge = set(), {min(left)}
        while edge:
            group |= edge
            edge = {b["b"] if b["a"] in edge else b["a"] for b in table["borders"]
                    if (b["a"] in edge) != (b["b"] in edge)} - group
        groups.append(group)
        left -= group
    return groups


def acs_array(kind: str, name: str, values: list) -> str:
    """Return an ACS map array definition; an empty list becomes one unused element (ACS has no empty array)."""
    if kind == "str":
        cells = [f'"{value}"' for value in values] or ['""']
    else:
        cells = [str(int(value)) for value in values] or ["0"]
    lines, line = [], "\t"
    for cell in cells:
        if len(line) + len(cell) > 110:
            lines.append(line.rstrip())
            line = "\t"
        line += cell + ", "
    lines.append(line.rstrip().rstrip(","))
    return f"{kind} {name}[{len(cells)}] =\n{{\n" + "\n".join(lines) + "\n};\n"


def log_word(text: str) -> str:
    """Return text as one word of a log line: bytes outside "!" to "~", and "%", as %XX (UTF-8)."""
    return urllib.parse.quote(text, safe="".join(chr(c) for c in range(33, 127) if chr(c) != "%"))


def quote(text: str) -> str:
    """Return text safe inside an ACS string literal."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def render(table: dict) -> str:
    """Return the ACS include ("zonetable.acs") for a loaded table."""
    zones, borders = table["zones"], table["borders"]
    count = len(zones)
    adjacent = [0] * count
    for border in borders:
        adjacent[border["a"]] |= 1 << border["b"]
        adjacent[border["b"]] |= 1 << border["a"]
    homes = [i for i, zone in enumerate(zones) if zone["home"]]
    # Slabs and sights: the borders' first, then the pens'. Owner: a border's index, or -1 - zone for a pen.
    slabs, sights = [], []
    for i, border in enumerate(borders):
        slabs += [(i, slab) for slab in border["gates"]]
        sights += [(i, sight) for sight in border["sights"]]
    for i, zone in enumerate(zones):
        if zone["pen"]:
            slabs += [(-1 - i, slab) for slab in zone["pen"]["doors"]]
            sights += [(-1 - i, sight) for sight in zone["pen"]["sights"]]
    # Polygons: the pens' first (ZN_Where looks at them first), then the zones'.
    polys = [(i, zone["pen"]["poly"]) for i, zone in enumerate(zones) if zone["pen"]]
    pen_polys = len(polys)
    pen_poly = [-1] * count
    for n, (i, _) in enumerate(polys):
        pen_poly[i] = n
    polys += [(i, poly) for i, zone in enumerate(zones) for poly in zone["polys"]]
    firsts, verts = [], []
    for _, poly in polys:
        firsts.append(len(verts))
        verts += poly
    magic = 0x5A000000 | (zlib.crc32(",".join(f"{z['id']}:{int(z['home'])}" for z in zones).encode()) & 0xFFFFFF)
    try:
        source = table["path"].resolve().relative_to(ROOT)
    except ValueError:
        source = table["path"].name
    out = [f"// Generated by tools/zone_table.py from {source}: the table maps/lib/zones.acs runs on.",
           "// Do not edit: change the table and build again. Format: docs/maps/zones.md.", "",
           f"#define ZN_ZONES     {count}",
           f"#define ZN_ALLMASK   {(1 << count) - 1}",
           f"#define ZN_HOMES     {len(homes)}",
           f"#define ZN_HOMEMASK  {sum(1 << i for i in homes)}",
           f"#define ZN_BORDERS   {len(borders)}",
           f"#define ZN_SLABS     {len(slabs)}",
           f"#define ZN_POLYS     {len(polys)}",
           f"#define ZN_PENPOLYS  {pen_polys}",
           f"#define ZN_SIGHTS    {len(sights)}",
           f"#define ZN_MAGIC     {magic}",
           f"global int {table['global']}:zn_g[];", "",
           "// ---- zones",
           acs_array("str", "zn_id", [z["id"] for z in zones]),
           acs_array("str", "zn_name", [quote(z["name"]) for z in zones]),
           # the name as the HNSZONE log line carries it: one word, %XX as zones.acs ZN_LogWord writes a player's name
           acs_array("str", "zn_logname", [quote(log_word(z["name"])) for z in zones]),
           acs_array("str", "zn_colour", [f"\\c{z['colour']}" for z in zones]),
           acs_array("int", "zn_area", [z["area"] for z in zones]),
           acs_array("int", "zn_canhome", [z["home"] for z in zones]),
           acs_array("int", "zn_adj", adjacent),
           acs_array("int", "zn_spot_tid", [z["spots"][0] for z in zones]),
           acs_array("int", "zn_spot_max", [z["spots"][1] for z in zones]),
           "// ---- pens (zn_pen_max 0: the zone has none)",
           acs_array("str", "zn_pen_name", [quote(z["pen"]["name"]) if z["pen"] else "" for z in zones]),
           acs_array("int", "zn_pen_tid", [z["pen"]["spots"][0] if z["pen"] else 0 for z in zones]),
           acs_array("int", "zn_pen_max", [z["pen"]["spots"][1] if z["pen"] else 0 for z in zones]),
           acs_array("int", "zn_pen_poly", pen_poly),
           "// ---- borders: the two zones, and how many gates",
           acs_array("int", "zn_b_a", [b["a"] for b in borders]),
           acs_array("int", "zn_b_b", [b["b"] for b in borders]),
           acs_array("int", "zn_b_gates", [len(b["gates"]) for b in borders]),
           "// ---- slabs: gates (owner = border) and pen doors (owner = -1 - zone)",
           acs_array("int", "zn_s_owner", [owner for owner, _ in slabs]),
           acs_array("int", "zn_s_tag", [slab["tag"] for _, slab in slabs]),
           acs_array("int", "zn_s_floor", [slab["floor"] for _, slab in slabs]),
           acs_array("int", "zn_s_shut", [slab["shut"] for _, slab in slabs]),
           acs_array("int", "zn_s_open", [slab["open"] for _, slab in slabs]),
           acs_array("int", "zn_s_lamp", [slab["lamp"] for _, slab in slabs]),
           "// ---- polygons: the pens' first; each with its zone, its points and their bounds",
           acs_array("int", "zn_p_zone", [i for i, _ in polys]),
           acs_array("int", "zn_p_first", firsts),
           acs_array("int", "zn_p_count", [len(poly) for _, poly in polys]),
           acs_array("int", "zn_p_x0", [min(x for x, _ in poly) for _, poly in polys]),
           acs_array("int", "zn_p_x1", [max(x for x, _ in poly) for _, poly in polys]),
           acs_array("int", "zn_p_y0", [min(y for _, y in poly) for _, poly in polys]),
           acs_array("int", "zn_p_y1", [max(y for _, y in poly) for _, poly in polys]),
           acs_array("int", "zn_vx", [x for x, _ in verts]),
           acs_array("int", "zn_vy", [y for _, y in verts]),
           "// ---- test places: a point on each side of a gate or door (owner as the slabs')",
           acs_array("int", "zn_t_owner", [owner for owner, _ in sights]),
           acs_array("int", "zn_t_ax", [s[0][0] for _, s in sights]),
           acs_array("int", "zn_t_ay", [s[0][1] for _, s in sights]),
           acs_array("int", "zn_t_az", [s[0][2] for _, s in sights]),
           acs_array("int", "zn_t_bx", [s[1][0] for _, s in sights]),
           acs_array("int", "zn_t_by", [s[1][1] for _, s in sights]),
           acs_array("int", "zn_t_bz", [s[1][2] for _, s in sights])]
    return "\n".join(out)


def stage(table: Path, directory: Path) -> list[Path]:
    """Write `directory`/zonetable.acs for a table and return acc's include directories for a zone map.

    Args:
        table: The map's zone table (toml).
        directory: Where the include goes (made when missing); one directory per map.

    Returns:
        [maps/lib, directory]: give each to acc with `-i`.

    Raises:
        TableError: The table breaks a rule.
    """
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / INCLUDE
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(render(load(table)))
    os.replace(tmp, out)
    return [LIB, directory]


def in_poly(poly: list[tuple[int, int]], x: float, y: float) -> bool:
    """Return whether the point is inside the polygon (the same ray count as zones.acs ZN_InPoly)."""
    inside = False
    for (xi, yi), (xj, yj) in zip(poly, poly[-1:] + poly[:-1]):
        if (yi > y) != (yj > y) and x < xi + (y - yi) / (yj - yi) * (xj - xi):
            inside = not inside
    return inside


def where(table: dict, x: float, y: float) -> str:
    """Return where zones.acs puts a point with no home set: "pen:<id>", "<id>" or "nowhere"."""
    for zone in table["zones"]:
        if zone["pen"] and in_poly(zone["pen"]["poly"], x, y):
            return f"pen:{zone['id']}"
    for zone in table["zones"]:
        if any(in_poly(poly, x, y) for poly in zone["polys"]):
            return zone["id"]
    return "nowhere"


def read_udmf(wad: Path, lump: str | None) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """Return a UDMF map's things with a TID (TID -> x, y of the first) and its sector tags.

    Args:
        wad: The wad file.
        lump: The map's lump name; None takes the wad's first TEXTMAP.

    Raises:
        SystemExit: Not a wad, or no such UDMF map in it.
    """
    data = wad.read_bytes()
    magic, count, offset = struct.unpack_from("<4sII", data, 0)
    if magic not in (b"PWAD", b"IWAD"):
        raise SystemExit(f"zone_table: {wad} is not a wad")
    text, inside = None, lump is None
    for n in range(count):
        pos, size, name = struct.unpack_from("<II8s", data, offset + 16 * n)
        name = name.rstrip(b"\0").decode("ascii", "replace").upper()
        if lump is not None and name == lump.upper():
            inside = True
        elif inside and name == "TEXTMAP":
            text = data[pos:pos + size].decode("utf-8", "replace")
            break
    if text is None:
        raise SystemExit(f"zone_table: no UDMF map {lump or '(any)'} in {wad}")
    things, tags = {}, set()
    for kind, body in re.findall(r"\b(thing|sector)\s*(?://[^\n]*)?\s*\{([^}]*)\}", text):
        fields = dict(re.findall(r"(\w+)\s*=\s*([^;]+);", body))
        if kind == "sector" and "id" in fields:
            tags.add(int(fields["id"]))
        elif kind == "thing" and "id" in fields:
            things.setdefault(int(fields["id"]), (float(fields["x"]), float(fields["y"])))
    return things, tags


def check_wad(table: dict, wad: Path, lump: str | None) -> list[str]:
    """Return what in the map does not fit the table (an empty list: all fits)."""
    things, tags = read_udmf(wad, lump)
    zones = table["zones"]
    faults = []
    for zone in zones:
        runs = [(zone["id"], zone["spots"], "hider spot")]
        if zone["pen"]:
            runs.append((f"pen:{zone['id']}", zone["pen"]["spots"], "pen spot"))
        for want, (first, count), kind in runs:
            found = 0
            while found < count and first + found in things:
                found += 1
            if found == 0:
                faults.append(f"zone {zone['id']}: no {kind} with TID {first} in the map")
            elif found < count:
                faults.append(f"zone {zone['id']}: {kind}s {first}-{first + found - 1} only: "
                              f"TID {first + found} is missing (the script reads up to the first gap)")
            for tid in range(first, first + found):
                at = where(table, *things[tid])
                # A pen room shared by several zones answers with the first of them.
                shared = at.startswith("pen:") and want.startswith("pen:") and \
                    zones[[z["id"] for z in zones].index(at[4:])]["pen"]["poly"] == zone["pen"]["poly"]
                if at != want and not shared:
                    faults.append(f"zone {zone['id']}: {kind} {tid} at {things[tid]} lies in {at}")
        for slab in zone["pen"]["doors"] if zone["pen"] else []:
            faults += [f"zone {zone['id']}'s pen: no sector with {'lamp ' * (key == 'lamp')}tag {slab[key]}"
                       for key in ("tag", "lamp") if slab[key] and slab[key] not in tags]
        for inside, outside in zone["pen"]["sights"] if zone["pen"] else []:
            if not where(table, *inside[:2]).startswith("pen:"):
                faults.append(f"zone {zone['id']}'s pen: the sight's first point {inside[:2]} is not in a pen")
            if where(table, *outside[:2]) != zone["id"]:
                faults.append(f"zone {zone['id']}'s pen: the sight's second point {outside[:2]} is not in the zone")
    for border in table["borders"]:
        name = f"border {zones[border['a']]['id']}|{zones[border['b']]['id']}"
        for slab in border["gates"]:
            faults += [f"{name}: no sector with {'lamp ' * (key == 'lamp')}tag {slab[key]}"
                       for key in ("tag", "lamp") if slab[key] and slab[key] not in tags]
        for sight in border["sights"]:
            for end, point in zip((border["a"], border["b"]), sight):
                if where(table, *point[:2]) != zones[end]["id"]:
                    faults.append(f"{name}: sight point {point[:2]} is not in {zones[end]['id']} "
                                  f"but in {where(table, *point[:2])}")
    return faults


def describe(table: dict) -> str:
    """Return the table as a short report: zones, borders, what a mapper should know."""
    zones, borders = table["zones"], table["borders"]
    lines = [f"{table['path']}: {len(zones)} zones, {len(borders)} borders, global array {table['global']}"]
    for i, zone in enumerate(zones):
        near = sorted(zones[b["b"] if b["a"] == i else b["a"]]["id"] for b in borders if i in (b["a"], b["b"]))
        pen = f"pen {zone['pen']['spots'][1]} spots" if zone["pen"] else "no pen"
        lines.append(f"  {i + 1:2} {zone['id']:<12} area {zone['area']:>6}  spots {zone['spots'][1]:>2}  {pen:<12} "
                     f"{'home' if zone['home'] else 'never home'}  borders: {', '.join(near) or 'none'}")
    total = sum(zone["area"] for zone in zones)
    lines.append(f"  area {total} in all: {total // 1000} players at hns_zone_area 1000")
    for border in borders:
        if not border["gates"]:
            lines.append(f"  note: border {zones[border['a']]['id']}|{zones[border['b']]['id']} has no gate "
                         "(the script places players and logs it as unguarded)")
    groups = connected(table)
    if len(groups) > 1:
        lines.append("  WARNING: the zones are not one piece; a round opens only zones joined to its home: "
                     + " / ".join(",".join(zones[i]["id"] for i in sorted(group)) for group in groups))
    return "\n".join(lines)


def main() -> int:
    args = sys.argv[1:]
    options = {}
    for flag in ("-o", "--wad", "--map"):
        if flag in args:
            at = args.index(flag)
            if at + 1 >= len(args):
                raise SystemExit(__doc__)
            options[flag] = args[at + 1]
            del args[at:at + 2]
    if len(args) != 1 or args[0].startswith("-"):
        raise SystemExit(__doc__)
    path = Path(args[0])
    table = load(path)
    print(describe(table))
    if "-o" in options:
        stage(path, Path(options["-o"]))
        print(f"zone_table: {Path(options['-o']) / INCLUDE}")
    if "--wad" in options:
        faults = check_wad(table, Path(options["--wad"]), options.get("--map"))
        for fault in faults:
            print(f"  FAULT: {fault}")
        if faults:
            return 1
        print(f"zone_table: {options['--wad']} fits the table")
    return 0


if __name__ == "__main__":
    sys.exit(main())
