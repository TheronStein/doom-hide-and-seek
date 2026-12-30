#!/usr/bin/env python3
# tools/nav-build.py
# System: chaoscore-hns
# Bot navigation data: from a UDMF map, cells on a 64-unit grid with move kinds, regions and a route table, written as a per-map ACS library, a summary and a picture.
"""Usage:
  nav-build.py map <wad> <lump> <out dir> [--name LIB] [--as GAMELUMP] [--duke-acs F] [--actors F] [--survey M]
      --as: the map's name in the game when it differs from the lump in the wad (a pk3's maps/<name>.wad)
  nav-build.py index <out dir> LIB=LUMP ...          the index library NVINDEX and LOADACS
  nav-build.py all <repo root> <maps stage> <out dir> every map the game ships, then the index
      builds the maps of maps/nav-maps.txt only (the maps being refined); HNS_NAV_MAPS=A,B,... builds those instead, HNS_NAV_MAPS=all
      every map. A map left out gets no data and no seeker bots.
  nav-build.py plan <repo root> <maps stage>          the maps `all` builds (maps/nav-maps.txt, or HNS_NAV_MAPS), one line each (tools/build.sh
                                                      builds and caches them one at a time)
  nav-build.py one <wad> <lump> <out dir> [options]   `map`, but a map it cannot read is skipped as in `all`

Writes into <out dir>: <LIB>.acs (the map's library source: data arrays + #include "navwalk.acs"),
<LIB>.txt (summary), <LIB>.png (cells coloured by region, move kinds drawn). Compile with
`acc -i maps/lib <LIB>.acs <LIB>.o`. How the data reaches the game: docs/bots-nav.md.
"""
from __future__ import annotations

import collections
import contextlib
import heapq
import math
import os
import sys
import time
import zlib
import struct

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav_map as nm  # noqa: E402
import nav_links as nl  # noqa: E402

GRID = nm.GRID
REGION_MAX = 40          # cells a region holds at most (the local table is n * n directions)
TWO_WAY = {nm.K_WALK, nm.K_STEP, nm.K_DOOR, nm.K_SWIM}    # a region grows over these (never through a gate)
# preference when one direction reaches more than one storey
KIND_RANK = {nm.K_WALK: 0, nm.K_STEP: 1, nm.K_DOOR: 2, nm.K_GATE: 3, nm.K_SWIM: 4, nm.K_LIFT: 5, nm.K_SWITCH: 5.5,
             nm.K_POLY: 5.6, nm.K_TELE: 5.7,
             nm.K_JUMP: 6, nm.K_DROP: 7, nm.K_AVOID: 8}
# route cost added to the distance, per move kind (a bot prefers to walk round a door or a lift)
PENALTY = {nm.K_WALK: 0, nm.K_STEP: 8, nm.K_DROP: 32, nm.K_JUMP: 96, nm.K_DOOR: 128, nm.K_LIFT: 512, nm.K_SWIM: 160,
           nm.K_GATE: 256, nm.K_SWITCH: 400, nm.K_POLY: 300, nm.K_TELE: 64}
RECORD_KINDS = (nm.K_SWITCH, nm.K_POLY)     # the kinds whose links have a record from switch_links
CROUCH_KINDS = (nm.K_WALK, nm.K_STEP, nm.K_DROP)   # the kinds a crouched body takes
# route cost of entering a region of damaging floor (sludge, nukage, a crusher's floor): more than any walk round
# on a map, so a route crosses hurting floor only where there is no other way (TARNHILL's castle moat, 2026-12-09)
DAMAGE_PENALTY = 65536
# The maps whose bots are being refined (game lump names): `all` builds these only. The list is maps/nav-maps.txt,
# not a constant here: every map's cached navigation step reads this file, so a list in it would rebuild every map
# when one is added (tools/build-cache.py). Read by plan() only.
NAV_MAPS_FILE = 'maps/nav-maps.txt'


def nav_maps(root: str) -> list[str]:
    """The maps of maps/nav-maps.txt (game lump names, upper case)."""
    with open(os.path.join(root, NAV_MAPS_FILE)) as f:
        return [ln.strip().upper() for ln in f if ln.strip() and not ln.lstrip().startswith('#')]
NARROW_PENALTY = 512         # a narrow link (radius 16 only): the shared route tables take a way the Berserker fits when one is near
# Inside a region the tables count steps (one a cell, 64 units). A step the Berserker does not fit (a narrow link, or
# into or out of a cell whose crouched way fits a radius-16 body only) counts as this many more, so the in-region
# tables also take a way he fits when one is near: plain BFS took a narrow step beside a wide one, and the walker
# then ended his walk there (TARNHILL prison, 2026-12-09).
NARROW_STEPS = NARROW_PENALTY // 64
WIDE_MARGIN = 4.0            # a ground link whose line shifted this far either way fails is narrow for the Berserker
USE_REACH = 32.0             # past the next cell's point a press of use still reaches a lift's face (lift_use_meets)
TIGHT_DETOUR = 16            # cells: a tight link (WIDE_MARGIN) is narrow only when a fitting way this short goes round it


def wide_fits(c, d: int, n) -> bool:
    """Does a body wider than radius 16 (the Berserker) take the link from cell c in direction d to cell n? The walker's
    test on the written storey words (navwalk nw_fit): not a narrow link, and no crouched step into or out of a cell
    whose crouched way fits a radius-16 body only."""
    if c.ndirs >> d & 1:
        return False
    crouched = c.crouch or n.crouch or bool(c.cdirs >> d & 1)
    small = c.small or bool(c.ndirs) or n.small or bool(n.ndirs)
    return not (crouched and small)


def step_cost(c, d: int, n) -> int:
    """Steps a link from cell c in direction d to cell n counts in the in-region route tables."""
    return (1 + NARROW_STEPS if (c.ndirs >> d & 1) or c.small or n.small else 1) + (BRINK_STEPS if n.brink else 0)


def region_search(starts: list, rin: dict) -> dict:
    """Cheapest way to the starts over in-region links: {cell id: direction}, Dijkstra over reversed links.

    starts: (cell, direction or None, cost to begin with); rin: cell id -> [(predecessor cell, direction)]."""
    dirs, dist, pq, k = {}, {}, [], 0
    for c, d, w in starts:
        if w < dist.get(c.id, 1 << 30):
            dist[c.id] = w
            if d is not None:
                dirs[c.id] = d
            heapq.heappush(pq, (w, k, c)); k += 1
    while pq:
        w, _, c = heapq.heappop(pq)
        if w > dist[c.id]:
            continue
        for p, d in rin[c.id]:
            nw = w + step_cost(p, d, c)
            if nw < dist.get(p.id, 1 << 30):
                dist[p.id] = nw
                dirs[p.id] = d
                heapq.heappush(pq, (nw, k, p)); k += 1
    return dirs
# Link records (the ACS array nvX, by the offsets NV_X*): what a link needs besides walking. Type, bits 0-3 at NV_XTYPE:
X_FREE = 0                 # nothing: the link leaves a doorway the bot can only be in while the door is open
X_DOOR, X_LIFT = 1, 2      # a switch to use first; passable when the tagged door is open / the lift is level
X_SIGHT = 3                # a polyobject door to use first; passable when the far cell is in sight of the near one
X_TELE = 4                 # a teleport line to walk across: the record's cell is where the bot comes out
X_MULTI = 1 << 28          # Death Row's cell-block MULTISWITCH: stay at it until the wanted door opens
# A gate's word in nvX (NV_GTAG + gate), read by the walker (ng_open) and by the seekers (skGate): its sector tag (bits
# 0-14); with a zone table row (bit 15) the plane that moves (bit 16: floor) and its open height + 16384 (bits 17-31).
# Such a gate is open when that plane has reached its open height: a floor gate (TARNHILL's river grate) leaves a
# tall gap under a high ceiling while it is shut. Without a row: open when the sector is 64 high.
G_HAS, G_FLOOR, G_OPEN_SHIFT, G_OPEN_BIAS = 1 << 15, 1 << 16, 17, 16384
G_NARROW = 1 << 14         # region graph word (NV_GNBR, NV_GIN bits 16-31): no link of the edge fits the Berserker (navwalk NG_NARROW)


def gate_word(geo: nm.Geometry, tag: int) -> int:
    """The gate's word (see G_HAS): tag, and the zone table's plane and open height when it has a row."""
    for mv in geo.mover.values():
        if mv.get('kind') == 'gate' and mv.get('tag') == tag and 'open' in mv:
            return tag | G_HAS | (G_FLOOR if mv['plane'] == 'floor' else 0) | \
                ((int(round(mv['open'])) + G_OPEN_BIAS) << G_OPEN_SHIFT)
    return tag


def cell_tag(geo: nm.Geometry, c) -> int:
    """The sector tag written for a cell (nvMeta's mover index, nvMvTag): its own sector's mover's, else the door or
    gate one of its links crosses (c.mtag). The readers take a gate link's tag from it: the far cell's, else the near's."""
    mv = geo.mover.get(c.s, {})
    tag = mv.get('tag', 0)
    if not tag and mv.get('kind') == 'door':
        tag = geo.m.sectors[c.s]['tag']        # the walker reads it to see whether the door stands open
        if blind_door(geo, c.s):
            tag = 0                            # no tag: the walker uses the door whenever it is held up at it
    return tag or c.mtag


def gate_records(geo: nm.Geometry, data: dict) -> list[int]:
    """The tags that get a gate record (NV_GTAG word, NV_GXY point): the region edges' gates first, numbered as the
    region graph numbers them, then every other tag a reader takes for a gate link (the walker's ng_open on the
    link's far cell's tag, else its near cell's; the seekers' gates from the same). Without a record a reader fell
    through to the gap at (0, 0): DEATHROW's gate links over the blown room's wall 60 end in cells of wall 59's
    sector, and 59 read open there while shut (floor -865, ceiling 771), 2026-12-11."""
    gates = data.get('gates', [])
    read = set()
    for c in data['cells']:
        for ln in c.links:
            if ln and ln[0] == nm.K_GATE:
                t = cell_tag(geo, ln[1]) or cell_tag(geo, c)
                if t:
                    read.add(t)
    return gates + sorted(read - set(gates))


X_BY_FLOOR = 1 << 24       # type flag: the door is open when its floor is within 16 of the record's height (NV_XFAR)
X_CROSS = 1 << 25          # type flag: the switch is a line walked over: the bot walks from the stand to the aim point
X_FIT = 1 << 26            # type flag: a polyobject door of two-sided lines: open when a spot fits on its shut leaf
X_HAND = 1 << 27           # type flag: a door used by hand is on the link too (the walker uses it once the record reads open)
TELE_REACH = 96            # a cell this near a teleport line (along its link) may take it
SWITCH_STEPS = 64          # cells a bot walks at most between a door and the switch that works it
SWITCH_SPOTS = 2           # stand points looked at per use line and storey
POLY_BESIDE = 56.0         # a polyobject door's stand point this near a link's cell is used from that cell
POLY_BESIDE_STEPS = 4      # ... when every stand point reached the usual way is more steps away than this
RING_DETOUR = 4           # a ring's switch whose way round is longer than the way through by more is not used
BOT_SPEED = 8.0            # units a tic a bot makes at least on a clear way (measured: median 9.6)
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]   # 0 east, counter-clockwise
NO_ROUTE = 0xFFFF


class Cell:
    __slots__ = ('id', 'gx', 'gy', 'x', 'y', 'z', 's', 'links', 'region', 'local', 'flags', 'col_index', 'mtag', 'gtag',
                 'crouch', 'cdirs', 'small', 'ndirs', 'brink')

    def __init__(self, gx: int, gy: int, x: float, y: float, z: float, s: int) -> None:
        self.gx, self.gy, self.x, self.y, self.z, self.s = gx, gy, x, y, z, s
        self.links: list[tuple[int, int] | None] = [None] * 8   # (kind, cell id)
        self.region = -1
        self.local = -1
        self.flags = 0
        self.id = -1
        self.col_index = 0
        self.mtag = 0          # sector tag of a door or gate one of its links crosses (the walker checks it is open)
        self.gtag = 0          # tag of the gate one of its links crosses: such cells are regions of their own
        self.crouch = False    # only a crouched body fits here (nm.CROUCH_H): the walker crouches on it
        self.cdirs = 0         # bit d: the link in direction d is walked crouched (a low lintel, a duct)
        self.small = False     # the crouched way here, or a crouched link out, fits a radius-16 body only (not the Berserker)
        self.ndirs = 0         # bit d: the link in direction d fits a standing radius-16 body only (NAV-DATA-BACKLOG item 3)
        self.brink = False     # the point lies within BRINK_ROOM of the edge of a deep drop (no other point of its column is clearer)


F_WATER, F_DOOR, F_LIFT, F_DAMAGE, F_AVOID, F_GATE = 1, 2, 4, 8, 16, 32


def candidates() -> list[tuple[int, int]]:
    pts = [(32, 32)] + sorted(((a, b) for a in (8, 24, 40, 56) for b in (8, 24, 40, 56)),
                              key=lambda p: (p[0] - 32) ** 2 + (p[1] - 32) ** 2)
    return pts


LEDGE_CLEAR = nm.PLAYER_R + 8.0   # a cell's point stays this far from the edge of a floor more than a jump below
# A cell whose point is still this near such an edge (its column holds only a sliver of the floor: TARNHILL's walkway
# at y 9656, on the edge line of the pit at (-1741, 9615)) is a brink: the walker crosses it with care (navwalk
# NW_S_BRINK) and the in-region tables count a step into it as BRINK_STEPS more, so a row beside it is taken. A Hunter
# walked that row at a run, drifted 17 units off it and fell into the pit, which has no way back (2026-12-10).
# 16 (a body's radius: a body stood on the point overhangs the drop): TARNHILL's cell 200, the middle of a ledge 16
# wide with a 120-unit drop 8 west of its point (the 8-unit probe lands on the edge line), was not one, and seekers
# coasted off it onto a lip with no cells (2026-12-10).
BRINK_ROOM = 16.0
BRINK_STEPS = 2


def ledge_room(geo: nm.Geometry, x: float, y: float, z: float) -> float:
    """How far from (x, y) the nearest floor more than a jump below z lies, in steps of 8 to LEDGE_CLEAR (sampled
    in eight directions); LEDGE_CLEAR + 8 when there is none that near."""
    r = 8.0
    while r <= LEDGE_CLEAR:
        for k in range(8):
            a = k * math.pi / 4
            s, sol, _ = geo.column_at(x + r * math.cos(a), y + r * math.sin(a))
            if s < 0:
                continue
            top, _ = geo.floor_under(sol, z + nm.STEP)
            if top < z - geo.jump:
                return r
        r += 8.0
    return LEDGE_CLEAR + 8.0


def fine_candidates() -> list[tuple[int, int]]:
    """The points tried in a column where a floor is seen but the body stands on it at none of the first points (a
    passage barely wider than the body that runs between their lines): every 8 units, then every 4."""
    first = set(candidates())

    def key(p: tuple[int, int]) -> int:
        return (p[0] - 32) ** 2 + (p[1] - 32) ** 2
    p8 = sorted(((a, b) for a in range(0, GRID, 8) for b in range(0, GRID, 8) if (a, b) not in first), key=key)
    p4 = sorted(((a, b) for a in range(0, GRID, 4) for b in range(0, GRID, 4) if a % 8 or b % 8), key=key)
    return p8 + p4


JOIN_STEP = 4              # lattice of the bent ways looked for between two cells with no straight link
JOIN_RISE = 64.0           # such cells' heights differ by at most this
JOIN_SPOTS = 24            # points of a cell's own floor tried for a link to or from a lift


def lattice_way(geo: nm.Geometry, c: 'Cell', n: 'Cell') -> list[tuple[float, float, float]] | None:
    """The shortest way a body walks from cell c's point to cell n's inside their two columns, on a lattice of
    JOIN_STEP units: at every point the body fits (the exact test) on a floor within a step of the last one. None when
    there is none. The points are (x, y, z)."""
    x0 = geo.x0 + min(c.gx, n.gx) * GRID
    x1 = geo.x0 + (max(c.gx, n.gx) + 1) * GRID
    y0 = geo.y0 + min(c.gy, n.gy) * GRID
    y1 = geo.y0 + (max(c.gy, n.gy) + 1) * GRID
    start, goal = (c.x, c.y), (n.x, n.y)
    dist = {start: 0.0}
    zat = {start: c.z}
    prev: dict = {}
    heap = [(math.dist(start, goal), 0.0, start)]
    while heap:
        _, d, at = heapq.heappop(heap)
        if d > dist[at]:
            continue
        if at == goal:
            if abs(zat[at] - n.z) > 2.0:
                return None
            way = [at]
            while way[-1] in prev:
                way.append(prev[way[-1]])
            return [(x, y, zat[(x, y)]) for x, y in reversed(way)]
        z = zat[at]
        for dx in (-JOIN_STEP, 0, JOIN_STEP):
            for dy in (-JOIN_STEP, 0, JOIN_STEP):
                x, y = at[0] + dx, at[1] + dy
                if (not dx and not dy) or not (x0 <= x < x1 and y0 <= y < y1):
                    continue
                nd = d + (5.657 if dx and dy else 4.0)
                if nd >= dist.get((x, y), nm.INF):
                    continue
                s, sol, _ = geo.column_at(x, y)
                if s < 0 or s in geo.ctrl or geo.mover.get(s, {}).get('kind') == 'avoid':
                    continue
                top, above = geo.floor_under(sol, z + nm.STEP)
                if top == -nm.INF or above - max(z, top) < nm.PLAYER_H - 0.01 or z - top > nm.STEP:
                    continue
                if not geo.body_ok(x, y, top):
                    continue
                dist[(x, y)] = nd
                zat[(x, y)] = top
                prev[(x, y)] = at
                heapq.heappush(heap, (nd + math.dist((x, y), goal), nd, (x, y)))
    return None


def join_compartments(geo: nm.Geometry, cols: dict, allc: list, relink, log: list[str]) -> None:
    """Cells re-sited so that two compartments a body walks between are joined by a link.

    A link is a straight walk between the points of two cells in neighbouring columns. Through a passage barely wider
    than the body (a doorway cut diagonally, a door frame on the line between two columns) the straight line between
    the two points does not fit although the body walks from one to the other round a bend. For two such cells in
    different compartments the bent way is looked for (lattice_way) and each cell may move to a point of it in its
    own column, so that the piece between them is straight. A cell only moves where it keeps its other links, or
    loses none but to a neighbour that one of its kept neighbours still links to."""
    t0 = time.monotonic()
    parent: dict[int, int] = {id(c): id(c) for c in allc}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # The full body's pass groups cells by full-body links only: counted, a narrow link (radius 16) made the two sides
    # of a doorway one group, the pass never re-sited the doorway cell onto the Berserker's way, and relink left him a
    # narrow link only (TARNHILL's prison-town doorway at (-1460, 5116), 2026-12-10). The radius-16 pass counts all.
    wide_only = [True]

    def union_links(c: 'Cell') -> None:
        # joined: a link each way (a drop alone joins nothing: the way back is what is looked for)
        for d, ln in enumerate(c.links):
            if not ln or ln[0] == nm.K_AVOID or (wide_only[0] and c.ndirs >> d & 1):
                continue
            n = ln[1]
            if any(bk and bk[1] is c and bk[0] != nm.K_AVOID and not (wide_only[0] and n.ndirs >> e & 1)
                   for e, bk in enumerate(n.links)):
                parent[find(id(c))] = find(id(n))

    def around(c: 'Cell') -> list:
        return [o for dx, dy in DIRS for o in cols.get((c.gx + dx, c.gy + dy), ())]

    def linked(a: 'Cell', b: 'Cell') -> tuple[bool, bool]:
        return (any(ln and ln[1] is b and ln[0] != nm.K_AVOID for ln in a.links),
                any(ln and ln[1] is a and ln[0] != nm.K_AVOID for ln in b.links))

    def passes(xa, ya, za, xb, yb, zb) -> bool:
        r = geo.walk(xa, ya, za, xb, yb, zb)
        return r is not None and r[0] != nm.K_AVOID

    def keeps(c: 'Cell', at: tuple[float, float, float], other: 'Cell') -> bool:
        # would cell c, moved to `at`, keep its links (but the one to / from `other`, which is being made)?
        if (c.x, c.y) == at[:2]:
            return True
        s = geo.sector_at(at[0], at[1])
        if s < 0 or (s != c.s and geo.mover.get(s)):
            return False                           # never onto a door, a lift or a gate it does not stand on already
        kept, lost = [], []
        for o in around(c):
            if o is other:
                continue
            out, back = linked(c, o)
            if not out and not back:
                continue
            ok = (not out or passes(at[0], at[1], at[2], o.x, o.y, o.z)) and \
                 (not back or passes(o.x, o.y, o.z, at[0], at[1], at[2]))
            (kept if ok else lost).append(o)
        for o in lost:
            if not any(all(linked(o, k)) for k in kept):
                return False
        return True

    def square_to(c: 'Cell', p: tuple) -> list[tuple[float, float, float]]:
        # the points of c's column on its own row or column line level with p, where its body stands on c's floor
        out = []
        for x, y in ((c.x, p[1]), (p[0], c.y)):
            if (x, y) == (c.x, c.y) or int((x - geo.x0) // GRID) != c.gx or int((y - geo.y0) // GRID) != c.gy:
                continue
            s, sol, _ = geo.column_at(x, y)
            if s < 0 or s in geo.ctrl:
                continue
            top, _above = geo.floor_under(sol, c.z + nm.STEP)
            if abs(top - c.z) <= nm.STEP and geo.body_ok(x, y, top):
                out.append((x, y, top))
        return out

    for c in allc:
        union_links(c)
    before = len({find(id(c)) for c in allc})
    tried = moved = joined = njoined = 0

    def body_of(narrow: bool):
        # the second pass looks for the way of a standing radius-16 body (every class but the Berserker): a doorway
        # it alone fits (DEATHROW's prison cells, 51-unit diagonal doors). The cells' other links are kept for that
        # body too (keeps); relink then marks the links only it passes narrow.
        return geo.crouch(nm.SMALL_R, nm.STAND_H) if narrow else contextlib.nullcontext()
    for narrow in (False, True):
        if narrow:
            wide_only[0] = False
            for c in allc:
                union_links(c)
        for c in allc:
            for dx, dy in DIRS:
                for n in cols.get((c.gx + dx, c.gy + dy), ()):
                    if abs(n.z - c.z) > JOIN_RISE or find(id(c)) == find(id(n)):
                        continue
                    tried += 1
                    with body_of(narrow):
                        way = lattice_way(geo, c, n)
                    if way is None:
                        continue
                    mine = [p for p in way if int((p[0] - geo.x0) // GRID) == c.gx and int((p[1] - geo.y0) // GRID) == c.gy]
                    theirs = [p for p in way if int((p[0] - geo.x0) // GRID) == n.gx and int((p[1] - geo.y0) // GRID) == n.gy]
                    if len(mine) + len(theirs) < len(way):
                        continue                       # the way leaves the two columns: no straight piece joins them
                    theirs.reverse()                   # nearest to n's own point first
                    pairs = [(mine[i], theirs[j]) for _, i, j in
                             sorted(((i + j, i, j) for i in range(len(mine)) for j in range(len(theirs))))]
                    # then a point of each column straight across from the other's way point, on a line through the
                    # cell's own point: a doorway on the line between two rows is met by a cell that moves straight
                    # to it, where a move onto the way's own points (round the bend) cost its other links (TARNHILL's
                    # rooms at (-3360, 4120) and (-3360, 6456): door 16 wide across y 4160, 2026-12-11)
                    pairs += [(a, b) for b in theirs for a in square_to(c, b)] + [(a, b) for a in mine for b in square_to(n, a)]
                    done = False
                    for a, b in pairs:
                        with body_of(narrow):
                            ok = passes(*a, *b) and passes(*b, *a)
                        if not ok:
                            continue
                        # (in the radius-16 pass the moved cells' other links are kept for that body too: tested with
                        # the full body, the cells beside DEATHROW's diagonal cell doors (tags 361, 363: 50.9 wide
                        # across the diagonal, a radius-24 box needs 67.9) lost a link at every move and room 23's 8
                        # cells stayed cut off. relink marks what only the small body passes narrow, 2026-12-11)
                        with body_of(narrow):
                            kept = keeps(c, a, n) and keeps(n, b, c)
                        if not kept:
                            continue
                        for cell, at in ((c, a), (n, b)):
                            if (cell.x, cell.y) != at[:2]:
                                cell.x, cell.y, cell.z = at
                                cell.s = geo.sector_at(at[0], at[1])
                                moved += 1
                        for cell in {id(o): o for o in [c, n] + around(c) + around(n)}.values():
                            relink(cell)
                            union_links(cell)
                        done = True
                        break
                    if done:
                        joined += 1
                        njoined += narrow
    # Either side of a lift's travel (one cell on the lift, the other on the floor it goes to): the lift is in walk(),
    # not in the bent way. The two cells' points are tried over their own floors for a straight link.
    def on_lift(c: 'Cell') -> bool:
        return geo.mover.get(c.s, {}).get('kind') == 'lift'

    def spots(c: 'Cell') -> list[tuple[float, float, float]]:
        out = [(0.0, (c.x, c.y, c.z))]
        bx, by = geo.x0 + c.gx * GRID, geo.y0 + c.gy * GRID
        for ox in range(0, GRID, 8):
            for oy in range(0, GRID, 8):
                x, y = bx + ox, by + oy
                if (x, y) == (c.x, c.y) or geo.sector_at(x, y) != c.s:
                    continue
                _, sol, _ = geo.column_at(x, y)
                top, above = geo.floor_under(sol, c.z + nm.STEP)
                if abs(top - c.z) > 2.0 or above - top < nm.PLAYER_H or not geo.body_ok(x, y, top):
                    continue
                if passes(c.x, c.y, c.z, x, y, top) and passes(x, y, top, c.x, c.y, c.z):
                    out.append((math.dist((x, y), (c.x, c.y)), (x, y, top)))
        out.sort()
        return [p for _, p in out[:JOIN_SPOTS]]

    ltried = ljoined = 0
    for c in allc:
        if not on_lift(c):
            continue
        lm = geo.mover[c.s]
        for dx, dy in DIRS:
            for n in cols.get((c.gx + dx, c.gy + dy), ()):
                if on_lift(n) or find(id(c)) == find(id(n)) or abs(n.z - c.z) > lm['high'] - lm['low'] + nm.STEP:
                    continue
                ltried += 1
                mine, theirs = spots(c), spots(n)
                done = False
                # a pair of points with a link each way first, then one with a link one way
                order = sorted((i + j, i, j) for i in range(len(mine)) for j in range(len(theirs)))
                ways = {(i, j): (passes(*mine[i], *theirs[j]), passes(*theirs[j], *mine[i])) for _, i, j in order}
                order.sort(key=lambda e: (not all(ways[e[1:]]), e))
                for _, i, j in order:
                    a, b = mine[i], theirs[j]
                    if not any(ways[(i, j)]):
                        continue
                    if not (keeps(c, a, n) and keeps(n, b, c)):
                        continue
                    for cell, at in ((c, a), (n, b)):
                        if (cell.x, cell.y) != at[:2]:
                            cell.x, cell.y, cell.z = at
                            moved += 1
                    for cell in {id(o): o for o in [c, n] + around(c) + around(n)}.values():
                        relink(cell)
                        union_links(cell)
                    done = True
                    break
                ljoined += done
    after = len({find(id(c)) for c in allc})
    log.append(f'compartments joined by re-sited cells: {tried} pairs of facing cells in different compartments, '
               f'{joined} joined ({njoined} by a radius-16 body only); {ltried} pairs either side of a lift\'s travel, {ljoined} joined ({moved} cells moved '
               f'in all); groups of linked cells {before} -> {after} ({time.monotonic() - t0:.1f} s)')


def build(geo: nm.Geometry, log: list[str]) -> dict:
    m = geo.m
    t0 = time.monotonic()
    cols: dict[tuple[int, int], list[Cell]] = {}
    cand, fine = candidates(), fine_candidates()
    nfine = ncrouch = 0

    def stands(rad: float, x: float, y: float, z: float) -> bool:
        # The same body standing fits here: the place is narrow, not low (a doorway 48 wide, where only a radius-16
        # body passes, is NAV-DATA-BACKLOG item 3, not a crouch).
        with geo.crouch(rad, nm.STAND_H):
            _, sol, _ = geo.column_at(x, y)
            return any(abs(z - zz) < 0.5 for zz in geo.standable(sol)) and geo.body_ok(x, y, z)
    for gy in range(geo.gh):
        for gx in range(geo.gw):
            here: list[Cell] = []
            missed: list[float] = []            # floors seen at a point where the body does not fit
            for pts in (cand, fine):
                for ox, oy in pts:
                    x, y = geo.x0 + gx * GRID + ox, geo.y0 + gy * GRID + oy
                    s, sol, _ = geo.column_at(x, y)
                    if s < 0 or s in geo.ctrl:
                        continue
                    for z in geo.standable(sol):
                        if any(abs(z - c.z) <= nm.STEP for c in here):
                            continue
                        if not geo.body_ok(x, y, z):
                            missed.append(z)
                            continue
                        here.append(Cell(gx, gy, x, y, z, s))
                        nfine += pts is fine
                if all(any(abs(z - c.z) <= nm.STEP for c in here) for z in missed):
                    break                       # every floor seen has its cell: the finer points are not needed
            # Floors with room for a crouched body only (a duct, a cave under a low roof): a cell the walker crouches
            # on. Tried after the standing pass, at floors it left without a cell.
            # A crouched Berserker first, then a crouched radius-16 body (a duct 36 wide: DEATHROW's sectors 221, 222).
            for rad in (nm.STAND_R, nm.SMALL_R):
                low_missed: list[float] = []
                with geo.crouch(rad):
                    for pts in (cand, fine):
                        for ox, oy in pts:
                            x, y = geo.x0 + gx * GRID + ox, geo.y0 + gy * GRID + oy
                            s, sol, _ = geo.column_at(x, y)
                            if s < 0 or s in geo.ctrl:
                                continue
                            for z in geo.standable(sol):
                                if any(abs(z - c.z) <= nm.STEP for c in here):
                                    continue
                                if not geo.body_ok(x, y, z):
                                    low_missed.append(z)
                                elif not stands(rad, x, y, z):
                                    c = Cell(gx, gy, x, y, z, s)
                                    c.crouch = True
                                    c.small = rad < nm.STAND_R
                                    here.append(c)
                                    ncrouch += 1
                                    nfine += pts is fine
                        if all(any(abs(z - c.z) <= nm.STEP for c in here) for z in low_missed):
                            break
                if not low_missed:
                    break
            if here:
                here.sort(key=lambda c: c.z)
                cols[(gx, gy)] = here
    t1 = time.monotonic()
    allc = [c for v in cols.values() for c in v]
    log.append(f'candidate cells {len(allc)} in {len(cols)} columns, {nfine} of them at a finer point where the body '
               f'stands at none of the first, {ncrouch} with room for a crouched body only ({t1 - t0:.1f} s)')
    # A point within a body and a margin of an edge over a floor too deep to climb back (a river bed, a pit) moves to
    # another point of its column on the same floor clear of that edge: a bot steered to a point on the edge line
    # slid over it at a corner and was trapped (TARNHILL's river bank, x 1008, 2026-12-09).
    ledge_moved = 0
    for c in allc:
        room = ledge_room(geo, c.x, c.y, c.z)
        if room > LEDGE_CLEAR or c.crouch:
            continue
        best = None                                 # the candidate with the most room (the nearer the middle, first)
        for ox, oy in cand:
            x, y = geo.x0 + c.gx * GRID + ox, geo.y0 + c.gy * GRID + oy
            s, sol, _ = geo.column_at(x, y)
            if s < 0 or s in geo.ctrl:
                continue
            if not any(abs(z - c.z) < 0.5 for z in geo.standable(sol)):
                continue
            if not geo.body_ok(x, y, c.z):
                continue
            r = ledge_room(geo, x, y, c.z)
            if r > room and (best is None or r > best[0]):
                best = (r, x, y, s)
        if best:
            c.x, c.y, c.s = best[1], best[2], best[3]
            ledge_moved += 1
    log.append(f'cells moved off the edge of a deep drop: {ledge_moved}')
    xmov: dict[tuple[int, int], set] = {}       # (id(cell), direction) of a switch link -> the mover sectors it crosses
    glink: dict[tuple[int, int], int] = {}      # (id(cell), direction) of a gate link -> the gate's tag
    gmulti = [0]
    lift_miss = [0]
    lift_top_miss = [0]
    lift_off: set = set()     # (id(cell), direction): relink runs again for moved cells

    def relink(c: Cell) -> None:
        # the links out of cell c, worked out (again, after a cell was moved)
        c.mtag = c.gtag = 0
        c.cdirs = 0
        c.ndirs = 0
        c.small = c.crouch and c.small
        for d, (dx, dy) in enumerate(DIRS):
            c.links[d] = None
            xmov.pop((id(c), d), None)
            glink.pop((id(c), d), None)
            best = None
            for k, n in enumerate(cols.get((c.gx + dx, c.gy + dy), ())):
                if abs(n.z - c.z) > 1024:
                    continue
                r = geo.walk(c.x, c.y, c.z, n.x, n.y, n.z)
                if r is None:
                    continue
                kind = r[0]
                key = (KIND_RANK[kind], abs(n.z - c.z))
                # The submarine pool has a bottom cell and an interior cell in the same neighbour column. A
                # bottom-to-bottom walk normally wins the sole directional slot, pruning every swim entrance.
                # Keep the southward climb to the deck rim: it is the pool's open ascent. From that rim the
                # swimmer crosses the pool toward the interior; a bottom-to-bottom walk otherwise wins.
                if geo.m.name == 'DEATHROW' and kind == nm.K_SWIM and c.z < -300 \
                        and -260 < n.z < -120 and 2600 <= c.y <= 2850 and 300 <= c.x <= 1000 \
                        and n.y > c.y:
                    key = (-1, abs(n.z - c.z))
                if geo.m.name == 'DEATHROW' and c.z > -260 and c.z < -120 and n.z < -300 \
                        and 2600 <= c.y <= 2850 and 300 <= c.x <= 1000 and n.y < c.y:
                    key = (-1, abs(n.z - c.z))
                if best is None or key < best[0]:
                    best = (key, kind, n, k, r[1].get('movers', ()))
            if best is None:
                # Crouched: only walking, a step or a drop (a crouched body does not jump, p_user.cpp:3763-3765), and
                # only where a crouched body has room that a standing one has not, on the way or at either end.
                # A radius-16 body is tried where the Berserker's is not (the cell is marked small).
                for rad in (nm.STAND_R, nm.SMALL_R):
                    for k, n in enumerate(cols.get((c.gx + dx, c.gy + dy), ())):
                        if abs(n.z - c.z) > 1024 or not (c.crouch or n.crouch
                                                         or geo.low_on(c.x, c.y, n.x, n.y, max(c.z, n.z))):
                            continue
                        with geo.crouch(rad):
                            r = geo.walk(c.x, c.y, c.z, n.x, n.y, n.z)
                        if r is None or r[0] not in CROUCH_KINDS:
                            continue
                        if rad < nm.STAND_R:
                            with geo.crouch(rad, nm.STAND_H):
                                if geo.walk(c.x, c.y, c.z, n.x, n.y, n.z) is not None:
                                    continue        # narrow, not low: backlog item 3
                        key = (KIND_RANK[r[0]], abs(n.z - c.z))
                        if best is None or key < best[0]:
                            best = (key, r[0], n, k, r[1].get('movers', ()))
                    if best is not None:
                        c.cdirs |= 1 << d
                        c.small = c.small or rad < nm.STAND_R
                        break
            if best is None:
                # Narrow, not low: a standing radius-16 body (every class but the Berserker) passes where the
                # Berserker's does not. DEATHROW's prison cell doors are 51-unit diagonal slabs: a radius-24 box is 68
                # across that way, a radius-16 one 45 (cell 24 and the crawl cave behind it, 2026-12-09).
                for k, n in enumerate(cols.get((c.gx + dx, c.gy + dy), ())):
                    if abs(n.z - c.z) > 1024:
                        continue
                    with geo.crouch(nm.SMALL_R, nm.STAND_H):
                        r = geo.walk(c.x, c.y, c.z, n.x, n.y, n.z)
                    if r is None:
                        continue
                    key = (KIND_RANK[r[0]], abs(n.z - c.z))
                    if best is None or key < best[0]:
                        best = (key, r[0], n, k, r[1].get('movers', ()))
                if best is not None:
                    c.ndirs |= 1 << d
            if best is not None and best[1] == nm.K_DOOR \
                    and any(geo.mover.get(s, {}).get('low_top') for s in best[4] if s >= 0):
                # A door that opens lower than the tallest body (nav_map: low_top): crouched through. TARNHILL's door
                # 640 opens 60 high; a Terminator (64) stood 65 s against it upright (2026-12-10).
                c.cdirs |= 1 << d
            if best is not None and best[1] == nm.K_LIFT:
                # A lift called from below by use on its own face: the walker presses use toward the next cell, so the
                # way from here must meet one of the lift's use lines. TARNHILL's lift 681 has its use line on 32 of
                # its east face's 96 units; from cell 4473 the press met plain wall, and a seeker waited out the lift
                # wait, then again, 84 s (2026-12-10). Such a link is left out (avoid): the tables take one that meets it.
                lifts = [s for s in best[4] if s >= 0 and geo.mover.get(s, {}).get('kind') == 'lift'
                         and not geo.mover[s].get('sw') and geo.mover[s].get('lines')]
                if lifts and c.z < min(geo.mover[s]['high'] for s in lifts) - nm.STEP \
                        and not any(lift_use_meets(geo, c, best[2], s) for s in lifts):
                    best = (best[0], nm.K_AVOID, best[2], best[3], best[4])
                    lift_miss[0] += 1
                # The same from above, onto a lift that rests at its bottom (it rises when called, waits, and goes down
                # again): the bot at the top calls it with the same press. TARNHILL's lift 4001 is worked from the top only
                # by a wall switch out of reach; the press toward the lift met the back of its riser switch, which use
                # does not take from behind, and two seekers stood 65 s and 19 s at its top (acc16-s8t, -s8p, 2026-12-10).
                # (a lift worked from a switch too: its switch is used from on it, nl_via, not from the top)
                elif (tops := [s for s in best[4] if s >= 0 and geo.mover.get(s, {}).get('kind') == 'lift'
                               and geo.mover[s].get('sp') in (64, 65, 172)]) \
                        and c.z > max(geo.mover[s]['low'] for s in tops) + nm.STEP \
                        and not any(lift_use_meets(geo, c, best[2], s) for s in tops if geo.mover[s].get('lines')):
                    best = (best[0], nm.K_AVOID, best[2], best[3], best[4])
                    lift_top_miss[0] += 1
                # A lift link that climbs or drops with neither end on a lift (across a lift's corner to a cell beside
                # it): the walker rides a lift by its lift cells (navwalk nl_on_lift, nl_ride) and waits for one by the
                # floor at the next cell's point, which off the lift never moves. TARNHILL's lift 8009: the way from
                # cell 1476 went to 1581 beside the lift's top, and seekers stood facing it until the walk timed out
                # (Ferro 226 s, acc15-s8t, 2026-12-10). Left out: the tables take the way over the lift's own cells.
                elif abs(best[2].z - c.z) > nm.STEP and geo.mover.get(c.s, {}).get('kind') != 'lift' \
                        and geo.mover.get(best[2].s, {}).get('kind') != 'lift':
                    best = (best[0], nm.K_AVOID, best[2], best[3], best[4])
                    lift_off.add((id(c), d))
            if best is not None:
                c.links[d] = (best[1], best[2])
                if best[1] in RECORD_KINDS:
                    xmov[(id(c), d)] = best[4]
                if best[1] == nm.K_GATE:
                    tags = {geo.mover[s].get('tag') or geo.m.sectors[s]['tag'] for s in best[4]
                            if s >= 0 and geo.mover.get(s, {}).get('kind') == 'gate'}
                    if len(tags) == 1:
                        glink[(id(c), d)] = tags.pop()
                        c.gtag = c.gtag or glink[(id(c), d)]
                    else:
                        c.links[d] = (nm.K_AVOID, best[2])      # across two gates at once: no single gate to ask
                        gmulti[0] += 1
                if best[1] in (nm.K_DOOR, nm.K_GATE) and not c.mtag:
                    for s in best[4]:
                        mv = geo.mover.get(s, {})
                        if mv.get('kind') in ('door', 'gate'):
                            c.mtag = 0 if blind_door(geo, s) else mv.get('tag') or geo.m.sectors[s]['tag']
                            break
    for c in allc:
        relink(c)
    join_compartments(geo, cols, allc, relink, log)
    # A ground link the Berserker passes only on its exact line, both sides tight (TARNHILL's river channel at
    # (-1674, 8200..8248), 48 wide between a bank and a pier's point: a Berserker stood there 52 s, 180 stuck checks,
    # 2026-12-10). His line shifted WIDE_MARGIN either way fails: narrow for him (the tables weigh it, he goes round or
    # treats it as no way). One side tight only (a wall beside the way, a corner) is the walker's to handle: on a stuck
    # check it moves its line to the other side. Marked after the joins: no cell moves for it, no link is lost.
    tight = []
    for c in allc:
        for d, ln in enumerate(c.links):
            if not ln or ln[0] not in (nm.K_WALK, nm.K_STEP) or (c.ndirs | c.cdirs) >> d & 1:
                continue
            n = ln[1]
            dl = math.hypot(n.x - c.x, n.y - c.y) or 1.0
            ox, oy = -(n.y - c.y) / dl * WIDE_MARGIN, (n.x - c.x) / dl * WIDE_MARGIN
            if geo.walk(c.x + ox, c.y + oy, c.z, n.x + ox, n.y + oy, n.z) is None \
                    and geo.walk(c.x - ox, c.y - oy, c.z, n.x - ox, n.y - oy, n.z) is None:
                c.ndirs |= 1 << d
                tight.append((c, d, n))
    # Only where he has a way round: the slot at (1816, 6232) is the one way between TARNHILL's west and the lift by
    # the Power Station at this level, and marked narrow it made every place past it "no way" for him (a Berserker
    # stood 46 s at (1634, 6463) and refused 208 walks, 2026-12-10). A tight link with no fitting way of at most
    # TIGHT_DETOUR cells between the ends of its passage stays a plain link: he walks its line (it fits there). The ends
    # of a passage of several tight links are the first cells either side with a fitting link of their own: the river
    # channel's middle cell 6437 has none, and its ends 6436 / 6438 have a 13-cell way round (it stays narrow).
    tset = {(id(c), d) for c, d, n in tight}
    fit_in = {id(ln[1]) for c in allc for d, ln in enumerate(c.links)
              if ln and ln[0] != nm.K_AVOID and not (c.ndirs | c.cdirs) >> d & 1}

    def ends(x) -> list:
        found, seen, edge = {}, {id(x)}, [x]
        for _ in range(TIGHT_DETOUR):
            nxt = []
            for y in edge:
                # (an end is entered and left by fitting links: 6437 is left by one, entered only by tight ones)
                if id(y) in fit_in and any(ln and ln[0] != nm.K_AVOID and not (y.ndirs | y.cdirs) >> d & 1
                                           for d, ln in enumerate(y.links)):
                    found[id(y)] = y
                    continue
                for d, ln in enumerate(y.links):
                    if ln and (id(y), d) in tset and id(ln[1]) not in seen:
                        seen.add(id(ln[1]))
                        nxt.append(ln[1])
            edge = nxt
        return list(found.values())

    def round_way(c, n) -> bool:
        a_s, b_s = ends(c), ends(n)
        return bool(a_s and b_s) and all(a is b or fit_way(a, b, TIGHT_DETOUR) for a in a_s for b in b_s)

    round_ = [round_way(c, n) for c, d, n in tight]      # every tight link still narrow while asked
    kept = sum(round_)
    for (c, d, n), ok in zip(tight, round_):
        if not ok:
            c.ndirs &= ~(1 << d)
    log.append(f'tight: {len(tight)} ground links the Berserker passes only on the exact line (both sides); '
               f'{kept} with a way round of at most {TIGHT_DETOUR} cells marked narrow')
    if gmulti[0]:
        log.append(f'links across gates of two tags: {gmulti[0]}, avoided')
    if lift_miss[0]:
        log.append(f'lift links from below whose use press meets no use line of the lift: {lift_miss[0]}, avoided')
    if lift_top_miss[0]:
        log.append(f'lift links from above whose use press meets no use line of the lift: {lift_top_miss[0]}, avoided')
    if lift_off:
        log.append(f'lift links up or down with neither end on the lift: {len(lift_off)}, avoided')
    trec = tele_links(geo, cols, allc, xmov, log)
    t2 = time.monotonic()
    log.append(f'links tested ({t2 - t1:.1f} s)')
    # starts and reachability
    starts = []
    for t in m.things:
        if t['type'] not in nm.START_TYPES:
            continue
        gx, gy = int((t['x'] - geo.x0) // GRID), int((t['y'] - geo.y0) // GRID)
        s = geo.sector_at(t['x'], t['y'])
        fz = nm.plane_z(geo.fpl[s], t['x'], t['y']) if s >= 0 else 0.0
        best = None
        for ddx in (0, -1, 1):
            for ddy in (0, -1, 1):
                for n in cols.get((gx + ddx, gy + ddy), ()):
                    dz = min(abs(n.z - (fz + t['z'])), abs(n.z - t['z']))
                    key = (dz > 32, abs(ddx) + abs(ddy), dz)
                    if best is None or key < best[0]:
                        best = (key, n)
        if best is not None:
            starts.append(best[1])
    xrec = switch_links(geo, cols, starts, xmov, log)
    xrec.update(trec)
    seen = set(id(c) for c in starts)
    stack = list(starts)
    while stack:
        c = stack.pop()
        for ln in c.links:
            if ln and ln[0] != nm.K_AVOID and id(ln[1]) not in seen:
                seen.add(id(ln[1]))
                stack.append(ln[1])
    # A place with no way back to any start (a pit a body drops into and never leaves) is not entered: the links
    # into it are avoided, and what is then out of reach is left out of the data.
    rev = collections.defaultdict(list)
    for c in allc:
        if id(c) in seen:
            for ln in c.links:
                if ln and ln[0] != nm.K_AVOID:
                    rev[id(ln[1])].append(c)
    back = set(id(c) for c in starts)
    stack = list(starts)
    while stack:
        c = stack.pop()
        for p in rev[id(c)]:
            if id(p) not in back:
                back.add(id(p))
                stack.append(p)
    traps = 0
    for c in allc:
        if id(c) in back:
            for d, ln in enumerate(c.links):
                if ln and ln[0] != nm.K_AVOID and id(ln[1]) not in back:
                    c.links[d] = (nm.K_AVOID, ln[1])
                    traps += 1
    if traps:
        log.append(f'links into places with no way back to a start (pits): {traps}, avoided; {len(seen) - len(back)} '
                   f'cells there left out')
        seen = back
    cells = [c for c in allc if id(c) in seen]
    log.append(f'starts {len(starts)} -> reachable cells {len(cells)} of {len(allc)}')
    for i, c in enumerate(cells):
        c.id = i
    keep = set(id(c) for c in cells)
    for c in cells:
        c.links = [ln if ln and id(ln[1]) in keep else None for ln in c.links]
        mv = geo.mover.get(c.s)
        if mv:
            c.flags |= {'door': F_DOOR, 'lift': F_LIFT, 'gate': F_GATE, 'avoid': F_AVOID}[mv['kind']]
        if geo.avoid_zones and geo.avoid_at(c.x, c.y):
            c.flags |= F_AVOID
        sec = m.sectors[c.s]
        if sec['damage'] > 0 or (sec['special'] & 0xff) in (68, 69, 71, 75, 80, 82, 83, 84, 85, 104, 105, 115, 116):
            c.flags |= F_DAMAGE
        _, _, wat = geo.column_at(c.x, c.y)
        if any(wb - nm.STEP <= c.z < wt for wb, wt in wat):
            c.flags |= F_WATER
    for key, v in cols.items():
        cols[key] = [c for c in v if id(c) in keep]
        for k, c in enumerate(cols[key]):
            c.col_index = k
    deep = 0
    for c in cells:
        for d, ln in enumerate(c.links):
            if ln and ln[0] != nm.K_TELE and ln[1].col_index > 3:      # 2 bits name the storey in the neighbour's column
                c.links[d] = None
                deep += 1
    if deep:
        log.append(f'links to a 5th or higher storey of a column dropped: {deep}')
    # back-reachability: cells from which a start can be reached (the rest are one-way pockets)
    rev = collections.defaultdict(list)
    for c in cells:
        for ln in c.links:
            if ln and ln[0] != nm.K_AVOID:
                rev[ln[1].id].append(c)
    back = set(c.id for c in starts if c.id >= 0)
    stack = [c for c in starts if c.id >= 0]
    while stack:
        c = stack.pop()
        for p in rev[c.id]:
            if p.id not in back:
                back.add(p.id)
                stack.append(p)
    for c in cells:
        c.brink = ledge_room(geo, c.x, c.y, c.z) <= BRINK_ROOM
    log.append(f'brink cells (point within {BRINK_ROOM:g} of a deep drop): {sum(c.brink for c in cells)}')
    # regions: grown over two-way links, never across a mover's edge, a water edge or the edge of damaging floor
    # (a region is all damaging or not at all, so the route table can price hurting floor)
    def rkey(c: Cell) -> tuple:
        mv = geo.mover.get(c.s)
        return (c.s if mv else -1, bool(c.flags & F_WATER), c.id in back, c.gtag, bool(c.flags & F_DAMAGE))

    def two_way(c: Cell, d: int) -> Cell | None:
        ln = c.links[d]
        if not ln or ln[0] not in TWO_WAY:
            return None
        n = ln[1]
        bk = n.links[(d + 4) % 8]
        # (and never over a link the Berserker does not fit: every region is then one place for him, and the walker
        # routes a wide body over the region edges he fits (NG_NARROW) with no way of his own to work out inside one)
        if bk and bk[1] is c and bk[0] in TWO_WAY and wide_fits(c, d, n) and wide_fits(n, (d + 4) % 8, c):
            return n
        return None

    regions: list[list[Cell]] = []
    order = sorted(cells, key=lambda c: (c.gy, c.gx, c.z))
    for seed in order:
        if seed.region >= 0:
            continue
        rid = len(regions)
        k = rkey(seed)
        members = [seed]
        seed.region = rid
        q = collections.deque([seed])
        while q and len(members) < REGION_MAX:
            c = q.popleft()
            for d in (0, 2, 4, 6, 1, 3, 5, 7):
                n = two_way(c, d)
                if n is None or n.region >= 0 or rkey(n) != k:
                    continue
                n.region = rid
                members.append(n)
                q.append(n)
                if len(members) >= REGION_MAX:
                    break
        regions.append(members)
    # a region must be strongly connected over its own links: split off what its seed cannot reach both ways
    # (growth over two-way links makes that true already; checked here)
    for r, mem in enumerate(regions):
        for i, c in enumerate(mem):
            c.local = i
    R = len(regions)
    t3 = time.monotonic()
    log.append(f'regions {R} (at most {REGION_MAX} cells) ({t3 - t2:.1f} s)')
    log.append(f'damaging floor: {sum(1 for c in cells if c.flags & F_DAMAGE)} cells in '
               f'{sum(1 for mem in regions if mem[0].flags & F_DAMAGE)} regions (route cost + {DAMAGE_PENALTY} each)')
    # region graph
    cent = [(sum(c.x for c in mem) / len(mem), sum(c.y for c in mem) / len(mem), sum(c.z for c in mem) / len(mem))
            for mem in regions]
    # Gates: an edge between two regions all of whose links cross one gate depends on that gate (the walker leaves
    # it out while the gate is shut). Where a free link joins the same two regions the gate links are not used.
    egate: dict[tuple[int, int], set] = collections.defaultdict(set)
    efree: set = set()
    inside = 0
    for c in cells:
        for d, ln in enumerate(c.links):
            if not ln or ln[0] == nm.K_AVOID:
                continue
            a, b = c.region, ln[1].region
            if ln[0] == nm.K_GATE:
                if a == b:
                    inside += 1
                else:
                    egate[(a, b)].add(glink[(id(c), d)])
            elif a != b:
                efree.add((a, b))
    gate_of: dict[tuple[int, int], int] = {}
    gdrop = 0
    for (a, b), tags in egate.items():
        if (a, b) in efree:
            continue
        gate_of[(a, b)] = min(tags)
    for c in cells:
        for d, ln in enumerate(c.links):
            if ln and ln[0] == nm.K_GATE and c.region != ln[1].region:
                k = (c.region, ln[1].region)
                if k in gate_of and glink[(id(c), d)] != gate_of[k]:
                    c.links[d] = (nm.K_AVOID, ln[1])           # a second gate between the same two regions
                    gdrop += 1
    gates = sorted(set(gate_of.values()))
    if glink:
        log.append(f'gates: {len(set(glink.values()))} tags on gate links, {len(gates)} on region edges '
                   f'({len(gate_of)} edges depend on a gate); gate links inside a region {inside}, '
                   f'beside a free link {sum(1 for k in egate if k in efree)} region pairs, second-gate links avoided {gdrop}')
    edges = collections.defaultdict(dict)      # r -> {n: cost}
    for c in cells:
        for d, ln in enumerate(c.links):
            if not ln or ln[0] == nm.K_AVOID:
                continue
            a, b = c.region, ln[1].region
            if a == b:
                continue
            if ln[0] == nm.K_GATE and (a, b) in efree:
                continue
            ca, cb = cent[a], cent[b]
            cost = (0.0 if ln[0] == nm.K_TELE else math.dist(ca, cb)) + PENALTY[ln[0]]
            if c.ndirs >> d & 1:
                cost += NARROW_PENALTY
            if ln[1].flags & F_DAMAGE:
                cost += DAMAGE_PENALTY
            if b not in edges[a] or cost < edges[a][b]:
                edges[a][b] = cost
    nbrs = [sorted(edges[r]) for r in range(R)]
    maxn = max((len(v) for v in nbrs), default=0)
    slots_per_int = 10
    S = max(1, (maxn + slots_per_int - 1) // slots_per_int)
    # next hop: one Dijkstra per destination over the reversed graph
    redges = collections.defaultdict(list)
    for a, bs in edges.items():
        for b, w in bs.items():
            redges[b].append((a, w))
    nxt = [[NO_ROUTE] * R for _ in range(R)]
    unreach = 0
    for T in range(R):
        dist = {T: 0.0}
        nxt[T][T] = T
        pq = [(0.0, T)]
        while pq:
            dd, v = heapq.heappop(pq)
            if dd > dist.get(v, 1e18):
                continue
            for u, w in redges[v]:
                nd = dd + w
                if nd < dist.get(u, 1e18):
                    dist[u] = nd
                    nxt[u][T] = v
                    heapq.heappush(pq, (nd, u))
        unreach += R - len(dist)
    t4 = time.monotonic()
    log.append(f'route table {R} x {R}, pairs with no route {unreach} ({t4 - t3:.1f} s)')
    # per cell: direction toward each neighbour region (slot k = k-th of nbrs[r]); per region: all-pairs directions
    slot_dirs = [[7] * (S * slots_per_int) for _ in cells]
    for r, mem in enumerate(regions):
        inr = set(c.id for c in mem)
        rin = collections.defaultdict(list)      # cell -> [(pred cell, dir)] inside the region
        for c in mem:
            for d, ln in enumerate(c.links):
                if ln and ln[0] != nm.K_AVOID and ln[1].id in inr:
                    rin[ln[1].id].append((c, d))
        for k, N in enumerate(nbrs[r]):
            seeds = []
            for c in mem:
                bestd = None
                for d, ln in enumerate(c.links):
                    if ln and ln[0] != nm.K_AVOID and ln[1].region == N \
                            and not (ln[0] == nm.K_GATE and (r, N) in efree):
                        if bestd is None or KIND_RANK[ln[0]] < KIND_RANK[c.links[bestd][0]] \
                                or (KIND_RANK[ln[0]] == KIND_RANK[c.links[bestd][0]]
                                    and step_cost(c, d, ln[1]) < step_cost(c, bestd, c.links[bestd][1])):
                            bestd = d
                if bestd is not None:
                    seeds.append((c, bestd, step_cost(c, bestd, c.links[bestd][1]) - 1))
            dirs = region_search(seeds, rin)
            for cid, d in dirs.items():
                slot_dirs[cid][k] = d
    local = []           # (region base offset, packed list)
    loc_base = []
    pos = 0
    loc_bits = []
    for r, mem in enumerate(regions):
        n = len(mem)
        loc_base.append(pos)
        inr = set(c.id for c in mem)
        rin = collections.defaultdict(list)
        for c in mem:
            for d, ln in enumerate(c.links):
                if ln and ln[0] != nm.K_AVOID and ln[1].id in inr:
                    rin[ln[1].id].append((c, d))
        grid = [7] * (n * n)
        bylocal = {c.id: c.local for c in mem}
        for j, tgt in enumerate(mem):
            for cid, d in region_search([(tgt, None, 0)], rin).items():
                grid[bylocal[cid] * n + j] = d
        loc_bits.extend(grid)
        pos += n * n
    loc_base.append(pos)
    t5 = time.monotonic()
    log.append(f'direction tables ({t5 - t4:.1f} s)')
    gx0 = min(c.gx for c in cells) - 1
    gy0 = min(c.gy for c in cells) - 1
    gx1 = max(c.gx for c in cells) + 2
    gy1 = max(c.gy for c in cells) + 2
    win = (gx0, gy0, gx1 - gx0, gy1 - gy0)
    lost = [c for c in allc if id(c) not in keep]
    # link records of the links that are left, by (cell number, direction)
    byid = {id(c): c for c in cells}
    xlinks = {}
    for (cid, d), r in xrec.items():
        c = byid.get(cid)
        if c is None or not c.links[d] or c.links[d][0] != r['kind'] or r['cell'].id < 0:
            continue
        if r.get('unlock') and r['unlock'][0].id < 0:
            continue                  # its switch's stand cell was dropped
        xlinks[(c.id, d)] = r
    return dict(win=win, lost=lost, cols=cols, cells=cells, regions=regions, nbrs=nbrs, S=S, nxt=nxt, slot_dirs=slot_dirs,
                loc_base=loc_base, loc_bits=loc_bits, starts=starts, back=back, allc=len(allc), cent=cent, xlinks=xlinks,
                gates=gates, gate_of=gate_of, edges=edges, glink={k: v for k, v in glink.items() if k[0] in byid})


def tele_links(geo: nm.Geometry, cols: dict, allc: list, xmov: dict, log: list[str]) -> dict:
    """Teleporters: a link whose way crosses a teleport line from its front leads to the cell at the line's
    destination instead of the neighbour (kind tele, with a record: the point where it crosses, a point beyond to
    walk at, the cell it comes out in). A special line is set off when the body's centre changes sides of it, in
    plan only (p_map.cpp:2176-2188), so this holds on every storey. A pad too small to hold a cell (Duke's are 45
    to 51 wide) is walked into through the middle of its line: a cell that can walk there gets the link in a
    direction it has no other link in (the walker goes by the record's points, not by the direction). A
    destination whose column has no cell leads to the nearest cell a body walks to from it. A pad behind a door
    worked from a switch (DEATHROW's 286 / 288: one press of any of their four switches toggles both doors) is
    walked into through that door: the record carries the door's tag, and the switch to use first as the record
    keyed after it (write_acs, navwalk.acs nl_unlock); its way out may lead through a door the same switches work.
    Returns the records by (id(cell), direction)."""
    if not geo.tele:
        return {}
    plain = (nm.K_WALK, nm.K_STEP, nm.K_DROP, nm.K_JUMP, nm.K_SWIM)
    easy = (nm.K_WALK, nm.K_STEP)
    best: dict[tuple[int, int], tuple] = {}
    used = nodest = doors = 0

    def door_of(w) -> tuple | None:
        """The door a walk of kind switch crosses, when every mover on it is a door worked from the same switch
        lines: (its sector, its switch), else None."""
        if not w or w[0] != nm.K_SWITCH:
            return None
        movers = sorted(w[1].get('movers') or ())
        sws = [geo.mover.get(s, {}).get('sw') for s in movers]
        if not movers or any(sw is None for sw in sws) or len({tuple(sw['sources']) for sw in sws}) != 1:
            return None
        return movers[0], sws[0]

    def switch_spot(c, sw) -> tuple | None:
        """Where a bot in cell c uses one of the switch's lines: (cell, stand, aim, presses), the nearest whose cell
        c walks to (or c itself), else None."""
        got = None
        for li, side, presses, level in sw['sources']:
            if li in sw.get('xl', ()) or side == nl.CROSS_SIDE:
                continue
            for _, sc, sx, sy, ax, ay, tight in nl.use_spots(geo, cols, li, side, None, sw.get('skip')):
                if tight or abs(sc.z - c.z) > nm.STEP:
                    continue
                if sc is not c and (geo.walk(c.x, c.y, c.z, sc.x, sc.y, sc.z) or (0,))[0] not in easy:
                    continue
                k = math.hypot(sc.x - c.x, sc.y - c.y)
                if got is None or k < got[0]:
                    got = (k, sc, (sx, sy), (ax, ay), presses)
        return got[1:] if got else None

    for T in geo.tele:
        x1, y1, x2, y2 = T['seg']
        tx, ty = T['dest']
        s, sol, _ = geo.column_at(tx, ty)
        dcell = None
        dsw = None                    # the nearest cell reached from the destination through a switch-worked door
        if s >= 0:
            land = geo.floor_under(sol, nm.plane_z(geo.fpl[s], tx, ty) + T['up'] + nm.STEP)[0]
            gx, gy = int((tx - geo.x0) // GRID), int((ty - geo.y0) // GRID)
            dcell = min((c for c in cols.get((gx, gy), ()) if abs(c.z - land) <= nm.STEP),
                        key=lambda c: abs(c.z - land), default=None)
            if dcell is None and geo.body_ok(tx, ty, land):
                near = [c for ddx in (-2, -1, 0, 1, 2) for ddy in (-2, -1, 0, 1, 2) for c in cols.get((gx + ddx, gy + ddy), ())
                        if math.hypot(c.x - tx, c.y - ty) <= TELE_REACH and abs(c.z - land) <= nm.STEP]
                near.sort(key=lambda c: math.hypot(c.x - tx, c.y - ty))
                for c in near:
                    w = geo.walk(tx, ty, land, c.x, c.y, c.z)
                    if w and w[0] in easy:
                        dcell = c
                        break
                    if dsw is None:
                        # through the pad's door: straight out of the pad first, then on to the cell (on a slant the
                        # body's box meets the shut door's strip before the walk crosses it, as for the way in)
                        for ax_, ay_ in ((tx, ty), (c.x, ty), (tx, c.y)):
                            if dsw is None and ((ax_, ay_) == (tx, ty) or
                                                (geo.walk(ax_, ay_, c.z, c.x, c.y, c.z) or (0,))[0] in easy):
                                dw = door_of(w if (ax_, ay_) == (tx, ty) else geo.walk(tx, ty, land, ax_, ay_, c.z))
                                if dw:
                                    dsw = (c, tuple(dw[1]['sources']))
        if dcell is None and dsw is None:
            nodest += 1               # nowhere the walker could take the bot up again
            continue
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ll = math.hypot(x2 - x1, y2 - y1) or 1.0
        nx, ny = -(y2 - y1) / ll, (x2 - x1) / ll              # from the front (right of v1 -> v2) to the back
        mine = 0
        for c in allc:
            if abs(c.x - mx) > ll / 2 + TELE_REACH or abs(c.y - my) > ll / 2 + TELE_REACH:
                continue
            if nl.line_side(x1, y1, x2, y2, c.x, c.y) != 0:
                continue
            got = False
            for d, (dx, dy) in enumerate(DIRS):
                ln = c.links[d]
                if not ln or ln[0] not in plain:
                    continue
                bx, by = ln[1].x, ln[1].y
                den = (bx - c.x) * (y2 - y1) - (by - c.y) * (x2 - x1)
                if not den:
                    continue
                t = ((x1 - c.x) * (y2 - y1) - (y1 - c.y) * (x2 - x1)) / den
                u = ((x1 - c.x) * (by - c.y) - (y1 - c.y) * (bx - c.x)) / den
                if not (0.0 < t <= 1.0 and 0.0 <= u <= 1.0):
                    continue
                px, py = c.x + (bx - c.x) * t, c.y + (by - c.y) * t
                dist = math.hypot(px - c.x, py - c.y)
                if (id(c), d) not in best or dist < best[(id(c), d)][0]:
                    lb = math.hypot(bx - c.x, by - c.y)
                    if dcell is not None:
                        best[(id(c), d)] = (dist, c, d, dcell, (px, py), (px + (bx - c.x) / lb * 24, py + (by - c.y) / lb * 24),
                                            T, None)
                        mine += 1
                got = True
            if got or math.hypot(c.x - mx, c.y - my) > TELE_REACH:
                continue
            # no link of its own across the line: straight at the middle of it, when a body can walk there
            qx, qy = mx + nx * 4, my + ny * 4
            qs, qsol, _ = geo.column_at(qx, qy)
            if qs < 0:
                continue
            door = None
            if not any((geo.walk(c.x, c.y, c.z, qx, qy, z) or (0,))[0] in easy for z in geo.standable(qsol)):
                # Through the pad's door, worked from a switch. Tested from a point on the line's normal: on a slant
                # the body's box meets the shut door's strip before the walk crosses its lines (a door is taken open
                # only where it is crossed), DEATHROW's cell (352, -1056) at pad 286.
                ax_, ay_ = mx - nx * 32, my - ny * 32
                for z in geo.standable(qsol):
                    if door is None and (geo.walk(c.x, c.y, c.z, ax_, ay_, c.z) or (0,))[0] in easy:
                        door = door_of(geo.walk(ax_, ay_, c.z, qx, qy, z))
                if door is None:
                    continue
            out_cell = dcell
            if door is not None and out_cell is None and dsw is not None and dsw[1] == tuple(door[1]['sources']):
                out_cell = dsw[0]     # the way off the far pad is through its door, which the same press opened
            if out_cell is None:
                continue
            ang = math.atan2(my - c.y, mx - c.x)
            free = [d for d in range(8) if c.links[d] is None and (id(c), d) not in best]
            if not free:
                continue
            d = min(free, key=lambda d: abs((math.atan2(DIRS[d][1], DIRS[d][0]) - ang + math.pi) % (2 * math.pi) - math.pi))
            best[(id(c), d)] = (math.hypot(c.x - mx, c.y - my), c, d, out_cell, (mx, my), (mx + nx * 24, my + ny * 24), T,
                                door)
            mine += 1
        used += 1 if mine else 0
    out = {}
    for dist, c, d, dcell, stand, aim, T, door in best.values():
        rec = dict(kind=nm.K_TELE, type=X_TELE, hold=0, presses=0, cell=dcell, stand=stand, aim=aim, tag=0,
                   line=T['line'], name=T['name'])
        if door is not None:
            spot = switch_spot(c, door[1])
            if spot is None:
                continue              # no switch reached from here: no link
            rec.update(tag=geo.m.sectors[door[0]]['tag'], presses=spot[3], unlock=spot[:3])
            doors += 1
        c.links[d] = (nm.K_TELE, dcell)
        xmov.pop((id(c), d), None)
        out[(id(c), d)] = rec
    log.append(f'teleport lines: {len(geo.tele)} with one destination, {used} reached by a cell '
               f'({len(out)} links of kind tele, {doors} through a door worked from a switch), {nodest} whose destination '
               f'no cell is walked to from')
    return out


def fit_way(a, b, limit: int) -> bool:
    """Is there a way from cell a to cell b of at most `limit` links that a body wider than radius 16 takes (no narrow
    or crouch link, nothing avoided)? Breadth first over the cells' links."""
    seen = {id(a)}
    edge = [a]
    for _ in range(limit):
        nxt = []
        for c in edge:
            for d, ln in enumerate(c.links):
                if not ln or ln[0] == nm.K_AVOID or (c.ndirs | c.cdirs) >> d & 1:
                    continue
                n = ln[1]
                if n is b:
                    return True
                if id(n) not in seen:
                    seen.add(id(n))
                    nxt.append(n)
        edge = nxt
    return False


def lift_use_meets(geo: nm.Geometry, c, n, s: int) -> bool:
    """Does a press of use from cell c's point toward cell n's meet a use line of lift sector s? The walker faces the
    next cell and presses use there (p_map.cpp P_UseLines: a trace of USERANGE 64 from the body's centre); the body
    stands anywhere from that point to the lift's face, so the way is taken from c's point to USE_REACH past n's. A line
    is met from its front side, or from its back when it is used from there too."""
    dx, dy = n.x - c.x, n.y - c.y
    dl = math.hypot(dx, dy) or 1.0
    ex, ey = c.x + dx / dl * (dl + USE_REACH), c.y + dy / dl * (dl + USE_REACH)
    for li in geo.mover[s]['lines']:
        x1, y1, x2, y2 = geo.m.lpos(geo.m.lines[li])
        d1 = (x2 - x1) * (c.y - y1) - (y2 - y1) * (c.x - x1)
        d2 = (x2 - x1) * (ey - y1) - (y2 - y1) * (ex - x1)
        d3 = (ex - c.x) * (y1 - c.y) - (ey - c.y) * (x1 - c.x)
        d4 = (ex - c.x) * (y2 - c.y) - (ey - c.y) * (x2 - c.x)
        # (from the side the line is used from: p_map.cpp:5348-5367 passes the back of a use line without SPAC_UseBack,
        # and the front of one with only SPAC_UseBack, as a line with no special. d1 > 0: c is on the back)
        if (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0) \
                and (geo.m.lines[li]['puseback'] if d1 > 0 else geo.m.lines[li]['puse']):
            return True
    return False


def blind_door(geo: nm.Geometry, s: int) -> bool:
    """A door sector that reads "open" by its height while it is shut: its floor moves and its upper half is a 3D
    floor, so its ceiling stays far above it. The walker's height test must not be asked about it."""
    sec = geo.m.sectors[s]
    return geo.mover.get(s, {}).get('fopen') is not None and sec['ceil'] - sec['floor'] >= 56


def _sector_box(m, s: int) -> tuple:
    """The bounding box of sector s: (x0, y0, x1, y1)."""
    xs, ys = [], []
    for li in m.slines[s]:
        x1, y1, x2, y2 = m.lpos(m.lines[li])
        xs += [x1, x2]; ys += [y1, y2]
    return min(xs), min(ys), max(xs), max(ys)


def _segs_cross(ax: float, ay: float, bx: float, by: float, x1: float, y1: float, x2: float, y2: float) -> bool:
    """Do segments a-b and 1-2 cross (strictly: a touch at an end does not count)?"""
    d1 = (x2 - x1) * (ay - y1) - (y2 - y1) * (ax - x1)
    d2 = (x2 - x1) * (by - y1) - (y2 - y1) * (bx - x1)
    d3 = (bx - ax) * (y1 - ay) - (by - ay) * (x1 - ax)
    d4 = (bx - ax) * (y2 - ay) - (by - ay) * (x2 - ax)
    return d1 * d2 < 0 and d3 * d4 < 0


def _box_gap(box: tuple, x: float, y: float) -> float:
    """How far the point (x, y) is from the box (0 inside or on it), by the larger of the two axes (a body's box)."""
    return max(box[0] - x, x - box[2], box[1] - y, y - box[3], 0.0)


def switch_links(geo: nm.Geometry, cols: dict, starts: list, xmov: dict, log: list[str]) -> dict:
    """Doors and lifts worked from a switch: for every switch link the cell to stand in, the point to stand on and
    the point of the line to face. A link stays only when a bot can walk from the door to the switch and back
    without that door, in time. Links that fail are turned into avoid links. Returns the records by
    (id(cell), direction)."""
    if not xmov:
        return {}
    t0 = time.monotonic()
    m = geo.m
    link_sw: dict[tuple[int, int], dict] = {}
    cell_of: dict[int, Cell] = {id(c): c for v in cols.values() for c in v}
    sws: dict[int, dict] = {}
    allsw: dict[int, dict] = {}            # every switch-worked door or lift a link crosses (sws: a link's first)
    for key, movers in xmov.items():
        for s in movers:
            if 'sw' in geo.mover.get(s, {}):
                allsw[id(geo.mover[s]['sw'])] = geo.mover[s]['sw']
        sw = next((geo.mover[s]['sw'] for s in sorted(movers) if 'sw' in geo.mover.get(s, {})), None)
        if sw is None:
            continue
        link_sw[key] = sw
        sws[id(sw)] = sw
    for sw in sws.values():
        per_line = []
        tights: list[tuple] = []           # stand points in a doorway cell: for links that start in that cell
        sw['tight'] = tights
        own = {s for s, mv in geo.mover.items() if mv.get('sw') is sw}
        post_box = {s: _sector_box(m, s) for s in own if geo.mover[s].get('posts')}
        # A lift of a line special that rests at its top (it comes down when called, waits, and goes up again) is
        # called from the floor it comes down to, not from on it; one that rests at its bottom is called from on it.
        sw['beside'] = sw['test'] == X_LIFT and all(geo.mover[s].get('sp', 172) not in (64, 65, 172) for s in own)
        sw['xl'] = {li for li, side, *_ in sw['sources'] if side == nl.CROSS_SIDE}
        for li, side, presses, level in sw['sources']:
            got = []
            got_way = []                           # stand points where the press turns a ring's lines to
            # (a line walked over, not used: the walks over it, nl.cross_spots)
            cands = nl.cross_spots(geo, cols, li) if li in sw['xl'] else \
                nl.use_spots(geo, cols, li, side, sw.get('seg', {}).get(li), sw.get('skip'))
            for dist, c, sx, sy, ax, ay, tight in cands:
                if level and (c.z >= (level >> 1) - 32768) != bool(level & 1):
                    continue                                # the line answers the other storey (dukefx.acs dk_level)
                if sw['test'] == X_LIFT and (c.s in own) == sw['beside']:
                    continue                                # a lift is called from on it: the bot rides up with it
                # A use from behind a polyobject door's shut leaf ends at the leaf (it is a one-sided line): DEATHROW's
                # hologram ring had stand points inside the ring for the switches outside it, and a bot shut in
                # pressed through the ring for nothing.
                if sw['test'] == X_SIGHT and any(_segs_cross(sx, sy, ax, ay, *seg)
                                                 for li2, seg in sw['seg'].items() if li2 != li):
                    continue
                # Nor through them on the way from the cell's point to the stand point (DEATHROW: inside the shut ring
                # a bot stood for 70 s pressing the outside switch 1851 from a point beyond the ring's wall,
                # 2026-12-11). A stand point where the press turns the lines to is used only when the line has no
                # other: the turning wall pushes the body along the ring (a bot pressing 1800 from inside the ring's
                # open place was pushed 100 units east and pressed again), but the switches inside the ring (1852,
                # 1853) are in reach from nowhere else.
                in_way = False
                if sw['test'] == X_SIGHT and 'dest' in sw:
                    if any(_segs_cross(c.x, c.y, sx, sy, *seg) for seg in sw['seg'].values()):
                        continue
                    r = nm.PLAYER_R - 1.0
                    in_way = any(nm._seg_box(*seg, sx - r, sy - r, sx + r, sy + r) for seg in sw['dest'].values())
                    # A cell at the ring's wall where it stands shut is a doorway for the record that opens it; for
                    # the one that turns it back the wall is away (the switches inside DEATHROW's ring, 1852, 1853).
                    if tight and sw.get('rev') and set(geo.door_touch(c.x, c.y, c.z)) <= {
                            s - nm.POLY_REV_ID + nm.POLY_ID for s in own}:
                        tight = False
                if tight:
                    # Not on a post's face: a body stands a radius off it, off the point the use was tested from, and
                    # its presses did nothing (TARNHILL cell 937 at tag 8011, a seeker for 150 s, 2026-12-09).
                    if not any(_box_gap(post_box[s], sx, sy) < nm.SMALL_R for s in post_box):
                        tights.append((dist, c, sx, sy, ax, ay, presses, li))
                    continue
                # use is tested in plan only (p_map.cpp:5271-5364): a line answers from every storey at its place.
                # The nearest stand points of each storey are kept.
                storey = int(c.z // 64)
                into = got_way if in_way else got
                if sum(1 for g in into if int(g[1].z // 64) == storey) < SWITCH_SPOTS:
                    into.append((dist, c, sx, sy, ax, ay, presses, li))
            per_line.append(got or got_way)
        spots = []
        for g in per_line:
            for sp in g:
                if all(sp[1] is not o[1] for o in spots):
                    spots.append(sp)
        sw['spots'] = spots
        sw['used'] = 0
        # the stand points of the switch that unlocks a door locked at the start (DEATHROW's harbour door)
        sw['uspots'] = []
        for li, side, presses, level in sw.get('unlock', ()):
            for dist, c, sx, sy, ax, ay, tight in nl.use_spots(geo, cols, li, side, None, sw.get('skip')):
                if level and (c.z >= (level >> 1) - 32768) != bool(level & 1):
                    continue
                if any(_segs_cross(sx, sy, ax, ay, *seg) for seg in sw.get('seg', {}).values()):
                    continue
                if not tight and all(c is not u[1] for u in sw['uspots']):
                    sw['uspots'].append((dist, c, sx, sy, ax, ay, presses, li))
    # Doors that share a use line open and shut together (Duke's cell doors: three to a channel): one group. None
    # of a group's doors is a way round another, and when one of them shuts again by itself they all do.
    owner: dict[int, int] = {}
    for sw in allsw.values():
        sw['group'] = id(sw)
    # (a door's turned-back record shares its switches but is a group of its own: its links need the door shut)
    for sw in allsw.values():
        for li, *_ in sw['sources']:
            li = (li, bool(sw.get('rev')))
            if li in owner and owner[li] != sw['group']:
                old, new = sw['group'], owner[li]
                for o in allsw.values():
                    if o['group'] == old:
                        o['group'] = new
                for k2, v in owner.items():
                    if v == old:
                        owner[k2] = new
            owner[li] = sw['group']
    for sw in sws.values():
        holds = [o['hold'] for o in allsw.values() if o['group'] == sw['group'] and o['hold'] is not None]
        sw['ghold'] = min(holds) if holds else None
    # A link across doors of two groups would need both open: a record names one. Such links are avoided.
    multi = [k for k, movers in xmov.items() if k in link_sw and
             len({geo.mover[s]['sw']['group'] for s in movers if 'sw' in geo.mover.get(s, {})}) > 1]

    def tested(k: tuple, sw: dict) -> tuple[int, float | None]:
        """The sector tag the walker tests for link k, and the floor height that says "open" (None: by height)."""
        if sw['tag']:
            return sw['tag'], None
        # of the group's door sectors the link crosses: one with a level floor first (the walker asks for the
        # floor's height at the map's origin)
        own = [s for s in sorted(xmov[k]) if s >= 0 and m.sectors[s]['tag']
               and geo.mover.get(s, {}).get('sw', none)['group'] == sw['group']]
        own.sort(key=lambda s: (geo.mover[s].get('sw') is not sw and not geo.fpl[s][1] == geo.fpl[s][2] == 0,
                                bool(geo.fpl[s][1] or geo.fpl[s][2])))
        if own:
            return m.sectors[own[0]]['tag'], geo.mover[own[0]].get('fopen')
        return 0, None

    def usable(c: Cell, d: int, enabled: set) -> bool:
        ln = c.links[d]
        if not ln or ln[0] == nm.K_AVOID:
            return False
        return ln[0] not in RECORD_KINDS or (id(c), d) in enabled

    def flood(enabled: set) -> set:
        seen = set(id(c) for c in starts)
        stack = list(starts)
        while stack:
            c = stack.pop()
            for d in range(8):
                if usable(c, d, enabled) and id(c.links[d][1]) not in seen:
                    seen.add(id(c.links[d][1]))
                    stack.append(c.links[d][1])
        return seen

    def flood_without(group: int, enabled: set) -> set:
        """The cells reached from a start by no link across a door of this group."""
        seen = set(id(c) for c in starts)
        stack = list(starts)
        while stack:
            c = stack.pop()
            for d in range(8):
                if usable(c, d, enabled) and link_sw.get((id(c), d), none)['group'] != group \
                        and id(c.links[d][1]) not in seen:
                    seen.add(id(c.links[d][1]))
                    stack.append(c.links[d][1])
        return seen

    # A ring turned from switches (DEATHROW's hologram ring) has two records, "turned" and "turned back": the links of
    # one need it one way, the other's the other way. After a press the links of the other record are shut: the way
    # back from the switch takes none of them. A bot went from inside the shut ring out to switch 1798, turned the
    # ring, and found the way back in shut by the arc it had turned there; it pressed again, and so on for 70 s
    # (2026-12-11).
    pair_of: dict[int, dict] = {}
    for s, mv in geo.mover.items():
        if mv.get('kind') == 'poly' and mv['sw'].get('rev'):
            fwd = geo.mover.get(s - nm.POLY_REV_ID + nm.POLY_ID)
            if fwd:
                pair_of[id(mv['sw'])], pair_of[id(fwd['sw'])] = fwd['sw'], mv['sw']

    def steps_from(src: Cell, sw: dict | None, enabled: set, rev: dict | None) -> dict[int, int]:
        """Steps from src (rev: to src) to every cell within SWITCH_STEPS, never by a link of this switch's door
        (of a ring with a pair, from src, the way back after the press: by its own links, never its pair's). sw None:
        by any link."""
        groups = {sw['group']} if sw else set()
        if sw and rev is None and id(sw) in pair_of:
            groups = {pair_of[id(sw)]['group']}     # its own links are open once it is turned
        dist = {id(src): 0}
        q = collections.deque([src])
        while q:
            c = q.popleft()
            n = dist[id(c)] + 1
            if n > SWITCH_STEPS:
                continue
            if rev is None:
                nxt = [c.links[d][1] for d in range(8) if usable(c, d, enabled)
                       and link_sw.get((id(c), d), none)['group'] not in groups]
            else:
                nxt = [p for p, d in rev.get(id(c), ()) if usable(p, d, enabled)
                       and link_sw.get((id(p), d), none)['group'] not in groups]
            for o in nxt:
                if id(o) not in dist:
                    dist[id(o)] = n
                    q.append(o)
        return dist

    none = dict(group=0)
    out: dict[tuple[int, int], dict] = {}
    dead: set = set(multi)
    for _ in range(6):
        enabled: set = set()
        while True:
            seen = flood(enabled)
            new = [k for k, sw in link_sw.items() if k not in enabled and k not in dead and k[0] in seen
                   and any(id(sp[1]) in seen for sp in sw['spots'])]
            if not new:
                break
            enabled.update(new)
        rev = collections.defaultdict(list)
        for cid in seen:
            c = cell_of[cid]
            for d in range(8):
                if usable(c, d, enabled):
                    rev[id(c.links[d][1])].append((c, d))
        out = {}
        lost = []
        behind: dict = {}
        way_cache: dict = {}
        by_sw = collections.defaultdict(list)
        for k in enabled:
            by_sw[id(link_sw[k])].append(k)
        for swid, keys in by_sw.items():
            sw = sws[swid]
            posts = any(mv.get('posts') for mv in geo.mover.values() if mv.get('sw') is sw)
            ways = []
            for sp in sw['spots']:
                if id(sp[1]) in seen:
                    ck = (id(sp[1]), sw['group'])
                    if ck not in way_cache:
                        way_cache[ck] = (steps_from(sp[1], sw, enabled, rev), steps_from(sp[1], sw, enabled, None),
                                         steps_from(sp[1], None, enabled, rev)
                                         if id(sw) in pair_of and not sw.get('rev') else None)
                    ways.append((sp, *way_cache[ck]))
            # to each unlock stand point, never through the door (the door's own stand point is on this side of it)
            uways = [(u, steps_from(u[1], sw, enabled, rev)) for u in sw['uspots'] if id(u[1]) in seen]
            for k in keys:
                c = cell_of[k[0]]
                best = None
                # A bot standing in the doorway itself (a cell that reaches into one of the group's door sectors) is
                # there because the door is open: its links out are free. With the door shut a body in that column
                # stands off the cell's point, against the door: when a use line is in reach from there, the record
                # names it (a tight stand point).
                # A narrow link's cell is tested with the radius-16 body that takes it: re-sited onto a narrow door's
                # middle line, a radius-24 box there reaches into the door, a radius-16 one does not (DEATHROW cell
                # 563 by cell 24's door: a bot pushed at the shut door for 20 s, 2026-12-09).
                with (geo.crouch(nm.SMALL_R, nm.STAND_H) if c.ndirs >> k[1] & 1 else contextlib.nullcontext()):
                    touch = geo.door_touch(c.x, c.y, c.z)
                if any(geo.mover[s].get('sw', none).get('group') == sw['group'] for s in touch):
                    best = min(((sp[0], sp) for sp in sw['tight'] if sp[1] is c), default=None, key=lambda e: e[0])
                    # Not so at a row of posts: a body is in a cell against them with the posts shut too (TARNHILL
                    # cell 937). With no stand point there its links across the row are looked for like any other.
                    # Nor at a ring with a turned-back record: a body at its wall's place is there in either turn (the
                    # wall pushes it aside), so it says nothing (DEATHROW: free links out of cell 327 led a bot into
                    # the shut ring's west wall for 15 s, 2026-12-11).
                    if best is None and not posts and id(sw) not in pair_of:
                        tag, fz = tested(k, sw)
                        out[k] = dict(kind=c.links[k[1]][0], type=X_FREE, hold=0, presses=0, cell=c, stand=(c.x, c.y),
                                      aim=(c.x, c.y), tag=tag, fz=fz, line=-1, sw=sw, pa=sw.get('pa'), pb=sw.get('pb'))
                        continue
                through = None                     # the best ring switch only reached the way through the ring
                for sp, to_spot, from_spot, any_to in ([] if best else ways):
                    if k[0] not in to_spot or k[0] not in from_spot:
                        continue
                    # A ring's switch the walker's shortest way to goes through the ring itself (shorter by more than
                    # RING_DETOUR steps than the way round): the walker takes that way, into the shut wall (DEATHROW: from inside the shut ring to the west switch 1851, 2026-12-11).
                    # (Not for the turned-back record: its cells at the open wall's place are where a body stands
                    # pushed off it, and the walker's way to the switch inside leaves from there.)
                    back = from_spot[k[0]]
                    # a door that shuts again by itself: the bot must be back before it does
                    if sw['ghold'] is not None and (sw['test'] in (X_DOOR, X_SIGHT) or sw['beside']) \
                            and back * GRID > (sw['ghold'] + 35) * BOT_SPEED:
                        continue
                    cost = to_spot[k[0]] + back
                    if any_to is not None and any_to.get(k[0], 0) + RING_DETOUR < to_spot[k[0]]:
                        if through is None or cost < through[0]:
                            through = (cost, sp)     # used only when no other is (the link is kept)
                        continue
                    if best is None or cost < best[0]:
                        best = (cost, sp)
                if best is None:
                    best = through
                # A polyobject door's switch right beside the link's cell, its stand point counted in a cell behind the
                # door (the body test ignores the door): pressed from this cell, where the body stops against the
                # door, rather than after a walk round. DEATHROW's hologram ring: the east ramp top's links went to
                # the switch on the far west side, a walk through both halls (the switch at (980, -144) is 47 away).
                if sw['test'] == X_SIGHT and (best is None or best[0] > POLY_BESIDE_STEPS):
                    near = [sp for sp in sw['spots'] + sw['tight'] if abs(sp[1].z - c.z) <= 32
                            and math.hypot(sp[2] - c.x, sp[3] - c.y) <= POLY_BESIDE
                            and math.hypot(sp[4] - c.x, sp[5] - c.y) <= POLY_BESIDE + nl.USE_RANGE / 2]
                    if near:
                        sp = min(near, key=lambda e: math.hypot(e[4] - c.x, e[5] - c.y))
                        best = (0, (sp[0], c, *sp[2:]))
                if best is None:
                    # Behind a door that stays open for good (reached from no start but through it): a bot there came
                    # in while it stood open, and walks out the same way. Its switch is out of reach from inside
                    # (DEATHROW's cell 24: the multiswitch is in the hall; the cell and the cave behind it were a pit).
                    # (Not a ring with a turned-back record: it does not stay open, a press of the pair turns it back.)
                    if sw['ghold'] is None and id(sw) not in pair_of:
                        if sw['group'] not in behind:
                            behind[sw['group']] = flood_without(sw['group'], enabled)
                        if k[0] not in behind[sw['group']]:
                            tag, fz = tested(k, sw)
                            out[k] = dict(kind=c.links[k[1]][0], type=X_FREE, hold=0, presses=0, cell=c, stand=(c.x, c.y),
                                          aim=(c.x, c.y), tag=tag, fz=fz, line=-1, sw=sw, pa=sw.get('pa'), pb=sw.get('pb'))
                            continue
                    lost.append(k)
                    continue
                _, (dist, sc, sx, sy, ax, ay, presses, li) = best
                tag, fz = tested(k, sw)
                out[k] = dict(kind=c.links[k[1]][0], type=sw['test'], hold=sw['ghold'] or 0, presses=presses, cell=sc,
                              stand=(sx, sy), aim=(ax, ay), tag=tag, fz=fz, line=li, sw=sw, pa=sw.get('pa'),
                              pb=sw.get('pb'))
                # a door used by hand on the same link (nav_map walk: DEATHROW's door 403 behind the ring's place)
                out[k]['hand'] = any(s >= 0 and geo.mover.get(s, {}).get('kind') == 'door' and 'sw' not in geo.mover[s]
                                     for s in xmov[k])
                # a locked door's unlock switch: the nearest reached from the door's stand point (from the far side
                # of the door none is: the door was open to get there, and it stays unlocked)
                near_u = [(to_u[id(sc)], u) for u, to_u in uways if id(sc) in to_u]
                if near_u:
                    u = min(near_u, key=lambda e: e[0])[1]
                    out[k].update(unlock=(u[1], (u[2], u[3]), (u[4], u[5])), presses=presses + 2)
        if not lost:
            break
        dead.update(lost)
    n_off = 0
    for k in link_sw:
        if k not in out:
            c = cell_of[k[0]]
            c.links[k[1]] = (nm.K_AVOID, c.links[k[1]][1])
            n_off += 1
    for r in out.values():
        r['sw']['used'] += 1
    if multi:
        log.append(f'links across doors of two groups (both would have to be open): {len(multi)}, avoided')
    nfz = len({r['tag'] for r in out.values() if r.get('fz') is not None})
    if nfz:
        log.append(f'doors tested by their floor (the floor moves; ceiling less floor does not tell with a 3D floor '
                   f'part): {nfz} sector tags')
    log.append(f'switch links {len(out)} of {len(link_sw)} (the rest: no stand point reached, or the door shuts before '
               f'the bot is back), {sum(1 for sw in sws.values() if sw["used"])} of {len(sws)} switch-worked doors and '
               f'lifts in use ({time.monotonic() - t0:.1f} s)')
    for sw in sws.values():
        mine = [k for k, v in link_sw.items() if v is sw]
        tag_s = f' tag {sw["tag"]}' if sw.get('tag') else ''
        log.append(f'  {"used" if sw["used"] else "NOT USED"}: {sw["name"]}{tag_s}: '
                   f'{len(sw["sources"])} use lines ({len(sw.get("xl", ()))} walked over), '
                   f'{len(sw["spots"])} stand points ({sum(1 for sp in sw["spots"] if id(sp[1]) in seen)} reached), stays '
                   f'{"for good" if sw["ghold"] is None else str(sw["ghold"]) + " tics"}, links {sw["used"]} of {len(mine)} '
                   f'({sum(1 for k in mine if k[0] in seen)} start in reach)')
    return out


def table_dir(data: dict, c: 'Cell', g: 'Cell') -> int:
    """The walker's nv_dir, in Python: the direction out of c toward g by the tables alone."""
    r, tr = c.region, g.region
    if r == tr:
        n = len(data['regions'][r])
        return data['loc_bits'][data['loc_base'][r] + c.local * n + g.local]
    nr = data['nxt'][r][tr]
    if nr == NO_ROUTE:
        return -1
    return data['slot_dirs'][c.id][data['nbrs'][r].index(nr)]


def check_routes(data: dict, pairs: int, log: list[str]) -> list[tuple]:
    """Follow the tables cell by cell between random pairs, as the walker does: every pair with a route must arrive."""
    import random
    rnd = random.Random(1)
    cells = data['cells']
    ok = loops = noroute = 0
    bad = []
    steps_max = 0
    for _ in range(pairs):
        a, g = rnd.choice(cells), rnd.choice(cells)
        c, seen, steps = a, set(), 0
        while c is not g:
            if c.id in seen:
                loops += 1
                bad.append(('loop', a.id, g.id, c.id))
                break
            seen.add(c.id)
            d = table_dir(data, c, g)
            if d < 0:
                noroute += 1
                break
            ln = c.links[d]
            if not ln or ln[0] == nm.K_AVOID:
                bad.append(('nolink', a.id, g.id, c.id))
                break
            c = ln[1]
            steps += 1
        else:
            ok += 1
            steps_max = max(steps_max, steps)
    log.append(f'route check: {pairs} random pairs followed through the tables: {ok} arrive (longest {steps_max} '
               f'steps), {noroute} have no route, {loops} loop, {len(bad) - loops} hit a missing link')
    return bad


# ---------------------------------------------------------------- output: ACS library

def pack10(vals: list[int]) -> list[int]:
    out = []
    for i in range(0, len(vals), 10):
        v = 0
        for k, d in enumerate(vals[i:i + 10]):
            v |= (d & 7) << (3 * k)
        out.append(v)
    return out or [0]


def s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def acs_array(name: str, vals: list[int], comment: str) -> str:
    vals = vals or [0]
    body = []
    for i in range(0, len(vals), 24):
        body.append('  ' + ', '.join(str(s32(v)) for v in vals[i:i + 24]))
    return f'// {comment}\nint {name}[{len(vals)}] = {{\n' + ',\n'.join(body) + '\n};\n'


def tag_point(geo: nm.Geometry, tag: int) -> tuple[float, float] | None:
    """A point inside the sector the game reads for a tag: GetSectorFloorZ / CeilingZ (tag, x, y) take the tag's first
    sector (the lowest number: p_setup.cpp:3481 P_InitTagLists, p_spec.cpp:270) and its plane at (x, y) in whole units.
    A sloped plane read at (0, 0) is far off: DEATHROW's blown room walls (break group 2), shut with a 46-unit gap, read
    a 1637 gap at (0, 0) for tag 59 (open while shut) and -286 for tag 60 (shut for good) (2026-12-11). None: no such
    sector."""
    secs = geo.m.bytag.get(tag) if tag else None
    if not secs:
        return None
    s = min(secs)
    vs = geo.svert[s]
    if not vs:
        return None
    mx = sum(geo.m.verts[v][0] for v in vs) / len(vs)
    my = sum(geo.m.verts[v][1] for v in vs) / len(vs)
    if geo._sector_at_slow(mx, my) == s:
        return mx, my
    for li in geo.m.slines[s]:                  # a concave sector: just inside the middle of one of its lines
        x1, y1, x2, y2 = geo.m.lpos(geo.m.lines[li])
        ln = math.hypot(x2 - x1, y2 - y1) or 1.0
        for side in (1.0, -1.0):
            px = (x1 + x2) / 2 + side * (y2 - y1) / ln * 2.0
            py = (y1 + y2) / 2 - side * (x2 - x1) / ln * 2.0
            if geo._sector_at_slow(px, py) == s:
                return px, py
    return None


def write_acs(path: str, lib: str, lump: str, geo: nm.Geometry, data: dict, fingerprint: list) -> int:
    cells, regions = data['cells'], data['regions']
    R = len(regions)
    gx0, gy0, W, H = data['win']
    X0, Y0 = geo.x0 + gx0 * GRID, geo.y0 + gy0 * GRID
    col = [0] * (W * H)
    nextc = [0] * len(cells)
    for (gx, gy), v in data['cols'].items():
        if v:
            col[(gx - gx0) + (gy - gy0) * W] = v[0].id + 1
            for a, b in zip(v, v[1:]):
                nextc[a.id] = b.id + 1
    xy, zz, meta, link, storey = [], [], [], [], []
    mv_tags = [0]                               # mover index (meta bits 24-31) -> sector tag, 0 = none
    mv_index: dict[int, int] = {}
    mv_box: dict[int, tuple] = {}             # mover index of a lift -> the box of its lift sectors
    for c in cells:
        xy.append((int(round(c.x - X0)) << 16) | int(round(c.y - Y0)))
        zz.append(int(math.floor(c.z + 0.5)))
        mv = geo.mover.get(c.s, {})
        tag = cell_tag(geo, c)
        if tag and tag not in mv_index and len(mv_tags) < 256:
            mv_index[tag] = len(mv_tags)
            mv_tags.append(tag)
        if mv.get('kind') == 'lift' and tag in mv_index:
            b0 = mv_box.get(mv_index[tag])
            b1 = _sector_box(geo.m, c.s)
            mv_box[mv_index[tag]] = b1 if b0 is None else (min(b0[0], b1[0]), min(b0[1], b1[1]), max(b0[2], b1[2]), max(b0[3], b1[3]))
        meta.append(s32(c.region | (c.local << 12) | (c.flags << 18) | (mv_index.get(tag, 0) << 24)))
        lk = st = 0
        for d, ln in enumerate(c.links):
            if ln:
                lk |= ln[0] << (4 * d)
                if ln[0] != nm.K_TELE:                  # a teleporter's far cell is in its record, not a neighbour
                    st |= ln[1].col_index << (2 * d)
        # Bits 16-23 mark crouched links, or narrow ones (bit 26) on a cell that has no crouched link and room to
        # stand. A cell with both keeps them as crouched links for a radius-16 body (slower, never wrong).
        if c.ndirs and not (c.cdirs or c.crouch):
            st |= (c.ndirs << 16) | (1 << 25) | (1 << 26)
        else:
            st |= ((c.cdirs | c.ndirs) << 16) | (int(c.crouch) << 24) | (int(c.small or bool(c.ndirs)) << 25)
        st |= int(c.brink) << 27
        link.append(lk)
        storey.append(st)
    slots = []
    S = data['S']
    for c in cells:
        sd = data['slot_dirs'][c.id]
        for k in range(S):
            v = 0
            for j in range(10):
                v |= (sd[k * 10 + j] & 7) << (3 * j)
            slots.append(v)
    nb0, nbl = [], []
    for r in range(R):
        nb0.append(len(nbl))
        nbl.extend(data['nbrs'][r])
    nb0.append(len(nbl))
    route = []
    flat = [data['nxt'][a][b] for a in range(R) for b in range(R)]
    for i in range(0, len(flat), 2):
        lo = flat[i]
        hi = flat[i + 1] if i + 1 < len(flat) else NO_ROUTE
        route.append(lo | (hi << 16))
    locp = pack10(data['loc_bits'])
    xk, xt, xg, xc, xs, xa, xf, xp = [], [], [], [], [], [], [], []

    def pt(q: tuple) -> int:
        return (int(round(q[0] - X0)) << 16) | int(round(q[1] - Y0))
    for (cid, d), r in sorted(data['xlinks'].items()):
        xk.append(cid * 8 + d)
        by_floor = r.get('fz') is not None and r['type'] in (X_FREE, X_DOOR)
        crossed = r.get('sw') is not None and r.get('line', -1) in r['sw'].get('xl', ())
        # A leaf of two-sided lines does not stop sight (a two-sided line passes it by its opening, p_sight.cpp
        # P_SightCheckLine; DEATHROW's swinging doors, ops 24 and 25, read open while shut): such a door is tested by
        # whether a spot fits on its shut leaf (navwalk.acs nl_sight).
        fit = r['type'] == X_SIGHT and r.get('sw') is not None and any(
            geo.m.lines[li]['bs'] is not None for li in r['sw'].get('seg', {}))
        multi = geo.m.name == 'DEATHROW' and r.get('line') in (1848, 1849)
        xt.append(r['type'] | (min(r['hold'], 4095) << 4) | (r['presses'] << 16) | (X_BY_FLOOR if by_floor else 0)
                  | (X_CROSS if crossed else 0) | (X_FIT if fit else 0) | (X_HAND if r.get('hand') else 0)
                  | (X_MULTI if multi else 0))
        # a polyobject door has no sector: its two test points (the walker's sight test) stand in for the tag
        xg.append(pt(r['pa']) if r.get('pa') else r['tag'])
        xf.append(pt(r['pb']) if r.get('pb') else int(round(r['fz'])) if by_floor else 0)
        xc.append(r['cell'].id)
        xs.append(pt(r['stand']))
        xa.append(pt(r['aim']))
        q = tag_point(geo, r['tag']) if r['type'] in (X_DOOR, X_LIFT, X_TELE) and r['tag'] and not r.get('pa') else None
        # For a rotating sector, read the converter's completed op state. Its two records need opposite
        # positions; a sight probe can be blocked by a player or a switch pillar and misread the ring.
        state_op = r.get('sw', {}).get('state_op') if r['type'] == X_SIGHT else None
        xp.append((-(state_op + 1) if r['sw'].get('rev') else state_op + 1)
                  if state_op is not None else pt(q) if q else 0)
    # After the links' records, one per locked door's record with an unlock switch, keyed CELLS * 8 + that record's
    # index (no link has such a key, and the keys stay sorted): its cell, stand and aim are the switch's
    # (navwalk.acs nl_unlock).
    for i, r in enumerate([r for _, r in sorted(data['xlinks'].items())]):
        if r.get('unlock'):
            uc, us, ua = r['unlock']
            xk.append(len(cells) * 8 + i)
            xt.append(0); xg.append(0); xf.append(0)
            xc.append(uc.id); xs.append(pt(us)); xa.append(pt(ua)); xp.append(0)
    fp = []
    for x, y, z in fingerprint:
        fp += [x, y, z]
    # the region graph for the walker's run-time routes, on a map with gates or with region edges only a radius-16
    # body takes (every link between the two regions narrow for the Berserker: G_NARROW on the edge, both lists; the
    # walker plans a wide body's way over the other edges)
    gates = data.get('gates', [])
    gidx = {t: i + 1 for i, t in enumerate(gates)}
    wide_edge = set()
    for c in cells:
        for d, ln in enumerate(c.links):
            if ln and ln[0] != nm.K_AVOID and c.region != ln[1].region and wide_fits(c, d, ln[1]):
                wide_edge.add((c.region, ln[1].region))
    narrow_edges = sum(1 for a in range(R) for b in data['nbrs'][a] if (a, b) not in wide_edge)

    def gword(a: int, b: int) -> int:
        return gidx.get(data['gate_of'].get((a, b), 0), 0) | (0 if (a, b) in wide_edge else G_NARROW)
    nbg, rin0, rin, rcost = [0], [0], [0], [0]
    graph = bool(gates) or narrow_edges > 0
    if graph:
        nbg = [s32(gword(r, n)) for r in range(R) for n in data['nbrs'][r]]
        into = collections.defaultdict(list)
        for a in range(R):
            for b in data['nbrs'][a]:
                into[b].append(a)
        rin0, rin, rcost = [], [], []
        for b in range(R):
            rin0.append(len(rin))
            for a in into[b]:
                rin.append(s32(a | (gword(a, b) << 16)))
                rcost.append(int(round(data['edges'][a][b])))
        rin0.append(len(rin))
    # acc allows a library 128 map variables and the walker's own take most: the link records and the gate graph
    # are one array
    grec = gate_records(geo, data)
    gtags = [0] + [gate_word(geo, t) for t in grec]
    gpts = [0] + [pt(q) if (q := tag_point(geo, t)) else 0 for t in grec]
    mv_boxes = []
    for i in range(len(mv_tags)):
        b = mv_box.get(i)
        if b is None:
            mv_boxes += [0, 0]
        else:
            mv_boxes += [s32(((int(math.floor(b[0])) & 0xFFFF) << 16) | (int(math.floor(b[1])) & 0xFFFF)),
                         s32(((int(math.ceil(b[2])) & 0xFFFF) << 16) | (int(math.ceil(b[3])) & 0xFFFF))]
    gblob = gtags + nbg + rin0 + rin + rcost
    goff = [0, len(gtags), len(gtags) + len(nbg), len(gtags) + len(nbg) + len(rin0), len(gtags) + len(nbg) + len(rin0) + len(rin)]
    arrays = [
        acs_array('nvCol', col, f'column (x / 64 + y / 64 * {W}) -> first cell + 1 (cells of a column go up in z)'),
        acs_array('nvXY', xy, 'cell -> standing point: (x - NV_X0) << 16 | (y - NV_Y0)'),
        acs_array('nvZ', zz, 'cell -> floor height (map units)'),
        acs_array('nvMeta', meta, 'cell -> region | local index << 12 | flags << 18 (1 water, 2 door, 4 lift, 8 damage, 16 avoid, 32 gate) | mover index << 24 (nvMvTag)'),
        # (a lift's box rides in the same array, after the tags: one map variable less than an array of its own)
        acs_array('nvMvTag', mv_tags + mv_boxes, 'mover index -> sector tag of the gate or door (the walker reads its heights); '
                  'NV_MVBOX + 2 * mover index: a lift\'s box (its sectors\' lines), x0 << 16 | y0 and x1 << 16 | y1 (16 bits each, signed)'),
        acs_array('nvNext', nextc, 'cell -> next cell up the same column + 1'),
        acs_array('nvLink', link, 'cell -> move kind to each neighbour, 4 bits a direction (0 east, counter-clockwise)'),
        acs_array('nvStorey', storey, "cell -> neighbour's place in its column, 2 bits a direction; bit 16 + direction: "
                  "that link is walked crouched; bit 24: the cell has room for a crouched body only; bit 25: that crouched way "
                  "fits a radius-16 body only (not the Berserker); bit 26: bits 16-23 mark links that fit a standing radius-16 body "
                  "only (narrow, not low: walked standing); bit 27: the point is within BRINK_ROOM of a deep drop's edge (crossed with care)"),
        acs_array('nvSlot', slots, f'cell * {S} + k / 10 -> direction (3 bits) toward the (k)th neighbour region'),
        acs_array('nvNbr0', nb0, 'region -> first entry in nvNbr'),
        acs_array('nvNbr', nbl, 'neighbour regions, in slot order'),
        acs_array('nvRoute', route, 'from * R + to -> next region (16 bits, two to a number; 65535 = none)'),
        acs_array('nvRegSize', [len(mem) for mem in regions], 'region -> cells in it'),
        acs_array('nvLocBase', data['loc_base'], 'region -> first entry (in directions) of its local table'),
        acs_array('nvLocal', locp, 'local tables: base + i * n + j -> direction from local cell i to j, 10 to a number'),
        acs_array('nvFp', fp or [0, 0, 0], 'fingerprint: (x, y, floor z) the running map must show'),
        acs_array('nvX', xk + xt + xg + xf + xc + xs + xa + gblob + xp + gpts, 'link records (links that need more than walking), by the offsets NV_X*: '
                  'NV_XKEY + record -> cell * 8 + direction, sorted; NV_XTYPE -> type (0 free, 1 switch then door, 2 switch then lift, '
                  '3 polyobject door, 4 teleport line) | tics it stays open << 4 (0: for good) | uses needed << 16 | 1 << 24: the door is open '
                  'when its floor is within 16 of NV_XFAR; NV_XTAG -> sector tag of the door or lift (its heights tell whether the way is open), '
                  'of a polyobject door: a point on one side of it, as nvXY; NV_XFAR -> of a polyobject door: the point on its other side '
                  '(open when the two see each other), of a door tested by its floor: the floor height that says open; NV_XCELL -> cell to '
                  'stand in for the switch, of a teleport line: the cell the bot comes out in; NV_XSTAND -> point to stand on, as nvXY; '
                  'NV_XAIM -> point of the use line to face, as nvXY. Behind them the region graph for routes at run time (only on a '
                  'map with gates or with edges only a radius-16 body takes), by the offsets NV_G*: NV_GTAG + gate -> its word: sector tag | zone table plane and open height (gate_word; gate 0: none); NV_GNBR + i, as nvNbr: the gate that edge depends on, 0 none, | 16384 when no link of the edge fits the Berserker (G_NARROW); NV_GIN0 + region -> first of the edges '
                  'into it; NV_GIN + i: region the edge comes from | its gate word (as NV_GNBR) << 16; NV_GCOST + i: its cost (distance between the regions '
                  'plus the move kind). Last NV_XPT + record -> a point inside the first sector of a door or lift record\'s tag, '
                  'NV_GXY + gate -> one inside the gate\'s (as nvXY; 0 none): where the walker reads their planes (sloped ones).'),
    ]
    numbers = sum(len(a) for a in (col, xy, zz, meta, nextc, link, storey, slots, nb0, nbl, route, data['loc_base'],
                                   locp, fp, xk, xt, xg, xc, xs, xa, xf, xp, gpts)) + R
    head = (f'// Generated by tools/nav-build.py for {lump} ({os.path.basename(geo.m.path)}): bot navigation data.\n'
            f'// Do not edit: rebuilt by tools/build.sh --nav. {numbers} numbers.\n'
            f'#library "{lib}"\n#include "zcommon.acs"\n\n'
            f'#define NV_LIB "{lib}"\n#define NV_LUMP "{lump}"\n'
            f'#define NV_X0 {int(X0)}\n#define NV_Y0 {int(Y0)}\n#define NV_W {W}\n#define NV_H {H}\n'
            f'#define NV_CELLS {len(cells)}\n#define NV_REGIONS {R}\n#define NV_SLOTS {S}\n'
            f'#define NV_FP {len(fingerprint)}\n#define NV_XLINKS {len(xk)}\n'
            f'#define NV_GATES {len(grec)}\n#define NV_HOPS {64 * R if graph else 1}\n'
            f'#define NV_RQ {R + 1 if graph else 1}\n'
            f'#define NV_MVBOX {len(mv_tags)}\n'
            + ''.join(f'#define NV_X{n} {i * len(xk)}\n' for i, n in enumerate(('KEY', 'TYPE', 'TAG', 'FAR', 'CELL', 'STAND', 'AIM')))
            + ''.join(f'#define NV_G{n} {7 * len(xk) + o}\n' for n, o in zip(('TAG', 'NBR', 'IN0', 'IN', 'COST'), goff))
            + f'#define NV_XPT {7 * len(xk) + len(gblob)}\n#define NV_GXY {8 * len(xk) + len(gblob)}\n\n')
    tail = (f'\n#include "navwalk.acs"\n\n'
            f'// The bots\' entry: op 0 probe (1 when this is the running map), others: navwalk.acs\n'
            f'script "NV_T_{lib}" (int op, int a, int b, int c)\n{{\n    SetResultValue(nv_call(op, a, b, c));\n}}\n')
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(head + '\n'.join(arrays) + tail)
    os.replace(tmp, path)
    return numbers


# ---------------------------------------------------------------- output: picture

def png(path: str, w: int, h: int, rgb: bytearray) -> None:
    raw = b''.join(b'\0' + bytes(rgb[(h - 1 - y) * w * 3:(h - y) * w * 3]) for y in range(h))   # north up

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + \
        chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


KIND_RGB = {nm.K_STEP: (230, 210, 40), nm.K_DROP: (230, 40, 40), nm.K_JUMP: (230, 40, 230), nm.K_DOOR: (40, 230, 230),
            nm.K_LIFT: (60, 90, 255), nm.K_SWIM: (40, 160, 255), nm.K_GATE: (255, 140, 0), nm.K_AVOID: (0, 0, 0),
            nm.K_SWITCH: (255, 255, 255), nm.K_POLY: (150, 255, 150), nm.K_TELE: (255, 90, 160)}


def draw(path: str, geo: nm.Geometry, data: dict) -> None:
    px = 8                                  # pixels a cell
    gx0, gy0, W, H = data['win']
    X0, Y0 = geo.x0 + gx0 * GRID, geo.y0 + gy0 * GRID
    pw = W * px
    w, h = pw * 2 + 8, H * px
    img = bytearray([24, 24, 24]) * (w * h)

    def put(x: int, y: int, c: tuple) -> None:
        if 0 <= x < w and 0 <= y < h:
            o = (y * w + x) * 3
            img[o:o + 3] = bytes(c)

    def line(x0: float, y0: float, x1: float, y1: float, c: tuple) -> None:
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            put(int(x0 + (x1 - x0) * i / n), int(y0 + (y1 - y0) * i / n), c)

    for panel in (0, 1):
        ox = panel * (pw + 8)
        for L in geo.m.lines:
            x1, y1, x2, y2 = geo.m.lpos(L)
            c = (150, 150, 150) if L['bs'] is None else (70, 70, 70)
            if max(x1, x2) < X0 or min(x1, x2) > X0 + W * GRID or max(y1, y2) < Y0 or min(y1, y2) > Y0 + H * GRID:
                continue
            line(ox + (x1 - X0) / GRID * px, (y1 - Y0) / GRID * px, ox + (x2 - X0) / GRID * px,
                 (y2 - Y0) / GRID * px, c)
    for c in data['lost']:                  # standable but not reached from a start: dim
        for yy in range(2, px - 2):
            for xx in range(2, px - 2):
                put((c.gx - gx0) * px + xx, (c.gy - gy0) * px + yy, (90, 60, 60))
    for (gx, gy), v in data['cols'].items():
        for k, c in enumerate(v):
            panel = 0 if k == 0 else 1
            ox = panel * (pw + 8)
            r = c.region
            col = ((r * 97) % 200 + 40, (r * 57) % 200 + 40, (r * 151) % 200 + 40)
            if c.flags & F_AVOID:
                col = (0, 0, 0)
            for yy in range(1, px - 1):
                for xx in range(1, px - 1):
                    put(ox + (gx - gx0) * px + xx, (gy - gy0) * px + yy, col)
    for c in data['cells']:
        panel = 0 if c.col_index == 0 else 1
        ox = panel * (pw + 8)
        cx, cy = ox + (c.gx - gx0) * px + px // 2, (c.gy - gy0) * px + px // 2
        for d, ln in enumerate(c.links):
            if ln and ln[0] in KIND_RGB:
                dx, dy = DIRS[d]
                line(cx, cy, cx + dx * (px // 2), cy + dy * (px // 2), KIND_RGB[ln[0]])
    for s in data['starts']:
        ox = 0 if s.col_index == 0 else pw + 8
        for t in range(-2, 3):
            put(ox + (s.gx - gx0) * px + px // 2 + t, (s.gy - gy0) * px + px // 2, (255, 255, 255))
            put(ox + (s.gx - gx0) * px + px // 2, (s.gy - gy0) * px + px // 2 + t, (255, 255, 255))
    png(path, w, h, img)


# ---------------------------------------------------------------- summary

def fingerprint(geo: nm.Geometry, data: dict) -> list[tuple[int, int, int]]:
    """Four cells on plain sector floors, far apart: the running map must show these floor heights."""
    plain = [c for c in data['cells'] if not c.flags and c.col_index == 0 and not geo.ff.get(c.s)
             and geo.flat[c.s] and abs(geo.m.sectors[c.s]['floor'] - c.z) < 0.01]
    if not plain:
        return []
    out = []
    for key in (lambda c: c.x + c.y, lambda c: -c.x - c.y, lambda c: c.x - c.y, lambda c: c.y - c.x):
        c = min(plain, key=key)
        out.append((int(round(c.x)), int(round(c.y)), int(round(c.z))))
    return out


def summary(path: str, lib: str, lump: str, geo: nm.Geometry, data: dict, log: list[str], numbers: int,
            secs: float, survey: float | None) -> None:
    cells = data['cells']
    kinds = collections.Counter(ln[0] for c in cells for ln in c.links if ln)
    # the map's path relative to the working directory (the repo, in a build): the report is then the same in every
    # tree, so the build cache (tools/build-cache.py) can share this step between trees
    where = os.path.relpath(geo.m.path) if os.path.abspath(geo.m.path).startswith(os.getcwd() + os.sep) else geo.m.path
    lines = [f'{lib}: navigation data of {lump} ({where})', '']
    lines.append(f'grid {geo.gw} x {geo.gh} columns of {GRID} from ({geo.x0:.0f}, {geo.y0:.0f}); body radius '
                 f'{nm.PLAYER_R:.0f} height {nm.PLAYER_H:.0f}; step {nm.STEP:.0f}, jump rise up to {geo.jump:.0f}')
    lines.append(f'cells {len(cells)} (of {data["allc"]} standable; the rest cannot be reached from a start); '
                 f'columns with more than one storey {sum(1 for v in data["cols"].values() if len(v) > 1)}')
    area = len(cells) * GRID * GRID / 1e6
    lines.append(f'cell area {area:.2f} M (cells x 64 x 64)' +
                 (f'; survey playable floor {survey:.2f} M -> {100 * area / survey:.0f} %' if survey else ''))
    lines.append(f'regions {len(data["regions"])}; most neighbour regions {max(len(v) for v in data["nbrs"])} '
                 f'({data["S"]} slot numbers a cell); one-way cells (no way back to a start) '
                 f'{len(cells) - len(data["back"])}')
    lines.append('links by kind: ' + ', '.join(f'{nm.KIND_NAMES[k]} {v}' for k, v in sorted(kinds.items())))
    lines.append(f'crouch: {sum(1 for c in cells if c.crouch)} cells with room for a crouched body only, '
                 f'{sum(bin(c.cdirs).count("1") for c in cells)} links walked crouched, '
                 f'{sum(1 for c in cells if c.small)} cells whose crouched way fits a radius-16 body only')
    lines.append(f'narrow: {sum(bin(c.ndirs).count("1") for c in cells)} links that fit a standing radius-16 body only '
                 f'(not the Berserker) in {sum(1 for c in cells if c.ndirs)} cells')
    lines.append(f'ACS numbers {numbers} ({numbers * 4 / 1024:.0f} KB of array data); generation {secs:.1f} s')
    lines.append('')
    lines += ['build: ' + s for s in log]
    lines += ['geometry: ' + s for s in geo.notes]
    lines.append(f'geometry: walks through a door used by hand: across a turned-back polyobject door\'s place '
                 f'{len(geo.hand_rev)}, through a polyobject door\'s shut lines too {len(geo.hand_poly)}; records '
                 f'with the hand door\'s flag {sum(1 for r in data["xlinks"].values() if r.get("hand"))}')
    lines.append('')
    mv = collections.defaultdict(list)
    for s, d in sorted(geo.mover.items()):
        mv[(d['kind'], d['why'])].append(s)
    lines.append('movers (sector numbers):')
    for (k, why), ss in sorted(mv.items()):
        uses = sum(len(geo.use_lines.get(s, [])) for s in ss)
        lines.append(f'  {k:5} {why}: sectors {ss[:12]}{" ..." if len(ss) > 12 else ""}' +
                     (f'; use lines {uses}' if k in ('door', 'lift') else ''))
    for x, y, r, why in geo.avoid_zones:
        lines.append(f'  avoid {why} at ({x:.0f}, {y:.0f}) radius {r:.0f}')
    av = [c for c in cells if c.flags & 16]
    lines.append(f'cells marked avoid: {len(av)}')
    lines += compartments(geo, data)
    lines.append('')
    lines.append('link records (cell x y z, direction, to cell x y z: kind; what it needs):')
    for (cid, d), r in sorted(data['xlinks'].items()):
        c, n = cells[cid], cells[cid].links[d][1]
        lines.append(f'  link {c.id} {c.x:.0f} {c.y:.0f} {c.z:.0f} dir {d} to {n.id} {n.x:.0f} {n.y:.0f} {n.z:.0f}: '
                     f'{nm.KIND_NAMES[r["kind"]]}; ' + describe(r))
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    os.replace(tmp, path)


def _in_poly(poly: list, x: float, y: float) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def zone_at(table: dict | None, x: float, y: float) -> str:
    """The zone or pen of the zone table a point lies in (the pen is looked at first, as the script does)."""
    if not table:
        return ''
    for z in table.get('zone', []):
        pen = z.get('pen') or {}
        if pen.get('poly') and _in_poly(pen['poly'], x, y):
            return f'pen of {z["id"]}'
    for z in table.get('zone', []):
        if any(_in_poly(p, x, y) for p in z.get('polys', [])):
            return z['id']
    return 'no zone'


def components(cells: list, usable) -> list[list]:
    """The cells in groups joined by links either way (usable(kind, cell, direction) says which links count)."""
    adj = collections.defaultdict(list)
    for c in cells:
        for d, ln in enumerate(c.links):
            if ln and usable(ln[0], c, d):
                adj[c.id].append(ln[1])
                adj[ln[1].id].append(c)
    seen: set = set()
    out = []
    for c in cells:
        if c.id in seen:
            continue
        seen.add(c.id)
        comp, stack = [], [c]
        while stack:
            o = stack.pop()
            comp.append(o)
            for n in adj[o.id]:
                if n.id not in seen:
                    seen.add(n.id)
                    stack.append(n)
        out.append(comp)
    out.sort(key=len, reverse=True)
    return out


def compartments(geo: nm.Geometry, data: dict) -> list[str]:
    """Summary lines: the map's compartments (cells joined by links, either way) with every gate open, each one
    after the largest with its place and what lies at its edge; and how many there are with every gate shut."""
    cells = data['cells']
    table = geo.zone_table
    comps = components(cells, lambda k, c, d: k != nm.K_AVOID)
    lines = ['', f'compartments with every gate open (cells joined by links, either way): {len(comps)}; '
                 f'largest {len(comps[0]) if comps else 0} of {len(cells)} cells']
    for comp in comps[1:40]:
        ids = {c.id for c in comp}
        why = collections.Counter()
        for c in comp:
            for ln in c.links:
                if ln and ln[0] == nm.K_AVOID and ln[1].id not in ids:
                    mv = geo.mover.get(ln[1].s) or geo.mover.get(c.s)
                    why[mv['why'] if mv else 'an avoided link (a polyobject\'s reach, or a mover the link crosses)'] += 1
        xs, ys = [c.x for c in comp], [c.y for c in comp]
        zone = zone_at(table, comp[0].x, comp[0].y)
        lines.append(f'  {len(comp)} cells, x {min(xs):.0f}..{max(xs):.0f} y {min(ys):.0f}..{max(ys):.0f} '
                     f'z {min(c.z for c in comp):.0f}..{max(c.z for c in comp):.0f}' + (f', {zone}' if zone else '') + ': ' +
                     ('; '.join(f'{v} avoided links to the rest: {k}' for k, v in why.most_common(3))
                      if why else 'no link to the rest at all (reached from a start of its own)'))
    if len(comps) > 40:
        lines.append(f'  ... and {len(comps) - 40} more')
    if data.get('glink'):
        shut = components(cells, lambda k, c, d: k not in (nm.K_AVOID, nm.K_GATE))
        lines.append(f'compartments with every gate shut: {len(shut)}; sizes ' +
                     ', '.join(str(len(c)) for c in shut[:24]) + (' ...' if len(shut) > 24 else ''))
        if table:
            for comp in shut[:24]:
                z = collections.Counter(zone_at(table, c.x, c.y) for c in comp)
                lines.append(f'  {len(comp)} cells: ' + ', '.join(f'{k} {v}' for k, v in z.most_common(4)))
        per = collections.Counter(data['glink'].values())
        lines.append('gate links by tag: ' + ', '.join(f'{t}: {n}' for t, n in sorted(per.items())))
    return lines


def describe(r: dict) -> str:
    """A link record in words, for the summary (poc/bots/linktest.py reads the line's head)."""
    sc = r['cell']
    if r['type'] == X_TELE:
        return (f'{r["name"]} line {r["line"]}, crossed at {r["stand"][0]:.0f} {r["stand"][1]:.0f} (walk at '
                f'{r["aim"][0]:.0f} {r["aim"][1]:.0f}), out in cell {sc.id}'
                + (f'; behind door tag {r["tag"]}, its switch used from cell {r["unlock"][0].id} at '
                   f'{r["unlock"][1][0]:.0f} {r["unlock"][1][1]:.0f} facing {r["unlock"][2][0]:.0f} {r["unlock"][2][1]:.0f}'
                   if r.get('unlock') else ''))
    if r['type'] == X_FREE:
        return f'out of a doorway: free ({"polyobject door" if r.get("pa") else "door tag " + str(r["tag"])})'
    if r['type'] == X_SIGHT:
        return (f'stand in cell {sc.id} at {r["stand"][0]:.0f} {r["stand"][1]:.0f}, use line {r["line"]} at '
                f'{r["aim"][0]:.0f} {r["aim"][1]:.0f}, polyobject door, '
                f'stays {"for good" if not r["hold"] else str(r["hold"]) + " tics"}')
    return (f'stand in cell {sc.id} at {r["stand"][0]:.0f} {r["stand"][1]:.0f}, use line {r["line"]} at '
            f'{r["aim"][0]:.0f} {r["aim"][1]:.0f}, {"lift" if r["type"] == X_LIFT else "door"} tag {r["tag"]}'
            f'{" (open with its floor at " + format(r["fz"], ".0f") + ")" if r.get("fz") is not None and r["type"] == X_DOOR else ""}, '
            f'stays {"for good" if not r["hold"] else str(r["hold"]) + " tics"}')


def lib_name(stem: str) -> str:
    al = ''.join(ch for ch in stem.upper() if ch.isalnum())
    return 'NV' + al[:6]


def cmd_map(argv: list[str]) -> None:
    wad, lump, out = argv[0], argv[1].upper(), argv[2]
    opts = dict(zip(argv[3::2], argv[4::2]))
    game = opts.get('--as', lump).upper()
    lib = opts.get('--name') or lib_name(os.path.splitext(os.path.basename(wad))[0])
    t0 = time.monotonic()
    m = nm.Map(wad, lump)
    geo = nm.Geometry(m, opts.get('--duke-acs'), opts.get('--actors'), opts.get('--zones'))
    log: list[str] = []
    log.append(f'map read and rastered ({time.monotonic() - t0:.1f} s): {len(m.lines)} lines, {len(m.sectors)} sectors')
    data = build(geo, log)
    data['bad'] = check_routes(data, 3000, log)
    fp = fingerprint(geo, data)
    os.makedirs(out, exist_ok=True)
    numbers = write_acs(os.path.join(out, f'{lib}.acs'), lib, game, geo, data, fp)
    secs = time.monotonic() - t0
    summary(os.path.join(out, f'{lib}.txt'), lib, game, geo, data, log, numbers, secs,
            float(opts['--survey']) if '--survey' in opts else None)
    draw(os.path.join(out, f'{lib}.png'), geo, data)
    print(f'nav-build: {lib} {game}: {len(data["cells"])} cells, {len(data["regions"])} regions, {numbers} numbers, '
          f'{secs:.1f} s')


def cmd_index(argv: list[str]) -> None:
    """NVINDEX: which library holds the running map (lump name, then the library's own fingerprint probe)."""
    out = argv[0]
    pairs = [a.split('=', 1) for a in argv[1:]]
    n = len(pairs)
    src = ['// Generated by tools/nav-build.py: the index of the per-map navigation libraries.',
           '#library "NVINDEX"', '#include "zcommon.acs"', '',
           f'str nvLibs[{max(n, 1)}] = {{ ' + ', '.join(f'"{lib}"' for lib, _ in pairs) + ' };',
           f'str nvLumps[{max(n, 1)}] = {{ ' + ', '.join(f'"{lump}"' for _, lump in pairs) + ' };',
           'int nvFound = -2;     // -2 not looked yet, -1 none, else index', '',
           '// The library of the running map: its think script name, or "" when no data matches this map.',
           'function int nv_find (void)', '{',
           '    if (nvFound != -2) return nvFound;', '    nvFound = -1;',
           '    str lump = StrParam(n:PRINTNAME_LEVEL);',
           f'    for (int i = 0; i < {n}; i++)', '    {',
           '        if (StrICmp(lump, nvLumps[i])) continue;',
           '        if (ACS_NamedExecuteWithResult(StrParam(s:"NV_T_", s:nvLibs[i]), 0, 0, 0, 0)) { nvFound = i; break; }',
           '    }',
           '    if (nvFound >= 0) Log(s:"NVINDEX ", s:lump, s:" -> ", s:nvLibs[nvFound]);',
           '    else Log(s:"NVINDEX ", s:lump, s:": no navigation data matches this map");',
           '    return nvFound;', '}', '',
           '// The bots\' one call: forwards (op, a, b, c) to the running map\'s library; -1 when there is none.',
           'script "NV_Call" (int op, int a, int b, int c)', '{',
           '    int i = nv_find();', '    if (i < 0) { SetResultValue(-1); terminate; }',
           '    SetResultValue(ACS_NamedExecuteWithResult(StrParam(s:"NV_T_", s:nvLibs[i]), op, a, b, c));', '}', '']
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'NVINDEX.acs.tmp'), 'w') as f:
        f.write('\n'.join(src))
    os.replace(os.path.join(out, 'NVINDEX.acs.tmp'), os.path.join(out, 'NVINDEX.acs'))
    with open(os.path.join(out, 'LOADACS.tmp'), 'w') as f:
        f.write('NVINDEX\n' + ''.join(f'{lib}\n' for lib, _ in pairs))
    os.replace(os.path.join(out, 'LOADACS.tmp'), os.path.join(out, 'LOADACS'))


def shipped(root: str, stage: str) -> list[tuple[str, str, dict]]:
    """Every map the game ships, as (wad, lump, options of cmd_map): resources/maps/*.wad, the `wad` maps of
    maps/maps.toml and the generated maps in the maps stage."""
    import tomllib
    todo = []
    for f in sorted(os.listdir(os.path.join(root, 'resources', 'maps'))):
        if f.lower().endswith('.wad'):
            # a pk3's maps/<name>.wad is the map <name>, whatever its lump inside (p_setup.cpp:318)
            w = os.path.join(root, 'resources', 'maps', f)
            lumps = nm.map_lumps(w)
            if lumps:
                todo.append((w, lumps[0], {'--as': os.path.splitext(f)[0].upper()}))
    man = tomllib.load(open(os.path.join(root, 'maps', 'maps.toml'), 'rb'))
    for e in man.get('map', []):
        zt = {'--zones': os.path.join(root, e['zones'])} if 'zones' in e else {}      # the map's zone table
        if 'wad' in e:
            w = os.path.join(root, e['wad'])
            todo.append((w, e['lump'].upper(), dict(zt)))
        elif 'generated' in e:
            lump = e['lump'].upper()
            w = os.path.join(stage, 'maps', f'{lump}.wad')
            if not os.path.exists(w):
                print(f'nav-build: {lump}: {w} missing (tools/build.sh --maps first)', file=sys.stderr)
                continue
            o = dict(zt)
            dk = os.path.join(os.path.dirname(stage), 'duke-acs', f'{lump.lower()}.acs')
            if os.path.exists(dk):
                o['--duke-acs'] = dk
            ac = os.path.join(stage, 'actors', 'gen', f'{lump.lower()}.txt')
            if os.path.exists(ac):
                o['--actors'] = ac
            todo.append((w, lump, o))
    return todo


def plan(root: str, stage: str) -> list[tuple[str, list[str], str]]:
    """Every map the game ships (shipped()) with its library name: (lib, cmd_map arguments after the out
    dir, the map's name in the game)."""
    # Library names stay as in a full build, so a map's library keeps its name when it is added to the list.
    # Only maps/nav-maps.txt (the maps being refined) by default; HNS_NAV_MAPS=A,B,... names others, HNS_NAV_MAPS=all every map.
    # tools/build.sh builds each map as a cached step of its own, so adding a map runs that map's step only.
    want = os.environ.get('HNS_NAV_MAPS') or ','.join(nav_maps(root))
    only = set() if want.strip().lower() == 'all' else {m.strip().upper() for m in want.split(',') if m.strip()}
    used = set()
    jobs = []
    for w, lump, o in shipped(root, stage):
        stem = os.path.splitext(os.path.basename(w))[0]
        if len(nm.map_lumps(w)) > 1:
            stem += lump
        lib = lib_name(stem)
        k = 1
        while lib in used:
            lib = lib_name(stem)[:7] + str(k)
            k += 1
        used.add(lib)
        if only and o.get('--as', lump).upper() not in only:
            continue
        args = ['--name', lib]
        for kk, v in o.items():
            args += [kk, v]
        jobs.append((lib, [w, lump] + args, o.get('--as', lump)))
    return jobs


def cmd_one(argv: list[str]) -> None:
    """One map as cmd_all builds it: a map the builder cannot read is skipped with a notice."""
    wad, lump = argv[0], argv[1]
    try:
        cmd_map(argv)
    except ValueError as err:
        print(f'nav-build: {lump} in {wad}: skipped: {err}', file=sys.stderr)


def cmd_plan(argv: list[str]) -> None:
    """tools/build.sh builds each map apart (and caches it): one line per map, tab-separated:
    <LIB> <map's name in the game> <arguments of `one`, out dir left out>."""
    for lib, args, game in plan(argv[0], argv[1]):
        print('\t'.join([lib, game] + args))


def cmd_all(argv: list[str]) -> None:
    """Every map the game ships (shipped()). Prints one line per library: `<LIB> <LUMP> <acs source>`
    (tools/build.sh compiles them)."""
    root, stage, out = argv[0], argv[1], argv[2]
    pairs = []
    for lib, args, game in plan(root, stage):
        try:
            cmd_map([args[0], args[1], out] + args[2:])
        except ValueError as err:
            print(f'nav-build: {args[1]} in {args[0]}: skipped: {err}', file=sys.stderr)
            continue
        pairs.append(f'{lib}={game}')
    cmd_index([out] + pairs)


if __name__ == '__main__':
    cmds = {'map': cmd_map, 'index': cmd_index, 'all': cmd_all, 'plan': cmd_plan, 'one': cmd_one}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    cmds[sys.argv[1]](sys.argv[2:])
