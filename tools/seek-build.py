#!/usr/bin/env python3
# tools/seek-build.py
# System: chaoscore-hns
# Seeker bots, data side: reads every generated navigation library (build/nav/NV*.acs) and writes the search data of all maps as one ACS include (spots, places, areas, gates, zones) for bots/SEEKER.acs.
"""Usage: python3 -I tools/seek-build.py <repo root> <nav dir> <out .acs> [<summary .txt> [<coverage dir>]]

Nothing of a map is edited and no waypoint is hand-made: everything comes from the navigation data that
tools/nav-build.py made from the map's geometry (docs/bots-nav.md), read back from its ACS arrays, so this
tool depends on that file format only and not on the builder's code.

Per map (docs/bots-seekers.md, "Search data"):
  spot    every second navigation cell each way (128 units apart): a place a bot can be sent to, with a
          256-unit grid over them so the game finds the spot nearest a point
  place   a navigation region (at most 40 cells) that holds a spot: the unit a seeker "has looked at"
  area    about ten neighbouring places: the unit a seeker takes on, so that seekers split up
  comp    cells joined without passing a script gate; gates (comp, comp, sector tag) say which
          compartments a seeker can reach this round (HNSQUAD's quadrants and hub)
  zone    on maps with a zone table (maps.toml `zones`): the table's zone under each place, and the
          table's global array, from which the game reads which zones are open this round
  door    a narrow way (one or two cells wide, straight across) between two places, walked or stepped: where a
          Tactician bot lays its mines and laser tripbombs (bots/seek-role.acs); which ends of each side's row of
          cells have a wall beside them (a tripbomb goes on a wall)
  high    a take-off below a ledge or roof only a class move reaches (tools/nav-coverage.py's "ledge or roof" gaps,
          its `takeoff` lines in <coverage dir>/COV<lib>.txt): where a seeker goes up its class's way to look there,
          the spot it walks to first, and which classes' moves clear the rise (bots/seek-high.acs)
"""
from __future__ import annotations

import os
import re
import sys
import tomllib

GRID = 64
SPOT_STEP = 2          # every second cell each way is a spot
CELL = 256             # the spot grid's cell (map units)
AREA_CELLS = 320       # navigation cells an area grows to (about 1.3 M square units)
AREA_MIN_PLACES = 3    # a smaller area joins a neighbour
NEAR_MAX = 10          # places listed as "near" a place (candidates for a look)
NEAR_DIST = 1100
NEAR_DZ = 176
F_WATER, F_DOOR, F_LIFT, F_DAMAGE, F_AVOID, F_GATE = 1, 2, 4, 8, 16, 32
K_GATE, K_AVOID = 8, 9
K_TELE = 12            # a teleporter link: its direction is a free slot of the cell, not a neighbour (its far cell is in the link's record)
ZONE_PEN = 255
MAP_FIELDS = 23
GATE_FIELDS = 6          # numbers a gate in skGate (SK_GF in bots/SEEKER.acs)
HIGH_SPOT_NEAR = 160   # a take-off's spot: the nearest spot this near (|x| + |y|) ...
HIGH_SPOT_DZ = 32      # ... and on its floor
# which classes' moves clear a rise (bots/seek-ability.acs): 1 the Berserker's wall climb, 2 the Terminator's charge
# jump, 4 the Tactician's double jump, 8 the Scouter's jetpack
HIGH_CLIMB = 256       # a climb is 12 a press every 8 tics within SK_VM_AIR (175 tics)
HIGH_DJUMP = 90        # SK_VM_DJUMP
HIGH_JET = 512         # a flight up to look


def charge_level(rise: int) -> int:
    """seek-ability.acs sk_vm_level: the charge whose leap clears the rise, 6 none."""
    for lv in range(6):
        v, z = (45 + 10 * lv) / 4, 0.0
        while v > 0:
            z += v
            v -= 1
        if z >= rise + 16:
            return lv
    return 6


def read_takeoffs(path: str) -> list[tuple[int, ...]]:
    """(gap, from x, y, z, to x, y, z) of tools/nav-coverage.py's take-off lines."""
    out = []
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            if line.startswith('takeoff ') and len(line.split()) == 8:
                out.append(tuple(int(v) for v in line.split()[1:]))
    return out
K_WALK, K_STEP = 1, 2
DOOR_WIDE = 2         # a door is at most this many cells across on either side
DOOR_WALL = 44        # a neighbour this much higher than a cell (more than a jump) is a wall beside it
DX = (1, 1, 0, -1, -1, -1, 0, 1)
DY = (0, 1, 1, 1, 0, -1, -1, -1)


class UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a


def read_nav(path: str) -> dict:
    """The defines and the cell arrays of one NV<map>.acs."""
    with open(path, encoding='ascii') as f:
        text = f.read()
    nav: dict = {}
    for m in re.finditer(r'#define NV_(\w+) (\S+)', text):
        nav[m.group(1)] = m.group(2).strip('"')
    for name in ('nvCol', 'nvXY', 'nvZ', 'nvMeta', 'nvMvTag', 'nvNext', 'nvLink', 'nvStorey'):
        m = re.search(r'int %s\[\d+\] = \{([^}]*)\};' % name, text)
        if not m:
            raise ValueError(f'{path}: no array {name} (navigation data of another format)')
        nav[name] = [int(v) & 0xFFFFFFFF for v in m.group(1).replace('\n', ' ').split(',') if v.strip()]
    for k in ('X0', 'Y0', 'W', 'H', 'CELLS', 'REGIONS'):
        nav[k] = int(nav[k])
    # each gate's word (tools/nav-build.py gate_word: tag, and the zone table's plane and open height), by tag
    nav['gate_words'], nav['gate_xy'] = {}, {}
    m = re.search(r'int nvX\[\d+\] = \{([^}]*)\};', text)
    if m and int(nav.get('GATES', 0)):
        x = [int(v) & 0xFFFFFFFF for v in m.group(1).replace('\n', ' ').split(',') if v.strip()]
        for i in range(1, int(nav['GATES']) + 1):
            w = x[int(nav['GTAG']) + i]
            nav['gate_words'][w & 0x7FFF] = w
            # its point (docs/bots-nav.md "Reading a gate's state"): as nvXY, whole units from NV_X0 / NV_Y0; 0 none
            nav['gate_xy'][w & 0x7FFF] = x[int(nav['GXY']) + i] if 'GXY' in nav else 0
    return nav


def in_poly(poly: list, x: float, y: float) -> bool:
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def zone_at(table: dict, x: float, y: float) -> int:
    """0 nowhere, ZONE_PEN in a pen, else the zone's number in the table + 1 (the script's ZN_Where order)."""
    zones = table.get('zone', [])
    for z in zones:
        pen = z.get('pen')
        if pen and in_poly(pen['poly'], x, y):
            return ZONE_PEN
    for i, z in enumerate(zones):
        for poly in z.get('polys', []):
            if in_poly(poly, x, y):
                return i + 1
    return 0


def build(nav: dict, table: dict | None, log: list[str], takeoffs: list | None = None) -> dict:
    n = nav['CELLS']
    W, H = nav['W'], nav['H']
    xy, zz, meta, link, storey, nxt, col = (nav[k] for k in ('nvXY', 'nvZ', 'nvMeta', 'nvLink', 'nvStorey', 'nvNext', 'nvCol'))
    zz = [v - (1 << 32) if v & 0x80000000 else v for v in zz]
    cx = [(v >> 16) & 0xFFFF for v in xy]
    cy = [v & 0xFFFF for v in xy]
    region = [v & 0xFFF for v in meta]
    flags = [(v >> 18) & 63 for v in meta]
    tag = [nav['nvMvTag'][(v >> 24) & 255] if ((v >> 24) & 255) < len(nav['nvMvTag']) else 0 for v in meta]

    def nbr(c: int, d: int) -> int:
        gx, gy = cx[c] // GRID + DX[d], cy[c] // GRID + DY[d]
        if gx < 0 or gy < 0 or gx >= W or gy >= H:
            return -1
        m = col[gx + gy * W] - 1
        k = (storey[c] >> (d * 2)) & 3
        while k > 0 and m >= 0:
            m = nxt[m] - 1
            k -= 1
        return m

    # compartments: cells joined without a gate; gate cells in groups of their own
    comp_uf, gate_uf = UF(n), UF(n)
    touch: list[tuple[int, int]] = []        # (gate cell, other cell)
    direct: list[tuple[int, int, int]] = []  # gate links between two plain cells
    radj: dict[int, set[int]] = {}
    for c in range(n):
        lk = link[c]
        if not lk:
            continue
        for d in range(8):
            k = (lk >> (d * 4)) & 15
            if k == 0 or k == K_AVOID or k == K_TELE:
                continue
            m = nbr(c, d)
            if m < 0:
                continue
            gc, gm = flags[c] & F_GATE, flags[m] & F_GATE
            if gc and gm:
                gate_uf.union(c, m)
            elif gc or gm:
                touch.append((c, m) if gc else (m, c))
            elif k == K_GATE:
                direct.append((c, m, tag[m] or tag[c]))
            else:
                comp_uf.union(c, m)
                if region[c] != region[m]:
                    radj.setdefault(region[c], set()).add(region[m])
                    radj.setdefault(region[m], set()).add(region[c])
    comp_id: dict[int, int] = {}

    def comp(c: int) -> int:
        return comp_id.setdefault(comp_uf.find(c), len(comp_id))

    # spots
    bad = F_DOOR | F_LIFT | F_DAMAGE | F_AVOID | F_GATE
    by_region: dict[int, list[int]] = {}
    # (no spot under water either: a seeker sent to look round DEATHROW's harbour floor, 360 under the surface,
    # drowned there; three of the four that went in, heat run harb-2, 2026-12-11)
    for c in range(n):
        if not flags[c] & (bad | F_WATER) and link[c]:
            by_region.setdefault(region[c], []).append(c)
    spots: list[int] = []
    rep_cell: dict[int, int] = {}
    for r, mem in sorted(by_region.items()):
        mx = sum(cx[c] for c in mem) / len(mem)
        my = sum(cy[c] for c in mem) / len(mem)
        mz = sum(zz[c] for c in mem) / len(mem)
        rep = min(mem, key=lambda c: (cx[c] - mx) ** 2 + (cy[c] - my) ** 2 + 4 * (zz[c] - mz) ** 2)
        rep_cell[r] = rep
        for c in mem:
            if c == rep or ((cx[c] // GRID) % SPOT_STEP == 0 and (cy[c] // GRID) % SPOT_STEP == 0):
                spots.append(c)
    if nav['LUMP'].upper() == 'DEATHROW':
        # The touchplate east of the gear-room blast wall opens gates 59/60. Keep an exact spot on it:
        # the regular sparse grid picks either side and a seeker then waits at the shut wall.
        plate = min((c for mem in by_region.values() for c in mem),
                    key=lambda c: abs(cx[c] + nav['X0'] - 1096) + abs(cy[c] + nav['Y0'] + 664) + 4 * abs(zz[c] - 82))
        if plate not in spots:
            spots.append(plate)

    # places = regions with a spot; their zone and compartment
    regs = sorted(by_region)
    p_comp = {r: comp(rep_cell[r]) for r in regs}
    p_zone = {r: 0 for r in regs}
    if table:
        for r in regs:
            c = rep_cell[r]
            p_zone[r] = zone_at(table, cx[c] + nav['X0'], cy[c] + nav['Y0'])
        # a place in no polygon takes the zone of the nearest place that has one (by neighbours)
        todo = [r for r in regs if p_zone[r] == 0]
        for _ in range(40):
            if not todo:
                break
            left = []
            for r in todo:
                zs = [p_zone[q] for q in radj.get(r, ()) if q in p_zone and p_zone[q] not in (0, ZONE_PEN)]
                if zs:
                    p_zone[r] = max(set(zs), key=zs.count)
                else:
                    left.append(r)
            if len(left) == len(todo):
                break
            todo = left

    # areas: grown over neighbouring places of one compartment and one zone
    area_of: dict[int, int] = {}
    areas: list[list[int]] = []
    order = sorted(regs, key=lambda r: (p_comp[r], p_zone[r], cy[rep_cell[r]] // 1024, cx[rep_cell[r]]))
    for seed in order:
        if seed in area_of:
            continue
        mem, cells, queue = [], 0, [seed]
        area_of[seed] = len(areas)
        while queue and cells < AREA_CELLS:
            r = queue.pop(0)
            mem.append(r)
            cells += len(by_region[r])
            near = sorted((q for q in radj.get(r, ()) if q in p_comp and q not in area_of
                           and p_comp[q] == p_comp[seed] and p_zone[q] == p_zone[seed]),
                          key=lambda q: (cx[rep_cell[q]] - cx[rep_cell[seed]]) ** 2 + (cy[rep_cell[q]] - cy[rep_cell[seed]]) ** 2)
            for q in near:
                area_of[q] = len(areas)
                queue.append(q)
        for q in queue:                       # claimed but not taken: free again
            del area_of[q]
        areas.append(mem)
    # a very small area joins a neighbouring one of the same compartment and zone
    for i, mem in enumerate(areas):
        if not mem or len(mem) >= AREA_MIN_PLACES:
            continue
        hosts = [area_of[q] for r in mem for q in radj.get(r, ()) if q in area_of and area_of[q] != i
                 and p_comp[q] == p_comp[mem[0]] and p_zone[q] == p_zone[mem[0]]]
        if hosts:
            h = max(set(hosts), key=hosts.count)
            for r in mem:
                area_of[r] = h
            areas[h].extend(mem)
            areas[i] = []
    areas = [mem for mem in areas if mem]
    place_order = [r for mem in areas for r in mem]
    pidx = {r: i for i, r in enumerate(place_order)}

    # gates between compartments, each with the plain cells that touch it on either side
    gate_cells: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    groups: dict[int, dict[int, list[int]]] = {}
    gtag: dict[int, int] = {}
    for g, c in touch:
        root = gate_uf.find(g)
        groups.setdefault(root, {}).setdefault(comp(c), []).append(c)
        gtag[root] = tag[g] or gtag.get(root, 0)
    for root, sides in sorted(groups.items()):
        cs = sorted(sides)
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                both = gate_cells.setdefault((a, b, gtag.get(root, 0)), ([], []))
                both[0].extend(sides[a])
                both[1].extend(sides[b])
    for c, m, t in direct:
        a, b = comp(c), comp(m)
        if a == b:
            continue
        if a > b:
            a, b, c, m = b, a, m, c
        both = gate_cells.setdefault((a, b, t), ([], []))
        both[0].append(c)
        both[1].append(m)
    gates = sorted(gate_cells)

    # the spot grid
    gw = (W * GRID + CELL - 1) // CELL
    gh = (H * GRID + CELL - 1) // CELL
    spots.sort(key=lambda c: ((cy[c] // CELL) * gw + cx[c] // CELL, c))
    sidx = {c: i for i, c in enumerate(spots)}
    grid = [0] * (gw * gh + 1)
    for c in spots:
        grid[(cy[c] // CELL) * gw + cx[c] // CELL + 1] += 1
    for i in range(1, len(grid)):
        grid[i] += grid[i - 1]

    # near lists
    near0, near = [], []
    reps = [(cx[rep_cell[r]], cy[rep_cell[r]], zz[rep_cell[r]]) for r in place_order]
    bucket: dict[tuple[int, int], list[int]] = {}
    for i, (x, y, _z) in enumerate(reps):
        bucket.setdefault((x // NEAR_DIST, y // NEAR_DIST), []).append(i)
    for i, (x, y, z) in enumerate(reps):
        cand = []
        for bx in range(x // NEAR_DIST - 1, x // NEAR_DIST + 2):
            for by in range(y // NEAR_DIST - 1, y // NEAR_DIST + 2):
                for j in bucket.get((bx, by), ()):
                    if j == i or abs(reps[j][2] - z) > NEAR_DZ:
                        continue
                    d2 = (reps[j][0] - x) ** 2 + (reps[j][1] - y) ** 2
                    if d2 <= NEAR_DIST * NEAR_DIST:
                        cand.append((d2, j))
        cand.sort()
        near0.append(len(near))
        near.extend(j for _, j in cand[:NEAR_MAX])
    near0.append(len(near))

    # a gate's two sides as spots: the spot of that compartment nearest the cells that touch the gate
    def side_spot(cells: list[int], want: int) -> int:
        mx = sum(cx[c] for c in cells) / len(cells)
        my = sum(cy[c] for c in cells) / len(cells)
        mz = sum(zz[c] for c in cells) / len(cells)
        mine = [c for c in spots if comp(c) == want] or spots
        return sidx[min(mine, key=lambda c: (cx[c] - mx) ** 2 + (cy[c] - my) ** 2 + 16 * (zz[c] - mz) ** 2)]

    gate_rows = [(a, b, nav['gate_words'].get(t, t), side_spot(gate_cells[(a, b, t)][0], a), side_spot(gate_cells[(a, b, t)][1], b),
                  nav['gate_xy'].get(t, 0)) for a, b, t in gates]

    # doors: the plain links (walk, step) straight across (east, north, west, south) from one place to another, where
    # the cells that link are at most DOOR_WIDE on each side. A side's row has a wall at an end when the cell at that
    # end has no neighbour that way, or one more than DOOR_WALL higher.
    crossing: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for c in range(n):
        lk = link[c]
        if not lk or flags[c] & bad or region[c] not in pidx:
            continue
        for d in (0, 2, 4, 6):
            if ((lk >> (d * 4)) & 15) not in (K_WALK, K_STEP):
                continue
            m = nbr(c, d)
            if m < 0 or region[m] == region[c] or region[m] not in pidx or flags[m] & bad:
                continue
            if comp(c) != comp(m) or region[c] > region[m]:
                continue
            crossing.setdefault((region[c], region[m]), []).append((c, m, d))

    def wall_at(c: int, d: int) -> bool:
        m = nbr(c, d)
        return m < 0 or zz[m] > zz[c] + DOOR_WALL

    door_rows = []
    for (ra, rb), links in sorted(crossing.items()):
        dirs = {d for _, _, d in links}
        if len(dirs) != 1:
            continue
        d = dirs.pop()
        sa = sorted({c for c, _, _ in links}, key=lambda c: (cx[c], cy[c]))
        sb_ = sorted({m for _, m, _ in links}, key=lambda c: (cx[c], cy[c]))
        if len(sa) > DOOR_WIDE or len(sb_) > DOOR_WIDE:
            continue
        left, right = (d + 2) % 8, (d + 6) % 8
        a, b = sa[0], next(m for c, m, _ in links if c == sa[0])
        jamb = 0
        for bit, row, side in ((1, sa, left), (2, sa, right), (4, sb_, left), (8, sb_, right)):
            end = max(row, key=lambda c: cx[c] * DX[side] + cy[c] * DY[side])
            if wall_at(end, side):
                jamb |= bit
        if not jamb:
            continue
        rise = max(0, min(31, ((zz[b] - zz[a]) >> 1) + 16))
        door_rows.append((pidx[ra] | (pidx[rb] << 16), (cx[a] << 16) | cy[a],
                          ((zz[a] + 32768) << 16) | (rise << 11) | (d << 8) | (len(sa) << 4) | jamb))

    out = {
        'spot_cell': spots,
        'spot_xy': [(cx[c] << 16) | cy[c] for c in spots],
        'spot_zp': [((zz[c] + 32768) << 16) | pidx[region[c]] for c in spots],
        'grid': grid, 'gw': gw, 'gh': gh,
        'place': [], 'near0': near0, 'near': near,
        'area': [], 'area_xy': [], 'area_info': [],
        'gate': [v for g in gate_rows for v in g],
        'comps': len(comp_id),
        'door': [v for row in door_rows for v in row],
    }
    for r in place_order:
        leaf = 1 if len([q for q in radj.get(r, ()) if q in pidx]) <= 1 else 0
        out['place'].append(sidx[rep_cell[r]] | (leaf << 16) | (min(len(by_region[r]), 63) << 17))
    if len(spots) > 0xFFFF or len(areas) > 511:
        raise ValueError(f'{nav["LIB"]}: {len(spots)} spots, {len(areas)} areas: more than a place number holds (65535, 511)')
    first = 0
    for ai, mem in enumerate(areas):
        for k in range(first, first + len(mem)):
            out['place'][k] |= ai << 23
        first += len(mem)
    first = 0
    for mem in areas:
        out['area'].append(first)
        first += len(mem)
        ax = sum(cx[rep_cell[r]] for r in mem) // len(mem)
        ay = sum(cy[rep_cell[r]] for r in mem) // len(mem)
        out['area_xy'].append((ax << 16) | ay)
        out['area_info'].append(p_comp[mem[0]] | (p_zone[mem[0]] << 16))
    out['area'].append(first)
    out['area_xy'].append(0)                  # one entry per skArea entry, so one base serves the three arrays
    out['area_info'].append(0)
    # the high places: each take-off with the spot a seeker walks to first, nearest on the take-off's floor
    X0, Y0 = nav['X0'], nav['Y0']
    out['high'] = []
    for gap, fx, fy, fz, tx, ty, tz in takeoffs or []:
        best, bd = -1, HIGH_SPOT_NEAR + 1
        for si, c in enumerate(spots):
            d = abs(cx[c] + X0 - fx) + abs(cy[c] + Y0 - fy)
            if d < bd and abs(zz[c] - fz) <= HIGH_SPOT_DZ:
                best, bd = si, d
        rise = tz - fz
        if best < 0 or not 0 < rise <= HIGH_JET:
            continue
        cls = (1 if rise <= HIGH_CLIMB else 0) | (2 if charge_level(rise) <= 5 else 0) | (4 if rise <= HIGH_DJUMP else 0) | 8
        out['high'] += [((fx - X0) << 16) | (fy - Y0), ((tx - X0) << 16) | (ty - Y0),
                        ((fz + 32768) << 16) | (rise << 4) | cls, best | (min(gap, 255) << 16)]
    hl = f', high take-offs {len(out["high"]) // 4} of {len(takeoffs or [])} ({len({g for g, *_r in takeoffs or []})} gaps)'
    leafs = sum(1 for v in out['place'] if (v >> 16) & 1)
    zl = ''
    if table:
        cnt: dict[int, int] = {}
        for r in place_order:
            cnt[p_zone[r]] = cnt.get(p_zone[r], 0) + 1
        zl = '; places per zone (0 none, 255 pen): ' + ', '.join(f'{k}: {v}' for k, v in sorted(cnt.items()))
    csize: dict[int, int] = {}
    for r in place_order:
        csize[p_comp[r]] = csize.get(p_comp[r], 0) + 1
    big = sorted(csize.values(), reverse=True)
    log.append(f'{nav["LIB"]} {nav["LUMP"]}: cells {n}, spots {len(spots)}, places {len(place_order)} ({leafs} dead ends), '
               f'areas {len(areas)}, compartments {len(comp_id)} (places in each: {big[:8]}{" ..." if len(big) > 8 else ""}), '
               f'gates {len(gates)} {sorted(gates) if len(gates) <= 16 else ""}, doors {len(door_rows)}{zl}{hl}')
    return out


def acs_array(name: str, vals: list[int], comment: str) -> str:
    vals = vals or [0]
    rows = []
    for i in range(0, len(vals), 24):
        rows.append('  ' + ', '.join(str(v - (1 << 32) if v & 0x80000000 else v) for v in vals[i:i + 24]))
    return f'// {comment}\nint {name}[{len(vals)}] = {{\n' + ',\n'.join(rows) + '\n};\n'


def main(argv: list[str]) -> None:
    root, navdir, out = argv[0], argv[1], argv[2]
    man = tomllib.load(open(os.path.join(root, 'maps', 'maps.toml'), 'rb'))
    tables = {}
    for e in man.get('map', []):
        if 'zones' in e and os.path.exists(os.path.join(root, e['zones'])):
            tables[e['lump'].upper()] = tomllib.load(open(os.path.join(root, e['zones']), 'rb'))
    log: list[str] = []
    maps = []
    for f in sorted(os.listdir(navdir)):
        if not re.fullmatch(r'NV\w+\.acs', f) or f == 'NVINDEX.acs':
            continue
        nav = read_nav(os.path.join(navdir, f))
        cov = os.path.join(argv[4], f'COV{nav["LIB"][2:]}.txt') if len(argv) > 4 else ''
        maps.append((nav, build(nav, tables.get(nav['LUMP'].upper()), log, read_takeoffs(cov) if cov else None),
                     tables.get(nav['LUMP'].upper())))
    cat: dict[str, list[int]] = {k: [] for k in ('spot_cell', 'spot_xy', 'spot_zp', 'grid', 'place', 'near0', 'near',
                                                  'area', 'area_xy', 'area_info', 'gate', 'door', 'high')}
    table_rows: list[int] = []
    lumps = []
    globals_used = set()
    for nav, d, table in maps:
        zg = int(table.get('global', 0)) if table else 0
        if zg:
            globals_used.add(zg)
        row = [nav['CELLS'], nav['X0'], nav['Y0'], d['gw'], d['gh'],
               len(cat['spot_cell']), len(d['spot_cell']), len(cat['grid']),
               len(cat['place']), len(d['place']), len(cat['near0']), len(cat['near']),
               len(cat['area']), len(d['area']) - 1, len(cat['gate']) // GATE_FIELDS, len(d['gate']) // GATE_FIELDS,
               d['comps'], zg, len(table.get('zone', [])) if table else 0, len(cat['door']) // 3, len(d['door']) // 3,
               len(cat['high']) // 4, len(d['high']) // 4]
        assert len(row) == MAP_FIELDS
        table_rows += [v & 0xFFFFFFFF for v in row]
        lumps.append(nav['LUMP'].upper())
        for k in cat:
            cat[k] += d[k]
    nmaps = max(1, len(maps))
    src = ['// Generated by tools/seek-build.py from the navigation libraries: the seeker bots\' search data of every map.',
           '// Do not edit: rebuilt by tools/build.sh --bots.', '',
           f'#define SK_MAPS {len(maps)}', f'#define SK_MF {MAP_FIELDS}',
           f'#define SK_MAXPL {max([len(d["place"]) for _, d, _ in maps] + [1])}',
           f'#define SK_MAXAR {max([len(d["area"]) - 1 for _, d, _ in maps] + [1])}',
           f'#define SK_MAXCOMP {max([d["comps"] for _, d, _ in maps] + [1])}',
           f'#define SK_MAXHI {max([len(d["high"]) // 4 for _, d, _ in maps] + [1])}', '',
           f'str skLump[{nmaps}] = {{ ' + ', '.join(f'"{v}"' for v in lumps or ['']) + ' };', '',
           acs_array('skMap', table_rows, 'map * SK_MF + field: cells, x0, y0, grid w, grid h, spot0, spots, grid0, place0, places, near0 base, '
                     'near base, area0, areas, gate0, gates, compartments, zone global, zones, door0, doors, high0, highs'),
           acs_array('skSpotCell', cat['spot_cell'], 'spot -> navigation cell (the walker\'s destination)'),
           acs_array('skSpotXY', cat['spot_xy'], 'spot -> (x - x0) << 16 | (y - y0)'),
           acs_array('skSpotZP', cat['spot_zp'], 'spot -> (z + 32768) << 16 | place'),
           acs_array('skGrid', cat['grid'], 'grid cell (256 units; x + y * w) -> first spot; one more entry closes the last'),
           acs_array('skPlace', cat['place'], 'place -> its middle spot | dead end << 16 | cells (63 at most) << 17 | area << 23; places of an area stand together'),
           acs_array('skNear0', cat['near0'], 'place -> first entry in skNear (one more closes the last)'),
           acs_array('skNear', cat['near'], 'places near a place, nearest first'),
           acs_array('skArea', cat['area'], 'area -> first place (one more closes the last)'),
           acs_array('skAreaXY', cat['area_xy'], 'area -> middle, as a spot\'s XY'),
           acs_array('skAreaInfo', cat['area_info'], 'area -> compartment | zone << 16 (0 none, 255 pen, else the zone table\'s number)'),
           acs_array('skGate', cat['gate'], 'gate * SK_GF -> compartment, compartment, gate word (sector tag | zone table plane and open height: tools/nav-build.py gate_word), a spot on the first side, a spot on the second, the gate\'s point (nvX[NV_GXY + g]: x << 16 | y from NV_X0, NV_Y0; 0 none)'),
           acs_array('skDoor', cat['door'], 'door * 3 -> place a | place b << 16; side a\'s first cell (x - x0) << 16 | (y - y0); '
                     '(its z + 32768) << 16 | ((b\'s z - a\'s) / 2 + 16) << 11 | direction a to b (0 east, 2 north, 4 west, 6 south) << 8 '
                     '| cells across a << 4 | walls: 1 a left, 2 a right, 4 b left, 8 b right (left of the direction)'),
           acs_array('skHigh', cat['high'], 'high * 4 -> take-off (x - x0) << 16 | (y - y0); the ledge\'s edge above it, the same; '
                     '(take-off z + 32768) << 16 | rise << 4 | classes (1 climb, 2 charge jump, 4 double jump, 8 jetpack); '
                     'the spot walked to first | coverage gap << 16')]
    for g in sorted(globals_used):
        src.append(f'global int {g}:skZoneG{g}[];')
    src += ['', '// The zone script\'s global array of a map (maps/lib/zones.acs zn_g): entry i of array g.',
            'function int sk_zone_global (int g, int i)', '{']
    for g in sorted(globals_used):
        src.append(f'\tif (g == {g}) return skZoneG{g}[i];')
    src += ['\treturn 0;', '}', '']
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out + '.tmp', 'w') as f:
        f.write('\n'.join(src))
    os.replace(out + '.tmp', out)
    numbers = sum(len(v) for v in cat.values()) + len(table_rows)
    # relative to the working directory (the repo, in a build), so the report is the same in every tree (build cache)
    shown = os.path.relpath(out) if os.path.abspath(out).startswith(os.getcwd() + os.sep) else out
    log.append(f'{len(maps)} maps, {numbers} numbers -> {shown}')
    print('\n'.join('seek-build: ' + line for line in log))
    if len(argv) > 3:
        with open(argv[3] + '.tmp', 'w') as f:
            f.write('\n'.join(log) + '\n')
        os.replace(argv[3] + '.tmp', argv[3])


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1:])
