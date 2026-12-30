#!/usr/bin/env python3
# tools/nav-coverage.py
# System: chaoscore-hns
# Ground truth of every place a hider can stand or swim on a map, from the map's geometry alone (not tools/nav-build.py's code), compared with the bots' navigation cells and search spots: the gaps, their area, how a player gets there and why the data misses them.
"""Usage:
  python3 -I tools/nav-coverage.py map <wad> <lump> <NV .acs> <out dir> [--zones F] [--duke-acs F] [--actors F]
                                     [--strife-decorate F] [--engine-actors DIR] [--name N]
  python3 -I tools/nav-coverage.py check <repo> <maps stage> <nav dir> <out dir> [LUMP ...]
                                     [--baseline F] [--write-baseline F] [--no-sight]

`--baseline F` (maps/nav-coverage-baseline.toml) makes `check` exit 1 when a map's on-foot gap area grows more
than BASELINE_SLACK past the file; `--write-baseline F` writes the file from this run.

`map` writes <out dir>/COV<name>.txt (every gap with its place, area, how a player gets there and its cause)
and COV<name>.png (top view: see LEGEND). `check` does the maps of maps/nav-maps.txt (or the LUMPs named)
with the build's own files and prints one line per map: the gap count and area by cause. docs/nav-coverage.md.

The ground truth is independent of the navigation builder: its own UDMF reader, its own body test and its own
flood. What it models (engine references in docs/nav-coverage.md):
  body      a hider: radius 16, height 56 (28 crouched); the box is 0.01 inside its edges (PIT_CheckLine)
  stand     the box's floor is the highest floor of every sector it touches, its ceiling the lowest ceiling;
            one-sided, blocking (blocking, blockplayers, blockeverything) lines stop it; a railing (jumpover)
            stands 32 over its floors; solid 3D floors are floors and ceilings; slopes (Plane_Align, things
            9502 / 9503) are evaluated at the lattice point
  moves     walk, step (24), drop (any); jump (a rise of up to 56 or across a gap of up to 128); a class move
            (a rise of up to 512 or a gap of up to 256: wall climb, grapple, double or charge jump, jetpack)
  movers    every door, lift, floor, ceiling, gate and pen door is taken in the state that leaves the most
            room (doors open, lifts at any of their heights, ridden between them): the zone table's gates
            and pen doors at their open height, a Duke op at any height its script moves the plane to
  polyobj   polyobject lines are left out (every polyobject door open, both states of a ring)
  water     a swimmable 3D floor: the body swims up and climbs out onto a floor up to 32 over the surface
  teleport  Teleport, Teleport_NoFog, Teleport_NoStop to their destination (a TeleportDest of the line's TID)
Every reachable lattice point (16 units) is a node. A node is covered by the navigation data when a cell of
the data lies within 48 units of it along the ground (3 lattice steps). The rest, grouped, are the gaps.
"""
from __future__ import annotations

import bisect
import collections
import importlib.util
import math
import os
import re
import struct
import sys
import tomllib
import zlib

STEP = 16                 # lattice spacing
R_HIDER, H_HIDER, H_CROUCH = 16.0, 56.0, 28.0
R_BIG, H_BIG = 24.0, 64.0  # the navigation data's body (the Berserker)
STEP_UP = 24.0
JUMP_RISE = 56.0          # JumpZ 8: apex 36 (8 + 7 + ... + 1), and the 24 step-up applies in the air
NAV_JUMP = 44.0           # the default navigation jump rise; DEATHROW uses 48 (docs/bots-nav.md)
CLASS_RISE = 512.0
GAP_JUMP, GAP_CLASS = 128, 256
SWIM_OUT = 32.0
COVER_STEPS = 3           # 48 units along the ground from a cell's point
SIGHT_RANGE = 650.0       # a seeker counts a place looked at from up to 650 units (docs/bots-seekers.md)
BASELINE_SLACK = 16384.0   # --baseline: on-foot growth allowed before failing (64 nodes, one 128x128 room); node noise from a nav rebuild stays under it
EYE = 41.0
EPS = 0.01
T_WALK, T_JUMP, T_CLASS = 0, 1, 2
TIER_NAME = ('walk', 'jump', 'class move')

DOOR_SPECIALS = {11, 12, 13, 14, 202, 249}
PLAT_SPECIALS = {60, 61, 62, 63, 64, 65, 172, 203, 206, 207, 228, 230, 231}
FLOOR_SPECIALS = {20, 21, 22, 23, 24, 25, 28, 35, 36, 37, 66, 67, 68, 95, 96, 99, 200, 238, 239, 240, 241, 242,
                  250, 251, 26, 27, 204, 217, 29, 30, 245, 246, 247}
CEIL_SPECIALS = {38, 40, 41, 42, 43, 44, 45, 47, 69, 97, 196, 201, 205, 252, 253, 254, 255}
ACS_SPECIALS = {80, 83, 84, 85, 226}
TELE_SPECIALS = {70: 1, 71: 2, 154: 1}     # special -> arg index of the sector tag
TELE_DEST = {14, 9043, 9044}
POLY_START, POLY_EXPLICIT = 1, 5
POLY_THINGS = {9300, 9301, 9302, 9303}


# ---------------------------------------------------------------------------------------------------- reading

def wad_lumps(path: str) -> list[tuple[str, bytes]]:
    with open(path, 'rb') as f:
        data = f.read()
    _ident, n, off = struct.unpack_from('<4sii', data, 0)
    out = []
    for i in range(n):
        o, s, nm = struct.unpack_from('<ii8s', data, off + 16 * i)
        out.append((nm.rstrip(b'\0').decode('ascii', 'replace'), data[o:o + s]))
    return out


_BLOCK = re.compile(r'(\w+)\s*\{([^}]*)\}', re.S)
_KV = re.compile(r'(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|[^;]+);')


def parse_udmf(text: str) -> dict[str, list[dict]]:
    text = re.sub(r'/\*.*?\*/', '', re.sub(r'//[^\n]*', '', text), flags=re.S)
    res: dict[str, list[dict]] = {'thing': [], 'vertex': [], 'linedef': [], 'sidedef': [], 'sector': []}
    for m in _BLOCK.finditer(text):
        kind = m.group(1).lower()
        if kind not in res:
            continue
        d: dict = {}
        for k in _KV.finditer(m.group(2)):
            v: object = k.group(2).strip()
            if isinstance(v, str) and v.startswith('"'):
                v = v[1:-1]
            elif v in ('true', 'false'):
                v = v == 'true'
            else:
                try:
                    v = int(v)
                except ValueError:
                    try:
                        v = float(v)
                    except ValueError:
                        pass
            d[k.group(1).lower()] = v
        res[kind].append(d)
    return res


def load_map(path: str, lump: str) -> dict[str, list[dict]]:
    lumps = wad_lumps(path)
    for i, (n, b) in enumerate(lumps):
        if n == 'TEXTMAP' and i > 0 and lumps[i - 1][0].upper() == lump.upper():
            return parse_udmf(b.decode('latin-1'))
    for n, b in lumps:
        if n == 'TEXTMAP':
            return parse_udmf(b.decode('latin-1'))
    raise SystemExit(f'nav-coverage: {path}: no UDMF map {lump}')


def decorate_actors(texts: list[str]) -> dict[str, dict]:
    """name (lower) -> {parent, num, radius, height, solid} from DECORATE text (inheritance resolved by solid_things)."""
    out: dict[str, dict] = {}
    for text in texts:
        text = re.sub(r'/\*.*?\*/', '', re.sub(r'//[^\n]*', '', text), flags=re.S)
        for m in re.finditer(r'(?im)^\s*actor\s+([\w.]+)\s*(?::\s*([\w.]+))?\s*(?:replaces\s+[\w.]+\s*)?(\d+)?\s*(?:native\s*)?\{', text):
            depth, i = 1, m.end()
            while i < len(text) and depth:
                depth += {'{': 1, '}': -1}.get(text[i], 0)
                i += 1
            body = text[m.end():i]
            body = re.sub(r'(?is)\bstates\s*\{.*', '', body)
            d: dict = {'parent': (m.group(2) or '').lower(), 'num': int(m.group(3)) if m.group(3) else None}
            r = re.search(r'(?im)^\s*radius\s+([\d.]+)', body)
            h = re.search(r'(?im)^\s*height\s+([\d.]+)', body)
            if r:
                d['radius'] = float(r.group(1))
            if h:
                d['height'] = float(h.group(1))
            if re.search(r'(?i)\+solid\b', body):
                d['solid'] = True
            if re.search(r'(?i)-solid\b', body):
                d['solid'] = False
            if re.search(r'(?i)\bmonster\b', body):
                d['solid'] = True
            out[m.group(1).lower()] = d
    return out


def solid_things(actors: dict[str, dict]) -> dict[int, tuple[float, float]]:
    """editor number -> (radius, height) of every solid actor."""
    def get(name: str, key: str, depth: int = 0):
        a = actors.get(name)
        if a is None or depth > 20:
            return None
        if key in a:
            return a[key]
        return get(a['parent'], key, depth + 1) if a['parent'] else None
    out = {}
    for name, a in actors.items():
        if a['num'] is not None and get(name, 'solid'):
            out[a['num']] = (get(name, 'radius') or 20.0, get(name, 'height') or 16.0)
    return out


# ---------------------------------------------------------------------------------------------------- geometry

def _plane_from_normal(nx: float, ny: float, nz: float, x: float, y: float, z: float) -> tuple:
    return (nx, ny, nz, -(nx * x + ny * y + nz * z))


def pz(pl: tuple, x: float, y: float) -> float:
    return -(pl[0] * x + pl[1] * y + pl[3]) / pl[2]


def _cross(a: tuple, b: tuple) -> tuple:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def seg_box(x1: float, y1: float, x2: float, y2: float, bx0: float, by0: float, bx1: float, by1: float) -> bool:
    """The segment meets the open box (Liang-Barsky)."""
    t0, t1 = 0.0, 1.0
    dx, dy = x2 - x1, y2 - y1
    for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):
        if p == 0:
            if q <= 0:
                return False
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 < t1


def seg_seg(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float):
    """Parameter t on AB where it crosses CD, or None."""
    rx, ry, sx, sy = bx - ax, by - ay, dx - cx, dy - cy
    den = rx * sy - ry * sx
    if den == 0:
        return None
    t = ((cx - ax) * sy - (cy - ay) * sx) / den
    u = ((cx - ax) * ry - (cy - ay) * rx) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return t
    return None


class Geo:
    """The map's lines, sectors, planes, 3D floors, movers, polyobjects, teleports and solid things."""

    def __init__(self, m: dict, opts: dict) -> None:
        self.m = m
        self.nav_jump = 48.0 if opts.get('lump') == 'DEATHROW' else NAV_JUMP
        V = m['vertex']
        S = m['sidedef']
        self.vx = [float(v['x']) for v in V]
        self.vy = [float(v['y']) for v in V]
        self.sec = m['sector']
        n = len(self.sec)
        self.tags: list[set[int]] = []
        self.by_tag: dict[int, list[int]] = collections.defaultdict(list)
        for i, s in enumerate(self.sec):
            t = {int(s['id'])} if s.get('id') else set()
            for x in str(s.get('moreids', '')).split():
                t.add(int(x))
            self.tags.append(t)
            for x in t:
                self.by_tag[x].append(i)
        self.lines = []
        for i, L in enumerate(m['linedef']):
            f = S[L['sidefront']]['sector'] if L.get('sidefront', -1) >= 0 else None
            b = S[L['sideback']]['sector'] if L.get('sideback', -1) not in (-1, None) and 'sideback' in L else None
            x1, y1, x2, y2 = self.vx[L['v1']], self.vy[L['v1']], self.vx[L['v2']], self.vy[L['v2']]
            self.lines.append(dict(i=i, x1=x1, y1=y1, x2=x2, y2=y2, f=f, b=b, sp=L.get('special', 0),
                                   args=[L.get('arg%d' % k, 0) for k in range(5)], d=L,
                                   block=bool(L.get('blocking') or L.get('blockplayers') or L.get('blockeverything')),
                                   rail=bool(L.get('jumpover')), poly=False))
        self.nbrs: list[set[int]] = [set() for _ in range(n)]
        self.sec_lines: list[list[int]] = [[] for _ in range(n)]
        for L in self.lines:
            if L['f'] is not None:
                self.sec_lines[L['f']].append(L['i'])
            if L['b'] is not None:
                self.sec_lines[L['b']].append(L['i'])
            if L['f'] is not None and L['b'] is not None and L['f'] != L['b']:
                self.nbrs[L['f']].add(L['b'])
                self.nbrs[L['b']].add(L['f'])
        self.fl = [None] * n   # sloped floor planes
        self.cl = [None] * n
        self.notes: list[str] = []
        self._polyobjects()
        self._slopes()
        self._xfloors()
        self._movers(opts)
        self._teleports()
        self._things(opts)
        self._bounds()
        self._blocks()
        self._scan_rows()

    # -- heights
    def floor_at(self, s: int, x: float, y: float) -> float:
        p = self.fl[s]
        return pz(p, x, y) if p else float(self.sec[s].get('heightfloor', 0))

    def ceil_at(self, s: int, x: float, y: float) -> float:
        p = self.cl[s]
        return pz(p, x, y) if p else float(self.sec[s].get('heightceiling', 0))

    # -- polyobjects: their lines are left out (open)
    def _polyobjects(self) -> None:
        by_v1 = collections.defaultdict(list)
        for L in self.lines:
            by_v1[L['d']['v1']].append(L)
        count = 0
        for L in self.lines:
            if L['sp'] == POLY_EXPLICIT:
                L['poly'] = True
                count += 1
            if L['sp'] != POLY_START:
                continue
            cur, seen = L, set()
            while cur is not None and cur['i'] not in seen:
                seen.add(cur['i'])
                cur['poly'] = True
                nxt = [c for c in by_v1[cur['d']['v2']] if c['i'] not in seen]
                cur = nxt[0] if nxt else None
            count += len(seen)
        self.notes.append(f'polyobject lines left out (doors open): {count}')

    # -- slopes
    def _slopes(self) -> None:
        n_align = n_thing = 0
        for L in self.lines:
            if L['sp'] != 181 or L['b'] is None:
                continue
            for s in (0, 1):
                bits = L['args'][s] & 3
                if s == 1 and bits == 0:
                    bits = (L['args'][0] >> 2) & 3
                if bits == 1:
                    self._align(L['f'], L, s)
                    n_align += 1
                elif bits == 2:
                    self._align(L['b'], L, s)
                    n_align += 1
        for t in self.m['thing']:
            ty = t.get('type', 0)
            if ty not in (9502, 9503):
                continue
            x, y = float(t['x']), float(t['y'])
            s = self.sector_slow(x, y)
            if s is None:
                continue
            ceil = ty & 1
            z = (self.ceil_at(s, x, y) if ceil else self.floor_at(s, x, y)) + float(t.get('height', 0))
            zangi = int(t.get('arg0', 0))
            zang = 179.0 if zangi >= 180 else (1.0 if zangi <= 0 else float(zangi))
            if ceil:
                zang += 180.0
            xy = math.radians(int(t.get('angle', 0)) % 360)
            za = math.radians(zang)
            nx, ny, nz = math.cos(za) * math.cos(xy), math.cos(za) * math.sin(xy), math.sin(za)
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            pl = _plane_from_normal(nx / ln, ny / ln, nz / ln, x, y, z)
            if ceil:
                self.cl[s] = pl
            else:
                self.fl[s] = pl
            n_thing += 1
        self.notes.append(f'slopes: Plane_Align {n_align}, slope things {n_thing}')

    def _align(self, s: int, L: dict, which: int) -> None:
        best, ref = 0.0, None
        for li in self.sec_lines[s]:
            M = self.lines[li]
            for vx, vy in ((M['x1'], M['y1']), (M['x2'], M['y2'])):
                d = abs((L['y1'] - vy) * (L['x2'] - L['x1']) - (L['x1'] - vx) * (L['y2'] - L['y1']))
                if d > best:
                    best, ref = d, (vx, vy)
        if ref is None:
            return
        refsec = L['b'] if L['f'] == s else L['f']
        key = 'heightfloor' if which == 0 else 'heightceiling'
        src, dst = float(self.sec[s].get(key, 0)), float(self.sec[refsec].get(key, 0))
        v1 = (L['x2'] - L['x1'], L['y2'] - L['y1'], 0.0)
        v2 = (ref[0] - L['x1'], ref[1] - L['y1'], src - dst)
        c = _cross(v1, v2)
        ln = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
        if ln == 0:
            return
        c = (c[0] / ln, c[1] / ln, c[2] / ln)
        if (c[2] < 0 and which == 0) or (c[2] > 0 and which == 1):
            c = (-c[0], -c[1], -c[2])
        pl = _plane_from_normal(c[0], c[1], c[2], L['x1'], L['y1'], dst)
        if which == 0:
            self.fl[s] = pl
        else:
            self.cl[s] = pl

    # -- 3D floors: per sector, (control sector, kind) with kind 1 solid, 2 swimmable
    def _xfloors(self) -> None:
        self.xf: list[list[tuple[int, int]]] = [[] for _ in self.sec]
        kinds = collections.Counter()
        for L in self.lines:
            if L['sp'] != 160:
                continue
            kind = L['args'][1] & 3
            if kind not in (1, 2):
                kinds['non-solid'] += 1
                continue
            for s in self.by_tag.get(L['args'][0], ()):
                self.xf[s].append((L['f'], kind))
            kinds['solid' if kind == 1 else 'swimmable'] += 1
        self.notes.append(f'3D floors: {dict(kinds)}')

    # -- movers: sector -> (floor heights it can be at, ceiling it opens to)
    def _movers(self, opts: dict) -> None:
        self.mfloors: dict[int, set[float]] = collections.defaultdict(set)
        self.mceil: dict[int, float] = {}
        self.mkind: dict[int, str] = {}
        self.dead_slabs: set[int] = set()       # control sectors that move: their slab is taken away (open)

        def fz(s): return float(self.sec[s].get('heightfloor', 0))

        def cz(s): return float(self.sec[s].get('heightceiling', 0))

        def door(s, why):
            nb = [cz(t) for t in self.nbrs[s]] or [cz(s)]
            self.mceil[s] = max(self.mceil.get(s, cz(s)), cz(s), min(nb) - 4)
            self.mkind.setdefault(s, why)

        def floors(s, why, hs=None):
            hs = hs if hs is not None else [fz(t) for t in self.nbrs[s]]
            self.mfloors[s].update([fz(s)] + list(hs))
            self.mceil[s] = max(self.mceil.get(s, cz(s)), cz(s), max([cz(t) for t in self.nbrs[s]] or [cz(s)]))
            self.mkind.setdefault(s, why)

        for L in self.lines:
            sp, a = L['sp'], L['args']
            if sp in DOOR_SPECIALS:
                targets = self.by_tag.get(a[0], ()) if a[0] else ([L['b']] if L['b'] is not None else [])
                for s in targets:
                    door(s, 'door (special %d)' % sp)
            elif sp in PLAT_SPECIALS:
                for s in self.by_tag.get(a[0], ()):
                    floors(s, 'lift (special %d)' % sp)
            elif sp in FLOOR_SPECIALS:
                for s in self.by_tag.get(a[0], ()):
                    floors(s, 'floor mover (special %d)' % sp)
            elif sp in CEIL_SPECIALS:
                for s in self.by_tag.get(a[0], ()):
                    door(s, 'ceiling mover (special %d)' % sp)
            elif sp in ACS_SPECIALS and not opts.get('duke_acs'):
                # a script run from a line: any tag among its arguments may be moved by it (Strife's doors that part)
                for t in a[1:]:
                    for s in self.by_tag.get(t, ()) if t else ():
                        if cz(s) - fz(s) < H_HIDER:
                            floors(s, 'scripted (special %d script %d)' % (sp, a[0]), [min([fz(u) for u in self.nbrs[s]] or [fz(s)])])
                            door(s, 'scripted (special %d script %d)' % (sp, a[0]))
        # sectors saved shut that a script opens by a tag it computes (HNSQUAD's gates): any tagged shut sector
        for s in range(len(self.sec)):
            if self.tags[s] and s not in self.mkind and cz(s) - fz(s) < H_CROUCH:
                door(s, 'shut tagged sector (script gate)')
        # the zone table's gates and pen doors, at their open heights
        if opts.get('zones'):
            with open(opts['zones'], 'rb') as f:
                table = tomllib.load(f)
            rows = []
            for z in table.get('zone', []):
                pen = z.get('pen') or {}
                for d in pen.get('doors', []):
                    rows.append((d['tag'], d.get('plane', 'ceiling'), d['open'], 'pen door'))
            for b in table.get('border', []):
                for g in b.get('gates', []):
                    rows.append((g['tag'], g.get('plane', 'ceiling'), g['open'], 'zone gate'))
            for tag, plane, op, why in rows:
                for s in self.by_tag.get(tag, ()):
                    if plane == 'floor':
                        self.mfloors[s].update([fz(s), float(op)])
                    else:
                        self.mceil[s] = max(self.mceil.get(s, cz(s)), float(op))
                    self.mkind[s] = why + ' %d' % tag
        # a converted Duke map: every plane its script moves, to every height it moves it to
        if opts.get('duke_acs'):
            with open(opts['duke_acs'], encoding='latin-1') as f:
                src = f.read()
            moves = collections.defaultdict(lambda: ([], []))
            for m in re.finditer(r'\b(Floor|Ceiling)_MoveToValue\(\s*(\d+)\s*,\s*[^,]+,\s*(-?\d+)', src):
                moves[int(m.group(2))][0 if m.group(1) == 'Floor' else 1].append(float(m.group(3)))
            for m in re.finditer(r'\bDK_PLANE_TO\(\s*(\d)\s*,\s*(\d+)\s*,\s*[^,]+,\s*(-?\d+)', src):
                moves[int(m.group(2))][int(m.group(1))].append(float(m.group(3)))
            ctrl = {c for lst in self.xf for c, _k in lst}
            for tag, (fs, cs) in moves.items():
                for s in self.by_tag.get(tag, ()):
                    if s in ctrl:
                        self.dead_slabs.add(s)
                        continue
                    if fs:
                        self.mfloors[s].update([fz(s)] + fs)
                    self.mceil[s] = max([self.mceil.get(s, cz(s)), cz(s)] + cs)
                    self.mkind.setdefault(s, 'Duke op (script)')
        for s in list(self.mfloors):
            if len(self.mfloors[s]) <= 1:
                del self.mfloors[s]
        self.notes.append(f'movers: {len(self.mkind)} sectors ({dict(collections.Counter(k.split(" (")[0] for k in self.mkind.values()))}), '
                          f'{len(self.dead_slabs)} moving 3D floor slabs taken away')

    # -- teleports
    def _teleports(self) -> None:
        dests = collections.defaultdict(list)
        for t in self.m['thing']:
            if t.get('type') in TELE_DEST:
                dests[int(t.get('id', 0))].append(t)
        self.tele = []
        for L in self.lines:
            if L['sp'] not in TELE_SPECIALS:
                continue
            tid, tag = L['args'][0], L['args'][TELE_SPECIALS[L['sp']]]
            ds = dests.get(tid, []) if tid else [t for ts in dests.values() for t in ts]
            if tag:
                ds = [t for t in ds if (self.sector_slow(float(t['x']), float(t['y'])) or -1) in self.by_tag.get(tag, ())]
            if ds:
                self.tele.append((L, [(float(t['x']), float(t['y'])) for t in ds]))
        self.notes.append(f'teleport lines with a destination: {len(self.tele)}')

    # -- solid things
    def _things(self, opts: dict) -> None:
        texts = []
        for k in ('actors', 'strife_decorate'):
            if opts.get(k) and os.path.exists(opts[k]):
                with open(opts[k], encoding='latin-1') as f:
                    texts.append(f.read())
        if texts and opts.get('engine_actors') and os.path.isdir(opts['engine_actors']):
            for root, _d, files in os.walk(opts['engine_actors']):
                for fn in files:
                    if fn.endswith('.txt'):
                        with open(os.path.join(root, fn), encoding='latin-1') as f:
                            texts.append(f.read())
        solid = solid_things(decorate_actors(texts)) if texts else {}
        self.solids = []
        for t in self.m['thing']:
            rh = solid.get(t.get('type'))
            if rh:
                self.solids.append((float(t['x']), float(t['y']), rh[0], rh[1]))
        self.notes.append(f'solid things: {len(self.solids)}')

    # -- point in sector
    def _bounds(self) -> None:
        self.x0 = math.floor(min(self.vx) / STEP) * STEP - STEP
        self.y0 = math.floor(min(self.vy) / STEP) * STEP - STEP
        self.W = int((max(self.vx) - self.x0) // STEP) + 2
        self.H = int((max(self.vy) - self.y0) // STEP) + 2

    def _blocks(self) -> None:
        self.blk: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for L in self.lines:
            if L['poly']:
                continue
            bx0, bx1 = int(min(L['x1'], L['x2']) // 64), int(max(L['x1'], L['x2']) // 64)
            by0, by1 = int(min(L['y1'], L['y2']) // 64), int(max(L['y1'], L['y2']) // 64)
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    if seg_box(L['x1'], L['y1'], L['x2'], L['y2'], bx * 64 - 1, by * 64 - 1, bx * 64 + 65, by * 64 + 65):
                        self.blk[(bx, by)].append(L['i'])
        self.tblk: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for i, (x, y, r, _h) in enumerate(self.solids):
            for bx in range(int((x - r) // 64), int((x + r) // 64) + 1):
                for by in range(int((y - r) // 64), int((y + r) // 64) + 1):
                    self.tblk[(bx, by)].append(i)

    def wall_between(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """A one-sided or blocking line crosses the segment (railings do not: a jump clears them)."""
        for li in self.lines_near(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)):
            L = self.lines[li]
            if (L['b'] is None or L['block']) and not L['poly'] and \
                    seg_seg(x1, y1, x2, y2, L['x1'], L['y1'], L['x2'], L['y2']) is not None:
                return True
        return False

    def lines_near(self, x0: float, y0: float, x1: float, y1: float) -> set[int]:
        out: set[int] = set()
        for bx in range(int(x0 // 64), int(x1 // 64) + 1):
            for by in range(int(y0 // 64), int(y1 // 64) + 1):
                out.update(self.blk.get((bx, by), ()))
        return out

    def _row_cross(self, y: float):
        xs = []
        for L in self.lines:
            if L['poly']:
                continue
            y1, y2 = L['y1'], L['y2']
            if (y1 <= y < y2) or (y2 <= y < y1):
                x = L['x1'] + (y - y1) * (L['x2'] - L['x1']) / (y2 - y1)
                east = L['f'] if y2 > y1 else L['b']
                xs.append((x, east))
        xs.sort(key=lambda v: v[0])
        return [v[0] for v in xs], [v[1] for v in xs]

    def _scan_rows(self) -> None:
        """The sector under every lattice point, by a scan line per row."""
        self.cell_sec: list[list] = []
        for j in range(self.H):
            y = self.y0 + j * STEP + STEP / 2
            xs, secs = self._row_cross(y)
            row = []
            for i in range(self.W):
                x = self.x0 + i * STEP + STEP / 2
                k = bisect.bisect_right(xs, x) - 1
                row.append(secs[k] if k >= 0 else None)
            self.cell_sec.append(row)

    def sector_slow(self, x: float, y: float):
        xs, secs = self._row_cross(y)
        k = bisect.bisect_right(xs, x) - 1
        return secs[k] if k >= 0 else None

    def pos(self, i: int, j: int) -> tuple[float, float]:
        return self.x0 + i * STEP + STEP / 2, self.y0 + j * STEP + STEP / 2

    def ij(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.x0) // STEP), int((y - self.y0) // STEP)

    # -- the body at a point
    def surfaces(self, s: int, x: float, y: float) -> tuple[list[float], float, list[tuple[float, float]], list[tuple[float, float]]]:
        """floors (states), ceiling (most open), solid slabs (bottom, top), swimmable slabs."""
        fs = sorted(self.mfloors[s]) if s in self.mfloors else [self.floor_at(s, x, y)]
        c = self.mceil.get(s, self.ceil_at(s, x, y))
        if s in self.mceil:
            c = max(c, self.ceil_at(s, x, y))
        solid, swim = [], []
        for ctl, kind in self.xf[s]:
            if ctl in self.dead_slabs:
                continue
            b, t = self.floor_at(ctl, x, y), self.ceil_at(ctl, x, y)
            if t <= b:
                continue
            (solid if kind == 1 else swim).append((b, t))
        return fs, c, solid, swim

    def box(self, x: float, y: float, r: float):
        """(sectors the box touches, railing floors, blocked)"""
        bx0, by0, bx1, by1 = x - r + EPS, y - r + EPS, x + r - EPS, y + r - EPS
        secs, rails = set(), []
        for li in self.lines_near(bx0, by0, bx1, by1):
            L = self.lines[li]
            if not seg_box(L['x1'], L['y1'], L['x2'], L['y2'], bx0, by0, bx1, by1):
                continue
            if L['b'] is None or L['block']:
                return secs, rails, True
            secs.add(L['f'])
            secs.add(L['b'])
            if L['rail']:
                rails.append(max(self.floor_at(L['f'], x, y), self.floor_at(L['b'], x, y)) + 32)
        for bx in range(int(bx0 // 64), int(bx1 // 64) + 1):
            for by in range(int(by0 // 64), int(by1 // 64) + 1):
                for ti in self.tblk.get((bx, by), ()):
                    tx, ty, tr, _th = self.solids[ti]
                    if abs(tx - x) < tr + r and abs(ty - y) < tr + r:
                        return secs, rails, True
        return secs, rails, False

    def stand(self, x: float, y: float, center: int, r: float, h_min: float) -> list[tuple]:
        """Every height a body stands at here: (floor, ceiling, water top or None, mover sector or -1)."""
        secs, rails, blocked = self.box(x, y, r)
        if blocked:
            return []
        secs.add(center)
        info = {s: self.surfaces(s, x, y) for s in secs}
        cands = set()
        for s, (fs, c, solid, _sw) in info.items():
            cands.update(fs)
            cands.update(t for _b, t in solid)
        cands.update(rails)
        out = {}
        for z0 in sorted(cands):
            floor = max(rails) if rails and max(rails) <= z0 + STEP_UP else -1e9
            ok = True
            for s, (fs, c, solid, _sw) in info.items():
                under = [f for f in fs if f <= z0 + STEP_UP]
                best = max(under) if under else min(fs)
                for b, t in solid:
                    if t <= z0 + STEP_UP and t > best:
                        best = t
                floor = max(floor, best)
            if floor > z0 + STEP_UP + 0.5:
                ok = False
            if not ok:
                continue
            ceil = 1e9
            for s, (fs, c, solid, _sw) in info.items():
                ceil = min(ceil, c)
                for b, t in solid:
                    if t > floor + 0.5:
                        ceil = min(ceil, b)
            if ceil - floor < h_min:
                continue
            water = None
            for b, t in info[center][3]:
                if b - 1 <= floor < t:
                    water = t if water is None else max(water, t)
            key = int(round(floor))
            if key not in out:
                out[key] = (floor, ceil, water, center if center in self.mfloors else -1)
        return list(out.values())


# ---------------------------------------------------------------------------------------------------- the graph

class Truth:
    """Nodes (lattice point, floor) where a hider stands, and the moves between them by tier."""

    def __init__(self, geo: Geo, log: list[str]) -> None:
        self.g = geo
        self.nodes: list[tuple] = []          # (i, j, floor, ceiling, water, mover, crouch only, big body fits)
        self.at: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for j in range(geo.H):
            for i in range(geo.W):
                s = geo.cell_sec[j][i]
                if s is None:
                    continue
                x, y = geo.pos(i, j)
                for floor, ceil, water, mover in geo.stand(x, y, s, R_HIDER, H_CROUCH):
                    crouch = ceil - floor < H_HIDER
                    self.at[(i, j)].append(len(self.nodes))
                    self.nodes.append((i, j, floor, ceil, water, mover, crouch, None))
        log.append(f'nodes: {len(self.nodes)} lattice points a hider stands on ({len(self.nodes) * STEP * STEP / 1e6:.2f} M square units)')
        self.edges: list[list[tuple[int, int, str]]] = [[] for _ in self.nodes]   # (to, tier, kind)
        self._link()
        n_e = sum(len(e) for e in self.edges)
        log.append(f'moves: {n_e} ({dict(collections.Counter(k for es in self.edges for _t, _r, k in es))})')

    def big_fits(self, n: int) -> bool:
        i, j, floor, _c, _w, _m, _cr, big = self.nodes[n]
        if big is None:
            x, y = self.g.pos(i, j)
            s = self.g.cell_sec[j][i]
            big = any(abs(f - floor) <= STEP_UP and c - f >= H_BIG for f, c, _w2, _m2 in self.g.stand(x, y, s, R_BIG, H_BIG))
            self.nodes[n] = self.nodes[n][:7] + (big,)
        return big

    def _link(self) -> None:
        N = self.nodes
        DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        for a, (i, j, za, ca, wa, ma, _cr, _b) in enumerate(N):
            reach = za + STEP_UP
            if wa is not None:
                # a swimmer rises in his own column only up to its ceiling: a solid 3D floor laid on the water (DEATHROW's
                # submarine hull, its floor slab on the harbour's water) is no surface to climb out from
                reach = max(reach, min(wa + SWIM_OUT, ca - H_CROUCH))
            edge = False
            for di, dj in DIRS:
                bs = self.at.get((i + di, j + dj))
                if not bs:
                    edge = True
                    continue
                walk = [b for b in bs if N[b][2] <= reach + 0.5 and max(za, N[b][2]) + H_CROUCH <= N[b][3] + 0.5]
                if walk:
                    b = max(walk, key=lambda b: N[b][2])
                    zb = N[b][2]
                    self.edges[a].append((b, T_WALK, 'swim' if wa is not None and zb > za + STEP_UP else ('drop' if zb < za - STEP_UP else 'walk')))
                    if zb < za - STEP_UP:
                        edge = True
                else:
                    edge = True
                for b in bs:
                    zb = N[b][2]
                    if zb <= reach + 0.5:
                        continue
                    if ca < zb + 32:
                        continue
                    if zb <= za + JUMP_RISE:
                        self.edges[a].append((b, T_JUMP, 'jump'))
                    elif zb <= za + CLASS_RISE:
                        self.edges[a].append((b, T_CLASS, 'climb'))
            # riding a mover, swimming up and down
            same = self.at[(i, j)]
            if len(same) > 1:
                for b in same:
                    if b == a:
                        continue
                    zb = N[b][2]
                    if ma >= 0 and N[b][5] == ma:
                        self.edges[a].append((b, T_WALK, 'ride'))
                    elif wa is not None and zb > za and zb <= min(wa + SWIM_OUT, ca + 0.5):
                        self.edges[a].append((b, T_WALK, 'swim'))
            if edge:
                self._gaps(a, DIRS)
        self._tele()

    def _gaps(self, a: int, DIRS) -> None:
        """Jumps across a gap: straight on over lattice points that are lower (or void) to a floor no higher."""
        N = self.nodes
        i, j, za, ca, _w, _m, _c, _b = N[a]
        for di, dj in DIRS:
            dist = STEP * (math.sqrt(2) if di and dj else 1)
            k = 2
            while k * dist <= GAP_CLASS:
                pts = self.at.get((i + di * k, j + dj * k))
                mid = self.at.get((i + di * (k - 1), j + dj * (k - 1)), [])
                # the way across: no floor in between that stands over the jump, and a void stops it (a wall)
                if not mid and self.g.cell_sec[min(max(j + dj * (k - 1), 0), self.g.H - 1)][min(max(i + di * (k - 1), 0), self.g.W - 1)] is None:
                    break
                if any(N[m][2] > za + 36 and N[m][2] < za + H_HIDER + 36 for m in mid):
                    break
                if any(N[m][2] >= za - STEP_UP and N[m][2] <= za + STEP_UP for m in mid):
                    break        # walkable in between: not a gap
                if self.g.wall_between(*self.g.pos(i + di * (k - 1), j + dj * (k - 1)), *self.g.pos(i + di * k, j + dj * k)):
                    break        # a one-sided or blocking line across the way (TARNHILL's blockeverything cut at x -320 was jumped)
                if pts:
                    for b in pts:
                        zb = N[b][2]
                        if zb > za + STEP_UP or zb < za - 2 * STEP_UP - k * 4:
                            continue
                        tier = T_JUMP if k * dist <= GAP_JUMP and zb <= za + 4 else T_CLASS
                        self.edges[a].append((b, tier, 'gapjump'))
                k += 1

    def _tele(self) -> None:
        g, N = self.g, self.nodes
        n = 0
        for L, dests in g.tele:
            outs = []
            for x, y in dests:
                ij = g.ij(x, y)
                best = None
                for di in (0, -1, 1, -2, 2):
                    for dj in (0, -1, 1, -2, 2):
                        for b in self.at.get((ij[0] + di, ij[1] + dj), ()):
                            if best is None:
                                best = b
                outs.append(best)
            outs = [b for b in outs if b is not None]
            if not outs:
                continue
            x0, x1 = min(L['x1'], L['x2']) - R_HIDER, max(L['x1'], L['x2']) + R_HIDER
            y0, y1 = min(L['y1'], L['y2']) - R_HIDER, max(L['y1'], L['y2']) + R_HIDER
            i0, j0 = g.ij(x0, y0)
            i1, j1 = g.ij(x1, y1)
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    x, y = g.pos(i, j)
                    if not seg_box(L['x1'], L['y1'], L['x2'], L['y2'], x - R_HIDER - 8, y - R_HIDER - 8, x + R_HIDER + 8, y + R_HIDER + 8):
                        continue
                    side = (L['x2'] - L['x1']) * (y - L['y1']) - (L['y2'] - L['y1']) * (x - L['x1'])
                    if side > 0:          # left of the line = its back: crossed from the front only
                        continue
                    for a in self.at.get((i, j), ()):
                        for b in outs:
                            self.edges[a].append((b, T_WALK, 'teleport'))
                            n += 1

    def flood(self, starts: list[int]) -> list[int]:
        """Lowest tier each node is reached with (3: never)."""
        tier = [3] * len(self.nodes)
        for t in (T_WALK, T_JUMP, T_CLASS):
            q = collections.deque()
            if t == T_WALK:
                for s in starts:
                    tier[s] = T_WALK
                    q.append(s)
            else:
                q.extend(n for n in range(len(self.nodes)) if tier[n] < t)
            while q:
                a = q.popleft()
                for b, et, _k in self.edges[a]:
                    if et <= t and tier[b] > t:
                        tier[b] = t
                        q.append(b)
        return tier

    def back_reach(self, starts: list[int], tier_max: int) -> list[bool]:
        """Nodes from which a start is reached again by moves of at most this tier."""
        rev = [[] for _ in self.nodes]
        for a, es in enumerate(self.edges):
            for b, t, _k in es:
                if t <= tier_max:
                    rev[b].append(a)
        ok = [False] * len(self.nodes)
        q = collections.deque(starts)
        for s in starts:
            ok[s] = True
        while q:
            b = q.popleft()
            for a in rev[b]:
                if not ok[a]:
                    ok[a] = True
                    q.append(a)
        return ok

    def node_at(self, x: float, y: float, z: float, slack: int = 2):
        i, j = self.g.ij(x, y)
        best, bd = None, 1e18
        for di in range(-slack, slack + 1):
            for dj in range(-slack, slack + 1):
                for n in self.at.get((i + di, j + dj), ()):
                    d = (di * di + dj * dj) * STEP * STEP + (self.nodes[n][2] - z) ** 2 * 4
                    if d < bd:
                        best, bd = n, d
        return best


# ---------------------------------------------------------------------------------------------------- comparison

def load_seek_build(root: str):
    spec = importlib.util.spec_from_file_location('seek_build', os.path.join(root, 'tools', 'seek-build.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nav_cells(sb, path: str, zones: str | None) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]], dict]:
    """The navigation cells' points, and the seekers' search spots (cells), read back from the library."""
    nav = sb.read_nav(path)
    zz = [v - (1 << 32) if v & 0x80000000 else v for v in nav['nvZ']]
    cells = [(((v >> 16) & 0xFFFF) + nav['X0'], (v & 0xFFFF) + nav['Y0'], zz[c]) for c, v in enumerate(nav['nvXY'])]
    table = None
    if zones:
        with open(zones, 'rb') as f:
            table = tomllib.load(f)
    d = sb.build(nav, table, [])
    spots = []
    for c in d.get('spot_cell', []):
        spots.append(cells[c])
    return cells, spots, nav


def seeker_cells(sb, nav: dict, cells: list[tuple[int, int, int]], things: list[dict]) -> list[bool]:
    """Cells the seekers can walk to by the data's own links (every kind but avoid; a gate counts as open, and a
    teleporter link is not followed: its far cell is in its record) from the cells nearest their team starts (5081),
    or every start on a map without them. A cell outside this set exists but no seeker gets there (DEATHROW's
    harbour, 2026-12-11: its compartment has starts of its own and no link to the rest)."""
    W, H = nav['W'], nav['H']
    col, nxt, storey, link = nav['nvCol'], nav['nvNext'], nav['nvStorey'], nav['nvLink']
    gx_of = [(x - nav['X0']) // sb.GRID for x, _y, _z in cells]
    gy_of = [(y - nav['Y0']) // sb.GRID for _x, y, _z in cells]

    def nbr(c: int, d: int) -> int:
        gx, gy = gx_of[c] + sb.DX[d], gy_of[c] + sb.DY[d]
        if gx < 0 or gy < 0 or gx >= W or gy >= H:
            return -1
        m = col[gx + gy * W] - 1
        k = (storey[c] >> (d * 2)) & 3
        while k > 0 and m >= 0:
            m = nxt[m] - 1
            k -= 1
        return m
    kinds = {5081} if any(t.get('type') == 5081 for t in things) else {1, 2, 3, 4, 4001, 4002, 4003, 4004, 5080}
    seeds = set()
    for t in things:
        if t.get('type') in kinds:
            x, y = float(t['x']), float(t['y'])
            seeds.add(min(range(len(cells)), key=lambda c: (cells[c][0] - x) ** 2 + (cells[c][1] - y) ** 2))
    ok = [False] * len(cells)
    stack = list(seeds)
    for c in seeds:
        ok[c] = True
    while stack:
        c = stack.pop()
        lk = link[c]
        for d in range(8):
            k = (lk >> (d * 4)) & 15
            if k == 0 or k == sb.K_AVOID or k == sb.K_TELE:
                continue
            m = nbr(c, d)
            if m >= 0 and not ok[m]:
                ok[m] = True
                stack.append(m)
    return ok


def covered_by(truth: Truth, pts: list[tuple[int, int, int]], steps: int) -> list[bool]:
    seeds = []
    for x, y, z in pts:
        n = truth.node_at(x, y, z, slack=1)
        if n is not None and abs(truth.nodes[n][2] - z) <= STEP_UP + 8:
            seeds.append(n)
    cov = [False] * len(truth.nodes)
    dist = {}
    q = collections.deque()
    for s in seeds:
        if s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        a = q.popleft()
        cov[a] = True
        if dist[a] >= steps:
            continue
        for b, t, k in truth.edges[a]:
            if t == T_WALK and k in ('walk', 'drop', 'swim', 'ride') and b not in dist:
                dist[b] = dist[a] + 1
                q.append(b)
    return cov


def sight_clear(g: Geo, x1: float, y1: float, z1: float, x2: float, y2: float, z2: float) -> bool:
    """A line of sight in the plan and through every line's opening on the way, and through no solid 3D floor (sampled
    every STEP units: DEATHROW's submarine hull is strips 3 to 48 wide; the inside was counted seen through them)."""
    m = max(1, int(max(math.hypot(x2 - x1, y2 - y1) / STEP, abs(z2 - z1) / 4)) + 1)   # a slab 4 thick is not stepped over
    for k in range(1, m):
        px, py = x1 + (x2 - x1) * k / m, y1 + (y2 - y1) * k / m
        i, j = g.ij(px, py)
        if not (0 <= j < len(g.cell_sec) and 0 <= i < len(g.cell_sec[j])):
            continue
        sec = g.cell_sec[j][i]
        if sec is None or sec < 0 or not g.xf[sec]:
            continue
        pz_ = z1 + (z2 - z1) * k / m
        if any(b < pz_ < t for b, t in g.surfaces(sec, px, py)[2]):
            return False
    seen = set()
    n = max(1, int(math.hypot(x2 - x1, y2 - y1) // 48) + 1)
    for k in range(n + 1):
        px, py = x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n
        for bx in (int((px - 24) // 64), int((px + 24) // 64)):
            for by in (int((py - 24) // 64), int((py + 24) // 64)):
                for li in g.blk.get((bx, by), ()):
                    if li in seen:
                        continue
                    seen.add(li)
                    L = g.lines[li]
                    t = seg_seg(x1, y1, x2, y2, L['x1'], L['y1'], L['x2'], L['y2'])
                    if t is None:
                        continue
                    if L['b'] is None:
                        return False
                    cx, cy, cz = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, z1 + (z2 - z1) * t
                    lo = max(g.floor_at(L['f'], cx, cy), g.floor_at(L['b'], cx, cy))
                    hi = min(g.mceil.get(L['f'], g.ceil_at(L['f'], cx, cy)), g.mceil.get(L['b'], g.ceil_at(L['b'], cx, cy)))
                    if not (lo < cz < hi):
                        return False
    return True


def seen_from_spots(truth: Truth, spots: list[tuple[int, int, int]], want: list[bool]) -> list[bool]:
    g = truth.g
    grid = collections.defaultdict(list)
    for x, y, z in spots:
        grid[(int(x // 256), int(y // 256))].append((x, y, z))
    seen = [False] * len(truth.nodes)
    R2 = SIGHT_RANGE * SIGHT_RANGE
    for n, w in enumerate(want):
        if not w:
            continue
        i, j, z, _c, _w, _m, _cr, _b = truth.nodes[n]
        x, y = g.pos(i, j)
        cand = []
        gx, gy = int(x // 256), int(y // 256)
        for bx in range(gx - 3, gx + 4):
            for by in range(gy - 3, gy + 4):
                for sx, sy, sz in grid.get((bx, by), ()):
                    d2 = (sx - x) ** 2 + (sy - y) ** 2
                    if d2 <= R2:
                        cand.append((d2, sx, sy, sz))
        cand.sort()
        # the 40 nearest, then 40 spread over the rest (with nearer ones all blocked a far one often sees: a deck seen
        # from a bank across the water, not from the spots in the water under it)
        far = cand[40:]
        for _d2, sx, sy, sz in cand[:40] + far[::max(1, len(far) // 40)]:
            if sight_clear(g, sx, sy, sz + EYE, x, y, z + 40) or sight_clear(g, sx, sy, sz + EYE, x, y, z + 12):
                seen[n] = True
                break
    return seen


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


def components(nodes_in: set[int], truth: Truth) -> list[list[int]]:
    """Groups of the given nodes joined by any move between them (either way)."""
    adj = collections.defaultdict(set)
    for a in nodes_in:
        for b, _t, k in truth.edges[a]:
            if b in nodes_in and k != 'teleport':
                adj[a].add(b)
                adj[b].add(a)
    out, seen = [], set()
    for s in sorted(nodes_in):
        if s in seen:
            continue
        comp, q = [], [s]
        seen.add(s)
        while q:
            a = q.pop()
            comp.append(a)
            for b in adj[a]:
                if b not in seen:
                    seen.add(b)
                    q.append(b)
        out.append(comp)
    return out


def classify(truth: Truth, comp: list[int], tier: list[int], cov: list[bool], back: list[bool], pens: list,
             zones_poly: list, polylines: list) -> tuple[str, str]:
    """(cause, how a player gets there) of one gap."""
    g, N = truth.g, truth.nodes
    cs = set(comp)
    # moves into the gap from outside it
    into = collections.Counter()
    for a in _sources(truth, cs):
        for b, t, k in truth.edges[a]:
            if b in cs:
                into[(k, t, cov[a])] += 1
    kinds = {k for (k, _t, _c) in into}
    pts = [g.pos(N[n][0], N[n][1]) for n in comp]
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    if pens and all(any(in_poly(p, x, y) for p in pens) for x, y in pts[:: max(1, len(pts) // 8)]):
        return 'intentional: seeker pen', 'the pen door'
    if zones_poly and not any(any(in_poly(p, x, y) for p in zones_poly) for x, y in pts[:: max(1, len(pts) // 16)]):
        # a hider gets there, yet no zone holds it: the zone table's borders (or a gate) leak, the bots are not at fault
        return 'outside every zone', how_of(kinds)
    t_min = min(tier[n] for n in comp)
    if t_min == T_CLASS:
        return 'ledge or roof: class move only', 'a class move (wall climb, grapple, double or charge jump, jetpack)'
    how = how_of(kinds)
    if t_min == T_JUMP:
        rises = [N[b][2] - N[a][2] for a in _sources(truth, cs) for b, t, k in truth.edges[a] if b in cs and k == 'jump']
        if 'gapjump' in kinds and not rises:
            return 'jump across a gap (not modelled)', 'a running jump across a gap'
        if rises and min(rises) <= g.nav_jump + 1:
            # where the jumps the data allows land: on a floor only a moved sector gives (DEATHROW gap 8: a hatch, sector
            # 186, lowered from 199 to 152 by a Duke script), or where the data's body has no room (DEATHROW gap 13: a
            # strip 59 under its ceiling, room for the 56-tall classes, not the 64-tall Berserker; a jump lets go of
            # crouch, p_user.cpp:3763-3766, so he cannot land there crouched either)
            lands = [b for a in _sources(truth, cs) for b, t, k in truth.edges[a]
                     if b in cs and k == 'jump' and N[b][2] - N[a][2] <= g.nav_jump + 1]
            moved = [b for b in lands if _moved_floor(g, *g.pos(N[b][0], N[b][1]), N[b][2])]
            if lands and len(moved) == len(lands):
                k = g.mkind.get(_moved_floor(g, *g.pos(N[moved[0]][0], N[moved[0]][1]), N[moved[0]][2]), 'sector')
                return f'mover not modelled: {k}', f'a jump of {min(rises):.0f} onto a floor a mover brings'
            if lands and not any(truth.big_fits(b) for b in lands):
                return ('builder threshold: body size (radius 16 / height 56 fits, the data\'s radius 24 / height 64 does not)',
                        f'a jump of {min(rises):.0f}')
            return 'builder threshold: jump link missing', f'a jump of {min(rises):.0f}'
        return 'jump higher than the data allows (44)', f'a jump of {min(rises) if rises else 0:.0f}'
    if sum(1 for n in comp if back[n]) * 2 < len(comp):     # most of it: its rim may still lead back
        return 'pit: no way back to a start on foot', how
    mover_secs = collections.Counter()
    for n in comp:
        s = g.cell_sec[N[n][1]][N[n][0]]
        if s in g.mkind:
            mover_secs[g.mkind[s]] += 1
    if 'teleport' in kinds and not (kinds - {'teleport'}):
        return 'teleporter', 'a teleporter'
    if all(N[n][4] is not None for n in comp) or ('swim' in kinds and not (kinds - {'swim', 'teleport'})):
        return 'water', 'swimming'
    if any(_near_poly(mx, my, pts, polylines)):
        return 'polyobject door state', how
    if mover_secs or 'ride' in kinds:
        k = mover_secs.most_common(1)[0][0] if mover_secs else 'lift'
        return f'mover not modelled: {k}', how
    if all(N[n][6] for n in comp):
        return 'builder threshold: crouch only', how
    big = sum(1 for n in comp if truth.big_fits(n))
    if big < len(comp) * 0.5:
        return 'builder threshold: body size (radius 16 / height 56 fits, the data\'s radius 24 / height 64 does not)', how
    return 'builder: link or cell missing', how


def _moved_floor(g: Geo, x: float, y: float, z: float):
    """The mover sector whose moved state (not its resting floor) is the floor at z for a hider's box at (x, y), or None."""
    secs, _rails, _b = g.box(x, y, R_HIDER)
    secs.add(g.sector_slow(x, y))
    for s in secs:
        if s is not None and s in g.mfloors and abs(float(g.sec[s].get('heightfloor', 0)) - z) >= 1 \
                and any(abs(f - z) < 1 for f in g.mfloors[s]):
            return s
    return None


def how_of(kinds: set) -> str:
    return ', '.join(sorted(kinds)) or 'unknown'


def _sources(truth: Truth, cs: set[int]):
    """Nodes outside the set with a move into it (computed through a reverse index, cached)."""
    rev = getattr(truth, '_rev', None)
    if rev is None:
        rev = [[] for _ in truth.nodes]
        for a, es in enumerate(truth.edges):
            for b, _t, _k in es:
                rev[b].append(a)
        truth._rev = rev
    out = set()
    for b in cs:
        for a in rev[b]:
            if a not in cs:
                out.add(a)
    return out


def _near_poly(mx: float, my: float, pts: list, polylines: list):
    for L in polylines:
        for x, y in pts[:: max(1, len(pts) // 16)]:
            if seg_box(L['x1'], L['y1'], L['x2'], L['y2'], x - 64, y - 64, x + 64, y + 64):
                yield True
                return
    yield False


# ---------------------------------------------------------------------------------------------------- drawing

FONT = {'0': '111101101101111', '1': '010110010010111', '2': '111001111100111', '3': '111001111001111',
        '4': '101101111001001', '5': '111100111001111', '6': '111100111101111', '7': '111001010010010',
        '8': '111101111101111', '9': '111101111001111'}


def write_png(path: str, w: int, h: int, rgb: bytearray) -> None:
    raw = b''.join(b'\0' + bytes(rgb[y * w * 3:(y + 1) * w * 3]) for y in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + \
        chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    with open(path + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(path + '.tmp', path)


LEGEND = [('covered by the navigation data', (40, 110, 40)), ('covered, seen from no search spot', (200, 190, 40)),
          ('gap: walk', (230, 40, 40)), ('gap: jump', (255, 140, 0)), ('gap: class move', (200, 60, 220)),
          ('intentional (pen)', (60, 90, 200)), ('navigation cell', (255, 255, 255))]


def draw(path: str, truth: Truth, tier: list[int], cov: list[bool], seen: list[bool] | None, gaps: list[dict],
         cells: list, scale: float = 0.125, heat: dict | None = None) -> tuple[float, float, float]:
    g, N = truth.g, truth.nodes
    live = [g.pos(N[n][0], N[n][1]) for n in range(len(N)) if tier[n] <= T_CLASS] or [(g.x0, g.y0)]
    bx0, by0 = min(p[0] for p in live) - 64, min(p[1] for p in live) - 64
    bx1, by1 = max(p[0] for p in live) + 64, max(p[1] for p in live) + 64
    scale = max(scale, min(0.5, 1800 / max(bx1 - bx0, by1 - by0)))
    W, H = int((bx1 - bx0) * scale) + 4, int((by1 - by0) * scale) + 4
    rgb = bytearray(W * H * 3)

    def px(x: float, y: float):
        return int((x - bx0) * scale) + 2, H - 3 - int((y - by0) * scale)

    def put(x: int, y: int, c) -> None:
        if 0 <= x < W and 0 <= y < H:
            o = (y * W + x) * 3
            rgb[o:o + 3] = bytes(c)

    def rect(x: float, y: float, c) -> None:
        cx, cy = px(x - STEP / 2, y + STEP / 2)
        sz = max(1, int(STEP * scale))
        for dx in range(sz):
            for dy in range(sz):
                put(cx + dx, cy + dy, c)

    in_gap = {}
    for gp in gaps:
        for n in gp['nodes']:
            in_gap[n] = gp
    order = sorted(range(len(N)), key=lambda n: (n in in_gap, N[n][2]))
    for n in order:
        if tier[n] > T_CLASS:
            continue
        x, y = g.pos(N[n][0], N[n][1])
        if n in in_gap:
            gp = in_gap[n]
            c = (60, 90, 200) if gp['cause'].startswith('intentional') else LEGEND[2 + min(gp['tier'], 2)][1]
        elif cov[n]:
            c = (40, 110, 40) if (seen is None or seen[n]) else (200, 190, 40)
            if heat is not None:
                c = (40, 110, 40) if heat.get((N[n][0] // 4, N[n][1] // 4)) else (20, 60, 140)
        else:
            continue
        rect(x, y, c)
    for L in g.lines:
        if L['poly']:
            continue
        one = L['b'] is None or L['block']
        if not one:
            fa, fb = g.floor_at(L['f'], L['x1'], L['y1']), g.floor_at(L['b'], L['x1'], L['y1'])
            if abs(fa - fb) <= STEP_UP:
                continue
        c = (150, 150, 150) if one else (85, 85, 85)
        x1, y1 = px(L['x1'], L['y1'])
        x2, y2 = px(L['x2'], L['y2'])
        n = max(abs(x2 - x1), abs(y2 - y1), 1)
        for k in range(n + 1):
            put(x1 + (x2 - x1) * k // n, y1 + (y2 - y1) * k // n, c)
    for x, y, _z in cells:
        put(*px(x, y), (255, 255, 255))
    for gp in gaps:
        if gp['cause'].startswith('intentional'):
            continue
        x, y = px(gp['x'], gp['y'])
        label = str(gp['no'])
        for k, ch in enumerate(label):
            bits = FONT[ch]
            for r in range(5):
                for c_ in range(3):
                    if bits[r * 3 + c_] == '1':
                        for dx in range(2):
                            for dy in range(2):
                                put(x + 8 + k * 8 + c_ * 2 + dx, y - 5 + r * 2 + dy, (255, 255, 255))
    write_png(path, W, H, rgb)
    return bx0, by1, scale


# ---------------------------------------------------------------------------------------------------- main

def run_map(args: dict) -> dict:
    log: list[str] = []
    m = load_map(args['wad'], args['lump'])
    geo = Geo(m, args)
    log += ['geometry: ' + s for s in geo.notes]
    truth = Truth(geo, log)
    starts = []
    for t in m['thing']:
        if t.get('type') in (1, 2, 3, 4, 4001, 4002, 4003, 4004, 5080, 5081):
            x, y = float(t['x']), float(t['y'])
            n = truth.node_at(x, y, geo.floor_at(geo.sector_slow(x, y) or 0, x, y))
            if n is not None:
                starts.append(n)
    tier = truth.flood(starts)
    back = truth.back_reach(starts, T_WALK)
    reach = [t <= T_CLASS for t in tier]
    by_t = collections.Counter(tier[n] for n in range(len(truth.nodes)) if reach[n])
    area = lambda k: k * STEP * STEP / 1e6  # noqa: E731
    log.append(f'starts: {len(starts)}; reachable: walk {area(by_t[0]):.2f} M, jump {area(by_t[1]):.2f} M, class move {area(by_t[2]):.2f} M '
               f'({by_t[0]} / {by_t[1]} / {by_t[2]} nodes); not reached {area(len(truth.nodes) - sum(by_t.values())):.2f} M')
    sb = load_seek_build(args['root'])
    cells, spots, nav = nav_cells(sb, args['nav'], args.get('zones'))
    reach_c = seeker_cells(sb, nav, cells, m['thing'])
    cov = covered_by(truth, [c for c, ok in zip(cells, reach_c) if ok], COVER_STEPS)
    cut = covered_by(truth, [c for c, ok in zip(cells, reach_c) if not ok], COVER_STEPS)
    log.append(f'cells no seeker reaches by the data\'s links: {reach_c.count(False)} of {len(cells)}')
    pens, zpolys = [], []
    if args.get('zones'):
        with open(args['zones'], 'rb') as f:
            table = tomllib.load(f)
        for z in table.get('zone', []):
            if z.get('pen'):
                pens.append(z['pen']['poly'])
            zpolys += z.get('polys', [])
    unc = {n for n in range(len(truth.nodes)) if reach[n] and not cov[n]}
    comps = components(unc, truth)
    polylines = [L for L in geo.lines if L['poly']]
    gaps = []
    for comp in comps:
        t_min = min(tier[n] for n in comp)
        cause, how = classify(truth, comp, tier, cov, back, pens, zpolys, polylines)
        if sum(1 for n in comp if cut[n]) * 2 >= len(comp) and not cause.startswith('intentional'):
            cause = "cut off: cells no seeker reaches (no link from the seekers' start)"
        pts = [geo.pos(truth.nodes[n][0], truth.nodes[n][1]) for n in comp]
        zs = [truth.nodes[n][2] for n in comp]
        c = min(comp, key=lambda n: (geo.pos(truth.nodes[n][0], truth.nodes[n][1])[0] - sum(p[0] for p in pts) / len(pts)) ** 2 +
                (geo.pos(truth.nodes[n][0], truth.nodes[n][1])[1] - sum(p[1] for p in pts) / len(pts)) ** 2)
        cx, cy = geo.pos(truth.nodes[c][0], truth.nodes[c][1])
        gaps.append(dict(nodes=comp, tier=t_min, cause=cause, how=how, area=len(comp) * STEP * STEP, x=cx, y=cy, z=truth.nodes[c][2],
                         box=(min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)),
                         zr=(min(zs), max(zs)), sector=geo.cell_sec[truth.nodes[c][1]][truth.nodes[c][0]]))
    min_area = args.get('min_area', 4 * STEP * STEP)
    big = sorted([gp for gp in gaps if gp['area'] >= min_area], key=lambda gp: -gp['area'])
    small = [gp for gp in gaps if gp['area'] < min_area]
    for k, gp in enumerate(big):
        gp['no'] = k + 1
    # search: covered walkable nodes seen from no spot, and how much of each gap a seeker sees from a spot it reaches
    # (a hider in a gap a spot sees is found without a cell there: a pit seen from its rim, a ledge from below)
    reach_set = {c for c, ok in zip(cells, reach_c) if ok}
    spots = [sp for sp in spots if sp in reach_set]
    want = [reach[n] and cov[n] and tier[n] == T_WALK for n in range(len(truth.nodes))]
    in_gap = [False] * len(truth.nodes)
    for gp in gaps:
        for n in gp['nodes']:
            in_gap[n] = True
    seen = seen_from_spots(truth, spots, [w or in_gap[n] for n, w in enumerate(want)]) if args.get('sight', True) else None
    for gp in gaps:
        gp['seen'] = None if seen is None else sum(1 for n in gp['nodes'] if seen[n]) / len(gp['nodes'])
    res = dict(lump=args['lump'], name=args['name'], log=log, gaps=big, small=small, truth=truth, tier=tier, cov=cov,
               seen=seen, cells=cells, spots=spots, reach=reach, want=want)
    bx0, by1, sc = draw(os.path.join(args['out'], f"COV{args['name']}.png"), truth, tier, cov, seen, big, cells)
    log.append(f'picture COV{args["name"]}.png: pixel (2 + (x - {bx0:.0f}) * {sc:.4f}, 2 + ({by1:.0f} - y) * {sc:.4f})')
    write_report(args, res)
    return res


def summary_line(res: dict) -> str:
    by = collections.defaultdict(lambda: [0, 0])
    for gp in res['gaps']:
        k = gp['cause'].split(':')[0] if gp['cause'].startswith(('intentional', 'builder')) else gp['cause']
        by[k][0] += 1
        by[k][1] += gp['area']
    real = [gp for gp in res['gaps'] if not gp['cause'].startswith('intentional')]
    walk = [gp for gp in real if gp['tier'] == T_WALK]
    parts = '; '.join(f'{k} {v[0]} ({v[1] / 1e6:.2f} M)' for k, v in sorted(by.items(), key=lambda kv: -kv[1][1]))
    unseen = ''
    if res['seen'] is not None:
        un = sum(gp['area'] * (1 - gp['seen']) for gp in walk)
        unseen = f'; on foot and seen from no search spot {un / 1e6:.2f} M'
    return (f"{res['lump']}: gaps {len(real)} ({sum(g['area'] for g in real) / 1e6:.2f} M), of them on foot {len(walk)} "
            f"({sum(g['area'] for g in walk) / 1e6:.2f} M); by cause: {parts}{unseen}")


TAKEOFF_APART = 128       # take-offs of one gap at least this far apart (map units, |x| + |y|) ...
TAKEOFF_MAX = 8           # ... and at most this many of them


def takeoff_lines(res: dict) -> list[str]:
    """Where a seeker on covered floor goes up to each class-move gap: the class moves ('climb') from a covered node
    on foot into the gap, lowest rise first, spread apart. tools/seek-build.py reads them (the bots' high-place search)."""
    truth, N, cov, tier = res['truth'], res['truth'].nodes, res['cov'], res['tier']
    g = truth.g
    out = ['', f'take-offs: class moves from covered floor on foot into each "ledge or roof" gap (at most {TAKEOFF_MAX} a gap, '
           f'{TAKEOFF_APART} apart, lowest rise first; tools/seek-build.py)', 'takeoff gap  from (x, y, z)  to (x, y, z)']
    for gp in res['gaps']:
        if not gp['cause'].startswith('ledge or roof'):
            continue
        cs = set(gp['nodes'])
        moves = []
        for a in _sources(truth, cs):
            if not cov[a] or tier[a] != T_WALK:
                continue
            for b, t, k in truth.edges[a]:
                if b in cs and k == 'climb':
                    moves.append((N[b][2] - N[a][2], a, b))
        kept: list[tuple] = []
        for rise, a, b in sorted(moves):
            ax, ay = g.pos(N[a][0], N[a][1])
            if all(abs(ax - kx) + abs(ay - ky) >= TAKEOFF_APART for kx, ky, *_r in kept):
                bx, by = g.pos(N[b][0], N[b][1])
                kept.append((ax, ay, N[a][2], bx, by, N[b][2]))
        # spread round the gap: the lowest first, then each time the one farthest from those taken
        pick = kept[:1]
        while kept and len(pick) < min(TAKEOFF_MAX, len(kept)):
            pick.append(max((k for k in kept if k not in pick),
                            key=lambda k: min(abs(k[0] - q[0]) + abs(k[1] - q[1]) for q in pick)))
        for ax, ay, az, bx, by, bz in pick:
            out.append(f"takeoff {gp['no']} {ax:.0f} {ay:.0f} {az:.0f} {bx:.0f} {by:.0f} {bz:.0f}")
    return out


def write_report(args: dict, res: dict) -> None:
    truth, N = res['truth'], res['truth'].nodes
    g = truth.g
    reach, cov, seen, want = res['reach'], res['cov'], res['seen'], res['want']
    n_reach = sum(reach)
    n_cov = sum(1 for n in range(len(N)) if reach[n] and cov[n])
    lines = [f"COV{res['name']}: ground truth of {res['lump']} against its navigation data ({os.path.basename(args['nav'])})", '']
    lines += res['log']
    lines.append(f'navigation cells {len(res["cells"])}, search spots {len(res["spots"])}')
    lines.append(f'covered: {n_cov} of {n_reach} reachable nodes ({100 * n_cov / max(n_reach, 1):.1f} %; '
                 f'{n_cov * STEP * STEP / 1e6:.2f} of {n_reach * STEP * STEP / 1e6:.2f} M square units)')
    if seen is not None:
        nw = sum(want)
        ns = sum(1 for n in range(len(N)) if want[n] and seen[n])
        lines.append(f'search: {ns} of {nw} covered walkable nodes are seen from a search spot within {SIGHT_RANGE:.0f} '
                     f'({100 * ns / max(nw, 1):.1f} %); unseen {(nw - ns) * STEP * STEP / 1e6:.2f} M')
    lines.append(f'gaps of {args.get("min_area", 4 * STEP * STEP)} square units or more: {len(res["gaps"])}; '
                 f'smaller ones left out of the list: {len(res["small"])} ({sum(gp["area"] for gp in res["small"]) / 1e6:.2f} M)')
    lines.append('SUMMARY ' + summary_line(res))
    lines.append('')
    lines.append('no  area     tier        at (x, y, z)            box                         z range     sector  cause / how')
    for gp in res['gaps']:
        b = gp['box']
        lines.append(f"{gp['no']:<3} {gp['area'] / 1e3:7.1f}k {TIER_NAME[gp['tier']]:<11} ({gp['x']:6.0f}, {gp['y']:6.0f}, {gp['z']:5.0f})  "
                     f"{b[0]:6.0f},{b[1]:6.0f} .. {b[2]:6.0f},{b[3]:6.0f}  {gp['zr'][0]:5.0f}..{gp['zr'][1]:<5.0f} {str(gp['sector']):>6}  "
                     f"{gp['cause']} / {gp['how']}")
    lines += takeoff_lines(res)
    if seen is not None:
        lines += ['', 'share of each gap seen from a search spot a seeker reaches (within %.0f units):' % SIGHT_RANGE, 'no  seen']
        for gp in res['gaps']:
            lines.append(f"{gp['no']:<3} {100 * gp['seen']:3.0f} %")
        unseen = {n for n in range(len(N)) if want[n] and not seen[n]}
        comps = sorted(components(unseen, truth), key=len, reverse=True)
        lines += ['', 'covered walkable places seen from no search spot (largest 30):',
                  'area     at (x, y, z)']
        for comp in comps[:30]:
            c = comp[len(comp) // 2]
            x, y = g.pos(N[c][0], N[c][1])
            lines.append(f'{len(comp) * STEP * STEP / 1e3:7.1f}k ({x:6.0f}, {y:6.0f}, {N[c][2]:5.0f})')
    with open(os.path.join(args['out'], f"COV{res['name']}.txt.tmp"), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    os.replace(os.path.join(args['out'], f"COV{res['name']}.txt.tmp"), os.path.join(args['out'], f"COV{res['name']}.txt"))


def parse_opts(argv: list[str]) -> tuple[list[str], dict]:
    pos, opts = [], {}
    k = 0
    while k < len(argv):
        a = argv[k]
        if a.startswith('--'):
            key = a[2:].replace('-', '_')
            if key in ('no_sight',):
                opts['sight'] = False
            else:
                opts[key] = argv[k + 1]
                k += 1
        else:
            pos.append(a)
        k += 1
    return pos, opts


def engine_actors_dir() -> str | None:
    root = os.environ.get('ZANDRONUM_SRC')
    if not root:
        return None
    path = os.path.join(root, 'wadsrc', 'static', 'actors')
    return path if os.path.isdir(path) else None


def cmd_map(argv: list[str]) -> dict:
    global R_HIDER, H_HIDER, H_CROUCH
    pos, opts = parse_opts(argv)
    if opts.get('body'):              # another body, e.g. 24,64 for the Berserker (the navigation data's body)
        R_HIDER, H_HIDER = (float(v) for v in opts['body'].split(','))
        H_CROUCH = H_HIDER / 2
    wad, lump, nav, out = pos[:4]
    os.makedirs(out, exist_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = dict(opts, wad=wad, lump=lump.upper(), nav=nav, out=out, root=root,
                name=opts.get('name', re.sub(r'^NV', '', os.path.basename(nav).split('.')[0])))
    args.setdefault('engine_actors', engine_actors_dir())
    res = run_map(args)
    print('nav-coverage: ' + summary_line(res))
    return res


def on_foot_area(res: dict) -> float:
    """Area (square units) of the gaps a hider walks, drops or swims into, intentional ones left out."""
    return float(sum(gp['area'] for gp in res['gaps'] if gp['tier'] == T_WALK and not gp['cause'].startswith('intentional')))


def read_baseline(path: str) -> dict[str, float]:
    """The baseline file: one `[LUMP]` table per map with `on_foot` (square units)."""
    with open(path, 'rb') as f:
        return {k.upper(): float(v['on_foot']) for k, v in tomllib.load(f).items()}


def write_baseline(path: str, got: dict[str, tuple[float, int]]) -> None:
    lines = ['# maps/nav-coverage-baseline.toml', '# System: chaoscore-hns',
             '# On-foot gap area per map (square units) of the bots\' navigation data, written by `tools/nav-coverage.py check',
             '# ... --write-baseline <this file>`; `check --baseline <this file>` exits 1 when a map grows past it (docs/nav-coverage.md).', '']
    for lump in sorted(got):
        a, n = got[lump]
        lines += [f'[{lump}]', f'on_foot = {a:.0f}', f'gaps = {n}', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def cmd_check(argv: list[str]) -> None:
    pos, opts = parse_opts(argv)
    base = read_baseline(opts['baseline']) if opts.get('baseline') else None
    got: dict[str, tuple[float, int]] = {}
    root, stage, navdir, out = pos[:4]
    want = [l.upper() for l in pos[4:]]
    with open(os.path.join(root, 'maps', 'maps.toml'), 'rb') as f:
        maps = tomllib.load(f).get('map', [])
    if not want:
        with open(os.path.join(root, 'maps', 'nav-maps.txt')) as f:
            want = [l.strip().upper() for l in f if l.strip() and not l.startswith('#')]
    os.makedirs(out, exist_ok=True)
    for lump in want:
        e = next((e for e in maps if e.get('lump', '').upper() == lump), {})
        wad = os.path.join(root, e['wad']) if e.get('wad') else os.path.join(stage, 'maps', f'{lump}.wad')
        navs = [f for f in os.listdir(navdir) if f.startswith('NV') and f.endswith('.acs') and f != 'NVINDEX.acs']
        lib = None
        for f in navs:
            with open(os.path.join(navdir, f), encoding='ascii', errors='replace') as h:
                head = h.read(4000)
            if re.search(r'#define NV_LUMP "%s"' % lump, head):
                lib = f
        if lib is None:
            print(f'nav-coverage: {lump}: no navigation library in {navdir}')
            continue
        a = [wad, lump, os.path.join(navdir, lib), out]
        if e.get('zones'):
            a += ['--zones', os.path.join(root, e['zones'])]
        l = lump.lower()
        if os.path.exists(os.path.join(os.path.dirname(stage), 'duke-acs', f'{l}.acs')):
            a += ['--duke-acs', os.path.join(os.path.dirname(stage), 'duke-acs', f'{l}.acs')]
        if os.path.exists(os.path.join(stage, 'actors', 'gen', f'{l}.txt')):
            a += ['--actors', os.path.join(stage, 'actors', 'gen', f'{l}.txt')]
        if os.path.exists(os.path.join(stage, 'DECORATE.strife')):
            a += ['--strife-decorate', os.path.join(stage, 'DECORATE.strife')]
        if 'sight' in opts:
            a += ['--no-sight']
        res = cmd_map(a)
        got[lump] = (on_foot_area(res), sum(1 for gp in res['gaps'] if not gp['cause'].startswith('intentional')))
    if opts.get('write_baseline'):
        write_baseline(opts['write_baseline'], got)
    if base is not None:
        worse = []
        for lump, (a, _n) in sorted(got.items()):
            if lump not in base:
                print(f'nav-coverage: baseline: {lump} has no baseline entry')
                continue
            ok = a <= base[lump] + BASELINE_SLACK
            print(f"nav-coverage: baseline: {lump} on foot {a / 1e6:.3f} M, baseline {base[lump] / 1e6:.3f} M: {'ok' if ok else 'GREW'}")
            if not ok:
                worse.append(lump)
        if worse:
            print(f"nav-coverage: on-foot gap area grew past the baseline on {', '.join(worse)}", file=sys.stderr)
            sys.exit(1)


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ('map', 'check'):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    (cmd_map if argv[0] == 'map' else cmd_check)(argv[1:])


if __name__ == '__main__':
    main(sys.argv[1:])
