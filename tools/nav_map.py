# tools/nav_map.py
# System: chaoscore-hns
# Bot navigation, geometry side: reads a UDMF map and answers "where can a player stand, and can he get from here to there" (used by tools/nav-build.py).
"""Map geometry for the bots' navigation data.

Lifted from the storey-aware survey scripts of build/evidence/strife/attached/ (hb_map.py: the UDMF reader;
hb_measure.py: Plane_Align slopes, 3D-floor slabs and water, door and lift sectors, step 24, headroom) and taken
from sectors down to points: a column of solid intervals at any (x, y), a box test for a player body, and a walk
simulation between two points. Engine rules are Zandronum 3.2.1's (source lines cited where used).

The largest player body is the measure: radius 24, height 64 (task rule for the HNS classes).
"""
from __future__ import annotations

import collections
import contextlib
import math
import os
import re
import struct
from array import array

import nav_links as nl

PLAYER_R = 24.0          # largest class radius
PLAYER_H = 64.0          # largest class height (Geometry.crouch() lowers it to CROUCH_H for a while)
STAND_H, STAND_R = PLAYER_H, PLAYER_R
# A crouched player is his class height times crouchfactor, which stops at one half (P_CrouchMove, p_user.cpp:3528-3544);
# the Berserker's 64 gives 32. While crouched he cannot jump (a held jump drops the crouch key, p_user.cpp:3763-3765)
# and moves at crouchfactor of his speed (p_user.cpp:3020-3023).
CROUCH_H = STAND_H / 2
TOUCH = 0.01             # a wall this much inside the body's box is hit; one that only touches it is not
SMALL_R = 16.0           # smallest class radius: a gap is spanned only where this body still rests on a floor beside it
POST_SIZE = 2 * SMALL_R  # a door sector narrower than the smallest body both ways is a post: nobody walks through it
POST_ROW_GAP = 2 * SMALL_R  # posts of one tag this near one another (units, box to box) stand in one row
STEP = 24.0              # MaxStepHeight default, checked in P_TryMove (p_map.cpp:1998)
SPOT_FIT = 21.0          # a MapSpot's radius (20, actor.txt) and one: its place must be this clear of lines
# Rise a jump clears for EVERY class: JumpZ 8 (the default; Hunter and Polymorphist 10, Teleporter 12) gives
# 8+7+...+1 = 36 units (APlayerPawn::CalcJumpHeight, p_user.cpp:2378-2400), and the step-up test of P_TryMove
# also runs in the air (p_map.cpp:1998), so 36 + 24 is the top; 44 keeps a margin for a run-up that is not straight.
JUMP = 44.0
# Death Row's harbour entrance rises 47 units into the tunnel. Every seeker can clear that rise with the ordinary
# JumpZ 8 or better, but the usual 44-unit route margin omits it.
DEATHROW_JUMP = 48.0
# Out of water a player climbs onto a floor up to this far over the surface: pushed against a ledge's line in water
# his rise is set to WATER_JUMP_SPEED (3.5) every tic he is blocked (p_mobj.cpp:98, 2286-2291) until his feet clear
# the surface, and that rise carries him about 8 more; then the 24 step applies.
SWIM_OUT = 32.0
RASTER = 8               # sector raster resolution (units)
GRID = 64                # navigation cell size
SAMPLE = 16.0            # walk simulation step (the 48-wide body test at every sample covers what lies between;
                         # movers are found by the lines crossed, see Geometry.walk)
INF = 1e9

# Move kinds (4 bits a neighbour in the ACS data)
K_NONE, K_WALK, K_STEP, K_DROP, K_JUMP, K_DOOR, K_LIFT, K_SWIM, K_GATE, K_AVOID, K_SWITCH, K_POLY, K_TELE = range(13)
KIND_NAMES = ['none', 'walk', 'step', 'drop', 'jump', 'door', 'lift', 'swim', 'gate', 'avoid', 'switch', 'poly', 'tele']
POLY_ID = -1000          # a polyobject door's key in Geometry.mover: POLY_ID - its number (sectors are 0 and up)
POLY_REV_ID = -2000      # the same door's "turned back" key (a ring turned from switches): POLY_REV_ID - its number

# Door specials (Hexen numbering): Door_Close 10 is left out (it only shuts)
DOOR_SP = {11: 'Door_Open', 12: 'Door_Raise', 13: 'Door_LockedRaise', 14: 'Door_Animated', 202: 'Generic_Door',
           249: 'Door_CloseWaitOpen'}
LIFT_SP = {60: 'Plat_PerpetualRaise', 61: 'Plat_Stop', 62: 'Plat_DownWaitUpStay', 63: 'Plat_DownByValue',
           64: 'Plat_UpWaitDownStay', 65: 'Plat_UpByValue', 172: 'Plat_UpNearestWaitDownStay',
           203: 'Generic_Lift', 206: 'Plat_DownWaitUpStayLip', 207: 'Plat_PerpetualRaiseLip'}
# Specials that move a floor or ceiling once (no way to know the state a bot meets): their sectors are avoided
MOVER_SP = {20: 'Floor_LowerByValue', 21: 'Floor_LowerToLowest', 22: 'Floor_LowerToNearest', 23: 'Floor_RaiseByValue',
            24: 'Floor_RaiseToHighest', 25: 'Floor_RaiseToNearest', 26: 'Stairs_BuildDown', 27: 'Stairs_BuildUp',
            28: 'Floor_RaiseAndCrush', 29: 'Pillar_Build', 30: 'Pillar_Open', 31: 'Stairs_BuildDownSync',
            32: 'Stairs_BuildUpSync', 35: 'Floor_RaiseByValueTimes8', 36: 'Floor_LowerByValueTimes8',
            37: 'Floor_MoveToValue', 40: 'Ceiling_LowerByValue', 41: 'Ceiling_RaiseByValue', 42: 'Ceiling_CrushAndRaise',
            43: 'Ceiling_LowerAndCrush', 44: 'Ceiling_CrushStop', 45: 'Ceiling_CrushRaiseAndStay', 46: 'Floor_CrushStop',
            47: 'Ceiling_MoveToValue', 66: 'Floor_LowerInstant', 67: 'Floor_RaiseInstant', 68: 'Floor_MoveToValueTimes8',
            69: 'Ceiling_MoveToValueTimes8', 94: 'FloorAndCeiling_RaiseByValue', 95: 'FloorAndCeiling_LowerByValue',
            96: 'FloorAndCeiling_LowerRaise', 200: 'Generic_Floor', 201: 'Generic_Ceiling', 205: 'Generic_Crusher'}
# Script specials a use line may carry, and where their first script argument stands (after the script number, and
# the map number of the first two): ACS_Execute, ACS_ExecuteAlways, ACS_ExecuteWithResult.
SCRIPT_SP = {80: 2, 226: 2, 84: 1}
TELEPORT_SP = {70: 'Teleport', 71: 'Teleport_NoFog', 74: 'Teleport_NewMap', 154: 'Teleport_NoStop',
               215: 'Teleport_Line'}
TELE_DEST = (14, 9044)   # TeleportDest (comes out on the floor), TeleportDest2 (at the thing's height, then falls)
START_TYPES = {1, 2, 3, 4, 11, 5080, 5081, 4001, 4002, 4003, 4004}
# Doom things that block a player (radius, height): the standard DECORATE of the engine's wadsrc
SOLID_THINGS = {2035: (10, 42), 70: (16, 32), 85: (16, 80), 86: (16, 60), 2028: (16, 48), 30: (16, 52), 31: (16, 40),
                32: (16, 52), 33: (16, 40), 36: (16, 40), 37: (16, 40), 41: (16, 54), 42: (16, 26), 43: (16, 56),
                44: (16, 68), 45: (16, 68), 46: (16, 68), 47: (16, 40), 48: (16, 128), 54: (32, 108), 55: (16, 37),
                56: (16, 37), 57: (16, 37), 25: (16, 64), 26: (16, 64), 27: (16, 64), 28: (16, 64), 29: (16, 42),
                35: (16, 60)}
# Strife's scenery on a map joined from Strife (TARNHILL): editor numbers of maps/strife-things.toml, staged as
# DECORATE.strife (tools/stage-strife-things.py), each the engine's own Strife actor; its radius, height, SOLID and
# SPAWNCEILING are in tools/strife-xlat.toml [things] (from wadsrc/static/actors/strife/*.txt). Not read before
# 2026-12-09: TARNHILL's barricade columns, barrels, trees and lamps were floor to the bots.
STRIFE_THINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'maps', 'strife-things.toml')
STRIFE_XLAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'strife-xlat.toml')


def strife_solid_things() -> dict[int, tuple[float, float, bool]]:
    """Editor number -> (radius, height, hangs from the ceiling) of every solid Strife scenery thing staged."""
    import tomllib
    if not (os.path.exists(STRIFE_THINGS) and os.path.exists(STRIFE_XLAT)):
        return {}
    staged = tomllib.load(open(STRIFE_THINGS, 'rb')).get('things', {})
    sizes = tomllib.load(open(STRIFE_XLAT, 'rb')).get('things', {})
    out = {}
    for num, t in staged.items():
        z = sizes.get(num)
        if z and z.get('solid') and z.get('actor') == t['actor'] and '-SOLID' not in t.get('body', ''):
            out[int(t['number'])] = (float(z['radius']), float(z['height']), bool(z.get('ceiling')))
    return out


# Invisible bridges: a player stands on them (radius, height; UDMF arg0 / arg1 override)
BRIDGE_THINGS = {5061: (32, 4), 5064: (16, 4), 5065: (8, 4)}

# ---------------------------------------------------------------- reading a map (from hb_map.py)

BLOCK = re.compile(r'(vertex|linedef|sidedef|sector|thing)\s*(?://[^\n]*)?\s*\{([^}]*)\}', re.S)
FIELD = re.compile(r'(\w+)\s*=\s*("[^"]*"|[^;]+);')


def wad_lumps(path: str) -> list[tuple[str, bytes]]:
    """(name, data) of every lump of a wad file."""
    data = open(path, 'rb').read()
    _, n, off = struct.unpack_from('<4sii', data, 0)
    out = []
    for i in range(n):
        p, s, name = struct.unpack_from('<ii8s', data, off + 16 * i)
        out.append((name.split(b'\0')[0].decode('latin1').upper(), data[p:p + s]))
    return out


def map_lumps(path: str) -> list[str]:
    """Names of the UDMF maps in a wad (the lump before each TEXTMAP)."""
    ls = wad_lumps(path)
    return [ls[i - 1][0] for i in range(1, len(ls)) if ls[i][0] == 'TEXTMAP']


def _b(d: dict, k: str) -> bool:
    return d.get(k, 'false').strip().lower() == 'true'


class Map:
    """A UDMF map: .verts [(x, y)], .sectors [dict], .lines [dict], .things [dict], .scripts (SCRIPTS text)."""

    def __init__(self, path: str, lump: str) -> None:
        ls = wad_lumps(path)
        names = [n for n, _ in ls]
        i = names.index(lump)
        if ls[i + 1][0] != 'TEXTMAP':
            raise ValueError(f'{path} {lump}: not a UDMF map (only UDMF is read)')
        self.name, self.path = lump, path
        nxt = {}
        for n, d in ls[i + 1:]:
            if n in nxt:
                break
            nxt[n] = d
            if n == 'ENDMAP':
                break
        self.scripts = nxt.get('SCRIPTS', b'').decode('latin1').replace('\r', '')
        txt = ls[i + 1][1].decode('latin1')
        el = collections.defaultdict(list)
        for kind, body in BLOCK.findall(txt):
            el[kind].append({k.lower(): v.strip().strip('"') for k, v in FIELD.findall(body)})
        self.verts = [(float(v['x']), float(v['y'])) for v in el['vertex']]
        self.vz = [(v.get('zfloor'), v.get('zceiling')) for v in el['vertex']]
        self.sectors = [dict(floor=float(s.get('heightfloor', 0)), ceil=float(s.get('heightceiling', 0)),
                             ftex=s.get('texturefloor', '-').upper(), ctex=s.get('textureceiling', '-').upper(),
                             special=int(s.get('special', 0)), tag=int(s.get('id', 0)),
                             damage=int(float(s.get('damageamount', 0)))) for s in el['sector']]
        sd = [int(s['sector']) for s in el['sidedef']]
        self.lines = []
        for i, l in enumerate(el['linedef']):
            f, b = int(l.get('sidefront', -1)), int(l.get('sideback', -1))
            self.lines.append(dict(id=i, v1=int(l['v1']), v2=int(l['v2']), special=int(l.get('special', 0)),
                                   args=[int(l.get(f'arg{k}', 0)) for k in range(5)], lid=int(l.get('id', 0)),
                                   block=_b(l, 'blocking') or _b(l, 'blockeverything') or _b(l, 'blockplayers'),
                                   midtex3d=_b(l, 'midtex3d'), use=_b(l, 'playeruse') or _b(l, 'playeruseback'),
                                   puse=_b(l, 'playeruse'), puseback=_b(l, 'playeruseback'), blockuse=_b(l, 'blockuse')
                                   or _b(l, 'blockeverything'), repeat=_b(l, 'repeatspecial'),
                                   cross=_b(l, 'playercross'), push=_b(l, 'playerpush'), firstsideonly=_b(l, 'firstsideonly'),
                                   fs=sd[f] if f >= 0 else None, bs=sd[b] if b >= 0 else None))
        self.things = [dict(x=float(t['x']), y=float(t['y']), z=float(t.get('height', 0)), type=int(t['type']),
                            tid=int(t.get('id', 0)), angle=int(float(t.get('angle', 0))),
                            args=[int(t.get(f'arg{k}', 0)) for k in range(5)]) for t in el['thing']]
        self.slines = collections.defaultdict(list)
        for L in self.lines:
            for s in (L['fs'], L['bs']):
                if s is not None:
                    self.slines[s].append(L['id'])
        self.bytag = collections.defaultdict(list)
        for i, s in enumerate(self.sectors):
            if s['tag']:
                self.bytag[s['tag']].append(i)

    def lpos(self, L: dict) -> tuple[float, float, float, float]:
        (x1, y1), (x2, y2) = self.verts[L['v1']], self.verts[L['v2']]
        return x1, y1, x2, y2


# ---------------------------------------------------------------- planes

FINE_ANGLES = 8192


def slope_normal(direction: int, tilt: int) -> tuple[int, int, int, int]:
    """The plane P_SetSlope (p_slopes.cpp 157-205) builds for a slope thing of that angle and tilt (arg0):
    its normal a, b, c and 1 / c (ic), all 16.16.

    Both angles are cut to FINE_ANGLES steps a turn (`zang >>= ANGLETOFINESHIFT`) and looked up in finesine /
    finecosine (R_InitTables, r_utility.cpp 324-351), the products made in single precision. So the plane is
    not the one of the whole degrees: tilt 30 is 29.97 degrees, 0.0012 a unit steeper. A ceiling thing's
    normal is this one negated, the same plane.
    """
    def single(v: float) -> float:
        return struct.unpack("f", struct.pack("f", v))[0]

    def sine(i: int) -> int:
        i %= FINE_ANGLES
        if i == FINE_ANGLES // 4:
            return 65536
        if i == FINE_ANGLES * 3 // 4:
            return -65536
        if i >= FINE_ANGLES // 2:
            return -sine(i - FINE_ANGLES // 2)
        if i >= FINE_ANGLES // 4:
            i = FINE_ANGLES // 2 - 1 - i
        return int(65536 * math.sin(i * 2 * math.pi / FINE_ANGLES))

    angle_1 = 0x20000000 // 45
    zang = (0x80000000 - angle_1 if tilt >= 180 else angle_1 if tilt <= 0 else tilt * 0x40000000 // 90) >> 19
    xyang = (direction % 360) * 0x40000000 // (90 << 19)
    cos_z, sin_z = sine(zang + FINE_ANGLES // 4), sine(zang)
    n = [single(single(cos_z) * single(sine(xyang + FINE_ANGLES // 4))), single(single(cos_z) * single(sine(xyang))),
         single(single(sin_z) * 65536.0)]
    length = single(math.sqrt(sum(single(v * v) for v in n)))
    a, b, c = (int(single(single(v / length) * 65536.0)) for v in n)
    return a, b, c, int(2 ** 32 / c)


def plane_z(pl: tuple, x: float, y: float) -> float:
    """pl = (z0, gx, gy, x0, y0): height of a (possibly sloped) plane at (x, y)."""
    return pl[0] + pl[1] * (x - pl[3]) + pl[2] * (y - pl[4])


def _seg_box(x1: float, y1: float, x2: float, y2: float, bx0: float, by0: float, bx1: float, by1: float) -> bool:
    """Does the segment touch the box (Liang-Barsky)?"""
    t0, t1 = 0.0, 1.0
    dx, dy = x2 - x1, y2 - y1
    for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):
        if p == 0:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return True


def _nearest_on_seg(x1: float, y1: float, x2: float, y2: float, px: float, py: float) -> tuple[float, float]:
    dx, dy = x2 - x1, y2 - y1
    ll = dx * dx + dy * dy
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / ll))
    return x1 + dx * t, y1 + dy * t


class Geometry:
    """Where a player can be: sector planes with slopes, 3D floors, movers in their passable state, solid things.

    duke_acs: the converted map's generated script (build/stage/duke-acs/<lump>.acs), read for Duke's doors.
    actors: the converted map's generated DECORATE (actors/gen/<lump>.txt), read for solid decorations.
    """

    def __init__(self, m: Map, duke_acs: str | None = None, actors: str | None = None,
                 zones: str | None = None) -> None:
        self.m = m
        self.jump = DEATHROW_JUMP if m.name == 'DEATHROW' else JUMP
        S = m.sectors
        ns = len(S)
        self.notes: list[str] = []
        self.fpl = [(s['floor'], 0.0, 0.0, 0.0, 0.0) for s in S]
        self.cpl = [(s['ceil'], 0.0, 0.0, 0.0, 0.0) for s in S]
        self.svert = collections.defaultdict(set)
        for L in m.lines:
            for s in (L['fs'], L['bs']):
                if s is not None:
                    self.svert[s].update((L['v1'], L['v2']))
        self._slopes()
        # 3D floors: Sector_Set3dFloor (160), arg0 tag, arg1 & 3: 1 solid, 2 swimmable, 3 not solid (p_3dfloors.cpp)
        self.ff = collections.defaultdict(list)
        self.ctrl = set()
        for L in m.lines:
            if L['special'] != 160 or L['fs'] is None:
                continue
            t = L['args'][1] & 3
            self.ctrl.add(L['fs'])
            for s in m.bytag.get(L['args'][0], []):
                self.ff[s].append((L['fs'], t))
        self.mover: dict[int, dict] = {}          # sector -> {kind, ...}
        self.duke: nl.DukeScript | None = None
        self._sw: dict = {}                       # one switch record per door or lift, shared by its sectors
        self.avoid_zones: list[tuple[float, float, float, str]] = []
        self.poly_ops: dict[int, dict] = {}       # polyobject number -> the Duke door op that turns or slides it
        self.poly_shut: dict = collections.defaultdict(list)    # bucket -> [(x1, y1, x2, y2, key)] of shut doors
        self.poly_open: dict = collections.defaultdict(list)    # the same lines where they stand when open
        self.poly_rev: dict[int, int] = {}       # door key -> its turned-back key (poly_open lines that a switch clears)
        self.use_lines: dict[int, list[int]] = collections.defaultdict(list)   # sector -> its use lines
        self.hand_rev: set = set()     # walks through a hand door across a turned-back door's place: the hand door's
        self.hand_poly: set = set()    # walks through a hand door and a polyobject door's shut lines (the poly's record)
        self._movers()
        self.zone_table: dict | None = None
        if zones:
            self._zone_gates(zones)
        if duke_acs:
            self._duke(duke_acs)
        self._polyobjects()
        self._teleports()
        self.things_solid: list[tuple[float, float, float, float, float]] = []   # x, y, r, bottom, top
        self._things(actors)
        self.flat = [all(abs(p[1]) + abs(p[2]) == 0 for p in self._planes_of(s)) for s in range(ns)]
        self._col_cache: dict = {}
        self._crouch_caches: dict = {}            # body radius -> the crouched body's caches
        self._raster()
        self._line_hash()

    @contextlib.contextmanager
    def crouch(self, r: float = STAND_R, h: float = CROUCH_H):
        """Within: every test is for the body of radius r and height h, by default the crouched Berserker (SMALL_R:
        every other class; h STAND_H: standing). The body caches are kept apart per body."""
        global PLAYER_H, PLAYER_R
        keep = (PLAYER_H, PLAYER_R, self._body_cache, self._line_ok, self._touch_cache)
        PLAYER_H, PLAYER_R = h, r
        self._body_cache, self._line_ok, self._touch_cache = self._crouch_caches.get((r, h), ({}, {}, {}))
        try:
            yield self
        finally:
            self._crouch_caches[(r, h)] = (self._body_cache, self._line_ok, self._touch_cache)
            PLAYER_H, PLAYER_R, self._body_cache, self._line_ok, self._touch_cache = keep

    def low_on(self, xa: float, ya: float, xb: float, yb: float, z: float) -> bool:
        """Is there, on the segment a-b at about height z, a point with room for a crouched body but not a standing
        one? (Only then is a crouched walk worth testing.)"""
        n = max(1, int(math.ceil(math.hypot(xb - xa, yb - ya) / SAMPLE)))
        for i in range(n + 1):
            t = i / n
            s, sol, _ = self.column_at(xa + (xb - xa) * t, ya + (yb - ya) * t)
            if s < 0:
                continue
            top, above = self.floor_under(sol, z + STEP)
            if top != -INF and CROUCH_H - 0.01 <= above - top < STAND_H - 0.01:
                return True
        return False

    # ---- slopes: Plane_Align (181), slope things 9502 / 9503 (p_slopes.cpp:420-475), 3-vertex heights
    def _slopes(self) -> None:
        m = self.m
        S = m.sectors
        n = 0
        for L in m.lines:
            if L['special'] != 181 or L['fs'] is None or L['bs'] is None:
                continue
            for which, arg in (('f', L['args'][0]), ('c', L['args'][1])):
                if arg not in (1, 2):
                    continue
                sl, ot = (L['fs'], L['bs']) if arg == 1 else (L['bs'], L['fs'])
                H = S[ot]['floor'] if which == 'f' else S[ot]['ceil']
                h = S[sl]['floor'] if which == 'f' else S[sl]['ceil']
                x1, y1, x2, y2 = m.lpos(L)
                ln = math.hypot(x2 - x1, y2 - y1)
                if not ln:
                    continue
                nx, ny = (y2 - y1) / ln, -(x2 - x1) / ln
                best = 0.0
                for v in self.svert[sl]:
                    d = (m.verts[v][0] - x1) * nx + (m.verts[v][1] - y1) * ny
                    if abs(d) > abs(best):
                        best = d
                if abs(best) < 0.5:
                    continue
                g = (h - H) / best
                (self.fpl if which == 'f' else self.cpl)[sl] = (H, g * nx, g * ny, x1, y1)
                n += 1
        nt = 0
        for t in m.things:
            if t['type'] not in (9502, 9503):
                continue
            s = self._sector_at_slow(t['x'], t['y'])
            if s is None:
                continue
            ceil = t['type'] == 9503
            pl = self.cpl[s] if ceil else self.fpl[s]
            z = plane_z(pl, t['x'], t['y']) + t['z']
            # P_SetSlope quantizes both angles and the plane coefficients. A control-sector slope can be
            # thousands of units from the 3D floor it tilts, where whole-degree trig changes its height.
            a, b, c, _ = slope_normal(t['angle'], t['args'][0])
            if not c:
                continue
            fixed = 65536
            d = -((a * int(t['x'] * fixed) + b * int(t['y'] * fixed) + c * int(z * fixed)) >> 16)
            new = (-(a * t['x'] + b * t['y'] + d) / c, -a / c, -b / c, t['x'], t['y'])
            if ceil:
                self.cpl[s] = new
            else:
                self.fpl[s] = new
            nt += 1
        nv = 0
        for s in range(len(S)):
            vs = sorted(self.svert[s])
            if len(vs) != 3:
                continue
            for which, idx in (('f', 0), ('c', 1)):
                hs = [m.vz[v][idx] for v in vs]
                if all(h is None for h in hs):
                    continue
                base = S[s]['floor'] if which == 'f' else S[s]['ceil']
                pts = [(m.verts[v][0], m.verts[v][1], float(h) if h is not None else base) for v, h in zip(vs, hs)]
                (ax, ay, az), (bx, by, bz), (cx, cy, cz) = pts
                ux, uy, uz = bx - ax, by - ay, bz - az
                vx, vy, vz = cx - ax, cy - ay, cz - az
                nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                if abs(nz) < 1e-9:
                    continue
                new = (az, -nx / nz, -ny / nz, ax, ay)
                if which == 'f':
                    self.fpl[s] = new
                else:
                    self.cpl[s] = new
                nv += 1
        self.notes.append(f'slopes: Plane_Align {n}, slope things {nt}, vertex-height triangles {nv}')

    def _sector_at_slow(self, px: float, py: float) -> int | None:
        best = None
        py += 0.37
        for L in self.m.lines:
            x1, y1, x2, y2 = self.m.lpos(L)
            if (y1 > py) == (y2 > py):
                continue
            x = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if x <= px:
                continue
            if best is None or x < best[0]:
                best = (x, L['bs'] if y2 > y1 else L['fs'])
        return best[1] if best else None

    def _neighbours(self, s: int) -> list[int]:
        out = []
        for li in self.m.slines[s]:
            L = self.m.lines[li]
            o = L['bs'] if L['fs'] == s else L['fs']
            if o is not None and o != s:
                out.append(o)
        return out

    def _tagged(self, tag: int, L: dict) -> list[int]:
        if tag:
            return list(self.m.bytag.get(tag, []))
        return [L['bs']] if L['bs'] is not None else []

    # ---- doors, lifts, other movers (line specials and the map's own script)
    def _movers(self) -> None:
        m = self.m
        S = m.sectors
        for L in m.lines:
            sp = L['special']
            if sp in DOOR_SP:
                if sp == 202 and L['args'][2] & 3 in (2, 3):     # Generic_Door kinds 2 / 3 start by closing
                    continue
                for s in self._tagged(L['args'][0], L):
                    d = self.mover.setdefault(s, dict(kind='door', why=f'{DOOR_SP[sp]} ({sp})', lines=[]))
                    d['lines'].append(L['id'])
            elif sp in LIFT_SP:
                for s in self._tagged(L['args'][0], L):
                    d = self.mover.setdefault(s, dict(kind='lift', why=f'{LIFT_SP[sp]} ({sp})', lines=[], sp=sp,
                                                      lip=L['args'][3] if sp == 206 else 8))
                    if d['kind'] == 'lift':
                        d['lines'].append(L['id'])
            elif sp in MOVER_SP:
                for s in self._tagged(L['args'][0], L):
                    self.mover.setdefault(s, dict(kind='avoid', why=f'{MOVER_SP[sp]} ({sp}) moves it once'))
        # A shut sector with a use line on its own face that runs a script with the sector's tag: the script is taken
        # for that sector's door, opened by hand (tools/convert-doom-map.py writes Strife's doors that part, floor
        # down and ceiling up, this way; the map carries the compiled script only, so what it does is not read).
        scripted = 0
        for L in m.lines:
            at = SCRIPT_SP.get(L['special'])
            if at is None or not L['use'] or not L['args'][at]:
                continue
            for s in m.bytag.get(L['args'][at], []):
                if s in (L['fs'], L['bs']) and S[s]['ceil'] - S[s]['floor'] < PLAYER_H and s not in self.ctrl:
                    d = self.mover.get(s)
                    if d is None or (d['kind'] == 'avoid' and 'script' not in d):
                        d = self.mover[s] = dict(kind='door', why=f'script {L["args"][0]} from a use line on its own face, '
                                                 f'taken for a door', lines=[], script=True)
                        scripted += 1
                    if d.get('script'):
                        d['lines'].append(L['id'])
        if scripted:
            self.notes.append(f'shut sectors with a script use line on their own face, taken for doors by hand that part '
                              f'(floor to the lowest floor beside them, ceiling as a door): {scripted}')
        # the map's own script: tags moved from SCRIPTS (HNSQUAD's gates are opened by the zone script)
        for fn, tag in re.findall(r'\b((?:Floor|Ceiling|Door|Plat|Elevator|Pillar|Stairs|Generic|FloorAndCeiling)_\w+)'
                                  r'\s*\(\s*(\d+)\s*,', m.scripts, re.I):
            for s in m.bytag.get(int(tag), []):
                self.mover.setdefault(s, dict(kind='gate', why=f'map script {fn}({tag})', tag=int(tag)))
        # A script that moves planes by a variable tag (HNSQUAD's HQ_SetSlab, maps/lib/zones.acs ZN_SetSlab) cannot
        # be read for its tags: every tagged sector saved shut (ceiling at its floor) is then taken for such a gate.
        if re.search(r'\b(?:Floor|Ceiling)_MoveToValue\s*\(\s*[A-Za-z_]', m.scripts):
            n = 0
            for s, sec in enumerate(S):
                if sec['tag'] and sec['ceil'] <= sec['floor'] and s not in self.mover:
                    self.mover[s] = dict(kind='gate', why=f'shut tagged sector, taken for a script gate (tag {sec["tag"]})',
                                         tag=sec['tag'])
                    n += 1
            self.notes.append(f'map script moves planes by variable tags: {n} shut tagged sectors taken for gates')
        # passable state: doors open to the lowest surrounding ceiling - 4 (p_doors.cpp:479-490),
        # lifts rest where they are and go down to the lowest surrounding floor + lip (p_plats.cpp:527-529)
        static = []
        low_top = []
        for s, d in self.mover.items():
            nb = [o for o in self._neighbours(s) if self.mover.get(o, {}).get('kind') not in ('door', 'gate')]
            if d['kind'] in ('door', 'gate'):
                if nb:
                    top = min(S[o]['ceil'] for o in nb) - 4
                    # A door that only ever opens (every line that works it is Door_Open, which opens and stays,
                    # p_doors.cpp:479-490) and is saved open is no mover: the way stands open before its lines are
                    # touched (as saved) and after (at the door's top), so it is plain floor under the lower of the two.
                    if d['kind'] == 'door' and d.get('lines') and all(m.lines[li]['special'] == 11 for li in d['lines']) \
                            and min(top, S[s]['ceil']) - S[s]['floor'] >= PLAYER_H:
                        if top < S[s]['ceil']:
                            self.cpl[s] = (top, 0.0, 0.0, 0.0, 0.0)
                        static.append(s)
                        continue
                    if top > S[s]['ceil']:
                        self.cpl[s] = (top, 0.0, 0.0, 0.0, 0.0)
                    elif top < S[s]['ceil'] and S[s]['ceil'] - S[s]['floor'] < PLAYER_H:
                        # A shut door whose top is below its saved ceiling opens to that top: a ceiling sent up to a
                        # height below it is set there at once (dsectoreffect.cpp:354-363). TARNHILL's door 640 (tag
                        # 2037, ceiling 336, lowest ceiling beside it 336) opens 60 high: a Terminator stood 65 s
                        # against it standing up (2026-12-10). The plane is left as saved (the cells and the joins
                        # are tested standing; at 60 the rooms behind it lost their cells): nav-build marks the
                        # links through it crouched when the top is lower than the tallest body.
                        open_floor = min(S[o]['floor'] for o in nb) if d.get('script') else S[s]['floor']
                        if top - min(open_floor, S[s]['floor']) < PLAYER_H:
                            d['low_top'] = True
                            low_top.append(s)
                    if d.get('script'):
                        low = min(S[o]['floor'] for o in nb)
                        if low < S[s]['floor']:
                            self.fpl[s] = (low, 0.0, 0.0, 0.0, 0.0)
            elif d['kind'] == 'lift':
                fl = [S[o]['floor'] for o in self._neighbours(s)]
                rest = S[s]['floor']
                if d['sp'] in (64, 65, 172):
                    d['low'], d['high'] = rest, max(fl + [rest])
                else:
                    d['low'], d['high'] = (min(min(fl) + d['lip'], rest) if fl else rest), rest
                if d['high'] - d['low'] < 1.0:
                    static.append(s)                   # nowhere to go: it is the floor it is saved as
                    continue
                # walked onto across a line of its own edge that works it: it comes down under the body
                d['down'] = any(m.lines[li]['cross'] for li in d['lines'] if li in m.slines[s])
            for li in m.slines[s]:
                L = m.lines[li]
                if L['use'] and (L['special'] in DOOR_SP or L['special'] in LIFT_SP or d.get('script')) \
                        and li in d.get('lines', ()):
                    self.use_lines[s].append(li)
            # A bot opens a door or calls a lift by pressing use toward where it goes (the use trace runs along its
            # view, p_map.cpp:5501-5502): only a line on the mover's own edge can be pressed that way. A mover
            # worked from use lines elsewhere is a switch link (d['sw']: the bot walks to the line, uses it, then
            # passes); one with no use line at all (walked-over lines, scripts) is avoided.
            if d['kind'] in ('door', 'lift') and not self.use_lines[s]:
                why = d['why']
                sw = self._switch_of(s, d)
                if sw is None:
                    self.mover[s] = dict(kind='avoid', why=f'{why}, no use line works it')
                else:
                    d['sw'] = sw
                    d['why'] = f'{why}, worked from a switch'
            elif d['kind'] == 'door' and self._posts(s):
                # A row of posts that rise as a door (TARNHILL's barred room at 2593, 5143: three 16 x 16 posts, gaps of
                # 24): the way runs between two posts, and the use trace from the body's centre along the way passes
                # through the gap and meets no face (p_map.cpp:5271-5364). Worked like a switch instead: the bot walks
                # to a stand point whose use reaches a post's face, presses, then passes.
                sw = self._switch_of(s, d)
                if sw is not None:
                    d['sw'] = sw
                    d['posts'] = True
                    d['why'] = f'{d["why"]}, posts: used at a post face like a switch'
        for s in static:
            del self.mover[s]
        if static:
            self.notes.append(f'doors that only open and are saved open, and lifts with nowhere to go, taken for plain '
                              f'floor: sectors {sorted(static)}')
        if low_top:
            self.notes.append(f'shut doors that open to a top below their saved ceiling (taken at that top): '
                              f'sectors {sorted(low_top)}')

    # ---- a door or lift of a Doom line special whose use lines are all away from it
    def _zone_gates(self, path: str) -> None:
        """The gates and pen doors of a zone map, from its zone table (docs/maps/zones.md): each is one sector tag
        whose ceiling (or floor, `plane`) the zone script puts at `shut` or `open`. Their sectors become gates with
        that tag, in their open state. Read from the table and not from fixed tags, so the data follows the table."""
        import tomllib
        with open(path, 'rb') as f:
            self.zone_table = tomllib.load(f)
        rows = []
        for z in self.zone_table.get('zone', []):
            for d in (z.get('pen') or {}).get('doors', []) or []:
                rows.append((d, f'pen door of {z["id"]}'))
        for b in self.zone_table.get('border', []):
            for g in b.get('gates', []) or []:
                rows.append((g, f'gate {b["zones"][0]}|{b["zones"][1]}'))
        n = 0
        for g, why in rows:
            tag = g.get('tag', 0)
            if not tag:
                continue
            for s in self.m.bytag.get(tag, []):
                plane = (float(g['open']), 0.0, 0.0, 0.0, 0.0)
                if g.get('plane', 'ceiling') == 'floor':
                    self.fpl[s] = plane
                else:
                    self.cpl[s] = plane
                self.mover[s] = dict(kind='gate', why=f'zone table: {why} (tag {tag})', tag=tag,
                                     plane=g.get('plane', 'ceiling'), open=float(g['open']))
                n += 1
        self.notes.append(f'zone table {path.rsplit("/", 1)[-1]}: {sum(1 for g, _ in rows if g.get("tag"))} gates and '
                          f'pen doors, {n} sectors')

    def _posts(self, s: int) -> bool:
        """Is door sector s one of a row of posts? Every sector of its tag is narrower than the smallest body (32) both
        ways: no body walks through such a sector, so the way it bars runs between them."""
        tag = self.m.sectors[s]['tag']
        if not tag:
            return False
        for o in self.m.bytag[tag]:
            xs, ys = [], []
            for li in self.m.slines[o]:
                x1, y1, x2, y2 = self.m.lpos(self.m.lines[li])
                xs += [x1, x2]; ys += [y1, y2]
            if not xs or max(xs) - min(xs) >= POST_SIZE or max(ys) - min(ys) >= POST_SIZE:
                return False
        return True

    def _across_posts(self, s: int, xa: float, ya: float, xb: float, yb: float) -> bool:
        """Does the way from a to b cross the row of posts that door sector s belongs to (from one side of the row's
        box to the other, along its thin side)?"""
        mv = self.mover.get(s, {})
        if not mv.get('posts'):
            return False
        box = mv.get('row')
        if box is None:
            # the row is the posts of the tag that stand within POST_ROW_GAP of one another, starting at s: one tag
            # can work several rows far apart (TARNHILL's 6023: five rows; the box of all of them made the row at
            # (1092..1148, 7620..7636) be crossed "along" it, so a way through its shut posts was a plain walk and a
            # seeker stood against them, 40 stuck checks in a round, 2026-12-10)
            boxes = {}
            for o in self.m.bytag[self.m.sectors[s]['tag']]:
                xs, ys = [], []
                for li in self.m.slines[o]:
                    x1, y1, x2, y2 = self.m.lpos(self.m.lines[li])
                    xs += [x1, x2]; ys += [y1, y2]
                boxes[o] = (min(xs), min(ys), max(xs), max(ys))
            row, todo = {s}, [s]
            while todo:
                a = boxes[todo.pop()]
                for o, b in boxes.items():
                    if o not in row and max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3]) <= POST_ROW_GAP:
                        row.add(o); todo.append(o)
            box = (min(boxes[o][0] for o in row), min(boxes[o][1] for o in row),
                   max(boxes[o][2] for o in row), max(boxes[o][3] for o in row))
            mv['row'] = box
        if box[2] - box[0] >= box[3] - box[1]:
            a, b, lo, hi = ya, yb, box[1], box[3]
        else:
            a, b, lo, hi = xa, xb, box[0], box[2]
        return (a < lo and b > hi) or (a > hi and b < lo)

    def _switch_of(self, s: int, d: dict) -> dict | None:
        """The switch record of mover sector s: its use lines, how long it stays passable, how to tell it is.

        hold: tics the mover stays open (or up) after it got there, None when it stays for good. Door_Raise
        (tag, speed, delay) and Plat_*WaitDownStay / *WaitUpStay (tag, speed, delay) wait `delay` tics
        (p_lnspec.cpp:234-240, 748-790: TICS(arg2)); Generic_Door (tag, speed, kind, delay, lock) waits delay * 35 / 8
        (p_lnspec.cpp:262-300: OCTICS(arg3)); Door_Open stays."""
        m = self.m
        tag = m.sectors[s]['tag']
        if not tag:
            return None
        key = ('sp', tag)
        if key in self._sw:
            return self._sw[key]
        src, hold = [], None
        for li in d.get('lines', ()):
            L = m.lines[li]
            # A repeatable line a player walks over calls the lift as a switch does: the walker's "press" is a walk
            # across it (side nl.CROSS_SIDE; nav_links.cross_spots). A line crossed from either side works it unless it
            # is first-side-only (p_spec.cpp:384, P_TestActivateLine). TARNHILL's sunken pools (line 339 -> sector 105)
            # and five more lifts were avoided, their rooms in no bot's data (2026-12-11).
            crossed = L['cross'] and L['repeat'] and not L['firstsideonly'] and d['kind'] == 'lift' \
                and L['special'] in LIFT_SP
            if not crossed and (not (L['puse'] or L['puseback']) or not L['repeat']):
                continue
            sp, a = L['special'], L['args']
            if sp in (13, 202) and a[4 if sp == 202 else 3]:          # needs a key
                continue
            if sp in (12, 13, 249):
                hold = a[2]
            elif sp == 202:
                hold = a[3] * 35 // 8 if (a[2] & 3) == 0 else None
            elif sp in (62, 64, 172, 206):
                hold = a[2]
            elif sp in (11, 14):
                hold = None
            else:
                continue                                              # perpetual and by-value lifts: not read
            if crossed and not (L['puse'] or L['puseback']):
                src.append((li, nl.CROSS_SIDE, 1, 0))
            else:
                src.append((li, None if L['puseback'] and L['puse'] else (1 if L['puseback'] else 0), 1, 0))
        if not src:
            return None
        sw = dict(sources=src, hold=hold, test=2 if d['kind'] == 'lift' else 1, tag=tag, name=d['why'])
        self._sw[key] = sw
        return sw

    # ---- Duke Nukem 3D maps: the converter's DK_S_OPERATE ops (tools/duke_effects.py, maps/duke/dukefx.acs)
    def _duke(self, path: str) -> None:
        m = self.m
        dk = nl.DukeScript(path, m.lines)
        if not dk.ok:
            return
        self.duke = dk
        self.notes += dk.notes
        nd = ns = na = npo = 0
        for op, d in sorted(dk.ops.items()):
            comment = d['comment']
            moves = [mv for mv in d['open'] if mv[0] != 'poly']
            polys = [mv for mv in d['open'] if mv[0] == 'poly']
            # A sliding or swinging door locked at the start with a switch that unlocks it (DEATHROW's harbour door, op 12:
            # the SLOTDOOR beside it) is a door used by hand whose record also names the unlock switch: the walker
            # presses the door, and while it stays shut, the switch (navwalk.acs nl_unlock). Avoided, the harbour and
            # the submarine were both absent from the reachable graph.
            unlock = dk.by_unlock.get(op, []) if d['locked'] and polys and not moves else []
            hand = [] if d['locked'] and not unlock else dk.by_hand.get(op, [])
            switch = dk.by_switch.get(op, [])
            # a swinging or sliding door (a polyobject) that opens by hand: _polyobjects makes it a door. Also a
            # rotating door (lotag 30) worked from switches: DEATHROW's hologram room is a ring of two polyobjects
            # turned a quarter by channel 3 (seven DIPSWITCH2 sprites); its orbit script only carries sprites round.
            # Avoided, the whole room had no cell (2026-12-10).
            rot = d['lotag'] == 30 and (hand or switch) and (not d['other'] or d.get('orbit'))
            if polys and not moves and (d['lotag'] in (23, 25) and hand and not d['other'] or rot) and not d['open0']:
                for mv in polys:
                    self.poly_ops.setdefault(mv[2], dict(op=op, comment=comment, hand=hand, switch=switch,
                                                         hold=d['hold'], moves=[], unlock=unlock))
                    self.poly_ops[mv[2]]['moves'].append(mv)
                npo += 1
                continue
            # a door nobody can open here (a touchplate, a combination, a lock with no switch) is avoided
            if polys or d['lotag'] not in (20, 21, 22) or not moves or d['other'] or d['open0'] or not (hand or switch):
                why = 'machinery'
                if not polys and d['lotag'] in (20, 21, 22) and moves and not (hand or switch):
                    why = 'locked, no switch' if d['locked'] else 'no use line'
                for _, tag, _, _ in moves:
                    for s in m.bytag.get(tag, []):
                        self.mover.setdefault(s, dict(kind='avoid', why=f'Duke op {op} ({comment}): {why}'))
                na += 1
                continue
            sw = None
            if not hand:
                # worked from switch lines only (Duke's door tiles and switch sprites on a channel): a switch link
                sw = dict(sources=[(li, side, presses, self._duke_level(li)) for li, side, presses in switch], hold=d['hold'],
                          test=1, tag=0, name=f'Duke op {op} ({comment})')
                ns += 1
            else:
                nd += 1
            fmoved: set[int] = set()
            for which, tag, z, ref in moves:
                for s in m.bytag.get(tag, []):
                    pl = self.cpl[s] if which == 'c' else self.fpl[s]
                    was = plane_z(pl, 0.0, 0.0)
                    if ref is not None:
                        now = plane_z(pl, *ref)
                        new = (pl[0] + (z - now), pl[1], pl[2], pl[3], pl[4])
                    else:
                        new = (float(z), 0.0, 0.0, 0.0, 0.0)
                    if which == 'c':
                        self.cpl[s] = new
                    else:
                        self.fpl[s] = new
                        if abs(plane_z(new, 0.0, 0.0) - was) > 16:
                            fmoved.add(s)
                    if s not in self.ctrl:
                        self.mover[s] = dict(kind='door', why=f'Duke op {op} ({comment})' +
                                             (', worked from a switch' if sw else ''), op=op)
                        if s in fmoved:
                            # its floor moves: the walker reads the door's state from the floor (at 0, 0, as
                            # GetSectorFloorZ gives it). Ceiling less floor says "open" of a door whose upper half
                            # is a 3D floor.
                            self.mover[s]['fopen'] = plane_z(self.fpl[s], 0.0, 0.0)
                        if sw:
                            self.mover[s]['sw'] = sw
                        else:
                            self.use_lines[s].extend(li for li, _ in hand)
        # A wall that an explosive blows open once (DK_S_BREAK: Duke's charges and SEENINE, DEATHROW's walls 59 / 60 east of
        # the cells and 234-236 by the yard) is a gate: shut until a player sets the explosive off, open for the rest of the
        # round. Its sectors stand at their open planes in the data and the walker reads them open by their height
        # (ng_open, no zone table row). Avoided, the places behind them were in no bot's data even once blown open.
        ng = 0
        for g, moves in sorted(dk.breaks.items()):
            for which, tag, z, ref in moves:
                for s in m.bytag.get(tag, []):
                    if s in self.ctrl or (s in self.mover and self.mover[s].get('kind') != 'gate'):
                        continue
                    pl = self.cpl[s] if which == 'c' else self.fpl[s]
                    new = (pl[0] + (z - plane_z(pl, *ref)), pl[1], pl[2], pl[3], pl[4]) if ref is not None \
                        else (float(z), 0.0, 0.0, 0.0, 0.0)
                    if which == 'c':
                        self.cpl[s] = new
                    else:
                        self.fpl[s] = new
                    if s not in self.mover:
                        ng += 1
                    mv = self.mover.get(s)
                    if not mv or mv.get('kind') != 'gate':
                        mv = self.mover[s] = dict(kind='gate', why=f'Duke break group {g}: blown open once by an explosive',
                                                  tag=tag)
                    # A level plane that moves gives the gate its open height (gate_word's row): the gap alone read
                    # walls open that were shut (DEATHROW's tag 43, 187 high shut / 245 blown, and tag 177, 117 / 152:
                    # both over NG_GAP, 2026-12-11). A sloped wall keeps the gap test, read at a point inside it.
                    if not new[1] and not new[2] and abs(plane_z(pl, 0.0, 0.0) - new[0]) > 2 \
                            and abs(plane_z(pl, 0.0, 0.0) - new[0]) > mv.get('moved', 0):
                        mv.update(plane='floor' if which == 'f' else 'ceiling', open=new[0],
                                  moved=abs(plane_z(pl, 0.0, 0.0) - new[0]))
        if ng:
            self.notes.append(f'Duke walls an explosive blows open (DK_S_BREAK), taken for gates: {ng} sectors')
        # switch-driven movers (SE31 / SE32 channels) and anything else a script moves: avoided
        text = open(path, encoding='latin1').read()
        for fn, tag in re.findall(r'\b(Floor_MoveToValue|Ceiling_MoveToValue|DK_PLANE_TO\(\d)\s*[(,]\s*(\d+)', text):
            for s in m.bytag.get(int(tag), []):
                if s not in self.mover and s not in self.ctrl:
                    self.mover[s] = dict(kind='avoid', why='Duke script mover (switch or channel)')
        self.notes.append(f'Duke ops: {nd} doors opened by use, {ns} doors opened from switch lines, {npo} swinging or '
                          f'sliding doors (polyobjects) opened by use, {na} avoided (machinery, locked, no use line)')

    def _duke_level(self, li: int) -> int:
        """The `level` argument of a Duke use line (maps/duke/dukefx.acs dk_level): 0 any height, else the user
        must stand upstairs (bit 0 set) or downstairs of the height (level >> 1) - 32768."""
        a = self.m.lines[li]['args']
        return a[4] if a[0] == 801 else a[3]

    # ---- polyobjects: the shape drawn at its anchor (9300) stands at its spawn spot (9301 / 9302)
    def _polyobjects(self) -> None:
        m = self.m
        anchors = {t['angle']: t for t in m.things if t['type'] == 9300}
        spots = {t['angle']: t for t in m.things if t['type'] in (9301, 9302)}
        starts = {L['args'][0]: L for L in m.lines if L['special'] == 1}
        expl = collections.defaultdict(list)
        for L in m.lines:
            if L['special'] == 5:
                expl[L['args'][0]].append(L)
        bym = collections.defaultdict(list)
        for L in m.lines:
            bym[L['v1']].append(L)
        nd = 0
        leaves: dict = collections.defaultdict(lambda: ([], []))     # op -> (its doors' lines shut, the same open)
        self._poly_lines: dict[int, set] = {}
        chains = {}
        for po in spots:
            lines = list(expl.get(po, []))
            if po in starts:
                L = starts[po]
                seen = {L['id']}
                lines.append(L)
                while True:
                    nxt = [n for n in bym[L['v2']] if n['id'] not in seen]
                    if not nxt:
                        break
                    L = nxt[0]
                    seen.add(L['id'])
                    lines.append(L)
            chains[po] = lines
            self._poly_lines[po] = {L['id'] for L in lines}
        for po, sp in sorted(spots.items()):
            an = anchors.get(po)
            if an is None:
                continue
            lines = chains[po]
            r = 0.0
            for L in lines:
                for v in (L['v1'], L['v2']):
                    r = max(r, math.hypot(m.verts[v][0] - an['x'], m.verts[v][1] - an['y']))
            pop = self.poly_ops.get(po)
            if pop is None:
                self.avoid_zones.append((sp['x'], sp['y'], r + PLAYER_R, f'polyobject {po}'))
                continue
            # A door. In the game its lines stand at the spawn spot (drawn round the anchor); shut is how the map
            # saves it. Open: the op's own moves, Polyobj_Move(po, speed, byte angle, distance) and
            # Polyobj_RotateLeft / Right(po, speed, byte angle) about the spot (p_lnspec.cpp:124-175).
            key = POLY_ID - po
            ox, oy = sp['x'] - an['x'], sp['y'] - an['y']
            mx = my = turn = 0.0
            for _, fn, _, _, a, b in pop['moves']:
                if fn == 'Polyobj_Move':
                    mx += b * math.cos(a * math.tau / 256)
                    my += b * math.sin(a * math.tau / 256)
                elif fn == 'Polyobj_RotateLeft':
                    turn += a * math.tau / 256
                elif fn == 'Polyobj_RotateRight':
                    turn -= a * math.tau / 256
            segs = {}
            for L in lines:
                x1, y1, x2, y2 = m.lpos(L)
                shut = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
                segs[L['id']] = shut
                pts = []
                for x, y in ((shut[0], shut[1]), (shut[2], shut[3])):
                    dx, dy = x - sp['x'], y - sp['y']
                    pts += [sp['x'] + dx * math.cos(turn) - dy * math.sin(turn) + mx,
                            sp['y'] + dx * math.sin(turn) + dy * math.cos(turn) + my]
                leaves[pop['op']][0].append(shut)
                leaves[pop['op']][1].append(tuple(pts))
                for table, (ax, ay, bx, by) in ((self.poly_shut, shut), (self.poly_open, pts)):
                    for gx in range(int(min(ax, bx) // GRID), int(max(ax, bx) // GRID) + 1):
                        for gy in range(int(min(ay, by) // GRID), int(max(ay, by) // GRID) + 1):
                            table[(gx, gy)].append((ax, ay, bx, by, key))
            ids = {L['id'] for L in lines}
            first = min(q for q, o in self.poly_ops.items() if o['op'] == pop['op'])
            if first != po and POLY_ID - first in self.mover:
                sw = self.mover[POLY_ID - first]['sw']         # the other leaf of a double door: one switch record
            else:
                sw = dict(sources=[], hold=pop['hold'], test=3, tag=0, seg={}, skip=set(),
                          name=f'Duke op {pop["op"]} ({pop["comment"]}), polyobject door')
                if pop.get('switch') and not pop['hand']:
                    sw['state_op'] = pop['op']
                # the lines near the door that also run the op by hand (the door sector's own walls)
                sw['sources'] += [(li, side, 1, self._duke_level(li)) for li, side in pop['hand']
                                  if not any(li in o for o in self._poly_lines.values())]
                # switch lines elsewhere that turn it (a rotating door, lotag 30)
                sw['sources'] += [(li, side, presses, self._duke_level(li)) for li, side, presses in pop.get('switch', [])
                                  if not pop['hand']]
                # the switch that unlocks a door locked at the start (nav-build: a second stand point of its records)
                if pop.get('unlock'):
                    sw['unlock'] = [(li, side, 1, self._duke_level(li)) for li, side in pop['unlock']]
            # its own lines: one-sided, used from the front (p_map.cpp:5271-5364), where they stand in the game
            sw['sources'] += [(li, 0, 1, self._duke_level(li)) for li, side in pop['hand'] if li in ids and side != 1]
            sw['seg'].update(segs)
            sw['skip'] |= ids
            self.mover[key] = dict(kind='poly', why=sw['name'], po=po, sw=sw, tag=0)
            nd += 1
            # A door turned from switches elsewhere (a rotating ring, lotag 30) is a toggle: a press turns it open, the
            # next one back. Where its lines stand when open they cover other ways (DEATHROW's hologram ring: turned
            # so a bot can walk in, its walls cover the doors by the console, the way up to the ledge). Those ways are
            # links of a second record, "turned back", worked from the same switches and tested by sight across its
            # open lines. Omitting these links made the ledge unreachable.
            if pop.get('switch') and not pop['hand']:
                rkey = POLY_REV_ID - po
                if first != po and POLY_REV_ID - first in self.mover:
                    rsw = self.mover[POLY_REV_ID - first]['sw']
                else:
                    rsw = dict(sources=list(sw['sources']), hold=None, test=3, tag=0, seg={}, skip=set(), rev=True,
                               state_op=pop['op'],
                               name=f'Duke op {pop["op"]} ({pop["comment"]}), polyobject door turned back')
                    # where a press of each record turns the lines to (nav-build's stand points)
                    rsw['dest'], sw['dest'] = sw['seg'], rsw['seg']
                rsw['seg'].update({li: leaves[pop['op']][1][len(leaves[pop['op']][1]) - len(lines) + i]
                                   for i, li in enumerate(L['id'] for L in lines)})
                rsw['skip'] |= ids
                self.mover[rkey] = dict(kind='poly', why=rsw['name'], po=po, sw=rsw, tag=0)
                self.poly_rev[key] = rkey
        for key, mv in self.mover.items():
            if mv['kind'] == 'poly' and 'pa' not in mv['sw']:
                op = self.poly_ops[mv['po']]['op']
                # (turned back: the two points either side of its open lines, seeing each other once it is shut)
                if mv['sw'].get('rev'):
                    mv['sw']['pa'], mv['sw']['pb'] = self._poly_test(leaves[op][1], leaves[op][0])
                else:
                    mv['sw']['pa'], mv['sw']['pb'] = self._poly_test(*leaves[op])
        if spots:
            self.notes.append(f'polyobjects: {nd} doors (links with a record), {len(spots) - nd} avoided (circle of '
                              f'their reach round the spawn spot)')

    def _poly_test(self, shut: list, opened: list) -> tuple:
        """Two points either side of a polyobject door's shut lines that see each other once it is open: the
        walker's test of the door (sight is stopped by a polyobject's lines, p_sight.cpp:315-319). Tried along
        the longest lines; the pair clearest of where the lines stand when open, with no wall between, wins."""
        def dist(px, py, seg):
            qx, qy = _nearest_on_seg(*seg, px, py)
            return math.hypot(px - qx, py - qy)

        def cross(a, b, seg):
            x1, y1, x2, y2 = seg
            d1 = (x2 - x1) * (a[1] - y1) - (y2 - y1) * (a[0] - x1)
            d2 = (x2 - x1) * (b[1] - y1) - (y2 - y1) * (b[0] - x1)
            d3 = (b[0] - a[0]) * (y1 - a[1]) - (b[1] - a[1]) * (x1 - a[0])
            d4 = (b[0] - a[0]) * (y2 - a[1]) - (b[1] - a[1]) * (x2 - a[0])
            return d1 * d2 <= 0 and d3 * d4 <= 0
        walls = [self.m.lpos(L) for L in self.m.lines if L['bs'] is None or L['fs'] is None]
        # A step of more than STEP between two sectors stops the walker's sight test too (it is made 32 above the
        # cell's floor), and its map spot cannot stand over one: DEATHROW's hologram ring had a test point inside a
        # switch pillar whose top is 65 above the floor.
        S = self.m.sectors
        walls += [self.m.lpos(L) for L in self.m.lines if L['bs'] is not None and L['fs'] is not None
                  and abs(S[L['fs']]['floor'] - S[L['bs']]['floor']) > STEP]
        # and a door's (a mover's) lines: shut, it stops sight (the turned-back points either side of the north door
        # of DEATHROW's ring room never saw each other)
        walls += [self.m.lpos(L) for L in self.m.lines if L['bs'] is not None and L['fs'] is not None
                  and (L['fs'] in self.mover or L['bs'] in self.mover)]
        best = None
        # (every line, the longest first: round DEATHROW's ring a map spot fits outside only at the ramps' mouths)
        for seg in sorted(shut, key=lambda s: -math.hypot(s[2] - s[0], s[3] - s[1])):
            x1, y1, x2, y2 = seg
            ln = math.hypot(x2 - x1, y2 - y1)
            if ln < 8:
                continue
            nx, ny = (y2 - y1) / ln, -(x2 - x1) / ln
            for t in (0.5, 0.25, 0.75, 0.125, 0.875):
                mx, my = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
                for off in (24.0, 28.0, 32.0, 40.0, 48.0):
                    a, b = (mx + nx * off, my + ny * off), (mx - nx * off, my - ny * off)
                    if any(cross(a, b, o) for o in opened):
                        continue
                    # The walker moves a map spot to each point (SetActorPosition), which fails where the spot's
                    # radius (20) meets a wall, a step or the door itself (P_MoveThing, p_things.cpp:174-175:
                    # P_TestMobjLocation): left where it was, the test compared old places and read the door open
                    # (DEATHROW's hologram ring, 2026-12-10). Both points keep SPOT_FIT clear of them.
                    if any(min(dist(*q, o) for o in shut + opened) < SPOT_FIT for q in (a, b)):
                        continue
                    # Not in a door or other mover's sector, nor where the room is lower than a body: a shut door has no
                    # room for the spot either. The ring's turned-back points lay in the north door (floor and ceiling
                    # 327), the spot stayed put and the ring read shut-back while it stood open (walk test, 2026-12-11).
                    if any(self._spot_room(*q) is False for q in (a, b)):
                        continue
                    if any(abs(w[0] - q[0]) < 2048 and _seg_box(*w, q[0] - SPOT_FIT, q[1] - SPOT_FIT, q[0] + SPOT_FIT,
                                                                q[1] + SPOT_FIT) and dist(*q, w) < SPOT_FIT
                           for w in walls for q in (a, b)):
                        continue
                    box = (min(a[0], b[0]) - 1, min(a[1], b[1]) - 1, max(a[0], b[0]) + 1, max(a[1], b[1]) + 1)
                    if any(w[0] >= box[0] - 2048 and _seg_box(*w, *box) and cross(a, b, w) for w in walls):
                        continue
                    clear = min((min(dist(*a, o), dist(*b, o), dist(mx, my, o)) for o in opened), default=99.0)
                    if best is None or clear > best[0]:
                        best = (clear, a, b)
                    if clear >= 12.0:
                        return a, b
        if best is None:
            x1, y1, x2, y2 = max(shut, key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]))
            ln = math.hypot(x2 - x1, y2 - y1) or 1.0
            mx, my, nx, ny = (x1 + x2) / 2, (y1 + y2) / 2, (y2 - y1) / ln, -(x2 - x1) / ln
            return (mx + nx * 20, my + ny * 20), (mx - nx * 20, my - ny * 20)
        return best[1], best[2]

    def _spot_room(self, x: float, y: float) -> bool | None:
        """Is there room for the walker's map spot at (x, y): a sector that is no mover and is 64 or more high? None
        off the map."""
        try:
            sec = self._sector_at_slow(x, y)
        except Exception:
            return None
        if sec is None or sec < 0:
            return None
        S = self.m.sectors[sec]
        return sec not in self.mover and S['ceil'] - S['floor'] >= 64

    # ---- teleport lines: not expressed (no 8-neighbour link can hold them): their sectors' lines are noted
    def _teleports(self) -> None:
        """self.tele: the teleport lines a player walks over that have one certain destination, as dict(line, seg,
        dest (x, y), up (height above the floor it comes out at), name).

        Teleport 70 and Teleport_NoStop 154 are (tid, sector tag), Teleport_NoFog 71 is (tid, angle use, tag). The
        destination is picked as the engine picks it (SelectTeleDest, p_teleport.cpp:254-330): with a tid, one of
        the destination things of that tid at random (only those in a sector of the tag, when a tag is given);
        with a tag alone, the first destination thing found in a sector of that tag. More than one candidate is
        not relied on. A line teleports only a body that crosses it from its front (p_teleport.cpp:369-372)."""
        m = self.m
        self.tele: list[dict] = []
        dests = [(t, self._sector_at_slow(t['x'], t['y'])) for t in m.things if t['type'] in TELE_DEST]
        left: collections.Counter = collections.Counter()
        for li, L in enumerate(m.lines):
            sp = L['special']
            if sp not in TELEPORT_SP:
                continue
            name = TELEPORT_SP[sp]
            if sp not in (70, 71, 154):
                left[name] += 1
                continue
            if not L['cross'] or not L['repeat']:
                left[f'{name} (not walked over, or works once)'] += 1
                continue
            tid, tag = L['args'][0], L['args'][2 if sp == 71 else 1]
            if tid:
                cand = [t for t, s in dests if t['tid'] == tid and
                        (not tag or (s is not None and s >= 0 and m.sectors[s]['tag'] == tag))]
            elif tag:
                cand = [t for t, s in dests if s is not None and s >= 0 and m.sectors[s]['tag'] == tag]
            else:
                cand = []
            if len(cand) != 1:
                left[f'{name} ({"no destination" if not cand else "more than one destination"})'] += 1
                continue
            t = cand[0]
            self.tele.append(dict(line=li, seg=m.lpos(L), dest=(t['x'], t['y']),
                                  up=t['z'] if t['type'] == 9044 else 0.0, name=name))
        if self.tele:
            n = collections.Counter(t['name'] for t in self.tele)
            self.notes.append('teleport lines with one destination (links of kind tele where a cell reaches them): ' +
                              ', '.join(f'{k} {v}' for k, v in sorted(n.items())))
        if left:
            self.notes.append('teleport lines not used by bots: ' + ', '.join(f'{k} {v}' for k, v in sorted(left.items())))

    # ---- solid things (decorations, invisible bridges)
    def _things(self, actors: str | None) -> None:
        table = dict(SOLID_THINGS)
        hanging = set()
        defined = set()
        if actors:
            defined = {int(n) for n in re.findall(r'actor\s+\w+(?:\s*:\s*\w+)?\s+(\d+)', open(actors, encoding='latin1').read())}
        for num, (r, h, ceil) in strife_solid_things().items():
            if num not in defined:              # a converted Duke map's own actor of that number comes first
                table[num] = (r, h)
                if ceil:
                    hanging.add(num)
        if actors:
            txt = open(actors, encoding='latin1').read()
            for name, num, body in re.findall(r'actor\s+(\w+)\s+(\d+)\s*\{(.*?)\n\}', txt, re.S):
                if '+SOLID' in body and '+NOBLOCKMAP' not in body:
                    r = re.search(r'Radius\s+([\d.]+)', body)
                    h = re.search(r'Height\s+([\d.]+)', body)
                    table[int(num)] = (float(r.group(1)) if r else 20.0, float(h.group(1)) if h else 16.0)
        nb = ns = 0
        for t in self.m.things:
            if t['type'] in BRIDGE_THINGS:
                r, h = BRIDGE_THINGS[t['type']]
                r, h = (t['args'][0] or r), (t['args'][1] or h)
                nb += 1
            elif t['type'] in table:
                r, h = table[t['type']]
                ns += 1
            else:
                continue
            s = self._sector_at_slow(t['x'], t['y'])
            if s is None:
                continue
            if t['type'] in hanging:              # +SPAWNCEILING: hangs from the ceiling, its height below it
                z = plane_z(self.cpl[s], t['x'], t['y']) - t['z'] - float(h)
            else:
                z = plane_z(self.fpl[s], t['x'], t['y']) + t['z']
            self.things_solid.append((t['x'], t['y'], float(r), z, z + float(h)))
        self.notes.append(f'things: {ns} solid decorations, {nb} invisible bridges')

    def _planes_of(self, s: int) -> list[tuple]:
        out = [self.fpl[s], self.cpl[s]]
        for c, _ in self.ff.get(s, []):
            out += [self.fpl[c], self.cpl[c]]
        return out

    # ---- point -> sector: a raster of sector numbers every RASTER units (scanline fill, as hb_map.scan)
    def _raster(self) -> None:
        m = self.m
        xs = [v[0] for v in m.verts]
        ys = [v[1] for v in m.verts]
        self.x0 = math.floor(min(xs) / GRID) * GRID
        self.y0 = math.floor(min(ys) / GRID) * GRID
        self.gw = int(math.ceil((max(xs) - self.x0) / GRID)) + 1
        self.gh = int(math.ceil((max(ys) - self.y0) / GRID)) + 1
        rw, rh = self.gw * GRID // RASTER, self.gh * GRID // RASTER
        self.rw, self.rh = rw, rh
        segs = []
        for L in m.lines:
            ax, ay, bx, by = m.lpos(L)
            if ay != by:
                segs.append((min(ay, by), max(ay, by), ax, ay, bx, by, L['fs'], L['bs']))
        segs.sort(key=lambda s: s[0])
        rows = []
        active = []
        k = 0
        for j in range(rh):
            y = self.y0 + (j + 0.5) * RASTER + 0.0137
            while k < len(segs) and segs[k][0] <= y:
                active.append(segs[k])
                k += 1
            active = [s for s in active if s[1] > y]
            xc = []
            for lo, hi, ax, ay, bx, by, fs, bs in active:
                if lo <= y < hi:
                    xc.append((ax + (y - ay) * (bx - ax) / (by - ay), fs if by > ay else bs))
            xc.sort(key=lambda t: t[0])
            row = array('i', [-1]) * rw
            for q in range(len(xc) - 1):
                s = xc[q][1]
                if s is None:
                    continue
                i0 = max(0, int(math.ceil((xc[q][0] - self.x0) / RASTER - 0.5)))
                i1 = min(rw, int(math.ceil((xc[q + 1][0] - self.x0) / RASTER - 0.5)))
                for i in range(i0, i1):
                    row[i] = s
            rows.append(row)
        self.rows = rows
        # The raster answers for a whole 8-unit square from its middle: wrong beside a line, and blind to a sector
        # thinner than a square (a 12-unit door slab). Squares a line runs through are looked up exactly instead.
        mixed = [bytearray(rw) for _ in range(rh)]
        for L in m.lines:
            ax, ay, bx, by = m.lpos(L)
            n = max(1, int(math.hypot(bx - ax, by - ay) / (RASTER / 4)) + 1)
            for q in range(n + 1):
                i = int((ax + (bx - ax) * q / n - self.x0) // RASTER)
                j = int((ay + (by - ay) * q / n - self.y0) // RASTER)
                for jj in (j - 1, j, j + 1):
                    if 0 <= jj < rh:
                        for ii in (i - 1, i, i + 1):
                            if 0 <= ii < rw:
                                mixed[jj][ii] = 1
        self.mixed = mixed
        self._exact_cache: dict = {}

    def sector_at(self, x: float, y: float) -> int:
        i = int((x - self.x0) // RASTER)
        j = int((y - self.y0) // RASTER)
        if 0 <= i < self.rw and 0 <= j < self.rh:
            if self.mixed[j][i]:
                key = (int(x * 4), int(y * 4))
                s = self._exact_cache.get(key)
                if s is None:
                    s = self._sector_exact(x, y)
                    self._exact_cache[key] = s
                return s
            return self.rows[j][i]
        return -1

    def _sector_exact(self, px: float, py: float) -> int:
        """The sector at a point by the nearest line west of it, as the raster reads a row (the line hash, bucket
        by bucket)."""
        py += 0.0137
        by = int((py - self.y0) // GRID)
        best = None
        for bx in range(int((px - self.x0) // GRID), -2, -1):
            for li in self.lh.get((bx, by), ()):
                x1, y1, x2, y2 = self.lpos[li]
                if (y1 > py) == (y2 > py):
                    continue
                x = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
                if x > px:
                    continue
                if best is None or x > best[0]:
                    L = self.m.lines[li]
                    best = (x, L['fs'] if y2 > y1 else L['bs'])
            if best is not None and best[0] >= self.x0 + bx * GRID:
                break
        if best is None or best[1] is None:
            return -1
        return best[1]

    # ---- lines and solid things by 64-unit bucket
    def _line_hash(self) -> None:
        self.lh = collections.defaultdict(list)
        for L in self.m.lines:
            x1, y1, x2, y2 = self.m.lpos(L)
            for bx in range(int((min(x1, x2) - self.x0) // GRID), int((max(x1, x2) - self.x0) // GRID) + 1):
                for by in range(int((min(y1, y2) - self.y0) // GRID), int((max(y1, y2) - self.y0) // GRID) + 1):
                    if _seg_box(x1, y1, x2, y2, self.x0 + bx * GRID, self.y0 + by * GRID,
                                self.x0 + (bx + 1) * GRID, self.y0 + (by + 1) * GRID):
                        self.lh[(bx, by)].append(L['id'])
        self.th = collections.defaultdict(list)
        for i, (x, y, r, _, _) in enumerate(self.things_solid):
            for bx in range(int((x - r - self.x0) // GRID), int((x + r - self.x0) // GRID) + 1):
                for by in range(int((y - r - self.y0) // GRID), int((y + r - self.y0) // GRID) + 1):
                    self.th[(bx, by)].append(i)
        self.lpos = [self.m.lpos(L) for L in self.m.lines]
        self._line_ok: dict = {}
        self._body_cache: dict = {}
        self._touch_cache: dict = {}
        # movers that stand as a wall until they are worked: doors, gates, and avoided movers that are shut in the
        # map as it is saved. Their lines by bucket, for door_touch.
        S = self.m.sectors
        self.wallish = {s for s, mv in self.mover.items() if mv['kind'] in ('door', 'gate')
                        or (mv['kind'] == 'avoid' and S[s]['ceil'] - S[s]['floor'] < PLAYER_H)}
        self.mh = collections.defaultdict(list)
        for key, ids in self.lh.items():
            for li in ids:
                L = self.m.lines[li]
                if L['fs'] in self.wallish or L['bs'] in self.wallish:
                    self.mh[key].append(li)

    # ---- the column at a point: solid intervals [(bottom, top)] from low to high, water intervals
    def column(self, s: int, x: float, y: float) -> tuple[list, list]:
        key = s if self.flat[s] else (s, int(x) >> 3, int(y) >> 3)
        hit = self._col_cache.get(key)
        if hit is not None:
            return hit
        sol = [(-INF, plane_z(self.fpl[s], x, y))]
        zc = plane_z(self.cpl[s], x, y)
        wat = []
        for c, t in self.ff.get(s, []):
            bot, top = plane_z(self.fpl[c], x, y), plane_z(self.cpl[c], x, y)
            if top <= bot:
                continue
            if t == 1:
                sol.append((bot, top))
            elif t == 2:
                wat.append((bot, top))
        sol.append((zc, INF))
        sol.sort()
        merged = []
        for b, t in sol:
            if merged and b <= merged[-1][1] + 0.01:
                merged[-1] = (merged[-1][0], max(merged[-1][1], t))
            else:
                merged.append((b, t))
        out = (merged, wat)
        self._col_cache[key] = out
        return out

    def column_at(self, x: float, y: float) -> tuple[int, list, list]:
        """Sector, solid intervals and water at a point, with solid things and bridges added."""
        s = self.sector_at(x, y)
        if s < 0:
            return s, [(-INF, INF)], []
        sol, wat = self.column(s, x, y)
        b = (int((x - self.x0) // GRID), int((y - self.y0) // GRID))
        th = self.th.get(b)
        if th:
            add = [(self.things_solid[i][3], self.things_solid[i][4]) for i in th
                   if abs(self.things_solid[i][0] - x) <= self.things_solid[i][2]
                   and abs(self.things_solid[i][1] - y) <= self.things_solid[i][2]]
            if add:
                allv = sorted(sol + add)
                merged = []
                for lo, hi in allv:
                    if merged and lo <= merged[-1][1] + 0.01:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                    else:
                        merged.append((lo, hi))
                sol = merged
        # At the submarine pool's rim a swimmer's box reaches a floor in the next sector before its centre does.
        # P_LineOpening_XFloors tests both sectors at that box crossing. Give the point a zero-thickness support
        # surface so the route builder can place a cell there and the swim simulation can rise onto it.
        if wat and self.m.name == 'DEATHROW' and 200 <= x <= 1300 and 2300 <= y <= 3100:
            edge = self._water_edge_floors(x, y, sol, wat)
            if edge:
                merged = []
                for lo, hi in sorted(sol + [(z, z) for z in edge]):
                    if merged and lo <= merged[-1][1] + 0.01:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                    else:
                        merged.append((lo, hi))
                sol = merged
        return s, sol, wat

    def _water_edge_floors(self, x: float, y: float, sol: list, wat: list) -> list[float]:
        """Floors touched by a swimmer's body at the Death Row submarine, but absent at its centre."""
        r = PLAYER_R - TOUCH
        touched = set()
        seen = set()
        for bx in range(int((x - r - self.x0) // GRID), int((x + r - self.x0) // GRID) + 1):
            for by in range(int((y - r - self.y0) // GRID), int((y + r - self.y0) // GRID) + 1):
                for li in self.lh.get((bx, by), ()):
                    if li in seen:
                        continue
                    seen.add(li)
                    if not _seg_box(*self.lpos[li], x - r, y - r, x + r, y + r):
                        continue
                    line = self.m.lines[li]
                    if line['fs'] is not None and line['bs'] is not None and not line['block']:
                        touched.update((line['fs'], line['bs']))
        limit = max(top for _bottom, top in wat) + SWIM_OUT
        base = sol[0][1]
        floors = set()
        for s in touched:
            for z in self.standable(self.column(s, x, y)[0]):
                if base + STEP < z <= limit and not any(lo + TOUCH < z < hi - TOUCH for lo, hi in sol):
                    floors.add(z)
        return sorted(floors)

    @staticmethod
    def standable(sol: list) -> list[float]:
        """Tops with a player's headroom above them."""
        return [sol[i][1] for i in range(len(sol) - 1) if sol[i + 1][0] - sol[i][1] >= PLAYER_H]

    @staticmethod
    def floor_under(sol: list, z: float) -> tuple[float, float]:
        """(the highest top at or below z, the bottom of the next solid above it)."""
        for i in range(len(sol) - 1, -1, -1):
            if sol[i][1] <= z + 0.01:
                return sol[i][1], (sol[i + 1][0] if i + 1 < len(sol) else INF)
        return -INF, sol[0][0]

    # ---- a player's body (radius 24, height 64) standing at (x, y) with feet at z
    def _side_ok(self, s: int, x: float, y: float, z: float) -> bool:
        sol, _ = self.column(s, x, y)
        top, above = self.floor_under(sol, z + STEP)
        if top == -INF:
            return False
        return above - max(z, top) >= PLAYER_H - 0.01

    def body_ok(self, x: float, y: float, z: float) -> bool:
        key = (int(x * 2), int(y * 2), int(z))      # a link and its way back test the same points
        hit = self._body_cache.get(key)
        if hit is None:
            hit = self._body_ok(x, y, z)
            self._body_cache[key] = hit
        return hit

    def _body_ok(self, x: float, y: float, z: float) -> bool:
        # A box that only touches a line does not hit it (PIT_CheckLine, p_map.cpp:694-698: a body passes a gap
        # exactly as wide as itself), so the box tested is a hair smaller than the body.
        r = PLAYER_R - TOUCH
        bx0, by0, bx1, by1 = x - r, y - r, x + r, y + r
        seen = set()
        for bx in range(int((bx0 - self.x0) // GRID), int((bx1 - self.x0) // GRID) + 1):
            for by in range(int((by0 - self.y0) // GRID), int((by1 - self.y0) // GRID) + 1):
                for li in self.lh.get((bx, by), ()):
                    if li in seen:
                        continue
                    seen.add(li)
                    x1, y1, x2, y2 = self.lpos[li]
                    if not _seg_box(x1, y1, x2, y2, bx0, by0, bx1, by1):
                        continue
                    L = self.m.lines[li]
                    if L['fs'] is None or L['bs'] is None or L['block'] or L['midtex3d']:
                        return False
                    fs, bs = L['fs'], L['bs']
                    if self.flat[fs] and self.flat[bs]:
                        key = (li, int(round(z)))
                        ok = self._line_ok.get(key)
                        if ok is None:
                            ok = self._side_ok(fs, x, y, z) and self._side_ok(bs, x, y, z)
                            self._line_ok[key] = ok
                    else:
                        qx, qy = _nearest_on_seg(x1, y1, x2, y2, x, y)
                        ok = self._side_ok(fs, qx, qy, z) and self._side_ok(bs, qx, qy, z)
                    if not ok:
                        return False
                for i in self.th.get((bx, by), ()):
                    tx, ty, tr, tb, tt = self.things_solid[i]
                    if abs(tx - x) < tr + r and abs(ty - y) < tr + r and tt > z + STEP and tb < z + PLAYER_H:
                        return False
        return True

    def body_with(self, x: float, y: float, z: float, s: int, level: float) -> bool:
        """Does the body fit at (x, y) with its feet at z while the lift sector s stands with its floor at `level`
        (the data has every lift at rest)? Not cached."""
        if not self.flat[s]:
            return False
        keep = (self.fpl[s], self._col_cache.pop(s, None), self._line_ok)
        self.fpl[s] = (level, 0.0, 0.0, 0.0, 0.0)
        self._line_ok = {}
        try:
            return self._body_ok(x, y, z)
        finally:
            self.fpl[s], self._line_ok = keep[0], keep[2]
            self._col_cache.pop(s, None)
            if keep[1] is not None:
                self._col_cache[s] = keep[1]

    def _box_lines(self, x: float, y: float, r: float):
        """The lines the box of half-width r round (x, y) meets."""
        bx0, by0, bx1, by1 = x - r, y - r, x + r, y + r
        seen = set()
        for bx in range(int((bx0 - self.x0) // GRID), int((bx1 - self.x0) // GRID) + 1):
            for by in range(int((by0 - self.y0) // GRID), int((by1 - self.y0) // GRID) + 1):
                for li in self.lh.get((bx, by), ()):
                    if li not in seen:
                        seen.add(li)
                        if _seg_box(*self.lpos[li], bx0, by0, bx1, by1):
                            yield self.m.lines[li]

    def lifts_beside(self, x: float, y: float) -> list[int]:
        """The lift sectors the body's box at (x, y) meets a line of."""
        out = []
        for L in self._box_lines(x, y, PLAYER_R):
            for o in (L['fs'], L['bs']):
                if o is not None and o not in out and self.mover.get(o, {}).get('kind') == 'lift':
                    out.append(o)
        return out

    def rests(self, x: float, y: float, z: float, lift: int, level: float) -> bool:
        """Does the smallest body, its centre at (x, y) over a lower floor, still rest at height z on a floor beside
        it (the engine stands a body on the highest floor its box meets, P_CheckPosition, p_map.cpp)? The lift sector
        `lift` counts with its floor at `level`."""
        for L in self._box_lines(x, y, SMALL_R):
            if L['fs'] is None or L['bs'] is None:
                continue
            qx, qy = _nearest_on_seg(*self.lpos[L['id']], x, y)
            for o in (L['fs'], L['bs']):
                f = level if o == lift else plane_z(self.fpl[o], qx, qy)
                if z - STEP <= f <= z + 0.01:
                    return True
        return False

    def door_touch(self, x: float, y: float, z: float) -> tuple:
        """The doors, gates and shut movers a body standing at (x, y) with its feet at z reaches into (sectors it
        could be in with the mover open). With such a door shut nobody stands there: the way to that point is a way
        through the door. Exact: every line the body's box meets is looked at, however thin the door."""
        key = (int(x * 2), int(y * 2), int(z))
        hit = self._touch_cache.get(key)
        if hit is not None:
            return hit
        r = PLAYER_R - 1.0           # a wall flush with the door is 24 away from a body that stands beside it
        bx0, by0, bx1, by1 = x - r, y - r, x + r, y + r
        got = []
        s = self.sector_at(x, y)
        if s in self.wallish:
            got.append(s)
        seen = set()
        for bx in range(int((bx0 - self.x0) // GRID), int((bx1 - self.x0) // GRID) + 1):
            for by in range(int((by0 - self.y0) // GRID), int((by1 - self.y0) // GRID) + 1):
                for li in self.mh.get((bx, by), ()):
                    if li in seen:
                        continue
                    seen.add(li)
                    x1, y1, x2, y2 = self.lpos[li]
                    if not _seg_box(x1, y1, x2, y2, bx0, by0, bx1, by1):
                        continue
                    L = self.m.lines[li]
                    qx, qy = _nearest_on_seg(x1, y1, x2, y2, x, y)
                    for s in (L['fs'], L['bs']):
                        if s in self.wallish and s not in got and self._side_ok(s, qx, qy, z):
                            got.append(s)
        if self.poly_shut:
            for bx in range(int(bx0 // GRID), int(bx1 // GRID) + 1):
                for by in range(int(by0 // GRID), int(by1 // GRID) + 1):
                    for x1, y1, x2, y2, pk in self.poly_shut.get((bx, by), ()):
                        if pk not in got and _seg_box(x1, y1, x2, y2, bx0, by0, bx1, by1):
                            got.append(pk)
            # A ring turned from switches that the body touches where it stands shut and where it stands open (by
            # the place its arcs meet) is a wall either way, no doorway: a bot at DEATHROW's (592, -379) pressed the
            # ring open to pass, and the south arc turning in pushed it about for 30 s (2026-12-11).
            for pk in [k for k in got if k in self.poly_rev]:
                if any(q == pk and _seg_box(x1, y1, x2, y2, bx0, by0, bx1, by1)
                       for bx in range(int(bx0 // GRID), int(bx1 // GRID) + 1)
                       for by in range(int(by0 // GRID), int(by1 // GRID) + 1)
                       for x1, y1, x2, y2, q in self.poly_open.get((bx, by), ())):
                    got.remove(pk)
        hit = tuple(got)
        self._touch_cache[key] = hit
        return hit

    def _poly_slides(self, pk: int) -> bool:
        """Does the polyobject door of mover key pk only slide (Polyobj_Move, no turn)?"""
        mv = self.mover.get(pk)
        if not mv or 'po' not in mv:
            return False
        return all(m[1] == 'Polyobj_Move' for m in self.poly_ops[mv['po']]['moves'])

    def poly_crossed(self, table: dict, xa: float, ya: float, xb: float, yb: float) -> set[int]:
        """The polyobject doors (mover keys) with a line the segment a-b crosses; table: poly_shut or poly_open."""
        out: set[int] = set()
        for bx in range(int(min(xa, xb) // GRID), int(max(xa, xb) // GRID) + 1):
            for by in range(int(min(ya, yb) // GRID), int(max(ya, yb) // GRID) + 1):
                for x1, y1, x2, y2, pk in table.get((bx, by), ()):
                    if pk in out:
                        continue
                    d1 = (x2 - x1) * (ya - y1) - (y2 - y1) * (xa - x1)
                    d2 = (x2 - x1) * (yb - y1) - (y2 - y1) * (xb - x1)
                    if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                        continue
                    d3 = (xb - xa) * (y1 - ya) - (yb - ya) * (x1 - xa)
                    d4 = (xb - xa) * (y2 - ya) - (yb - ya) * (x2 - xa)
                    if (d3 > 0 and d4 > 0) or (d3 < 0 and d4 < 0):
                        continue
                    out.add(pk)
        return out

    def crossed(self, xa: float, ya: float, xb: float, yb: float) -> set[int]:
        """Every sector with a line the segment a-b crosses or touches (both sides of each such line)."""
        out: set[int] = set()
        seen = set()
        for bx in range(int((min(xa, xb) - self.x0) // GRID), int((max(xa, xb) - self.x0) // GRID) + 1):
            for by in range(int((min(ya, yb) - self.y0) // GRID), int((max(ya, yb) - self.y0) // GRID) + 1):
                for li in self.lh.get((bx, by), ()):
                    if li in seen:
                        continue
                    seen.add(li)
                    x1, y1, x2, y2 = self.lpos[li]
                    d1 = (x2 - x1) * (ya - y1) - (y2 - y1) * (xa - x1)
                    d2 = (x2 - x1) * (yb - y1) - (y2 - y1) * (xb - x1)
                    if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                        continue
                    d3 = (xb - xa) * (y1 - ya) - (yb - ya) * (x1 - xa)
                    d4 = (xb - xa) * (y2 - ya) - (yb - ya) * (x2 - xa)
                    if (d3 > 0 and d4 > 0) or (d3 < 0 and d4 < 0):
                        continue
                    if d1 == 0 and d2 == 0 and not _seg_box(x1, y1, x2, y2, min(xa, xb), min(ya, yb),
                                                            max(xa, xb), max(ya, yb)):
                        continue                            # on one straight line, apart
                    L = self.m.lines[li]
                    for s in (L['fs'], L['bs']):
                        if s is not None:
                            out.add(s)
        return out

    def avoid_at(self, x: float, y: float) -> str | None:
        for zx, zy, zr, why in self.avoid_zones:
            if (x - zx) ** 2 + (y - zy) ** 2 < zr * zr:
                return why
        return None

    def avoid_on(self, xa: float, ya: float, xb: float, yb: float) -> str | None:
        """avoid_at for a whole segment: the zone the segment a-b enters, if any."""
        for zx, zy, zr, why in self.avoid_zones:
            qx, qy = _nearest_on_seg(xa, ya, xb, yb, zx, zy)
            if (qx - zx) ** 2 + (qy - zy) ** 2 < zr * zr:
                return why
        return None

    # ---- can a player walk from a to b? -> (kind, details) or None
    def _lift_help(self, x: float, y: float, z: float, z0: float, s: int, sol: list, was_on: int, riding: int,
                   low_on: int, movers: set, flags: set) -> bool:
        """walk(): the body does not fit at (x, y, z) with every lift at rest. Does it with a lift where a rider has
        it? Sets self._lift_state = (z, low_on, held) and adds to movers and flags when it does.

        Beside a lift that rests up, on the floor it comes down to: the lift is a wall there until it is called (by
        use on its own edge, or from its switch); with the lift down the body walks on. Off a lift that rests down
        and has carried the body up (the sample before stood on it): onto the floor at its top, or over a gap
        beside it that the smallest body spans."""
        if riding >= 0 or low_on >= 0:
            return False
        for ls in self.lifts_beside(x, y):
            lm = self.mover[ls]
            off = abs(z0 - lm['high']) <= STEP and s != ls     # has just stepped off its top: a drop, the lift is not needed
            if lm['high'] - lm['low'] > STEP and abs(z - lm['low']) <= STEP \
                    and (off or self.use_lines.get(ls) or 'sw' in lm) and self.body_with(x, y, z, ls, lm['low']):
                movers.add(ls)
                flags.add('lift')
                if 'sw' in lm and not off:
                    flags.add('switch')
                self._lift_state = (z, ls, -1)
                return True
        if was_on >= 0 and s != was_on:
            lm = self.mover[was_on]
            up = lm['high']
            if up - lm['low'] > STEP and abs(z0 - lm['low']) <= STEP:
                t2, a2 = self.floor_under(sol, up + STEP)
                if t2 != -INF and abs(t2 - up) <= STEP and a2 - max(up, t2) >= PLAYER_H - 0.01:
                    at = t2
                elif a2 - up >= PLAYER_H - 0.01 and self.rests(x, y, up, was_on, up):
                    at = up
                else:
                    return False
                if self.body_ok(x, y, at):
                    movers.add(was_on)
                    flags.add('lift')
                    if 'sw' in lm:
                        flags.add('switch')
                    self._lift_state = (at, -1, was_on)
                    return True
        return False

    def walk(self, xa: float, ya: float, za: float, xb: float, yb: float, zb: float,
             why: list | None = None) -> tuple[int, dict] | None:
        dist = math.hypot(xb - xa, yb - ya)
        n = max(2, int(math.ceil(dist / SAMPLE)))
        z = za
        rise = drop = 0.0
        flags = set()
        movers = set()
        s0 = self.sector_at(xa, ya)
        # The water the body is in at the last sample: a swimmer rises in the column he is in and then moves on over a
        # bank whose own column has no water (DEATHROW's harbour had no swim link at all and was taken for a pit).
        wat_prev = self.column_at(xa, ya)[2] if s0 >= 0 else []
        # Movers are taken from every sector the segment crosses, not only from the samples: a door slab thinner
        # than the sample step lies between two samples.
        for s in self.crossed(xa, ya, xb, yb):
            mv = self.mover.get(s)
            if mv and mv.get('posts') and not self._across_posts(s, xa, ya, xb, yb):
                continue        # from a cell whose point is on a post's face, away from the row: the samples check it
            if mv:
                movers.add(s)
                flags.add(mv['kind'])
                if mv['kind'] == 'door' and 'sw' in mv:
                    flags.add('switch')
        if self.avoid_zones and self.avoid_on(xa, ya, xb, yb):
            flags.add('avoid')
        if self.poly_shut:
            # a polyobject door: through its shut lines the link needs it open; a link through the place its
            # lines take when open is not relied on
            shut = self.poly_crossed(self.poly_shut, xa, ya, xb, yb)
            if shut:
                movers |= shut
                flags.add('poly')
            # (across the open lines of a door with a turned-back record: that record's link; across both its shut
            # and open lines: never open)
            for pk in self.poly_crossed(self.poly_open, xa, ya, xb, yb):
                if pk in shut or pk not in self.poly_rev:
                    # (a sliding door's leaf moves along its own line: across both places is across the leaf open
                    # too. DEATHROW's harbour door opens 96 of its 216: a bot sent through by its west end stood
                    # against the open leaf, walk test wharb5, 2026-12-11)
                    if pk not in shut or pk in self.poly_rev or self._poly_slides(pk):
                        flags.add('avoid')
                else:
                    movers.add(self.poly_rev[pk])
                    flags.add('poly')
        touch0 = self.door_touch(xa, ya, za)
        riding = -1                 # the lift sector the body is being carried up on
        low_on = -1                 # the lift sector the body is on (or has just left) while that lift is down
        was_on = -1                 # the lift sector the last sample stood on at that lift's low end
        held = -1                   # the lift sector that has carried the body up: beside it the body spans a gap
        falls = 0                   # samples the body has been coming off an edge above the floor it drops to
        for i in range(1, n + 1):
            t = i / n
            x, y = xa + (xb - xa) * t, ya + (yb - ya) * t
            s, sol, wat = self.column_at(x, y)
            if s < 0:
                return None
            mv = self.mover.get(s)
            if mv:
                movers.add(s)
                flags.add(mv['kind'])
                if mv['kind'] == 'door' and 'sw' in mv:
                    flags.add('switch')
            top, above = self.floor_under(sol, z + STEP)
            ok = top != -INF and above - max(z, top) >= PLAYER_H - 0.01
            if self.m.name == 'DEATHROW' and 200 <= x <= 1300 and 2300 <= y <= 3100 \
                    and zb < -300 and z > -260 and wat:
                lower, _ = self.floor_under(sol, zb + STEP)
                blocked_below = any(hi - lo > TOUCH and lo < z - TOUCH and hi > lower + TOUCH
                                    for lo, hi in sol[1:-1])
                if abs(lower - zb) <= STEP and not blocked_below:
                    top = lower
                    ok = True
                    flags.add('swim')
            # At the submarine's pool rim the swimmer can rise to a floor touched by his body even while the
            # harbour bottom is still clear beneath him. The normal walk test above would keep him on that bottom.
            if self.m.name == 'DEATHROW' and 200 <= x <= 1300 and 2300 <= y <= 3100 and zb > z + STEP:
                waters = wat + wat_prev
                if waters:
                    landing, head = self.floor_under(sol, zb + STEP)
                    blocked = any(lo < landing - TOUCH and hi > z + STEP and hi - lo > TOUCH
                                  for lo, hi in sol[1:-1])
                    if z + STEP < landing <= max(wt for _wb, wt in waters) + SWIM_OUT \
                            and head - landing >= PLAYER_H - 0.01 and not blocked \
                            and self.body_ok(x, y, landing):
                        rise = max(rise, landing - z)
                        z = top = landing
                        ok = True
                        flags.add('swim')
            if s == riding:
                top, ok = z, True                      # still on the lift, which stands at its top
            else:
                riding = -1
            if low_on >= 0:
                lo = self.mover[low_on]
                if s == low_on:
                    top, ok = lo['low'], True          # still on the lift, which is down
                elif not ok and abs(z - lo['low']) <= STEP:
                    # off the lift onto a floor at its top: the lift has carried the body up first
                    t2, a2 = self.floor_under(sol, lo['high'] + STEP)
                    if t2 != -INF and abs(t2 - lo['high']) <= STEP and a2 - max(lo['high'], t2) >= PLAYER_H - 0.01:
                        z, top, above, ok, low_on = lo['high'], t2, a2, True, -1
            if held >= 0:
                if ok and top < z - STEP and self.rests(x, y, z, held, self.mover[held]['high']):
                    top = z                            # still over the gap beside the lift, resting on its far side
                else:
                    held = -1
            rose = -1                                  # the lift sector the body has gone up with at this sample
            z0 = z
            if not ok:
                # not by walking: swimming up, a lift, or a jump?
                alt = None
                cand = [(sol[k][1], sol[k + 1][0]) for k in range(len(sol) - 1)
                        if sol[k + 1][0] - sol[k][1] >= PLAYER_H and sol[k][1] > z]
                for wb, wt in wat + wat_prev:
                    if wb - STEP <= z < wt:
                        c = [c for c in cand if c[0] <= wt + SWIM_OUT]
                        if c:
                            alt = (c[0][0], 'swim')
                            break
                if alt is None:
                    for ls in (s, s0):
                        lm = self.mover.get(ls)
                        if lm and lm['kind'] == 'lift' and lm['low'] <= z + STEP:
                            c = [c for c in cand if c[0] <= lm['high'] + STEP]
                            if c:
                                alt = (c[0][0], 'lift')
                                if ls == s:
                                    rose = s
                                if 'sw' in lm:              # the rise needs the lift called from its switch
                                    movers.add(ls)
                                    flags.add('switch')
                                break
                if alt is None:
                    c = [c for c in cand if c[0] <= z + self.jump and c[1] - c[0] >= PLAYER_H]
                    if c:
                        alt = (c[0][0], 'jump')
                if alt is None:
                    if why is not None:
                        why.append(('rise', x, y, z, s, sol))
                    return None
                flags.add(alt[1])
                top = alt[0]
            if top < z - 0.5:
                drop = max(drop, z - top)
            elif top > z + 0.5:
                rise = max(rise, top - z)
            z = top
            if low_on >= 0:
                fits = self.body_with(x, y, z, low_on, self.mover[low_on]['low'])
            else:
                fits = self.body_ok(x, y, z)
            if not fits:
                # On a lift that is called from a switch, down: the floor it goes up to is a wall beside the body.
                # The body is carried up where it stands and walks on from the lift's top.
                lm = self.mover.get(s)
                swim_to = None
                if riding < 0 and low_on < 0:
                    # In water beside a bank whose edge his box reaches over, a swimmer rises and stands on the bank
                    # (the body test fails at the bottom: the box is over the bank's higher floor).
                    for wb, wt in wat + wat_prev:
                        if wb - STEP <= min(z, z0) < wt:
                            ups = sorted({zb, z0} | {t for _b, t in sol if t > z})
                            swim_to = next((u for u in ups if z <= u <= wt + SWIM_OUT and self.body_ok(x, y, u)), None)
                            if swim_to is not None:
                                break
                if swim_to is not None:
                    if swim_to > z + 0.5:
                        rise = max(rise, swim_to - z)
                        flags.add('swim')
                    z = swim_to
                elif riding < 0 and low_on < 0 and z0 - z > STEP and falls < 2 and self.body_ok(x, y, z0):
                    # Stepped off a floor above (a ledge, or onto a lift that is down): at the low floor the body
                    # would still be inside the edge it left. It comes down once it is clear of that edge, within
                    # the next two samples.
                    z = z0
                    falls += 1
                elif lm and lm['kind'] == 'lift' and 'sw' in lm and riding < 0 and low_on < 0 \
                        and abs(z - lm['low']) <= STEP and self.body_ok(x, y, lm['high']):
                    z = lm['high']
                    riding = s
                    movers.add(s)
                    flags.add('switch')
                elif s == low_on and self.body_ok(x, y, lm['high']):
                    # on the lift while it is down, against the wall its top end is behind: carried up, then on
                    z = lm['high']
                    riding, low_on = s, -1
                elif lm and lm['kind'] == 'lift' and riding < 0 and low_on < 0 and abs(z - lm['high']) <= STEP \
                        and lm['high'] - lm['low'] > STEP and (rose == s or lm.get('down')) \
                        and self.body_with(x, y, lm['low'], s, lm['low']):
                    # At the lift's top the body does not fit here (the room beside it is shut in above: a wall at
                    # that height), with the lift down it does: the body walks on the lift while it is down. It
                    # has just stepped on from below (rose), or it stands on a lift that comes down under whoever
                    # walks onto it.
                    z = lm['low']
                    low_on = s
                    movers.add(s)
                    flags.add('lift')
                elif self._lift_help(x, y, z, z0, s, sol, was_on, riding, low_on, movers, flags):
                    z, low_on, held = self._lift_state
                elif riding < 0 and low_on < 0 and z + STEP < zb <= z + self.jump and self.body_ok(x, y, zb):
                    # Against a ledge the link ends on, a jump high: the box reaches over the ledge's edge before
                    # the middle does, so the rise is taken here, not at the middle's floor (HNSQUAD's blocks 32
                    # high had no jump link, the body test failed one sample short of the edge).
                    rise = max(rise, zb - z)
                    z = zb
                    flags.add('jump')
                else:
                    if why is not None:
                        why.append(('body', x, y, z, s, sol))
                    return None
            lm = self.mover.get(s)
            was_on = s if lm and lm['kind'] == 'lift' and abs(z - lm['low']) <= STEP else -1
            for ts in self.door_touch(x, y, z):        # the body reaches into a doorway: the door must be open
                if i < n and ts in touch0 and not self._across_posts(ts, xa, ya, xb, yb):
                    continue                           # on its way out of a doorway it stood in: nothing to open
                # (a way across a row of posts is the exception: a body stands in their doorway cell with the posts
                # shut, against them, and the way on between two of them needs them opened from there)
                mv = self.mover[ts]
                movers.add(ts)
                flags.add(mv['kind'])
                if mv['kind'] == 'door' and 'sw' in mv:
                    flags.add('switch')
            # inside water the body may float up: what a swimmer can reach is checked above
            for wb, wt in wat:
                if wb - STEP <= z < wt:
                    flags.add('water')
            wat_prev = wat
        if low_on >= 0 and s == low_on and abs(zb - self.mover[low_on]['high']) <= 2.0 and self.body_ok(xb, yb, zb):
            z = zb                                     # ends on the lift: carried up to its top where it stands
        if abs(z - zb) > 2.0:
            if why is not None:
                why.append(('end', xb, yb, z, zb))
            return None
        # Through a door used by hand and across the place a turned-back polyobject door takes (DEATHROW's door 403,
        # op 41, into the ring room, and the ring's turned-back record): a record names one door, and the ring's
        # read open while door 403 stood shut, so no bot pressed use there (52 % of the map's stuck time, coverage
        # agent's third pass, 2026-12-11). The link stays the polyobject door's (its record), and the record carries
        # the hand door (nav-build X_HAND): once it reads open the bot uses the hand door. Dropping the ring's record
        # instead left a bot pushing at the turned-back ring for 60 s (wd403). Counted for the build log.
        hand = [s for s in movers if s >= 0 and self.mover[s]['kind'] == 'door' and 'sw' not in self.mover[s]]
        if hand and 'poly' in flags:
            revs = set(self.poly_rev.values())
            if all(s >= 0 or s in revs for s in movers):
                self.hand_rev.add((round(xa), round(ya), round(xb), round(yb)))
            else:
                self.hand_poly.add((round(xa), round(ya), round(xb), round(yb)))
        if 'avoid' in flags or any(self.mover[s]['kind'] == 'avoid' for s in movers):
            kind = K_AVOID
        elif 'switch' in flags:
            kind = K_SWITCH
        elif 'poly' in flags:
            kind = K_POLY
        elif 'lift' in flags:
            kind = K_LIFT
        elif 'door' in flags:
            kind = K_DOOR
        elif 'gate' in flags:
            kind = K_GATE
        elif 'swim' in flags:
            kind = K_SWIM
        elif 'jump' in flags:
            kind = K_JUMP
        elif drop > STEP:
            kind = K_DROP
        elif rise > 2.0:
            kind = K_STEP
        else:
            kind = K_WALK
        return kind, dict(rise=rise, drop=drop, movers=movers, water='water' in flags)
