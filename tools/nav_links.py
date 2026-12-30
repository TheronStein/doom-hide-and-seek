# tools/nav_links.py
# System: chaoscore-hns
# Bot navigation, special links: reads what works a map's doors, lifts and polyobjects (line specials, the Duke converter's generated script, zone tables) and where a player stands to use a line (used by tools/nav_map.py and tools/nav-build.py).
"""Special links of the bots' navigation data: what a walk between two cells needs besides walking.

- DukeScript: the converter's generated script of a Duke map (build/stage/duke-acs/<lump>.acs, written by
  tools/duke_effects.py): which operator (DK_S_OPERATE case) moves which planes and polyobjects, which channels and
  switches run it, whether it shuts again by itself.
- use_spot(): the point a player stands on to press use on a line (the engine's use trace, p_map.cpp:5271-5364,
  5436-5445: 64 units from the body's centre along its view, stopped by a shut line, eaten by the first use line).

Reference: docs/bots-nav.md.
"""
from __future__ import annotations

import collections
import math
import re

USE_RANGE = 64.0         # APlayerPawn UseRange default (p_map.cpp:5445 reads player->mo->UseRange)
USE_STAND = 34.0         # a bot stands this far from the line it uses (a body of radius 24 gets no nearer than 24)
USE_WALK = 48.0          # and walks at most this far from its cell's point to stand there
USE_MIN_ANGLE = 30.0     # degrees: a use meets its line at least this steeply (_use_sure)
USE_SLACK = 14.0         # a bot presses within this of its stand point (the walker's NL_STAND, and a slide)
CROSS_SIDE = 2           # a switch source's side when it is a line walked over, not used (nav_map._switch_of)
CROSS_OFFS = (28.0, 20.0, 14.0, 10.0)   # cross_spots: how far before and beyond such a line the walk over it runs
TIC_UNITS = 35.0 / 30.0  # DK_TICS: Duke ticks (30 a second) -> Doom tics (maps/duke/dukefx.acs:46)


def _args(s: str) -> list[int]:
    return [int(v) for v in re.findall(r'-?\d+', s)]


class DukeScript:
    """The generated script of a converted Duke map, read back.

    ops[op]: lotag, comment, open / shut (the plane and polyobject moves of each state: ('f' | 'c', tag, z, ref) and
             ('poly', fn, po, speed, a, b)), hold (tics an opened door waits before it shuts again by itself, None
             when it stays), locked (use by hand refused at the map start), open0 (saved open)
    by_hand[op]: [(line, side the player stands on: 0 front, 1 back, None either)]  lines whose use runs the op by hand
    by_switch[op]: [(line, side, presses)]  switch lines whose channel runs it (presses: uses needed, 1 or 2; up to 4 for a MULTISWITCH)
    by_unlock[op]: [(line, side)]  switch lines whose channel toggles the lock of a door locked at the map start
    breaks[group]: [(plane 'f' / 'c', tag, z, ref point or None)]  the planes DK_S_BREAK moves once when an explosive
    of that group dies (Duke's charges and SEENINE: DEATHROW's walls 59 / 60 and 234-236)
    """

    def __init__(self, path: str, lines: list[dict]) -> None:
        text = open(path, encoding='latin1').read()
        self.ops: dict[int, dict] = {}
        self.by_hand: dict[int, list] = collections.defaultdict(list)
        self.by_switch: dict[int, list] = collections.defaultdict(list)
        self.by_unlock: dict[int, list] = collections.defaultdict(list)
        self.notes: list[str] = []
        self.once: set[int] = set()        # one-shot switches (DK_S_SWITCH index)
        self.ok = 'script DK_S_OPERATE' in text
        if not self.ok:
            return
        self._ops(self._script(text, 'DK_S_OPERATE'))
        self.breaks: dict[int, list] = {}
        for g, code in re.findall(r'\n    case (\d+):[^\n]*((?:\n(?!    case )[^\n]*)*)', self._script(text, 'DK_S_BREAK')):
            moves = [mv for mv in self._moves(code) if mv[0] != 'poly']
            if moves:
                self.breaks[int(g)] = moves
        init = self._script(text, 'DK_S_INIT')
        for op in re.findall(r'dk_lock\[(\d+)\] = 1;', init):
            if int(op) in self.ops:
                self.ops[int(op)]['locked'] = True
        for op in re.findall(r'dk_open\[(\d+)\] = 1;', init):
            if int(op) in self.ops:
                self.ops[int(op)]['open0'] = True
        chan = self._channels(self._script(text, 'DK_S_CHANNEL'), self._masters(self._script(text, 'DK_S_MASTER')))
        sw = self._switches(self._script(text, 'DK_S_SWITCH'))
        for L in lines:
            if L['special'] != 226:
                continue
            a = L['args']
            if a[0] == 801 and (L['puse'] or L['puseback']):          # DK_S_USE (front op + 1, back op + 1, level)
                # LineSide() == LINE_BACK runs the front op, else the back op (maps/duke/dukefx.acs:195-204)
                if a[3] and L['puse']:
                    self.by_hand[a[3] - 1].append((L['id'], 0))
                if a[2] and L['puseback']:
                    self.by_hand[a[2] - 1].append((L['id'], 1))
            elif a[0] == 810 and L['puse'] and a[2]:                   # DK_S_SECUSE (op + 1, level)
                self.by_hand[a[2] - 1].append((L['id'], 0))
                if L['puseback']:
                    self.by_hand[a[2] - 1].append((L['id'], 1))
            elif a[0] == 812 and a[3] and L['puseback']:               # DK_S_PADUSE (tid, op + 1, no stop): from the pad
                self.by_hand[a[3] - 1].append((L['id'], 1))
            elif a[0] == 802 and (L['puse'] or L['puseback']):         # DK_S_SWITCH (switch, level)
                side = None if L['puse'] and L['puseback'] else (0 if L['puse'] else 1)
                for ch, presses in sw.get(a[2], []):
                    # (DEATHROW's harbour door, op 12, is locked at the start: the SLOTDOOR beside it, channel 68, unlocks it)
                    for op, d in self.ops.items():
                        if d['locked'] and d.get('unlock') == ch and presses == 1:
                            self.by_unlock[op].append((L['id'], side))
                    for op in chan.get(ch, []):
                        if a[2] in self.once and (op not in self.ops or self.ops[op]['hold'] is not None):
                            continue                # a one-shot switch opens a door that shuts again: once only
                        self.by_switch[op].append((L['id'], side, presses))
        for op in self.ops:
            for key in (self.by_hand, self.by_switch, self.by_unlock):
                seen, out = set(), []
                for e in key.get(op, []):
                    if e not in seen:
                        seen.add(e)
                        out.append(e)
                if out:
                    key[op] = out

    @staticmethod
    def _script(text: str, name: str) -> str:
        if f'script {name}' not in text:
            return ''
        return text.split(f'script {name}', 1)[1].split('\nscript ', 1)[0]

    @staticmethod
    def _moves(code: str) -> list[tuple]:
        out: list[tuple] = []
        for tag, z, neg in re.findall(r'Floor_MoveToValue\((\d+), \d+, (-?\d+), (\d)\)', code):
            out.append(('f', int(tag), -int(z) if neg == '1' else int(z), None))
        for tag, z, neg in re.findall(r'Ceiling_MoveToValue\((\d+), \d+, (-?\d+), (\d)\)', code):
            out.append(('c', int(tag), -int(z) if neg == '1' else int(z), None))
        for which, tag, z, x, y in re.findall(r'DK_PLANE_TO\((\d), (\d+), \d+, (-?\d+), (-?\d+), (-?\d+)\)', code):
            out.append(('c' if which == '1' else 'f', int(tag), int(z), (int(x), int(y))))
        for fn, a in re.findall(r'(Polyobj_\w+)\(([^)]*)\)', code):
            v = _args(a)
            out.append(('poly', fn, v[0], v[1], v[2], v[3] if len(v) > 3 else 0))
        return out

    def _ops(self, body: str) -> None:
        parts = re.split(r'\n    case (\d+):  // ([^\n]*)', body)
        for i in range(1, len(parts), 3):
            op, comment, code = int(parts[i]), parts[i + 1].strip(), parts[i + 2]
            lot = re.search(r'lotag (\d+)', comment)
            d = dict(lotag=int(lot.group(1)) if lot else -1, comment=comment, open=[], shut=[], hold=None,
                     locked=False, open0=False, other='DK_S_LIFT' in code or 'DK_S_ORBIT' in code,
                     orbit='DK_S_ORBIT' in code and 'DK_S_LIFT' not in code)
            for line in code.split('\n'):
                m = re.match(r'\s*if \(dk_open\[\d+\]\) \{(.*)\} else \{(.*)\}\s*$', line)
                if m:
                    d['shut'], d['open'] = self._moves(m.group(1)), self._moves(m.group(2))
                    continue
                m = re.search(r'DK_S_AUTOCLOSE, \d+, \d+, (\d+), \d+\)', line)      # SE10: shuts again after its delay
                if m:
                    d['hold'] = int(int(m.group(1)) * TIC_UNITS)
                m = re.search(r'if \(dk_open\[\d+\]\) \{ Delay\(DK_TICS\((\d+)\)\);.*DK_S_CHANNEL', line)
                if m:
                    d['hold'] = int(int(m.group(1)) * TIC_UNITS)
            self.ops[op] = d

    @staticmethod
    def _masters(body: str) -> dict[int, list[int]]:
        """MASTERSWITCH index -> ops it runs (after its delay)."""
        out: dict[int, list[int]] = {}
        parts = re.split(r'\n    case (\d+):', body)
        for i in range(1, len(parts), 2):
            out[int(parts[i])] = [int(v) for v in re.findall(r'DK_S_OPERATE, 0, (\d+), 0\)', parts[i + 1])]
        return out

    def _channels(self, body: str, masters: dict[int, list[int]]) -> dict[int, list[int]]:
        """Channel -> ops it runs. A channel that also unlocks or locks its doors is left as it is."""
        out: dict[int, list[int]] = {}
        parts = re.split(r'\n    case (\d+):', body)
        for i in range(1, len(parts), 2):
            ch, code = int(parts[i]), parts[i + 1]
            ops = [int(v) for v in re.findall(r'DK_S_OPERATE, 0, (\d+), 0\)', code)]
            for ms in re.findall(r'DK_S_MASTER, 0, (\d+)\)', code):
                ops += masters.get(int(ms), [])
            for op in re.findall(r'dk_lock\[(\d+)\] = !dk_lock', code):
                if int(op) in self.ops:
                    self.ops[int(op)]['unlock'] = ch
            if ops:
                out[ch] = ops
        return out

    def _switches(self, body: str) -> dict[int, list[tuple[int, int]]]:
        """Switch index -> [(channel, presses)]: switches that fire their channel on every use (1), on every second
        use (2: `if (dk_sw[n] == 0)`), or one of four channels in turn (4: MULTISWITCH), or once a round (a one-shot
        switch, in self.once). Combination switches are left out."""
        out: dict[int, list[tuple[int, int]]] = {}
        parts = re.split(r'\n    case (\d+):  // ([^\n]*)', body)
        skipped = 0
        for i in range(1, len(parts), 3):
            sw, code = int(parts[i]), parts[i + 2]
            once = re.search(r'if \(dk_sw\[\d+\](?: \|\| dk_sw\[\d+\])*\) terminate;', code)
            if '&&' in code or ('terminate' in code and not once):            # combination, other guards
                skipped += 1
                continue
            if once:
                # A one-shot switch (an ACCESSSWITCH: no card in HNS) works once a round, then refuses: kept for doors
                # that stay open (by_switch below), whose way then stays open for good. DEATHROW's sprites 602 / 605
                # open the two doors (ops 16, 17) to the hologram room's side halls; left out, the halls, their ramps
                # and the room were in no bot's data (2026-12-10).
                self.once.add(sw)
            multi = re.search(r'DK_S_CHANNEL, 0, (\d+) \+ \(\d+ \+ dk_sw\[\d+\] \+ 3\) % 4', code)
            if multi:
                # MULTISWITCH: each use fires the next of its four channels (lotag + state, duke_effects.py
                # acs_switches). A door on any of them reads open within four uses: the walker presses again while
                # it reads shut (navwalk.acs nl_via, NL_REPRESS, NL_TRIES). DEATHROW's cell 24 (2026-12-09).
                out[sw] = [(int(multi.group(1)) + k, 4) for k in range(4)]
                continue
            got = []
            for line in code.split('\n'):
                m = re.search(r'(if \(dk_sw\[\d+\] == \d+\) )?ACS_ExecuteAlways\(DK_S_CHANNEL, 0, (\d+), 1\)', line)
                if m:
                    got.append((int(m.group(2)), 2 if m.group(1) else 1))
            if got:
                out[sw] = got
        if skipped:
            self.notes.append(f'Duke switches left out (combination switches): {skipped}')
        if self.once:
            self.notes.append(f'Duke one-shot switches kept for doors that stay open: {len(self.once)}')
        return out


# ---------------------------------------------------------------- where a player stands to use a line

def _cross(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float) -> bool:
    """Do the segments a-b and c-d cross (strictly)?"""
    d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def line_side(x1: float, y1: float, x2: float, y2: float, px: float, py: float) -> int:
    """0 on the front (right of v1 -> v2), 1 on the back (the engine's P_PointOnLineSide)."""
    return 0 if (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1) >= 0 else 1


def _at_door(geo, x: float, y: float, z: float) -> bool:
    """Would a body standing at (x, y, z) reach into a door or gate sector? (No place to stand: shut, it is a wall.)"""
    return bool(geo.door_touch(x, y, z))


def _use_clear(geo, li: int, skip: set | None, sx: float, sy: float, ax: float, ay: float) -> bool:
    """Does a use pressed at (sx, sy), facing (ax, ay) on line li, reach that line? Every other line the trace
    meets first must let it by (p_map.cpp:5271-5364)."""
    m = geo.m
    sd = math.hypot(ax - sx, ay - sy)
    if sd < 1.0:
        return True
    ex, ey = sx + (ax - sx) * (sd - 0.5) / sd, sy + (ay - sy) * (sd - 0.5) / sd
    seen = set()
    for bx in range(int((min(sx, ex) - geo.x0) // 64), int((max(sx, ex) - geo.x0) // 64) + 1):
        for by in range(int((min(sy, ey) - geo.y0) // 64), int((max(sy, ey) - geo.y0) // 64) + 1):
            for oi in geo.lh.get((bx, by), ()):
                if oi == li or oi in seen or (skip and oi in skip):
                    continue
                seen.add(oi)
                ox1, oy1, ox2, oy2 = geo.lpos[oi]
                if not _cross(sx, sy, ex, ey, ox1, oy1, ox2, oy2):
                    continue
                O = m.lines[oi]
                if O['fs'] is None or O['bs'] is None or O['blockuse']:
                    return False
                if O['special'] and (O['puse'] or O['puseback']):
                    return False                            # it would take the use, or stop it
                # a shut opening stops the use (p_map.cpp:5304-5340): the sectors as the map saves them
                S = m.sectors
                if min(S[O['fs']]['ceil'], S[O['bs']]['ceil']) - max(S[O['fs']]['floor'], S[O['bs']]['floor']) <= 0:
                    return False
    return True


def _use_sure(geo, li: int, skip: set | None, sx: float, sy: float, ax: float, ay: float,
              seg: tuple | None = None) -> bool:
    """_use_clear from the point and from USE_SLACK round it: a bot stops near its stand point, not on it. The use
    must meet the line at USE_MIN_ANGLE or more: from beside a short switch line, along it, most uses went past it
    (DEATHROW's multi-switch: 9 presses for a door that opens at the third, 2026-12-09)."""
    sd = math.hypot(ax - sx, ay - sy)
    if sd > USE_RANGE - USE_SLACK - 2.0:
        return False
    if seg is not None and sd >= 1.0:
        lx, ly = seg[2] - seg[0], seg[3] - seg[1]
        ll = math.hypot(lx, ly)
        if ll > 0 and abs(((ax - sx) * ly - (ay - sy) * lx) / (sd * ll)) < math.sin(math.radians(USE_MIN_ANGLE)):
            return False
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7), (-0.7, -0.7)):
        if not _use_clear(geo, li, skip, sx + dx * USE_SLACK, sy + dy * USE_SLACK, ax, ay):
            return False
    return True


def use_spots(geo, cols: dict, li: int, side: int | None, seg: tuple | None = None, skip: set | None = None) -> list[tuple]:
    """Where a player can press use on line `li` from, standing on `side` (0 front, 1 back, None either):
    [(distance from the cell's point, cell, stand x, stand y, aim x, aim y, tight)], nearest first; tight: the
    cell reaches into a doorway, so only a bot already in it stands there.

    The stand point is the cell's own point, or a point up to USE_WALK from it where a body fits, and the aim
    point one of a few points of the line, such that the use reaches the line from the stand point and from
    anywhere USE_SLACK round it (_use_sure). seg: where the line stands in the game when that is not where the
    map draws it (a polyobject's line); skip: lines the trace ignores (that polyobject's)."""
    m = geo.m
    L = m.lines[li]
    x1, y1, x2, y2 = seg or m.lpos(L)
    ln = math.hypot(x2 - x1, y2 - y1)
    if ln < 1.0:
        return []
    out = []
    reach = USE_STAND + USE_WALK
    gx0, gy0 = int((min(x1, x2) - reach - geo.x0) // 64), int((min(y1, y2) - reach - geo.y0) // 64)
    gx1, gy1 = int((max(x1, x2) + reach - geo.x0) // 64), int((max(y1, y2) + reach - geo.y0) // 64)
    inset = min(6.0, ln / 2 - 0.5)
    steps = [(dx, dy) for dx in range(-48, 49, 8) for dy in range(-48, 49, 8) if dx * dx + dy * dy <= USE_WALK ** 2]
    steps.sort(key=lambda e: e[0] * e[0] + e[1] * e[1])
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            for c in cols.get((gx, gy), ()):
                if geo.mover.get(c.s, {}).get('kind') in ('door', 'gate', 'avoid'):
                    continue                                # not a place to stand: shut, or never entered
                t = ((c.x - x1) * (x2 - x1) + (c.y - y1) * (y2 - y1)) / (ln * ln)
                t = max(inset / ln, min(1.0 - inset / ln, t))
                ax, ay = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
                d = math.hypot(ax - c.x, ay - c.y)
                if d > reach or d < 1.0:
                    continue
                if side is not None and line_side(x1, y1, x2, y2, c.x, c.y) != side:
                    continue
                if _at_door(geo, c.x, c.y, c.z):
                    # The cell's own point reaches into the doorway: with the door shut a body stands in this
                    # column off that point, against the door. Good only for a bot that is in this cell already.
                    sx, sy = c.x, c.y
                    if d > USE_STAND:
                        f = (d - USE_STAND) / d
                        sx, sy = c.x + (ax - c.x) * f, c.y + (ay - c.y) * f
                    if _use_clear(geo, li, skip, sx, sy, ax, ay):
                        out.append((d, c, sx, sy, ax, ay, True))
                    continue
                aims = [(ax, ay)]
                for q in (0.5, 0.25, 0.75):
                    if ln * min(q, 1 - q) >= inset:
                        aims.append((x1 + (x2 - x1) * q, y1 + (y2 - y1) * q))
                found = None
                for dx, dy in steps:
                    sx, sy = c.x + dx, c.y + dy
                    if side is not None and line_side(x1, y1, x2, y2, sx, sy) != side:
                        continue
                    if dx or dy:
                        ok = True
                        for qx, qy in ((c.x + dx / 2, c.y + dy / 2), (sx, sy)):
                            _, sol, _ = geo.column_at(qx, qy)
                            top, _ = geo.floor_under(sol, c.z + 24.0)
                            if abs(top - c.z) > 8.0 or not geo.body_ok(qx, qy, top):
                                ok = False
                                break
                        if not ok or _at_door(geo, sx, sy, c.z):
                            continue
                    for bx, by in sorted(aims, key=lambda a: math.hypot(a[0] - sx, a[1] - sy)):
                        if _use_sure(geo, li, skip, sx, sy, bx, by, (x1, y1, x2, y2)):
                            found = (math.hypot(dx, dy) + math.hypot(bx - sx, by - sy), c, sx, sy, bx, by, False)
                            break
                    if found:
                        break
                if found:
                    out.append(found)
    out.sort(key=lambda e: (e[6], e[0], e[1].z))
    return out


def cross_spots(geo, cols: dict, li: int) -> list[tuple]:
    """Where a player walks over line `li` from, to work its special (a lift called by a line on the floor, TARNHILL's
    sunken pools): [(distance from the cell's point, cell, stand x, stand y, aim x, aim y, False)], nearest first, in
    the format of use_spots. The stand point lies before the line on the cell's side, square to it, and the aim
    point beyond it, each at the first of CROSS_OFFS where the body fits (line 339 lies 34 before the lift's face:
    a body of radius 24 stands at most 10 beyond it); the walker steps from one to the other (navwalk.acs,
    NL_F_CROSS). The body must fit all along that walk with no step higher than STEP. A crossing line works from
    either side (P_CrossSpecialLine is called for every line a move crosses, p_map.cpp:2188)."""
    import nav_map as nm
    m = geo.m
    x1, y1, x2, y2 = m.lpos(m.lines[li])
    ln = math.hypot(x2 - x1, y2 - y1)
    if ln < 1.0:
        return []
    nx, ny = (y2 - y1) / ln, -(x2 - x1) / ln               # the front's normal (line_side 0)
    inset = min(nm.PLAYER_R, ln / 2 - 0.5)
    reach = CROSS_OFFS[0] + USE_WALK
    gx0, gy0 = int((min(x1, x2) - reach - geo.x0) // 64), int((min(y1, y2) - reach - geo.y0) // 64)
    gx1, gy1 = int((max(x1, x2) + reach - geo.x0) // 64), int((max(y1, y2) + reach - geo.y0) // 64)

    def floor_at(x: float, y: float, z: float) -> float | None:
        _, sol, _ = geo.column_at(x, y)
        top, _ = geo.floor_under(sol, z + nm.STEP)
        return top if geo.body_ok(x, y, top) else None

    def walk(ax: float, ay: float, bx: float, by: float, z: float, n: int) -> float | None:
        """The floor height at b after walking from a (floor z) in n steps, or None when the body does not get there."""
        for k in range(1, n + 1):
            f = floor_at(ax + (bx - ax) * k / n, ay + (by - ay) * k / n, z)
            if f is None or abs(f - z) > nm.STEP:
                return None
            z = f
        return z

    def spot(c) -> tuple | None:
        t = ((c.x - x1) * (x2 - x1) + (c.y - y1) * (y2 - y1)) / (ln * ln)
        t = max(inset / ln, min(1.0 - inset / ln, t))
        px, py = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        sgn = 1.0 if line_side(x1, y1, x2, y2, c.x, c.y) == 0 else -1.0
        for so in CROSS_OFFS:
            sx, sy = px + nx * sgn * so, py + ny * sgn * so
            d = math.hypot(sx - c.x, sy - c.y)
            if d > USE_WALK:
                continue
            z = walk(c.x, c.y, sx, sy, c.z, 4)
            if z is None:
                continue
            for ao in CROSS_OFFS:
                ax, ay = px - nx * sgn * ao, py - ny * sgn * ao
                if walk(sx, sy, ax, ay, z, 6) is not None:
                    return (d + so + ao, c, sx, sy, ax, ay, False)
        return None

    out = []
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            for c in cols.get((gx, gy), ()):
                if geo.mover.get(c.s, {}).get('kind') in ('door', 'gate', 'avoid'):
                    continue
                found = spot(c)
                if found is None:
                    # Line 339 lies on a strip 34 wide, diagonal, at the lift's foot: the Berserker's box (24, as wide
                    # as the strip along its diagonal) never puts its centre over it while the lift is up; every
                    # other class (radius 16) does. The walk is taken for the radius-16 body then; the Berserker
                    # gives it up at the walker's NL_AT_MAX.
                    with geo.crouch(nm.SMALL_R, nm.STAND_H):
                        found = spot(c)
                if found:
                    out.append(found)
    out.sort(key=lambda e: (e[0], e[1].z))
    return out
