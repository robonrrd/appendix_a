"""
Appendix A random dungeon generator

A "walker" is generated to follow each passage leading out of a room, including
the starter room.  Every walker repeatedly rolls on TABLE I.  Doors, side passages,
chambers etc. either extend the walker or spawn more walkers, which are queued
and followed breadth-first until the level has the planned number of rooms.

Everything is measured in feet.  One map square is 10'.  The geometry is kept
as polygons; a 0.5' occupancy grid is used to decide whether something "fits"
(rule: "if a room won't fit, roll again / a smaller one must serve").

Where the rules are silent or ambiguous, the choice made is announced
in the transcript as "[my call]" so that you can overrule it if you want
"""

import collections
import math
import random
from dataclasses import dataclass, field

import numpy as np

from tables import *  # noqa: F401,F403

CS = 0.5  # occupancy grid resolution (feet)
# Sample points are nudged by a tiny offset so that no sample ever lies exactly on a polygon edge
# (45-degree edges pass exactly through grid-cell centres, which made flush neighbours look overlapping).
JX, JY = 0.0137, 0.0071
SECRET_DOOR_D20 = 1  # [my call] a wall section hides a secret door on 1 in 20 (the scan gives no odds)

# --------------------------------------------------------------------------- geometry


def unit(h):
    h = h % 360
    exact = {0: (1.0, 0.0), 90: (0.0, 1.0), 180: (-1.0, 0.0), 270: (0.0, -1.0)}
    if h in exact:
        return exact[h]
    r = math.radians(h)
    return (math.cos(r), math.sin(r))


def add(p, q):
    return (p[0] + q[0], p[1] + q[1])


def mul(p, k):
    return (p[0] * k, p[1] * k)


def dot(p, q):
    return p[0] * q[0] + p[1] * q[1]


def rect(p, h, length, width, back=0.0):
    """Rectangle starting at p (centre of the near edge), heading h."""
    u, n = unit(h), unit(h + 90)
    a = add(p, mul(u, -back))
    b = add(p, mul(u, length))
    hw = width / 2.0
    return [
        add(a, mul(n, hw)),
        add(b, mul(n, hw)),
        add(b, mul(n, -hw)),
        add(a, mul(n, -hw)),
    ]


def clip_halfplane(poly, p0, h):
    """Keep the part of a polygon on the far side of the line through p0 perpendicular to heading h
    (Sutherland-Hodgman against one half-plane).  Used so a passage leaving a wall starts flush with it.
    """
    n = unit(h)

    def d(p):
        return (p[0] - p0[0]) * n[0] + (p[1] - p0[1]) * n[1]

    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        da, db = d(a), d(b)
        if da >= -1e-9:
            out.append(a)
        if (da >= -1e-9) != (db >= -1e-9):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def square_at(p, h, s):
    return rect(add(p, mul(unit(h), -s / 2.0)), h, s, s)


def pip(X, Y, poly):
    """Vectorised point-in-polygon (even-odd)."""
    inside = np.zeros(X.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if yi != yj:
            cond = (yi > Y) != (yj > Y)
            xint = (xj - xi) * (Y - yi) / (yj - yi) + xi
            inside ^= cond & (X < xint)
        j = i
    return inside


def pip1(x, y, poly):
    return bool(pip(np.array([x]), np.array([y]), poly)[0])


def poly_area(poly):
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def compass(h):
    names = [
        "east",
        "northeast",
        "north",
        "northwest",
        "west",
        "southwest",
        "south",
        "southeast",
    ]
    h = h % 360
    if abs(h / 45 - round(h / 45)) < 1e-6:
        return names[int(round(h / 45)) % 8]
    return f"{h:.0f} degrees"


def aligned(h):
    """True if heading h is (numerically) a multiple of 90 degrees."""
    m = h % 90
    return min(m, 90 - m) < 1e-6


def snap_h(h):
    """Tidy a computed heading: snap to a multiple of 45 degrees if it is one, else round off float noise."""
    h = h % 360
    k = round(h / 45) * 45
    return (k % 360) if abs(h - k) < 1e-6 else round(h, 6)


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def r10(x):
    return max(10, int(round(x / 10.0)) * 10)


# --------------------------------------------------------------------------- data


@dataclass
class Area:
    id: int
    kind: str  # passage | room | chamber | cave | stairs
    polys: list = field(default_factory=list)
    segments: list = field(default_factory=list)  # passages: dict(p0,p1,width,style)
    label: int = None
    notes: list = field(default_factory=list)
    name: str = ""
    allowed: set = field(
        default_factory=set
    )  # areas this one may legitimately overlap (set by spawn)


@dataclass
class Door:
    pos: tuple
    heading: float
    kind: str = "door"  # door | secret | oneway | illusion


@dataclass
class Marker:
    pos: tuple
    glyph: str
    text: str
    num: int = 0


@dataclass
class Walker:
    pos: tuple
    h: float
    w: float
    area: Area
    allowed: set
    name: str = ""
    advance: float = 30.0
    style: str = None
    hazard: tuple = None
    travel: float = 0.0
    total: float = 0.0  # distance walked since the walker was created (never reset)
    curve: float = 0.0
    clip: tuple = (
        None  # (point, heading): never draw behind the wall plane through point
    )
    reach: float = (
        15.0  # how far from its start a walker may overlap the area it branched from
    )
    after_door: bool = False
    done: bool = False
    peer: object = None


@dataclass
class Shape:
    name: str
    polys: list  # local coords: u forward from near wall, v to the left
    sqft: float
    notes: list = field(default_factory=list)
    features: list = field(default_factory=list)  # (kind, u, v, r)
    kind_override: str = None

    def __post_init__(self):
        pts = [p for poly in self.polys for p in poly]
        self.umax = max(p[0] for p in pts)
        self.vmin = min(p[1] for p in pts)
        self.vmax = max(p[1] for p in pts)
        self.is_rect = (
            len(self.polys) == 1
            and len(self.polys[0]) == 4
            and all(
                abs(p[0]) < 1e-9 or abs(p[0] - self.umax) < 1e-9 for p in self.polys[0]
            )
            and all(
                abs(p[1] - self.vmin) < 1e-9 or abs(p[1] - self.vmax) < 1e-9
                for p in self.polys[0]
            )
        )


@dataclass
class Room:
    area: Area
    origin: tuple
    h: float
    shape: Shape
    kind: str
    entry_ids: set
    exit_pts: list = field(
        default_factory=list
    )  # where exits/doors have been placed on this room's walls

    def to_world(self, u, v):
        return add(add(self.origin, mul(unit(self.h), u)), mul(unit(self.h + 90), v))


def rect_shape(across, deep, name=None):
    pts = [
        (0, -across / 2.0),
        (0, across / 2.0),
        (deep, across / 2.0),
        (deep, -across / 2.0),
    ]
    return Shape(name or f"{across}' x {deep}'", [pts], across * deep)


# --------------------------------------------------------------------------- the generator


class Generator:
    def __init__(
        self,
        seed=None,
        manual=False,
        cells_w=80,
        cells_h=60,
        max_areas=25,
        level=1,
        echo=True,
    ):
        if seed is None:
            seed = random.randrange(10**6)
        self.seed = seed
        self.rng = random.Random(seed)
        self.shape_rng = random.Random(
            seed + 7919
        )  # irregular cave outlines (not a "roll")
        self.manual = manual
        self.echo = echo
        self.level = level
        self.W = cells_w * 10.0
        self.H = cells_h * 10.0
        self.max_areas = max_areas
        self.owner = np.zeros((int(self.H / CS), int(self.W / CS)), dtype=np.int32)
        # second layer: remembers a second area covering the same cell (a deliberate junction overlap), so that a
        # third area cannot hide behind the first one's "allowed" status
        self.owner2 = np.zeros_like(self.owner)
        self.areas = {}
        self.next_id = 1
        self.room_count = 0
        self.doors = []
        self.markers = []
        self.water = []  # dict(kind, poly, bridge, ...)
        self.stairs = []  # dict(pos, h, length, width, glyph)
        self.extras = []  # (kind, x, y, r)  well / shaft
        self.gas = []
        self.open_pairs = set()
        self.queue = collections.deque()
        self.transcript = []
        self.origin = (0.0, 0.0)
        self.table_i_rolls = 0
        self.side_record = []  # (area label or None, text)
        self.rooms = []
        self.overlaps = []

    # ------------------------------------------------------------------ output / dice
    def say(self, msg=""):
        self.transcript.append(msg)
        if self.echo:
            print(msg)

    def d(self, sides, label=None):
        if not self.manual:
            return self.rng.randint(1, sides)
        while True:
            try:
                s = input(
                    f"  >> roll a d{sides if sides != 100 else '% (00 = 100)'}"
                    f"{' for ' + label if label else ''}: "
                ).strip()
                n = 100 if (sides == 100 and s == "00") else int(s)
                if 1 <= n <= sides:
                    return n
            except ValueError:
                pass
            print("  (that is not a valid roll)")

    def r(self, sides, why, count=1):
        """A plain (non-table) roll, narrated."""
        vals = [self.d(sides, why) for _ in range(count)]
        tot = sum(vals)
        what = f"{count}d{sides}" if count > 1 else f"d{sides}"
        extra = f" ({'+'.join(map(str, vals))})" if count > 1 else ""
        self.say(f"  Rolling a {what} for {why}: {tot}{extra}.")
        return tot

    def loc(self, p):
        return f"({p[0] - self.origin[0]:+.0f}', {p[1] - self.origin[1]:+.0f}')"

    # ------------------------------------------------------------------ occupancy
    def _cells(self, poly):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        i0 = max(0, int(math.floor(min(xs) / CS)))
        i1 = min(self.owner.shape[1], int(math.ceil(max(xs) / CS)))
        j0 = max(0, int(math.floor(min(ys) / CS)))
        j1 = min(self.owner.shape[0], int(math.ceil(max(ys) / CS)))
        if i1 <= i0 or j1 <= j0:
            return None
        gx = (np.arange(i0, i1) + 0.5) * CS + JX
        gy = (np.arange(j0, j1) + 0.5) * CS + JY
        X, Y = np.meshgrid(gx, gy)
        return j0, j1, i0, i1, pip(X, Y, poly)

    def fits(self, polys, allowed):
        for poly in polys:
            if (
                min(p[0] for p in poly) < -1e-6
                or max(p[0] for p in poly) > self.W + 1e-6
                or min(p[1] for p in poly) < -1e-6
                or max(p[1] for p in poly) > self.H + 1e-6
            ):
                return False
            c = self._cells(poly)
            if c is None:
                continue
            j0, j1, i0, i1, inside = c
            for layer in (self.owner, self.owner2):
                for v in np.unique(layer[j0:j1, i0:i1][inside]):
                    if v != 0 and int(v) not in allowed:
                        return False
        return True

    def mapped_at(self, p):
        i, j = int(p[0] / CS), int(p[1] / CS)
        if 0 <= j < self.owner.shape[0] and 0 <= i < self.owner.shape[1]:
            return int(self.owner[j, i])
        return -1  # off the sheet counts as "mapped"

    def commit(self, area, polys):
        for poly in polys:
            c = self._cells(poly)
            if c is not None:
                j0, j1, i0, i1, inside = c
                sub = self.owner[j0:j1, i0:i1]
                sub2 = self.owner2[j0:j1, i0:i1]
                dup = inside & (sub != 0) & (sub != area.id) & (sub2 == 0)
                sub[inside & (sub == 0)] = area.id
                sub2[dup] = area.id
            area.polys.append(poly)

    def connect(self, a, b):
        self.open_pairs.add((min(a, b), max(a, b)))

    def new_area(self, kind, name=""):
        a = Area(self.next_id, kind, name=name)
        self.next_id += 1
        self.areas[a.id] = a
        return a

    def number(self, area):
        self.room_count += 1
        area.label = self.room_count

    def note(self, area, text):
        area.notes.append(text)
        self.side_record.append((area.label, text))

    def mark(self, pos, glyph, text, area=None):
        n = sum(1 for m in self.markers if m.glyph == glyph) + 1
        self.markers.append(Marker(pos, glyph, text, n))
        where = f"{glyph}{n} at {self.loc(pos)}"
        self.side_record.append((None, f"{where}: {text}"))
        return n

    # ------------------------------------------------------------------ walkers
    def spawn(
        self,
        pos,
        h,
        width,
        parent_ids,
        name,
        open_to=(),
        advance=30.0,
        style=None,
        hazard=None,
        curve=0.0,
        clip=None,
        reach=15.0,
    ):
        a = self.new_area("passage", name)
        for o in open_to:
            self.connect(o, a.id)
        w = Walker(
            pos, h, width, a, set(parent_ids), name, advance, style, hazard, 0.0, curve
        )
        w.clip = clip
        w.reach = reach
        a.allowed = (
            w.allowed
        )  # same set object: later "|=" updates are seen by the validator
        self.queue.append(w)
        return w

    def walker_allowed(self, w):
        """Areas a walker's next stretch of passage may overlap.  Inside the junction zone it started in (`reach`
        feet, enough to leave a parent passage even at a shallow angle) it may overlap the passage it branched
        from and its sibling branches; beyond that only itself, so a passage can never double back into its parent.
        """
        return (w.allowed | {w.area.id}) if w.total < w.reach else {w.area.id}

    def can_start(self, p, h, width, allowed, clip=None):
        poly = rect(p, h, 10, width)
        if clip:
            poly = clip_halfplane(poly, *clip)
        return len(poly) >= 3 and self.fits([poly], allowed)

    def paint(self, w, poly, p1, length):
        self.commit(w.area, [poly])
        segs = w.area.segments
        if (
            segs
            and abs(segs[-1]["h"] - w.h) < 1e-6
            and segs[-1]["width"] == w.w
            and segs[-1]["style"] == w.style
            and abs(segs[-1]["p1"][0] - w.pos[0]) < 1e-6
            and abs(segs[-1]["p1"][1] - w.pos[1]) < 1e-6
        ):
            segs[-1]["p1"] = p1
        else:
            segs.append(dict(p0=w.pos, p1=p1, h=w.h, width=w.w, style=w.style))

    def advance_walker(self, w, dist):
        u = unit(w.h)
        moved = 0.0
        while moved < dist - 1e-9:
            if w.hazard and w.travel >= 10:
                self.make_hazard(w)
            step = min(5.0, dist - moved)
            p1 = add(w.pos, mul(u, step))
            poly = rect(w.pos, w.h, step, w.w)
            if w.clip:
                poly = clip_halfplane(poly, *w.clip)
            if len(poly) >= 3 and not self.fits([poly], self.walker_allowed(w)):
                self.say(
                    f"  The passage runs into already-mapped space (or the edge of the sheet) "
                    f"after {moved:g}'. It stops here as a dead end. [my call]"
                )
                return False
            if len(poly) >= 3:
                self.paint(w, poly, p1, step)
            w.pos = p1
            moved += step
            w.travel += step
            w.total += step
        return True

    def joint(self, w, old_h, new_w):
        sq = square_at(w.pos, old_h, max(w.w, new_w))
        if not self.fits([sq], self.walker_allowed(w)):
            return False
        self.commit(w.area, [sq])
        return True

    # --- passage widths ------------------------------------------------------
    def roll_width(self, why):
        row = TABLE_III_A.roll(self, why)
        if row.key != "special":
            return dict(width=row.data, style=None, hazard=None)
        sp = TABLE_III_B.roll(self, why)
        d = dict(sp.data)
        d.setdefault("hazard", None)
        if d["style"] == "gallery":
            end = (
                "at the end of the passage"
                if self.r(20, "where the stairs up to the gallery go") <= 15
                else "at the beginning of the passage"
            )
            self.say(f"  The stairs up to the galleries are {end}.")
        return d

    def apply_width(self, w, wd):
        w.w = wd["width"]
        w.style = wd["style"]
        if wd["hazard"]:
            w.hazard = wd["hazard"]
            w.travel = 0.0

    def make_hazard(self, w):
        kind, length = w.hazard
        w.hazard = None
        poly = rect(w.pos, w.h, length, w.w)
        bridge = None
        detail = "an obstacle (no bridge)"
        if kind == "stream":
            bridge = (
                "bridge"
                if self.r(20, "the stream (1-15 bridged, 16-20 an obstacle)") <= 15
                else None
            )
            self.say(
                "  The stream is bridged."
                if bridge
                else "  The stream is an obstacle to be crossed."
            )
            detail = "bridged" if bridge else detail
        elif kind == "river":
            n = self.r(20, "the river (1-10 bridged, 11-15 a boat, 16-20 an obstacle)")
            if n <= 10:
                bridge = "bridge"
                detail = "bridged"
                self.say("  The river is bridged.")
            elif n <= 15:
                bridge = "boat"
                bank = (
                    "near"
                    if self.r(2, "which bank the boat is on (1 = near, 2 = far)") == 1
                    else "far"
                )
                detail = f"a boat is moored on the {bank} bank"
                self.say(f"  There is a boat on the {bank} bank.")
            else:
                self.say("  The river is an obstacle.")
        else:
            depth = 150 + 10 * (
                self.r(6, "chasm depth (150' + 10' per pip over 1)") - 1
            )
            n = self.r(
                20, "the chasm (1-10 bridged, 11-15 a jumping place, 16-20 an obstacle)"
            )
            if n <= 10:
                bridge = "bridge"
                detail = f"{depth}' deep, bridged"
                self.say(f"  The chasm ({depth}' deep) is bridged.")
            elif n <= 15:
                bridge = "jump"
                jw = 5 * self.r(2, "jump width (1 = 5 feet, 2 = 10 feet)")
                detail = f"{depth}' deep, with a jumping place {jw}' wide"
                self.say(f"  The chasm ({depth}' deep) has a jumping place {jw}' wide.")
            else:
                detail = f"{depth}' deep, an obstacle (no bridge)"
                self.say(f"  The chasm ({depth}' deep) is an obstacle.")
        self.water.append(
            dict(
                kind=kind,
                poly=poly,
                bridge=bridge,
                pos=w.pos,
                h=w.h,
                length=length,
                width=w.w,
                where=w.area.name,
                detail=detail,
            )
        )
        self.side_record.append(
            (
                None,
                f"{kind} {length}' wide crosses the passage at {self.loc(w.pos)}"
                f"{' (' + bridge + ')' if bridge else ' (obstacle)'}",
            )
        )

    # ------------------------------------------------------------------ main loop
    def generate(self, start="random"):
        self.say(f"RANDOM DUNGEON GENERATION (Appendix A) -- seed {self.seed}")
        self.say(
            f"Level sheet: {self.W / 10:.0f} x {self.H / 10:.0f} squares of 10 feet; "
            f"aiming for about {self.max_areas} rooms/chambers/caves."
        )
        self.setup_start(start)
        self.drain()
        floor = max(3, self.max_areas // 3)
        tries = 0
        while (
            self.room_count < floor
            and self.rooms
            and tries < 40
            and self.table_i_rolls < 600
        ):
            tries += 1
            room = self.shape_rng.choice(self.rooms)
            self.say("")
            self.say(
                f"The level has died out with only {self.room_count} area(s). 'Discretion must prevail': "
                f"the party searches the walls of area {room.area.label} again for a secret door. [my call]"
            )
            self.zero_exit_search(room)
            self.drain()
        self.say("")
        bad = self.validate()
        if bad:
            self.say(f"INTEGRITY CHECK: {len(bad)} unintended overlap(s) found:")
            for p, q, c in bad:
                self.say(
                    f"   - {self.describe(p)} overlaps {self.describe(q)} by about {c:.0f} sq. ft."
                )
        else:
            self.say("Integrity check: no areas overlap.")
        if self.queue or self.room_count >= self.max_areas:
            self.say(
                f"The level has reached its planned size ({self.room_count} rooms, chambers and caves). "
                f"{len(self.queue)} passage(s) are left unexplored; draw them as open stubs."
            )
        else:
            self.say(
                f"Every passage has ended. The level has {self.room_count} rooms, chambers and caves."
            )

    def drain(self):
        while (
            self.queue and self.room_count < self.max_areas and self.table_i_rolls < 600
        ):
            self.run_walker(self.queue.popleft())

    def run_walker(self, w):
        self.say("")
        self.say(
            f"=== Following the {w.name}, from {self.loc(w.pos)} heading {compass(w.h)}, {w.w:g}' wide ==="
        )
        if w.curve:
            for _ in range(3):
                if not self.advance_walker(w, 10):
                    return
                old = w.h
                w.h += w.curve / 3.0
                if not self.joint(w, old, w.w):
                    self.say(
                        "  There is no room for the curve; the passage ends. [my call]"
                    )
                    return
        while not w.done:
            if self.room_count >= self.max_areas or self.table_i_rolls >= 600:
                return
            if w.advance > 0:
                if not self.advance_walker(w, w.advance):
                    return
                w.advance = 0
            self.table_i_rolls += 1
            row = TABLE_I.roll(self, f"at {self.loc(w.pos)}, heading {compass(w.h)}")
            if w.after_door:
                w.after_door = False
                if row.key != "door":
                    self.say(
                        "  That is not another door, so per the TABLE II footnote I ignore it and "
                        "check again 30' past the door."
                    )
                    w.advance = 30
                    continue
            getattr(self, "do_" + row.key)(w)

    # ------------------------------------------------------------------ TABLE I outcomes
    def do_straight(self, w):
        w.advance = 60

    def do_door(self, w):
        loc = TABLE_II_LOC.roll(self)
        pid = {w.area.id}
        allowed = set(pid)
        if loc.key == "ahead":
            self.say(
                f"  The passage ends at a door straight ahead at {self.loc(w.pos)}."
            )
            self.beyond_door(w.pos, w.h, w.h, allowed, "ahead")
            w.done = True
        else:
            side_h = w.h + (90 if loc.key == "left" else -90)
            p = add(w.pos, mul(unit(side_h), w.w / 2.0))
            self.say(f"  The door is in the {loc.key} wall.")
            self.beyond_door(p, side_h, w.h, allowed, "side")
            w.after_door = True
            w.advance = 0

    def do_side(self, w):
        row = TABLE_III.roll(self)
        pid = {w.area.id}
        k = row.key
        branches = []  # (angle, curve?, label)
        main_continues = True
        if k in ("L90", "R90", "L45", "R45", "L135", "R135"):
            branches.append((row.data, 0, row.text.split("branching ")[1]))
        elif k in ("Lcurve", "Rcurve"):
            sgn = 1 if row.data > 0 else -1
            branches.append(
                (
                    90 * sgn,
                    -45 * sgn,
                    "curving " + ("left" if sgn > 0 else "right") + " 45 degrees ahead",
                )
            )
        elif k == "T":
            branches += [(90, 0, "left 90 degrees"), (-90, 0, "right 90 degrees")]
            main_continues = False
        elif k == "Y":
            branches += [
                (45, 0, "left 45 degrees ahead"),
                (-45, 0, "right 45 degrees ahead"),
            ]
            main_continues = False
        elif k == "four_way":
            branches += [(90, 0, "left 90 degrees"), (-90, 0, "right 90 degrees")]
        elif k == "X":
            branches += [
                (45, 0, "left 45 degrees ahead"),
                (-45, 0, "right 45 degrees ahead"),
                (135, 0, "left 45 degrees behind"),
                (-135, 0, "right 45 degrees behind"),
            ]
        sibs = []
        for ang, curve, label in branches:
            wd = self.roll_width(f"width of the passage {label}")
            h2 = w.h + ang
            start = w.pos
            if aligned(h2) and aligned(w.h):
                # snap back along the parent so the branch lines up with the 10' grid
                s = dot(w.pos, unit(w.h))
                shift = -((s - (wd["width"] / 2.0) % 10) % 10)
                if abs(shift) < 1e-6 or abs(shift + 10) < 1e-6:
                    shift = 0
                start = add(w.pos, mul(unit(w.h), shift))
            if not self.can_start(start, h2, wd["width"], pid):
                self.say(
                    f"  There is no room for the passage {label}; it is dropped. [my call]"
                )
                continue
            nw = self.spawn(
                start,
                h2,
                wd["width"],
                pid,
                f"side passage {label}",
                open_to=[w.area.id],
                reach=20 + w.w / 2.0 + wd["width"] / 2.0,
                style=wd["style"],
                hazard=wd["hazard"],
                curve=curve,
            )
            sibs.append(nw)
        ids = {s.area.id for s in sibs}
        for s in sibs:
            s.allowed |= ids
        # branches that start at the same junction are one open space, so no wall is drawn between them
        for i, s1 in enumerate(sibs):
            for s2 in sibs[i + 1 :]:
                self.connect(s1.area.id, s2.area.id)
        if main_continues:
            w.advance = 30
        else:
            self.say(f"  The main passage ends at the {k}.")
            w.done = True

    def do_turn(self, w):
        row = TABLE_IV.roll(self)
        wd = self.roll_width("width after the turn")
        h2 = w.h + row.data
        nw = wd["width"]
        if aligned(w.h) and aligned(h2):
            s = dot(w.pos, unit(w.h))
            delta = (nw / 2.0 % 10 - s) % 10
            if delta > 1e-6 and abs(delta - 10) > 1e-6:
                self.say(
                    f"  Going on {delta:g}' so that the new passage lines up with the grid. [my call]"
                )
                if not self.advance_walker(w, delta):
                    w.done = True
                    return
        old = w.h
        if not self.joint(w, old, nw):
            self.say("  There is no room for the turn; the passage ends. [my call]")
            w.done = True
            return
        w.h = h2
        self.apply_width(w, wd)
        w.advance = 30

    def do_chamber(self, w):
        allowed = {w.area.id}
        room = self.build_room(
            w.pos, w.h, "chamber", allowed, open_ids=[w.area.id], pw=w.w
        )
        if room is None:
            self.say("  Nothing fits there; the passage dead-ends instead. [my call]")
            self.search_secret_doors(w)
        w.done = True

    def do_dead_end(self, w):
        self.say(f"  Dead end at {self.loc(w.pos)}.")
        self.search_secret_doors(w)
        w.done = True

    def do_wandering(self, w):
        n = self.mark(
            w.pos,
            "W",
            "wandering monster met here (determine on Appendix C, Dungeon Encounter Matrix)",
        )
        self.say(
            f"  A wandering monster (W{n}) turns up -- roll on Appendix C. Checking again immediately to "
            f"see what lies ahead, which decides the direction the monster approaches from."
        )
        w.advance = 0

    def do_trap(self, w):
        self.trap(w=w)
        if not w.done:
            w.advance = 30

    # ------------------------------------------------------------------ secret doors
    def search_secret_doors(self, w):
        f, n = w.h, w.h + 90
        spots = []
        slots = max(1, int(w.w // 10))
        for k in range(slots):
            off = (k - (slots - 1) / 2.0) * 10
            spots.append(("ahead", add(add(w.pos, mul(unit(n), off)), (0, 0)), f))
        spots.append(
            ("left", add(add(w.pos, mul(unit(n), w.w / 2.0)), mul(unit(f), -5)), n)
        )
        spots.append(
            (
                "right",
                add(add(w.pos, mul(unit(n), -w.w / 2.0)), mul(unit(f), -5)),
                f - 90,
            )
        )
        rolls = []
        found = []
        for name, p, outward in spots:
            v = self.d(20, f"secret door check, {name} wall")
            rolls.append(f"{name} {v}")
            if v <= SECRET_DOOR_D20:
                found.append((name, p, outward))
        self.say(
            f"  Checking the walls of the dead end for secret doors (d20, 1 = secret door [my call: no odds are "
            f"given]): {', '.join(rolls)}."
        )
        allowed = {w.area.id}
        for name, p, outward in found:
            self.say(f"  A secret door in the {name} wall!")
            kind = "ahead" if abs(outward - w.h) < 1e-6 else "side"
            self.beyond_door(p, outward, w.h, allowed, kind, door_kind="secret")

    # ------------------------------------------------------------------ doors
    def beyond_door(self, p, door_h, travel_h, allowed, kind, door_kind="door"):
        """TABLE II, right-hand column.  Returns True if something was built."""
        row = TABLE_II_BEYOND.roll(self)
        k = row.key
        ok = False
        if k == "parallel" and kind == "ahead":
            self.say("  The door is straight ahead, so the result is a 10' x 10' room.")
            ok = (
                self.build_room(p, door_h, "room", allowed, fixed=rect_shape(10, 10))
                is not None
            )
        elif k == "parallel":
            wd = self.roll_width("width of the parallel passage")
            c = add(p, mul(unit(door_h), wd["width"] / 2.0))
            back = (travel_h + 180) % 360
            if self.can_start(c, travel_h, wd["width"], set()) and self.can_start(
                c, back, wd["width"], set()
            ):
                # lies flush alongside the passage with the door: it may touch it but never overlap it
                a = self.spawn(
                    c,
                    travel_h,
                    wd["width"],
                    set(),
                    "parallel passage (ahead half)",
                    reach=0,
                    style=wd["style"],
                    hazard=wd["hazard"],
                    advance=30,
                )
                b = self.spawn(
                    c,
                    back,
                    wd["width"],
                    set(),
                    "parallel passage (behind half)",
                    reach=0,
                    style=wd["style"],
                    hazard=wd["hazard"],
                    advance=30,
                )
                self.connect(a.area.id, b.area.id)
                ok = True
            else:
                self.say("  The parallel passage will not fit.")
        elif k in ("straight", "diag_ahead", "diag_behind"):
            if k == "straight":
                h2 = door_h
            else:
                cross = (
                    unit(door_h)[0] * unit(travel_h)[1]
                    - unit(door_h)[1] * unit(travel_h)[0]
                )
                if abs(cross) < 1e-6:
                    side = (
                        1
                        if self.r(
                            2,
                            "which way the 45-degree passage veers (1 = left, 2 = right) [my call]",
                        )
                        == 1
                        else -1
                    )
                else:
                    side = (
                        1 if cross > 0 else -1
                    )  # +1 = travel direction lies to the left of the door
                h2 = door_h + (45 * side if k == "diag_ahead" else -45 * side)
            wd = self.roll_width("width of the passage beyond the door")
            if self.can_start(p, h2, wd["width"], set(), clip=(p, door_h)):
                self.spawn(
                    p,
                    h2,
                    wd["width"],
                    set(),
                    f"passage beyond the door (heading {compass(h2)})",
                    clip=(p, door_h),
                    reach=0,
                    style=wd["style"],
                    hazard=wd["hazard"],
                )
                ok = True
            else:
                self.say("  The passage beyond the door will not fit.")
        else:
            ok = (
                self.build_room(
                    p, door_h, "room" if k == "room" else "chamber", allowed
                )
                is not None
            )
        if ok:
            self.doors.append(Door(p, door_h, door_kind))
        else:
            self.say(
                "  Nothing fits behind that door, so the door is not drawn. [my call]"
            )
        return ok

    # ------------------------------------------------------------------ rooms
    def orient(self, a, b):
        if a == b:
            return a, b
        n = self.r(
            2,
            f"which way the {min(a, b)}' x {max(a, b)}' space is turned -- the sheet is silent, "
            f"so 1 = long side runs away from the entrance, 2 = long side lies across it [my call]",
        )
        return (min(a, b), max(a, b)) if n == 1 else (max(a, b), min(a, b))

    def roll_size(self):
        base, mult = 0, 1
        while True:
            row = TABLE_V_B.roll(self)
            if row.key == "again":
                base = 2000 * mult
                mult *= 2
                continue
            return base + row.data

    def blob(self, a, b, n=22):
        """Irregular cave outline: ellipse with semi-axes a (forward) and b (across), flattened at the entrance."""
        pts = []
        cu = a * 0.9
        for i in range(n):
            t = 2 * math.pi * i / n
            k = self.shape_rng.uniform(0.88, 1.06)
            pts.append((max(0.0, cu + a * k * math.cos(t)), b * k * math.sin(t)))
        return pts

    def roll_shape(self, kind):
        table = TABLE_V_CHAMBER if kind == "chamber" else TABLE_V_ROOM
        row = table.roll(self)
        shape, a, b = row.data
        if shape == "square":
            return rect_shape(a, b)
        if shape == "rect":
            across, deep = self.orient(a, b)
            return rect_shape(across, deep)
        return self.roll_unusual()

    def roll_unusual(self):
        srow = TABLE_V_A.roll(self)
        if srow.key == "cave":
            return self.roll_cave()
        A = self.roll_size()
        self.say(f"  The unusual space is about {A} sq. ft.")
        k = srow.key
        if k == "circle":
            D = r10(math.sqrt(4 * A / math.pi))
            poly = [
                (
                    D / 2 + D / 2 * math.cos(2 * math.pi * i / 32 + math.pi),
                    D / 2 * math.sin(2 * math.pi * i / 32 + math.pi),
                )
                for i in range(32)
            ]
            sh = Shape(f"circular, about {D}' across", [poly], A)
            n = self.r(
                20,
                "the circular room's centre feature (1-5 pool, 6-7 well, 8-10 shaft, 11-20 normal)",
            )
            if n <= 5:
                sh.features.append(("pool", D / 2, 0, D / 6.0))
                row = TABLE_VIII_A.roll(self, "details of the pool")
                self.pool_notes(sh, row, "pool")
                if row.key == "none":
                    sh.notes.append("An ordinary pool")
            elif n <= 7:
                sh.features.append(("well", D / 2, 0, 2.5))
                sh.notes.append("A well in the centre")
            elif n <= 10:
                sh.features.append(("shaft", D / 2, 0, 2.5))
                sh.notes.append("A shaft in the centre")
            return sh
        if k == "triangle":
            S = r10(math.sqrt(2 * A))
            return Shape(
                f"triangular, {S}' base", [[(0, -S / 2.0), (0, S / 2.0), (S, 0)]], A
            )
        if k == "trapezoid":
            S = r10(math.sqrt(A / 0.75))
            return Shape(
                f"trapezoidal, about {S}' x {S}'",
                [[(0, -S / 2.0), (0, S / 2.0), (S, S / 4.0), (S, -S / 4.0)]],
                A,
            )
        if k == "odd":
            S = r10(math.sqrt(A / 0.75))
            return Shape(
                f"odd-shaped (L), about {S}' x {S}'",
                [
                    [
                        (0, -S / 2.0),
                        (0, S / 2.0),
                        (S / 2.0, S / 2.0),
                        (S / 2.0, 0),
                        (S, 0),
                        (S, -S / 2.0),
                    ]
                ],
                A,
            )
        if k == "oval":
            b = math.sqrt(A / (math.pi * 1.25))
            a = 1.25 * b
            Ww, Dd = r10(2 * b), r10(2 * a)
            Ww, Dd = self.orient(Ww, Dd)
            poly = [
                (
                    Dd / 2 + Dd / 2 * math.cos(2 * math.pi * i / 32 + math.pi),
                    Ww / 2 * math.sin(2 * math.pi * i / 32 + math.pi),
                )
                for i in range(32)
            ]
            return Shape(f"oval, about {Ww}' x {Dd}'", [poly], A)
        if k == "hex":
            s = math.sqrt(A / 2.598)
            pts = [
                (0, -s / 2),
                (0, s / 2),
                (s * 0.866, s),
                (s * 1.732, s / 2),
                (s * 1.732, -s / 2),
                (s * 0.866, -s),
            ]
            return Shape(f"hexagonal, {s:.0f}' sides", [pts], A)
        if k == "oct":
            s = math.sqrt(A / 4.828)
            c = s / math.sqrt(2)
            pts = [
                (0, -s / 2),
                (0, s / 2),
                (c, s / 2 + c),
                (c + s, s / 2 + c),
                (2 * c + s, s / 2),
                (2 * c + s, -s / 2),
                (c + s, -s / 2 - c),
                (c, -s / 2 - c),
            ]
            return Shape(f"octagonal, {s:.0f}' sides", [pts], A)
        raise ValueError(k)

    def pool_notes(self, sh, row, what):
        if row.key == "magic":
            sh.notes.append(self.magic_pool())
        elif row.key != "none":
            sh.notes.append(
                {
                    "pool": "Pool, no monster",
                    "pool_monster": "Pool with a monster (Appendix C)",
                    "pool_monster_treasure": "Pool with a monster and treasure (Appendix C, TABLE V.G)",
                    "lake": "Lake, no monsters",
                    "lake_monster": "Lake with monsters (Appendix C)",
                    "enchanted": "Enchanted lake (90% chance of a guardian monster)",
                }.get(row.key, what)
            )

    def magic_pool(self):
        row = TABLE_VIII_C.roll(self, "the magic pool")
        if row.key == "gold":
            r = self.r(20, "what the pool turns gold into (1-11 platinum, 12-20 lead)")
            return (
                "Magic pool: turns gold to "
                + ("platinum" if r <= 11 else "lead")
                + ", one time only"
            )
        if row.key == "stat":
            sign = (
                "add" if self.r(6, "add (1-3) or subtract (4-6)") <= 3 else "subtract"
            )
            stat = [
                "strength",
                "intelligence",
                "wisdom",
                "dexterity",
                "constitution",
                "charisma",
            ][
                self.r(6, "characteristic (1 str, 2 int, 3 wis, 4 dex, 5 con, 6 cha)")
                - 1
            ]
            amt = self.r(3, "points")
            return f"Magic pool: one time only, will {sign} {amt} point(s) of {stat} for all who stand in it"
        if row.key == "talking":
            n = self.r(20, "the pool's alignment")
            al = (
                "lawful good"
                if n <= 6
                else (
                    "lawful evil"
                    if n <= 9
                    else (
                        "chaotic good"
                        if n <= 12
                        else "chaotic evil" if n <= 17 else "neutral"
                    )
                )
            )
            return f"Talking pool ({al}): grants 1 wish to characters of its alignment, damages others 1-20 (wish can be withheld up to 1 day)"
        n = self.r(
            20,
            "where the transporter pool leads (1-7 surface, 8-12 elsewhere on level, 13-16 one level down, 17-20 100 miles away)",
        )
        dest = (
            "back to the surface"
            if n <= 7
            else (
                "elsewhere on the level"
                if n <= 12
                else "1 level down" if n <= 16 else "100 miles away (outdoor adventure)"
            )
        )
        return f"Transporter pool: leads {dest}"

    def roll_cave(self):
        row = TABLE_VIII.roll(self)
        sizes, flag = row.data
        if row.key == "mammoth":
            a = 250 + 10 * (
                self.r(6, "mammoth cavern width, 250' + 10' per pip over 1") - 1
            )
            b = 350 + 10 * (
                self.r(6, "mammoth cavern length, 350' + 10' per pip over 1") - 1
            )
            sizes = [(a, b)]
        polys, sq = [], 0
        placed = []
        u0 = 0.0
        for a, b in sizes:
            across, deep = self.orient(a, b)
            vshift = 0.0
            if placed:
                vshift = self.shape_rng.uniform(-0.25, 0.25) * placed[-1][0]
            pts = self.blob(deep / 2.0, across / 2.0)
            pts = [(u + u0, v + vshift) for u, v in pts]
            polys.append(pts)
            sq += math.pi * across * deep / 4
            u0 += deep * 0.8
            placed.append((across, deep))
        desc = " and ".join(f"{a}' x {b}'" for a, b in placed)
        sh = Shape(f"cave, about {desc}", polys, sq)
        if flag == "pool":
            prow = TABLE_VIII_A.roll(self, "is there a pool in the cave?")
            if prow.key != "none":
                self.cave_water(sh, "pool", 0.22)
            self.pool_notes(sh, prow, "pool")
        elif flag == "lake":
            lrow = TABLE_VIII_B.roll(self, "is there a lake in the cavern?")
            if lrow.key != "none":
                self.cave_water(sh, "lake", 0.38)
            self.pool_notes(sh, lrow, "lake")
        return sh

    def cave_water(self, sh, kind, frac):
        poly = max(sh.polys, key=poly_area)
        us, vs = [p[0] for p in poly], [p[1] for p in poly]
        cu, cv = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2
        ru, rv = (max(us) - min(us)) * frac, (max(vs) - min(vs)) * frac
        sh.features.append((kind, cu, cv, (ru, rv)))

    def place_shape(self, sh, P, h, allowed, pw):
        """Position a shape so that its near wall is centred (as nearly as the grid allows) on P.

        Rooms are checked strictly against *everything* already mapped (the `allowed` argument is deliberately
        ignored): a room only ever needs to touch its parent along a shared wall, never overlap it.
        """
        n = unit(h + 90)
        s = 0.0
        if aligned(h):
            lat = dot(P, n)
            s = -((lat + sh.vmax) % 10)
            if abs(s) < 1e-6 or abs(s + 10) < 1e-6:
                s = 0.0
            elif s < -5:
                s += 10
            if not (
                sh.vmin <= -s - pw / 2.0 + 1e-6 and -s + pw / 2.0 <= sh.vmax + 1e-6
            ):
                s = 0.0
        O = add(P, mul(n, s))
        f = unit(h)
        world = [
            [add(add(O, mul(f, u)), mul(n, v)) for u, v in poly] for poly in sh.polys
        ]
        if not self.fits(world, set()):
            return None, None
        return O, world

    def build_room(
        self,
        P,
        h,
        kind,
        allowed,
        open_ids=(),
        fixed=None,
        force_contents=None,
        pw=10,
        make_exits=True,
    ):
        """Roll shape/size, make it fit, then exits and contents.  Returns the Room or None."""
        if self.room_count >= self.max_areas:
            self.say(
                "  (The level is already as big as planned, so nothing more is added here.)"
            )
            return None
        tried = 0
        sh = fixed
        while True:
            if sh is None:
                sh = self.roll_shape(kind)
            O, world = self.place_shape(sh, P, h, allowed, pw)
            if O is not None:
                break
            tried += 1
            self.say(
                f"  A {sh.name} {kind} will not fit there. Per the rules I roll again until something fits."
            )
            sh = None
            if tried >= 6:
                sh = rect_shape(10, 10) if kind == "room" else rect_shape(20, 20)
                O, world = self.place_shape(sh, P, h, allowed, pw)
                if O is None:
                    return None
                self.say("  Too many failures: a minimal one will have to serve.")
                break
        akind = "cave" if sh.name.startswith("cave") else kind
        area = self.new_area(akind, sh.name)
        self.number(area)
        self.commit(area, world)
        for o in open_ids:
            self.connect(o, area.id)
        room = Room(area, O, h, sh, kind, set(allowed) | {area.id})
        self.rooms.append(room)
        what = sh.name if akind == "cave" else f"{sh.name} {kind}"
        self.say(
            f"  >>> Area {area.label}: a {what} (about {sh.sqft:.0f} sq. ft.), "
            f"entered at {self.loc(P)} heading {compass(h)}."
        )
        for t in sh.notes:
            self.note(area, t)
        for ftype, u, v, r in sh.features:
            c = room.to_world(u, v)
            if ftype in ("pool", "lake"):
                rr = r if isinstance(r, tuple) else (r, r)
                poly = [
                    add(c, (rr[0] * math.cos(t), rr[1] * math.sin(t)))
                    for t in [2 * math.pi * i / 24 for i in range(24)]
                ]
                if abs(h % 360) in (90, 270):
                    poly = [
                        add(c, (rr[1] * math.cos(t), rr[0] * math.sin(t)))
                        for t in [2 * math.pi * i / 24 for i in range(24)]
                    ]
                self.water.append(
                    dict(
                        kind=ftype,
                        poly=poly,
                        bridge=None,
                        pos=c,
                        h=h,
                        length=0,
                        width=0,
                    )
                )
            else:
                self.extras.append((ftype, c[0], c[1], r))
        if make_exits:
            self.exits(room)
        self.contents(room, force_contents)
        return room

    # --- exits ---------------------------------------------------------------
    def wall_geom(self, room, wall):
        """(outward heading, fixed coordinate, lo, hi, which) in local coordinates."""
        sh, h = room.shape, room.h
        if wall == "opposite":
            return h, sh.umax, sh.vmin, sh.vmax, "u"
        if wall == "same":
            return h + 180, 0.0, sh.vmin, sh.vmax, "u"
        if wall == "left":
            return h + 90, sh.vmax, 0.0, sh.umax, "v"
        return h - 90, sh.vmin, 0.0, sh.umax, "v"

    def wall_hit(self, room, wall, t):
        """Probe the named wall at position t.  Returns (world point, outward heading) for the real boundary of the
        shape, or None if the shape has no wall of that kind there (e.g. the empty corner of a triangle's bounding
        box).  For rectangles this is just the bounding-box wall.  For other shapes the heading is the true outward
        normal of the edge that was hit, so whatever is built beyond it sits flush against that edge.
        """
        out, fixed, lo, hi, which = self.wall_geom(room, wall)
        sh = room.shape
        if sh.is_rect:
            pt = room.to_world(fixed, t) if which == "u" else room.to_world(t, fixed)
            return pt, out
        if which == "u":
            start, step = (fixed, t), (
                (-1.0, 0.0) if wall == "opposite" else (1.0, 0.0)
            )
        else:
            start, step = (t, fixed), ((0.0, -1.0) if wall == "left" else (0.0, 1.0))

        def inside(p):
            return any(pip1(p[0], p[1], poly) for poly in sh.polys)

        reach = int((max(sh.umax, sh.vmax - sh.vmin) + 5) / 0.5)
        pin = None
        for i in range(reach):
            p = (start[0] + step[0] * 0.5 * i, start[1] + step[1] * 0.5 * i)
            if inside(p):
                pin = p
                break
        if pin is None:
            return None
        cands = []
        for poly in sh.polys:
            for k in range(len(poly)):
                a, b = poly[k], poly[(k + 1) % len(poly)]
                ex, ey = b[0] - a[0], b[1] - a[1]
                L2 = ex * ex + ey * ey
                if L2 < 1e-12:
                    continue
                f = max(
                    0.0, min(1.0, ((pin[0] - a[0]) * ex + (pin[1] - a[1]) * ey) / L2)
                )
                q = (a[0] + f * ex, a[1] + f * ey)
                L = math.sqrt(L2)
                cands.append((math.dist(pin, q), q, (-ey / L, ex / L)))
        cands.sort(key=lambda c: c[0])
        for _, q, nrm in cands[:12]:
            for sg in (1, -1):
                nv = (nrm[0] * sg, nrm[1] * sg)
                if not inside((q[0] + nv[0] * 0.3, q[1] + nv[1] * 0.3)) and inside(
                    (q[0] - nv[0] * 0.3, q[1] - nv[1] * 0.3)
                ):
                    hd = snap_h(room.h + math.degrees(math.atan2(nv[1], nv[0])))
                    if angdiff(hd, out) <= 45 + 1e-6:
                        return room.to_world(*q), hd
                    return None  # the nearest real wall faces some other way
        return None

    def open_neighbors(self, aid):
        return {b if a == aid else a for a, b in self.open_pairs if aid in (a, b)}

    def section_is_wall(self, room, pt, hd, half=5.0):
        """True if the stretch of wall `half` feet either side of pt really is wall.  It is not if part of it is an
        opening into an area joined to this room (the passage we came in by, a stairway ...), if a door is already
        there, or if another exit of this room was already placed there.  Doors, and especially secret doors, only
        belong in solid wall."""
        n, o = unit(hd + 90), unit(hd)
        openers = self.open_neighbors(room.area.id)
        off = -half + 1.25
        while off < half:
            q = add(add(pt, mul(n, off)), mul(o, 1.25))
            for layer in (self.owner, self.owner2):
                i, j = int(q[0] / CS), int(q[1] / CS)
                if (
                    0 <= j < layer.shape[0]
                    and 0 <= i < layer.shape[1]
                    and int(layer[j, i]) in openers
                ):
                    return False
            off += 2.5
        if any(math.dist(d.pos, pt) < half for d in self.doors):
            return False
        return not any(math.dist(e, pt) < 5.0 for e in room.exit_pts)

    def wall_slots(self, room, wall):
        """The 10' sections of the named wall that really exist: list of (t, world point, outward heading)."""
        out, fixed, lo, hi, which = self.wall_geom(room, wall)
        length = hi - lo
        n = max(1, int(length // 10))
        slots = []
        for k in range(n):
            t = lo + (k + 0.5) * length / n
            hit = self.wall_hit(room, wall, t)
            if hit and self.section_is_wall(room, hit[0], hit[1]):
                slots.append((t, hit[0], hit[1]))
        return slots

    def pick_exit_point(self, room, wall, width, why):
        """Choose where on the named wall an exit goes.  Returns (point, outward heading) or (None, None)."""
        slots = self.wall_slots(room, wall)
        if not slots:
            return None, None
        if len(slots) > 1:
            idx = self.r(
                len(slots),
                f"which of the {len(slots)} usable 10' sections of the {wall} wall "
                f"the {why} is in",
            )
        else:
            idx = 1
        t, pt, hd = slots[idx - 1]
        out, fixed, lo, hi, which = self.wall_geom(room, wall)
        if room.shape.is_rect and aligned(hd):
            # nudge along the wall (up to 5') so that the passage edges line up with the 10' grid
            n = unit(hd + 90)
            best = None
            for k in range(-10, 11):
                tt = t + k * 0.5
                if tt - width / 2.0 < lo - 1e-6 or tt + width / 2.0 > hi + 1e-6:
                    continue
                p2 = self.wall_hit(room, wall, tt)[0]
                if not self.section_is_wall(room, p2, hd, width / 2.0):
                    continue
                m = (dot(p2, n) - width / 2.0) % 10
                if (m < 1e-6 or abs(m - 10) < 1e-6) and (
                    best is None or abs(k) < abs(best[0])
                ):
                    best = (k, p2)
            if best:
                pt = best[1]
        return pt, hd

    def exits(self, room):
        sq = room.shape.sqft
        n = self.d(20, "TABLE V.C: NUMBER OF EXITS")
        for lo, hi, thr, small, big in TABLE_V_C_ROWS:
            if lo <= n <= hi:
                break
        if thr is None and small == "d4":
            self.say(
                f"Rolling on TABLE V.C: NUMBER OF EXITS. The d20 came up {n}, which gives 1-4 exits (any size), "
                f"so I roll a d4 for the number."
            )
            count = self.r(4, "the number of exits")
        elif thr is None:
            count = 1
            self.say(
                f"Rolling on TABLE V.C: NUMBER OF EXITS. The d20 came up {n}, which gives exactly 1 exit "
                f"(a door in a chamber, a passage in a room)."
            )
        else:
            count = small if sq <= thr else big
            self.say(
                f"Rolling on TABLE V.C: NUMBER OF EXITS. The d20 came up {n}; this space is about {sq:.0f} sq. ft., "
                f"{'up to' if sq <= thr else 'over'} {thr}, so it has {count} exit(s)."
            )
        if count == 0:
            self.say(
                f"  No obvious exits, so every 10' of wall gets checked for a secret door "
                f"(d20, 1 = secret door [my call])."
            )
            self.zero_exit_search(room)
            return
        for i in range(count):
            self.say(f"  -- Exit {i + 1} of {count} from area {room.area.label} --")
            self.one_exit(room)

    def zero_exit_search(self, room):
        rolls = []
        for wall in ("opposite", "left", "right", "same"):
            for k, (t, pt, hd) in enumerate(self.wall_slots(room, wall)):
                v = self.d(20, f"secret door check, {wall} wall section {k + 1}")
                rolls.append(v)
                if v <= SECRET_DOOR_D20:
                    self.say(f"  Rolled {v} on the {wall} wall: a secret door!")
                    self.secret_exit(room, pt, hd)
        self.say(f"  The d20 secret-door checks came up: {rolls}.")

    def secret_exit(self, room, pt, out):
        room.exit_pts.append(pt)
        beyond = self.mapped_at(add(pt, mul(unit(out), 4)))
        if beyond != 0:
            self.say(
                "  Beyond it is already-mapped space; it simply links back. [my call]"
            )
            self.doors.append(Door(pt, out, "secret"))
            return
        self.beyond_door(pt, out, out, {room.area.id}, "ahead", door_kind="secret")

    def one_exit(self, room):
        is_door = room.kind == "chamber"
        pw, wd = 10, None
        wall = pt = out = None
        for attempt in range(6):
            loc = TABLE_V_D.roll(self)
            wall = loc.key
            if wd is None and not is_door:
                wd = self.roll_width("width of the exit passage")
                pw = wd["width"]
            pt, out = self.pick_exit_point(room, wall, pw, "exit")
            if pt is not None:
                break
            self.say(
                f"  There is no solid stretch of {wall} wall to put an exit in (it is open, already has a door, or "
                f"the shape has no wall there), so I roll TABLE V.D again. [my call]"
            )
        if pt is None:
            self.say("  No usable wall could be found; the exit is dropped. [my call]")
            return
        if self.mapped_at(add(pt, mul(unit(out), 5))) != 0:
            self.say(
                "  The space just beyond that wall is already mapped (or is off the sheet)."
            )
            sub = TABLE_V_D_MAPPED.roll(self)
            if sub.key in ("secret", "oneway"):
                room.exit_pts.append(pt)
                self.doors.append(Door(pt, out, sub.key))
                return
            opp = {
                "opposite": "same",
                "same": "opposite",
                "left": "right",
                "right": "left",
            }[wall]
            wall = opp
            pt, out = self.pick_exit_point(room, wall, pw, "exit")
            if pt is None or self.mapped_at(add(pt, mul(unit(out), 5))) != 0:
                self.say("  That side is blocked too; the exit is dropped. [my call]")
                return
        room.exit_pts.append(pt)
        allowed = {room.area.id}
        if is_door:
            self.say(
                f"  The chamber's exit is a door in the {wall} wall (the sheet: door in chamber, passage in room)."
            )
            self.beyond_door(pt, out, out, allowed, "ahead")
            return
        drow = TABLE_V_E.roll(self)
        cands = [out + drow.data, out - drow.data, out] if drow.data else [out]
        for h2 in cands:
            if self.can_start(pt, h2, pw, set(), clip=(pt, out)):
                if h2 != out + drow.data and drow.data:
                    self.say(
                        "  (The first 45-degree direction does not suit the surroundings, so the other is used.)"
                    )
                self.spawn(
                    pt,
                    h2,
                    pw,
                    set(),
                    f"exit passage from area {room.area.label} (heading {compass(h2)})",
                    clip=(pt, out),
                    reach=0,
                    open_to=[room.area.id],
                    style=wd["style"],
                    hazard=wd["hazard"],
                )
                return
        self.say("  There is no room for that exit passage; it is dropped. [my call]")

    # --- contents ------------------------------------------------------------
    def contents(self, room, force=None):
        a = room.area
        if force:
            row = force
            self.say(
                f"  The contents of area {a.label} are fixed by the earlier result: it {row.text}."
            )
        else:
            row = TABLE_V_F.roll(self, f"contents of area {a.label}")
        k = row.key
        c = room.to_world(room.shape.umax * 0.72, room.shape.vmin * 0.45)
        if k == "empty":
            self.note(a, "Empty")
        elif k == "monster":
            self.note(
                a,
                "Monster only (Appendix C, Dungeon Encounter Matrix -- not in the supplied pages)",
            )
        elif k == "monster_treasure":
            self.note(a, "Monster (Appendix C, Dungeon Encounter Matrix)")
            self.treasure(a, True)
        elif k == "treasure":
            self.treasure(a, False)
        elif k == "trap":
            self.trap(area=a, room=room)
        elif k == "special":
            sub = TABLE_V_F_SPECIAL.roll(self)
            if sub.key == "special":
                self.note(a, "Special (balance of level / GM's choice)")
            else:
                g = {
                    "up1": "up 1",
                    "up2": "up 2",
                    "down1": "down 1",
                    "down2": "down 2",
                    "down3": "down 3",
                }[sub.key]
                self.mark(c, "S", f"stairway {g} level(s) in area {a.label}")
                self.note(
                    a,
                    f"Stairway {g} level(s)"
                    + (
                        " (2 flights of stairs and a slanting passageway)"
                        if sub.key == "down3"
                        else ""
                    ),
                )

    def treasure(self, area, with_monster):
        rolls = 2 if with_monster else 1
        parts = []
        for i in range(rolls):
            row = TABLE_V_G.roll(
                self,
                "treasure"
                + (
                    f", roll {i + 1} of 2 because a monster guards it"
                    if with_monster
                    else ""
                ),
            )
            mult = 1.1 if with_monster else 1.0
            if row.data:
                name, amt = row.data
                parts.append(f"{round(amt * self.level * mult):,} {name}")
            elif row.key == "gems":
                n = self.r(4, "number of gems per level")
                parts.append(f"{n * self.level} gem(s)")
            elif row.key == "jewelry":
                parts.append(f"{self.level} piece(s) of jewelry")
            else:
                parts.append("a magic item (Magic Items Table)")
        cont = TABLE_V_H.roll(self, "what holds the treasure")
        which = self.d(20, "TABLE V.I (1-8) or V.J (9-20)")
        prot = (TABLE_V_I if which <= 8 else TABLE_V_J).roll(
            self, "protection" if which <= 8 else "concealment"
        )
        self.note(
            area,
            f"Treasure: {' + '.join(parts)}; in {cont.key if cont.key == 'loose' else cont.text.split('in ')[-1]}; "
            f"{prot.text}",
        )

    # ------------------------------------------------------------------ TABLE VII
    def trap(self, w=None, area=None, room=None):
        row = TABLE_VII.roll(self)
        k = row.key
        pos = (
            w.pos
            if w
            else room.to_world(room.shape.umax * 0.72, room.shape.vmin * 0.45)
        )
        here = f"at {self.loc(pos)}"
        text = None
        if k == "secret_door":
            n = self.r(
                20,
                "locating the secret door (non-elf finds it on 1-3; I assume a non-elf party) [my call]",
            )
            if n <= 3:
                self.say("  The secret door is located.")
                if w:
                    side = (
                        1
                        if self.r(
                            2,
                            "which wall the door is in (1 = left, 2 = right) [my call]",
                        )
                        == 1
                        else -1
                    )
                    out = w.h + 90 * side
                    p = add(w.pos, mul(unit(out), w.w / 2.0))
                    self.beyond_door(
                        p, out, w.h, {w.area.id}, "side", door_kind="secret"
                    )
                else:
                    wall = ["opposite", "left", "right", "same"][
                        self.r(
                            4,
                            "which wall (1 opposite, 2 left, 3 right, 4 same) [my call]",
                        )
                        - 1
                    ]
                    pt, out = self.pick_exit_point(room, wall, 10, "secret door")
                    if pt is not None:
                        self.secret_exit(room, pt, out)
                return
            self.say("  Unlocated secret doors go to die 6-7: a pit.")
            k = "pit"
        if k in ("pit", "pit_spikes", "pit_crush"):
            text = {
                "pit": "Pit, 10' deep, 3 in 6 to fall in",
                "pit_spikes": "Pit, 10' deep with spikes, 3 in 6 to fall in",
                "pit_crush": "Pit, 10' deep, 3 in 6 to fall in; walls move together to crush victims in 2-5 rounds",
            }[k]
            if k == "pit_crush":
                text += (
                    f" (rolled {self.r(4, 'rounds to crush: 2-5 (d4+1)') + 1} rounds)"
                )
        elif k in ("elevator1", "elevator2", "elevator5"):
            lv = {
                "elevator1": "1 level",
                "elevator2": "2 levels",
                "elevator5": "2-5 levels",
            }[k]
            text = f"20' x 20' elevator room, descends {lv}"
            if w and not room:
                self.say(
                    "  The passage ends at a door straight ahead into a 20' x 20' elevator room."
                )
                r2 = self.build_room(
                    w.pos,
                    w.h,
                    "room",
                    {w.area.id},
                    fixed=rect_shape(20, 20),
                    force_contents=TABLE_V_F.lookup(1),
                    make_exits=False,
                )
                if r2:
                    self.doors.append(Door(w.pos, w.h, "door"))
                    self.note(
                        r2.area,
                        text + " -- once entered it descends and will not ascend for "
                        f"{60 if k == 'elevator5' else 30} turns",
                    )
                    w.done = True
                    return
        elif k == "slide_wall":
            text = f"Wall 10' behind slides across the passage for {self.r(3, 'turns blocked, 40-60 (40 + 10 per pip over 1)') * 10 + 30} turns"
        elif k == "oil":
            text = "Oil from the ceiling on a random person, then a flaming cinder: 2-12 h.p. (save vs. magic: 1-3)"
        elif k in ("arrows", "spears"):
            n = self.r(3, f"number of {k}")
            pz = " (one is poisoned)" if self.r(20, "poison (1 in 20)") == 1 else ""
            text = f"{k.capitalize()[:-1]} trap: {n} {k}{pz}"
        elif k == "gas":
            g = TABLE_VII_A.roll(self, "the gas")
            if g.key == "obscure":
                effect = "obscures vision when passing through"
            elif g.key == "blind":
                effect = f"blinds for {self.r(6, 'turns of blindness')} turn(s) after passing through"
            elif g.key == "fear":
                effect = "fear: run back 120' unless save vs. magic"
            elif g.key == "sleep":
                effect = f"sleep: the party sleeps {self.r(6, 'turns asleep', 2)} turns"
            elif g.key == "strength":
                effect = (
                    f"strength: +{self.r(6, 'points of strength')} to all fighters for "
                    f"{self.r(10, 'hours')} hour(s)"
                )
            elif g.key == "sickness":
                effect = "sickness: return to the surface immediately"
            else:
                effect = "poison: killed unless save vs. poison"
            text = f"Gas covering the next 60' (the party must breathe it to continue): {effect}"
            if w:
                self.gas.append(rect(w.pos, w.h, 60, w.w))
        elif k == "falling":
            if self.r(2, "which (1 = door falls, 2 = ceiling stone) [my call]") == 1:
                text = f"Door falls outward: {self.r(10, 'damage')} h.p. (a rolled example)"
            else:
                text = f"Stone falls from the ceiling: {self.r(10, 'damage', 2)} h.p. unless save vs. petrification (a rolled example)"
        elif k == "illusion_wall":
            n = self.r(
                20,
                "what the illusionary wall hides (1-6 pit, 7-10 chute, 11-20 chamber with monster and treasure)",
            )
            if n <= 6:
                text = "Illusionary wall concealing a pit (10' deep, 3 in 6 to fall in)"
            elif n <= 10:
                text = "Illusionary wall concealing a chute down 1 level"
            elif w:
                side = (
                    1
                    if self.r(
                        2,
                        "which side the hidden chamber is on (1 = left, 2 = right) [my call]",
                    )
                    == 1
                    else -1
                )
                out = w.h + 90 * side
                p = add(w.pos, mul(unit(out), w.w / 2.0))
                self.say(
                    "  A chamber with monster and treasure lies behind an illusionary wall."
                )
                r2 = self.build_room(
                    p, out, "chamber", {w.area.id}, force_contents=TABLE_V_F.lookup(16)
                )
                if r2:
                    self.doors.append(Door(p, out, "illusion"))
                    return
                text = "Illusionary wall concealing a chamber with monster and treasure (no room on the map)"
            else:
                text = "Illusionary wall concealing a chamber with monster and treasure (not placed)"
        elif k == "chute":
            text = "Chute down 1 level (cannot be ascended in any manner)"
        elif k in ("elevator1", "elevator2", "elevator5"):
            pass
        else:
            text = row.text
        if text is None:
            text = "Elevator room (descends); no room for it on the map"
        n = self.mark(pos, "T", text)
        self.say(f"  Marked as T{n}: {text}.")
        if area:
            self.note(area, f"Trick/trap T{n}: {text}")

    # ------------------------------------------------------------------ stairs
    def do_stairs(self, w):
        row = TABLE_VI.roll(self)
        k = row.key
        here = self.loc(w.pos)
        if k.startswith(("chimney", "trapdoor")):
            glyph = "C" if k.startswith("chimney") else "D"
            nice = row.text.split(";")[0].replace("is a ", "")
            self.mark(w.pos, glyph, nice)
            w.advance = 30
            return
        if k in ("down1", "down2", "down3"):
            n = self.r(20, f"a door closing egress for the day ({row.data} in 20)")
            closed = n <= row.data
            self.say(
                "  A door closes egress for the day!"
                if closed
                else "  No door closes the egress."
            )
            self.stairs_poly(
                w,
                f"stairs down {row.data}" + (" (door closes egress)" if closed else ""),
                "down",
            )
            w.done = True
        elif k == "up1":
            self.stairs_poly(w, "stairs up 1 level", "up")
            w.done = True
        elif k in ("up_dead", "down_dead"):
            chute = self.r(6, "a chute (1 in 6)") == 1
            lv = 2 if k == "up_dead" else 1
            self.say(
                f"  A hidden chute down {lv} level(s) is there!"
                if chute
                else "  No chute; it really is a dead end."
            )
            self.stairs_poly(
                w,
                ("stairs up, dead end" if k == "up_dead" else "stairs down, dead end")
                + (f"; hidden chute down {lv} level(s)" if chute else ""),
                "up" if k == "up_dead" else "down",
            )
            w.done = True
        else:  # up_down: stairs then a chamber
            ok = self.stairs_poly(w, "stairs up 1 then down 2 (net down 1)", "down")
            if ok:
                allowed = {w.area.id, self.next_id - 1}
                self.build_room(
                    w.pos, w.h, "chamber", allowed, open_ids=[self.next_id - 1]
                )
            w.done = True

    def stairs_poly(self, w, text, direction):
        length = 20.0 if direction == "down" and "down" in text else 10.0
        poly = rect(w.pos, w.h, length, w.w)
        a = self.new_area("stairs", text)
        if not self.fits([poly], {w.area.id}):
            self.say(
                f"  There is no room to draw the stairs, so they are only noted: {text}."
            )
            self.mark(w.pos, "S", text)
            self.next_id -= 1
            del self.areas[a.id]
            return False
        self.commit(a, [poly])
        self.connect(w.area.id, a.id)
        self.stairs.append(
            dict(pos=w.pos, h=w.h, length=length, width=w.w, direction=direction)
        )
        self.mark(w.pos, "S", text)
        w.pos = add(w.pos, mul(unit(w.h), length))
        return True

    # ------------------------------------------------------------------ starting areas
    def setup_start(self, start):
        cx = (int(self.W / 20)) * 10 + 5.0
        cy = (int(self.H / 20)) * 10.0
        if start == "random":
            n = self.r(
                6,
                "the starting area (1-5 = the pre-drawn starter areas, 6 = go straight to TABLE V)",
            )
            start = str(n) if n <= 5 else "room"
        if start == "room":
            self.say(
                "Starting with a room: the stairway down from the level above leads to a room, so go to TABLE V."
            )
            P = (cx, cy - 20)
            self.origin = P
            a = self.new_area("stairs", "stairway down to the level (arrival)")
            poly = rect((cx, cy - 20), 90, 20, 10)
            self.commit(a, [poly])
            self.stairs.append(
                dict(pos=(cx, cy - 20), h=90, length=20.0, width=10, direction="start")
            )
            self.build_room((cx, cy), 90, "room", {a.id}, open_ids=[a.id])
        else:
            self.say(
                f"Starting with starter area {start} (as drawn on the 'Start Areas for Random Dungeon' sheet)."
            )
            self.build_start_area(int(start), cx, cy)

    def build_start_area(self, n, cx, cy):
        spec = STARTS[n]
        sx0, sy0, sx1, sy1 = spec["stairs"]
        xs = [x for item in spec["items"] for x, y in item[2]] + [sx0, sx1]
        ys = [y for item in spec["items"] for x, y in item[2]] + [sy0, sy1]
        ox = round((self.W / 2 - (min(xs) + max(xs)) / 2 * 10) / 10) * 10.0
        oy = round((self.H / 2 - (min(ys) + max(ys)) / 2 * 10) / 10) * 10.0
        conv = lambda p: (ox + p[0] * 10, oy + p[1] * 10)
        self.origin = conv((spec["stairs"][0] + 0.5, spec["stairs"][1]))
        ids = []
        sa = self.new_area("stairs", "stairway down to the level (arrival)")
        x0, y0, x1, y1 = spec["stairs"]
        self.commit(
            sa, [[conv((x0, y0)), conv((x1, y0)), conv((x1, y1)), conv((x0, y1))]]
        )
        self.stairs.append(
            dict(
                pos=conv(((x0 + x1) / 2, y0)),
                h=90,
                length=(y1 - y0) * 10.0,
                width=(x1 - x0) * 10.0,
                direction="start",
            )
        )
        self.origin = conv(((x0 + x1) / 2, y1))
        ids.append(sa.id)
        made = []
        for kind, name, pts in spec["items"]:
            a = self.new_area(kind, name)
            if kind in ("room", "chamber"):
                self.number(a)
            self.commit(a, [[conv(p) for p in pts]])
            made.append((a, pts))
        # open connections between touching pieces
        allobjs = [
            (sa, spec["stairs"] and [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        ] + made
        for i, (a, pa) in enumerate(allobjs):
            for b, pb in allobjs[i + 1 :]:
                if self.touch(pa, pb):
                    self.connect(a.id, b.id)
        ids += [a.id for a, _ in made]
        for a, _ in made:
            self.note(a, "Starting area (left empty)") if a.label else None

        def pieces_at(x, y):
            """Ids of the starter pieces whose outline contains (x, y): the only things a door or passage there
            may touch."""
            return {
                piece.id
                for piece, pts in allobjs
                if (
                    min(q[0] for q in pts) - 1e-6 <= x <= max(q[0] for q in pts) + 1e-6
                    and min(q[1] for q in pts) - 1e-6
                    <= y
                    <= max(q[1] for q in pts) + 1e-6
                )
            }

        for x, y, hd in spec["doors"]:
            p = conv((x, y))
            self.say(
                f"  A door at {self.loc(p)} facing {compass(hd)}; rolling for what lies beyond it."
            )
            self.beyond_door(p, hd, hd, pieces_at(x, y), "ahead")
        for x, y, hd in spec["ends"]:
            p = conv((x, y))
            here = pieces_at(x, y)
            nw = self.spawn(
                p,
                hd,
                10,
                here,
                f"passage leaving the starting area (heading {compass(hd)})",
            )
            for (
                pid
            ) in (
                here
            ):  # it continues the corridor/room it leaves from: no wall between them
                self.connect(pid, nw.area.id)
        self.say("")

    @staticmethod
    def touch(pa, pb):
        def bb(p):
            return (
                min(x for x, y in p),
                min(y for x, y in p),
                max(x for x, y in p),
                max(y for x, y in p),
            )

        a, b = bb(pa), bb(pb)
        return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]

    # ------------------------------------------------------------------ integrity check
    def describe(self, aid):
        a = self.areas[aid]
        return f"area {a.label}" if a.label else f"passage/stairs #{aid} ({a.name})"

    def validate(self, res=1.0, min_area=8.0):
        """Independent overlap check on a fine (1') raster, separate from the placement checks.  Two areas may
        share cells only if they are deliberately joined (an open connection, or a child passage that was allowed
        to start inside its parent).  Anything else is a bug: a room drawn on another room, a passage through a
        chamber, and so on."""
        H, W = int(self.H / res), int(self.W / res)
        fine = np.zeros((H, W), dtype=np.int32)
        pairs = collections.Counter()
        for aid in sorted(self.areas):
            for poly in self.areas[aid].polys:
                xs = [p[0] / res for p in poly]
                ys = [p[1] / res for p in poly]
                i0, i1 = max(0, int(math.floor(min(xs)))), min(
                    W, int(math.ceil(max(xs)))
                )
                j0, j1 = max(0, int(math.floor(min(ys)))), min(
                    H, int(math.ceil(max(ys)))
                )
                if i1 <= i0 or j1 <= j0:
                    continue
                X, Y = np.meshgrid(
                    (np.arange(i0, i1) + 0.5) + JX / res,
                    (np.arange(j0, j1) + 0.5) + JY / res,
                )
                inside = pip(X, Y, list(zip(xs, ys)))
                sub = fine[j0:j1, i0:i1]
                vals, counts = np.unique(sub[inside], return_counts=True)
                for v, c in zip(vals, counts):
                    if v != 0 and v != aid:
                        pairs[(min(int(v), aid), max(int(v), aid))] += int(c)
                sub[inside & (sub == 0)] = aid
        self.overlaps = []
        for (p, q), c in sorted(pairs.items()):
            if (p, q) in self.open_pairs:
                continue
            if (
                c * res * res < min_area
            ):  # ignore 1-2 sq. ft. rasterisation slivers at junction corners
                continue
            # Overlapping and not joined: either a real overlap (not even "allowed"), or a deliberate junction
            # overlap that was never marked open -- which the renderer would draw as a spurious wall.
            self.overlaps.append((p, q, c * res * res))
        return self.overlaps

    # ------------------------------------------------------------------ the side record
    def side_record_text(self):
        out = ["SIDE RECORD (monsters, treasure, tricks and traps)", ""]
        for a in sorted(
            self.areas.values(), key=lambda a: (a.label is None, a.label or 0)
        ):
            if a.label and a.notes:
                out.append(f"Area {a.label} ({a.name}):")
                out += [f"   - {t}" for t in a.notes]
        out.append("")
        out.append("Map markers:")
        for m in self.markers:
            out.append(f"   - {m.glyph}{m.num} at {self.loc(m.pos)}: {m.text}")
        # terrain that is drawn on the map but belongs to a passage, not to a numbered room
        out.append("")
        out.append(
            "Streams, rivers and chasms (light-blue/dark bands across a passage; positions are in feet "
            "east/north of the arrival stairs):"
        )
        crossings = [w for w in self.water if w["kind"] in ("stream", "river", "chasm")]
        for w in crossings:
            out.append(
                f"   - {w['kind'].capitalize()}, {w['length']}' wide, crossing the {w['where']} "
                f"at {self.loc(w['pos'])}: {w['detail']}"
            )
        if not crossings:
            out.append("   - none")
        out.append("")
        out.append("Special passages:")
        styles = {
            "col_center": "columns down the centre",
            "col_double": "a double row of columns",
            "gallery": "columns supporting 10'-wide upper galleries 20' above",
        }
        found = False
        for a in sorted(self.areas.values(), key=lambda a: a.id):
            seen = {(sg["style"], sg["width"]) for sg in a.segments if sg["style"]}
            for style, width in sorted(seen):
                found = True
                out.append(f"   - {a.name}: {width:g}' wide with {styles[style]}")
        if not found:
            out.append("   - none")
        return "\n".join(out)


# --------------------------------------------------------------------------- starter areas
# Coordinates are in 10' squares; (0,0) is the lower-left corner of the arrival stairs' *room* column,
# y grows toward the top of the sheet.  Transcribed (approximately) from the 'Start Areas' drawing.
def R_(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


STARTS = {
    1: dict(
        stairs=(1, -2, 2, 0),
        items=[
            ("room", "central room", R_(0, 0, 3, 3)),
            ("passage", "passage north", R_(1, 3, 2, 5)),
            ("passage", "cross corridor", R_(-7, 1, 10, 2)),
            ("room", "left room", R_(-5, -3, -2, 3)),
            ("room", "right room", R_(5, -3, 8, 3)),
        ],
        doors=[(-3.5, 3, 90), (6.5, 3, 90)],
        ends=[
            (-7, 1.5, 180),
            (10, 1.5, 0),
            (1.5, 5, 90),
            (-4.5, -3, 225),
            (6.5, -3, 315),
        ],
    ),
    2: dict(
        stairs=(0, -2, 1, 0),
        items=[
            ("room", "central room", R_(0, 0, 2, 4)),
            ("passage", "cross corridor", R_(-7, 1, 8, 2)),
            ("passage", "left side corridor", R_(-4, -1, -3, 5)),
            ("passage", "right side corridor", R_(5, -1, 6, 5)),
        ],
        doors=[(0.5, 4, 90), (-7, 1.5, 180), (8, 1.5, 0)],
        ends=[(-3.5, 5, 90), (5.5, 5, 90), (-3.5, -1, 270), (5.5, -1, 270)],
    ),
    3: dict(
        stairs=(0, -2, 1, 0),
        items=[
            ("passage", "cross corridor", R_(-4, 0, 5, 1)),
            ("room", "central room", R_(0, 1, 2, 5)),
        ],
        doors=[(0.5, 5, 90), (1.5, 5, 90), (2, 3.5, 0)],
        ends=[(-4, 0.5, 180), (5, 0.5, 0), (0, 4, 135), (2, 4, 45)],
    ),
    4: dict(
        stairs=(1, -2, 2, 0),
        items=[("room", "start room", R_(0, 0, 3, 5))],
        doors=[(1.5, 5, 90), (0, 3.5, 180), (0, 1.5, 180), (3, 3.5, 0), (3, 1.5, 0)],
        ends=[],
    ),
    5: dict(
        stairs=(0, -2, 1, 0),
        items=[
            ("room", "trapezoid room", [(0, 0), (1, 0), (3.5, 4), (-2.5, 4)]),
            ("passage", "cross corridor", R_(-7, 1, 8, 2)),
            ("passage", "left stub", R_(-5, -1, -4, 1)),
            ("passage", "right stub", R_(4, -1, 5, 1)),
            ("passage", "long passage north", R_(0, 4, 1, 10)),
            ("room", "forked chamber", [(0, 10), (1, 10), (3, 12), (-2, 12)]),
        ],
        doors=[(-1.5, 4, 90), (2.5, 4, 90)],
        ends=[
            (-7, 1.5, 180),
            (8, 1.5, 0),
            (-4.5, -1, 270),
            (4.5, -1, 270),
            (-1, 12, 90),
            (2, 12, 90),
        ],
    ),
}
