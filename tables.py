"""
Appendix A: Random Dungeon Generation -- the tables, transcribed from the
 Dungeon Master's Guide.

Every table is a set of rows.  Rolling on a table prints a sentence of the form

    Rolling on TABLE I: PERIODIC CHECK. The d20 came up 10, which opens a side passage ...

The `text` of each row is the clause that follows "which".  `key` is what the
generator dispatches on and `data` carries numbers (sizes, angles, widths).
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Row:
    lo: int
    hi: int
    key: str
    text: str
    data: Any = None


class Table:
    def __init__(self, name, sides, rows):
        self.name = name
        self.sides = sides  # 20 for d20, 100 for d%
        self.rows = rows
        # sanity check: rows must tile 1..sides exactly
        covered = sorted(n for r in rows for n in range(r.lo, r.hi + 1))
        assert covered == list(range(1, sides + 1)), f"{name} does not tile 1..{sides}"

    def die_name(self):
        return "d%" if self.sides == 100 else f"d{self.sides}"

    def lookup(self, n):
        for r in self.rows:
            if r.lo <= n <= r.hi:
                return r
        raise ValueError(n)

    def roll(self, ctx, why=None):
        n = ctx.d(self.sides, self.name)
        row = self.lookup(n)
        shown = "00" if (self.sides == 100 and n == 100) else str(n)
        ctx.say(
            f"Rolling on {self.name}{' (' + why + ')' if why else ''}. "
            f"The {self.die_name()} came up {shown}, which {row.text}."
        )
        return row


R = Row

# --------------------------------------------------------------------------- I
TABLE_I = Table(
    "TABLE I: PERIODIC CHECK",
    20,
    [
        R(
            1,
            2,
            "straight",
            "means the passage continues straight ahead; check again in 60'",
        ),
        R(3, 5, "door", "puts a door in the passage (go to TABLE II)"),
        R(
            6,
            10,
            "side",
            "opens a side passage (go to TABLE III); the main passage continues, check again in 30'",
        ),
        R(
            11,
            13,
            "turn",
            "makes the passage turn (TABLE IV; width on TABLE III.A); check again in 30'",
        ),
        R(
            14,
            16,
            "chamber",
            "opens into a chamber (go to TABLE V); check again 30' after leaving it",
        ),
        R(17, 17, "stairs", "puts a staircase in the passage (go to TABLE VI)"),
        R(
            18,
            18,
            "dead_end",
            "ends the passage in a dead end (walls left, right and ahead can be checked for secret doors)",
        ),
        R(
            19,
            19,
            "trap",
            "is a trick/trap (go to TABLE VII); the passage continues, check again in 30'",
        ),
        R(
            20,
            20,
            "wandering",
            "is a wandering monster; check again immediately to see what lies ahead",
        ),
    ],
)

# -------------------------------------------------------------------------- II
TABLE_II_LOC = Table(
    "TABLE II: DOORS -- location of door",
    20,
    [
        R(1, 6, "left", "puts the door in the left wall"),
        R(7, 12, "right", "puts the door in the right wall"),
        R(13, 20, "ahead", "puts the door straight ahead"),
    ],
)
TABLE_II_BEYOND = Table(
    "TABLE II: DOORS -- space beyond door",
    20,
    [
        R(
            1,
            4,
            "parallel",
            "puts a parallel passage (extends 30' in both directions) behind a side door, or a 10' x 10' room behind a door straight ahead",
        ),
        R(5, 8, "straight", "puts a passage straight ahead beyond the door"),
        R(9, 9, "diag_ahead", "puts a passage going 45 degrees ahead beyond the door"),
        R(
            10,
            10,
            "diag_behind",
            "puts a passage going 45 degrees behind beyond the door",
        ),
        R(11, 18, "room", "puts a room beyond the door (go to TABLE V)"),
        R(19, 20, "chamber", "puts a chamber beyond the door (go to TABLE V)"),
    ],
)

# ------------------------------------------------------------------------- III
TABLE_III = Table(
    "TABLE III: SIDE PASSAGES",
    20,
    [
        R(1, 2, "L90", "makes a side passage branching left 90 degrees", 90),
        R(3, 4, "R90", "makes a side passage branching right 90 degrees", -90),
        R(5, 5, "L45", "makes a side passage branching left 45 degrees ahead", 45),
        R(6, 6, "R45", "makes a side passage branching right 45 degrees ahead", -45),
        R(
            7,
            7,
            "L135",
            "makes a side passage branching left 45 degrees behind (left 135 degrees)",
            135,
        ),
        R(
            8,
            8,
            "R135",
            "makes a side passage branching right 45 degrees behind (right 135 degrees)",
            -135,
        ),
        R(9, 9, "Lcurve", "makes a side passage that curves left 45 degrees ahead", 45),
        R(
            10,
            10,
            "Rcurve",
            "makes a side passage that curves right 45 degrees ahead",
            -45,
        ),
        R(11, 13, "T", "makes the passage 'T' (it ends, branching left and right)"),
        R(
            14,
            15,
            "Y",
            "makes the passage 'Y' (it ends, branching 45 degrees left and right)",
        ),
        R(16, 19, "four_way", "makes a four-way intersection"),
        R(
            20,
            20,
            "X",
            "makes the passage 'X' (two diagonals cross, and the present passage forms a fifth arm)",
        ),
    ],
)

TABLE_III_A = Table(
    "TABLE III.A: PASSAGE WIDTH",
    20,
    [
        R(1, 12, "w10", "makes the passage 10' wide", 10),
        R(13, 16, "w20", "makes the passage 20' wide", 20),
        R(17, 17, "w30", "makes the passage 30' wide", 30),
        R(18, 18, "w5", "makes the passage 5' wide", 5),
        R(19, 20, "special", "makes it a SPECIAL PASSAGE (go to TABLE III.B)"),
    ],
)

# width/style/hazard for special passages.  hazard = (kind, length ft)
TABLE_III_B = Table(
    "TABLE III.B: SPECIAL PASSAGE",
    20,
    [
        R(
            1,
            4,
            "col_center",
            "makes a 40' passage with columns down the center",
            dict(width=40, style="col_center"),
        ),
        R(
            5,
            7,
            "col_double40",
            "makes a 40' passage with a double row of columns",
            dict(width=40, style="col_double"),
        ),
        R(
            8,
            10,
            "col_double50",
            "makes a 50' passage with a double row of columns",
            dict(width=50, style="col_double"),
        ),
        R(
            11,
            12,
            "gallery",
            "makes a 50' passage with columns 10' right and left supporting 10' wide upper galleries 20' above",
            dict(width=50, style="gallery"),
        ),
        R(
            13,
            15,
            "stream",
            "makes a passage crossed by a 10' stream",
            dict(width=20, style=None, hazard=("stream", 10)),
        ),
        R(
            16,
            17,
            "river20",
            "makes a passage crossed by a 20' river",
            dict(width=20, style=None, hazard=("river", 20)),
        ),
        R(
            18,
            18,
            "river40",
            "makes a passage crossed by a 40' river",
            dict(width=20, style=None, hazard=("river", 40)),
        ),
        R(
            19,
            19,
            "river60",
            "makes a passage crossed by a 60' river",
            dict(width=20, style=None, hazard=("river", 60)),
        ),
        R(
            20,
            20,
            "chasm",
            "makes a 20' passage crossed by a chasm",
            dict(width=20, style=None, hazard=("chasm", 20)),
        ),
    ],
)

# -------------------------------------------------------------------------- IV
TABLE_IV = Table(
    "TABLE IV: TURNS",
    20,
    [
        R(1, 8, "L90", "turns the passage left 90 degrees", 90),
        R(9, 9, "L45", "turns the passage left 45 degrees ahead", 45),
        R(
            10,
            10,
            "L135",
            "turns the passage left 45 degrees behind (left 135 degrees)",
            135,
        ),
        R(11, 18, "R90", "turns the passage right 90 degrees", -90),
        R(19, 19, "R45", "turns the passage right 45 degrees ahead", -45),
        R(
            20,
            20,
            "R135",
            "turns the passage right 45 degrees behind (right 135 degrees)",
            -135,
        ),
    ],
)

# --------------------------------------------------------------------------- V
# data = (shape, across, deep) in feet ('unusual' has no size here)
TABLE_V_CHAMBER = Table(
    "TABLE V: CHAMBERS AND ROOMS -- chamber column",
    20,
    [
        R(1, 2, "sq20", "makes a square 20' x 20' chamber", ("square", 20, 20)),
        R(3, 4, "sq20", "makes a square 20' x 20' chamber", ("square", 20, 20)),
        R(5, 6, "sq30", "makes a square 30' x 30' chamber", ("square", 30, 30)),
        R(7, 8, "sq40", "makes a square 40' x 40' chamber", ("square", 40, 40)),
        R(9, 10, "rect2030", "makes a rectangular 20' x 30' chamber", ("rect", 20, 30)),
        R(
            11,
            13,
            "rect2030",
            "makes a rectangular 20' x 30' chamber",
            ("rect", 20, 30),
        ),
        R(
            14,
            15,
            "rect3050",
            "makes a rectangular 30' x 50' chamber",
            ("rect", 30, 50),
        ),
        R(
            16,
            17,
            "rect4060",
            "makes a rectangular 40' x 60' chamber",
            ("rect", 40, 60),
        ),
        R(
            18,
            20,
            "unusual",
            "makes a chamber of unusual shape and size (see TABLE V.A and V.B)",
            ("unusual", 0, 0),
        ),
    ],
)
TABLE_V_ROOM = Table(
    "TABLE V: CHAMBERS AND ROOMS -- room column",
    20,
    [
        R(1, 2, "sq10", "makes a square 10' x 10' room", ("square", 10, 10)),
        R(3, 4, "sq20", "makes a square 20' x 20' room", ("square", 20, 20)),
        R(5, 6, "sq30", "makes a square 30' x 30' room", ("square", 30, 30)),
        R(7, 8, "sq40", "makes a square 40' x 40' room", ("square", 40, 40)),
        R(9, 10, "rect1020", "makes a rectangular 10' x 20' room", ("rect", 10, 20)),
        R(11, 13, "rect2030", "makes a rectangular 20' x 30' room", ("rect", 20, 30)),
        R(14, 15, "rect2040", "makes a rectangular 20' x 40' room", ("rect", 20, 40)),
        R(16, 17, "rect3040", "makes a rectangular 30' x 40' room", ("rect", 30, 40)),
        R(
            18,
            20,
            "unusual",
            "makes a room of unusual shape and size (see TABLE V.A and V.B)",
            ("unusual", 0, 0),
        ),
    ],
)

TABLE_V_A = Table(
    "TABLE V.A: UNUSUAL SHAPE",
    20,
    [
        R(1, 5, "circle", "makes it circular"),
        R(6, 8, "triangle", "makes it triangular"),
        R(9, 11, "trapezoid", "makes it trapezoidal"),
        R(
            12,
            13,
            "odd",
            "makes it odd-shaped (I'll draw an L-shape that fits the map)",
        ),
        R(14, 15, "oval", "makes it oval"),
        R(16, 17, "hex", "makes it hexagonal"),
        R(18, 19, "oct", "makes it octagonal"),
        R(20, 20, "cave", "makes it a cave (go to TABLE VIII)"),
    ],
)

TABLE_V_B = Table(
    "TABLE V.B: UNUSUAL SIZE",
    20,
    [
        R(1, 3, "a500", "makes it about 500 sq. ft.", 500),
        R(4, 6, "a900", "makes it about 900 sq. ft.", 900),
        R(7, 8, "a1300", "makes it about 1,300 sq. ft.", 1300),
        R(9, 10, "a2000", "makes it about 2,000 sq. ft.", 2000),
        R(11, 12, "a2700", "makes it about 2,700 sq. ft.", 2700),
        R(13, 14, "a3400", "makes it about 3,400 sq. ft.", 3400),
        R(
            15,
            20,
            "again",
            "says to roll again and add the result to the 2,000 sq. ft. result (doubling that base if it happens again)",
        ),
    ],
)

# V.C: (lo, hi, threshold, exits if <= threshold, exits if > threshold)  ("d4" = roll d4)
TABLE_V_C_ROWS = [
    (1, 3, 600, 1, 2),
    (4, 6, 600, 2, 3),
    (7, 9, 600, 3, 4),
    (10, 12, 1200, 0, 1),
    (13, 15, 1600, 0, 1),
    (16, 18, None, "d4", "d4"),
    (19, 20, None, "one", "one"),
]

TABLE_V_D = Table(
    "TABLE V.D: EXIT LOCATION",
    20,
    [
        R(1, 7, "opposite", "puts the exit in the opposite wall"),
        R(8, 12, "left", "puts the exit in the left wall"),
        R(13, 17, "right", "puts the exit in the right wall"),
        R(18, 20, "same", "puts the exit in the same wall the party entered by"),
    ],
)
TABLE_V_D_MAPPED = Table(
    "TABLE V.D footnote: exit into already-mapped space",
    20,
    [
        R(1, 5, "secret", "turns the exit into a secret door"),
        R(6, 10, "oneway", "turns the exit into a one-way door"),
        R(11, 20, "reverse", "puts the exit in the opposite direction instead"),
    ],
)
TABLE_V_E = Table(
    "TABLE V.E: EXIT DIRECTION",
    20,
    [
        R(1, 16, "straight", "sends the exit straight ahead", 0),
        R(17, 18, "left45", "sends the exit off 45 degrees left", 45),
        R(19, 20, "right45", "sends the exit off 45 degrees right", -45),
    ],
)

TABLE_V_F = Table(
    "TABLE V.F: CHAMBER OR ROOM CONTENTS",
    20,
    [
        R(1, 12, "empty", "means the space is empty"),
        R(
            13,
            14,
            "monster",
            "means a monster only (Appendix C, Dungeon Encounter Matrix)",
        ),
        R(15, 17, "monster_treasure", "means a monster and treasure (see TABLE V.G)"),
        R(18, 18, "special", "means something special, or a stairway (sub-roll)"),
        R(19, 19, "trap", "means a trick/trap (see TABLE VII)"),
        R(20, 20, "treasure", "means treasure (see TABLE V.G)"),
    ],
)
TABLE_V_F_SPECIAL = Table(
    "TABLE V.F footnote: special / stairway",
    20,
    [
        R(1, 5, "up1", "is a stairway up 1 level"),
        R(
            6,
            6,
            "special",
            "is something special -- the table gives no stairway here, so it is the GM's call",
        ),
        R(7, 8, "up2", "is a stairway up 2 levels"),
        R(9, 14, "down1", "is a stairway down 1 level"),
        R(15, 19, "down2", "is a stairway down 2 levels"),
        R(
            20,
            20,
            "down3",
            "is a stairway down 3 levels (2 flights of stairs and a slanting passageway)",
        ),
    ],
)

TABLE_V_G = Table(
    "TABLE V.G: TREASURE",
    100,
    [
        R(1, 25, "cp", "is 1,000 copper pieces/level", ("copper pieces", 1000)),
        R(26, 50, "sp", "is 1,000 silver pieces/level", ("silver pieces", 1000)),
        R(51, 65, "ep", "is 750 electrum pieces/level", ("electrum pieces", 750)),
        R(66, 80, "gp", "is 250 gold pieces/level", ("gold pieces", 250)),
        R(81, 90, "pp", "is 100 platinum pieces/level", ("platinum pieces", 100)),
        R(91, 94, "gems", "is 1-4 gems/level"),
        R(95, 97, "jewelry", "is 1 piece of jewelry/level"),
        R(98, 100, "magic", "is a magic item (roll once on the Magic Items Table)"),
    ],
)
TABLE_V_H = Table(
    "TABLE V.H: TREASURE IS CONTAINED IN",
    20,
    [
        R(1, 2, "bags", "puts the treasure in bags"),
        R(3, 4, "sacks", "puts the treasure in sacks"),
        R(5, 6, "coffers", "puts the treasure in small coffers"),
        R(7, 8, "chests", "puts the treasure in chests"),
        R(9, 10, "huge", "puts the treasure in huge chests"),
        R(11, 12, "jars", "puts the treasure in pottery jars"),
        R(13, 14, "urns", "puts the treasure in metal urns"),
        R(15, 16, "stone", "puts the treasure in stone containers"),
        R(17, 18, "trunks", "puts the treasure in iron trunks"),
        R(19, 20, "loose", "leaves the treasure loose"),
    ],
)
TABLE_V_I = Table(
    "TABLE V.I: TREASURE IS GUARDED BY",
    20,
    [
        R(1, 2, "contact_container", "guards it with contact poison on the container"),
        R(3, 4, "contact_treasure", "guards it with contact poison on the treasure"),
        R(5, 6, "needle_lock", "guards it with poisoned needles in the lock"),
        R(7, 7, "needle_handle", "guards it with poisoned needles in the handles"),
        R(
            8,
            8,
            "darts_front",
            "guards it with spring darts firing from the front of the container",
        ),
        R(
            9,
            9,
            "darts_top",
            "guards it with spring darts firing up from the top of the container",
        ),
        R(
            10,
            10,
            "darts_bottom",
            "guards it with spring darts firing up from the inside bottom of the container",
        ),
        R(11, 12, "blade", "guards it with a blade scything across the inside"),
        R(
            13,
            13,
            "insects",
            "guards it with poisonous insects or reptiles living inside the container",
        ),
        R(14, 14, "gas", "guards it with gas released by opening the container"),
        R(
            15,
            15,
            "trapdoor_front",
            "guards it with a trapdoor opening in front of the container",
        ),
        R(
            16,
            16,
            "trapdoor_6",
            "guards it with a trapdoor opening 6' in front of the container",
        ),
        R(
            17,
            17,
            "block",
            "guards it with a stone block dropping in front of the container",
        ),
        R(
            18,
            18,
            "spears",
            "guards it with spears released from the walls when the container is opened",
        ),
        R(19, 19, "runes", "guards it with explosive runes"),
        R(20, 20, "symbol", "guards it with a symbol"),
    ],
)
TABLE_V_J = Table(
    "TABLE V.J: TREASURE IS HIDDEN BY/IN",
    20,
    [
        R(1, 3, "invis", "hides the treasure with invisibility"),
        R(
            4,
            5,
            "illusion",
            "hides the treasure with an illusion (to change or hide its appearance)",
        ),
        R(6, 6, "under", "hides the treasure in a secret space under the container"),
        R(
            7,
            8,
            "compartment",
            "hides the treasure in a secret compartment in the container",
        ),
        R(9, 9, "plain", "hides the treasure inside an ordinary item in plain view"),
        R(10, 10, "disguised", "disguises the treasure to appear as something else"),
        R(11, 11, "trash", "hides the treasure under a heap of trash/dung"),
        R(12, 13, "floor", "hides the treasure under a loose stone in the floor"),
        R(14, 15, "wall", "hides the treasure behind a loose stone in the wall"),
        R(16, 20, "secret_room", "hides the treasure in a secret room nearby"),
    ],
)

# -------------------------------------------------------------------------- VI
TABLE_VI = Table(
    "TABLE VI: STAIRS",
    20,
    [
        R(
            1,
            5,
            "down1",
            "is a stairway down 1 level (1 in 20 has a door which closes egress for the day)",
            1,
        ),
        R(
            6,
            6,
            "down2",
            "is a stairway down 2 levels (2 in 20 has a door which closes egress for the day)",
            2,
        ),
        R(
            7,
            7,
            "down3",
            "is a stairway down 3 levels (3 in 20 has a door which closes egress for the day)",
            3,
        ),
        R(8, 8, "up1", "is a stairway up 1 level"),
        R(
            9,
            9,
            "up_dead",
            "is a stairway up to a dead end (1 in 6 chance of a chute down 2 levels)",
        ),
        R(
            10,
            10,
            "down_dead",
            "is a stairway down to a dead end (1 in 6 chance of a chute down 1 level)",
        ),
        R(
            11,
            11,
            "chimney_up1",
            "is a chimney up 1 level; the passage continues, check again in 30'",
        ),
        R(
            12,
            12,
            "chimney_up2",
            "is a chimney up 2 levels; the passage continues, check again in 30'",
        ),
        R(
            13,
            13,
            "chimney_down2",
            "is a chimney down 2 levels; the passage continues, check again in 30'",
        ),
        R(
            14,
            16,
            "trapdoor1",
            "is a trap door down 1 level; the passage continues, check again in 30'",
        ),
        R(
            17,
            17,
            "trapdoor2",
            "is a trap door down 2 levels; the passage continues, check again in 30'",
        ),
        R(
            18,
            20,
            "up_down",
            "is up 1 then down 2 (total down 1), with a chamber at the end (roll on TABLE V)",
        ),
    ],
)

# ------------------------------------------------------------------------- VII
TABLE_VII = Table(
    "TABLE VII: TRICK/TRAP",
    20,
    [
        R(1, 5, "secret_door", "is a secret door (unless unlocated)"),
        R(6, 7, "pit", "is a pit, 10' deep, 3 in 6 to fall in"),
        R(8, 8, "pit_spikes", "is a pit 10' deep with spikes, 3 in 6 to fall in"),
        R(
            9,
            9,
            "elevator1",
            "is a 20' x 20' elevator room which descends 1 level and will not ascend for 30 turns",
        ),
        R(
            10,
            10,
            "elevator2",
            "is a 20' x 20' elevator room which descends 2 levels and will not ascend for 30 turns",
        ),
        R(
            11,
            11,
            "elevator5",
            "is a 20' x 20' elevator room which descends 2-5 levels (1 on entering, +1 per failed door attempt) and will not ascend for 60 turns",
        ),
        R(
            12,
            12,
            "slide_wall",
            "is a wall 10' behind that slides across the passage, blocking it for 40-60 turns",
        ),
        R(
            13,
            13,
            "oil",
            "is oil pouring on a random person from a hole in the ceiling, followed by a flaming cinder (2-12 h.p. unless a save vs. magic is made: then 1-3)",
        ),
        R(
            14,
            14,
            "pit_crush",
            "is a 10' deep pit (3 in 6 to fall in) whose walls move together to crush victims in 2-5 rounds",
        ),
        R(15, 15, "arrows", "is an arrow trap, 1-3 arrows, 1 in 20 poisoned"),
        R(16, 16, "spears", "is a spear trap, 1-3 spears, 1 in 20 poisoned"),
        R(
            17,
            17,
            "gas",
            "is gas: the party has detected it but must breathe it to continue along the corridor, which it covers for 60' ahead",
        ),
        R(
            18,
            18,
            "falling",
            "is a door falling outward (1-10 h.p.) or stone falling from the ceiling (2-20 h.p.), save vs. petrification",
        ),
        R(
            19,
            19,
            "illusion_wall",
            "is an illusionary wall concealing a pit (1-6), a chute (7-10) or a chamber with monster and treasure (11-20)",
        ),
        R(
            20,
            20,
            "chute",
            "is a chute down 1 level (cannot be ascended in any manner)",
        ),
    ],
)

TABLE_VII_A = Table(
    "TABLE VII.A: GAS SUB-TABLE",
    20,
    [
        R(1, 7, "obscure", "only obscures vision when passing through"),
        R(8, 9, "blind", "blinds for 1-6 turns after passing through"),
        R(
            10,
            12,
            "fear",
            "is fear: run back 120' unless a saving throw versus magic is made",
        ),
        R(
            13,
            13,
            "sleep",
            "is sleep: the party sleeps soundly for 2-12 turns (as the sleep spell)",
        ),
        R(
            14,
            18,
            "strength",
            "is strength: adds 1-6 points of strength (as the strength spell) to all fighters in the party for 1 to 10 hours",
        ),
        R(19, 19, "sickness", "is sickness: return to the surface immediately"),
        R(
            20,
            20,
            "poison",
            "is poison: killed unless a saving throw versus poison is made",
        ),
    ],
)

# ------------------------------------------------------------------------ VIII
# data = list of (across, deep) cave sizes; flag = 'pool' / 'lake' / None
TABLE_VIII = Table(
    "TABLE VIII: CAVES AND CAVERNS",
    20,
    [
        R(1, 5, "cave1", "makes a cave about 40' x 60'", ([(40, 60)], None)),
        R(6, 7, "cave2", "makes a cave about 50' x 75'", ([(50, 75)], None)),
        R(
            8,
            9,
            "double1",
            "makes a double cave: 20' x 30' and 60' x 60'",
            ([(20, 30), (60, 60)], None),
        ),
        R(
            10,
            11,
            "double2",
            "makes a double cave: 35' x 50' and 80' x 90' (check for a pool)",
            ([(35, 50), (80, 90)], "pool"),
        ),
        R(
            12,
            14,
            "cavern1",
            "makes a cavern about 95' x 125' (check for a pool)",
            ([(95, 125)], "pool"),
        ),
        R(15, 16, "cavern2", "makes a cavern about 120' x 150'", ([(120, 150)], None)),
        R(
            17,
            18,
            "cavern3",
            "makes a cavern about 150' x 200' (check for a pool)",
            ([(150, 200)], "pool"),
        ),
        R(
            19,
            20,
            "mammoth",
            "makes a mammoth cavern about 250'-300' x 350'-400' (check for a lake)",
            ([(0, 0)], "lake"),
        ),
    ],
)
TABLE_VIII_A = Table(
    "TABLE VIII.A: POOLS",
    20,
    [
        R(1, 8, "none", "means there is no pool"),
        R(9, 10, "pool", "means a pool, no monster"),
        R(11, 12, "pool_monster", "means a pool with a monster"),
        R(13, 18, "pool_monster_treasure", "means a pool with a monster and treasure"),
        R(19, 20, "magic", "means a magical pool (see TABLE VIII.C)"),
    ],
)
TABLE_VIII_B = Table(
    "TABLE VIII.B: LAKES",
    20,
    [
        R(1, 10, "none", "means there is no lake"),
        R(11, 15, "lake", "means a lake with no monsters"),
        R(
            16,
            18,
            "lake_monster",
            "means a lake with monsters (determine on the encounter matrix)",
        ),
        R(
            19,
            20,
            "enchanted",
            "means an enchanted lake (leads across to another dimension, a special temple, etc.; treat as a lake with monsters if there is no special map; 90% chance a monster guards it)",
        ),
    ],
)
TABLE_VIII_C = Table(
    "TABLE VIII.C: MAGIC POOLS",
    20,
    [
        R(1, 8, "gold", "turns gold to platinum or lead, one time only"),
        R(
            9,
            15,
            "stat",
            "will, one time only, add or subtract from one characteristic of all who stand within it",
        ),
        R(
            16,
            17,
            "talking",
            "is a talking pool which will grant 1 wish to characters of its alignment and damage others for 1-20 points",
        ),
        R(18, 20, "transporter", "is a transporter pool"),
    ],
)
