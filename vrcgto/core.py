"""Core state, constants, scoring, and the mirror transform.

COORDINATES: internally CENTERED: x,y in [-72,72]^2 (field coords minus 72).
Mirror = negate x. All x-dependent math uses only sign-exact FP operations
(negation, multiplication, symmetric clamps, hypot, atan2-odd-in-y), so
margin(C) == -margin(mirror(C)) holds EXACTLY in floating point.
Headings are stored as unit vectors (dirc, dirs), never as angles.

ASSUMPTIONS flagged in the spec (single place to change):
- CORNER LAYOUT [CONFIRM]: positive corners on far side (field y=144),
  negative corners on audience side (field y=0).
- CLIMB times are TOTAL from ground (not cumulative per tier) [CONFIRM].
- High stake: owner alliance gets top-ring 3 + bonus 3 + 2 per climbed
  robot of that alliance [CONFIRM "+2/climb" reading].
- Neutral-stake "robot CENTER within 2in of stake" is geometrically
  impossible against a wall with a 17x15 footprint; ADAPTED to: |lateral
  offset along wall| <= 2in AND center within 15in of the stake.
"""
import math
import random

# --- time ---
DT = 0.1                 # 100 ms tick
T_TICKS = 1050           # 1:45

# --- kinematics ---
V_MAX = 80.0             # in/s
A_LIN = 200.0            # in/s^2
W_MAX = math.radians(270.0)
A_ANG = math.radians(2700.0)

# --- robot geometry (17" along heading x 15" across) ---
HALF_L = 8.5
HALF_W = 7.5
WALL_LIM = 72.0 - 11.5   # conservative circumscribed-radius wall clamp
FRONT_OFF = 8.5
REAR_OFF = 8.5
GOAL_CARRY = 13.0        # held goal center sits this far behind robot center
GOAL_R = 5.0             # mobile-goal base radius (collision)
RING_R = 3.0             # ring radius (collision)
GOAL_CLAMP = 70.0        # keep a nudged loose goal on the field
RING_CLAMP = 71.0

# --- interaction reach ---
RING_REACH = 5.0         # front point to ring
GOAL_REACH = 6.5         # rear point to goal
STAKE_REACH = 15.0       # robot center to wall stake
ALLIANCE_LAT = 4.0       # lateral tolerance, alliance stakes
NEUTRAL_LAT = 2.0        # lateral tolerance, neutral stakes (spec: 2")
CORNER_ZONE_R = 15.0     # loose ring within this of a corner blocks placement
CORNER_PLACE_R = 10.0    # held goal within this of corner point => placeable
LADDER_R = 33.0          # within this of field center => can climb

# --- interaction timers (ticks) ---
TICKS_INTAKE = 2         # 200 ms
TICKS_GRAB = 2           # 200 ms
TICKS_LOAD = 1           # 100 ms per ring onto mobile goal
TICKS_NEUTRAL = 3        # 300 ms per ring, neutral wall stake
TICKS_ALLIANCE = 5       # 500 ms per ring, alliance wall stake
TICKS_HIGH = 1           # 100 ms, top ring at tier 3
TICKS_PLACE = 2          # 200 ms to seat a goal in a corner (not in spec; chosen)
TICKS_EJECT = 1
CLIMB_TICKS = {1: 1, 2: 40, 3: 80}   # TOTAL from ground [CONFIRM]
CLIMB_PTS = {0: 0, 1: 3, 2: 6, 3: 12}

# --- field anchors (centered coords) ---
STAKE_POS = {'red': (-72.0, 0.0), 'blue': (72.0, 0.0),
             'n_bottom': (0.0, -72.0), 'n_top': (0.0, 72.0),
             'high': (0.0, 0.0)}
STAKE_CAP = {'red': 2, 'blue': 2, 'n_bottom': 6, 'n_top': 6, 'high': 1}
STAKE_INWARD = {'red': (1.0, 0.0), 'blue': (-1.0, 0.0),
                'n_bottom': (0.0, 1.0), 'n_top': (0.0, -1.0)}
# corners: (x, y, sign). ASSUMED: pos on far side y=+72, neg on audience y=-72.
CORNERS = [(-72.0, -72.0, 'neg'), (72.0, -72.0, 'neg'),
           (-72.0, 72.0, 'pos'), (72.0, 72.0, 'pos')]

PROTECT_S = 30.0         # SG11: positive corners protected in last 30 s


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def heading_error(dirc, dirs, ax, ay, tiebreak=0.0):
    """Signed angle from heading (dirc,dirs) to direction (ax,ay).
    cross/dot form keeps it sign-exact under mirror.

    Target-exactly-behind singularity (cross == 0, dot < 0): atan2's +/-pi
    sign comes from signed-zero luck that does NOT mirror, so the turn
    direction is chosen from the first nonzero odd-under-mirror sign."""
    cross = dirc * ay - dirs * ax
    dot = dirc * ax + dirs * ay
    if cross == 0.0 and dot < 0.0:
        s = dirc if dirc != 0.0 else (ax if ax != 0.0 else tiebreak)
        return math.pi if s > 0.0 else -math.pi
    return math.atan2(cross, dot)


def obb_overlap(x1, y1, c1, s1, x2, y2, c2, s2, hl=HALF_L, hw=HALF_W):
    """SAT for two oriented robot rectangles. Mirror-exact (abs projections)."""
    axes = ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2))
    dx = x2 - x1
    dy = y2 - y1
    for ax, ay in axes:
        d = abs(dx * ax + dy * ay)
        r1 = hl * abs(ax * c1 + ay * s1) + hw * abs(-ax * s1 + ay * c1)
        r2 = hl * abs(ax * c2 + ay * s2) + hw * abs(-ax * s2 + ay * c2)
        if d > r1 + r2:
            return False
    return True


def obb_push(x1, y1, c1, s1, x2, y2, c2, s2, hl=HALF_L, hw=HALF_W):
    """Push resolution for two overlapping robot rectangles: returns
    (nx, ny, depth) with the unit direction from robot 1's center toward
    robot 2's center and the minimum SAT overlap depth, or None if
    separated. The center-line direction (rather than the min SAT axis) is
    deliberately used so the result is invariant to argument order and to
    object-ID relabeling: exactly mirror-symmetric collisions tie ALL the
    SAT depths, and any axis pick would break the symmetry."""
    axes = ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2))
    dx = x2 - x1
    dy = y2 - y1
    depth = None
    for ax, ay in axes:
        proj = dx * ax + dy * ay
        r1 = hl * abs(ax * c1 + ay * s1) + hw * abs(-ax * s1 + ay * c1)
        r2 = hl * abs(ax * c2 + ay * s2) + hw * abs(-ax * s2 + ay * c2)
        dpt = r1 + r2 - abs(proj)
        if dpt < 0.0:
            return None
        if depth is None or dpt < depth:
            depth = dpt
    d = math.hypot(dx, dy)
    if d > 1e-9:
        return (dx / d, dy / d, depth)
    return (0.0, 1.0, depth)        # exactly concentric: degenerate


class Ring:
    __slots__ = ('id', 'x', 'y', 'color', 'holder', 'on')

    def __init__(self, rid, x, y, color):
        self.id = rid
        self.x = x
        self.y = y
        self.color = color          # 'R' | 'B'
        self.holder = None          # robot idx | None
        self.on = None              # None | ('goal', gid) | ('stake', name)

    @property
    def loose(self):
        return self.holder is None and self.on is None


class Goal:
    __slots__ = ('id', 'x', 'y', 'possessed_by', 'rings', 'corner')

    def __init__(self, gid, x, y):
        self.id = gid
        self.x = x
        self.y = y
        self.possessed_by = None    # robot idx | None
        self.rings = []             # ring ids, bottom -> top (max 6)
        self.corner = None          # None | 'pos' | 'neg'


class Robot:
    __slots__ = ('idx', 'alliance', 'x', 'y', 'dirc', 'dirs', 'v', 'w',
                 'goal', 'rings', 'macro', 'climbing', 'climbed',
                 'v_des', 'w_des')

    def __init__(self, idx, alliance, x, y, dirc, dirs):
        self.idx = idx
        self.alliance = alliance    # 'R' | 'B'
        self.x = x
        self.y = y
        self.dirc = dirc
        self.dirs = dirs
        self.v = 0.0
        self.w = 0.0
        self.goal = None            # gid | None
        self.rings = []             # held ring ids (max 2)
        self.macro = None
        self.climbing = None        # None | (tier, ticks_left)
        self.climbed = 0            # 0 | 1 | 2 | 3
        self.v_des = 0.0
        self.w_des = 0.0

    def ring_count(self):
        return len(self.rings)

    def front(self):
        return (self.x + FRONT_OFF * self.dirc, self.y + FRONT_OFF * self.dirs)

    def rear(self):
        return (self.x - REAR_OFF * self.dirc, self.y - REAR_OFF * self.dirs)


class Sim:
    def __init__(self):
        self.t = 0
        self.rings = []             # Ring, id == index
        self.goals = []             # Goal, id == index
        self.stakes = {n: [] for n in STAKE_POS}   # name -> ring ids
        self.robots = []            # 4 Robots, id == index
        self.rng = random.Random(0)
        self.auton_margin = 0.0
        self.high_owner = None      # 'R' | 'B' | None
        self.completions = []

    def time_left_s(self):
        return (T_TICKS - self.t) * DT

    def seed(self, s):
        self.rng = random.Random(s)
        return self

    def mirrored(self):
        """Exact mirror: x -> -x, colors and alliances swapped. Only valid
        before stepping (macros not yet instantiated)."""
        assert self.t == 0
        sw = {'R': 'B', 'B': 'R'}
        m = Sim()
        m.auton_margin = -self.auton_margin
        m.high_owner = sw[self.high_owner] if self.high_owner else None
        for r in self.rings:
            nr = Ring(r.id, -r.x, r.y, sw[r.color])
            nr.holder = r.holder
            nr.on = r.on
            m.rings.append(nr)
        for g in self.goals:
            ng = Goal(g.id, -g.x, g.y)
            ng.possessed_by = g.possessed_by
            ng.rings = list(g.rings)
            ng.corner = g.corner    # pos corners mirror to pos corners
            m.goals.append(ng)
        stake_sw = {'red': 'blue', 'blue': 'red'}
        for name, rids in self.stakes.items():
            m.stakes[stake_sw.get(name, name)] = list(rids)
        for rid_list in m.stakes.values():
            for rid in rid_list:
                m.rings[rid].on = None  # fixed below
        for name, rids in m.stakes.items():
            for rid in rids:
                m.rings[rid].on = ('stake', name)
        for r in self.robots:
            nr = Robot(r.idx, sw[r.alliance], -r.x, r.y, -r.dirc, r.dirs)
            nr.v = r.v
            nr.w = -r.w
            nr.goal = r.goal
            nr.rings = list(r.rings)
            nr.climbed = r.climbed
            m.robots.append(nr)
        return m


def ring_base(i, n):
    """Base value of ring i (0=bottom) on a stake holding n rings: the top
    ring (furthest from base) is 3, all others 1 (SC4)."""
    return 3 if i == n - 1 else 1


def container_points(sim, ring_ids, pts, mult=1, only_color=None):
    """Add ring values for one container to pts. mult doubles for a positive
    corner. only_color (for Alliance Wall Stakes, SG10) ignores opposite-
    color rings: they score for nobody. Returns total points added."""
    n = len(ring_ids)
    for i, rid in enumerate(ring_ids):
        c = sim.rings[rid].color
        if only_color is not None and c != only_color:
            continue
        pts[c] += ring_base(i, n) * mult


def score(sim):
    """Single source of truth, evaluated at match end (SC1).
    Returns (red_pts, blue_pts, margin) with margin = R - B + auton seed.

    Ring points (SC6): positive-corner goals double; a negative-corner goal
    scores 0 for its own rings AND subtracts each ring's base value from
    that ring-color alliance's other ring points (top -3, normal -1). Each
    alliance's ring-point subtotal floors at 0; Climb points, the High Stake
    per-climb bonus, and the Autonomous seed are protected from the negator
    (SC6biii) and added afterward."""
    ring = {'R': 0.0, 'B': 0.0}
    for g in sim.goals:
        if g.corner == 'neg':
            n = len(g.rings)
            for i, rid in enumerate(g.rings):
                ring[sim.rings[rid].color] -= ring_base(i, n)
        else:
            container_points(sim, g.rings, ring,
                             2 if g.corner == 'pos' else 1)
    container_points(sim, sim.stakes['red'], ring, only_color='R')
    container_points(sim, sim.stakes['blue'], ring, only_color='B')
    for name in ('n_bottom', 'n_top', 'high'):
        container_points(sim, sim.stakes[name], ring)
    # High Stake ring: the +3 bonus on top of its Top-Ring 3 (SC9) is ring
    # value; the +2/climb is climb-protected and added after the floor.
    if sim.stakes['high'] and sim.high_owner:
        ring[sim.high_owner] += 3
    pts = {'R': max(0.0, ring['R']), 'B': max(0.0, ring['B'])}
    for r in sim.robots:
        pts[r.alliance] += CLIMB_PTS[r.climbed]
    if sim.stakes['high'] and sim.high_owner:
        own = sim.high_owner
        climbs = sum(1 for r in sim.robots
                     if r.alliance == own and r.climbed > 0)
        pts[own] += 2 * climbs
    return pts['R'], pts['B'], pts['R'] - pts['B'] + sim.auton_margin


def check_invariants(sim):
    for r in sim.robots:
        assert len(r.rings) <= 2, f'robot {r.idx} holds {len(r.rings)} rings'
        assert r.goal is None or sim.goals[r.goal].possessed_by == r.idx
    for g in sim.goals:
        assert len(g.rings) <= 6
    for name, rids in sim.stakes.items():
        assert len(rids) <= STAKE_CAP[name]
