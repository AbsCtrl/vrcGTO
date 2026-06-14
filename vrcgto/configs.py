"""Match configurations. Public coordinates are FIELD coords [0,144]^2
(origin red/audience corner); the builder converts to internal centered
coords. Corner blocker rings follow the corner mechanic: red-side (x=0)
corners hold BLUE rings, blue-side (x=144) corners hold RED rings.
"""
import math

from .core import Sim, Ring, Goal, Robot, GOAL_CARRY, STAKE_POS

_EXACT_DIR = {0: (1.0, 0.0), 90: (0.0, 1.0), 180: (-1.0, 0.0),
              270: (0.0, -1.0)}


class Build:
    def __init__(self):
        self.sim = Sim()

    def ring(self, fx, fy, color):
        rid = len(self.sim.rings)
        self.sim.rings.append(Ring(rid, fx - 72.0, fy - 72.0, color))
        return rid

    def goal(self, fx, fy):
        gid = len(self.sim.goals)
        self.sim.goals.append(Goal(gid, fx - 72.0, fy - 72.0))
        return gid

    def robot(self, alliance, fx, fy, hdg_deg, rings='', goal=None):
        idx = len(self.sim.robots)
        if hdg_deg in _EXACT_DIR:
            dirc, dirs = _EXACT_DIR[hdg_deg]
        else:
            a = math.radians(hdg_deg)
            dirc, dirs = math.cos(a), math.sin(a)
        r = Robot(idx, alliance, fx - 72.0, fy - 72.0, dirc, dirs)
        self.sim.robots.append(r)
        for c in rings:
            rid = self.ring(fx, fy, c)
            self.sim.rings[rid].holder = idx
            r.rings.append(rid)
        if goal is not None:
            g = self.sim.goals[goal]
            g.possessed_by = idx
            r.goal = goal
            g.x = r.x - GOAL_CARRY * r.dirc
            g.y = r.y - GOAL_CARRY * r.dirs
        return idx

    def goal_rings(self, gid, colors):
        g = self.sim.goals[gid]
        for c in colors:
            rid = len(self.sim.rings)
            ring = Ring(rid, g.x, g.y, c)
            ring.on = ('goal', gid)
            self.sim.rings.append(ring)
            g.rings.append(rid)

    def stake(self, name, colors):
        sx, sy = STAKE_POS[name]
        for c in colors:
            rid = len(self.sim.rings)
            ring = Ring(rid, sx, sy, c)
            ring.on = ('stake', name)
            self.sim.rings.append(ring)
            self.sim.stakes[name].append(rid)

    def corner_blockers(self):
        """2 rings per corner platform. Match video shows MIXED stacks (one
        red + one blue per corner), inner ring colored like the far side."""
        for fx, fy, inner in ((0, 0, 'B'), (0, 144, 'B'),
                              (144, 0, 'R'), (144, 144, 'R')):
            outer = 'R' if inner == 'B' else 'B'
            ix = 1 if fx == 0 else -1
            iy = 1 if fy == 0 else -1
            self.ring(fx + 6 * ix, fy + 6 * iy, inner)
            self.ring(fx + 10 * ix, fy + 10 * iy, outer)

    def done(self, auton=0.0):
        self.sim.auton_margin = auton
        return self.sim


def sym_default():
    """Mirror-closed start: identical situation for both alliances."""
    b = Build()
    b.robot('R', 24, 48, 0)
    b.robot('R', 24, 96, 0)
    b.robot('B', 120, 48, 180)
    b.robot('B', 120, 96, 180)
    for x, y in ((48, 48), (48, 96), (96, 48), (96, 96), (72, 120)):
        b.goal(x, y)
    for x, y in ((24, 72), (48, 60), (48, 84), (66, 24),
                 (66, 120), (36, 24), (36, 120), (60, 48),
                 # full 24-per-color complement (20 loose pairs + 4 corner
                 # blocker pairs = 48 rings, 24 of each):
                 (12, 24), (60, 24), (12, 60), (36, 72), (60, 60), (12, 108),
                 (60, 108), (12, 90), (60, 72), (36, 36), (36, 108), (24, 120)):
        b.ring(x, y, 'R')
        b.ring(144 - x, y, 'B')
    b.corner_blockers()
    return b.done()


def asym_rings():
    """Ring wealth skewed: red's rings clustered and close, blue's spread
    thin across the far side."""
    b = Build()
    b.robot('R', 24, 48, 0)
    b.robot('R', 24, 96, 0)
    b.robot('B', 120, 48, 180)
    b.robot('B', 120, 96, 180)
    for x, y in ((48, 48), (48, 96), (96, 48), (96, 96), (72, 120)):
        b.goal(x, y)
    # red's 20 loose rings are CLUSTERED and close (easy to cycle); blue's 20
    # are spread thin across the far side (hard) -- the wealth skew is in
    # ACCESS, not count (both alliances field 24 rings).
    for x, y in ((42, 102), (54, 102), (42, 114), (54, 114),
                 (48, 120), (48, 96), (36, 84), (60, 84),
                 (30, 84), (36, 72), (42, 84), (54, 90), (30, 108), (42, 72),
                 (54, 72), (60, 90), (36, 60), (48, 72), (60, 60), (30, 72)):
        b.ring(x, y, 'R')
    for x, y in ((120, 24), (132, 48), (108, 12), (96, 24),
                 (120, 120), (132, 96), (84, 12), (132, 132),
                 (132, 12), (120, 36), (108, 60), (132, 72), (120, 108),
                 (108, 132), (132, 120), (96, 12), (120, 60), (108, 36),
                 (132, 24), (96, 108)):
        b.ring(x, y, 'B')
    b.corner_blockers()
    return b.done()


def asym_goals():
    """Goals pushed toward the red side; blue holds a +6 auton seed."""
    b = Build()
    b.robot('R', 24, 48, 0)
    b.robot('R', 24, 96, 0)
    b.robot('B', 120, 48, 180)
    b.robot('B', 120, 96, 180)
    for x, y in ((36, 48), (36, 96), (60, 72), (96, 72), (108, 72)):
        b.goal(x, y)
    for x, y in ((24, 72), (48, 60), (48, 84), (66, 24),
                 (66, 120), (36, 24), (36, 120), (60, 48),
                 # full 24-per-color complement (mirror pairs keep it closed):
                 (12, 24), (60, 24), (12, 60), (48, 36), (24, 72), (12, 108),
                 (48, 108), (60, 108), (24, 120), (48, 60), (60, 36), (12, 84)):
        b.ring(x, y, 'R')
        b.ring(144 - x, y, 'B')
    b.corner_blockers()
    return b.done(auton=-6.0)


def test_position():
    """The spec's post-auton eval target: blue controls 2 ringed goals
    (one full), red 1; ring mass sits high near (72,120)."""
    b = Build()
    mg1 = b.goal(36, 61)        # held; position overwritten on attach
    mg2 = b.goal(12, 30)
    mg3 = b.goal(120, 37)       # held
    mg4 = b.goal(96, 47)        # held
    mg5 = b.goal(48, 48)
    b.robot('R', 24, 24, 270, rings='R')
    b.robot('R', 24, 48, 270, goal=mg1)
    b.robot('B', 120, 24, 270, goal=mg3)
    b.robot('B', 96, 60, 90, goal=mg4)
    b.goal_rings(mg1, 'RRRRR')
    b.goal_rings(mg3, 'BB')
    b.goal_rings(mg4, 'BBBBBB')
    b.stake('red', 'R')
    b.stake('blue', 'BB')
    for x, y, c in ((66, 114, 'R'), (78, 114, 'B'), (66, 126, 'R'),
                    (78, 126, 'B'), (60, 120, 'R'), (84, 120, 'B'),
                    (72, 108, 'R'), (72, 132, 'B'), (54, 114, 'R'),
                    (90, 114, 'B')):
        b.ring(x, y, c)
    for x, y, c in ((66, 66, 'R'), (78, 66, 'B'),
                    (66, 78, 'B'), (78, 78, 'R')):
        b.ring(x, y, c)
    # round the field out to the full 24-per-color complement (the rest sit on
    # goals / stakes / preloads above); scattered low where ring mass is sparse
    for x, y, c in ((36, 90, 'R'), (108, 90, 'R'), (48, 36, 'R'),
                    (96, 36, 'R'), (60, 42, 'R'), (84, 42, 'R'),
                    (30, 54, 'B'), (114, 54, 'B'), (72, 42, 'B')):
        b.ring(x, y, c)
    b.corner_blockers()
    return b.done()


def video_start():
    """Match start mapped from the 2025 Worlds HS Finals 2 video (overhead
    cam) + MoA finals: corner stacks on every corner platform, two 4-ring
    clusters straddling the auton line inside the ladder, ring rows on each
    half, pairs flanking the alliance stakes, goal pairs at (48/96, 48/96)
    plus the contested 5th goal ON the auton line on the positive side,
    one preload per robot. x-mirror-symmetric with color swap."""
    b = Build()
    b.robot('R', 24, 48, 0, rings='R')
    b.robot('R', 24, 96, 0, rings='R')
    b.robot('B', 120, 48, 180, rings='B')
    b.robot('B', 120, 96, 180, rings='B')
    for x, y in ((48, 48), (96, 48), (48, 96), (96, 96), (72, 108)):
        b.goal(x, y)
    # ladder-center clusters straddling the auton line (contested)
    for x, y, c in ((66, 88, 'R'), (78, 88, 'B'), (66, 92, 'B'),
                    (78, 92, 'R'), (66, 56, 'R'), (78, 56, 'B'),
                    (66, 52, 'B'), (78, 52, 'R')):
        b.ring(x, y, c)
    # pairs flanking the alliance stakes
    for x, y, c in ((12, 84, 'B'), (24, 84, 'R'),
                    (132, 84, 'R'), (120, 84, 'B')):
        b.ring(x, y, c)
    # rows on the negative half (y=24) and positive half (y=120)
    for y in (24, 120):
        for x, c in ((36, 'B'), (57, 'B'), (87, 'R'), (108, 'R')):
            b.ring(x, y, c)
        for x, c in ((39, 'R'), (60, 'R'), (84, 'B'), (105, 'B')):
            b.ring(x, y - 3, c)
    # singles just south of the ladder + mid-side pair
    b.ring(66, 60, 'B')
    b.ring(78, 60, 'R')
    b.ring(24, 48, 'R')
    b.ring(120, 48, 'B')
    # two more mirror pairs -> 48 Rings total (24 of each color), as on the
    # real field. (x,y,c) is mirrored to (144-x, y, swapped color).
    b.ring(54, 72, 'R')
    b.ring(90, 72, 'B')
    b.ring(48, 36, 'B')
    b.ring(96, 36, 'R')
    b.corner_blockers()
    return b.done()


CONFIGS = {'video_start': video_start, 'sym_default': sym_default,
           'asym_rings': asym_rings, 'asym_goals': asym_goals,
           'test_position': test_position}
