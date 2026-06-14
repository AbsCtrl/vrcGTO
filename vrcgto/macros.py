"""Macro actions: Navigate[pursuit] -> Interact, atomic, preempting the
instant a precondition flips (plan() marks .aborted; the engine then asks
the strategy for a fresh macro next tick).

Protocol per tick:
  plan(sim, r)   -- re-check preconditions, set r.v_des / r.w_des
  update(sim, r) -- after movement: contact-gated timers; on completion,
                    append (kind, key, robot_idx, tiebreak_dist, self) to
                    sim.completions. Timers reset on contact break.
All targeting math is mirror-sign-exact (see core.py docstring).
"""
import math

from .core import (DT, V_MAX, A_LIN, W_MAX, RING_REACH, GOAL_REACH,
                   STAKE_REACH, ALLIANCE_LAT, NEUTRAL_LAT, CORNER_ZONE_R,
                   CORNER_PLACE_R, LADDER_R, TICKS_INTAKE, TICKS_GRAB,
                   TICKS_LOAD, TICKS_NEUTRAL, TICKS_ALLIANCE, TICKS_HIGH,
                   TICKS_PLACE, TICKS_EJECT, CLIMB_TICKS, T_TICKS,
                   STAKE_POS, STAKE_CAP, STAKE_INWARD, CORNERS, PROTECT_S,
                   clamp, heading_error)


def drive_to(r, tx, ty, reverse=False, standoff=0.0):
    """Unicycle pursuit toward (tx,ty); rear-first when reverse.

    standoff: stop the CENTER this far short of the target (e.g. the intake
    reach), instead of driving over it -- driving through the contact point
    is what made robots orbit their targets and reset interaction timers."""
    dx = tx - r.x
    dy = ty - r.y
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        r.v_des = 0.0
        r.w_des = 0.0
        return dist
    ax = dx / dist
    ay = dy / dist
    if reverse:
        ax = -ax
        ay = -ay
    e = heading_error(r.dirc, r.dirs, ax, ay, tiebreak=r.x)
    r.w_des = clamp(4.0 * e, -W_MAX, W_MAX)
    eff = dist - standoff
    if eff < 0.5 or abs(e) > 1.0:
        r.v_des = 0.0               # hold standoff / rotate in place first
    else:
        sp = min(V_MAX, math.sqrt(2.0 * A_LIN * eff))
        if abs(e) > 0.3:
            sp = min(sp, 20.0)
        r.v_des = -sp if reverse else sp
    return dist


def hyp(ax, ay, bx, by):
    return math.hypot(bx - ax, by - ay)


class Macro:
    key = ('idle',)
    done = False
    aborted = False
    prog = 0

    def plan(self, sim, r):
        r.v_des = 0.0

    def update(self, sim, r):
        pass


class Hold(Macro):
    def __init__(self, ticks=1):
        self.key = ('hold',)
        self.left = ticks

    def plan(self, sim, r):
        self.left -= 1
        if self.left < 0:
            self.done = True


class Guard(Macro):
    """Tempo/deny placeholder: sit on a point (lane denial via Tier A).

    Once within SETTLE_R of the point it stops dead (v=w=0) instead of
    re-pursuing: driving the last fraction of an inch toward a near-zero
    offset made the heading target flip every tick, so the robot span in
    place. Settling is a pure distance test, so it stays mirror-exact."""

    SETTLE_R = 4.0

    def __init__(self, x, y, tag='g'):
        self.key = ('guard', tag)
        self.tx = x
        self.ty = y

    def plan(self, sim, r):
        if math.hypot(self.tx - r.x, self.ty - r.y) <= self.SETTLE_R:
            r.v_des = 0.0
            r.w_des = 0.0
            return
        drive_to(r, self.tx, self.ty)


class Block(Macro):
    """Deny placeholder: chase an opponent; Tier-A contact stops both."""

    def __init__(self, opp_idx):
        self.key = ('block', opp_idx)
        self.opp = opp_idx

    def plan(self, sim, r):
        o = sim.robots[self.opp]
        if o.climbing or o.climbed:
            self.aborted = True
            return
        drive_to(r, o.x, o.y)


class GrabGoal(Macro):
    def __init__(self, gid):
        self.key = ('grab', gid)
        self.gid = gid

    def plan(self, sim, r):
        g = sim.goals[self.gid]
        if (r.goal is not None or g.possessed_by is not None
                or (g.corner == 'pos' and sim.time_left_s() <= PROTECT_S)):
            self.aborted = True
            return
        drive_to(r, g.x, g.y, reverse=True, standoff=8.5)

    def update(self, sim, r):
        g = sim.goals[self.gid]
        rx, ry = r.rear()
        d = hyp(rx, ry, g.x, g.y)
        if d <= GOAL_REACH:
            self.prog += 1
            if self.prog >= TICKS_GRAB:
                self.prog = 0
                sim.completions.append(('grab', self.gid, r.idx, d, self))
        else:
            self.prog = 0


class CollectRings(Macro):
    """Intake nearest matching loose ring in zone until full / zone empty.

    Contested rings deadlock two pushing robots head-on (each one's target
    is behind the other); after STALL_TICKS without closing distance the
    ring is banned and the next-nearest is chosen -- the disengage-and-
    reroute real drivers do."""

    STALL_TICKS = 30                 # 3s without progress -> reroute

    def __init__(self, zone, color):
        self.key = ('collect', zone.key, color)
        self.zone = zone
        self.color = color          # 'R' | 'B' | 'any'
        self.target = None
        self.banned = set()
        self.best_d = 1e18
        self.stall = 0

    def _pick(self, sim, r):
        best = None
        bd = 1e18
        for ring in sim.rings:
            if not ring.loose or ring.id in self.banned:
                continue
            if self.color != 'any' and ring.color != self.color:
                continue
            if not self.zone.contains(ring.x, ring.y):
                continue
            d = hyp(r.x, r.y, ring.x, ring.y)
            if d < bd:
                bd = d
                best = ring
        return best

    def plan(self, sim, r):
        if r.ring_count() >= 2:
            self.done = True
            return
        tgt = self._pick(sim, r)
        if tgt is None:
            self.done = True
            return
        if tgt.id != self.target:
            self.target = tgt.id
            self.prog = 0
            self.best_d = 1e18
            self.stall = 0
        d = drive_to(r, tgt.x, tgt.y, standoff=6.5)
        if d < self.best_d - 0.5:
            self.best_d = d
            self.stall = 0
        else:
            self.stall += 1
            if self.stall > self.STALL_TICKS:
                self.banned.add(tgt.id)
                self.target = None

    def update(self, sim, r):
        if self.target is None:
            return
        ring = sim.rings[self.target]
        if not ring.loose:
            self.prog = 0
            return
        fx, fy = r.front()
        d = hyp(fx, fy, ring.x, ring.y)
        if d <= RING_REACH:
            self.prog += 1
            if self.prog >= TICKS_INTAKE:
                self.prog = 0
                sim.completions.append(('intake', ring.id, r.idx, d, self))
        else:
            self.prog = 0


class EjectRings(Macro):
    """Expel k held rings ~8in behind the rear; they become loose again."""

    def __init__(self, k):
        self.key = ('eject', k)
        self.k = k

    def plan(self, sim, r):
        if r.ring_count() == 0:
            self.done = True

    def update(self, sim, r):
        self.prog += 1
        if self.prog >= TICKS_EJECT:
            sim.completions.append(('eject', r.idx, r.idx, 0.0, self))


class ReleaseGoal(Macro):
    """Un-clamp the held goal in place, freeing possession -- used to drop a
    goal and go contest a corner (e.g. clear an opponent's corner goal so a
    teammate can bank theirs). Completes in one tick."""

    key = ('release',)

    def plan(self, sim, r):
        if r.goal is None:
            self.done = True

    def update(self, sim, r):
        sim.completions.append(('release', r.idx, r.idx, 0.0, self))


class LoadGoal(Macro):
    """Move held own-color rings onto the held goal, 1 tick per ring."""

    key = ('load',)

    def _loadable(self, sim, r):
        if r.goal is None:
            return None
        g = sim.goals[r.goal]
        if len(g.rings) >= 6:
            return None
        for rid in r.rings:
            if sim.rings[rid].color == r.alliance:
                return rid
        return None

    def plan(self, sim, r):
        if self._loadable(sim, r) is None:
            self.done = True

    def update(self, sim, r):
        self.prog += 1
        if self.prog >= TICKS_LOAD:
            self.prog = 0
            sim.completions.append(('load', r.idx, r.idx, 0.0, self))


class ScoreOnStake(Macro):
    """Score held own-color rings on a wall stake, one ring per timer cycle.
    keep=N reserves N rings (e.g. for the high stake later)."""

    STALL_TICKS = 120                # give up after 12s without scoring

    def __init__(self, name, keep=0):
        self.key = ('stake', name, keep)
        self.name = name
        self.keep = keep
        self.stall = 0

    def plan(self, sim, r):
        held_own = [rid for rid in r.rings
                    if sim.rings[rid].color == r.alliance]
        if (len(sim.stakes[self.name]) >= STAKE_CAP[self.name]
                or len(held_own) <= self.keep):
            self.done = True
            return
        self.stall += 1
        if self.stall > self.STALL_TICKS:
            self.aborted = True      # contested/blocked: re-plan elsewhere
            return
        sx, sy = STAKE_POS[self.name]
        nx, ny = STAKE_INWARD[self.name]
        drive_to(r, sx + nx * 11.5, sy + ny * 11.5)

    def _contact(self, sim, r):
        sx, sy = STAKE_POS[self.name]
        d = hyp(r.x, r.y, sx, sy)
        if d > STAKE_REACH:
            return None
        if self.name in ('red', 'blue'):
            if abs(r.y - sy) > ALLIANCE_LAT:
                return None
        else:
            # ADAPTED neutral-stake precision rule (see core.py docstring)
            if abs(r.x - sx) > NEUTRAL_LAT:
                return None
        return d

    def update(self, sim, r):
        d = self._contact(sim, r)
        if d is None:
            self.prog = 0
            return
        need = TICKS_ALLIANCE if self.name in ('red', 'blue') else TICKS_NEUTRAL
        self.prog += 1
        if self.prog >= need:
            self.prog = 0
            self.stall = 0
            sim.completions.append(('stake', self.name, r.idx, d, self))


class PlaceInCorner(Macro):
    """Reverse the held goal into a corner; corner must be clear of rings."""

    STALL_TICKS = 120                # blocked by a camper: re-plan after 12s

    def __init__(self, cidx):
        self.key = ('place', cidx)
        self.cidx = cidx
        self.stall = 0
        self.mode = 'dock'

    def plan(self, sim, r):
        if r.goal is None:
            self.aborted = True
            return
        cx, cy, sign = CORNERS[self.cidx]
        # SG11: positive corners can't be Placed in during the last 30s
        if sign == 'pos' and sim.time_left_s() <= PROTECT_S:
            self.aborted = True
            return
        self.stall += 1
        if self.stall > self.STALL_TICKS:
            self.aborted = True
            return
        for ring in sim.rings:
            if ring.loose and hyp(ring.x, ring.y, cx, cy) <= CORNER_ZONE_R:
                self.aborted = True
                return
        ix = 1.0 if cx < 0 else -1.0
        iy = 1.0 if cy < 0 else -1.0
        tox = cx - r.x
        toy = cy - r.y
        d = math.hypot(tox, toy)
        cosf = (r.dirc * tox + r.dirs * toy) / d if d > 1e-9 else 0.0
        # nose toward the corner up close (e.g. after clearing blockers)
        # cannot back the goal in -- pull out nose-first, then dock in
        # reverse. Wide hysteresis on the mode switch, otherwise the two
        # rotation targets chatter across the switching boundary forever.
        if self.mode == 'dock' and cosf > 0.6 and d < 30.0:
            self.mode = 'stage'
        elif self.mode == 'stage' and (cosf < -0.6 or d >= 30.0):
            self.mode = 'dock'
        if self.mode == 'stage':
            drive_to(r, cx + ix * 36.0, cy + iy * 36.0)
        else:
            # aim the rear at the corner POINT; the wall clamp stops the
            # center ~11.5" out while keeping the rear (and the 13"-trailing
            # goal) pressed into the corner -> within CORNER_PLACE_R
            drive_to(r, cx, cy, reverse=True)

    def update(self, sim, r):
        if r.goal is None:
            return
        g = sim.goals[r.goal]
        cx, cy, _sign = CORNERS[self.cidx]
        d = hyp(g.x, g.y, cx, cy)
        if d <= CORNER_PLACE_R:
            self.prog += 1
            if self.prog >= TICKS_PLACE:
                self.prog = 0
                sim.completions.append(('placec', r.idx, r.idx, d, self))
        else:
            self.prog = 0


class Climb(Macro):
    """Committed single action. Drives to the ladder, then locks the robot
    for the TOTAL climb duration; tier downgraded at start if the clock
    cannot fit the requested tier."""

    def __init__(self, tier):
        self.key = ('climb', tier)
        self.tier = tier

    def plan(self, sim, r):
        if r.climbed:
            self.done = True
            return
        d = math.hypot(r.x, r.y)
        if d > LADDER_R:
            if d > 1e-9:
                ux = r.x / d
                uy = r.y / d
                drive_to(r, ux * 28.0, uy * 28.0)
        else:
            r.v_des = 0.0
            r.w_des = 0.0

    def update(self, sim, r):
        if r.climbing or r.climbed:
            return
        d = math.hypot(r.x, r.y)
        if d <= LADDER_R:
            left = T_TICKS - sim.t - 1
            tier = 0
            for tt in range(self.tier, 0, -1):
                if CLIMB_TICKS[tt] <= left:
                    tier = tt
                    break
            if tier == 0:
                self.aborted = True
                return
            r.climbing = (tier, CLIMB_TICKS[tier])
            r.v = 0.0
            r.w = 0.0


class ScoreHigh(Macro):
    """Top ring onto the high stake; only at tier 3, winner-take-all."""

    key = ('high',)

    def plan(self, sim, r):
        if (r.climbed != 3 or sim.stakes['high']
                or r.ring_count() == 0):
            self.done = True

    def update(self, sim, r):
        self.prog += 1
        if self.prog >= TICKS_HIGH:
            self.prog = 0
            d = math.hypot(r.x, r.y)
            sim.completions.append(('high', 0, r.idx, d, self))


class Zone:
    """Symmetric-membership region for CollectRings / staging."""

    def __init__(self, key, cx, cy, rad):
        self.key = key
        self.cx = cx
        self.cy = cy
        self.rad = rad

    def contains(self, x, y):
        return math.hypot(x - self.cx, y - self.cy) <= self.rad

    def centroid(self):
        return (self.cx, self.cy)


ZONE_ALL = Zone('all', 0.0, 0.0, 300.0)


def corner_zone(cidx):
    cx, cy, _ = CORNERS[cidx]
    return Zone(('corner', cidx), cx, cy, CORNER_ZONE_R)
