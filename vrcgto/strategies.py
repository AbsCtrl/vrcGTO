"""Scripted macro-level strategies (the AGENT layer, to be replaced by
learned policies later). decide(sim, robot) is a pure function of state and
must return a Macro every tick; the engine swaps macros only when the key
changes or the current macro finished/aborted.

Mirror-symmetry rules followed throughout:
- choices ranked by distance/counts (mirror-invariant scalars);
- ties between MOVING objects break by object id (ids survive mirroring);
- ties between STATIC anchors (corners) break alliance-relatively
  (own-side preference), never by absolute side.
"""
from .core import STAKE_POS, STAKE_CAP, CORNERS
from .macros import (Hold, Guard, Block, GrabGoal, CollectRings, EjectRings,
                     LoadGoal, ScoreOnStake, PlaceInCorner, Climb, ScoreHigh,
                     ZONE_ALL, corner_zone, hyp)


def role_of(sim, r):
    mates = [rr for rr in sim.robots if rr.alliance == r.alliance]
    return mates.index(r)


def own_side_sign(r):
    return -1.0 if r.alliance == 'R' else 1.0


def nearest_free_goal(sim, r):
    best = None
    bd = 1e18
    for g in sim.goals:
        if g.possessed_by is not None or g.corner is not None:
            continue
        d = hyp(r.x, r.y, g.x, g.y)
        if d < bd:
            bd = d
            best = g
    return best


def any_loose_ring(sim, color):
    for ring in sim.rings:
        if ring.loose and (color == 'any' or ring.color == color):
            return True
    return False


def held_own(sim, r):
    return sum(1 for rid in r.rings if sim.rings[rid].color == r.alliance)


def pick_stake(sim, r):
    """Wall stake with space; neutrals (cap 6, 300ms) preferred via a +30in
    handicap on the own alliance stake. The two neutral stakes are split by
    robot index (a territory convention -- indices survive mirroring, so
    this stays mirror-exact while breaking same-stake standoffs), and a
    stake is skipped while an opponent is strictly closer to its approach
    point. Opponent alliance stake never legal (SG10)."""
    own = 'red' if r.alliance == 'R' else 'blue'
    my_neutral = 'n_top' if r.idx >= 2 else 'n_bottom'
    best = None
    bd = 1e18
    for name in ('n_bottom', 'n_top', own):
        if len(sim.stakes[name]) >= STAKE_CAP[name]:
            continue
        sx, sy = STAKE_POS[name]
        dr = hyp(r.x, r.y, sx, sy)
        contested = False
        for o in sim.robots:
            if o.alliance == r.alliance or o.climbing or o.climbed:
                continue
            do = hyp(o.x, o.y, sx, sy)
            if do < 26.0 and do <= dr:
                contested = True
                break
        if contested:
            continue
        d = dr
        if name == own:
            d += 30.0
        elif name != my_neutral:
            d += 100.0              # decisive: territory split must route
        if d < bd:
            bd = d
            best = name
    return best


def pos_corner_for(sim, r, unoccupied=False, role_split=None):
    """Pick a positive corner. Tie-break: own-side corner (role 0) or the
    far-side corner (role 1) when role_split is given, else own side."""
    desired = own_side_sign(r)
    if role_split == 1:
        desired = -desired
    cands = []
    for ci, (cx, cy, sign) in enumerate(CORNERS):
        if sign != 'pos':
            continue
        if unoccupied and any(g.corner == 'pos'
                              and hyp(g.x, g.y, cx, cy) < 20.0
                              for g in sim.goals):
            continue
        sidepref = 0 if cx * desired > 0 else 1
        d = hyp(r.x, r.y, cx, cy)
        if role_split is None:
            cands.append((d, sidepref, ci))
        else:
            cands.append((sidepref, d, ci))
    if not cands:
        return None
    cands.sort()
    return cands[0][2]


def corner_blocked(sim, ci):
    cx, cy, _ = CORNERS[ci]
    for ring in sim.rings:
        if ring.loose and hyp(ring.x, ring.y, cx, cy) <= 15.0:
            return True
    return False


def corner_flow(sim, r, ci):
    """Clear blocker rings (intake -> carry off -> eject), then reverse the
    held goal into the corner."""
    cx, cy, _ = CORNERS[ci]
    if corner_blocked(sim, ci):
        if r.ring_count() < 2:
            return CollectRings(corner_zone(ci), 'any')
        if hyp(r.x, r.y, cx, cy) < 40.0:
            return Guard(cx / 3.0, cy / 3.0, ('dump', ci))
        return EjectRings(r.ring_count())
    return PlaceInCorner(ci)


def nearest_opponent(sim, r, carriers_first=False):
    """Nearest active opponent; carriers_first prefers goal carriers (the
    high-value deny target seen throughout the match videos)."""
    best = None
    bk = None
    for o in sim.robots:
        if o.alliance == r.alliance or o.climbing or o.climbed:
            continue
        pref = 1 if (carriers_first and o.goal is None) else 0
        k = (pref, hyp(r.x, r.y, o.x, o.y))
        if bk is None or k < bk:
            bk = k
            best = o
    return best


def my_pos_goal(sim, alliance):
    for g in sim.goals:
        if g.corner == 'pos' and any(sim.rings[rid].color == alliance
                                     for rid in g.rings):
            return g
    return None


class Strategy:
    name = 'base'

    def decide(self, sim, r):
        return Hold(5)


class GreedyRings(Strategy):
    """Grab a goal, vacuum own-color rings, load; bank a filled goal in a
    positive corner and cycle to the next; wall stakes as overflow; max
    climbs (robot 0 races tier-3 + the high stake, robot 1 tier-2)."""
    name = 'greedy-rings'

    def decide(self, sim, r):
        role = role_of(sim, r)
        if r.climbed == 3:
            if not sim.stakes['high'] and r.ring_count():
                return ScoreHigh()
            return Hold(10)
        if r.climbed:
            return Hold(10)
        if role == 0:
            if sim.time_left_s() <= 14.0:
                return Climb(3)
        elif sim.time_left_s() <= 13.0:
            return Climb(3)          # macro fits the best tier to the clock
        if r.goal is None:
            g = nearest_free_goal(sim, r)
            if g is not None:
                return GrabGoal(g.id)
        if r.goal is not None:
            n = len(sim.goals[r.goal].rings)
            if n >= 4 or (n >= 2 and not any_loose_ring(sim, r.alliance)):
                ci = pos_corner_for(sim, r, unoccupied=True)
                if ci is not None:
                    return corner_flow(sim, r, ci)
        if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
            return CollectRings(ZONE_ALL, r.alliance)
        if held_own(sim, r):
            if r.goal is not None and len(sim.goals[r.goal].rings) < 6:
                return LoadGoal()
            st = pick_stake(sim, r)
            if st is not None:
                return ScoreOnStake(st)
        if r.ring_count() and not held_own(sim, r):
            return EjectRings(r.ring_count())
        o = nearest_opponent(sim, r, carriers_first=True)
        if o is not None:
            return Block(o.idx)
        return Hold(5)


class GoalHoarder(Strategy):
    """Maximize goal control: grab goals, bank them in positive corners
    (clearing blocker rings first), deny leftovers; cheap tier-1 climb."""
    name = 'goal-hoarder'

    def decide(self, sim, r):
        if r.climbed == 3 and not sim.stakes['high'] and r.ring_count():
            return ScoreHigh()
        if r.climbed:
            return Hold(10)
        if sim.time_left_s() <= 13.0:
            return Climb(3)          # macro fits the best tier to the clock
        if r.goal is not None:
            ci = pos_corner_for(sim, r, unoccupied=True,
                                role_split=role_of(sim, r))
            if ci is None:
                s = own_side_sign(r)
                return Guard(s * 45.0, 0.0, 'park')
            return corner_flow(sim, r, ci)
        g = nearest_free_goal(sim, r)
        if g is not None:
            return GrabGoal(g.id)
        o = nearest_opponent(sim, r)
        if o is not None:
            return Block(o.idx)
        return Hold(5)


class CornerCamper(Strategy):
    """Robot 0 banks one lightly-loaded goal in a positive corner and camps
    it; robot 1 plays pure lane-denial (Tier-A blocking)."""
    name = 'corner-camper'

    def decide(self, sim, r):
        if r.climbed == 3 and not sim.stakes['high'] and r.ring_count():
            return ScoreHigh()
        if r.climbed:
            return Hold(10)
        if sim.time_left_s() <= 13.0:
            return Climb(3)          # macro fits the best tier to the clock
        if role_of(sim, r) == 1:
            o = nearest_opponent(sim, r, carriers_first=True)
            if o is not None:
                return Block(o.idx)
            return Guard(own_side_sign(r) * 30.0, 0.0, 'fallback')
        camp = my_pos_goal(sim, r.alliance)
        if camp is not None and r.goal is None:
            # banked: now DENY the other positive corner -- park in its
            # mouth so opponents cannot seat a goal there (push contention
            # makes body-blocking real)
            best = None
            bd = -1.0
            for ci, (cx, cy, sign) in enumerate(CORNERS):
                if sign != 'pos':
                    continue
                d = hyp(camp.x, camp.y, cx, cy)
                if d > bd:
                    bd = d
                    best = ci
            cx, cy, _ = CORNERS[best]
            gx = cx + (13.0 if cx < 0 else -13.0)
            gy = cy + (13.0 if cy < 0 else -13.0)
            return Guard(gx, gy, 'deny-corner')
        if r.goal is None:
            g = nearest_free_goal(sim, r)
            if g is not None:
                return GrabGoal(g.id)
            o = nearest_opponent(sim, r)
            if o is not None:
                return Block(o.idx)
            return Hold(5)
        g = sim.goals[r.goal]
        if len(g.rings) < 2:
            if held_own(sim, r):
                return LoadGoal()
            if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
                return CollectRings(ZONE_ALL, r.alliance)
        ci = pos_corner_for(sim, r, unoccupied=True)
        if ci is None:
            return Guard(own_side_sign(r) * 45.0, 0.0, 'park')
        return corner_flow(sim, r, ci)


class Balanced(Strategy):
    """Robot 0: goal -> 4+ rings -> positive corner, then stake scoring,
    tier-3 climb + high stake (reserving one ring). Robot 1: wall-stake
    scorer, tier-2 climb."""
    name = 'balanced'

    def decide(self, sim, r):
        tl = sim.time_left_s()
        if role_of(sim, r) == 0:
            if r.climbed == 3:
                if not sim.stakes['high'] and r.ring_count():
                    return ScoreHigh()
                return Hold(10)
            if r.climbed:
                return Hold(10)
            if tl <= 14.0:
                return Climb(3)
            if r.goal is not None:
                g = sim.goals[r.goal]
                full_enough = (len(g.rings) >= 4
                               or (not any_loose_ring(sim, r.alliance)
                                   and len(g.rings) >= 1
                                   and not held_own(sim, r)))
                if full_enough:
                    ci = pos_corner_for(sim, r, unoccupied=True)
                    if ci is not None:
                        return corner_flow(sim, r, ci)
                if r.ring_count() < 2 and any_loose_ring(sim, r.alliance) \
                        and len(g.rings) < 6:
                    return CollectRings(ZONE_ALL, r.alliance)
                if held_own(sim, r) and len(g.rings) < 6:
                    return LoadGoal()
                if r.ring_count() and not held_own(sim, r):
                    return EjectRings(r.ring_count())
                # holding a goal we can't corner (both + corners taken) and
                # out of rings: use it as a denial asset -- shadow the
                # nearest opponent carrier rather than idling on it
                o = nearest_opponent(sim, r, carriers_first=True)
                if o is not None:
                    return Block(o.idx)
                return Guard(own_side_sign(r) * 48.0, 0.0, 'hold-goal')
            keep = 1 if tl <= 30.0 else 0
            if tl > 35.0:               # cycle onto the next goal mid-game
                g = nearest_free_goal(sim, r)
                if g is not None:
                    return GrabGoal(g.id)
            if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
                return CollectRings(ZONE_ALL, r.alliance)
            if held_own(sim, r) > keep:
                st = pick_stake(sim, r)
                if st is not None:
                    return ScoreOnStake(st, keep=keep)
            o = nearest_opponent(sim, r, carriers_first=True)
            if o is not None and tl > 20.0:
                return Block(o.idx)
            return Hold(5)
        # role 1: wall-stake scorer, denies carriers when out of work
        if r.climbed == 3 and not sim.stakes['high'] and r.ring_count():
            return ScoreHigh()
        if r.climbed:
            return Hold(10)
        if tl <= 11.0:
            return Climb(3)          # macro fits the best tier to the clock
        if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
            return CollectRings(ZONE_ALL, r.alliance)
        if held_own(sim, r):
            st = pick_stake(sim, r)
            if st is not None:
                return ScoreOnStake(st)
        if r.ring_count() and not held_own(sim, r):
            return EjectRings(r.ring_count())
        o = nearest_opponent(sim, r, carriers_first=True)
        if o is not None:
            return Block(o.idx)
        return Hold(5)


STRATEGIES = {s.name: s for s in
              (GreedyRings, GoalHoarder, CornerCamper, Balanced)}
