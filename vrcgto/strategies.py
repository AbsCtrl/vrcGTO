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
import math

from .core import STAKE_POS, STAKE_CAP, CORNERS, PROTECT_S, V_MAX
from .macros import (Hold, Guard, Block, GrabGoal, CollectRings, EjectRings,
                     LoadGoal, ReleaseGoal, ScoreOnStake, PlaceInCorner,
                     Climb, ScoreHigh, ZONE_ALL, corner_zone, hyp)


def role_of(sim, r):
    mates = [rr for rr in sim.robots if rr.alliance == r.alliance]
    return mates.index(r)


def own_side_sign(r):
    return -1.0 if r.alliance == 'R' else 1.0


def nearest_free_goal(sim, r, exclude=None):
    best = None
    bd = 1e18
    for g in sim.goals:
        if g.possessed_by is not None or g.corner is not None:
            continue
        if g.id == exclude:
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
        if len(sim.stakes[name]) == 0:
            d -= 24.0               # prefer an EMPTY stake: its first ring is
            #                         the Top Ring (+3) (mirror-invariant)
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


def held_goal_clean(sim, r):
    """True if the robot holds a goal carrying NO opponent rings -- i.e. it
    is safe to bank in a + corner. A positive corner doubles EVERY ring on
    the goal, so cornering opponent rings would double the opponent's points;
    no strategy here ever wants that (they all score their own color)."""
    if r.goal is None:
        return False
    opp = 'B' if r.alliance == 'R' else 'R'
    return goal_ring_value(sim, sim.goals[r.goal], opp) == 0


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


def neg_corner_for(sim, r, unoccupied=True):
    """Nearest negative corner, ties broken alliance-relatively (own side
    first) so the choice is mirror-exact -- raw corner indices swap under
    the x-mirror and must never decide a tie."""
    desired = own_side_sign(r)
    cands = []
    for ci, (cx, cy, sign) in enumerate(CORNERS):
        if sign != 'neg':
            continue
        if unoccupied and any(g.corner == 'neg'
                              and hyp(g.x, g.y, cx, cy) < 20.0
                              for g in sim.goals):
            continue
        sidepref = 0 if cx * desired > 0 else 1
        cands.append((hyp(r.x, r.y, cx, cy), sidepref, ci))
    if not cands:
        return None
    cands.sort()
    return cands[0][2]


def goal_ring_value(sim, g, color):
    """Sum of base ring values (top 3, others 1) of `color` rings on goal g
    -- the points those rings are worth at 1x (doubled in a + corner)."""
    n = len(g.rings)
    return sum((3 if i == n - 1 else 1)
               for i, rid in enumerate(g.rings)
               if sim.rings[rid].color == color)


def fill_value(n_existing, n_add, mult=1.0):
    """Marginal points of adding n_add rings to a stake/goal that already
    holds n_existing rings. The FIRST ring on an EMPTY container is the Top
    Ring, worth 3; every later ring is worth 1 (it becomes the new top,
    demoting the previous one, for a net +1). Doubled (mult=2) for rings
    bound for a positive corner. This is why a fresh stake (+3) beats adding
    to an already-filled one (+1)."""
    v = 0.0
    for i in range(int(n_add)):
        v += 3.0 if (n_existing + i) == 0 else 1.0
    return v * mult


def free_goal_count(sim):
    return sum(1 for g in sim.goals
               if g.possessed_by is None and g.corner is None)


def teammate(sim, r):
    for o in sim.robots:
        if o.alliance == r.alliance and o.idx != r.idx:
            return o
    return None


def open_pos_corners(sim):
    n = 0
    for ci, (cx, cy, sign) in enumerate(CORNERS):
        if sign != 'pos':
            continue
        if not any(g.corner == 'pos' and hyp(g.x, g.y, cx, cy) < 20.0
                   for g in sim.goals):
            n += 1
    return n


def stealable_pos_corner_goal(sim, r):
    """Best opponent-dominated goal sitting in a positive corner (the fat
    target to clear/steal), or None. Mirror-safe: ranked by ring value then
    goal id."""
    opp = 'B' if r.alliance == 'R' else 'R'
    best = None
    bk = None
    for g in sim.goals:
        if g.possessed_by is not None or g.corner != 'pos':
            continue
        ov = goal_ring_value(sim, g, opp)
        mv = goal_ring_value(sim, g, r.alliance)
        if ov <= mv:
            continue
        k = (-ov, g.id)
        if bk is None or k < bk:
            bk = k
            best = g
    return best


def nearest_loose_ring(sim, r, color):
    best = None
    bk = None
    for ring in sim.rings:
        if not ring.loose:
            continue
        if color != 'any' and ring.color != color:
            continue
        k = (hyp(r.x, r.y, ring.x, ring.y), ring.id)
        if bk is None or k < bk:
            bk = k
            best = ring
    return best


# --- holistic value model: marginal points, scarcity-weighted, discounted
#     by travel. This is the hand-built seed of the eventual trained critic
#     V(s); every term is a mirror-invariant scalar so antisymmetry is exact.
GOAL_BASE = 3.0          # value of securing one of only five Mobile Goals
GOAL_SECURE = 4.0        # locking a goal's rings into a + corner (corners
                         # are the scarcest, highest-leverage real estate)
CORNER_SCARCITY = 5.0    # split over the open + corners -> grab them early
SCARCITY = 6.0           # goal value rises as free goals run out
DIST_SCALE = 48.0        # one tile: value is halved ~every 48"


def _disc(value, dist):
    """Distance-discounted value: a far high-value action still beats a near
    low-value one, but robots stop chasing distant low-value rings."""
    return value / (1.0 + dist / DIST_SCALE)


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
        if r.goal is not None and held_goal_clean(sim, r):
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
            if ci is None or not held_goal_clean(sim, r):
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
        if ci is None or not held_goal_clean(sim, r):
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
                if full_enough and held_goal_clean(sim, r):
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


class GTO(Strategy):
    """Holistic, value-driven agent. Each tick it estimates the marginal
    point value of every available macro (bank a loaded goal in a + corner,
    grab/steal a scarce goal, descore an opponent-loaded goal into a -
    corner, load/collect rings, score a wall stake, climb), discounts by
    travel, and takes the best. No fixed task ordering -- the choice follows
    the position, which is the whole point of a GTO engine."""
    name = 'gto'
    RELEASE_COOLDOWN = 25            # ticks to avoid re-grabbing a drop

    def __init__(self):
        # per-robot-index memory (one GTO instance drives both teammates),
        # keyed by mirror-invariant robot index + goal id:
        #   _last_goal: the goal the robot held last tick (to detect letting
        #               go of one), and _released: (goal, tick) it let go of,
        #   so a robot won't immediately re-chase a goal it just placed or
        #   dropped. This breaks the bank<->steal<->rescue tug-of-war two
        #   equal agents would otherwise wage over a single contested goal.
        self._last_goal = {}
        self._released = {}

    def _climb_deadline(self, sim, r):
        # leave time for a Level-3 climb (8s) + travel to the ladder + slack
        return 8.0 + math.hypot(r.x, r.y) / V_MAX + 1.5

    def decide(self, sim, r):
        tl = sim.time_left_s()
        opp = 'B' if r.alliance == 'R' else 'R'

        # cooldown bookkeeping: note when this robot just let go of a goal
        # (placed or released it -> r.goal went to None), and compute the
        # goal id it should not re-chase yet.
        prev = self._last_goal.get(r.idx)
        if prev is not None and r.goal is None:
            self._released[r.idx] = (prev, sim.t)
        self._last_goal[r.idx] = r.goal
        rel = self._released.get(r.idx)
        cooldown_gid = (rel[0] if rel is not None
                        and sim.t - rel[1] < self.RELEASE_COOLDOWN else None)

        # --- endgame: max climb, then the high stake if reachable ---
        if r.climbed == 3:
            if not sim.stakes['high'] and r.ring_count():
                return ScoreHigh()
            return Hold(10)
        if r.climbed:
            return Hold(10)
        if tl <= self._climb_deadline(sim, r):
            return Climb(3)

        cands = []                       # (value, tiebreak_key, macro)

        def add(value, key, macro):
            cands.append((value, key, macro))

        if r.goal is not None:
            g = sim.goals[r.goal]
            myv = goal_ring_value(sim, g, r.alliance)
            oppv = goal_ring_value(sim, g, opp)
            # descore: shove an opponent-loaded goal into a negative corner.
            # The swing is ~2x their ring value (from +1x to -1x), so this is
            # the best use of a goal we hold that is loaded with their rings.
            if oppv > myv:
                nc = neg_corner_for(sim, r)
                if nc is not None:
                    cx, cy, _ = CORNERS[nc]
                    add(_disc(2.0 * oppv + 1.0, hyp(r.x, r.y, cx, cy)),
                        ('a_descore',), PlaceInCorner(nc))
            # bank in a positive corner -- the dominant play. ONLY bank a
            # goal that carries NO opponent rings: a + corner doubles every
            # ring on the goal, so cornering opponent rings would hand them
            # double points. Value = doubling gain (= myv) + securing bonus +
            # a scarcity term; teammates split the two corners (role_split).
            pc = pos_corner_for(sim, r, unoccupied=True,
                                role_split=role_of(sim, r))
            corner_bound = (pc is not None and oppv == 0 and tl > PROTECT_S)
            if corner_bound and myv > 0:
                cx, cy, _ = CORNERS[pc]
                scarce = CORNER_SCARCITY / max(1, open_pos_corners(sim))
                add(_disc(myv + GOAL_SECURE + scarce, hyp(r.x, r.y, cx, cy)),
                    ('b_bank',), corner_flow(sim, r, pc))
            # willing to DROP this goal to take/clear an opponent's fat +
            # corner when that swing (~2x their ring value) beats banking
            # what we hold. The lighter-goal teammate is the one for whom
            # this wins, so the two naturally split clear-vs-bank; the
            # let-go cooldown stops us re-grabbing the goal we just dropped.
            if tl > PROTECT_S:
                tgt = stealable_pos_corner_goal(sim, r)
                if tgt is not None:
                    ov = goal_ring_value(sim, tgt, opp)
                    if 2.0 * ov > myv + GOAL_SECURE:
                        add(_disc(2.0 * ov, hyp(r.x, r.y, tgt.x, tgt.y)),
                            ('A_clearcorner',), ReleaseGoal())
            # load rings already in hand onto the goal. Marginal value uses
            # the Top-Ring rule (first ring on an empty goal = 3), doubled if
            # the goal is bound for a + corner.
            ho = held_own(sim, r)
            if ho and len(g.rings) < 6:
                mult = 2.0 if corner_bound else 1.0
                add(fill_value(len(g.rings), min(ho, 6 - len(g.rings)), mult),
                    ('c_load',), LoadGoal())
            # collect another own ring to load (respect 2-ring possession)
            if r.ring_count() < 2 and len(g.rings) < 6:
                ring = nearest_loose_ring(sim, r, r.alliance)
                if ring is not None:
                    nxt = fill_value(len(g.rings), 1,
                                     2.0 if corner_bound else 1.0)
                    add(_disc(nxt, hyp(r.x, r.y, ring.x, ring.y)),
                        ('d_collect',), CollectRings(ZONE_ALL, r.alliance))
            # carrying foreign rings with no use: drop them
            if r.ring_count() and not ho and myv == 0 and oppv == 0:
                add(0.4, ('e_eject',), EjectRings(r.ring_count()))
        else:
            # grab a free goal -- scarcer goals are worth more
            fg = nearest_free_goal(sim, r, exclude=cooldown_gid)
            if fg is not None:
                val = GOAL_BASE + SCARCITY / max(1, free_goal_count(sim))
                add(_disc(val, hyp(r.x, r.y, fg.x, fg.y)),
                    ('f_grab', fg.id), GrabGoal(fg.id))
            # steal an unattended cornered goal. From a POSITIVE corner: pull
            # out an opponent-dominated goal to deny their doubling (then
            # descore it). From a NEGATIVE corner: only rescue a goal that is
            # negating OUR OWN rings -- an opponent's goal sitting in a
            # negative corner is already hurting them, so leave it.
            for g in sim.goals:
                if g.possessed_by is not None or g.corner is None:
                    continue
                if g.id == cooldown_gid:
                    continue
                oppv = goal_ring_value(sim, g, opp)
                myv = goal_ring_value(sim, g, r.alliance)
                if g.corner == 'pos':
                    if tl <= PROTECT_S or oppv <= myv:
                        continue
                    val = GOAL_BASE + 2.0 * oppv
                else:                                  # negative corner
                    if myv <= oppv:
                        continue
                    val = GOAL_BASE + 2.0 * myv
                add(_disc(val, hyp(r.x, r.y, g.x, g.y)),
                    ('g_steal', g.id), GrabGoal(g.id))
            # score held own-color rings on a wall stake. Marginal value uses
            # the Top-Ring rule: the first ring on an EMPTY stake is worth 3,
            # so starting a fresh stake beats stacking onto a filled one.
            ho = held_own(sim, r)
            if ho:
                st = pick_stake(sim, r)
                if st is not None:
                    sx, sy = STAKE_POS[st]
                    add(_disc(fill_value(len(sim.stakes[st]), ho),
                              hyp(r.x, r.y, sx, sy)),
                        ('h_stake', st), ScoreOnStake(st))
            # collect own rings to feed the next goal / stake
            if r.ring_count() < 2:
                ring = nearest_loose_ring(sim, r, r.alliance)
                if ring is not None:
                    add(_disc(1.5, hyp(r.x, r.y, ring.x, ring.y)),
                        ('i_collect',), CollectRings(ZONE_ALL, r.alliance))
            if r.ring_count() and not ho:
                add(0.4, ('j_eject',), EjectRings(r.ring_count()))

        if not cands:
            # deny fallback: keep shadowing the current target if it is still
            # a valid opponent, otherwise pick the nearest carrier. Sticking
            # avoids flip-flopping between two equidistant opponents tick to
            # tick (mirror-safe: the target is a robot index).
            cur = r.macro
            if cur is not None and cur.key[0] == 'block':
                o = sim.robots[cur.key[1]]
                if o.alliance != r.alliance and not (o.climbing or o.climbed):
                    return Block(o.idx)
            o = nearest_opponent(sim, r, carriers_first=True)
            if o is not None:
                return Block(o.idx)
            return Hold(5)
        # commitment hysteresis: a small bonus for continuing the current
        # macro keeps a robot from flip-flopping between near-equal options
        # every tick (which would finish nothing). macro.key matches are
        # mirror-invariant booleans, so this stays antisymmetry-exact.
        curkey = r.macro.key if r.macro is not None else None
        cands.sort(key=lambda c: (-(c[0] * 1.4 if c[2].key == curkey
                                    else c[0]), c[1]))
        return cands[0][2]


STRATEGIES = {s.name: s for s in
              (GreedyRings, GoalHoarder, CornerCamper, Balanced, GTO)}
