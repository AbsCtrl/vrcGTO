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


def corner_defended(sim, r, g, rad=16.0):
    """Is an opponent robot guarding goal g's corner (within rad)?"""
    return any(o.alliance != r.alliance and not (o.climbing or o.climbed)
               and hyp(o.x, o.y, g.x, g.y) < rad for o in sim.robots)


def stealable_pos_corner_goal(sim, r, exclude=None):
    """Best opponent-dominated goal in a + corner to steal. Prefers an
    UNDEFENDED corner (so a thief takes the OPEN corner instead of jamming
    against a guarded one), then the fattest, then goal id. Mirror-safe."""
    opp = 'B' if r.alliance == 'R' else 'R'
    best = None
    bk = None
    for g in sim.goals:
        if g.possessed_by is not None or g.corner != 'pos' or g.id == exclude:
            continue
        ov = goal_ring_value(sim, g, opp)
        mv = goal_ring_value(sim, g, r.alliance)
        if ov <= mv:
            continue
        k = (1 if corner_defended(sim, r, g) else 0, -ov, g.id)
        if bk is None or k < bk:
            bk = k
            best = g
    return best


def corner_to_defend(sim, r):
    """The threatened banked + corner THIS robot should defend -- a + corner
    holding our rings with an opponent closing in, before the 30s lock,
    ASSIGNED to whichever teammate is closest. The closest-teammate rule is
    the coordination: the two robots never pile onto one corner, so a corner
    already covered by the nearer teammate is left to it and the other robot
    stays free to take/defend the rest. If the opponent then switches to a
    different corner, whichever teammate is now closest picks it up. Mirror-
    safe (distances / robot indices / goal ids)."""
    if sim.time_left_s() <= PROTECT_S:
        return None                       # SG11: already protected, no need
    opp = 'B' if r.alliance == 'R' else 'R'
    mates = [o for o in sim.robots if o.alliance == r.alliance
             and not (o.climbing or o.climbed)]
    best = None
    bk = None
    for g in sim.goals:
        if g.possessed_by is not None or g.corner != 'pos':
            continue
        myv = goal_ring_value(sim, g, r.alliance)
        if myv == 0 or myv <= goal_ring_value(sim, g, opp):
            continue                      # not ours to defend
        threat = min((hyp(o.x, o.y, g.x, g.y) for o in sim.robots
                      if o.alliance == opp and not (o.climbing or o.climbed)),
                     default=1e9)
        if threat > 45.0:
            continue                      # nobody coming for it
        closest = min(mates, key=lambda o: (hyp(o.x, o.y, g.x, g.y), o.idx))
        if closest.idx != r.idx:          # a nearer teammate covers this one
            continue
        k = (-myv, g.id)
        if bk is None or k < bk:
            bk = k
            best = g
    return best


def assigned_goal(sim, r):
    """Greedy assignment of the free goals to the free alliance robots by
    distance (globally-closest pairs first), returning the goal assigned to
    r, or None. So two teammates take DIFFERENT goals and neither rushes one
    the other is better placed for. Mirror-safe: sorted by (distance, robot
    idx, goal id), all mirror-invariant."""
    mates = [o.idx for o in sim.robots if o.alliance == r.alliance
             and o.goal is None and not (o.climbing or o.climbed)]
    if r.idx not in mates:
        return None
    free = [g for g in sim.goals
            if g.possessed_by is None and g.corner is None]
    pairs = sorted((hyp(sim.robots[ri].x, sim.robots[ri].y, g.x, g.y), ri, g.id)
                   for ri in mates for g in free)
    used_r, used_g, mine = set(), set(), None
    for _d, ri, gi in pairs:
        if ri in used_r or gi in used_g:
            continue
        used_r.add(ri)
        used_g.add(gi)
        if ri == r.idx:
            mine = gi
    return mine


def threat_to_deny(sim, r):
    """Nearest opponent worth DENYING with a body-block: one carrying a goal,
    or closing on a positive corner (about to bank/steal there). A parked,
    empty-handed opponent is NOT a threat -- ramming it just locks both robots
    in a static heap (a visual jam) for no gain. Mirror-safe: carriers-first,
    then distance, then robot index (all mirror-invariant)."""
    best = None
    bk = None
    for o in sim.robots:
        if o.alliance == r.alliance or o.climbing or o.climbed:
            continue
        threat = o.goal is not None
        if not threat:
            for cx, cy, sign in CORNERS:
                if sign == 'pos' and hyp(o.x, o.y, cx, cy) < 24.0:
                    threat = True
                    break
        if not threat:
            continue
        k = (0 if o.goal is not None else 1, hyp(r.x, r.y, o.x, o.y), o.idx)
        if bk is None or k < bk:
            bk = k
            best = o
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


def best_stake(sim, r, exclude=None):
    """A stake worth scoring on, opportunistically: prefer an EMPTY stake
    (its first ring is the +3 Top Ring), then one the OPPONENT just topped
    (score over them), then any with room. Skips a stake an opponent is
    clearly closer to (avoids a standoff), and one named in `exclude` (a stake
    we just failed to reach). Mirror-safe: priority + distance + an alliance-
    relative order code (never the raw stake name, which swaps)."""
    opp = 'B' if r.alliance == 'R' else 'R'
    own = 'red' if r.alliance == 'R' else 'blue'
    order = {'n_bottom': 0, 'n_top': 1, own: 2}
    best = None
    bk = None
    for name in ('n_bottom', 'n_top', own):
        if name == exclude:
            continue
        rids = sim.stakes[name]
        if len(rids) >= STAKE_CAP[name]:
            continue
        sx, sy = STAKE_POS[name]
        dr = hyp(r.x, r.y, sx, sy)
        if any(o.alliance != r.alliance and not (o.climbing or o.climbed)
               and hyp(o.x, o.y, sx, sy) < 26.0 and hyp(o.x, o.y, sx, sy) < dr
               for o in sim.robots):
            continue
        if len(rids) == 0:
            pri = 0
        elif sim.rings[rids[-1]].color == opp:
            pri = 1
        else:
            pri = 2
        k = (pri, dr, order[name])
        if bk is None or k < bk:
            bk = k
            best = name
    return best


# --- holistic value model: marginal points, scarcity-weighted, discounted
#     by travel. This is the hand-built seed of the eventual trained critic
#     V(s); every term is a mirror-invariant scalar so antisymmetry is exact.
#
# The weights below are the TUNABLE policy parameters. They start hand-set;
# `vrcgto/train.py` learns them by self-play (the in-repo M2 of the scaling
# roadmap). `GTO(weights=...)` overrides any of them, so a trained vector
# just drops in. Keeping them mirror-invariant scalars means a trained gto
# is still antisymmetry-exact.
GTO_DEFAULT_W = {
    'goal_base': 3.0,        # value of securing one of only five Mobile Goals
    'goal_secure': 4.0,      # locking a goal's rings into a + corner
    'corner_scarcity': 5.0,  # split over open + corners -> grab them early
    'scarcity': 6.0,         # goal value rises as free goals run out
    'dist_scale': 48.0,      # one tile: value halves ~every 48"
    'descore': 2.0,          # swing multiplier on opponent rings (negate)
    'steal': 2.0,            # multiplier for pulling a goal from a + corner
    'commit': 1.15,          # small tie-break for continuing the current macro
    'stake_value': 1.5,      # weight on harvesting WALL STAKES (the balanced
    #                          lesson: neutral stakes are ~8 pts each, the high
    #                          stake ~10 -- a pure corner game leaves them)
    'board_focus': 3.0,      # the BOARD robot leaves corners to the committer:
    #                          its + corner value is damped by 1/(1+board_focus)
    #                          so it harvests stakes/high instead. 0 = no damp.
}
GTO_WEIGHT_KEYS = tuple(GTO_DEFAULT_W)   # stable order for vector <-> dict


def disc(value, dist, scale=48.0):
    """Distance-discounted value: a far high-value action still beats a near
    low-value one, but robots stop chasing distant low-value rings."""
    return value / (1.0 + dist / scale)


class Strategy:
    name = 'base'

    def decide(self, sim, r):
        return Hold(5)


class ArchetypeBase(Strategy):
    """Base for the rigid scripted archetypes. They compute their plan in
    `_plan`; this wrapper adds a MINIMAL shared anti-stall so a baseline never
    freezes on a body-blocked move-action (which otherwise wrestles forever):
    if the chosen grab/place/collect/eject has made no headway for >12 ticks,
    peel to open space for a beat, then retry. Block/guard/hold are stationary
    by design and pass through untouched. Mirror-exact: distance/tick gates and
    own-coord reposition only."""

    def __init__(self):
        self._jam = {}
        self._wait = {}

    def _plan(self, sim, r):
        return Hold(5)

    def decide(self, sim, r):
        macro = self._plan(sim, r)
        if r.climbing or r.climbed:
            return macro
        anc = self._jam.get(r.idx)
        if anc is None or hyp(r.x, r.y, anc[0], anc[1]) > 3.0:
            self._jam[r.idx] = (r.x, r.y, sim.t)
            anc = self._jam[r.idx]
        jammed = sim.t - anc[2] >= 12
        if sim.t < self._wait.get(r.idx, -1):
            return Guard(r.x * 0.4, r.y * 0.4, 'open')
        if jammed and macro.key[0] in ('grab', 'place', 'collect', 'eject'):
            self._wait[r.idx] = sim.t + 12
            return Guard(r.x * 0.4, r.y * 0.4, 'open')
        return macro


class GreedyRings(ArchetypeBase):
    """Grab a goal, vacuum own-color rings, load; bank a filled goal in a
    positive corner and cycle to the next; wall stakes as overflow; max
    climbs (robot 0 races tier-3 + the high stake, robot 1 tier-2)."""
    name = 'greedy-rings'

    def _plan(self, sim, r):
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
        if (r.goal is not None and held_goal_clean(sim, r)
                and sim.time_left_s() > PROTECT_S):     # SG11: no + corner <30s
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


class GoalHoarder(ArchetypeBase):
    """Maximize goal control: grab goals, bank them in positive corners
    (clearing blocker rings first), deny leftovers; cheap tier-1 climb."""
    name = 'goal-hoarder'

    def _plan(self, sim, r):
        if r.climbed == 3 and not sim.stakes['high'] and r.ring_count():
            return ScoreHigh()
        if r.climbed:
            return Hold(10)
        if sim.time_left_s() <= 13.0:
            return Climb(3)          # macro fits the best tier to the clock
        if r.goal is not None:
            ci = pos_corner_for(sim, r, unoccupied=True,
                                role_split=role_of(sim, r))
            if (ci is None or not held_goal_clean(sim, r)
                    or sim.time_left_s() <= PROTECT_S):   # SG11: locked <30s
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


class CornerCamper(ArchetypeBase):
    """Robot 0 banks one lightly-loaded goal in a positive corner and camps
    it; robot 1 plays pure lane-denial (Tier-A blocking)."""
    name = 'corner-camper'

    def _plan(self, sim, r):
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
        if (ci is None or not held_goal_clean(sim, r)
                or sim.time_left_s() <= PROTECT_S):       # SG11: locked <30s
            return Guard(own_side_sign(r) * 45.0, 0.0, 'park')
        return corner_flow(sim, r, ci)


class Balanced(ArchetypeBase):
    """Robot 0: goal -> 4+ rings -> positive corner, then stake scoring,
    tier-3 climb + high stake (reserving one ring). Robot 1: wall-stake
    scorer, tier-2 climb."""
    name = 'balanced'

    def _plan(self, sim, r):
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
                if full_enough and held_goal_clean(sim, r) \
                        and tl > PROTECT_S:               # SG11: locked <30s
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
    """Holistic, value-driven agent with CONTINUOUS REEVALUATION. Every tick
    it scores every available macro by points / effort and takes the best,
    keeping the current action only on a near-tie. Effort is travel distance
    inflated by CONTENTION (an opponent on the target costs time) and, for a
    move-action making no headway, a STALL collapse -- so a blocked or
    impossible action loses value on its own and the robot switches, with no
    "jam" special-case. When everything is contested it drops a goal it can't
    use or repositions to open space (both ordinary low-value candidates).
    The choice follows the position, which is the whole point of a GTO
    engine. (Teammate assignment, positional risk and a denial-valued Block
    are the next layer.)"""
    name = 'gto'
    RELEASE_COOLDOWN = 25            # ticks to avoid re-grabbing a drop
    BANK_FILL = 4                    # don't bank a + corner goal under this many
    #                                 rings while more are still available -- a
    #                                 doubled FULL goal (16) beats a thin one (6)

    def __init__(self, weights=None):
        # tunable policy parameters (see GTO_DEFAULT_W); a trained vector
        # from train.py drops in here. Unknown keys are ignored; missing
        # ones fall back to the defaults.
        self.w = dict(GTO_DEFAULT_W)
        if weights:
            self.w.update({k: v for k, v in weights.items()
                           if k in GTO_DEFAULT_W})
        # per-robot-index memory (one GTO instance drives both teammates),
        # keyed by mirror-invariant robot index + goal id:
        #   _last_goal: the goal the robot held last tick (to detect letting
        #               go of one), and _released: (goal, tick) it let go of,
        #   so a robot won't immediately re-chase a goal it just placed or
        #   dropped. This breaks the bank<->steal<->rescue tug-of-war two
        #   equal agents would otherwise wage over a single contested goal.
        self._last_goal = {}
        self._released = {}
        self._jam = {}              # idx -> (anchor_x, anchor_y, anchor_tick)
        self._repos = {}            # idx -> tick until which to keep clearing
        self._avoid = {}            # idx -> {macro_key: [until_tick, strikes]}
        # ROLE SPLIT: the teammate nearest a + corner COMMITS to winning and
        # holding it -- it delegates to the proven corner-camp routine (which
        # value-weights alone cannot replicate: beating a camp needs the
        # evict+secure FSM) -- while the other robot plays gto's value-max
        # board game (stakes / high stake / goals). This is the coordination
        # that beats a double-corner-camp.
        self._committer = {}        # alliance -> robot idx that camps a corner
        self._camp = DoubleCornerCamp()

    # CONTINUOUS-REEVALUATION model. Every tick the value of each action is
    # points / effort, where effort is the travel distance INFLATED by how
    # contested the target is (an opponent sitting on it costs time) and, for
    # the action currently under way, by whether it is making any headway.
    # A blocked/impossible action therefore loses value on its own and the
    # robot switches -- no "jam" special-case, no escape macros. The current
    # action only gets a tiny tie-break, so it is kept exactly when it is
    # (near) best and dropped the instant something better appears.
    CONTEST_R = 16.0           # an opponent within this of a target contests it
    CONTEST_K = 3.0            # effort-inches added per inch inside CONTEST_R
    # 'block' is intentional engagement (pinning an opponent), not a robot
    # trying-and-failing to reach a spot, so it is NOT a stall.
    STALL_KINDS = frozenset({'grab', 'place', 'collect', 'eject'})
    STALL_TICKS = 8            # <1s of a move-action with no headway = stalled
    STALL_DIST = 3.0
    # A stalled move-action is not merely devalued (scaling can't beat a huge
    # value like a 120-pt corner steal -- the robot would wrestle a body-
    # blocked corner forever); the SPECIFIC target is SKIPPED for a cooldown,
    # so the robot commits to its next-best action instead of re-charging the
    # impossible one. The cooldown grows on repeat failures (escalating
    # backoff) so a chronically blocked target is probed less and less.
    AVOID_BASE = 22            # first skip window for a freshly stalled target
    AVOID_STEP = 18            # added per repeat stall on the same target
    AVOID_MAX = 120            # cap on the skip window
    AVOID_FORGET = 130         # drop the record after this long untouched
    TIE = 1.05                 # min tie-break for continuing the current action
    # deny (Block) is an always-available, LOW-value fallback so an idle/pinned
    # robot DOES something purposeful (shadow the nearest opponent carrier)
    # instead of parking -- "scoring > blocking", so it stays below every real
    # scoring action and only wins when none is affordable.
    BLOCK_BASE = 0.9
    BLOCK_PER_RING = 0.15      # a heavier opponent carrier is worth denying more

    def _climb_deadline(self, sim, r):
        # leave time for a Level-3 climb (8s) + travel to the ladder + slack
        return 8.0 + math.hypot(r.x, r.y) / V_MAX + 1.5

    def _eff(self, sim, r, tx, ty):
        """Effective effort-distance to a target: real distance plus a
        contention penalty for an opponent near the target (it costs time to
        win a contested spot, so a contested action is worth less). Mirror-
        safe (distances only)."""
        d = hyp(r.x, r.y, tx, ty)
        od = min((hyp(o.x, o.y, tx, ty) for o in sim.robots
                  if o.alliance != r.alliance and not (o.climbing or o.climbed)),
                 default=1e9)
        return d + max(0.0, self.CONTEST_R - od) * self.CONTEST_K

    def _open_target(self, sim, r):
        """Disengage point: pulled toward the open middle to clear a wall/
        corner pin, split vertically by role so the two teammates peel off to
        DIFFERENT space rather than clumping. Mirror-exact: own coords scaled
        + a role-indexed y offset (role index is mirror-invariant)."""
        oy = 12.0 if role_of(sim, r) == 0 else -12.0
        return (r.x * 0.4, r.y * 0.4 + oy)

    def _is_committer(self, sim, r):
        """True if r is the corner-committer -- the teammate starting closest
        to a + corner. Decided once and cached (roles don't flip mid-match);
        the camp routine is pinned to that nearest corner. Mirror-exact:
        nearest-corner distance + robot index are mirror-invariant."""
        a = r.alliance
        if a not in self._committer:
            mates = [o for o in sim.robots if o.alliance == a]

            def nearest(o):
                return min((hyp(o.x, o.y, cx, cy), ci)
                           for ci, (cx, cy, s) in enumerate(CORNERS)
                           if s == 'pos')

            best = min(mates, key=lambda o: (nearest(o)[0], o.idx))
            self._committer[a] = best.idx
            self._camp._solo[best.idx] = nearest(best)[1]
        return r.idx == self._committer[a]

    def _avoided(self, sim, r):
        """Set of macro keys this robot is currently skipping (stalled-on
        targets in their cooldown window), pruning stale records."""
        av = self._avoid.setdefault(r.idx, {})
        for k in list(av):
            if sim.t >= av[k][0] + self.AVOID_FORGET:
                del av[k]
        return {k for k, rec in av.items() if sim.t < rec[0]}

    def _mark_avoid(self, sim, r, key):
        """Register a stalled target for an escalating skip window."""
        av = self._avoid.setdefault(r.idx, {})
        rec = av.get(key)
        strikes = rec[1] + 1 if rec else 1
        window = min(self.AVOID_BASE + self.AVOID_STEP * (strikes - 1),
                     self.AVOID_MAX)
        av[key] = [sim.t + window, strikes]

    def decide(self, sim, r):
        # ROLE SPLIT: the corner-committer delegates to the camp routine (win +
        # hold a corner); only the OTHER robot runs the value-max board game
        # below. This is what beats a double-corner-camp.
        if self._is_committer(sim, r):
            return self._camp.decide(sim, r)

        tl = sim.time_left_s()
        opp = 'B' if r.alliance == 'R' else 'R'
        w = self.w
        ds = w['dist_scale']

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

        # stall detector: the anchor moves whenever the robot travels
        # > STALL_DIST; if it hasn't moved for STALL_TICKS the current
        # move-action is making no headway (blocked) and gets devalued below,
        # so the robot re-picks. No escape macro -- it just stops being the
        # best action.
        anc = self._jam.get(r.idx)
        if anc is None or math.hypot(r.x - anc[0],
                                     r.y - anc[1]) > self.STALL_DIST:
            self._jam[r.idx] = (r.x, r.y, sim.t)
            anc = self._jam[r.idx]
        stalled = sim.t - anc[2] >= self.STALL_TICKS

        # avoid bookkeeping: a target we are STALLED on (a move-action making
        # no headway -- blocked) is SKIPPED for an escalating cooldown, so the
        # robot drops the impossible action and commits to its next-best one.
        # Scaling alone can't do this: a 120-pt corner steal, even devalued,
        # still dominates, so the robot would wrestle a body-blocked corner
        # forever -- the exact residual jam. (Mirror-exact: keyed by robot
        # index + macro key, both mirror-invariant.)
        if (stalled and r.macro is not None
                and r.macro.key[0] in self.STALL_KINDS):
            self._mark_avoid(sim, r, r.macro.key)
        avoided = self._avoided(sim, r)

        # --- endgame: max climb, then the high stake if reachable ---
        if r.climbed == 3:
            if not sim.stakes['high'] and r.ring_count():
                return ScoreHigh()
            return Hold(10)
        if r.climbed:
            return Hold(10)
        # high-stake prep (worth ~10): just before the climb window, the role-0
        # robot grabs a nearby ring if empty-handed so it can score the high
        # stake AFTER a tier-3 climb (climbing keeps held rings). Only one robot
        # needs to; if no ring is close, climb on time rather than miss it.
        if (not sim.stakes['high'] and r.climbed == 0 and r.ring_count() == 0
                and tl <= self._climb_deadline(sim, r) + 5.0):
            ring = nearest_loose_ring(sim, r, r.alliance)
            if ring is not None and hyp(r.x, r.y, ring.x, ring.y) < 22.0:
                return CollectRings(ZONE_ALL, r.alliance)
        if tl <= self._climb_deadline(sim, r):
            return Climb(3)
        # follow through a disengage: once we start repositioning, keep
        # heading to open space for a moment rather than instantly re-charging
        # the contested target (which would oscillate).
        if sim.t < self._repos.get(r.idx, -1):
            ox, oy = self._open_target(sim, r)
            return Guard(ox, oy, 'open')

        cands = []                       # (value, tiebreak_key, macro)

        def add(value, key, macro):
            if macro.key in avoided:     # stalled-on target in its cooldown
                return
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
                    add(disc(w['descore'] * oppv + 1.0,
                             self._eff(sim, r, cx, cy), ds),
                        ('a_descore',), PlaceInCorner(nc))
            # bank in a positive corner -- the dominant play. ONLY bank a
            # goal that carries NO opponent rings: a + corner doubles every
            # ring on the goal, so cornering opponent rings would hand them
            # double points. Value = doubling gain (= myv) + securing bonus +
            # a scarcity term; teammates split the two corners (role_split).
            pc = pos_corner_for(sim, r, unoccupied=True,
                                role_split=role_of(sim, r))
            corner_bound = (pc is not None and oppv == 0 and tl > PROTECT_S)
            ho = held_own(sim, r)
            # bank only a FULL-ENOUGH goal: a doubled FULL goal (16) is worth
            # far more than a thin one (6), so keep loading to BANK_FILL while
            # rings are still available -- UNLESS the 30s lock is closing in
            # (then bank what we have before the corner locks).
            bank_ready = (len(g.rings) >= self.BANK_FILL
                          or (ho == 0 and not any_loose_ring(sim, r.alliance))
                          or tl < PROTECT_S + 12.0)
            if corner_bound and myv > 0 and bank_ready:
                cx, cy, _ = CORNERS[pc]
                scarce = w['corner_scarcity'] / max(1, open_pos_corners(sim))
                # the board robot leaves corners to its committing teammate and
                # harvests the board instead -- damp its + corner value.
                add(disc((myv + w['goal_secure'] + scarce)
                         / (1.0 + w['board_focus']),
                         self._eff(sim, r, cx, cy), ds),
                    ('b_bank',), corner_flow(sim, r, pc))
            # drop this goal to clear an opponent's fat + corner ONLY when that
            # swing clearly beats BANKING what we hold (2x our rings, since a
            # banked goal doubles) -- so we never drop a full goal for a small
            # clear (that was the "drops the goal for no reason"). The follow-
            # through steal below is at full value so the drop is never wasted.
            if tl > PROTECT_S:
                tgt = stealable_pos_corner_goal(sim, r)
                if tgt is not None:
                    ov = goal_ring_value(sim, tgt, opp)
                    if w['steal'] * ov > 2.0 * myv + w['goal_secure']:
                        add(disc(w['steal'] * ov,
                                 self._eff(sim, r, tgt.x, tgt.y), ds),
                            ('A_clearcorner',), ReleaseGoal())
            # load rings already in hand onto the goal. Marginal value uses
            # the Top-Ring rule (first ring on an empty goal = 3), doubled if
            # the goal is bound for a + corner.
            if ho and len(g.rings) < 6:
                mult = 2.0 if corner_bound else 1.0
                add(fill_value(len(g.rings), min(ho, 6 - len(g.rings)), mult),
                    ('c_load',), LoadGoal())
            # ALL of these are doable WHILE holding the goal (possession is a
            # goal AND up to two rings), so the robot does them instead of
            # dropping the goal to get to them -- it isn't "distracted".
            # score held own rings on a wall stake
            if ho:
                st = pick_stake(sim, r)
                if st is not None:
                    sx, sy = STAKE_POS[st]
                    add(disc(w['stake_value'] * fill_value(len(sim.stakes[st]),
                                                            ho),
                             self._eff(sim, r, sx, sy), ds),
                        ('h_stake', st), ScoreOnStake(st))
            # collect another own ring -- to load (if the goal has room) or to
            # feed a stake (if it is full); both done while carrying the goal
            if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
                ring = nearest_loose_ring(sim, r, r.alliance)
                if ring is not None:
                    nxt = (fill_value(len(g.rings), 1,
                                      2.0 if corner_bound else 1.0)
                           if len(g.rings) < 6 else 1.5)
                    add(disc(nxt, self._eff(sim, r, ring.x, ring.y), ds),
                        ('d_collect',), CollectRings(ZONE_ALL, r.alliance))
            # carrying foreign rings with no use: drop them
            if r.ring_count() and not ho and myv == 0 and oppv == 0:
                add(0.4, ('e_eject',), EjectRings(r.ring_count()))
            # drop the goal ONLY if it is opponent-loaded (we can't use it and
            # can't always descore it). A clean goal of ours is never dropped
            # here -- we carry it and do the compatible tasks above, or (when
            # truly pinned) reposition WITH it. The strategic clear-corner
            # drop above is the one exception.
            if oppv > myv:
                add(0.5, ('Z_release',), ReleaseGoal())
            # holding a loaded clean goal we cannot bank right now (both +
            # corners are taken): don't idle at center -- CAMP the role-
            # assigned + corner mouth, poised to bank the instant it frees and
            # pressuring whatever squats it. A low value, just above the open-
            # space park, so any real action still wins. Mirror-safe (corner
            # via role-split + sign-relative mouth offset).
            if myv > 0 and oppv == 0 and not corner_bound and tl > PROTECT_S:
                pcs = pos_corner_for(sim, r, role_split=role_of(sim, r))
                if pcs is not None:
                    cx, cy, _ = CORNERS[pcs]
                    gx = cx - (13.0 if cx > 0 else -13.0)
                    gy = cy - (13.0 if cy > 0 else -13.0)
                    add(0.5, ('Y_camp',), Guard(gx, gy, 'camp'))
        else:
            # DEFEND a banked + corner of ours that a thief is closing on --
            # body-block the mouth (push contention makes this real) until
            # the 30s lock protects it. Only the teammate ASSIGNED to this
            # corner (the closer one) defends it, so the two never pile onto
            # the same corner and leave the other open.
            gd = corner_to_defend(sim, r)
            if gd is not None:
                myv = goal_ring_value(sim, gd, r.alliance)
                gx = gd.x - (13.0 if gd.x > 0 else -13.0)
                gy = gd.y - (13.0 if gd.y > 0 else -13.0)
                add(disc(w['steal'] * myv, hyp(r.x, r.y, gx, gy), ds),
                    ('B_defend',), Guard(gx, gy, 'defend'))
            # grab a free goal to HOLD -- a held goal is a scoring asset (load
            # rings, bank later) AND denies it to the opponent, so the board
            # robot should rarely be empty-handed while a free goal sits out.
            # It is the only value-max robot (its teammate camps a corner), so
            # it just takes the nearest free goal rather than splitting them.
            fg = nearest_free_goal(sim, r, exclude=cooldown_gid)
            if fg is not None:
                val = w['goal_base'] + w['scarcity'] / max(1,
                                                           free_goal_count(sim))
                add(disc(val, self._eff(sim, r, fg.x, fg.y), ds),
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
                    val = w['goal_base'] + w['steal'] * oppv
                else:                                  # negative corner
                    if myv <= oppv:
                        continue
                    val = w['goal_base'] + w['steal'] * myv
                # a guarded corner is contested -> the effort model devalues
                # it, so the thief naturally prefers the OPEN one.
                add(disc(val, self._eff(sim, r, g.x, g.y), ds),
                    ('g_steal', g.id), GrabGoal(g.id))
            # score held own-color rings on a wall stake. Marginal value uses
            # the Top-Ring rule: the first ring on an EMPTY stake is worth 3,
            # so starting a fresh stake beats stacking onto a filled one.
            ho = held_own(sim, r)
            if ho:
                st = pick_stake(sim, r)
                if st is not None:
                    sx, sy = STAKE_POS[st]
                    add(disc(w['stake_value'] * fill_value(len(sim.stakes[st]),
                                                            ho),
                             self._eff(sim, r, sx, sy), ds),
                        ('h_stake', st), ScoreOnStake(st))
            # collect own rings to feed the next goal / stake
            if r.ring_count() < 2:
                ring = nearest_loose_ring(sim, r, r.alliance)
                if ring is not None:
                    add(disc(1.5, self._eff(sim, r, ring.x, ring.y), ds),
                        ('i_collect',), CollectRings(ZONE_ALL, r.alliance))
            if r.ring_count() and not ho:
                add(0.4, ('j_eject',), EjectRings(r.ring_count()))

        # deny (Block) -- a purposeful, LOW-value fallback against a real
        # THREAT only (a carrier or an opponent closing on a + corner).
        # "Scoring > blocking", so its value sits below every real scoring
        # action and it only wins when none is affordable; but it beats
        # parking, so a robot that would otherwise idle goes and denies a
        # threat (always MOVING) instead of freezing. Gating on threat avoids
        # ramming an idle opponent into a static heap. Mirror-safe (robot
        # index + distance + ring counts).
        od = threat_to_deny(sim, r)
        if od is not None:
            carried = (goal_ring_value(sim, sim.goals[od.goal], opp)
                       if od.goal is not None else 0)
            bval = self.BLOCK_BASE + self.BLOCK_PER_RING * carried
            add(disc(bval, hyp(r.x, r.y, od.x, od.y), ds),
                ('k_block', od.idx), Block(od.idx))

        # reposition toward open space -- the deepest fallback, below even
        # deny. It wins only when there is no opponent to shadow and nothing
        # to score (e.g. everyone else is climbing). Settles cleanly (no spin).
        ox, oy = self._open_target(sim, r)
        add(0.4, ('Y_open',), Guard(ox, oy, 'open'))

        if not cands:
            return Hold(5)
        # Continue the current action only on a (near) tie -- a small bonus,
        # not a big commitment -- so the robot switches the instant something
        # is meaningfully better. The stalled-target SKIP above already pulls
        # a blocked action out of contention, so the robot re-picks; the tie-
        # break just damps cosmetic flip-flopping between equal options. Both
        # factors are mirror-invariant, so antisymmetry stays exact.
        curkey = r.macro.key if r.macro is not None else None
        tie = max(w['commit'], self.TIE)

        def score_mult(macro):
            return tie if macro.key == curkey else 1.0

        cands.sort(key=lambda c: (-(c[0] * score_mult(c[2])), c[1]))
        chosen = cands[0][2]
        if chosen.key == ('guard', 'open'):
            self._repos[r.idx] = sim.t + 8       # commit to the disengage
        return chosen


class Copycat(Strategy):
    """Proactive OPPORTUNIST / exploiter: it pounces on whatever free value
    the opponent leaves -- a goal banked in a + corner (steal it, then
    descore it), a stake it can top (especially an empty one for +3), free
    goals, open + corners. Its purpose is to punish corner/stake neglect, so
    that a self-play opponent is forced to value defending and contesting
    them (without an exploiter in the pool, self-play tunes steal /
    corner_scarcity DOWN -- nothing makes them pay).

    Robustness: a let-go cooldown stops re-grab loops, and a `stuck` timer
    stops it from re-issuing a corner placement that is being body-blocked
    forever (the old idle bug) -- after STUCK ticks it abandons that plan and
    denies/contests instead. Mirror-exact (ids / fixed neutral stakes /
    alliance-relative choices)."""
    name = 'copycat'
    COOLDOWN = 25
    STUCK = 45               # ticks wrestling one goal before changing plan

    def __init__(self):
        self._last_goal = {}
        self._released = {}
        self._hold_since = {}
        self._jam = {}
        self._repos = {}
        self._stake_cd = {}          # idx -> (stake_name, tick) just failed

    def _deny(self, sim, r):
        # body-block a real THREAT (carrier / corner-closer); otherwise don't
        # ram an idle opponent into a static heap -- peel off to open space
        # (Guard settles there, no spin). Role-split so the two don't clump.
        o = threat_to_deny(sim, r)
        if o is not None:
            return Block(o.idx)
        oy = 12.0 if role_of(sim, r) == 0 else -12.0
        return Guard(r.x * 0.4, r.y * 0.4 + oy, 'open')

    def decide(self, sim, r):
        opp = 'B' if r.alliance == 'R' else 'R'
        tl = sim.time_left_s()

        # let-go cooldown + how long we've wrestled the current goal
        prev = self._last_goal.get(r.idx)
        if prev is not None and r.goal is None:
            self._released[r.idx] = (prev, sim.t)
        self._last_goal[r.idx] = r.goal
        hs = self._hold_since.get(r.idx)
        if r.goal is None:
            self._hold_since[r.idx] = None
        elif hs is None or hs[0] != r.goal:
            self._hold_since[r.idx] = (r.goal, sim.t)
        held_ticks = (sim.t - self._hold_since[r.idx][1]
                      if self._hold_since.get(r.idx) else 0)
        rel = self._released.get(r.idx)
        cd = (rel[0] if rel is not None and sim.t - rel[1] < self.COOLDOWN
              else None)

        # jam detector (same as gto): if stuck reaching a goal we're grabbing,
        # exclude it so we redirect to the OPEN corner / other free value.
        anc = self._jam.get(r.idx)
        if anc is None or hyp(r.x, r.y, anc[0], anc[1]) > 3.0:
            self._jam[r.idx] = (r.x, r.y, sim.t)
            anc = self._jam[r.idx]
        jammed = sim.t - anc[2] >= 10
        if sim.t < self._repos.get(r.idx, -1):           # follow through escape
            return Guard(r.x * 0.4, r.y * 0.4, 'open')
        if (jammed and r.macro is not None and r.macro.key[0] in
                ('grab', 'place', 'collect', 'eject', 'block', 'stake')):
            if r.macro.key[0] == 'grab':
                # don't immediately re-charge the thing we just bounced off
                self._released[r.idx] = (r.macro.key[1], sim.t)
            elif r.macro.key[0] == 'stake':
                # a stake we can't reach/seat: skip it for a cooldown so we try
                # another stake / task instead of retrying the same one forever
                self._stake_cd[r.idx] = (r.macro.key[1], sim.t)
            self._repos[r.idx] = sim.t + 8
            return Guard(r.x * 0.4, r.y * 0.4, 'open')   # pinned -> open space

        if r.climbed == 3:
            if not sim.stakes['high'] and r.ring_count():
                return ScoreHigh()
            return Hold(10)
        if r.climbed:
            return Hold(10)
        if tl <= 12.0:
            return Climb(3)

        if r.goal is not None:
            g = sim.goals[r.goal]
            myv = goal_ring_value(sim, g, r.alliance)
            oppv = goal_ring_value(sim, g, opp)
            stuck = held_ticks >= self.STUCK
            if oppv > myv:                         # stole theirs -> descore
                nc = neg_corner_for(sim, r)
                if nc is not None and not stuck:
                    return PlaceInCorner(nc)
                return self._deny(sim, r)          # blocked: carry/deny it
            if held_goal_clean(sim, r) and tl > PROTECT_S and not stuck:
                ci = pos_corner_for(sim, r, unoccupied=True,
                                    role_split=role_of(sim, r))
                if ci is not None:
                    return corner_flow(sim, r, ci)
            if held_own(sim, r) and len(g.rings) < 6:
                return LoadGoal()
            if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
                return CollectRings(ZONE_ALL, r.alliance)
            # stuck holding a clean loaded goal we can't bank (both + corners
            # taken): don't ram an opponent forever -- keep the goal (denying
            # it) and wait in open space, poised, instead of a static heap.
            if held_goal_clean(sim, r) and len(g.rings) and stuck:
                oy = 12.0 if role_of(sim, r) == 0 else -12.0
                return Guard(r.x * 0.4, r.y * 0.4 + oy, 'open')
            return self._deny(sim, r)

        # free robot: take the best free thing on offer (prefers the OPEN
        # corner; excludes one we just let go of or are jammed reaching)
        if tl > PROTECT_S:
            tgt = stealable_pos_corner_goal(sim, r, exclude=cd)
            if tgt is not None:
                return GrabGoal(tgt.id)            # steal a banked corner
        if held_own(sim, r):
            scd = self._stake_cd.get(r.idx)
            skip = (scd[0] if scd is not None and sim.t - scd[1] < self.COOLDOWN
                    else None)
            st = best_stake(sim, r, exclude=skip)
            if st is not None:
                return ScoreOnStake(st)            # fresh/topped wall stake
        g = nearest_free_goal(sim, r, exclude=cd)
        if g is not None:
            return GrabGoal(g.id)                  # grab a free goal
        if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
            return CollectRings(ZONE_ALL, r.alliance)
        return self._deny(sim, r)


class DoubleCornerCamp(Strategy):
    """Purely EXPLOITATIVE sparring bot, built as a hard training target for
    gto. The plan, per the brief:

      1. Both robots fill a Mobile Goal (one each -> two loaded goals).
      2. Seize BOTH positive corners. If an opponent goal squats a + corner,
         a robot DROPS its goal, grabs the squatter and HAULS it out (into a
         negative corner -- which also descores it if it carries their rings),
         then banks its own loaded goal in the freed corner.
      3. CAMP each corner (body-block the mouth) until the SG11 lock at 30s,
         so the doubled goals can't be stolen back.
      4. In the last 30s the corners are locked; the only job before climbing
         is to feed the NEUTRAL wall stakes. Then climb.

    Each robot OWNS one + corner (role-split), so the two camp DIFFERENT
    corners -- the "double" camp -- and each clears its own. It punishes an
    agent that neglects corner defense (it will just take the corners), which
    is exactly the pressure self-play needs. Mirror-exact: role-split corners,
    alliance-relative negative corners, index-split neutral stakes, and
    ids/distances for every tie-break."""
    name = 'double-corner-camp'
    FILL = 6                 # rings that make a goal "full" enough to bank (a
    #                          full goal = top ring +3 then +1 each, doubled in
    #                          the + corner -> fat camped corners)
    COOLDOWN = 25            # let-go cooldown: don't re-grab a just-dropped goal

    def __init__(self):
        self._released = {}      # idx -> (goal id, tick) just let go of
        self._last_goal = {}
        self._jam = {}           # idx -> (anchor_x, anchor_y, anchor_tick)
        self._wait = {}          # idx -> tick until which to camp (post-jam)
        self._mine = {}          # idx -> our goal id set down to free hands
        self._evict = {}         # idx -> squatter goal id we're hauling out
        self._solo = {}          # idx -> forced + corner (a single camper uses
        #                          its NEAREST corner instead of the role split)

    def _climb_deadline(self, sim, r):
        return 8.0 + math.hypot(r.x, r.y) / V_MAX + 1.5

    def _corner_goal(self, sim, ci):
        """The free goal banked in + corner ci (within range), or None."""
        cx, cy, _ = CORNERS[ci]
        for g in sim.goals:
            if (g.possessed_by is None and g.corner is not None
                    and hyp(g.x, g.y, cx, cy) < 20.0):
                return g
        return None

    def _squatter(self, sim, r, ci, opp):
        """A goal sitting in + corner ci that is NOT our own banked goal, so it
        blocks us from banking ours -- an opponent's goal OR an empty/blocker
        goal. This is what the camp must EVICT. Returns it (or None)."""
        occ = self._corner_goal(sim, ci)
        if occ is None:
            return None
        myv = goal_ring_value(sim, occ, r.alliance)
        oppv = goal_ring_value(sim, occ, opp)
        if myv > oppv and myv > 0:           # our own banked goal -> keep it
            return None
        return occ

    def _ready(self, sim, r):
        """True when the held goal is full enough to bank: at FILL rings, or
        at least one ring with no own ring close enough to top it up (better
        to lock in the doubling than chase a distant ring)."""
        g = sim.goals[r.goal]
        if len(g.rings) >= self.FILL:
            return True
        if len(g.rings) == 0 or held_own(sim, r):
            return False
        ring = nearest_loose_ring(sim, r, r.alliance)
        return ring is None or hyp(r.x, r.y, ring.x, ring.y) > 45.0

    def _camp(self, sim, r, ci):
        """Body-block the mouth of + corner ci (defends a banked goal / holds
        the spot)."""
        cx, cy, _ = CORNERS[ci]
        gx = cx - (13.0 if cx > 0 else -13.0)
        gy = cy - (13.0 if cy > 0 else -13.0)
        return Guard(gx, gy, 'camp')

    def _escape(self, sim, r, tl, my_corner):
        """Disengage from a body-blocked move-action: in the main game, camp
        our corner (stationary pressure); in the endgame, peel to open space
        (Guard settles there, no spin)."""
        if tl > PROTECT_S:
            return self._camp(sim, r, my_corner)
        return Guard(r.x * 0.4, r.y * 0.4, 'open')

    def _neutral_stake(self, sim, r):
        """Nearest NEUTRAL wall stake with room, territory-split by robot
        index (mirror-invariant) and skipped if an opponent is clearly closer
        -- the endgame focus."""
        my = 'n_top' if r.idx >= 2 else 'n_bottom'
        best = None
        bk = None
        for name in ('n_bottom', 'n_top'):
            if len(sim.stakes[name]) >= STAKE_CAP[name]:
                continue
            sx, sy = STAKE_POS[name]
            dr = hyp(r.x, r.y, sx, sy)
            if any(o.alliance != r.alliance and not (o.climbing or o.climbed)
                   and hyp(o.x, o.y, sx, sy) < 26.0
                   and hyp(o.x, o.y, sx, sy) < dr for o in sim.robots):
                continue
            k = (0 if name == my else 1, dr)
            if bk is None or k < bk:
                bk = k
                best = name
        return best

    def _endgame(self, sim, r):
        """Last 30s (corners locked): score neutral stakes, collecting own
        rings to feed them; otherwise stage by the ladder, ready to climb."""
        if held_own(sim, r):
            st = self._neutral_stake(sim, r)
            if st is not None:
                return ScoreOnStake(st)
        if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
            return CollectRings(ZONE_ALL, r.alliance)
        if r.goal is not None and held_own(sim, r):
            return LoadGoal()
        d = math.hypot(r.x, r.y)
        if d > 30.0:
            return Guard(r.x * 30.0 / d, r.y * 30.0 / d, 'toladder')
        return Guard(r.x, r.y, 'wait')

    def decide(self, sim, r):
        tl = sim.time_left_s()
        opp = 'B' if r.alliance == 'R' else 'R'
        role = role_of(sim, r)

        # let-go cooldown (don't re-grab a goal we just placed/dropped) +
        # clear the eviction memory when its goal leaves our hands.
        prev = self._last_goal.get(r.idx)
        if prev is not None and r.goal is None:
            self._released[r.idx] = (prev, sim.t)
            if self._evict.get(r.idx) == prev:
                self._evict.pop(r.idx, None)     # dropped the squatter -> done
            if (self._mine.get(r.idx) == prev
                    and sim.goals[prev].corner is not None):
                self._mine.pop(r.idx, None)      # our goal reached a corner
        self._last_goal[r.idx] = r.goal
        rel = self._released.get(r.idx)
        cd = (rel[0] if rel is not None and sim.t - rel[1] < self.COOLDOWN
              else None)

        # stuck detector: the anchor moves when the robot travels > 3"; if it
        # hasn't for 12 ticks the current move-action is being body-blocked.
        anc = self._jam.get(r.idx)
        if anc is None or hyp(r.x, r.y, anc[0], anc[1]) > 3.0:
            self._jam[r.idx] = (r.x, r.y, sim.t)
            anc = self._jam[r.idx]
        jammed = sim.t - anc[2] >= 12

        # --- endgame: climb at the very end, neutral stakes before that ---
        if r.climbed == 3:
            if not sim.stakes['high'] and r.ring_count():
                return ScoreHigh()
            return Hold(10)
        if r.climbed:
            return Hold(10)
        if tl <= self._climb_deadline(sim, r):
            return Climb(3)

        # a solo camper (set by Hybrid) camps the corner it was assigned (its
        # NEAREST), so the role index and the corner stay consistent; the two-
        # robot DCC keeps the role split.
        my_corner = self._solo.get(r.idx)
        if my_corner is None:
            my_corner = pos_corner_for(sim, r, role_split=role)
        other = next(ci for ci, (cx, cy, s) in enumerate(CORNERS)
                     if s == 'pos' and ci != my_corner)
        cgx, cgy, _ = CORNERS[my_corner]

        # body-blocked on a move-action (which just wrestles forever): stop
        # hammering it. If we're hauling a squatter, drop it here (it's already
        # off the corner); otherwise disengage for a beat and retry. Applied in
        # BOTH phases (the endgame ring-collect can get blocked too).
        if sim.t < self._wait.get(r.idx, -1):
            return self._escape(sim, r, tl, my_corner)
        if (jammed and r.macro is not None
                and r.macro.key[0] in ('place', 'grab', 'collect', 'eject')):
            self._wait[r.idx] = sim.t + 15
            if self._evict.get(r.idx) == r.goal and r.goal is not None:
                return ReleaseGoal()
            return self._escape(sim, r, tl, my_corner)

        if tl <= PROTECT_S:
            return self._endgame(sim, r)

        if r.goal is not None:
            g = sim.goals[r.goal]
            myv = goal_ring_value(sim, g, r.alliance)
            oppv = goal_ring_value(sim, g, opp)
            # PHASE haul-out: we grabbed a squatter to evict -> carry it clear
            # of the corner and set it down "a bit farther away".
            if self._evict.get(r.idx) == r.goal:
                if hyp(r.x, r.y, cgx, cgy) > 28.0:
                    return ReleaseGoal()
                return Guard(cgx * 0.4, cgy * 0.4, 'haul')
            # carrying a loose opponent-loaded goal (not a corner squatter):
            # descore it in a negative corner.
            if oppv > myv:
                nc = neg_corner_for(sim, r)
                if nc is not None:
                    return PlaceInCorner(nc)
                return self._camp(sim, r, my_corner)
            # our clean loaded goal. If our corner is SQUATTED, set our goal
            # down to free our hands (next tick, free, we grab + haul the
            # squatter, then reclaim ours and bank) -- the user's evict dance.
            if self._squatter(sim, r, my_corner, opp) is not None:
                self._mine[r.idx] = r.goal
                return ReleaseGoal()
            # corner clear (or already holds OUR goal): fill, then bank.
            if not self._ready(sim, r):
                if held_own(sim, r) and len(g.rings) < 6:
                    return LoadGoal()
                if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
                    return CollectRings(ZONE_ALL, r.alliance)
            if held_goal_clean(sim, r):
                if self._corner_goal(sim, my_corner) is None:
                    return corner_flow(sim, r, my_corner)
                if (self._squatter(sim, r, other, opp) is None
                        and self._corner_goal(sim, other) is None):
                    return corner_flow(sim, r, other)
            return self._camp(sim, r, my_corner)

        # --- free robot ---
        # PHASE reclaim: we set our goal down to evict -> once the corner is
        # clear, pick it back up and bank it; while it's still squatted, grab
        # the squatter to haul it out first.
        mg = self._mine.get(r.idx)
        if mg is not None:
            gg = sim.goals[mg]
            if gg.possessed_by is None and gg.corner is None:
                sq = self._squatter(sim, r, my_corner, opp)
                if sq is not None and sq.id != mg:
                    self._evict[r.idx] = sq.id
                    return GrabGoal(sq.id)
                return GrabGoal(mg)            # reclaim ours (bypasses cooldown)
            self._mine.pop(r.idx, None)        # ours was taken/banked -> forget
        # a squatter in OUR corner (opponent or empty): grab it to haul out.
        sq = self._squatter(sim, r, my_corner, opp)
        if sq is not None and sq.id != cd:
            self._evict[r.idx] = sq.id
            return GrabGoal(sq.id)
        # our goal already banked in our corner: CAMP it (body-block the mouth)
        # to the lock so it can't be stolen back -- the "secure" step.
        if (self._corner_goal(sim, my_corner) is not None
                and self._squatter(sim, r, my_corner, opp) is None):
            return self._camp(sim, r, my_corner)
        # otherwise acquire a goal to fill + bank.
        fg = nearest_free_goal(sim, r, exclude=cd)
        if fg is not None:
            return GrabGoal(fg.id)
        if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
            return CollectRings(ZONE_ALL, r.alliance)
        return self._camp(sim, r, my_corner)


class Hybrid(Strategy):
    """Corner camp + balanced wall-staking -- the two strong archetypes fused,
    the lesson set for gto. Robot 0 runs the DoubleCornerCamp routine (secure
    and CAMP a + corner, evicting squatters, hold it through the SG11 lock);
    robot 1 runs the Balanced wall-stake game (fill the neutral + alliance
    stakes -- the high-value scoring DCC ignores -- deny when idle, climb).

    The point: corners give big DOUBLED points but a pure camp leaves the
    stakes (worth a lot, incl. the +10 high stake) on the table and loses to
    balanced; a pure staker cedes the corners. Doing BOTH is strictly better,
    and that is what we want gto to learn.

    Role assignment is by CORNER PROXIMITY (fixed at the start): whichever
    teammate begins closer to a positive corner becomes the CAMPER (it wins
    the corner race), and the other plays the balanced board game. Mirror-
    exact: distances + robot index are mirror-invariant, so the camper choice
    mirrors, and it delegates to two mirror-exact routines."""
    name = 'hybrid'

    def __init__(self):
        self._corner = DoubleCornerCamp()    # the camper: secure + camp a corner
        self._stake = Balanced()             # the other: wall-stake harvester
        self._camper = {}                    # alliance -> camper robot idx

    def _camper_idx(self, sim, r):
        """The teammate assigned to camp -- the one starting closer to a +
        corner -- decided once and cached (so roles don't flip mid-match). The
        camper is pinned to THAT nearest corner so it actually races for the
        one it is close to (not a role-index corner)."""
        a = r.alliance
        if a not in self._camper:
            mates = [o for o in sim.robots if o.alliance == a]

            def nearest_corner(o):
                cs = [(hyp(o.x, o.y, cx, cy), ci)
                      for ci, (cx, cy, s) in enumerate(CORNERS) if s == 'pos']
                return min(cs)            # (distance, corner index)

            best = min(mates, key=lambda o: (nearest_corner(o)[0], o.idx))
            self._camper[a] = best.idx
            self._corner._solo[best.idx] = nearest_corner(best)[1]
        return self._camper[a]

    def decide(self, sim, r):
        if r.idx == self._camper_idx(sim, r):
            return self._corner.decide(sim, r)
        return self._stake.decide(sim, r)


STRATEGIES = {s.name: s for s in
              (GreedyRings, GoalHoarder, CornerCamper, Balanced, GTO, Copycat,
               DoubleCornerCamp, Hybrid)}
