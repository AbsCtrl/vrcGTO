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


def best_stake(sim, r):
    """A stake worth scoring on, opportunistically: prefer an EMPTY stake
    (its first ring is the +3 Top Ring), then one the OPPONENT just topped
    (score over them), then any with room. Skips a stake an opponent is
    clearly closer to (avoids a standoff). Mirror-safe: priority + distance +
    an alliance-relative order code (never the raw stake name, which swaps)."""
    opp = 'B' if r.alliance == 'R' else 'R'
    own = 'red' if r.alliance == 'R' else 'blue'
    order = {'n_bottom': 0, 'n_top': 1, own: 2}
    best = None
    bk = None
    for name in ('n_bottom', 'n_top', own):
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
    STALL_TICKS = 10           # ~1s of a move-action with no headway = stalled
    STALL_DIST = 3.0
    STALL_PENALTY = 0.02       # a stalled action makes no headway -> its
    #                            value-rate collapses toward zero, so any real
    #                            alternative (release / reposition) wins
    TIE = 1.05                 # min tie-break for continuing the current action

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

    def decide(self, sim, r):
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

        # --- endgame: max climb, then the high stake if reachable ---
        if r.climbed == 3:
            if not sim.stakes['high'] and r.ring_count():
                return ScoreHigh()
            return Hold(10)
        if r.climbed:
            return Hold(10)
        if tl <= self._climb_deadline(sim, r):
            return Climb(3)
        # follow through a disengage: once we start repositioning, keep
        # heading to open space for a moment rather than instantly re-charging
        # the contested target (which would oscillate).
        if sim.t < self._repos.get(r.idx, -1):
            return Guard(r.x * 0.4, r.y * 0.4, 'open')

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
            if corner_bound and myv > 0:
                cx, cy, _ = CORNERS[pc]
                scarce = w['corner_scarcity'] / max(1, open_pos_corners(sim))
                add(disc(myv + w['goal_secure'] + scarce,
                         self._eff(sim, r, cx, cy), ds),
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
                    if w['steal'] * ov > myv + w['goal_secure']:
                        add(disc(w['steal'] * ov,
                                 self._eff(sim, r, tgt.x, tgt.y), ds),
                            ('A_clearcorner',), ReleaseGoal())
            # load rings already in hand onto the goal. Marginal value uses
            # the Top-Ring rule (first ring on an empty goal = 3), doubled if
            # the goal is bound for a + corner.
            ho = held_own(sim, r)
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
                    add(disc(fill_value(len(sim.stakes[st]), ho),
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
            # grab a free goal -- but the one ASSIGNED to us (teammates split
            # the free goals by who is best placed), so we don't both rush the
            # same one or chase one a teammate is closer to. Scarcer = worth
            # more.
            ag = assigned_goal(sim, r)
            fg = sim.goals[ag] if (ag is not None and ag != cooldown_gid) \
                else None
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
                    add(disc(fill_value(len(sim.stakes[st]), ho),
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

        # reposition toward open space -- a low, always-available option that
        # wins ONLY when every real action is contested/stalled (we are pinned
        # and need to regain options). Heading for the open middle separates
        # from a wall/corner pin. It is a normal valued candidate, not an
        # escape hatch: as soon as a real action beats it, the robot resumes.
        add(0.4, ('Y_open',), Guard(r.x * 0.4, r.y * 0.4, 'open'))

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
        # Continue the current action only on a (near) tie -- a small bonus,
        # not a big commitment -- so the robot switches the instant something
        # is meaningfully better. But if the current move-action is STALLED
        # (blocked, making no headway) its value-rate collapses, so it loses
        # to any real alternative and the robot re-picks. Both factors are
        # mirror-invariant, so antisymmetry stays exact.
        curkey = r.macro.key if r.macro is not None else None
        tie = max(w['commit'], self.TIE)

        def score_mult(macro):
            # When pinned (stalled), EVERY contesting move-action is futile,
            # not just the current one -- devalue them all so the only real
            # ways out (drop the goal / reposition to open space) win.
            if stalled and macro.key[0] in self.STALL_KINDS:
                return self.STALL_PENALTY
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

    def _deny(self, sim, r):
        o = nearest_opponent(sim, r, carriers_first=True)
        return Block(o.idx) if o is not None else Hold(5)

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
                ('grab', 'place', 'collect', 'eject', 'block')):
            if r.macro.key[0] == 'grab':
                # don't immediately re-charge the thing we just bounced off
                self._released[r.idx] = (r.macro.key[1], sim.t)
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
            return self._deny(sim, r)

        # free robot: take the best free thing on offer (prefers the OPEN
        # corner; excludes one we just let go of or are jammed reaching)
        if tl > PROTECT_S:
            tgt = stealable_pos_corner_goal(sim, r, exclude=cd)
            if tgt is not None:
                return GrabGoal(tgt.id)            # steal a banked corner
        if held_own(sim, r):
            st = best_stake(sim, r)
            if st is not None:
                return ScoreOnStake(st)            # fresh/topped wall stake
        g = nearest_free_goal(sim, r, exclude=cd)
        if g is not None:
            return GrabGoal(g.id)                  # grab a free goal
        if r.ring_count() < 2 and any_loose_ring(sim, r.alliance):
            return CollectRings(ZONE_ALL, r.alliance)
        return self._deny(sim, r)


STRATEGIES = {s.name: s for s in
              (GreedyRings, GoalHoarder, CornerCamper, Balanced, GTO, Copycat)}
