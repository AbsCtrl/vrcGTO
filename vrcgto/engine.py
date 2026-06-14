"""Tick loop: decide -> plan -> integrate -> Tier-A contention -> contact
timers -> same-target completion resolution -> climb countdown.

Determinism: fully deterministic given a seed. The RNG is consulted ONLY
for exact same-target completion ties (closer robot otherwise wins).
Completion groups are processed in min-robot-idx order, which is preserved
by the mirror transform, so a single seed yields exactly mirrored matches.
"""
import math

from .core import (DT, T_TICKS, V_MAX, A_LIN, W_MAX, A_ANG, WALL_LIM,
                   GOAL_CARRY, GOAL_R, RING_R, GOAL_CLAMP, RING_CLAMP,
                   STAKE_POS, STAKE_CAP, CORNERS, PROTECT_S,
                   clamp, obb_push, score, check_invariants)


def _wall_clamp(r):
    if r.x > WALL_LIM:
        r.x = WALL_LIM
    elif r.x < -WALL_LIM:
        r.x = -WALL_LIM
    if r.y > WALL_LIM:
        r.y = WALL_LIM
    elif r.y < -WALL_LIM:
        r.y = -WALL_LIM


def integrate(sim):
    """Momentum-limited unicycle update + push contention (Tier-B-lite):
    overlapping robots are separated along the minimum-translation axis,
    half each, so a driving robot shoves a stationary one instead of both
    freezing. Impenetrable, no pins, defense = occupation + displacement."""
    for r in sim.robots:
        if r.climbing or r.climbed:
            r.v = 0.0
            r.w = 0.0
            continue
        r.v += clamp(r.v_des - r.v, -A_LIN * DT, A_LIN * DT)
        r.w += clamp(r.w_des - r.w, -A_ANG * DT, A_ANG * DT)
        a = r.w * DT
        ca = math.cos(a)
        sa = math.sin(a)
        c = r.dirc
        s = r.dirs
        r.dirc = c * ca - s * sa
        r.dirs = c * sa + s * ca
        n = math.hypot(r.dirc, r.dirs)
        r.dirc /= n
        r.dirs /= n
        r.x += r.v * r.dirc * DT
        r.y += r.v * r.dirs * DT
        _wall_clamp(r)
    ground = [r for r in sim.robots if not (r.climbing or r.climbed)]
    for _ in range(4):
        moved = False
        for i in range(len(ground)):
            for j in range(i + 1, len(ground)):
                a = ground[i]
                b = ground[j]
                mtv = obb_push(a.x, a.y, a.dirc, a.dirs,
                               b.x, b.y, b.dirc, b.dirs)
                if mtv is None:
                    continue
                nx, ny, depth = mtv
                half = depth * 0.5 + 0.05
                a.x -= nx * half
                a.y -= ny * half
                b.x += nx * half
                b.y += ny * half
                a.v *= 0.7            # contact scrubs speed
                b.v *= 0.7
                _wall_clamp(a)
                _wall_clamp(b)
                moved = True
        if not moved:
            break


def update_held(sim):
    """Held goals ride at the rear clamp; held/loaded rings track carriers."""
    for r in sim.robots:
        if r.goal is not None:
            g = sim.goals[r.goal]
            g.x = r.x - GOAL_CARRY * r.dirc
            g.y = r.y - GOAL_CARRY * r.dirs
        for rid in r.rings:
            sim.rings[rid].x = r.x
            sim.rings[rid].y = r.y
    for g in sim.goals:
        for rid in g.rings:
            sim.rings[rid].x = g.x
            sim.rings[rid].y = g.y


def separate_objects(sim):
    """Goals don't sit inside goals; loose rings don't sit inside loose rings
    (the same impenetrability robots have). Treated as solid circles and
    nudged apart along the center line. A carried goal pushes free goals
    aside (the carrier is not moved here -- robot collision already handles
    robots), and two carried goals are left to their robots. Mirror-exact:
    pushes are along the center line, the concentric default is the mirror-
    even y axis, and pairs are visited in id order (preserved under mirror)."""
    held = set(r.goal for r in sim.robots if r.goal is not None)
    # SG11: a goal banked in a POSITIVE corner is protected in the last 30s --
    # it cannot be touched or moved, so it is immovable here too (treated like
    # a held goal: it shoves free goals out but is never itself displaced).
    # Negative corners are NOT protected.
    if sim.time_left_s() <= PROTECT_S:
        for g in sim.goals:
            if g.corner == 'pos':
                held.add(g.id)
    gs = sim.goals
    for _ in range(2):
        moved = False
        for i in range(len(gs)):
            a = gs[i]
            for j in range(i + 1, len(gs)):
                b = gs[j]
                if a.id in held and b.id in held:
                    continue
                dx = b.x - a.x
                if abs(dx) >= 2 * GOAL_R:
                    continue
                dy = b.y - a.y
                d = math.hypot(dx, dy)
                ov = 2 * GOAL_R - d
                if ov <= 0.0:
                    continue
                nx, ny = (dx / d, dy / d) if d > 1e-9 else (0.0, 1.0)
                if a.id in held:                 # only b is free -> move b
                    b.x = clamp(b.x + nx * (ov + 0.02), -GOAL_CLAMP, GOAL_CLAMP)
                    b.y = clamp(b.y + ny * (ov + 0.02), -GOAL_CLAMP, GOAL_CLAMP)
                elif b.id in held:               # only a is free -> move a
                    a.x = clamp(a.x - nx * (ov + 0.02), -GOAL_CLAMP, GOAL_CLAMP)
                    a.y = clamp(a.y - ny * (ov + 0.02), -GOAL_CLAMP, GOAL_CLAMP)
                else:                            # both free -> split
                    h = ov * 0.5 + 0.01
                    a.x = clamp(a.x - nx * h, -GOAL_CLAMP, GOAL_CLAMP)
                    a.y = clamp(a.y - ny * h, -GOAL_CLAMP, GOAL_CLAMP)
                    b.x = clamp(b.x + nx * h, -GOAL_CLAMP, GOAL_CLAMP)
                    b.y = clamp(b.y + ny * h, -GOAL_CLAMP, GOAL_CLAMP)
                moved = True
        if not moved:
            break
    loose = [ring for ring in sim.rings if ring.loose]
    for _ in range(2):
        moved = False
        for i in range(len(loose)):
            a = loose[i]
            for j in range(i + 1, len(loose)):
                b = loose[j]
                dx = b.x - a.x
                if abs(dx) >= 2 * RING_R:
                    continue
                dy = b.y - a.y
                d = math.hypot(dx, dy)
                ov = 2 * RING_R - d
                if ov <= 0.0:
                    continue
                nx, ny = (dx / d, dy / d) if d > 1e-9 else (0.0, 1.0)
                h = ov * 0.5 + 0.01
                a.x = clamp(a.x - nx * h, -RING_CLAMP, RING_CLAMP)
                a.y = clamp(a.y - ny * h, -RING_CLAMP, RING_CLAMP)
                b.x = clamp(b.x + nx * h, -RING_CLAMP, RING_CLAMP)
                b.y = clamp(b.y + ny * h, -RING_CLAMP, RING_CLAMP)
                moved = True
        if not moved:
            break


def _own_held_ring(sim, r):
    for rid in r.rings:
        if sim.rings[rid].color == r.alliance:
            return rid
    return None


def apply_completion(sim, comp):
    """Mutate state for a completion; returns True on success."""
    kind, key, ridx, _d, macro = comp
    r = sim.robots[ridx]
    if kind == 'intake':
        ring = sim.rings[key]
        if ring.loose and r.ring_count() < 2:
            ring.holder = ridx
            r.rings.append(key)
            macro.target = None
            return True
    elif kind == 'grab':
        g = sim.goals[key]
        if (g.possessed_by is None and r.goal is None
                and not (g.corner == 'pos'
                         and sim.time_left_s() <= PROTECT_S)):
            g.possessed_by = ridx
            r.goal = key
            g.corner = None
            macro.done = True
            return True
    elif kind == 'load':
        rid = None
        if r.goal is not None:
            g = sim.goals[r.goal]
            if len(g.rings) < 6:
                rid = _own_held_ring(sim, r)
        if rid is not None:
            r.rings.remove(rid)
            sim.rings[rid].holder = None
            sim.rings[rid].on = ('goal', r.goal)
            g.rings.append(rid)
            return True
    elif kind == 'stake':
        name = key
        if len(sim.stakes[name]) < STAKE_CAP[name]:
            rid = _own_held_ring(sim, r)
            if rid is not None:
                r.rings.remove(rid)
                ring = sim.rings[rid]
                ring.holder = None
                ring.on = ('stake', name)
                ring.x, ring.y = STAKE_POS[name]
                sim.stakes[name].append(rid)
                return True
    elif kind == 'placec':
        cx, cy, sign = CORNERS[macro.cidx]
        if sign == 'pos' and sim.time_left_s() <= PROTECT_S:
            return False                   # SG11: pos corner locked, last 30s
        if r.goal is not None:
            g = sim.goals[r.goal]
            g.corner = sign
            g.x = cx + (6.0 if cx < 0 else -6.0)
            g.y = cy + (6.0 if cy < 0 else -6.0)
            g.possessed_by = None
            r.goal = None
            macro.done = True
            return True
    elif kind == 'release':
        if r.goal is not None:
            sim.goals[r.goal].possessed_by = None
            r.goal = None              # goal stays where it is, now free
        macro.done = True
        return True
    elif kind == 'eject':
        k = min(macro.k, r.ring_count())
        for i in range(k):
            rid = r.rings.pop()
            ring = sim.rings[rid]
            ring.holder = None
            off = 8.0 + 8.0 + 4.0 * i      # rear offset + 8" + spacing
            ring.x = clamp(r.x - off * r.dirc, -71.0, 71.0)
            ring.y = clamp(r.y - off * r.dirs, -71.0, 71.0)
        macro.done = True
        return True
    elif kind == 'high':
        if r.climbed == 3 and not sim.stakes['high']:
            rid = _own_held_ring(sim, r)
            if rid is None and r.rings:
                rid = r.rings[0]
            if rid is not None:
                r.rings.remove(rid)
                ring = sim.rings[rid]
                ring.holder = None
                ring.on = ('stake', 'high')
                ring.x, ring.y = STAKE_POS['high']
                sim.stakes['high'].append(rid)
                sim.high_owner = r.alliance
                macro.done = True
                return True
    return False


def resolve(sim):
    """Same-target completion contention: closer robot wins; exact ties are
    broken by the seeded RNG (the only RNG consumer in the whole sim)."""
    if not sim.completions:
        return
    groups = {}
    for comp in sim.completions:
        gk = (comp[0], comp[1])
        groups.setdefault(gk, []).append(comp)
    order = sorted(groups, key=lambda gk: min(c[2] for c in groups[gk]))
    for gk in order:
        cands = sorted(groups[gk], key=lambda c: (c[3], c[2]))
        final = []
        i = 0
        while i < len(cands):
            j = i
            while j + 1 < len(cands) and cands[j + 1][3] == cands[i][3]:
                j += 1
            block = cands[i:j + 1]
            if len(block) > 1:
                sim.rng.shuffle(block)
            final.extend(block)
            i = j + 1
        for c in final:
            if not apply_completion(sim, c):
                c[4].prog = 0          # loser re-times from fresh contact
    sim.completions = []


def step(sim, strats):
    """One 100 ms tick. strats: {'R': strategy, 'B': strategy}."""
    for r in sim.robots:
        if r.climbing:
            continue                   # committed
        m = strats[r.alliance].decide(sim, r)
        cur = r.macro
        if cur is None or cur.done or cur.aborted or cur.key != m.key:
            r.macro = m
    for r in sim.robots:
        r.v_des = 0.0
        r.w_des = 0.0
        if r.climbing or r.macro is None:
            continue
        r.macro.plan(sim, r)
    integrate(sim)
    update_held(sim)
    sim.completions = []
    for r in sim.robots:
        if r.climbing or r.macro is None:
            continue
        if not (r.macro.done or r.macro.aborted):
            r.macro.update(sim, r)
    resolve(sim)
    update_held(sim)
    separate_objects(sim)          # goals/rings can't sit inside each other
    for r in sim.robots:
        if r.climbing:
            tier, left = r.climbing
            left -= 1
            if left <= 0:
                r.climbing = None
                r.climbed = tier
            else:
                r.climbing = (tier, left)
    sim.t += 1


def run_match(sim, strat_red, strat_blue, seed=0, check=False):
    """Run a full episode; returns (red_pts, blue_pts, margin)."""
    sim.seed(seed)
    strats = {'R': strat_red, 'B': strat_blue}
    while sim.t < T_TICKS:
        step(sim, strats)
        if check and sim.t % 50 == 0:
            check_invariants(sim)
    return score(sim)
