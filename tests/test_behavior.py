"""Behavior probes on the video-derived start: the strategic actions the
match videos show must actually occur in-sim -- goals banked in corners,
neutral wall stakes scored, rings cycled onto goals, climbs landed, and no
robot idling away the mid-game (15s-90s).

Run:  python -m tests.test_behavior   (or pytest)
"""
import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.configs import CONFIGS, Build
from vrcgto.strategies import STRATEGIES, Strategy
from vrcgto.engine import step
from vrcgto.core import T_TICKS, score


def run_tracked(cfg, red, blue, seed=0):
    sim = CONFIGS[cfg]()
    sim.seed(seed)
    strats = {'R': STRATEGIES[red](), 'B': STRATEGIES[blue]()}
    idle = [0, 0, 0, 0]
    while sim.t < T_TICKS:
        step(sim, strats)
        if 150 <= sim.t < 900:          # the 15s-90s mid-game window
            for r in sim.robots:
                k = r.macro.key[0] if r.macro else 'hold'
                if k == 'hold' and not (r.climbing or r.climbed):
                    idle[r.idx] += 1
    return sim, idle


def test_corner_dropoff():
    sim, _ = run_tracked('video_start', 'goal-hoarder', 'greedy-rings')
    cornered = [g for g in sim.goals if g.corner is not None]
    assert cornered, 'no goal was ever placed in a corner'


def test_corner_dropoff_greedy():
    sim, _ = run_tracked('video_start', 'greedy-rings', 'balanced')
    cornered = [g for g in sim.goals if g.corner == 'pos']
    assert cornered, 'greedy/balanced never banked a goal in a + corner'


def test_neutral_stake_scored():
    sim, _ = run_tracked('video_start', 'balanced', 'balanced')
    n = len(sim.stakes['n_bottom']) + len(sim.stakes['n_top'])
    assert n > 0, 'no rings ever scored on the neutral wall stakes'


def test_goals_get_loaded():
    sim, _ = run_tracked('video_start', 'greedy-rings', 'greedy-rings')
    loaded = sum(len(g.rings) for g in sim.goals)
    assert loaded >= 8, f'only {loaded} rings on goals after a full match'


def test_climbs_happen():
    sim, _ = run_tracked('video_start', 'balanced', 'greedy-rings')
    assert any(r.climbed for r in sim.robots), 'nobody climbed'


def test_midgame_not_idle():
    for a, b in (('balanced', 'greedy-rings'),
                 ('goal-hoarder', 'corner-camper')):
        _, idle = run_tracked('video_start', a, b)
        worst = max(idle) / 750.0
        assert worst <= 0.35, (f'{a} vs {b}: a robot idled '
                               f'{worst:.0%} of the mid-game')


def test_gto_steal_and_descore():
    """A free gto robot next to an opponent's loaded positive-corner goal
    should steal it and descore it into a negative corner, erasing those
    points (the negative corner is a real offensive weapon now)."""
    b = Build()
    b.robot('R', 60, 120, 90)            # free, beside the red-side + corner
    b.robot('R', 24, 72, 0)
    b.robot('B', 120, 72, 180)
    b.robot('B', 120, 96, 180)
    gid = b.goal(20, 124)
    b.goal_rings(gid, 'BBBB')            # blue rings, doubled in a + corner
    sim = b.done()
    sim.goals[gid].corner = 'pos'
    sim.seed(0)
    assert score(sim)[1] == 12, 'precondition: blue +corner goal worth 12'
    strats = {'R': STRATEGIES['gto'](), 'B': Strategy()}
    saw_steal = saw_descore = False
    prev_owner = None
    for _ in range(400):
        step(sim, strats)
        g = sim.goals[gid]
        if g.possessed_by is not None and prev_owner is None \
                and sim.robots[g.possessed_by].alliance == 'R':
            saw_steal = True
        if g.corner == 'neg':
            saw_descore = True
        prev_owner = g.possessed_by
    assert saw_steal, 'gto never stole the opponent + corner goal'
    assert saw_descore, 'gto never descored it into a negative corner'
    assert score(sim)[1] <= 0, 'blue points should be erased by the descore'


def test_gto_coordinated_corner_takeover():
    """Both + corners occupied (one by an opponent's fat goal). A gto robot
    holding a LIGHT goal drops it, clears the opponent's goal out of the +
    corner, and its teammate (holding a HEAVY goal) banks that corner -- the
    drop-a-goal / clear-the-corner / teammate-banks play."""
    b = Build()
    gf = b.goal(18, 126)                 # blue fat goal -> red-side + corner
    go = b.goal(126, 126)                # occupies the blue-side + corner
    g0 = b.goal(30, 120)                 # R0's light goal
    g1 = b.goal(40, 84)                  # R1's heavy goal
    b.robot('R', 42, 120, 90, goal=g0)
    b.robot('R', 52, 84, 90, goal=g1)
    b.robot('B', 120, 60, 180)
    b.robot('B', 120, 100, 180)
    b.goal_rings(gf, 'BBBB')
    b.goal_rings(go, 'BB')
    b.goal_rings(g0, 'R')
    b.goal_rings(g1, 'RRRR')
    sim = b.done()
    sim.goals[gf].corner = 'pos'
    sim.goals[gf].x, sim.goals[gf].y = -66.0, 66.0
    sim.goals[go].corner = 'pos'
    sim.goals[go].x, sim.goals[go].y = 66.0, 66.0
    sim.seed(0)
    strats = {'R': STRATEGIES['gto'](), 'B': Strategy()}
    saw_release = saw_cleared = False
    for _ in range(400):
        step(sim, strats)
        for r in sim.robots[:2]:
            if r.macro and r.macro.key == ('release',):
                saw_release = True
        if sim.goals[gf].corner != 'pos':
            saw_cleared = True
    assert saw_release, 'no gto robot dropped its goal to contest a corner'
    assert saw_cleared, 'the opponent fat goal was never cleared from + corner'
    assert score(sim)[0] - score(sim)[1] >= 10, 'takeover should swing red up'


def test_top_ring_value_semantics():
    """The Top-Ring rule: the first ring on an empty container is worth 3,
    later rings 1; doubled for a + corner."""
    from vrcgto.strategies import fill_value
    assert fill_value(0, 1) == 3.0          # fresh stake/goal -> Top Ring
    assert fill_value(3, 1) == 1.0          # stacking onto a filled one
    assert fill_value(0, 2) == 4.0          # 3 (top) + 1
    assert fill_value(0, 1, mult=2.0) == 6.0  # empty + corner goal


def test_gto_claims_empty_stake_top_ring():
    """Holding rings with an empty wall stake at hand, gto starts the fresh
    stake to claim the +3 Top Ring rather than ignoring it."""
    b = Build()
    b.robot('R', 72, 12, 270, rings='RR')   # sitting at the n_bottom stake
    b.robot('R', 12, 72, 0)
    b.robot('B', 132, 72, 180)
    b.robot('B', 120, 96, 180)
    b.goal(120, 120)                         # the only goal, far away
    sim = b.done()
    sim.seed(0)
    strats = {'R': STRATEGIES['gto'](), 'B': Strategy()}
    for _ in range(120):
        step(sim, strats)
    assert len(sim.stakes['n_bottom']) >= 1, \
        'gto ignored the +3 Top Ring on the empty stake'


def test_gto_defends_banked_corner():
    """With a banked + corner goal of ours and an opponent closing in to
    steal it (before the 30s lock), a free gto robot guards the corner mouth
    instead of walking away."""
    b = Build()
    gc = b.goal(18, 126)                 # red goal in the red-side + corner
    b.robot('R', 44, 108, 90)            # free red robot (the defender)
    b.robot('R', 20, 60, 0)
    b.robot('B', 40, 132, 90)            # blue thief closing on the corner
    b.robot('B', 120, 96, 180)
    b.goal_rings(gc, 'RRR')              # red-dominated -> ours to defend
    sim = b.done()
    sim.goals[gc].corner = 'pos'
    sim.goals[gc].x, sim.goals[gc].y = -66.0, 66.0
    sim.seed(0)
    strats = {'R': STRATEGIES['gto'](), 'B': STRATEGIES['copycat']()}
    saw_defend = False
    for _ in range(60):
        step(sim, strats)
        for r in sim.robots[:2]:
            # a gto robot holds the corner mouth -- either the value-max
            # 'defend' or the corner-committer's 'camp' (the role split defends
            # by camping). Tag-agnostic: assert the BEHAVIOR, not the macro tag.
            if (r.macro and r.macro.key[0] == 'guard'
                    and r.macro.key[1] in ('defend', 'camp')
                    and math.hypot(r.x + 66.0, r.y - 66.0) < 26.0):
                saw_defend = True
    assert saw_defend, 'gto never guarded its threatened + corner'


def test_no_opponent_rings_banked():
    """No strategy ever banks a goal carrying opponent rings into a + corner
    (that would double the opponent's points). Swept across all matchups."""
    from vrcgto.strategies import goal_ring_value
    bad = 0
    for cfg in ('video_start', 'sym_default'):
        for a in STRATEGIES:
            for b in STRATEGIES:
                sim = CONFIGS[cfg]().seed(0)
                strats = {'R': STRATEGIES[a](), 'B': STRATEGIES[b]()}
                while sim.t < T_TICKS:
                    step(sim, strats)
                    for g in sim.goals:
                        if (g.corner == 'pos'
                                and goal_ring_value(sim, g, 'R') > 0
                                and goal_ring_value(sim, g, 'B') > 0):
                            bad += 1
    assert bad == 0, f'{bad} frames with both-color rings in a + corner'


def main():
    test_corner_dropoff()
    print('  ok corner drop-off (hoarder)')
    test_corner_dropoff_greedy()
    print('  ok corner drop-off (greedy/balanced)')
    test_neutral_stake_scored()
    print('  ok neutral stakes scored')
    test_goals_get_loaded()
    print('  ok goals loaded with rings')
    test_climbs_happen()
    print('  ok climbs')
    test_midgame_not_idle()
    print('  ok mid-game occupancy')
    test_gto_steal_and_descore()
    print('  ok gto steal + descore (negative corner weapon)')
    test_gto_coordinated_corner_takeover()
    print('  ok gto coordinated corner takeover (drop / clear / teammate banks)')
    test_top_ring_value_semantics()
    print('  ok top-ring value semantics (fresh stake +3 > stacking +1)')
    test_gto_claims_empty_stake_top_ring()
    print('  ok gto claims the +3 top ring on a fresh stake')
    test_gto_defends_banked_corner()
    print('  ok gto defends a threatened banked + corner')
    test_no_opponent_rings_banked()
    print('  ok no opponent rings ever banked in a + corner')
    print('behavior: PASS')


if __name__ == '__main__':
    main()
