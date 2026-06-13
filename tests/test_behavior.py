"""Behavior probes on the video-derived start: the strategic actions the
match videos show must actually occur in-sim -- goals banked in corners,
neutral wall stakes scored, rings cycled onto goals, climbs landed, and no
robot idling away the mid-game (15s-90s).

Run:  python -m tests.test_behavior   (or pytest)
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.configs import CONFIGS
from vrcgto.strategies import STRATEGIES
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
    print('behavior: PASS')


if __name__ == '__main__':
    main()
