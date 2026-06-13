"""Scoring sanity checks against the spec (SC1/SC9/SG corner multipliers)
plus a full-run invariant sweep on the test position.

Run:  python -m tests.test_scoring   (or pytest)
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.core import Sim, Ring, Goal, Robot, score
from vrcgto.configs import CONFIGS
from vrcgto.strategies import STRATEGIES
from vrcgto.engine import run_match


def _ring(sim, color):
    r = Ring(len(sim.rings), 0.0, 0.0, color)
    sim.rings.append(r)
    return r.id


def _base():
    sim = Sim()
    for i, a in enumerate('RRBB'):
        sim.robots.append(Robot(i, a, 0.0, 0.0, 1.0, 0.0))
    return sim


def test_goal_and_corner_multipliers():
    sim = _base()
    g = Goal(0, 0.0, 0.0)
    sim.goals.append(g)
    for c in 'RRB':                      # bottom R, R, top B
        g.rings.append(_ring(sim, c))
    r, b, m = score(sim)
    assert (r, b, m) == (2, 3, -1)       # R: 1+1, B: top 3
    g.corner = 'pos'
    assert score(sim) == (4, 6, -2)      # doubled (SC6a)
    g.corner = 'neg'
    # negator: R rings remove 1+1, B top removes 3; both floor at 0 (SC6b)
    assert score(sim) == (0, 0, 0)


def _neutral_stack(sim, colors):
    for c in colors:
        sim.stakes['n_bottom'].append(_ring(sim, c))


def test_negative_corner_negator():
    # Manual SC6 example 1: an alliance with +6 on a stake and a +5 goal,
    # the goal moved to a Negative Corner -> 6 - 5 = +1.
    sim = _base()
    _neutral_stack(sim, 'BBBB')          # 1+1+1+3 = 6 for blue
    g = Goal(0, 0.0, 0.0)
    sim.goals.append(g)
    for c in 'BBB':                      # 1+1+3 = 5 for blue
        g.rings.append(_ring(sim, c))
    assert score(sim) == (0, 11, -11)    # before placing in a corner
    g.corner = 'neg'
    assert score(sim) == (0, 1, -1)      # blue 6 - 5 = 1

    # Manual SC6 example 2: +4 stake and a -5 goal -> 4 - 5 = -1, floored 0.
    sim2 = _base()
    _neutral_stack(sim2, 'BB')           # 1+3 = 4 for blue
    g2 = Goal(0, 0.0, 0.0)
    sim2.goals.append(g2)
    for c in 'BBB':
        g2.rings.append(_ring(sim2, c))
    g2.corner = 'neg'
    assert score(sim2) == (0, 0, 0)      # max(0, 4 - 5)

    # negator only hits the ring's OWN alliance (example 3): red unaffected
    sim3 = _base()
    sim3.stakes['red'].append(_ring(sim3, 'R'))   # red +3
    _neutral_stack(sim3, 'BBBB')                  # blue +6
    g3 = Goal(0, 0.0, 0.0)
    sim3.goals.append(g3)
    for c in 'BBB':
        g3.rings.append(_ring(sim3, c))
    g3.corner = 'neg'
    assert score(sim3) == (3, 1, 2)      # red 3, blue 6-5=1

    # climb points are protected from the negator (SC6biii)
    sim3.robots[2].climbed = 3           # a blue robot climbs L3 (+12)
    assert score(sim3) == (3, 13, -10)   # blue 1 (ring) + 12 (climb)


def test_stakes_climb_high():
    sim = _base()
    sim.stakes['red'].append(_ring(sim, 'R'))       # top ring on red stake
    assert score(sim) == (3, 0, 3)
    sim.robots[0].climbed = 3
    sim.robots[1].climbed = 2
    assert score(sim) == (3 + 12 + 6, 0, 21)
    hid = _ring(sim, 'R')
    sim.stakes['high'].append(hid)
    sim.high_owner = 'R'
    # high ring: top 3 + bonus 3 + 2 per climbed red robot (2 climbed)
    assert score(sim) == (21 + 3 + 3 + 4, 0, 31)


def test_auton_seed():
    sim = _base()
    sim.auton_margin = -6.0
    assert score(sim) == (0, 0, -6)


def test_invariants_full_run():
    sim = CONFIGS['test_position']()
    run_match(sim, STRATEGIES['balanced'](), STRATEGIES['greedy-rings'](),
              seed=3, check=True)
    # ring conservation: every ring is in exactly one place
    placed = 0
    for ring in sim.rings:
        states = [ring.loose, ring.holder is not None, ring.on is not None]
        assert sum(bool(s) for s in states) == 1
        placed += 1
    assert placed == len(sim.rings)


def main():
    test_goal_and_corner_multipliers()
    test_negative_corner_negator()
    test_stakes_climb_high()
    test_auton_seed()
    test_invariants_full_run()
    print('scoring + invariants: PASS')


if __name__ == '__main__':
    main()
