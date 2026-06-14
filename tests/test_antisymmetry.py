"""THE unit test from the spec: margin(C) == -margin(mirror(C)) under a
mirrored RNG seed -- EXACT floating-point equality, for every config,
including ones where the seeded same-target tiebreak may fire.

Run:  python -m tests.test_antisymmetry   (or pytest)
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.configs import CONFIGS
from vrcgto.strategies import STRATEGIES
from vrcgto.engine import run_match

PAIRS = [('greedy-rings', 'goal-hoarder'),
         ('balanced', 'corner-camper'),
         ('greedy-rings', 'balanced'),
         ('corner-camper', 'goal-hoarder'),
         ('balanced', 'balanced'),
         ('gto', 'gto'),
         ('gto', 'balanced'),
         ('gto', 'greedy-rings'),
         ('goal-hoarder', 'gto'),
         ('copycat', 'copycat'),
         ('copycat', 'gto'),
         ('gto', 'copycat'),
         ('copycat', 'balanced'),
         ('double-corner-camp', 'double-corner-camp'),
         ('double-corner-camp', 'gto'),
         ('gto', 'double-corner-camp'),
         ('double-corner-camp', 'balanced'),
         ('double-corner-camp', 'copycat'),
         ('hybrid', 'hybrid'),
         ('hybrid', 'gto'),
         ('gto', 'hybrid'),
         ('hybrid', 'double-corner-camp'),
         ('hybrid', 'balanced')]


def check(cfg_name, a, b, seed):
    s1 = CONFIGS[cfg_name]()
    s2 = CONFIGS[cfg_name]().mirrored()
    _, _, m1 = run_match(s1, STRATEGIES[a](), STRATEGIES[b](), seed=seed)
    _, _, m2 = run_match(s2, STRATEGIES[b](), STRATEGIES[a](), seed=seed)
    assert m1 == -m2, (f'{cfg_name} {a} vs {b} seed={seed}: '
                       f'margin {m1} != -({m2})')
    return m1


def test_antisymmetry():
    for cfg_name in CONFIGS:
        for a, b in PAIRS:
            check(cfg_name, a, b, seed=7)


def main():
    for cfg_name in CONFIGS:
        for a, b in PAIRS:
            m = check(cfg_name, a, b, seed=7)
            print(f'  ok  {cfg_name:14s} {a:14s} vs {b:14s} margin {m:+.0f}')
    print('antisymmetry: PASS (exact)')


if __name__ == '__main__':
    main()
