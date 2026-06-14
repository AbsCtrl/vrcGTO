"""Ad-hoc jam/thrash probe (not a unit test). Runs a matchup and reports,
per robot: longest contiguous STALL window (ticks barely moving while not
climbing) and the time span it covers, plus the macro-switch count (thrash).

  python -m tests._trace gto copycat test_position
  python -m tests._trace            # default sweep over the viz matchups
"""
import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.configs import CONFIGS
from vrcgto.core import T_TICKS
from vrcgto.engine import step
from vrcgto.record import make_strategy
from vrcgto.strategies import STRATEGIES

MOVE_EPS = 1.0          # inches/tick below which a grounded robot is "stuck"
# Only MOVE-actions count as a jam when stationary: a robot travelling to a
# target that makes no headway is a real jam, but guard/block/hold/camp are
# stationary BY DESIGN (deliberate denial / waiting), not jams.
MOVE_KINDS = {'grab', 'place', 'collect', 'eject'}


def trace(cfg, red, blue, seed=0, trained=False):
    sim = CONFIGS[cfg]()
    if trained:
        strats = {'R': make_strategy(red), 'B': make_strategy(blue)}
    else:
        strats = {'R': STRATEGIES[red](), 'B': STRATEGIES[blue]()}
    n = len(sim.robots)
    prev = [(r.x, r.y) for r in sim.robots]
    run = [0] * n            # current stall run length
    best = [0] * n           # longest stall run
    best_span = [(0, 0)] * n
    run_start = [0] * n
    switches = [0] * n
    last_key = [None] * n
    while sim.t < T_TICKS:
        t = sim.t
        step(sim, strats)
        for i, r in enumerate(sim.robots):
            k = r.macro.key if r.macro is not None else None
            if k != last_key[i]:
                switches[i] += 1
                last_key[i] = k
            moved = math.hypot(r.x - prev[i][0], r.y - prev[i][1])
            climbing = r.climbing or r.climbed
            is_move = k is not None and k[0] in MOVE_KINDS
            if moved < MOVE_EPS and is_move and not climbing:
                if run[i] == 0:
                    run_start[i] = t
                run[i] += 1
                if run[i] > best[i]:
                    best[i] = run[i]
                    best_span[i] = (run_start[i], t)
            else:
                run[i] = 0
            prev[i] = (r.x, r.y)
    return best, best_span, switches


def report(cfg, red, blue, trained=False):
    best, span, sw = trace(cfg, red, blue, trained=trained)
    tag = ' [trained]' if trained else ''
    print(f'{cfg:<14} {red} vs {blue}{tag}')
    for i in range(len(best)):
        s0, s1 = span[i]
        print(f'   R{i}: longest stall {best[i]:3d} ticks '
              f'({s0/10:.1f}-{s1/10:.1f}s)   switches {sw[i]}')


if __name__ == '__main__':
    if len(sys.argv) >= 4:
        report(sys.argv[3], sys.argv[1], sys.argv[2],
               trained='--trained' in sys.argv)
    else:
        for r, b in (('gto', 'copycat'), ('gto', 'gto'),
                     ('copycat', 'gto'), ('gto', 'balanced')):
            for c in ('test_position', 'asym_rings', 'asym_goals'):
                report(c, r, b, trained=True)
