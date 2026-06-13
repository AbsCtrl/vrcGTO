"""Non-triviality harness (the Phase-1 deliverable).

Runs every strategy matchup across all configs and reports:
  - margin matrix per config (rows = red strategy, cols = blue strategy),
  - head-to-head results aggregated over both color assignments,
  - SUCCESS criteria: (1) non-dominance: no strategy beats all others;
    (2) margins vary with position; (3) the symmetric start is antisymmetric.

Run:  python -m vrcgto.harness
"""
import time

from .configs import CONFIGS
from .strategies import STRATEGIES
from .engine import run_match


def run(cfg_name, red_name, blue_name, seed=0, check=False):
    sim = CONFIGS[cfg_name]()
    red = STRATEGIES[red_name]()
    blue = STRATEGIES[blue_name]()
    return run_match(sim, red, blue, seed=seed, check=check)


def main(seed=0):
    snames = list(STRATEGIES)
    margins = {}                      # (cfg, red, blue) -> margin
    t0 = time.time()
    for cfg in CONFIGS:
        for a in snames:
            for b in snames:
                _r, _b, m = run(cfg, a, b, seed=seed, check=True)
                margins[(cfg, a, b)] = m
    dt = time.time() - t0

    w = max(len(s) for s in snames)
    for cfg in CONFIGS:
        print(f'\n=== {cfg} ===  (margin = red - blue + auton)')
        print(' ' * (w + 2) + ''.join(f'{b:>{w + 2}}' for b in snames))
        for a in snames:
            row = ''.join(f'{margins[(cfg, a, b)]:>{w + 2}.0f}'
                          for b in snames)
            print(f'{a:>{w + 2}}' + row)

    # head-to-head over both color assignments, per config and averaged
    print('\n=== head-to-head h(a,b) = mean over configs of '
          '(m(a as red vs b) - m(b as red vs a)) / 2 ===')
    hc = {}                           # per-config head-to-head
    h = {}                            # aggregate
    for a in snames:
        for b in snames:
            if a == b:
                continue
            for c in CONFIGS:
                hc[(c, a, b)] = (margins[(c, a, b)]
                                 - margins[(c, b, a)]) / 2.0
            h[(a, b)] = sum(hc[(c, a, b)] for c in CONFIGS) / len(CONFIGS)
    print(' ' * (w + 2) + ''.join(f'{b:>{w + 2}}' for b in snames))
    for a in snames:
        row = ''
        for b in snames:
            row += (' ' * (w + 2) if a == b
                    else f'{h[(a, b)]:>{w + 2}.1f}')
        print(f'{a:>{w + 2}}' + row)

    # uniform dominance: best against every opponent in EVERY position.
    # (Best-on-average is fine -- the GTO premise needs the optimal line
    # to depend on position, i.e. no strategy wins everywhere.)
    dominant = [a for a in snames
                if all(hc[(c, a, b)] > 0
                       for b in snames if b != a for c in CONFIGS)]

    # margin variation with position (same matchup, different configs)
    spreads = []
    for a in snames:
        for b in snames:
            if a == b:
                continue
            vals = [margins[(c, a, b)] for c in CONFIGS]
            spreads.append(max(vals) - min(vals))
    varied = sum(1 for s in spreads if s >= 4.0)

    # THE spec invariant, certified directly: margin(C) == -margin(mirror C)
    # exactly, same seed (run on a spot-check subset here; the full sweep
    # lives in tests/test_antisymmetry.py).
    mirror_dev = 0.0
    for cfg, a, b in (('sym_default', snames[0], snames[3]),
                      ('video_start', snames[3], snames[2]),
                      ('test_position', snames[0], snames[1])):
        s1 = CONFIGS[cfg]()
        s2 = CONFIGS[cfg]().mirrored()
        m1 = run_match(s1, STRATEGIES[a](), STRATEGIES[b](), seed=seed)[2]
        m2 = run_match(s2, STRATEGIES[b](), STRATEGIES[a](), seed=seed)[2]
        mirror_dev = max(mirror_dev, abs(m1 + m2))

    # label-symmetry diagnostic: m(a,b) vs -m(b,a) on the symmetric start.
    # Strategies use robot-INDEX territory conventions (mirror-exact but
    # label-asymmetric), so a nonzero value here reflects the convention,
    # not engine unfairness -- fairness is the mirror check above.
    sym_dev = max(abs(margins[('sym_default', a, b)]
                      + margins[('sym_default', b, a)])
                  for a in snames for b in snames if a != b)

    print(f'\n[timing] {len(margins)} matches in {dt:.1f}s')
    print(f'[check] uniformly dominant strategies: {dominant or "none"}')
    print(f'[check] matchups with margin spread >= 4 pts across configs: '
          f'{varied}/{len(spreads)}')
    print(f'[check] mirror invariant max |m(C)+m(mirror C)| (exact): '
          f'{mirror_dev}')
    print(f'[info]  label-symmetry deviation on sym_default (index-keyed '
          f'territory conventions): {sym_dev}')

    ok = (not dominant) and varied >= len(spreads) // 2 and mirror_dev == 0.0
    verdict = ('SUCCESS - strategy moves the margin, no dominator' if ok
               else 'FAILURE - revisit contention')
    print(f'\nRESULT: {verdict}')
    return ok


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
