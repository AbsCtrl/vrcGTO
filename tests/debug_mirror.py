"""Lockstep mirror debugger: steps C and mirror(C) together and reports the
first tick where the mirrored state stops matching exactly."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.configs import CONFIGS
from vrcgto.strategies import STRATEGIES
from vrcgto.engine import step
from vrcgto.core import T_TICKS


def compare(s1, s2, t):
    errs = []
    for r1, r2 in zip(s1.robots, s2.robots):
        if r1.x != -r2.x or r1.y != r2.y:
            errs.append(f'R{r1.idx} pos ({r1.x},{r1.y}) vs ({r2.x},{r2.y})')
        if r1.dirc != -r2.dirc or r1.dirs != r2.dirs:
            errs.append(f'R{r1.idx} dir ({r1.dirc},{r1.dirs}) vs '
                        f'({r2.dirc},{r2.dirs})')
        if r1.v != r2.v or r1.w != -r2.w:
            errs.append(f'R{r1.idx} vel v {r1.v} vs {r2.v}, w {r1.w} vs {r2.w}')
        if r1.goal != r2.goal or r1.rings != r2.rings:
            errs.append(f'R{r1.idx} hold {r1.goal}/{r1.rings} vs '
                        f'{r2.goal}/{r2.rings}')
        if r1.climbed != r2.climbed or (r1.climbing is None) != (r2.climbing is None):
            errs.append(f'R{r1.idx} climb {r1.climbing}/{r1.climbed} vs '
                        f'{r2.climbing}/{r2.climbed}')
        k1 = r1.macro.key if r1.macro else None
        k2 = r2.macro.key if r2.macro else None
        if (k1 is None) != (k2 is None) or (k1 and k2 and k1[0] != k2[0]):
            errs.append(f'R{r1.idx} macro {k1} vs {k2}')
    for g1, g2 in zip(s1.goals, s2.goals):
        if g1.x != -g2.x or g1.y != g2.y or g1.rings != g2.rings \
                or g1.possessed_by != g2.possessed_by or g1.corner != g2.corner:
            errs.append(f'G{g1.id} ({g1.x},{g1.y},{g1.rings},{g1.possessed_by},'
                        f'{g1.corner}) vs ({g2.x},{g2.y},{g2.rings},'
                        f'{g2.possessed_by},{g2.corner})')
    for r1, r2 in zip(s1.rings, s2.rings):
        if r1.x != -r2.x or r1.y != r2.y or r1.holder != r2.holder:
            errs.append(f'ring{r1.id} ({r1.x},{r1.y},h={r1.holder},on={r1.on}) '
                        f'vs ({r2.x},{r2.y},h={r2.holder},on={r2.on})')
    sw = {'red': 'blue', 'blue': 'red', 'n_bottom': 'n_bottom',
          'n_top': 'n_top', 'high': 'high'}
    for name in s1.stakes:
        if s1.stakes[name] != s2.stakes[sw[name]]:
            errs.append(f'stake {name} {s1.stakes[name]} vs '
                        f'{s2.stakes[sw[name]]}')
    if errs:
        print(f'--- divergence at tick {t} ({t*0.1:.1f}s) ---')
        for e in errs[:12]:
            print('  ', e)
        return False
    return True


def main(cfg='sym_default', a='balanced', b='corner-camper', seed=7):
    s1 = CONFIGS[cfg]()
    s2 = CONFIGS[cfg]().mirrored()
    s1.seed(seed)
    s2.seed(seed)
    st1 = {'R': STRATEGIES[a](), 'B': STRATEGIES[b]()}
    st2 = {'R': STRATEGIES[b](), 'B': STRATEGIES[a]()}
    for t in range(T_TICKS):
        step(s1, st1)
        step(s2, st2)
        if not compare(s1, s2, t):
            return
    print('no divergence over full episode')


if __name__ == '__main__':
    main(*sys.argv[1:4]) if len(sys.argv) > 1 else main()
