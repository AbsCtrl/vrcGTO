"""Record matches as per-tick frame snapshots for the HTML visualizer.

A frame carries everything the renderer needs: robot poses + held objects +
a readable label of the macro action being executed, goal positions/loads/
corner status, loose rings, stake contents, and the live SC1 score.
Coordinates stay centered ([-72,72]^2); the JS side converts to pixels.
"""
import json
import os

from .core import DT, T_TICKS, score
from .engine import step
from .configs import CONFIGS
from .strategies import STRATEGIES, GTO

_CORNER_CODE = {None: 0, 'pos': 1, 'neg': 2}

# the visualizer plays the CURRENT gto -- i.e. the trained weights when a
# trained_weights.json exists at the repo root, else the hand-tuned defaults.
_TRAINED = None


def read_weights_file(path):
    """Load a weights JSON, tolerating whole-line `//` comments so the file
    can keep notes or alternative vectors commented out (strict JSON can't)."""
    with open(path, encoding='utf-8') as fh:
        body = ''.join(ln for ln in fh if not ln.lstrip().startswith('//'))
    return json.loads(body)


def trained_weights():
    global _TRAINED
    if _TRAINED is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for path in ('trained_weights.json',
                     os.path.join(root, 'trained_weights.json')):
            if os.path.exists(path):
                _TRAINED = read_weights_file(path)
                break
        else:
            _TRAINED = {}
    return _TRAINED


def make_strategy(name):
    if name == 'gto':
        w = trained_weights()
        return GTO(weights=w) if w else GTO()
    return STRATEGIES[name]()
CORNER_LABEL = {0: 'red-side -', 1: 'blue-side -',
                2: 'red-side +', 3: 'blue-side +'}


def _zone_name(z):
    if z == 'all':
        return 'field'
    if isinstance(z, tuple) and z[0] == 'corner':
        return CORNER_LABEL[z[1]] + ' corner'
    return str(z)


def _guard_name(tag):
    if isinstance(tag, tuple) and tag[0] == 'dump':
        return f'carry rings off {CORNER_LABEL[tag[1]]}'
    return {'park': 'park goal away', 'camp': 'camp own corner',
            'fallback': 'hold midfield', 'g': 'guard'}.get(
        tag, f'guard {tag}')


def macro_label(r):
    """Readable description of what a robot is doing right now."""
    if r.climbing:
        return f'climbing T{r.climbing[0]}'
    m = r.macro
    if m is None:
        return ''
    k = m.key
    kind = k[0]
    if kind == 'grab':
        return f'grab G{k[1] + 1}'
    if kind == 'collect':
        col = {'R': 'red rings', 'B': 'blue rings', 'any': 'rings'}[k[2]]
        return f'collect {col} ({_zone_name(k[1])})'
    if kind == 'eject':
        return f'eject {k[1]} ring' + ('s' if k[1] > 1 else '')
    if kind == 'load':
        return 'load rings on goal'
    if kind == 'stake':
        s = f'score on {k[1]} stake'
        return s + ' (keep 1)' if len(k) > 2 and k[2] else s
    if kind == 'place':
        return f'place goal in {CORNER_LABEL[k[1]]}'
    if kind == 'climb':
        return f'go climb T{k[1]}'
    if kind == 'high':
        return 'score high stake'
    if kind == 'block':
        return f'block R{k[1] + 1}'
    if kind == 'guard':
        return _guard_name(k[1])
    if kind == 'hold':
        return 'wait'
    return kind


def snapshot(sim):
    pr, pb, m = score(sim)
    fr = {'pr': pr, 'pb': pb, 'm': m,
          'rb': [], 'gl': [], 'lr': [], 'st': {}}
    for r in sim.robots:
        fr['rb'].append([
            round(r.x, 1), round(r.y, 1),
            round(r.dirc, 3), round(r.dirs, 3),
            -1 if r.goal is None else r.goal,
            ''.join(sim.rings[t].color for t in r.rings),
            r.climbed,
            r.climbing[0] if r.climbing else 0,
            macro_label(r)])
    for g in sim.goals:
        fr['gl'].append([
            round(g.x, 1), round(g.y, 1),
            -1 if g.possessed_by is None else g.possessed_by,
            _CORNER_CODE[g.corner],
            ''.join(sim.rings[t].color for t in g.rings)])
    for ring in sim.rings:
        if ring.loose:
            fr['lr'].append([round(ring.x, 1), round(ring.y, 1), ring.color])
    for name, rids in sim.stakes.items():
        fr['st'][name] = ''.join(sim.rings[t].color for t in rids)
    return fr


def record_match(cfg_name, red_name, blue_name, seed=0, mirror=False):
    """Run one episode, returning meta + 1051 frames. With mirror=True the
    sim is the exact mirror of the config and the strategies swap colors --
    pairing the two recordings visualizes the antisymmetry unit test."""
    sim = CONFIGS[cfg_name]()
    rn, bn = red_name, blue_name
    if mirror:
        sim = sim.mirrored()
        rn, bn = blue_name, red_name
    sim.seed(seed)
    strats = {'R': make_strategy(rn), 'B': make_strategy(bn)}
    frames = [snapshot(sim)]
    while sim.t < T_TICKS:
        step(sim, strats)
        frames.append(snapshot(sim))
    label = f'{cfg_name}: {rn} (red) vs {bn} (blue)'
    if mirror:
        label = f'mirror(C): {rn} (red) vs {bn} (blue)'
    return {'label': label, 'config': cfg_name, 'red': rn, 'blue': bn,
            'seed': seed, 'mirror': mirror, 'dt': DT,
            'alliances': [r.alliance for r in sim.robots],
            'frames': frames}
