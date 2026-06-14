"""M2 trainer: learn the gto value weights by SELF-PLAY, with zero
dependencies. This is the first real "train it" step on the scaling roadmap
(rlenv.py is M1). It optimizes the 8-D weight vector that `GTO` exposes
(GTO_DEFAULT_W) to maximize the zero-sum score margin, using the
derivative-free Cross-Entropy Method (CEM) so no tensor library / autodiff
is needed -- the deterministic, cheap engine is the only thing in the loop.

Why CEM + self-play (and how it scales):
  - Fitness of a weight vector = its color-symmetric head-to-head margin
    against an opponent POOL, averaged over configs/seeds. (Color-symmetric =
    play both red and blue and average, so there is no side bias.)
  - The pool is the 4 scripted archetypes PLUS the current incumbent gto.
    Adding the incumbent makes it FICTITIOUS SELF-PLAY: a new vector must not
    only beat the baselines but also not lose to a copy of itself -> it is
    pushed toward robust (less exploitable) play, not a narrow counter.
  - "How exploitable is it?" is measured directly: `exploit()` trains a
    best-response vector AGAINST a frozen gto and reports how much that
    exploiter wins by. Driving that gap down is the operational definition of
    approaching GTO (same yardstick as AlphaStar / Pluribus).

To scale up (M3): swap CEM for PPO and the linear weight vector for a network
over rlenv's obs/action interface, and grow the pool into an AlphaStar-style
league with PFSP opponent sampling. The fitness/exploitability scaffolding
here is exactly what that loop also needs.

Run:  python -m vrcgto.train            # short self-play demo (~1 min)
      python -m vrcgto.train --gens 12  # longer run
"""
import argparse
import json
import os
import random
import statistics
import time

from .configs import CONFIGS
from .strategies import (STRATEGIES, GTO, GTO_DEFAULT_W, GTO_WEIGHT_KEYS)
from .engine import run_match

ARCHETYPES = ('greedy-rings', 'goal-hoarder', 'corner-camper', 'balanced')

# per-weight lower bounds (keep the value model sane: positive scales, a
# commitment bonus >= 1 so "continue current macro" is never a penalty, a
# distance scale that can't collapse to zero).
_MIN = {k: 0.1 for k in GTO_WEIGHT_KEYS}
_MIN['dist_scale'] = 8.0
_MIN['commit'] = 1.0
_MAX = 200.0


def vec_to_weights(vec):
    return {k: vec[i] for i, k in enumerate(GTO_WEIGHT_KEYS)}


def weights_to_vec(w):
    return [float(w[k]) for k in GTO_WEIGHT_KEYS]


def _clamp(vec):
    return [max(_MIN[k], min(_MAX, v)) for k, v in zip(GTO_WEIGHT_KEYS, vec)]


def head_to_head(weights, opp_factory, cfg, seed):
    """gto(weights)'s color-symmetric margin vs an opponent on one config:
    play gto as red and as blue, average. + = gto ahead."""
    m_red = run_match(CONFIGS[cfg](), GTO(weights), opp_factory(), seed)[2]
    m_blue = run_match(CONFIGS[cfg](), opp_factory(), GTO(weights), seed)[2]
    return (m_red - m_blue) / 2.0


def fitness(weights, opponents, configs, seeds):
    """Mean color-symmetric margin of gto(weights) over the opponent pool."""
    vals = [head_to_head(weights, fac, cfg, seed)
            for _name, fac in opponents
            for cfg in configs for seed in seeds]
    return statistics.fmean(vals)


def _archetype_pool():
    return [(n, (lambda n=n: STRATEGIES[n]())) for n in ARCHETYPES]


# the training pool ALSO includes two exploiters: the reactive `copycat`
# (steals banked corners / tops stakes) and the `double-corner-camp` siege
# bot (fills two goals and CAMPS both + corners through the SG11 lock).
# Without opponents that punish corner neglect, self-play has no reason to
# value steal / corner_scarcity / defense and tunes them down; with these two
# present, contesting AND defending corners is rewarded -- camp pressure from
# one side, steal pressure from the other.
TRAIN_OPPONENTS = ARCHETYPES + ('copycat', 'double-corner-camp', 'hybrid')


def _train_pool():
    return [(n, (lambda n=n: STRATEGIES[n]())) for n in TRAIN_OPPONENTS]


def self_play_train(gens=6, pop=12, elite=4, configs=('video_start',),
                    seeds=(0,), rng=None, verbose=True):
    """CEM with fictitious self-play: each generation evaluates candidates
    against the archetypes + the current incumbent gto, then refits the
    sampling distribution to the elite and updates the incumbent."""
    rng = rng or random.Random(0)
    mu = weights_to_vec(GTO_DEFAULT_W)
    sigma = [max(1.0, abs(x) * 0.6) for x in mu]
    incumbent = dict(GTO_DEFAULT_W)
    history = []
    # keep the BEST generation's mean (by elite-mean fitness), not just the
    # final one -- the CEM distribution can drift/over-explore late, so the
    # last incumbent is not necessarily the strongest.
    best_inc, best_score = dict(incumbent), -1e30
    for gen in range(gens):
        pool = _train_pool()
        pool.append(('gto*', (lambda iw=dict(incumbent): GTO(iw))))
        # sample population; always keep the current mean as a candidate
        cands = [_clamp(mu)]
        for _ in range(pop - 1):
            cands.append(_clamp([rng.gauss(mu[i], sigma[i])
                                 for i in range(len(mu))]))
        scored = sorted(((fitness(vec_to_weights(v), pool, configs, seeds), v)
                         for v in cands), key=lambda t: -t[0])
        elites = [v for _f, v in scored[:elite]]
        mu = [statistics.fmean(e[i] for e in elites) for i in range(len(mu))]
        sigma = [max(0.3, statistics.pstdev([e[i] for e in elites]))
                 for i in range(len(mu))]
        incumbent = vec_to_weights(_clamp(mu))
        elite_mean = statistics.fmean(s for s, _ in scored[:elite])
        if elite_mean > best_score:
            best_score, best_inc = elite_mean, dict(incumbent)
        history.append(scored[0][0])
        if verbose:
            print(f'  gen {gen:2d}: best vs pool {scored[0][0]:+5.2f}   '
                  f'elite mean {elite_mean:+5.2f}')
    return best_inc, history


def exploit(target_weights, gens=5, pop=12, elite=4, configs=('video_start',),
            seeds=(0,), rng=None):
    """Approximate exploitability: CEM-train a best-response gto vector that
    MAXIMIZES margin against a FROZEN gto(target_weights). Returns the best
    exploiter advantage found (>0 means the target is exploitable by that
    much; closer to 0 is closer to unexploitable)."""
    rng = rng or random.Random(1)
    frozen = dict(target_weights)
    pool = [('target', (lambda fw=frozen: GTO(fw)))]
    mu = weights_to_vec(GTO_DEFAULT_W)
    sigma = [max(1.0, abs(x) * 0.6) for x in mu]
    best = -1e9
    for _gen in range(gens):
        cands = [_clamp(mu)]
        for _ in range(pop - 1):
            cands.append(_clamp([rng.gauss(mu[i], sigma[i])
                                 for i in range(len(mu))]))
        scored = sorted(((fitness(vec_to_weights(v), pool, configs, seeds), v)
                         for v in cands), key=lambda t: -t[0])
        elites = [v for _f, v in scored[:elite]]
        mu = [statistics.fmean(e[i] for e in elites) for i in range(len(mu))]
        sigma = [max(0.3, statistics.pstdev([e[i] for e in elites]))
                 for i in range(len(mu))]
        best = max(best, scored[0][0])
    return best


def mirror_exact(weights, cfg='video_start', seed=7):
    """A trained gto must still satisfy margin(C) == -margin(mirror C)."""
    s1 = CONFIGS[cfg]()
    s2 = CONFIGS[cfg]().mirrored()
    m1 = run_match(s1, GTO(weights), STRATEGIES['balanced'](), seed)[2]
    m2 = run_match(s2, STRATEGIES['balanced'](), GTO(weights), seed)[2]
    return m1 == -m2


def save_weights(weights, path):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(weights, fh, indent=2, sort_keys=True)


def _print_weight_table(default, trained):
    print(f'\n  {"weight":<16}{"default":>10}{"trained":>10}{"delta":>10}')
    for k in GTO_WEIGHT_KEYS:
        d, t = default[k], trained[k]
        print(f'  {k:<16}{d:>10.2f}{t:>10.2f}{t - d:>+10.2f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gens', type=int, default=6)
    ap.add_argument('--pop', type=int, default=12)
    ap.add_argument('--elite', type=int, default=4)
    ap.add_argument('--configs', nargs='+', default=['video_start'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--out', default='trained_weights.json')
    args = ap.parse_args()
    cfgs, seeds = tuple(args.configs), tuple(args.seeds)

    arche = _archetype_pool()
    cc = [('copycat', (lambda: STRATEGIES['copycat']()))]
    base_fit = fitness(GTO_DEFAULT_W, arche, cfgs, seeds)
    base_cc = fitness(GTO_DEFAULT_W, cc, cfgs, seeds)
    print(f'baseline gto (hand-tuned): vs archetypes {base_fit:+.2f}, '
          f'vs copycat exploiter {base_cc:+.2f}')

    print(f'\nself-play CEM: {args.gens} gens x {args.pop} pop '
          f'(elite {args.elite}), configs={list(cfgs)} seeds={list(seeds)}')
    t0 = time.time()
    trained, history = self_play_train(args.gens, args.pop, args.elite,
                                       cfgs, seeds)
    dt = time.time() - t0

    trained_fit = fitness(trained, arche, cfgs, seeds)
    trained_cc = fitness(trained, cc, cfgs, seeds)
    _print_weight_table(GTO_DEFAULT_W, trained)
    print(f'\n  learning curve (best-vs-pool/gen): '
          f'{" ".join(f"{h:+.1f}" for h in history)}')
    print(f'  vs archetypes:  hand-tuned {base_fit:+.2f}  ->  '
          f'trained {trained_fit:+.2f}   '
          f'({trained_fit - base_fit:+.2f})')
    print(f'  vs copycat:     hand-tuned {base_cc:+.2f}  ->  '
          f'trained {trained_cc:+.2f}   '
          f'({trained_cc - base_cc:+.2f})  '
          f'<- the exploiter is what forces corner/steal value')

    exp_base = exploit(GTO_DEFAULT_W, configs=cfgs, seeds=seeds)
    exp_tr = exploit(trained, configs=cfgs, seeds=seeds)
    print(f'  approx exploitability (best-response edge, lower=better): '
          f'hand-tuned {exp_base:+.2f}  ->  trained {exp_tr:+.2f}')

    ok = mirror_exact(trained)
    print(f'  trained gto mirror-exact (margin(C) == -margin(mirror C)): '
          f'{"YES" if ok else "NO"}')

    save_weights(trained, args.out)
    print(f'\n[{dt:.0f}s] saved learned weights -> {args.out}')
    print('use them with:  GTO(weights=json.load(open("'
          + args.out + '")))')


if __name__ == '__main__':
    main()
