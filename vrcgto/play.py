"""Run / evaluate gto with TRAINED weights (trained_weights.json).

  python -m vrcgto.play                     # scorecard: trained gto vs every
                                            # strategy across the asym configs
  python -m vrcgto.play balanced            # trained gto vs balanced per config
  python -m vrcgto.play copycat asym_rings --viz   # + write a replay .html

Weights load from trained_weights.json at the repo root by default (--weights
PATH overrides). With no weights file it falls back to the hand-tuned
defaults and says so. Margins are color-symmetric: + = trained gto ahead.
"""
import argparse
import os

from .configs import CONFIGS
from .strategies import STRATEGIES, GTO
from .engine import run_match
from .record import read_weights_file

ASYM = ['asym_rings', 'asym_goals', 'test_position']


def load_weights(path):
    return read_weights_file(path) if path and os.path.exists(path) else {}


def h2h(weights, opp, cfg, seed=0):
    """Color-symmetric margin of gto(weights) vs opp on one config."""
    m_red = run_match(CONFIGS[cfg](), GTO(weights), STRATEGIES[opp](), seed)[2]
    m_blue = run_match(CONFIGS[cfg](), STRATEGIES[opp](), GTO(weights), seed)[2]
    return (m_red - m_blue) / 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    opp_choices = [s for s in STRATEGIES if s != 'gto']
    ap.add_argument('opponent', nargs='?', choices=opp_choices)
    ap.add_argument('config', nargs='?', choices=list(CONFIGS))
    ap.add_argument('--weights', default='trained_weights.json')
    ap.add_argument('--viz', action='store_true',
                    help='also write a replay .html (needs opponent + config)')
    args = ap.parse_args()

    w = load_weights(args.weights)
    if w:
        print(f'weights: TRAINED ({args.weights})')
        print('  ' + '  '.join(f'{k}={v:.2f}' for k, v in w.items()))
    else:
        print('weights: hand-tuned defaults (no trained_weights.json found)')

    configs = [args.config] if args.config else ASYM
    opps = [args.opponent] if args.opponent else opp_choices
    print()
    for opp in opps:
        cells = '  '.join(f'{cfg}: {h2h(w, opp, cfg):+5.1f}' for cfg in configs)
        print(f'  gto vs {opp:<13} {cells}')

    if args.viz and args.opponent and args.config:
        from .visualize import write_replay      # uses trained gto via record
        os.makedirs('viz', exist_ok=True)
        p = write_replay('viz', args.config, 'gto', args.opponent)
        print(f'\nwrote replay (trained gto): {p}')


if __name__ == '__main__':
    main()
