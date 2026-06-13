"""The RL wrapper must faithfully BE the frozen game, and its action mask /
obs encoder must be well-formed. These guard the M1 scaffolding that the
self-play training (M2+) builds on.

Run:  python -m tests.test_rlenv   (or pytest)
"""
import sys
import os
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrcgto.rlenv import (rollout, faithful_check, action_coverage,
                          legal_actions, encode_obs)
from vrcgto.configs import CONFIGS
from vrcgto.strategies import STRATEGIES


def test_env_is_the_game():
    # env-driven scripted gto == engine.run_match margin, every config
    assert faithful_check(seed=0) == []
    assert faithful_check(seed=3) == []


def test_obs_is_fixed_length_and_mirror_relative():
    # every alliance/tick yields the same-width vector; a mirrored config
    # seen from the swapped alliance encodes identically (single shared
    # policy plays both sides)
    s1 = CONFIGS['video_start']()
    s2 = CONFIGS['video_start']().mirrored()
    o_r = encode_obs(s1, 'R')
    o_b = encode_obs(s2, 'B')
    assert len(o_r) == len(o_b) == 71
    assert o_r == o_b           # mirror(C) from blue's frame == C from red's


def test_action_mask_nonempty_and_legal_keys():
    sim = CONFIGS['video_start']()
    for r in sim.robots:
        acts = legal_actions(sim, r)
        assert acts, 'action mask must never be empty (Hold is always legal)'
        assert acts[0][0] == ('hold',)
        # every entry is (key_tuple, macro_with_matching_key)
        for key, macro in acts:
            assert macro.key == key


def test_random_policy_runs():
    rng = random.Random(0)

    def pol(obs, legal):
        return rng.randrange(len(legal))

    r = rollout(pol, STRATEGIES['gto'](), cfg='video_start', seed=1)
    assert r['steps'] and r['obs_dim'] == 71
    assert isinstance(r['margin'], float)


def test_scripted_coverage_high():
    # the discrete action set represents almost all scripted-gto choices
    assert action_coverage(seed=0) >= 0.90


def main():
    test_env_is_the_game()
    print('  ok env == run_match (faithful)')
    test_obs_is_fixed_length_and_mirror_relative()
    print('  ok obs fixed-length + mirror-relative')
    test_action_mask_nonempty_and_legal_keys()
    print('  ok action mask well-formed')
    test_random_policy_runs()
    print('  ok random-policy rollout valid')
    test_scripted_coverage_high()
    print('  ok action-set coverage >= 90%')
    print('rlenv: PASS')


if __name__ == '__main__':
    main()
