"""RL scaffolding: the bridge from the *scripted* AGENT layer to a *trained*
one. This is how the project scales toward true (GTO / Nash-equilibrium)
play via self-play, in the AlphaStar / OpenAI Five lineage the spec calls for.

Design (why this is tractable where raw-control RL is not):
  - ENVIRONMENT is frozen. `engine.step` + `core.score` are the exact,
    deterministic, mirror-symmetric transition + reward. Calibrated, never
    "trained" -- only the AGENT learns. (Two-layer separation, per the spec.)
  - It is a 2-team ZERO-SUM Markov Game with full information: 4 robots, the
    two alliances adversarial, reward = final score margin. "GTO" here = the
    Nash equilibrium of that game; self-play approaches it.
  - Actions are MACRO-level (grab/collect/load/score/place/climb/...), not
    (v,w) control. The macro vocabulary collapses the horizon from 1050 ticks
    to a few dozen decisions and the branching to ~a dozen legal options --
    the single most important reason a small team can train this.

This module exposes the three RL primitives over the frozen engine:
  encode_obs(sim, alliance) -> fixed-length, ALLIANCE-RELATIVE feature vector
      (blue sees the field x-mirrored, so ONE shared policy plays both sides
      and the learned value automatically respects the antisymmetry invariant)
  legal_actions(sim, robot) -> [(key, macro), ...]  the action mask this tick
  rollout(red, blue, ...)   -> full-episode trajectory + terminal margin,
      where red/blue are EITHER a scripted Strategy (faithful baseline /
      behavior-cloning target) OR a callable policy(obs, legal_keys) -> index.

Driving rollout() with the scripted gto reproduces the harness margin exactly
-- proof the wrapper is the real game, not a re-implementation.

The training loop itself (PPO / league self-play / exploitability eval) is the
next milestone and is sketched in `scaling_notes()`; it needs a tensor lib +
distributed actors and is intentionally not imported here so this stays
dependency-free and runnable in-repo.
"""
from .core import (T_TICKS, STAKE_CAP, CORNERS, PROTECT_S, score)
from .engine import step
from .configs import CONFIGS
from .macros import (Hold, GrabGoal, CollectRings, EjectRings, LoadGoal,
                     ReleaseGoal, ScoreOnStake, PlaceInCorner, Climb,
                     ScoreHigh, Block, Guard, ZONE_ALL)
from .strategies import (STRATEGIES, goal_ring_value, corner_to_defend,
                         pos_corner_for, role_of)


# --------------------------------------------------------------- observation
def encode_obs(sim, alliance):
    """Flat float features from `alliance`'s point of view. Blue's frame is
    the red frame x-mirrored (sgn = -1), so a single policy is symmetric."""
    sgn = 1.0 if alliance == 'R' else -1.0
    opp = 'B' if alliance == 'R' else 'R'
    f = [sim.time_left_s() / (T_TICKS * 0.1)]
    own = [r for r in sim.robots if r.alliance == alliance]
    ops = [r for r in sim.robots if r.alliance != alliance]
    for r in own + ops:
        f += [sgn * r.x / 72.0, r.y / 72.0, sgn * r.dirc, r.dirs,
              r.ring_count() / 2.0,
              1.0 if r.goal is not None else 0.0,
              r.climbed / 3.0]
    for g in sim.goals:
        poss = (0.0 if g.possessed_by is None
                else (1.0 if sim.robots[g.possessed_by].alliance == alliance
                      else -1.0))
        f += [sgn * g.x / 72.0, g.y / 72.0,
              goal_ring_value(sim, g, alliance) / 6.0,
              goal_ring_value(sim, g, opp) / 6.0,
              {None: 0.0, 'pos': 1.0, 'neg': -1.0}[g.corner],
              poss]
    own_stake = 'red' if alliance == 'R' else 'blue'
    opp_stake = 'blue' if alliance == 'R' else 'red'
    for name in (own_stake, opp_stake, 'n_bottom', 'n_top', 'high'):
        rids = sim.stakes[name]
        f += [sum(1 for t in rids if sim.rings[t].color == alliance) / 6.0,
              sum(1 for t in rids if sim.rings[t].color == opp) / 6.0]
    f += [sum(1 for r in sim.rings if r.loose and r.color == alliance) / 24.0,
          sum(1 for r in sim.rings if r.loose and r.color == opp) / 24.0]
    return tuple(f)


OBS_DIM = None   # set on first encode; see _set_obs_dim


# ------------------------------------------------------------- action space
def legal_actions(sim, r):
    """The discrete, parameterized MACRO action set available to robot r this
    tick (the policy's action mask). Always includes Hold, so the list is
    never empty. Keys are mirror-invariant where it matters (goal/robot ids);
    corner indices are positional but only ever compared within one world."""
    A = r.alliance
    acts = [(('hold',), Hold(5))]
    if r.climbing or r.climbed:
        if r.climbed == 3 and not sim.stakes['high'] and r.ring_count():
            acts.append((('high',), ScoreHigh()))
        return acts
    acts.append((('climb', 3), Climb(3)))
    if r.goal is None:
        for g in sim.goals:
            if g.possessed_by is not None:
                continue
            if g.corner == 'pos' and sim.time_left_s() <= PROTECT_S:
                continue
            acts.append((('grab', g.id), GrabGoal(g.id)))
    else:
        acts.append((('release',), ReleaseGoal()))
        for ci, (cx, cy, sign) in enumerate(CORNERS):
            if sign == 'pos' and sim.time_left_s() <= PROTECT_S:
                continue
            acts.append((('place', ci), PlaceInCorner(ci)))
        if (any(sim.rings[t].color == A for t in r.rings)
                and len(sim.goals[r.goal].rings) < 6):
            acts.append((('load',), LoadGoal()))
        # camp the + corner we want with a held goal (poised to bank when it
        # frees / pressuring a squatter) -- a positioning primitive the policy
        # uses when both corners are taken.
        pcs = pos_corner_for(sim, r, role_split=role_of(sim, r))
        if pcs is not None:
            ccx, ccy, _ = CORNERS[pcs]
            gx = ccx - (13.0 if ccx > 0 else -13.0)
            gy = ccy - (13.0 if ccy > 0 else -13.0)
            acts.append((('guard', 'camp'), Guard(gx, gy, 'camp')))
    if r.ring_count() < 2 and any(rr.loose and rr.color == A
                                  for rr in sim.rings):
        acts.append((('collect', 'all', A), CollectRings(ZONE_ALL, A)))
    if r.ring_count():
        acts.append((('eject', r.ring_count()), EjectRings(r.ring_count())))
    if any(sim.rings[t].color == A for t in r.rings):
        for name in ('n_bottom', 'n_top', 'red' if A == 'R' else 'blue'):
            if len(sim.stakes[name]) < STAKE_CAP[name]:
                acts.append((('stake', name, 0), ScoreOnStake(name)))
    for o in sim.robots:
        if o.alliance != A and not (o.climbing or o.climbed):
            acts.append((('block', o.idx), Block(o.idx)))
    # positioning: reposition to open space, and defend a threatened corner
    acts.append((('guard', 'open'), Guard(r.x * 0.4, r.y * 0.4, 'open')))
    gd = corner_to_defend(sim, r)
    if gd is not None:
        gx = gd.x - (13.0 if gd.x > 0 else -13.0)
        gy = gd.y - (13.0 if gd.y > 0 else -13.0)
        acts.append((('guard', 'defend'), Guard(gx, gy, 'defend')))
    return acts


# ------------------------------------------------------------------- seats
class _ScriptedSeat:
    """Wraps a scripted Strategy; records each decision for trajectory data
    but returns the strategy's own macro (faithful baseline)."""

    def __init__(self, strat, log):
        self.strat = strat
        self.log = log

    def decide(self, sim, r):
        m = self.strat.decide(sim, r)
        self.log.append({'alliance': r.alliance, 'robot': r.idx,
                         'obs': encode_obs(sim, r.alliance),
                         'legal': [k for k, _ in legal_actions(sim, r)],
                         'action': m.key, 'scripted': True})
        return m


class _PolicySeat:
    """Wraps a callable policy(obs, legal_keys) -> index over the legal macro
    set -- the interface a trained network plugs into."""

    def __init__(self, fn, log):
        self.fn = fn
        self.log = log

    def decide(self, sim, r):
        legal = legal_actions(sim, r)
        obs = encode_obs(sim, r.alliance)
        idx = self.fn(obs, [k for k, _ in legal])
        idx = max(0, min(int(idx), len(legal) - 1))
        key, macro = legal[idx]
        self.log.append({'alliance': r.alliance, 'robot': r.idx, 'obs': obs,
                         'legal': [k for k, _ in legal], 'action': key,
                         'scripted': False})
        return macro


def _seat(agent, log):
    if hasattr(agent, 'decide'):
        return _ScriptedSeat(agent, log)
    if callable(agent):
        return _PolicySeat(agent, log)
    raise TypeError('agent must be a Strategy (has .decide) or callable '
                    'policy(obs, legal_keys) -> index')


def rollout(red, blue, cfg='video_start', seed=0):
    """Play one full episode. `red`/`blue` are each a scripted Strategy or a
    callable policy. Returns terminal margin + the per-decision trajectory
    (obs, legal action keys, chosen action) ready for PPO/league training."""
    sim = CONFIGS[cfg]().seed(seed)
    log = []
    seats = {'R': _seat(red, log), 'B': _seat(blue, log)}
    while sim.t < T_TICKS:
        step(sim, seats)
    pr, pb, m = score(sim)
    return {'margin': m, 'red_pts': pr, 'blue_pts': pb,
            'steps': log, 'obs_dim': len(log[0]['obs']) if log else 0}


# ------------------------------------------------------------ self-checks
def faithful_check(seed=0):
    """The wrapper must BE the game: an env rollout driven by the scripted
    gto reproduces engine.run_match's margin exactly (the env reuses step()
    and score(), so any drift would be a wiring bug)."""
    from .engine import run_match
    bad = []
    for cfg in CONFIGS:
        env_m = rollout(STRATEGIES['gto'](), STRATEGIES['gto'](),
                        cfg=cfg, seed=seed)['margin']
        ref_m = run_match(CONFIGS[cfg](), STRATEGIES['gto'](),
                          STRATEGIES['gto'](), seed=seed)[2]
        if env_m != ref_m:
            bad.append((cfg, env_m, ref_m))
    return bad


def action_coverage(seed=0):
    """Fraction of scripted-gto decisions whose macro is representable in the
    discrete RL action set. Gaps are the corner-clearing micro-macros
    (Guard/zone-collect) the scripted policy uses below the clean vocabulary
    -- a learned policy expresses those differently."""
    r = rollout(STRATEGIES['gto'](), STRATEGIES['gto'](), seed=seed)
    n = len(r['steps'])
    covered = sum(1 for s in r['steps'] if s['action'] in s['legal'])
    return covered / n if n else 1.0


def scaling_notes():
    return (
        "M1 (this file): frozen env as a macro-level zero-sum Markov Game; "
        "obs encoder, legal-action mask, trajectory rollout. DONE.\n"
        "M2: self-play PPO. Shared alliance policy (plays both colors via the "
        "mirrored obs frame) + centralized critic V(s) == the margin bar. "
        "Bootstrap by behavior-cloning gto from rollout() trajectories, then "
        "improve. Reward = terminal margin + potential-based shaping from "
        "incremental score (does not move the optimum).\n"
        "M3: league / PFSP (AlphaStar). Main agent + past checkpoints + "
        "exploiters; sample opponents by prioritized fictitious self-play to "
        "avoid rock-paper-scissors cycling and approach the unexploitable "
        "policy. The 4 archetypes + gto seed the initial league.\n"
        "M4: node-conditioned policy. Condition on capability params "
        "(v_max/accel/intake/climb times) and DOMAIN-RANDOMIZE them in "
        "training; calibrate the real values from match video (sysID). One "
        "model then serves any robot profile and answers 'what if'.\n"
        "GTO yardstick: exact Nash is infeasible at this size, so measure "
        "APPROXIMATE EXPLOITABILITY -- periodically train a best-response "
        "exploiter against the frozen policy and report how much it wins by. "
        "Drive that gap toward zero; 'GTO perfection' == empirically "
        "unexploitable to within epsilon (same standard as AlphaStar / "
        "Pluribus). The macro abstraction bounds the achievable epsilon, so "
        "enriching the action set / fixing heuristic blind spots (e.g. the "
        "top-ring and corner issues) directly tightens it.\n"
        "Infra: the sim is ~50ms/match single-thread; vectorize/port the hot "
        "loop and distribute actors for the millions of games self-play "
        "needs. Macro-action VEX is far smaller than raw-control Dota, so "
        "this is workstation/small-cluster scale, not thousands of GPUs."
    )


def main():
    bad = faithful_check()
    print('faithful_check (env == run_match):',
          'PASS' if not bad else f'FAIL {bad}')
    cov = action_coverage()
    sample = rollout(STRATEGIES['gto'](), STRATEGIES['gto']())
    print(f'obs_dim={sample["obs_dim"]}  '
          f'decisions/episode={len(sample["steps"])}  '
          f'scripted-action coverage={cov:.0%}')

    import random
    rng = random.Random(0)

    def random_policy(obs, legal_keys):
        return rng.randrange(len(legal_keys))

    r = rollout(random_policy, STRATEGIES['gto'](), seed=1)
    print(f'random-policy (red) vs gto (blue): margin={r["margin"]:+.0f} '
          f'-> valid scored episode of {len(r["steps"])} decisions')
    print('\n' + scaling_notes())


if __name__ == '__main__':
    main()
