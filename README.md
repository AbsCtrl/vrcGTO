The pitch: A "Stockfish/GTO Wizard for VEX High Stakes" — an engine that reads a field position and outputs a score-margin rating plus optimal lines. It works by assuming meta-level robots parameterized by a few capability "nodes" (drive speed, turn rate, intake/goal/climb times) and solving for equilibrium play via self-play, then estimating those nodes from real match video to ground it. The hard, unavoidable core is building and calibrating a simulator; everything stands on that, which is why you validate strategy in-sim cheaply before investing in perception.
Key points:

Game model: 4 robots, 2 teams, zero-sum on score margin, perfect information → well-defined optimum; node-conditioned self-play (CTDE) to handle the 4 agents + asymmetry.
Scarcity = goals/corners, not rings: 5 mobile goals, finite corners (+×2 / −×0 penalty), the real fight. Possession limit (2 rings + 1 goal) means an alliance can control up to 4 of 5 goals via possess + guard + corner-place.
State: goals (xy, possess, RBBR arrays, corner), stakes (alliance len-2 locked / neutral len-6 / high len-1), rings two-tiered (loose = per-zone color counts, scored = in stake arrays), robots (xy, heading, momentum, goal, ring count).
Reward is non-linear: top-ring=3, corners ×2/×0, climb 3/6/12, high-stake +2/climb, auton 6-pt swing.
Build order: freeze rules ✅ → build sim → validate strategy is non-trivial (cheap, make-or-break) ✅ **(Phase 1, below)** → scale self-play → perception/auto-labeler → connect to video.
Still open: 5 timing numbers (v_lin, v_ang, t_place, t_descore, t_climb), zone granularity, and the step() transition function *(Phase 1 froze first-pass values for all of these — see `vrcgto/core.py` constants)*.

---

# Phase 1 — deterministic sim core + scripted strategies + non-triviality harness

Pure-stdlib Python (3.11+). ENVIRONMENT layer only (rules + physics, calibrated never trained); the AGENT layer is 4 scripted macro-policies standing in for the later learned joint policy.

**Phase 1.5 (video-grounded update):** starting positions and mid-game
behavior are now calibrated against two real match videos (2025 Worlds HS
Finals 2 overhead cam + MoA signature finals): the `video_start` config maps
the real field setup (corner platform stacks, ladder-center ring clusters on
the auton line, half-field ring rows, stake-flank pairs, the contested 5th
goal on the line, preloads); contention upgraded from stop-freeze to
**push (Tier-B-lite)** — overlapping robots separate along the center line,
so shoving/denial work and pins are impossible; navigation stops at contact
standoff instead of orbiting targets (the old circling); goals get banked in
positive corners; both neutral wall stakes get scored (index-keyed territory
split so the two scorers don't deadlock on the same stake); endgame has real
T3 + high-stake races.

**Phase 1.6 (realism pass against the official score breakdown):** three
fixes driven by watching replays + the Worlds Finals-2 score table (43–44,
decided by a single T3 climb worth 12). (1) **Climbs** — every strategy now
requests `Climb(3)` in the endgame and the macro auto-fits the best tier the
clock allows, instead of defaulting to a T1 climb + 6s idle. (2) **Corner
docking** — `PlaceInCorner` aims the rear at the corner *point* and uses a
`dock`/`stage` hysteresis so the goal actually seats inside the 10" placement
radius (was wedging at the wall mis-oriented and never placing); goals are
now banked in **80/80** matchups (vs 65). (3) **Neutral stakes** scored in
48/80 (the rest are goal-hoarder/corner-camper mirror matchups that bank +
deny by design). A held goal that can't be cornered (both + corners taken)
is now carried as a **denial asset** (shadow the nearest opponent carrier)
rather than idled on. Validated against the real score table: + corners 5–6
rings, negative corners untouched, T3 climb match-deciding — all reproduced.

**Phase 2 (rules-correct scoring + holistic GTO agent):** audited `score()`
against the official **HighStakes-3.0.pdf**. One real bug: **negative corners**
were scored ×0; the manual (SC6b) makes them a *negator* — a goal in a
negative corner scores 0 for its own rings AND subtracts each ring's base
value (top −3, normal −1) from that ring-color alliance's other ring points,
floored at 0, with Climb/Auton protected. So a negative corner is a **descore
weapon** (manual example: a +11 alliance drops to +1 when its loaded goal is
pushed into one). Everything else verified correct (top ring 3, + corner ×2,
climb 3/6/12, high stake 6 + 2/climbed-robot). New mechanics: **SG11**
(positive corners can't be placed/scored/contacted in the last 30s),
**stealing** unattended cornered goals, and **descoring**. New **`gto`**
strategy: a holistic, value-driven agent that each tick scores every
available macro by marginal points × scarcity ÷ travel and takes the best
(no fixed task order) — the hand-built seed of the eventual trained critic
V(s). It beats all four archetypes on average (+3 to +7) while still losing
specific positions (17W-2L-1T), and stays mirror-exact.

**Phase 2.1 (more rings + corners-first GTO):** (1) `video_start` now has the
full **48 rings (24 of each color)** like the real field. (2) Corners are the
scarcest, highest-leverage real estate, so gto now treats banking a loaded
goal in a + corner as the dominant play (scarcity-weighted over the two open
corners; teammates split across them) and will **drop a goal to take a
corner**: a new `ReleaseGoal` macro lets a robot un-clamp in place, and gto
runs the coordinated **drop → clear the opponent's corner goal → teammate
banks** play. A per-robot cooldown stops a robot from re-chasing a goal it
just let go, which kills the otherwise-endless bank↔steal↔rescue tug-of-war
two equal agents wage over one contested goal (worst-case macro churn across
all 125 matchups dropped from 350+ to ~70). Mirror invariant still exact.

## Run

```
python -m vrcgto.harness          # 125-match report + gto agent (~7 s)
python tests\test_antisymmetry.py # exact mirror invariant, incl. gto
python tests\test_scoring.py      # SC1 scoring incl. negative-corner negator
python tests\test_behavior.py     # corners, stakes, climbs, steal+descore
python tests\debug_mirror.py      # lockstep mirror diff (debug tool)
python tests\test_rlenv.py        # RL wrapper faithfulness + action mask
python -m vrcgto.rlenv            # RL env self-check + the scaling roadmap
python -m vrcgto.visualize        # match explorer app -> viz/app.html
```

**Phase 2.3 (GTO value-model corrections):** three play bugs fixed in the
value model. (1) **Top ring** — scoring/loading value now uses the Top-Ring
rule (`fill_value`): the first ring on an *empty* stake/goal is worth 3, later
rings 1 (doubled in a + corner), so gto starts a fresh stake for +3 instead of
stacking onto a filled one for +1; `pick_stake` also prefers empty stakes.
(2) **No own-goals** — *no* strategy will bank a goal carrying opponent rings
into a + corner (a + corner doubles every ring, so it would double the
opponent's); enforced by `held_goal_clean`, swept to **0 violations** across
all 125 matchups. (3) **Drop to take a corner** — gto will release a held
(lighter) goal to clear/steal an opponent's fat + corner when that swing beats
banking what it holds. A let-go cooldown keeps the bank↔steal↔rescue
tug-of-war from thrashing (worst macro churn across 125 matchups: 41).

## Scaling to a trained GTO policy (`vrcgto/rlenv.py`)

The scripted `gto` is a hand-built stand-in for a policy that self-play should
learn. `rlenv.py` is the first rung: it exposes the frozen engine as a 2-team
**zero-sum Markov Game** at macro-action granularity — `encode_obs` (71-dim,
alliance-relative so one shared policy plays both colors and inherits the
antisymmetry), `legal_actions` (the action mask), and `rollout` (full-episode
trajectories; red/blue may each be a scripted Strategy *or* a callable
`policy(obs, legal_keys) -> idx`). Driving it with the scripted gto reproduces
`run_match` exactly — the env *is* the game, not a re-implementation.

Roadmap (run `python -m vrcgto.rlenv` for the full notes): **M2** self-play
PPO with a centralized critic `V(s)` (= the margin bar), bootstrapped by
behavior-cloning gto; **M3** AlphaStar-style league / PFSP to approach an
unexploitable policy; **M4** capability-conditioned policy + video sysID.
"True GTO" is measured, not proven: train a best-response *exploiter* and
drive its win margin (approximate exploitability) toward zero.

## Visualizer (match explorer)

`python -m vrcgto.visualize` builds `viz/app.html` plus `viz/data/*.js`
(one recording per matchup, lazy-loaded by script tag, so it works straight
from `file://` — no server, no dependencies). Three panels:

- **Left — examples menu:** all 80 matchups grouped by config (video_start
  first), each with its final-margin badge (red = red alliance wins, blue =
  blue). Click to load.
  Below: the two mirror-pair pages (the antisymmetry unit test live —
  C and mirror(C) side by side, chart overlaying margin(C) with
  −margin(mirror C), exact-zero check across every tick).
- **Center — field**, drawn to scale: robots as oriented 17×15 rectangles
  (white edge = intake front), mobile goals with ring stacks and ×2/×0
  corner badges, loose rings, wall-stake stacks, climb badges, the ladder
  and corners, score/margin HUD, and a margin(t) chart (click to seek).
  Space = play/pause, arrows = step (shift ×10), 1–16× speed.
- **Right — actions by robot:** each robot's macro line as a scrollable
  timeline of segments ("3.2–8.7s · collect red rings (field)", "grab G2",
  "place goal in NW+", "climbing T3", …). The active segment follows
  playback (toggleable) and clicking any segment jumps the replay to it.

One standalone page instead: `python -m vrcgto.visualize CONFIG RED BLUE
[--mirror] [--seed N]`.

## Layout

| file | contents |
|---|---|
| `vrcgto/core.py` | constants, state schema (Ring/Goal/Robot/Sim), scoring (SC1), exact mirror transform |
| `vrcgto/macros.py` | macro-action set: GrabGoal, CollectRings, EjectRings, LoadGoal, ReleaseGoal, ScoreOnStake, PlaceInCorner, Climb, ScoreHigh, Block/Guard/Hold (deny/tempo placeholders) |
| `vrcgto/engine.py` | 100 ms tick loop: decide → plan → integrate (momentum unicycle) → push contention (SAT MTV, center-line) → contact-gated timers → completion resolution (closer wins, exact tie = seeded draw) → SG11 gating |
| `vrcgto/strategies.py` | 4 archetypes (greedy-rings, goal-hoarder, corner-camper, balanced) + **gto** holistic value-driven agent |
| `vrcgto/configs.py` | video_start + symmetric + 2 asymmetric + the spec test position |
| `vrcgto/harness.py` | all matchups × all configs; non-triviality over the archetypes, gto reported separately |

## Determinism & the antisymmetry invariant

Internally everything lives in **centered coordinates** ([−72,72]², field xy minus 72) with headings as **unit vectors**, so mirroring is pure sign-negation — exact in IEEE float. `margin(C) == -margin(mirror(C))` holds **exactly** (`==`, not approx) for every config including the test position. The RNG is consulted only for exact same-target completion ties; draws are index-based so one seed yields exactly mirrored matches. One real subtlety: when a pursuit target sits exactly behind the robot, `atan2`'s ±π sign comes from signed-zero luck that does not mirror — the turn direction there is chosen from the first nonzero odd-under-mirror sign (heading-x, aim-x, robot-x).

## Harness result (seed 0): SUCCESS (125 matches)

- **No uniformly dominant archetype.** Among the four baselines the best
  line depends on the position (e.g. `greedy-rings` and `balanced` trade the
  lead across configs) — the property the engine needs.
- **Margins move with position:** 12/12 archetype matchups have a spread
  ≥ 4 pts across configs.
- **Mirror invariant exact:** `margin(C) == -margin(mirror C)` to the bit
  for every config and matchup, gto included (the self-play diagonal shows
  small label-asymmetry from index-keyed territory conventions, reported as
  a diagnostic — the mirror invariant is the fairness certificate).
- **The `gto` agent** beats every archetype on average (+7.1 greedy, +5.8
  hoarder, +3.0 camper, +7.4 balanced) but goes **17W-2L-1T** across
  (archetype, config) cells — strong yet still beatable in specific
  positions, so play stays position-dependent rather than solved.

## Field orientation

The renderer matches the match-video orientation: red wall left, blue wall
right, auton line vertical, negative/audience corners at the TOP, positive
corners at the BOTTOM (the "+" markings visible on the Worlds corner guards).

## Spec adaptations & flagged assumptions (single source: `vrcgto/core.py`)

- **Corner blocker rings (video override):** the original spec said each
  corner holds 2 rings of the side's OPPOSITE color; the videos show MIXED
  stacks (one red + one blue per corner platform). Video wins.
- **Push contention replaces stop-freeze (user-directed Tier-B-lite):**
  separation along the center-to-center line with the min-SAT depth — chosen
  over the true MTV axis deliberately, because exactly mirror-symmetric
  collisions tie ALL the SAT depths and any axis pick is argument-order /
  label dependent. Center-line push is order-invariant and mirror-exact.
- **Harness checks:** engine fairness is certified by the EXACT mirror
  invariant (margin(C) == -margin(mirror C)); the old color-swap closure on
  sym_default is reported as a diagnostic only, since strategies now use
  robot-index territory conventions (mirror-exact but label-asymmetric).

- **Scoring verified against HighStakes-3.0.pdf** (resolves the earlier
  [CONFIRM] flags): top ring **3** (SC4); positive corner **×2** → rings 2,
  top 6 (SC6a); **negative corner = negator** (SC6b, see Phase 2 above);
  climb L1/L2/L3 = **3/6/12**; high-stake ring **6** (top 3 + bonus 3) **+ 2
  per climbed robot** of the owning alliance (SC9); SG11 protects positive
  corners in the last **30 s**. Corner layout: two positive + two negative,
  grouped one type per side (mirror-symmetric) — matches the manual's
  "same side" layout; the renderer puts + corners at the bottom.
- **Climb totals:** TOTAL time from ground (100 ms / 4 s / 8 s), committed
  and immobile; tier auto-downgrades if the clock can't fit the request.
- **Auton** is still modeled as a starting-margin seed (the real Auton Bonus
  is 3 pts to the auton winner); not simulated, per the original spec.
- **Neutral-stake 2″ rule adapted:** "robot center within 2″ of the stake"
  is unreachable against a wall with a 17×15 footprint; implemented as
  |lateral offset along wall| ≤ 2″ AND center within 15″.
- Simplifications: ladder region is drive-through (climb requires proximity);
  loose goals are not obstacles; climbing/climbed robots are non-colliding;
  corner seat time 200 ms (unspecced).

## Contention semantics (Tier-B-lite push)

Overlap is resolved by separating robots along their **center-to-center
line** by the minimum SAT depth (half each), so a driving robot shoves a
parked one and pins are impossible — `Block`/`Guard` are real lane-denial
with push-through. The center-line direction (not the min-SAT axis) is
deliberate: exactly mirror-symmetric collisions tie all SAT depths and any
axis pick would be label-dependent, breaking antisymmetry. Projected-force
modeling (true Tier B) and clamp-strip/SG9 legality (Tier C) remain future
work.
