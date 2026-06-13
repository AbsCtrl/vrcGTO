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

## Run

```
python -m vrcgto.harness          # round-robin non-triviality report (~3 s)
python tests\test_antisymmetry.py # exact mirror invariant, all configs
python tests\test_scoring.py      # SC1 scoring + possession invariants
python tests\debug_mirror.py      # lockstep mirror diff (debug tool)
python -m vrcgto.visualize        # match explorer app -> viz/app.html
```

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
| `vrcgto/macros.py` | macro-action set: GrabGoal, CollectRings, EjectRings, LoadGoal, ScoreOnStake, PlaceInCorner, Climb, ScoreHigh, Block/Guard/Hold (deny/tempo placeholders) |
| `vrcgto/engine.py` | 100 ms tick loop: decide → plan → integrate (momentum unicycle) → Tier-A contention (SAT, both stop) → contact-gated timers → same-target completion resolution (closer wins, exact tie = seeded draw) |
| `vrcgto/strategies.py` | greedy-rings, goal-hoarder, corner-camper, balanced |
| `vrcgto/configs.py` | symmetric start, 2 asymmetric configs, the spec test position |
| `vrcgto/harness.py` | all matchups × all configs, dominance + margin-variation + antisymmetry checks |

## Determinism & the antisymmetry invariant

Internally everything lives in **centered coordinates** ([−72,72]², field xy minus 72) with headings as **unit vectors**, so mirroring is pure sign-negation — exact in IEEE float. `margin(C) == -margin(mirror(C))` holds **exactly** (`==`, not approx) for every config including the test position. The RNG is consulted only for exact same-target completion ties; draws are index-based so one seed yields exactly mirrored matches. One real subtlety: when a pursuit target sits exactly behind the robot, `atan2`'s ±π sign comes from signed-zero luck that does not mirror — the turn direction there is chosen from the first nonzero odd-under-mirror sign (heading-x, aim-x, robot-x).

## Harness result (seed 0): SUCCESS

- **No uniformly dominant strategy.** `balanced` is best on average (head-to-head +4.0/+10.1/+15.4) but `greedy-rings` beats it ±18 on the symmetric start — the optimal line depends on the position, which is the property the engine needs.
- **Margins move with position:** 12/12 matchups have a spread ≥ 4 pts across configs (e.g. greedy-vs-balanced ranges +18 … −30).
- **Symmetric start antisymmetry:** off-diagonal exact (max |m(a,b)+m(b,a)| = 0.0). Self-play cells show ±3 "tiebreak noise" — both alliances reach an *exactly* mirrored race for the last center goal and the spec's seeded random draw picks a winner; the mirror unit test still passes exactly.
- **Test position** reads blue-favored (mostly negative margins; static ring lead is blue +6), matching its design intent — and `balanced` as red still flips it to +10/+8 vs ring-centric blues, i.e. the position is live, not decided.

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

- **[CONFIRM] corner ± layout:** assumed positive corners on the far side (field y=144), negative on the audience side (y=0). One constant to flip.
- **[CONFIRM] climb totals:** treated as TOTAL time from ground (100 ms / 4 s / 8 s), committed and immobile; tier auto-downgrades if the clock can't fit the request.
- **[CONFIRM] high stake "+2/climb":** implemented as +2 per climbed robot of the owning alliance, on top of top-ring 3 + bonus 3.
- **Neutral-stake 2″ rule adapted:** "robot center within 2″ of the stake" is unreachable against a wall with a 17×15 footprint; implemented as |lateral offset along wall| ≤ 2″ AND center within 15″.
- Phase-1 simplifications: ladder region is drive-through (climb just requires proximity); loose goals are not obstacles; climbing/climbed robots are non-colliding; corner seat time 200 ms (unspecced); rings score to their own color's alliance.

## Tier-A contention semantics (deliberate, revisit in Tier B)

Overlap = both robots stop with zero displacement, full pose revert. A blocker that stays in contact pins both robots — `Block` is therefore strong lane-denial with no push-through; that is the documented Tier-A behavior, and the projected-force push (Tier B) and clamp-strip/SG9 legality (Tier C) hooks are where it gets resolved.
