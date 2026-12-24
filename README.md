# despot-rl

[![ci](https://github.com/mateus-aleixo/despot-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/mateus-aleixo/despot-rl/actions/workflows/ci.yml)

A simulator of *Despot's Game: Dystopian Battle Simulator*, rebuilt from the balance tables
the game ships with, and reinforcement learning agents trained on it. Where the tables leave
a gap, the simulator follows the game's compiled code. What is still a guess is listed in
`sim/assumptions.py`.

![A trained agent playing a run](docs/run.gif)

*A PPO agent trained for 2M steps, playing `Squad2` to level 5 on seed 30185. It is one of
its better runs: the agent averages about level 3. The full two-minute run is in
[`docs/run.mp4`](docs/run.mp4), rendered with [`tools/render_run.py`](tools/render_run.py).*

## What is in it

- `sim/` is the simulator. Fights run in continuous space at 50 Hz, with A* paths, ORCA
  collision avoidance and the game's own behaviour trees. Levels come from a port of the
  game's level generator, with fog of war, portals, shops, shrines, eleven quests,
  level-entry dialogs and consumables.
- `core/` is the same battle loop in Rust, called through a C ABI. Training uses it.
- `rl/` has a Gymnasium environment and PPO. The run-level policy sees 582 numbers and picks
  from 76 masked actions: where to move, what to buy or sell, which mutation to take, what to
  answer in a dialog. A second policy, trained separately in `rl/train_placement.py`, places
  the squad before a fight.
- `notes/` is the working log, including the results that later turned out to be wrong and
  why.

## Results

A run has twelve levels. Mean level reached over 2,400 seeds (600 for the December agents),
cycling through the eight starting squads:

| policy | October 2026 | December 2026 |
|---|---|---|
| random | 1.235 | 1.250 |
| hand-written heuristic | 3.350 | 8.435 |
| PPO, 12 seeds (2M steps in October, 4M in December) | 2.733 | 4.791 |

PPO didn't beat the heuristic in October. None of the 48 agents in that sweep did, and they
were still improving when training stopped (about +0.4 levels from 1M to 2M steps).

The December column has more of the game's mutations and unit skills, the mutation grid, and
the balance data the game downloads from its server. The heuristic also had a bug: until it
found the boss, it could walk back and forth between two rooms until the food ran out. Fixing
that was worth more than a level, and the same bug next to portals, found on 24 December,
another 0.80. On the same day I corrected how a fight starts: units have all their mana, and
enemy skills have to wait out their cooldown first. That added 0.82 levels, and giving the
Monks' shared damage the game's rules 0.18. The heuristic now wins 451 of the 2,400 runs.

The December agents were trained and scored before those corrections, when the heuristic was
at 6.663, and they were far behind it. They hardly ever take a mutation, even a free one, and none
of their 7,200 runs won. A first set of twelve reached 3.897: 42% of its runs ended in a loop
between two portals, since teleporting costs nothing. The environment no longer allows that
loop, and all twelve seeds scored higher without it.

An earlier finding: ablations at 600k steps were testing a behaviour the policy used 0.2% of
the time. Trained to 2M steps, the same agents scored 0.37 levels higher (95% CI 0.31 to
0.43, 12 of 12 seeds).

## The Rust core

| six against six | ms per fight | speed-up |
|---|---|---|
| Python reference | 276 | 1x |
| Rust | 1.9 | 142x |
| Rust, batched across threads | 0.29 | 957x |

The Python code stays the reference. `tools/diff_core.py` runs the same fights through both
engines, and `sim/fast.py` refuses any fight the port doesn't cover.

## Running it

Python 3.12 or newer. Build the core with `cargo build --release` in `core/`. Everything
also runs without it, about 140x slower per fight.

    pip install -e ".[test]"         # extras: [render] for the video (needs ffmpeg), [datamining], [lint]
    pytest                           # about five minutes with data/
    pytest -m "not needs_data"       # what CI runs: no game data needed
    python rl/train.py --steps 2000000 --checkpoint-every 1000000 --seed 0
    python tools/render_run.py --agent runs/<checkpoint>.pt --seed 30185

## Data

No game data is in this repository. With your own copy of the game, `tools/` extracts and
decrypts its asset bundles into `data/`, which is gitignored, and
`tools/decrypt_client_data.py` does the same for the balance data the game downloaded.
Training needs both. They are encrypted with Rijndael at a 256-bit block (AES only has the
128-bit one), so standard crypto libraries can't open them. `notes/datamining.md` explains
where the passphrases are in the game and how the tools read them.
