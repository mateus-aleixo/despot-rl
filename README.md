# despot-rl

[![ci](https://github.com/mateus-aleixo/despot-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/mateus-aleixo/despot-rl/actions/workflows/ci.yml)

A simulator of *Despot's Game: Dystopian Battle Simulator*, rebuilt from the balance tables
the game ships with, and reinforcement learning agents trained on it. Where the tables leave
a gap, the simulator follows the game's compiled code. What is still a guess is listed in
`sim/assumptions.py`.

![A trained agent playing a run](docs/run.gif)

*A PPO agent trained for 4M steps, playing `Squad5` to level 8 on seed 40004. It is the best
of twelve agents on one of its better runs, and averages 5.5 levels. The full run, just over
two minutes, is in [`docs/run.mp4`](docs/run.mp4), rendered with
[`tools/render_run.py`](tools/render_run.py).*

## What is in it

- `sim/` is the simulator. Fights run in continuous space at 50 Hz, with A* paths, ORCA
  collision avoidance and the game's own behaviour trees. Levels come from a port of the
  game's level generator, with fog of war, portals, shops, shrines, eleven quests,
  level-entry dialogs and consumables.
- `core/` is the same battle loop in Rust, called through a C ABI. Training uses it with
  `--fast-core`.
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
| hand-written heuristic | 3.350 | 8.355 |
| PPO, 12 seeds (2M steps in October, 4M in December) | 2.733 | 5.045 |

PPO is behind the heuristic in both versions. In December the heuristic wins 410 of its 2,400
runs, and the agents win three of 7,200. Most of the difference is in how they walk through a
level: with the heuristic choosing the moves and the agents everything else, they reach level
7.3 over 200 seeds. They also take few mutations, 1.8 by the end of a run against the
heuristic's 8.8.

The columns are not the same game. December has more of the game's mutations and unit skills,
the mutation grid, the balance data the game downloads from its server, and a corrected start
of a fight: units have all their mana, and enemy skills wait out their cooldown first. That
correction alone took the heuristic up 0.82 levels. The heuristic also had a bug: until it
found the boss, it could walk back and forth between two rooms until the food ran out. Fixing
that was worth about two levels.

The first December agents reached 3.897, and 42% of their runs ended in a loop between two
portals, since teleporting costs nothing. The environment no longer allows it.

## The Rust core

| six against six | ms per fight | speed-up |
|---|---|---|
| Python reference | 418 | 1x |
| Rust | 3.1 | 134x |
| Rust, batched across threads | 0.40 | 1,050x |

Measured on 24 December 2026 over 200 fights, on a laptop.

The Python code stays the reference. `tools/diff_core.py` runs the same fights through both
engines, and `sim/fast.py` refuses any fight the port doesn't cover.

## Running it

Python 3.12 or newer. Build the core with `cargo build --release` in `core/`. Everything
also runs without it, about 130x slower per fight.

    pip install -e ".[test]"         # extras: [render] for the video (needs ffmpeg), [datamining], [lint]
    pytest                           # about five minutes with data/
    pytest -m "not needs_data"       # what CI runs: no game data needed
    python rl/train.py --fast-core --steps 2000000 --checkpoint-every 1000000 --seed 0
    python tools/render_run.py --agent runs/<checkpoint>.pt --seed 40004 --out run.mp4

## Data

No game data is in this repository. With your own copy of the game, `tools/` extracts and
decrypts its asset bundles into `data/`, which is gitignored, and
`tools/decrypt_client_data.py` does the same for the balance data the game downloaded.
Training needs both. They are encrypted with Rijndael at a 256-bit block (AES only has the
128-bit one), so standard crypto libraries can't open them. `notes/datamining.md` explains
where the passphrases are in the game and how the tools read them.
