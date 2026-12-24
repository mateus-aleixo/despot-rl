"""Recorded runs, to notice when the environment changes under a policy.

    python tools/golden_runs.py            # play them again and say what differs
    python tools/golden_runs.py --write    # accept the runs as they are now

A score that moves can come from the policy or from the environment, and the
score does not say which. So `tests/golden/` keeps a few whole runs, one line for
every decision: the action taken, a number and a hash that stand for what the
policy saw and what it was allowed to do, and the reward. Playing one again takes
the recorded actions, whatever the policy would do today, and compares each line.
A line that differs is a change in the environment, and the first one says where.
Whether the heuristic would still take the same actions is a second question,
asked at each decision of the same replay.

`toy.txt` holds runs on the made-up game of `tests/toy_game.py`, which can be
played anywhere, on both battle engines. `game.txt` holds runs on the game's own
tables and needs them. The toy's lines also show the state in words. The others
do not, since the game's numbers are never committed.

After a change that was meant, read what the tool says, check that the first
difference is where the change should show, and run it with `--write`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import pathlib
import random
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import toy_game

from rl.env import DespotRunEnv
from rl.heuristic import heuristic
from rl.placement import POLICIES
from sim.data import load_ruleset

GOLDEN = ROOT / "tests" / "golden"

# How far a number may be from the recorded one. The last bit of a sine or a
# power differs between Windows and Linux; a change of the rules is far larger.
TOLERANCE = 2e-4


@dataclass(frozen=True)
class Run:
    """How one run is played. `source` is "toy", "install" or "live"."""
    name: str
    source: str
    seed: int
    grid: bool = False
    core: bool = True
    placement: str | None = None
    # The share of decisions that take any legal action in place of the
    # heuristic's, to reach the ones it never picks.
    stray: float = 0.0
    decisions: int = 400            # stop after this many


TOY = (
    Run("toy core won", "toy", 1),
    Run("toy core long", "toy", 23, placement="frontline"),
    Run("toy core grid", "toy", 3, grid=True, placement="frontline"),
    # The heuristic wins every toy run, so only straying from it loses one.
    Run("toy core stray won", "toy", 7, grid=True, stray=0.3),
    Run("toy core stray lost", "toy", 171, grid=True, stray=0.3),
    Run("toy python", "toy", 1, core=False),
    Run("toy python grid", "toy", 2, grid=True, core=False, placement="frontline"),
)
# The seed picks the squad, so eight in a row are the eight squads.
GAME = tuple(
    Run(f"{source} grid {'on' if grid else 'off'} seed {seed}", source, seed, grid=grid,
        placement="frontline")
    for seed, (source, grid) in enumerate(
        [("install", False), ("install", True), ("live", True)] * 3) if seed < 8
) + (
    Run("live grid on stray", "live", 3, grid=True, stray=0.3),
    Run("install python", "install", 0, core=False, placement="frontline", decisions=40),
)
FILES = {"toy": TOY, "game": GAME}


# ------------------------------------------------------------ what is compared

@dataclass
class Line:
    """One decision. `action` is "end: ..." on a run's last line, where nothing
    more is done."""
    action: str
    seen: float             # one number for the whole observation
    legal: str              # a hash of the action mask
    reward: float
    state: str = ""

    def text(self) -> str:
        line = f"{self.action:<20} {self.seen:11.4f} {self.legal} {self.reward:9.4f}"
        return f"{line}  | {self.state}" if self.state else line

    @classmethod
    def parse(cls, line: str) -> Line:
        numbers, _, state = line.partition("  | ")
        *action, seen, legal, reward = numbers.split()
        return cls(" ".join(action), float(seen), legal, float(reward), state.strip())


@dataclass
class Drift:
    """The first difference a replay found of each kind, None where it found none."""
    environment: str | None = None
    policy: str | None = None


def _weights(n: int) -> np.ndarray:
    rng = random.Random(0)
    return np.array([rng.uniform(1.0, 2.0) * rng.choice((-1, 1)) for _ in range(n)])


def fingerprint(obs: np.ndarray, st) -> float:
    """The observation and the state's main totals as one number, a sum with
    fixed random weights. Unlike a hash it moves a little when they do, so it can
    be compared with a tolerance."""
    totals = [st.gold, st.food.amount, sum(h.hp for h in st.squad),
              sum(h.experience for h in st.squad)]
    values = np.concatenate([np.asarray(obs, dtype=np.float64), totals])
    return float(values @ _weights(len(values)))


def mask_hash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()[:8]


def describe(st) -> str:
    """The state in words."""
    health = sum(h.hp for h in st.squad)
    return (f"level {st.level} {st.room} {st.rooms.rooms[st.room].kind}, gold {st.gold:.1f}, "
            f"food {st.food.amount:.0f}, squad {len(st.squad)}, health {health:.2f}")


def action_names(env) -> list[str]:
    return list(env.move_names) + list(env.non_move_actions)


def ending(env, over: bool) -> str:
    if not over:
        return "end: stopped"
    return "end: won" if env.state.won else "end: lost" if env.state.finished else "end: steps"


# ----------------------------------------------------------------- playing them

@contextlib.contextmanager
def tables_for(source: str, toy_root: pathlib.Path | None = None):
    """One source's tables, for as long as the runs on them last."""
    if source != "toy":
        yield load_ruleset(strict=True, source=source)
        return
    with contextlib.ExitStack() as stack:
        if toy_root is None:
            toy_root = pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory())) / "toy"
        stack.enter_context(toy_game.installed(toy_root))
        yield load_ruleset(strict=True, source="install")


def make_env(run: Run, tables: dict) -> DespotRunEnv:
    return DespotRunEnv(tables, seed=run.seed, grid=run.grid, fast_core=run.core,
                        placement_policy=POLICIES[run.placement] if run.placement else None)


def record(run: Run, tables: dict) -> list[Line]:
    """Play a run with its own policy."""
    env = make_env(run, tables)
    names, rng = action_names(env), random.Random(run.seed)
    obs, info = env.reset(seed=run.seed)
    lines, over = [], False
    while not over and len(lines) < run.decisions:
        mask = info["action_mask"]
        action = int(heuristic(env, obs, mask))
        if run.stray and rng.random() < run.stray:
            action = rng.choice([int(i) for i in np.flatnonzero(mask)])
        line = Line(names[action], fingerprint(obs, env.state), mask_hash(mask), 0.0,
                    describe(env.state) if run.source == "toy" else "")
        obs, line.reward, terminated, truncated, info = env.step(action)
        over = terminated or truncated
        lines.append(line)
    lines.append(Line(ending(env, over), fingerprint(obs, env.state),
                      mask_hash(info["action_mask"]), 0.0,
                      describe(env.state) if run.source == "toy" else ""))
    return lines


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE


def replay(run: Run, tables: dict, lines: list[Line], ask_policy: bool = True) -> Drift:
    """Take the recorded actions again and stop at the first line that differs."""
    env = make_env(run, tables)
    names = action_names(env)
    obs, info = env.reset(seed=run.seed)
    drift, before, over = Drift(), "the start", False
    for k, line in enumerate(lines, 1):
        mask, state = info["action_mask"], describe(env.state)
        differs = [what for what, same in (
            ("what the policy sees", _close(fingerprint(obs, env.state), line.seen)),
            ("what it may do", mask_hash(mask) == line.legal)) if not same]
        if differs:
            was = f"\n    recorded: {line.state}" if line.state else ""
            drift.environment = (f"{run.name}: decision {k}, after {before}: "
                                 f"{' and '.join(differs)} changed\n    now:      {state}{was}")
            return drift
        if line.action.startswith("end"):
            if ending(env, over) != line.action:
                drift.environment = (f"{run.name}: after {before} the run is at "
                                     f"\"{ending(env, over)}\", recorded \"{line.action}\"")
            return drift
        if over:
            drift.environment = f"{run.name}: the run is over after {before}, decision {k - 1}"
            return drift
        action = names.index(line.action)
        if ask_policy and not run.stray and drift.policy is None:
            choice = names[int(heuristic(env, obs, mask))]
            if choice != line.action:
                drift.policy = (f"{run.name}: decision {k}, {state}: the heuristic takes "
                                f"{choice}, recorded {line.action}")
        obs, reward, terminated, truncated, info = env.step(action)
        over = terminated or truncated
        if not _close(reward, line.reward):
            drift.environment = (f"{run.name}: decision {k}, {line.action}: reward "
                                 f"{reward:.4f}, recorded {line.reward:.4f}\n    from: {state}")
            return drift
        before = line.action
    return drift


# ----------------------------------------------------------------------- files

HEADER = """\
# Written by tools/golden_runs.py --write. Columns: the action, what the policy saw
# as one number, a hash of the legal actions, the reward{state}.
"""


def save(name: str, runs: dict[str, list[Line]]) -> None:
    GOLDEN.mkdir(exist_ok=True)
    text = HEADER.format(state=", the state before it" if name == "toy" else "")
    for title, lines in runs.items():
        text += f"\n== {title}\n" + "".join(line.text() + "\n" for line in lines)
    (GOLDEN / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")


def load(name: str) -> dict[str, list[Line]]:
    """The recorded runs of a file, by name."""
    runs: dict[str, list[Line]] = {}
    path = GOLDEN / f"{name}.txt"
    for raw in path.read_text(encoding="utf-8").splitlines() if path.exists() else ():
        if raw.startswith("== "):
            lines = runs[raw[3:]] = []
        elif raw and not raw.startswith("#"):
            lines.append(Line.parse(raw))
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="accept the runs as they are now")
    ap.add_argument("--only", choices=sorted(FILES), help="one file instead of both")
    args = ap.parse_args()

    changed = 0
    for name, runs in FILES.items():
        if args.only not in (None, name):
            continue
        saved, now = load(name), {}
        for source in dict.fromkeys(run.source for run in runs):
            with tables_for(source) as tables:
                for run in (r for r in runs if r.source == source):
                    if run.name in saved:
                        drift = replay(run, tables, saved[run.name])
                        found = [d for d in (drift.environment, drift.policy) if d]
                    else:
                        found = [f"{run.name}: not recorded yet"]
                    changed += bool(found)
                    print("\n".join(found) if found else f"{run.name}: the same")
                    if args.write:
                        now[run.name] = record(run, tables)
        if args.write:
            save(name, {run.name: now[run.name] for run in runs})
            print(f"wrote {(GOLDEN / name).relative_to(ROOT)}.txt, "
                  f"{sum(map(len, now.values()))} lines")
    return 1 if changed and not args.write else 0


if __name__ == "__main__":
    raise SystemExit(main())
