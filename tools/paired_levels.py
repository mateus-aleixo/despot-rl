"""The heuristic's level, which every sim change is read in.

It plays the live data with the mutation grid on, which is the game. `--all` adds
the two conditions the numbers before the batch 2 boundary were also read in, the
install's data with the grid off and with it on. A change is read against the same
seeds played before it, so the "before" file has to come from the old code: score
it from a copy of the repository (`--root`) or before rebuilding the core.

    python tools/paired_levels.py before.json --root path/to/the/old/copy
    python tools/paired_levels.py after.json
    python tools/paired_levels.py --compare before.json after.json
    python tools/paired_levels.py --compare before.json after.json --held 329 349

`--held` reads only the runs that ended with one of those mutations on either
side.
"""
import argparse
import json
import multiprocessing
import os
import pathlib
import statistics
import sys

CONDITIONS = (("live, on", "live", True), ("install, off", "install", False),
              ("install, on", "install", True))


def _chunk(job):
    root, source, grid, seeds = job
    os.chdir(root)
    sys.path.insert(0, root)
    from rl.env import DespotRunEnv
    from rl.heuristic import heuristic
    from rl.placement import POLICIES
    from sim.data import load_ruleset
    env = DespotRunEnv(tables=load_ruleset(strict=True, source=source), fast_core=True,
                       placement_policy=POLICIES["frontline"], grid=grid)
    out = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        mask, n = info["action_mask"], 0
        while mask.any() and n < env.max_steps:
            obs, _, term, trunc, info = env.step(heuristic(env, obs, mask))
            mask, n = info["action_mask"], n + 1
            if term or trunc:
                break
        held = sorted({int(m["ID"]) for m in env.state.mutations if m.get("ID") is not None})
        out.append((seed, env.state.level, n, held))
    return out


def score(args):
    seeds = list(range(args.start, args.start + args.seeds))
    root = os.path.abspath(args.root)
    size = 25
    jobs, names = [], []
    conditions = CONDITIONS if args.all else CONDITIONS[:1]
    for name, source, grid in conditions:
        for i in range(0, len(seeds), size):
            jobs.append((root, source, grid, seeds[i:i + size]))
            names.append(name)
    rows = {name: [] for name, _, _ in conditions}
    with multiprocessing.Pool(args.jobs) as pool:
        for name, part in zip(names, pool.imap(_chunk, jobs)):
            rows[name] += part
    with open(args.files[0], "w", encoding="utf-8") as f:
        json.dump(rows, f)
    for name, part in rows.items():
        levels = [r[1] for r in part]
        print(f"  {name:13s} {statistics.mean(levels):.3f}  over {len(levels)} seeds from "
              f"{args.start}, {max(r[2] for r in part)} steps at most")


def compare(args):
    a, b = (json.loads(pathlib.Path(f).read_text(encoding="utf-8")) for f in args.files)
    for name in a:
        pairs = [(x, y) for x, y in zip(a[name], b[name], strict=True)
                 if not args.held or set(args.held) & (set(x[3]) | set(y[3]))]
        if any(x[0] != y[0] for x, y in pairs):
            sys.exit("the two files are not over the same seeds")
        if len(pairs) < 2:
            print(f"  {name:13s} {len(pairs)} runs")
            continue
        diff = [y[1] - x[1] for x, y in pairs]
        m, half = statistics.mean(diff), 1.96 * statistics.stdev(diff) / len(diff) ** 0.5
        print(f"  {name:13s} {statistics.mean(x[1] for x, _ in pairs):.3f} -> "
              f"{statistics.mean(y[1] for _, y in pairs):.3f}  {m:+.3f} "
              f"[{m - half:+.3f}, {m + half:+.3f}]  over {len(diff)} runs, "
              f"{sum(x[1:3] != y[1:3] for x, y in pairs)} different")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--all", action="store_true", help="the install's data too")
    ap.add_argument("--held", type=int, nargs="*", default=[])
    ap.add_argument("--root", default=".")
    ap.add_argument("--seeds", type=int, default=2400)
    ap.add_argument("--start", type=int, default=40000)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    (compare if args.compare else score)(args)


if __name__ == "__main__":
    main()
