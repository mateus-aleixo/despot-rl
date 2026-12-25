"""Where do the trained agents lose to the heuristic?

    python tools/agent_gap.py --tag v030 --out runs/_pairs/gap.json
                              [--arms ...] [--runs 200] [--start 40000] [--jobs 8]

Every agent plays the same seeds once as it was trained (`plain`), and once for
each arm below, in which the heuristic decides one kind of action and the agent
all the others:

    free       the shrine's free mutation, taken whenever it is legal
    mutations  that one, and what to take from a mutation shop
    shop       items, humans, rerolls and upgrades of the item shop, the stash
    grid       the nodes of the mutation grid
    food       what to buy at a food shop
    moves      doors, teleports and the way down, once the agent wants to move
    lost       doors and teleports, only where none of them leads to a room still
               to clear, which is all the agent is shown of the way to go
    spend      mutations, shop, grid and food together

The heuristic also plays on its own (`plain`), and with every mutation action
struck out (`none`), which says what mutations are worth to a policy that takes
them all. The seeds decide the map, the shops and the packs, so the arms are
paired. The arms need not add up: a decision is worth more to a squad that is
doing well. What OUT already holds is not played again.
"""
import argparse
import json
import multiprocessing
import pathlib
import statistics
import sys

import numpy as np

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GROUPS = {
    "free": {"take_mutation"},
    "mutations": {"take_mutation", "buy_mutation", "reroll_mutations"},
    "shop": {"buy_item", "buy_human", "reroll", "upgrade_shop", "sell_item"},
    "grid": {"buy_grid"},
    "food": {"buy_food"},
    "moves": {"move", "teleport", "descend"},
    "lost": {"move", "teleport"},
}
GROUPS["spend"] = GROUPS["mutations"] | GROUPS["shop"] | GROUPS["grid"] | GROUPS["food"]
CHUNK = 25
# Two-sided 95% points of Student's t, by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}
_TABLES = None


def choose(env, obs, mask, policy, arm):
    """The action index the arm plays: the agent's, or the heuristic's where the
    arm hands the decision over.

    The heuristic is asked when the agent wants to act in the group itself or to
    leave the room, so the agent's other business in the room comes first. Asked
    any earlier it would spend the gold on the grid before the item shop, which
    is not its own order and cost it a level.
    """
    from rl.heuristic import heuristic_action

    action = policy(env, obs, mask)
    if arm == "plain":
        return action
    group, ways_out = GROUPS[arm], GROUPS["moves"]
    wanted = env._decode(action)[0]
    if wanted not in group and wanted not in ways_out:
        return action
    legal = [env._decode(int(i)) for i in np.flatnonzero(mask)]
    if arm == "lost" and any(a[0] in group and not env.state.rooms.rooms[a[1]].cleared
                             for a in legal):
        return action
    # The ways out stay on its list, so that it can also pass.
    pick = heuristic_action(env.state, [a for a in legal if a[0] in group or a[0] in ways_out])
    if pick is not None and pick[0] in group:
        return env._index(pick)
    if wanted not in group:
        return action
    rest = mask.copy()
    for i in np.flatnonzero(mask):
        rest[i] = env._decode(int(i))[0] not in group
    return policy(env, obs, rest if rest.any() else mask)


def play(job):
    """One policy in one arm over some seeds: (level, mutations held, won)."""
    global _TABLES
    import torch

    from rl.env import DespotRunEnv
    from rl.heuristic import heuristic
    from rl.placement import POLICIES
    from sim.data import load_ruleset
    from tools.hierarchy_eval import make_ppo

    key, path, arm, seeds = job
    torch.set_num_threads(1)
    if _TABLES is None:
        _TABLES = load_ruleset(strict=True)
    env = DespotRunEnv(tables=_TABLES, placement_policy=POLICIES["frontline"],
                       fast_core=True)
    policy = make_ppo(path, env) if path else heuristic
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        mask, n = info["action_mask"], 0
        while mask.any() and n < env.max_steps:
            if arm == "none":
                left = mask.copy()
                for i in np.flatnonzero(mask):
                    left[i] = env._decode(int(i))[0] not in GROUPS["mutations"]
                action = policy(env, obs, left if left.any() else mask)
            else:
                action = choose(env, obs, mask, policy, arm)
            obs, _, term, trunc, info = env.step(action)
            mask, n = info["action_mask"], n + 1
            if term or trunc:
                break
        rows.append((env.state.level, len(env.state.mutations), bool(env.state.won)))
    return key, seeds[0], rows


def interval(xs):
    mean = statistics.mean(xs)
    half = T95[len(xs) - 1] * statistics.stdev(xs) / len(xs) ** 0.5
    return f"{mean:+.3f} [{mean - half:+.3f}, {mean + half:+.3f}]"


def report(rows):
    def level(key):
        return statistics.mean(r[0] for r in rows[key])

    print("| who | the heuristic decides | levels | against `plain` | mutations held | won |")
    print("|---|---|---|---|---|---|")
    for who, arms in (("heuristic", ("plain", "none")), ("agent", ("plain", *GROUPS))):
        for arm in arms:
            keys = [k for k in rows if k.startswith(who) and k.endswith("|" + arm)]
            if not keys:
                continue
            every = [r for k in keys for r in rows[k]]
            pairs = [level(k) - level(k.rsplit("|", 1)[0] + "|plain") for k in keys]
            against = ""
            if arm != "plain" and len(pairs) > 1:
                against = f"{interval(pairs)}, {sum(d > 0 for d in pairs)} of {len(pairs)}"
            elif arm != "plain":
                per_run = [a[0] - b[0] for a, b in zip(rows[keys[0]], rows[f"{who}|plain"], strict=True)]
                half = 1.96 * statistics.stdev(per_run) / len(per_run) ** 0.5
                against = f"{pairs[0]:+.3f} [{pairs[0] - half:+.3f}, {pairs[0] + half:+.3f}]"
            print(f"| {who} | {arm} | {statistics.mean(map(level, keys)):.3f} | {against} | "
                  f"{statistics.mean(r[1] for r in every):.2f} | "
                  f"{sum(r[2] for r in every)} of {len(every)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="the sweep's agents, runs/<tag>_long_s*.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(12)))
    ap.add_argument("--start", type=int, default=40_000)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    rows = json.loads(out.read_text()) if out.exists() else {}
    want = [(f"heuristic|{arm}", None, arm) for arm in ("plain", "none")]
    want += [(f"agent{s}|{arm}", f"runs/{args.tag}_long_s{s}.pt", arm)
             for arm in ("plain", *args.arms) for s in args.seeds]
    seeds = list(range(args.start, args.start + args.runs))
    parts = [seeds[i:i + CHUNK] for i in range(0, len(seeds), CHUNK)]
    jobs = [(key, path, arm, part) for key, path, arm in want if key not in rows
            for part in parts]
    got = {}
    with multiprocessing.Pool(args.jobs) as pool:
        for key, first, played in pool.imap_unordered(play, jobs):
            got.setdefault(key, {})[first] = played
            if len(got[key]) == len(parts):
                rows[key] = [r for f in sorted(got[key]) for r in got[key][f]]
                out.write_text(json.dumps(rows))
    report(rows)


if __name__ == "__main__":
    main()
