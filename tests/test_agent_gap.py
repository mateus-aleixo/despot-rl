"""`tools/agent_gap.py` hands one kind of decision to the heuristic and leaves the
rest of the run alone."""
import numpy as np
import pytest
from agent_gap import GROUPS, choose

from rl.env import DespotRunEnv
from rl.heuristic import heuristic


def actions(env, seed, policy, arm):
    """The kinds and arguments of every action of a run."""
    obs, info = env.reset(seed=seed)
    mask, played, over = info["action_mask"], [], False
    while mask.any() and not over:
        action = choose(env, obs, mask, policy, arm)
        assert mask[action]
        played.append(env._decode(action))
        obs, _, terminated, truncated, info = env.step(action)
        mask, over = info["action_mask"], terminated or truncated
    return played


def leaves_at_once(env, obs, mask):
    """An agent that walks out whenever it can. With no way out it takes the last
    action it has, which is seldom a purchase."""
    legal = [int(i) for i in np.flatnonzero(mask)]
    return next((i for i in legal if env._decode(i)[0] in GROUPS["moves"]), legal[-1])


@pytest.mark.parametrize("arm", GROUPS)
def test_the_heuristic_plays_the_same_run_with_its_own_decisions_handed_to_it(toy_tables, core, arm):
    env = DespotRunEnv(toy_tables, fast_core=True)
    for seed in range(6):
        assert actions(env, seed, heuristic, arm) == actions(env, seed, heuristic, "plain")


@pytest.mark.parametrize(("arm", "kind"), [("shop", "buy_item"), ("free", "take_mutation"),
                                           ("mutations", "buy_mutation"), ("food", "buy_food")])
def test_an_agent_that_buys_nothing_gets_the_heuristics_purchases(toy_tables, core, arm, kind):
    env = DespotRunEnv(toy_tables, fast_core=True)
    kinds = {name: [k for seed in range(12) for k, _ in actions(env, seed, leaves_at_once, name)]
             for name in ("plain", arm)}
    assert kinds[arm].count(kind) > 3 * kinds["plain"].count(kind)
    # And nothing beyond its own group.
    assert set(kinds[arm]) <= set(kinds["plain"]) | GROUPS[arm]
