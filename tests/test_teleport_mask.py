"""A free teleport cannot be repeated back and forth."""
import numpy as np
import pytest

from rl.env import MOVES, DespotRunEnv


@pytest.fixture
def env(toy_tables):
    """A squad on a portal, with every portal of the level cleared."""
    env = DespotRunEnv(tables=toy_tables, dialogs=False, quests=False)
    for seed in range(200):
        env.reset(seed=seed)
        if len(env.state.rooms.portals) >= 2:
            break
    rooms = env.state.rooms
    for rid in rooms.portals:
        rooms.set_current(rid)
        rooms.rooms[rid].cleared = True
    env.state.room = rooms.portals[0]
    rooms.set_current(env.state.room)
    env._mask_cache = None
    return env


def open_teleports(env):
    """The rooms the mask lets the squad teleport to, by action index."""
    return {env._decode(i)[1]: int(i) for i in np.flatnonzero(env.action_mask())
            if len(MOVES) <= i < env.n_moves}


def hop_until_stuck(env, limit=50):
    hops = 0
    while hops < limit and (there := open_teleports(env)):
        env.step(min(there.values()))
        hops += 1
    return hops


def test_a_row_of_teleports_visits_each_portal_once(env):
    portals = len(env.state.rooms.portals)
    assert len(open_teleports(env)) == portals - 1
    assert hop_until_stuck(env) == portals - 1
    assert env.action_mask().any()


def test_the_mask_before_let_it_go_on(env):
    env.repeat_teleports = True
    assert hop_until_stuck(env) == 50


def test_any_other_action_opens_the_portals_again(env):
    hop_until_stuck(env)
    move = next(int(i) for i in np.flatnonzero(env.action_mask()) if i < len(MOVES))
    here = env.state.room
    env.step(move)
    assert env._hopped == set()
    env.state.room = here
    env.state.rooms.set_current(here)
    env._mask_cache = None
    assert open_teleports(env)


def test_a_new_level_forgets_the_old_one(env):
    hop_until_stuck(env)
    env.reset(seed=0)
    assert env._hopped == set()
