"""`way_on` shows which moves lead nearer a room still to clear, and changes
nothing else the policy sees."""
import numpy as np
import pytest

from rl.env import ROOM_KINDS, DespotRunEnv
from rl.heuristic import heuristic


def to_clear(rooms):
    """The same distances the slow way, one search from each room."""
    left = [r for r in rooms.known() if not rooms.rooms[r].cleared]
    left = [r for r in left if r != rooms.boss] or left
    out = {}
    for rid in left:
        for room, hops in rooms._distances(rid, known_only=True).items():
            out[room] = min(hops, out.get(room, hops))
    return out


@pytest.fixture
def pair(toy_tables, core):
    """One run seen by two environments, without the option and with it."""
    return [DespotRunEnv(toy_tables, fast_core=True, way_on=on) for on in (False, True)]


def test_only_the_nearer_bits_change_and_they_say_what_is_nearer(pair):
    hidden, shown = pair
    per, changed = 7 + len(ROOM_KINDS), 0
    for seed in range(8):
        (a, info), (b, _) = hidden.reset(seed=seed), shown.reset(seed=seed)
        over = False
        while not over:
            st = shown.state
            hops, far = to_clear(st.rooms), 99
            assert shown._way_on(st) == hops
            nearer = [rid is not None and hops.get(rid, far) < hops.get(st.room, far)
                      for rid in shown._move_targets(st)]
            differs = np.flatnonzero(a != b)
            assert not a[differs].any()
            assert (b[differs] == 1.0).all()
            assert len(differs) == sum(nearer)
            if len(differs):
                # One entry per move, `per` apart, in the order of the moves.
                assert (np.diff(differs) == per * np.diff(np.flatnonzero(nearer))).all()
            changed += len(differs)
            action = heuristic(hidden, a, info["action_mask"])
            a, _, terminated, truncated, info = hidden.step(action)
            b = shown.step(action)[0]
            over = terminated or truncated
    assert changed > 50


def test_the_boss_is_the_way_on_only_when_nothing_else_is_left(pair):
    env = pair[1]
    env.reset(seed=1)
    rooms = env.state.rooms
    for room in rooms.rooms.values():
        room.state, room.cleared = 1, True
    boss = rooms.rooms[rooms.boss]
    boss.cleared = False
    assert env._way_on(env.state)[rooms.boss] == 0
    other = next(r for r in rooms.rooms if r != rooms.boss)
    rooms.rooms[other].cleared = False
    hops = env._way_on(env.state)
    assert hops[other] == 0
    assert hops[rooms.boss] > 0
    for room in rooms.rooms.values():
        room.cleared = True
    assert env._way_on(env.state) == {}
