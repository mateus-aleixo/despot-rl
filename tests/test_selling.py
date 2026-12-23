"""Selling an item nobody holds, and what the policy sees of the stash."""
import numpy as np
import pytest

from rl.env import STASH_SLOTS, DespotRunEnv
from rl.heuristic import heuristic_action
from sim.data import never_given
from sim.run import EXPLORED, UNKNOWN, Human, RunState, Stashed, half_cost


@pytest.fixture
def run(toy_tables):
    """A run past its opening dialog, whose squad all holds an item."""
    st = RunState.new(toy_tables, seed=1, dialogs=False)
    st.squad = [Human(names(toy_tables)[0]) for _ in range(2)]
    return st


def names(tables):
    """The toy's items, the cheapest first."""
    rows = [r for r in tables["Items"] if r["Name"] not in never_given(tables)]
    return [r["Name"] for r in sorted(rows, key=lambda r: r["Cost"])]


def sales(st):
    return [a for a in st.legal_actions() if a[0] == "sell_item"]


def test_a_sale_rounds_half_the_cost_up():
    assert [half_cost(c) for c in (1, 2, 3, 20, 21)] == [1, 1, 2, 10, 11]


def test_an_item_nobody_holds_sells_in_any_room(run):
    name = names(run.tables)[-1]
    run.stash = [Stashed(name)]
    for room in run.rooms.rooms.values():
        run.room, room.cleared = room.id, True
        assert sales(run) == [("sell_item", 0)]
    gold = run.gold
    assert run.apply(("sell_item", 0))["sold"] == name
    assert run.gold == gold + half_cost(run.item_cost(name))
    assert not run.stash and not sales(run)


def test_a_sale_pays_by_what_the_item_cost(run):
    name = names(run.tables)[-1]
    run.stash = [Stashed(name, paid=3.0)]
    assert run.sale_price(run.stash[0]) == 2.0
    # The price goes along into a human's hands and back out of them.
    run.squad.append(Human(None))
    run.hand_out_stash()
    assert run.squad[-1].item == name and run.held_cost(run.squad[-1]) == 3.0
    run.always_on = [{"Name": "GetItemBack", "Param1Name": "percent", "Param1Value": 100}]
    run.return_item(run.squad.pop())
    assert run.stash[0].paid == 3.0


def test_a_discounted_item_keeps_the_price_paid(run):
    shop = next(r for r in run.rooms.rooms.values() if r.has("item_shop"))
    run.room, shop.cleared = shop.id, True
    run.ensure_stock(shop)
    name = names(run.tables)[-1]
    run.offer, run.sale, run.gold = [name], (0, 5.0), 100.0
    run.apply(("buy_item", (0, None)))
    assert run.gold == 95.0 and [(s.name, s.paid) for s in run.stash] == [(name, 5.0)]
    run.apply(("sell_item", 0))
    assert run.gold == 98.0


def test_a_free_item_and_a_quest_prop_do_not_sell(run, monkeypatch):
    name = names(run.tables)[-1]
    run.stash = [Stashed(name, paid=0.5)]
    assert not sales(run)
    run.stash = [Stashed(name)]
    monkeypatch.setattr("sim.run.never_given", lambda tables: {name})
    assert not sales(run)
    gold = run.gold
    run.apply(("sell_item", 0))
    assert run.gold == gold and len(run.stash) == 1


def test_a_revival_charges_half_the_cost_of_an_item_sold(run):
    name = names(run.tables)[-1]
    run.always_on = [{"Name": "GetItemBack", "Param1Name": "percent", "Param1Value": 100}]
    dead = Human(name, paid=7.0)
    run.return_item(dead)
    run.apply(("sell_item", 0))
    gold = run.gold
    run.revive(dead)
    assert run.gold == max(0.0, gold - 4.0)


def starve(st):
    """No food and nobody to spare, in a cleared room with no shop."""
    st.squad, st.gold, st.consumables, st.stash = st.squad[:1], 0.0, [], []
    st.grid = None
    st.food.amount, st.food.moves_left = 0.0, 0
    here = st.rooms.rooms[st.room]
    here.kind, here.extras, here.cleared = "empty", (), True


def test_a_starving_run_is_over_unless_a_sale_can_feed_it(run):
    starve(run)
    if any(a[0] == "teleport" for a in run.legal_actions()):
        pytest.skip("the start is a portal")
    assert run.stranded()
    run.stash = [Stashed(names(run.tables)[-1], paid=1000.0)]
    assert run.stranded()                       # nothing here to spend it on
    run.rooms.rooms[run.room].kind = "food_shop"
    assert not run.stranded()
    run.stash = []
    assert run.stranded()


# ---------------------------------------------------------------- the interface

@pytest.fixture
def env(toy_tables):
    env = DespotRunEnv(tables=toy_tables, dialogs=False)
    env.reset(seed=1)
    env.state.squad = [Human(names(toy_tables)[0]) for _ in range(2)]
    return env


def index(env, action):
    return env.n_moves + env.non_move_actions.index(action)


def stashed(env, prices):
    name = names(env.tables)[0]
    env.state.stash = [Stashed(name, paid=float(p)) for p in prices]
    env._mask_cache = None
    first = index(env, "sell_item_0")
    return [env._decode(i) for i in range(first, first + STASH_SLOTS)
            if env.action_mask()[i]]


def test_the_slots_sell_the_dearest_item_first(env):
    assert stashed(env, [4, 20, 10, 20]) == [("sell_item", k) for k in (1, 3, 2, 0)]
    gold = env.state.gold
    env.step(index(env, "sell_item_0"))
    assert env.state.gold == gold + 10.0
    assert [s.paid for s in env.state.stash] == [4.0, 10.0, 20.0]


def test_a_full_stash_shows_its_dearest_items(env):
    assert stashed(env, range(2, 2 * STASH_SLOTS + 6, 2)) == [
        ("sell_item", k) for k in range(STASH_SLOTS + 1, 1, -1)]


def test_the_policy_sees_the_stash(env):
    empty = env._encode(env.state)
    stashed(env, [4, 20])
    two = env._encode(env.state)
    changed = np.flatnonzero(empty != two)
    # Two slots of three numbers, the count and the total.
    assert len(changed) == 8
    assert two[changed[1]] == pytest.approx(10.0 / 20.0)
    assert two[changed[4]] == pytest.approx(2.0 / 20.0)
    assert two[changed[6]] == pytest.approx(2.0 / 20.0)


# ---------------------------------------------------------------- the heuristic

def test_the_heuristic_walks_to_the_nearest_room_left_to_clear(run):
    """It used to go back and forth between two rooms until the food ran out."""
    run.squad = [Human(None)]
    ids = sorted(run.rooms.rooms, key=run.rooms._distances(run.room).get)
    goal = next(r for r in reversed(ids) if r != run.rooms.boss)
    for rid, room in run.rooms.rooms.items():
        room.state = UNKNOWN if rid == run.rooms.boss else EXPLORED
        room.cleared = rid != goal
        room.kind = "empty" if rid != run.rooms.boss else room.kind
        room.extras = ()
    run.rooms._refresh_known()
    run.food.amount, run.gold = 50.0, 0.0
    away = run.rooms._distances(goal)
    kind, to = heuristic_action(run)
    assert kind in ("move", "teleport") and away[to] < away[run.room]


def test_the_heuristic_sells_only_when_asked(run):
    run.stash = [Stashed(n) for n in names(run.tables)[:3]]
    assert heuristic_action(run)[0] != "sell_item"
    worst = min(range(3), key=lambda k: (run.item_power(run.stash[k].name, 1), -k))
    assert heuristic_action(run, keep=2) == ("sell_item", worst)
    assert heuristic_action(run, keep=3)[0] != "sell_item"
