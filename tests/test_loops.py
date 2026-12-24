"""A run cannot go round in circles: not on an action that does nothing, and not
because the heuristic is sent back and forth between two rooms."""
import pytest

from rl.env import DespotRunEnv
from rl.heuristic import heuristic, heuristic_action
from sim.run import EXPLORED, UNEXPLORED, Room, RoomMap, RunState


@pytest.fixture
def run(toy_tables):
    return RunState.new(toy_tables, seed=1, dialogs=False, quests=False)


# ------------------------------------------------------------ an empty shrine

def at_a_shrine(st):
    room = st.rooms.rooms[st.room]
    room.kind, room.extras, room.cleared, room.stock = "mutation", (), True, 1
    return st


def test_a_shrine_gives_its_mutation_once(run):
    at_a_shrine(run)
    assert ("take_mutation", None) in run.legal_actions()
    held = len(run.mutations)
    run.apply(("take_mutation", None))
    assert len(run.mutations) == held + 1
    assert ("take_mutation", None) not in run.legal_actions()


def test_a_shrine_with_nothing_left_to_give_offers_nothing(run):
    """The toy game has so few mutations that a run can hold them all. Taking one
    more was legal and did nothing, and the heuristic took it for ever."""
    at_a_shrine(run)
    while run.mutation_pool():
        run.rooms.rooms[run.room].stock = 1
        run.apply(("take_mutation", None))
    run.rooms.rooms[run.room].stock = 1
    assert ("take_mutation", None) not in run.legal_actions()


def test_the_run_that_took_nothing_for_ever_ends(toy_tables, core):
    env = DespotRunEnv(toy_tables, fast_core=True)
    obs, info = env.reset(seed=16)
    over = False
    while not over:
        obs, _, terminated, truncated, info = env.step(heuristic(env, obs, info["action_mask"]))
        over = terminated or truncated
    assert terminated and not truncated


# ---------------------------------------------------- a teleport on the way on

@pytest.fixture
def corridor(run):
    """`left` is a portal, and its teleport to `right` is as short a way to the one
    room left to clear as the doors are:

        left - here - mid - right - goal
    """
    names = ("left", "here", "mid", "right", "goal", "boss")
    rooms = {n: Room(id=n, row=0, col=k, kind="empty", cleared=True, state=EXPLORED)
             for k, n in enumerate(names)}
    rooms["goal"].cleared, rooms["goal"].state = False, UNEXPLORED
    rooms["boss"].cleared, rooms["boss"].state = False, 0
    run.rooms = RoomMap(rooms, start="mid", boss="boss", portals=["left", "right"])
    run.room = "here"
    run.rooms.set_current("here")
    run.food.amount, run.gold, run.grid = 500.0, 0.0, None
    return run


def walk(st, **options):
    """The rooms the heuristic goes through on its way to a room left to clear."""
    path = [st.room]
    while len(path) < 12:
        kind, to = heuristic_action(st, **options)
        assert kind in ("move", "teleport")
        if not st.rooms.rooms[to].cleared:
            return path
        st.apply((kind, to))
        path.append(st.room)
    return path


def test_the_heuristic_goes_on_through_a_portal(corridor):
    """It went back out of the portal's door, to a room that sent it in again."""
    path = walk(corridor)
    assert path[-1] == "right"
    assert len(path) == len(set(path))


def test_a_teleport_that_leads_away_is_not_taken(corridor):
    corridor.apply(("move", "mid"))
    corridor.apply(("move", "right"))
    kind, to = heuristic_action(corridor)
    assert (kind, to) == ("move", "goal")
    corridor.rooms.rooms["goal"].cleared = True
    corridor.rooms.rooms["here"].cleared = False
    assert walk(corridor) in (["right"], ["right", "left"], ["right", "mid"])
