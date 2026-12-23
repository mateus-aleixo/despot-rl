"""Grid pathfinding and waypoint following (sim/nav.py)."""
import heapq
import itertools
import math
import random
from collections import deque

import pytest

from sim.assumptions import CELL, NODE
from sim.data import RoomLayout
from sim.nav import (DIAGONAL, NEIGHBOURS, NODE_COST, ROOM, STRAIGHT, Crowd, Grid,
                     PathFollower, Paths, astar, inset_of, open_path, trim)
from sim import nav


def grid_from(rows: list[str]) -> Grid:
    """'.' is floor, '#' is blocked."""
    return Grid(rows=len(rows), cols=len(rows[0]),
                walkable=[[ch != "#" for ch in row] for row in rows])


def legal_step(grid: Grid, a, b) -> bool:
    """One 8-connected move with A* Pathfinding Project's no-corner-cutting rule."""
    dr, dc = b[0] - a[0], b[1] - a[1]
    if max(abs(dr), abs(dc)) != 1 or not grid.is_walkable(*b):
        return False
    if dr and dc:
        return grid.is_walkable(a[0] + dr, a[1]) and grid.is_walkable(a[0], a[1] + dc)
    return True


def path_cost(path) -> int:
    return sum(DIAGONAL if a[0] != b[0] and a[1] != b[1] else STRAIGHT
               for a, b in itertools.pairwise(path))


def dijkstra_cost(grid: Grid, start, goal):
    """Reference shortest-path cost under the same movement rules, or None."""
    best = {start: 0}
    heap = [(0, start)]
    while heap:
        g, cur = heapq.heappop(heap)
        if cur == goal:
            return g
        if g > best[cur]:
            continue
        for dr, dc in NEIGHBOURS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not legal_step(grid, cur, nxt):
                continue
            ng = g + (DIAGONAL if dr and dc else STRAIGHT)
            if ng < best.get(nxt, math.inf):
                best[nxt] = ng
                heapq.heappush(heap, (ng, nxt))
    return None


OPEN = grid_from(["....."] * 5)


def test_straight_line():
    assert astar(OPEN, (2, 0), (2, 4)) == [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]


def test_diagonal_across_open_floor():
    assert astar(OPEN, (0, 0), (3, 3)) == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_start_is_goal():
    assert astar(OPEN, (1, 1), (1, 1)) == [(1, 1)]


def test_blocked_or_unreachable_goal_gives_empty_path():
    walled = grid_from(["..#..",
                        "..#..",
                        "..#.."])
    assert astar(walled, (0, 0), (0, 4)) == []
    assert astar(walled, (0, 0), (1, 2)) == []


def test_no_corner_cutting():
    # Both orthogonal cells blocked: the diagonal is not a move at all.
    assert astar(grid_from([".#", "#."]), (0, 0), (1, 1)) == []
    # One blocked: the path has to go round the corner.
    assert astar(grid_from([".#", ".."]), (0, 0), (1, 1)) == [(0, 0), (1, 0), (1, 1)]


def test_routes_through_the_only_gap():
    grid = grid_from(["...#...",
                      "...#...",
                      ".......",
                      "...#...",
                      "...#..."])
    path = astar(grid, (0, 0), (0, 6))
    assert (2, 3) in path
    assert all(legal_step(grid, a, b) for a, b in itertools.pairwise(path))


def test_matches_a_reference_dijkstra_on_random_grids():
    rng = random.Random(1234)
    for _ in range(300):
        rows, cols = rng.randint(3, 9), rng.randint(3, 11)
        grid = Grid(rows=rows, cols=cols,
                    walkable=[[rng.random() > 0.3 for _ in range(cols)] for _ in range(rows)])
        floor = [(r, c) for r in range(rows) for c in range(cols) if grid.walkable[r][c]]
        if len(floor) < 2:
            continue
        start, goal = rng.sample(floor, 2)
        want = dijkstra_cost(grid, start, goal)
        path = astar(grid, start, goal)
        if want is None:
            assert path == []
            continue
        assert path[0] == start and path[-1] == goal
        assert all(legal_step(grid, a, b) for a, b in itertools.pairwise(path))
        assert path_cost(path) == want


def test_open_grid_cost_is_that_of_the_path():
    grid = grid_from(["." * 12] * 9)
    cells = [(r, c) for r in range(grid.rows) for c in range(grid.cols)]
    for start in cells[::7]:
        for goal in cells:
            assert path_cost(astar(grid, start, goal)) == nav.path_cost(start, goal)


def test_world_and_cell_coordinates_round_trip():
    grid = grid_from(["...."] * 3)
    assert grid.to_world(0, 0) == (CELL / 2, CELL / 2)
    for r in range(grid.rows):
        for c in range(grid.cols):
            assert grid.to_cell(*grid.to_world(r, c)) == (r, c)


def test_clamp_keeps_points_inside_the_room():
    grid = grid_from(["...."] * 3)
    x, y = grid.clamp_world(-50.0, 1e9)
    assert 0.0 <= x < grid.cols * grid.tile
    assert 0.0 <= y < grid.rows * grid.tile
    assert grid.to_cell(x, y) == (grid.rows - 1, 0)


def test_open_path_is_the_path_astar_finds():
    rng = random.Random(7)
    for _ in range(300):
        start, goal = ((rng.randrange(ROOM.rows), rng.randrange(ROOM.cols)) for _ in range(2))
        assert open_path(start, goal) == astar(ROOM, start, goal)


def test_room_nodes_and_the_smaller_graph_of_a_size_3_unit():
    assert ROOM.to_cell(-100.0, -100.0) == (0, 0)
    assert ROOM.to_cell(1e9, 1e9) == (32, 77)
    assert ROOM.to_cell(-100.0, 1e9, inset_of(3)) == (31, 1)
    for size in (1, 2, 3):
        x, y = ROOM.clamp_world(-100.0, 1e9, inset_of(size))
        assert ROOM.to_cell(x, y, inset_of(size)) == ROOM.to_cell(x, y)


def test_places_cut_a_zone_into_blocks_of_the_units_size():
    layout = RoomLayout(id=1, type=0, tags=[],
                        grid=[["e1.1", "e1.1", "e1.2", "p"],
                              ["e1.1", "e1.1", "e1.2:e2", "p"]])
    cells = layout.places("e1", 1)
    assert [xy for xy, _ in cells] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert cells[2][1] == {2}
    assert layout.places("e1", 2) == [((0, 0), frozenset({1}))]
    assert layout.places("e2", 1) == [((1, 2), frozenset({0}))]
    assert layout.places("e1", 3) == []


def test_grid_from_layout_is_all_floor():
    layout = RoomLayout(id=1, type=0, tags=[], grid=[["p", "", "e1"], ["", "s", ""]])
    grid = Grid.from_layout(layout)
    assert (grid.rows, grid.cols) == (2, 3)
    assert all(all(row) for row in grid.walkable)


def crowd_of(units, size=1) -> Crowd:
    """Standing units in the middle of the given cells."""
    crowd = Crowd()
    for k, (r, c) in enumerate(units):
        crowd.hold(k, Crowd.square(*ROOM.to_world(r, c), size))
    return crowd


def test_a_standing_unit_holds_a_square_that_grows_with_its_size():
    x, y = ROOM.to_world(16, 40)
    assert Crowd.square(x, y, 1) == (14, 18, 38, 42)
    assert Crowd.square(x, y, 2) == (13, 19, 37, 43)
    assert Crowd.square(x, y, 3) == (12, 20, 36, 44)
    # Cut off at the walls.
    assert Crowd.square(*ROOM.to_world(0, 77), 1) == (0, 2, 75, 77)


def test_held_nodes_are_counted_and_let_go():
    crowd = crowd_of([(16, 40), (16, 42)])
    assert sum(crowd.count) == 50
    assert crowd.others((16, 41), 99) == 2
    assert crowd.others((16, 41), 0) == 1          # not itself
    assert crowd.others((16, 38), 1) == 1
    crowd.hold(0, None)
    crowd.hold(1, crowd.held[1])
    assert sum(crowd.count) == 25
    crowd.hold(1, None)
    assert not any(crowd.count) and not crowd.held


def crowded_cost(crowd, key, start, goal, node_cost):
    """Reference cost by Bellman-Ford, which settles nothing in advance."""
    best, todo = {start: 0}, deque([start])
    while todo:
        a = todo.popleft()
        for dr, dc in NEIGHBOURS:
            b = (a[0] + dr, a[1] + dc)
            if not (0 <= b[0] < ROOM.rows and 0 <= b[1] < ROOM.cols):
                continue
            g = (best[a] + (DIAGONAL if dr and dc else STRAIGHT)
                 + node_cost * crowd.others(b, key))
            if g < best.get(b, math.inf):
                best[b] = g
                todo.append(b)
    return best[goal]


def test_crowded_paths_are_the_cheapest():
    rng = random.Random(11)
    for size in (1, 2, 3, 1):
        units = [(rng.randrange(ROOM.rows), rng.randrange(20, 60)) for _ in range(12)]
        crowd = crowd_of(units, size)
        start, goal = units[0], units[1]
        paths = Paths(crowd, 0, start, 0, NODE_COST)
        path = paths.to(goal)
        assert path[0] == start and path[-1] == goal
        assert all(legal_step(ROOM, a, b) for a, b in itertools.pairwise(path))
        want = crowded_cost(crowd, 0, start, goal, NODE_COST)
        assert paths.cost_of(path) == paths.cost[goal] == want
        assert want >= nav.path_cost(start, goal) + NODE_COST * crowd.least(1, start, goal)


def test_a_path_goes_round_a_standing_unit():
    crowd = crowd_of([(16, 40)])
    path = Paths(crowd, 99, (16, 30), 0, NODE_COST).to((16, 50))
    assert all(crowd.others(cell, 99) == 0 for cell in path)
    # With nobody there it is the straight line.
    assert Paths(Crowd(), 99, (16, 30), 0, NODE_COST).to((16, 50)) == open_path((16, 30), (16, 50))


def test_the_least_a_unit_adds_to_the_paths_to_it():
    crowd = crowd_of([(16, 40)])
    assert crowd.least(0, (16, 20), (16, 40)) == 3
    assert crowd.least(0, (16, 41), (16, 40)) == 1
    assert crowd.least(5, (16, 20), (16, 40)) == 0         # it holds nothing
    open_cost = nav.path_cost((16, 20), (16, 40))
    paths = Paths(crowd, 99, (16, 20), 0, NODE_COST)
    assert paths.reach([(16, 40)]) == open_cost + 3 * NODE_COST


def test_a_path_ends_where_the_units_around_its_end_begin():
    crowd = crowd_of([(16, 40)])
    path = open_path((16, 30), (16, 40))
    assert trim(crowd, 99, path)[-1] == (16, 38)           # the first held node
    assert trim(crowd, 0, path) == path                    # its own do not count
    assert len(trim(crowd_of([(16, 32), (16, 36), (16, 40)]), 99, path)) == 2


def test_follower_heads_for_the_point_of_the_path_that_far_away():
    follower = PathFollower(ROOM, pick_next_dist=12.0)
    follower.set_path([(5, c) for c in range(5, 12)], *ROOM.to_world(5, 5))
    x, y = ROOM.to_world(5, 5)
    ux, uy, left = follower.steer(x, y + 4.0, 1.0)
    # The point where a circle of 12 crosses the path.
    ahead = math.sqrt(12.0 ** 2 - 4.0 ** 2)
    assert (ux, uy) == pytest.approx((ahead / 12.0, -4.0 / 12.0))
    assert left == math.inf
    x, y = ROOM.to_world(5, 11)
    assert follower.steer(x - 3.0, y, 1.0) == pytest.approx((1.0, 0.0, 3.0))
    # At the end there is nowhere left to go.
    assert follower.steer(x, y, 1.0)[:2] == (0.0, 0.0)
    follower.stop()
    assert follower.steer(x, y, 1.0) == (0.0, 0.0, 0.0)


def test_a_new_path_is_taken_up_where_the_unit_is():
    follower = PathFollower(ROOM, pick_next_dist=12.0)
    follower.set_path([(5, c) for c in range(5, 20)], *ROOM.to_world(5, 9))
    assert follower.index in (3, 4)
    follower.set_path([(5, 5)], *ROOM.to_world(5, 4))      # one node
    assert follower.steer(*ROOM.to_world(5, 4), 1.0) == pytest.approx((1.0, 0.0, NODE))


def test_follower_walks_a_path_to_its_end():
    path = open_path((2, 2), (12, 30))
    follower = PathFollower(ROOM, pick_next_dist=12.0)
    x, y = ROOM.to_world(*path[0])
    goal = ROOM.to_world(*path[-1])
    follower.set_path(path, x, y)
    for _ in range(1000):
        dx, dy, left = follower.steer(x, y, 0.4)
        if left < 1e-6:
            break
        assert math.hypot(dx, dy) == pytest.approx(1.0)
        go = min(0.4, left)
        x, y = x + go * dx, y + go * dy
    assert math.dist((x, y), goal) < 1e-5


def test_a_unit_that_does_not_get_on_is_stuck():
    follower = PathFollower(ROOM, pick_next_dist=12.0)
    raised = [k for k in range(80) if follower.moved(50.0, 50.0, 1.0, 25)]
    # 26 ticks before the first check, then half a second of being stuck.
    assert raised == [51, 77]
    assert follower.look == pytest.approx(2.4)
    for k in range(26):
        assert not follower.moved(50.0 + k, 50.0, 1.0, 25)
    assert follower.look == 12.0 and follower.stuck == 0
