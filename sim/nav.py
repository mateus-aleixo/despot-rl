"""Room geometry, grid pathfinding and path following.

A room has two grids. Units are placed on the cells of its layout, 24 world
units wide (`Grid.from_layout`), and walk on nodes 6 units apart (`ROOM`), the
same in every room. The standard rooms have no obstacles.
"""
from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass
from functools import cache

from .assumptions import CELL, HOLD, NODE, PICK_NEXT

# 8-connected, in the order of the A* Pathfinding Project's grid graphs.
NEIGHBOURS = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]
# Its costs are whole numbers, 1000 a world unit, and a node is 6 units wide.
STRAIGHT, DIAGONAL = 6000, 8485


@dataclass
class Grid:
    rows: int
    cols: int
    walkable: list[list[bool]]
    tile: float = CELL
    # Where the first cell's corner is. (0, 0) is the corner of `WalkableArea`.
    x0: float = 0.0
    y0: float = 0.0

    @classmethod
    def from_layout(cls, layout) -> Grid:
        """Every cell of the room rectangle is floor.

        The layout's tokens mark spawn zones (`p`, `e1`, `e2`) and the door
        (`s`), not obstacles, so nothing here is blocked. The blank rows above
        a layout count towards where it stands.
        """
        rows, cols = layout.size
        return cls(rows=rows, cols=cols, walkable=[[True] * cols for _ in range(rows)],
                   y0=layout.top * CELL)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_walkable(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and self.walkable[r][c]

    def to_world(self, r: int, c: int, size: int = 1) -> tuple[float, float]:
        """The centre of a cell, or of the `size` x `size` block it starts."""
        return (self.x0 + (c + size / 2) * self.tile,
                self.y0 + (r + size / 2) * self.tile)

    def to_cell(self, x: float, y: float, inset: int = 0) -> tuple[int, int]:
        """The nearest cell, `inset` cells or more from the edge."""
        r, c = int((y - self.y0) // self.tile), int((x - self.x0) // self.tile)
        return (min(max(r, inset), self.rows - 1 - inset),
                min(max(c, inset), self.cols - 1 - inset))

    def clamp_world(self, x: float, y: float, inset: int = 0) -> tuple[float, float]:
        edge = inset * self.tile
        return (min(max(x, self.x0 + edge), self.x0 + self.cols * self.tile - edge - 1e-3),
                min(max(y, self.y0 + edge), self.y0 + self.rows * self.tile - edge - 1e-3))


# The graph of every standard room, for units of Size 1 and 2.
ROOM = Grid(rows=33, cols=78, walkable=[[True] * 78 for _ in range(33)],
            tile=NODE, x0=6.0, y0=5.5)


# `CustomTraversalProvider`: what a node costs on top for every standing unit that
# holds it. A unit that finds no path, or that is stuck, has its own cost raised
# by a step, up to the most, until it stops.
NODE_COST, NODE_COST_STEP, NODE_COST_MOST = 15000, 5000, 30000


def inset_of(size: int) -> int:
    """A Size 3 unit has a graph of its own, a node smaller on every side."""
    return 1 if size >= 3 else 0


def closest_cell(grid: Grid, x: float, y: float, free) -> tuple[float, float]:
    """`C_Grid.GetClosestCell`: the point itself if its cell is free, else the
    middle of the nearest free cell, and the point again if none is. `free` is
    asked about the middle of a cell.

    Cells are tried by the steps to them, across and down together. Of those as
    many steps away the ones on a diagonal come first, and right before left.
    The game leaves out the cells straight above and below, here too."""
    r0, c0 = int((y - grid.y0) // grid.tile), int((x - grid.x0) // grid.tile)

    def open_at(r: int, c: int) -> bool:
        return grid.in_bounds(r, c) and free(*grid.to_world(r, c))

    if open_at(r0, c0):
        return x, y
    for steps in range(1, max(grid.rows, grid.cols) + 1):
        half, odd = steps // 2, steps % 2
        for k in range(half + 1):
            far, short = half + k, half - k
            for sx in (1, -1):
                for sy in (1, -1):
                    if k and far < steps and open_at(r0 + sy * far, c0 + sx * (odd + short)):
                        return grid.to_world(r0 + sy * far, c0 + sx * (odd + short))
                    if open_at(r0 + sy * short, c0 + sx * (odd + far)):
                        return grid.to_world(r0 + sy * short, c0 + sx * (odd + far))
    return x, y


def anywhere(u: float, v: float) -> tuple[float, float]:
    """`C_Grid.GetRandomPosition`: a point of the room for two draws from 0 to 1,
    the first across and the second up. The nodes along the walls are left out on
    three sides, and the one row of them at the bottom is in."""
    return (ROOM.x0 + NODE * (1 + u * (ROOM.cols - 2)),
            ROOM.y0 + NODE * (ROOM.rows - v * (ROOM.rows - 1)))


def near(a, b, reach: float) -> bool:
    """Whether two units stand within `reach` of each other, centre to centre.
    What each test adds to it for the bodies (`UnitSpec.body`) differs from
    effect to effect, see "Scale" in notes/reference-sim.md."""
    return (b.x - a.x) ** 2 + (b.y - a.y) ** 2 <= reach * reach


def path_cost(a: tuple[int, int], b: tuple[int, int]) -> int:
    """The cost of the cheapest path between two cells of an open grid."""
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return STRAIGHT * abs(dr - dc) + DIAGONAL * min(dr, dc)


def _distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    """The game's heuristic: Euclidean, at scale 1 (its `AstarPath`)."""
    dr, dc = a[0] - b[0], a[1] - b[1]
    return int(STRAIGHT * math.sqrt(dr * dr + dc * dc) + 0.5)


def astar(grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    """The cells of a cheapest path, start..goal, or [].

    An open grid has many paths of the same cost, and the one picked decides
    which way two units pass each other. So the costs are whole numbers, and
    equal totals go to the node farther along, then to the one found first:
    both engines then walk the same path."""
    if start == goal:
        return [start]
    if not grid.is_walkable(*goal):
        return []

    open_heap = [(_distance(start, goal), 0, 0, start)]
    came: dict = {start: None}
    cost: dict = {start: 0}
    found = 0
    while open_heap:
        _, back, _, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came[cur]
            return path[::-1]
        if -back > cost[cur]:
            continue
        for dr, dc in NEIGHBOURS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not grid.is_walkable(*nxt):
                continue
            if dr and dc:  # no corner cutting, as A* PP does by default
                if not (grid.is_walkable(cur[0] + dr, cur[1]) and grid.is_walkable(cur[0], cur[1] + dc)):
                    continue
            g = cost[cur] + (DIAGONAL if dr and dc else STRAIGHT)
            if nxt not in cost or g < cost[nxt]:
                cost[nxt] = g
                came[nxt] = cur
                found += 1
                heapq.heappush(open_heap, (g + _distance(nxt, goal), -g, found, nxt))
    return []


@cache
def _open_path(dr: int, dc: int) -> tuple[tuple[int, int], ...]:
    rows, cols = abs(dr) + 1, abs(dc) + 1
    r0, c0 = max(0, -dr), max(0, -dc)
    grid = Grid(rows=rows, cols=cols, walkable=[[True] * cols for _ in range(rows)])
    return tuple((r - r0, c - c0) for r, c in astar(grid, (r0, c0), (r0 + dr, c0 + dc)))


def open_path(start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    """`astar` where nothing is in the way. A cheapest path never leaves the
    rectangle between its two ends, so it depends only on how far apart they
    are, and each distance is searched once."""
    r, c = start
    return [(r + dr, c + dc) for dr, dc in _open_path(goal[0] - r, goal[1] - c)]


class Crowd:
    """How many standing units hold each node of the room
    (`V_Unit.OccupyCurrentPosition`)."""

    def __init__(self):
        self.count = [0] * (ROOM.rows * ROOM.cols)
        self.held: dict[int, tuple[int, int, int, int]] = {}

    @staticmethod
    def square(x: float, y: float, size: int) -> tuple[int, int, int, int]:
        """The nodes a unit holds: first and last row, first and last column."""
        h = HOLD[min(max(size, 1), 3)]
        return (max(int((y - ROOM.y0 - h) // NODE), 0),
                min(int((y - ROOM.y0 + h) // NODE), ROOM.rows - 1),
                max(int((x - ROOM.x0 - h) // NODE), 0),
                min(int((x - ROOM.x0 + h) // NODE), ROOM.cols - 1))

    def hold(self, key: int, square: tuple[int, int, int, int] | None) -> None:
        """Unit `key` holds `square` from now on, or nothing."""
        old = self.held.get(key)
        if old == square:
            return
        if old is not None:
            self._add(old, -1)
            del self.held[key]
        if square is not None:
            self._add(square, 1)
            self.held[key] = square

    def _add(self, square, n: int) -> None:
        r0, r1, c0, c1 = square
        for r in range(r0, r1 + 1):
            for i in range(r * ROOM.cols + c0, r * ROOM.cols + c1 + 1):
                self.count[i] += n

    def least(self, key: int, start: tuple[int, int], goal: tuple[int, int]) -> int:
        """How many nodes that unit `key` holds a path has to enter to get to
        `goal` among them, at the least."""
        square = self.held.get(key)
        if square is None:
            return 0
        r0, r1, c0, c1 = square
        n = 1 + min(goal[0] - r0, r1 - goal[0], goal[1] - c0, c1 - goal[1])
        if r0 <= start[0] <= r1 and c0 <= start[1] <= c1:
            n = min(n, max(abs(goal[0] - start[0]), abs(goal[1] - start[1])))
        return max(n, 0)

    def others(self, cell: tuple[int, int], key: int) -> int:
        """How many units other than `key` hold a node."""
        n = self.count[cell[0] * ROOM.cols + cell[1]]
        mine = self.held.get(key)
        if mine and mine[0] <= cell[0] <= mine[1] and mine[2] <= cell[1] <= mine[3]:
            n -= 1
        return n


class Paths:
    """The cheapest paths of unit `key` from one node (`MultiTargetPath`), where
    every standing unit on a node adds `node_cost` to entering it."""

    def __init__(self, crowd: Crowd, key: int, start: tuple[int, int], inset: int,
                 node_cost: int):
        self.crowd, self.key, self.start = crowd, key, start
        self.inset, self.node_cost = inset, node_cost
        self.cost = {start: 0}
        self.heap = [(0, start)]

    def _extra(self, cell) -> int:
        return self.node_cost * self.crowd.others(cell, self.key)

    def cost_of(self, path: list[tuple[int, int]]) -> int:
        return sum((DIAGONAL if a[0] != b[0] and a[1] != b[1] else STRAIGHT) + self._extra(b)
                   for a, b in itertools.pairwise(path))

    def reach(self, goals: list[tuple[int, int]]) -> int:
        """The cost of the cheapest path to any of `goals`. Every node that
        costs no more is known from then on."""
        inset, rows, cols = self.inset, ROOM.rows, ROOM.cols
        best = min(self.cost.get(g, math.inf) for g in goals)
        goals = set(goals)
        while self.heap and self.heap[0][0] <= best:
            g, cur = heapq.heappop(self.heap)
            if g > self.cost[cur]:
                continue
            for dr, dc in NEIGHBOURS:
                r, c = cur[0] + dr, cur[1] + dc
                if not (inset <= r < rows - inset and inset <= c < cols - inset):
                    continue
                ng = g + (DIAGONAL if dr and dc else STRAIGHT) + self._extra((r, c))
                if ng < self.cost.get((r, c), math.inf):
                    self.cost[(r, c)] = ng
                    heapq.heappush(self.heap, (ng, (r, c)))
                    if ng < best and (r, c) in goals:
                        best = ng
        return best

    def to(self, goal: tuple[int, int]) -> list[tuple[int, int]]:
        """The nodes of the cheapest path. Of equal ones it takes the one that
        keeps nearest to the straight line."""
        self.reach([goal])
        lr, lc = self.start[0] - goal[0], self.start[1] - goal[1]
        path, cur = [goal], goal
        while cur != self.start:
            enter = self.cost[cur] - self._extra(cur)
            best, best_off = None, 0
            for dr, dc in NEIGHBOURS:
                prev = (cur[0] + dr, cur[1] + dc)
                step = DIAGONAL if dr and dc else STRAIGHT
                if self.cost.get(prev, math.inf) + step != enter:
                    continue
                off = abs((prev[0] - goal[0]) * lc - (prev[1] - goal[1]) * lr)
                if best is None or off < best_off:
                    best, best_off = prev, off
            path.append(best)
            cur = best
        return path[::-1]


def trim(crowd: Crowd, key: int, path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """`CS_Paths.Modify`: a path ends where the units standing around its end
    begin, and keeps two nodes at least."""
    n = len(path)
    while n > 2 and crowd.others(path[n - 2], key) > 0:
        n -= 1
    return path[:n]


# `UnitMovement.MovementUpdate`: a unit that has moved less than a tenth of its
# speed over the last half second is stuck. It then turns for points a fifth as
# far ahead, and after half a second of it its node cost goes up.
STUCK_AFTER, STUCK_SHARE, STUCK_LOOK = 0.5, 0.1, 0.2


class PathFollower:
    """Follows a path as the game does (`UnitMovement`, `PathInterpolator`): the
    unit heads for the point of the path `pick_next_dist` away from it
    (`pickNextWaypointDist`)."""

    def __init__(self, grid: Grid = ROOM, pick_next_dist: float = PICK_NEXT):
        self.grid = grid
        self.pick_next_dist = pick_next_dist
        self.look = pick_next_dist
        self.waypoints: list[tuple[float, float]] = []
        self.index = 0          # the segment it is on
        self.trail: deque = deque()
        self.stuck = 0

    def stop(self) -> None:
        """`UnitMovement.Stop`: the path and the stuck check start over."""
        self.waypoints = []
        self.index = 0
        self.look = self.pick_next_dist
        self.trail.clear()
        self.stuck = 0

    def set_path(self, cells: list[tuple[int, int]], x: float, y: float,
                 end: tuple[float, float] | None = None) -> None:
        """Take a new path from where the unit is: `MoveToLocallyClosestPoint`.
        It ends at the middle of its last node, or at the point `end` in it."""
        w = [self.grid.to_world(r, c) for r, c in cells]
        if len(w) == 1:
            w = w * 2
        if end is not None:
            w[-1] = end
        self.waypoints = w

        def away(i):
            return (w[i][0] - x) ** 2 + (w[i][1] - y) ** 2

        i = 0
        while i < len(w) - 2 and away(i + 1) <= away(i):
            i += 1
        # The nearest point is on the segment before or after that node.
        if i > 0 and self._off(i - 1, x, y) < self._off(i, x, y):
            i -= 1
        self.index = i

    def set_line(self, x: float, y: float, end: tuple[float, float]) -> None:
        """Take a straight path, whatever is in the way."""
        self.waypoints = [(x, y), end]
        self.index = 0

    def _along(self, i: int, x: float, y: float) -> float:
        """Where on segment `i` a point falls, from 0 to 1 within it."""
        (ax, ay), (bx, by) = self.waypoints[i], self.waypoints[i + 1]
        dx, dy = bx - ax, by - ay
        sq = dx * dx + dy * dy
        return 0.0 if sq <= 0.0 else ((x - ax) * dx + (y - ay) * dy) / sq

    def _off(self, i: int, x: float, y: float) -> float:
        """Squared distance from a point to segment `i`."""
        (ax, ay), (bx, by) = self.waypoints[i], self.waypoints[i + 1]
        f = min(max(self._along(i, x, y), 0.0), 1.0)
        return (ax + (bx - ax) * f - x) ** 2 + (ay + (by - ay) * f - y) ** 2

    def steer(self, x: float, y: float, step: float) -> tuple[float, float, float]:
        """The direction to walk in, and the distance left once it is on the
        last segment (infinite before that), for a unit that covers `step` in a
        tick: `MoveToCircleIntersection2D`."""
        w = self.waypoints
        if not w:
            return (0.0, 0.0, 0.0)
        reach = max(self.look, 2.0 * step)
        i = self.index
        while i < len(w) - 2 and self._along(i, x, y) > 1.0:
            i += 1
        while i < len(w) - 2 and (w[i + 1][0] - x) ** 2 + (w[i + 1][1] - y) ** 2 <= reach * reach:
            i += 1
        self.index = i
        (ax, ay), (bx, by) = w[i], w[i + 1]
        seg = math.hypot(bx - ax, by - ay)
        f = 1.0
        if seg > 1e-5:
            ux, uy = (bx - ax) / seg, (by - ay) / seg
            dot = (ax - x) * ux + (ay - y) * uy
            disc = dot * dot - ((ax - x) ** 2 + (ay - y) ** 2 - reach * reach)
            f = min(max((-dot + math.sqrt(max(disc, 0.0))) / seg, 0.0), 1.0)
        dx, dy = ax + (bx - ax) * f - x, ay + (by - ay) * f - y
        d = math.hypot(dx, dy)
        left = math.inf if i < len(w) - 2 else d + seg * (1.0 - f)
        if d < 1e-6:
            return (0.0, 0.0, left)
        return (dx / d, dy / d, left)

    def moved(self, x: float, y: float, step: float, ticks: int) -> bool:
        """The stuck check after a step, with `ticks` in `STUCK_AFTER`. True when
        the unit's node cost goes up."""
        self.trail.append((x, y))
        if len(self.trail) < ticks + 2:
            return False
        self.trail.popleft()
        ox, oy = self.trail[0]
        least = STUCK_SHARE * step * (ticks + 1)
        if (x - ox) ** 2 + (y - oy) ** 2 >= least * least:
            self.look = self.pick_next_dist
            self.stuck = 0
            return False
        self.look = STUCK_LOOK * self.pick_next_dist
        self.stuck += 1
        if self.stuck <= ticks:
            return False
        self.stuck = 0
        return True
