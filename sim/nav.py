"""Room geometry, grid pathfinding and path following.

A room has two grids. Units are placed on the cells of its layout, 24 world
units wide (`Grid.from_layout`), and walk on nodes 6 units apart (`ROOM`), the
same in every room. The standard rooms have no obstacles.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

from .assumptions import CELL, NODE, PICK_NEXT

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
    def from_layout(cls, layout) -> "Grid":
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


def inset_of(size: int) -> int:
    """A Size 3 unit has a graph of its own, a node smaller on every side."""
    return 1 if size >= 3 else 0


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


@lru_cache(maxsize=None)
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


class PathFollower:
    """Walks a cell path, advancing when within `pick_next_dist` of a waypoint
    (`UnitMovement.pickNextWaypointDist`)."""

    def __init__(self, grid: Grid = ROOM, pick_next_dist: float = PICK_NEXT):
        self.grid = grid
        self.pick_next_dist = pick_next_dist
        self.waypoints: list[tuple[float, float]] = []
        self.index = 0

    def set_path(self, cells: list[tuple[int, int]]) -> None:
        self.waypoints = [self.grid.to_world(r, c) for r, c in cells]
        self.index = 0

    def left(self, x: float, y: float) -> float:
        """Distance to the end of the path once it is the next waypoint (0 with
        no path), infinite before that."""
        if not self.waypoints:
            return 0.0
        if self.index < len(self.waypoints) - 1:
            return math.inf
        wx, wy = self.waypoints[-1]
        return math.hypot(wx - x, wy - y)

    def desired_direction(self, x: float, y: float) -> tuple[float, float]:
        """Unit vector toward the current waypoint, advancing past reached ones."""
        while self.index < len(self.waypoints):
            wx, wy = self.waypoints[self.index]
            dx, dy = wx - x, wy - y
            d = math.hypot(dx, dy)
            if d <= self.pick_next_dist and self.index < len(self.waypoints) - 1:
                self.index += 1
                continue
            if d < 1e-6:
                return (0.0, 0.0)
            return (dx / d, dy / d)
        return (0.0, 0.0)
