"""Room geometry, grid pathfinding and path following.

The walkability grid comes from the room layout for now. The shipped A* graph
caches carry the true obstacle map (three grids per room shape, one per unit
collision size); parsing their node records is the next fidelity step, and
`Grid.from_astar_cache` is where that will land. Everything above the grid --
A*, waypoint following -- is written against the grid interface, so swapping
the source does not touch it.

Distances are world units. One tile is 6 world units, from the graph caches'
`"nodeSize": 6`.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .assumptions import TILE

# 8-connected, in the order of the A* Pathfinding Project's grid graphs.
NEIGHBOURS = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]
# Its costs are whole numbers, 1000 a world unit, and a node is 6 units wide.
STRAIGHT, DIAGONAL = 6000, 8485


@dataclass
class Grid:
    rows: int
    cols: int
    walkable: list[list[bool]]
    tile: float = TILE

    @classmethod
    def from_layout(cls, layout) -> "Grid":
        """Every cell of the room rectangle is floor.

        The layout's tokens mark spawn zones (`p`, `e1`, `e2`) and the door
        (`s`), not obstacles, so nothing here is blocked. Real obstacles come
        from the A* cache.
        """
        rows, cols = layout.size
        return cls(rows=rows, cols=cols, walkable=[[True] * cols for _ in range(rows)])

    @classmethod
    def from_astar_cache(cls, _cache_bytes: bytes) -> "Grid":
        raise NotImplementedError(
            "A* node record layout is not decoded yet: uint32 count then 22 bytes "
            "per node, with a coordinate field stepping by 6000 (nodeSize 6 at "
            "Int3's 1000-unit fixed point). See notes/datamining.md.")

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_walkable(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and self.walkable[r][c]

    def to_world(self, r: int, c: int) -> tuple[float, float]:
        """Cell centre in world coordinates."""
        return ((c + 0.5) * self.tile, (r + 0.5) * self.tile)

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(y // self.tile), int(x // self.tile))

    def clamp_world(self, x: float, y: float) -> tuple[float, float]:
        return (min(max(x, 0.0), self.cols * self.tile - 1e-3),
                min(max(y, 0.0), self.rows * self.tile - 1e-3))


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


class PathFollower:
    """Walks a cell path, advancing when within `pick_next_dist` of a waypoint.

    `pick_next_dist` is 12 on the shipped Swordsman prefab
    (`UnitMovement.pickNextWaypointDist`).
    """

    def __init__(self, grid: Grid, pick_next_dist: float = 12.0):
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
