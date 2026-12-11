//! Grid, A* and waypoint following.
//!
//! Mirrors `sim/nav.py` exactly, including the order of equal paths, the
//! no-corner-cutting rule, and the `pick_next_waypoint_dist` follower, because
//! those choices measurably change trajectories even on an open grid.

use std::collections::BinaryHeap;

/// `sim.nav.STRAIGHT` and `DIAGONAL`: the cost of a step to the next node.
pub const STRAIGHT: i32 = 6000;
pub const DIAGONAL: i32 = 8485;
pub const NEIGHBOURS: [(i32, i32); 8] = [
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 1),
    (1, 1),
    (1, -1),
    (-1, -1),
];

pub struct Grid {
    pub rows: i32,
    pub cols: i32,
    pub tile: f32,
    pub walkable: Vec<bool>,
}

impl Grid {
    pub fn new(rows: i32, cols: i32, tile: f32, walkable: Vec<bool>) -> Self {
        Grid { rows, cols, tile, walkable }
    }

    #[inline]
    pub fn in_bounds(&self, r: i32, c: i32) -> bool {
        r >= 0 && r < self.rows && c >= 0 && c < self.cols
    }

    #[inline]
    pub fn is_walkable(&self, r: i32, c: i32) -> bool {
        self.in_bounds(r, c) && self.walkable[(r * self.cols + c) as usize]
    }

    #[inline]
    pub fn to_world(&self, r: i32, c: i32) -> (f32, f32) {
        ((c as f32 + 0.5) * self.tile, (r as f32 + 0.5) * self.tile)
    }

    #[inline]
    pub fn to_cell(&self, x: f32, y: f32) -> (i32, i32) {
        ((y / self.tile).floor() as i32, (x / self.tile).floor() as i32)
    }

    #[inline]
    pub fn clamp_world(&self, x: f32, y: f32) -> (f32, f32) {
        (
            x.clamp(0.0, self.cols as f32 * self.tile - 1e-3),
            y.clamp(0.0, self.rows as f32 * self.tile - 1e-3),
        )
    }
}

/// An open node: estimated total, cost so far, when it was found, and its cell.
#[derive(PartialEq, Eq)]
struct Entry(i32, i32, u32, i32);

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // BinaryHeap pops the largest: the smallest total, then the node
        // farther along, then the one found first.
        other
            .0
            .cmp(&self.0)
            .then(self.1.cmp(&other.1))
            .then(other.2.cmp(&self.2))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// The game's heuristic: Euclidean, at scale 1 (its `AstarPath`).
#[inline]
fn distance(a: (i32, i32), b: (i32, i32)) -> i32 {
    let (dr, dc) = ((a.0 - b.0) as f64, (a.1 - b.1) as f64);
    (STRAIGHT as f64 * (dr * dr + dc * dc).sqrt() + 0.5) as i32
}

/// `sim.nav.path_cost`: the cost of the cheapest path between two cells of an
/// open grid.
#[inline]
pub fn path_cost(a: (i32, i32), b: (i32, i32)) -> i32 {
    let (dr, dc) = ((a.0 - b.0).abs(), (a.1 - b.1).abs());
    STRAIGHT * (dr - dc).abs() + DIAGONAL * dr.min(dc)
}

/// The cells of a cheapest path from start to goal, or empty. Whole costs and
/// a fixed order for equal ones, so that `sim.nav.astar` finds the same path.
pub fn astar(grid: &Grid, start: (i32, i32), goal: (i32, i32)) -> Vec<(i32, i32)> {
    if start == goal {
        return vec![start];
    }
    if !grid.is_walkable(goal.0, goal.1) {
        return Vec::new();
    }
    // Python's A* keys a dict, so an out-of-bounds start just finds no
    // neighbours and yields an empty path; the caller then steers straight.
    // A flat array would wrap the index instead, so guard it explicitly.
    if !grid.is_walkable(start.0, start.1) {
        return Vec::new();
    }
    let n = (grid.rows * grid.cols) as usize;
    let idx = |r: i32, c: i32| (r * grid.cols + c) as usize;

    let mut cost = vec![i32::MAX; n];
    let mut came = vec![-1i32; n];
    let mut heap = BinaryHeap::new();
    let mut found = 0;

    cost[idx(start.0, start.1)] = 0;
    heap.push(Entry(distance(start, goal), 0, found, idx(start.0, start.1) as i32));

    while let Some(Entry(_, g, _, cur)) = heap.pop() {
        let (cr, cc) = (cur / grid.cols, cur % grid.cols);
        if (cr, cc) == goal {
            let mut path = Vec::new();
            let mut at = cur;
            while at >= 0 {
                path.push((at / grid.cols, at % grid.cols));
                at = came[at as usize];
            }
            path.reverse();
            return path;
        }
        if g > cost[cur as usize] {
            continue;
        }
        for (dr, dc) in NEIGHBOURS {
            let (nr, nc) = (cr + dr, cc + dc);
            if !grid.is_walkable(nr, nc) {
                continue;
            }
            if dr != 0 && dc != 0 {
                // no corner cutting, as A* Pathfinding Project does by default
                if !(grid.is_walkable(cr + dr, cc) && grid.is_walkable(cr, cc + dc)) {
                    continue;
                }
            }
            let ng = g + if dr != 0 && dc != 0 { DIAGONAL } else { STRAIGHT };
            let ni = idx(nr, nc);
            if ng < cost[ni] {
                cost[ni] = ng;
                came[ni] = cur;
                found += 1;
                heap.push(Entry(ng + distance((nr, nc), goal), ng, found, ni as i32));
            }
        }
    }
    Vec::new()
}

pub struct Follower {
    pub waypoints: Vec<(f32, f32)>,
    pub index: usize,
    pub pick_next_dist: f32,
}

impl Follower {
    pub fn new(pick_next_dist: f32) -> Self {
        Follower { waypoints: Vec::new(), index: 0, pick_next_dist }
    }

    pub fn set_path(&mut self, grid: &Grid, cells: &[(i32, i32)]) {
        self.waypoints = cells.iter().map(|&(r, c)| grid.to_world(r, c)).collect();
        self.index = 0;
    }

    /// Distance to the end of the path once it is the next waypoint (0 with no
    /// path), infinite before that.
    pub fn left(&self, x: f32, y: f32) -> f32 {
        match self.waypoints.last() {
            Some(&(wx, wy)) if self.index + 1 >= self.waypoints.len() => {
                ((wx - x).powi(2) + (wy - y).powi(2)).sqrt()
            }
            Some(_) => f32::INFINITY,
            None => 0.0,
        }
    }

    /// Unit vector toward the current waypoint, advancing past reached ones.
    pub fn desired_direction(&mut self, x: f32, y: f32) -> (f32, f32) {
        while self.index < self.waypoints.len() {
            let (wx, wy) = self.waypoints[self.index];
            let (dx, dy) = (wx - x, wy - y);
            let d = (dx * dx + dy * dy).sqrt();
            if d <= self.pick_next_dist && self.index < self.waypoints.len() - 1 {
                self.index += 1;
                continue;
            }
            if d < 1e-6 {
                return (0.0, 0.0);
            }
            return (dx / d, dy / d);
        }
        (0.0, 0.0)
    }
}
