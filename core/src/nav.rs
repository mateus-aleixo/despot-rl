//! Grid, A* and waypoint following.
//!
//! Mirrors `sim/nav.py` exactly, including the order of equal paths and the
//! `pick_next_waypoint_dist` follower, because those choices measurably change
//! trajectories even on an open grid.

use std::collections::BinaryHeap;
use std::sync::OnceLock;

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

/// `sim.nav.ROOM`: the graph of every standard room, 33 rows of 78 nodes.
const ROWS: i32 = 33;
const COLS: i32 = 78;
const NODE: f32 = 6.0;
const X0: f32 = 6.0;
const Y0: f32 = 5.5;
/// `sim.assumptions.ROOM_SIZE`.
pub const ROOM_SIZE: (f32, f32) = (480.0, 209.0);

/// The nearest node, `inset` nodes or more from the edge.
#[inline]
pub fn to_cell(x: f32, y: f32, inset: i32) -> (i32, i32) {
    (
        (((y - Y0) / NODE).floor() as i32).clamp(inset, ROWS - 1 - inset),
        (((x - X0) / NODE).floor() as i32).clamp(inset, COLS - 1 - inset),
    )
}

#[inline]
pub fn clamp_world(x: f32, y: f32, inset: i32) -> (f32, f32) {
    let edge = inset as f32 * NODE;
    (
        x.clamp(X0 + edge, X0 + COLS as f32 * NODE - edge - 1e-3),
        y.clamp(Y0 + edge, Y0 + ROWS as f32 * NODE - edge - 1e-3),
    )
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

/// `sim.nav.astar` on an open grid of `rows` x `cols`: the cells of a cheapest
/// path. Whole costs and a fixed order for equal ones, so that both engines
/// find the same path.
fn astar(rows: i32, cols: i32, start: (i32, i32), goal: (i32, i32)) -> Vec<(i32, i32)> {
    let mut cost = vec![i32::MAX; (rows * cols) as usize];
    let mut came = vec![-1i32; (rows * cols) as usize];
    let mut heap = BinaryHeap::new();
    let mut found = 0;

    let first = start.0 * cols + start.1;
    cost[first as usize] = 0;
    heap.push(Entry(distance(start, goal), 0, found, first));

    while let Some(Entry(_, g, _, cur)) = heap.pop() {
        let (cr, cc) = (cur / cols, cur % cols);
        if (cr, cc) == goal {
            let mut path = Vec::new();
            let mut at = cur;
            while at >= 0 {
                path.push((at / cols, at % cols));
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
            if nr < 0 || nr >= rows || nc < 0 || nc >= cols {
                continue;
            }
            let ng = g + if dr != 0 && dc != 0 { DIAGONAL } else { STRAIGHT };
            let ni = nr * cols + nc;
            if ng < cost[ni as usize] {
                cost[ni as usize] = ng;
                came[ni as usize] = cur;
                found += 1;
                heap.push(Entry(ng + distance((nr, nc), goal), ng, found, ni));
            }
        }
    }
    Vec::new()
}

const SPAN_R: i32 = 2 * ROWS - 1;
const SPAN_C: i32 = 2 * COLS - 1;
/// The path to every distance a unit can be asked to go, searched when first
/// needed and shared by every fight of the process.
static PATHS: [OnceLock<Vec<(i32, i32)>>; (SPAN_R * SPAN_C) as usize] =
    [const { OnceLock::new() }; (SPAN_R * SPAN_C) as usize];

/// `sim.nav._open_path`: a cheapest path where nothing is in the way, as steps
/// from its start.
fn open_path(dr: i32, dc: i32) -> &'static [(i32, i32)] {
    PATHS[((dr + ROWS - 1) * SPAN_C + dc + COLS - 1) as usize].get_or_init(|| {
        let (r0, c0) = ((-dr).max(0), (-dc).max(0));
        astar(dr.abs() + 1, dc.abs() + 1, (r0, c0), (r0 + dr, c0 + dc))
            .iter()
            .map(|&(r, c)| (r - r0, c - c0))
            .collect()
    })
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

    /// The path between two nodes of the room (`sim.nav.open_path`).
    pub fn set_path(&mut self, start: (i32, i32), goal: (i32, i32)) {
        self.waypoints.clear();
        for &(dr, dc) in open_path(goal.0 - start.0, goal.1 - start.1) {
            self.waypoints.push((
                X0 + ((start.1 + dc) as f32 + 0.5) * NODE,
                Y0 + ((start.0 + dr) as f32 + 0.5) * NODE,
            ));
        }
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
