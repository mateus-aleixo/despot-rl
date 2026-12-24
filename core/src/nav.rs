//! Grid, paths and path following.
//!
//! Mirrors `sim/nav.py` exactly, including which of two equal paths is taken,
//! because those choices measurably change trajectories even on an open grid.

use std::collections::{BinaryHeap, VecDeque};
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
/// `sim.battle.FEAR_CORNERS`.
pub const FEAR_CORNERS: [(i32, i32); 4] = [(32, 1), (0, 0), (32, 77), (0, 77)];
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

/// `sim.nav.anywhere`: a point of the room for two draws from 0 to 1.
pub fn anywhere(u: f64, v: f64) -> (f32, f32) {
    let node = f64::from(NODE);
    (
        (f64::from(X0) + node * (1.0 + u * f64::from(COLS - 2))) as f32,
        (f64::from(Y0) + node * (f64::from(ROWS) - v * f64::from(ROWS - 1))) as f32,
    )
}

/// `sim.nav.closest_cell` on the room's nodes (`C_Grid.GetClosestCell`): the
/// point itself if its node is free, else the middle of the nearest free node,
/// and the point again if none is.
pub fn closest_cell(x: f32, y: f32, free: impl Fn(f32, f32) -> bool) -> (f32, f32) {
    let (r0, c0) = (((y - Y0) / NODE).floor() as i32, ((x - X0) / NODE).floor() as i32);
    let open = |r: i32, c: i32| {
        if !(0..ROWS).contains(&r) || !(0..COLS).contains(&c) {
            return None;
        }
        let (px, py) = to_world((r, c));
        free(px, py).then_some((px, py))
    };
    if open(r0, c0).is_some() {
        return (x, y);
    }
    for steps in 1..=ROWS.max(COLS) {
        let (half, odd) = (steps / 2, steps % 2);
        for k in 0..=half {
            let (far, short) = (half + k, half - k);
            for sx in [1, -1] {
                for sy in [1, -1] {
                    if k > 0 && far < steps {
                        if let Some(at) = open(r0 + sy * far, c0 + sx * (odd + short)) {
                            return at;
                        }
                    }
                    if let Some(at) = open(r0 + sy * short, c0 + sx * (odd + far)) {
                        return at;
                    }
                }
            }
        }
    }
    (x, y)
}

/// The nearest node to a point that has all the nodes of a `body` to the edge.
pub fn closest_inside(x: f32, y: f32, body: f32) -> (f32, f32) {
    let edge = (body / NODE).floor() * NODE;
    let (right, low) = (X0 + COLS as f32 * NODE - edge, Y0 + ROWS as f32 * NODE - edge);
    closest_cell(x, y, |px, py| X0 + edge < px && px < right && Y0 + edge < py && py < low)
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

/// `sim.nav.NODE_COST`, its step and the most it gets to.
pub const NODE_COST: i32 = 15000;
pub const NODE_COST_STEP: i32 = 5000;
pub const NODE_COST_MOST: i32 = 30000;

pub type Cell = (i32, i32);
/// First and last row, first and last column.
type Square = (i32, i32, i32, i32);

/// The arrays of `Crowd` have a border of one node around the room.
const WIDE: i32 = COLS + 2;
const NODES: usize = ((ROWS + 2) * WIDE) as usize;

#[inline]
fn at(cell: Cell) -> usize {
    ((cell.0 + 1) * WIDE + cell.1 + 1) as usize
}

#[inline]
fn cell_of(k: usize) -> Cell {
    (k as i32 / WIDE - 1, k as i32 % WIDE - 1)
}

/// `NEIGHBOURS` as steps in those arrays, with what each costs.
const AROUND: [(isize, i32); 8] = {
    let mut out = [(0, 0); 8];
    let mut i = 0;
    while i < 8 {
        let (dr, dc) = NEIGHBOURS[i];
        let cost = if dr != 0 && dc != 0 { DIAGONAL } else { STRAIGHT };
        out[i] = ((dr * WIDE + dc) as isize, cost);
        i += 1;
    }
    out
};
/// The queue of a search is cut into pieces this wide (as a power of two). A
/// step costs more, so a search from one node settles each piece in one go.
const PIECE: i32 = 12;
/// The cost of a node out of bounds: less than any path.
const OUT: i32 = -1;

#[inline]
fn away(a: Cell, b: Cell) -> i32 {
    (a.0 - b.0).abs().max((a.1 - b.1).abs())
}

/// The middle of a node.
#[inline]
pub fn to_world(cell: Cell) -> (f32, f32) {
    (X0 + (cell.1 as f32 + 0.5) * NODE, Y0 + (cell.0 as f32 + 0.5) * NODE)
}

/// Where a search may end: a node, and how many nodes that the unit on it holds
/// a path has to enter to get there, at the least (`sim.nav.Crowd.least`).
#[derive(Clone, Copy)]
pub struct Goal {
    pub cell: Cell,
    pub held: i32,
}

/// `sim.nav.Crowd`: how many standing units hold each node of the room. The
/// search for a path through them (`sim.nav.Paths`) is here too, so that its
/// arrays are made once.
pub struct Crowd {
    count: Vec<u16>,
    held: Vec<Option<Square>>,
    /// Goes up whenever a unit starts or stops to hold nodes.
    pub version: u32,
    cost: Vec<i32>,
    /// Estimated cost from a node to a goal, -1 before it is known.
    ahead: Vec<i32>,
    queue: Vec<Vec<(i32, u16)>>,
    /// The piece of the queue that `flood` goes on with.
    piece: usize,
}

impl Crowd {
    pub fn new() -> Self {
        Crowd {
            count: vec![0; NODES],
            held: Vec::new(),
            version: 0,
            cost: vec![i32::MAX; NODES],
            ahead: vec![-1; NODES],
            queue: Vec::new(),
            piece: 0,
        }
    }

    /// `sim.nav.Crowd.square`, with `half` the half of its side.
    pub fn square(x: f32, y: f32, half: f32) -> Square {
        (
            (((y - Y0 - half) / NODE).floor() as i32).max(0),
            (((y - Y0 + half) / NODE).floor() as i32).min(ROWS - 1),
            (((x - X0 - half) / NODE).floor() as i32).max(0),
            (((x - X0 + half) / NODE).floor() as i32).min(COLS - 1),
        )
    }

    /// Unit `i` holds `square` from now on, or nothing.
    pub fn hold(&mut self, i: usize, square: Option<Square>) {
        if self.held.len() <= i {
            self.held.resize(i + 1, None);
        }
        if self.held[i] != square {
            self.count_in(i, false);
            self.held[i] = square;
            self.count_in(i, true);
            self.version += 1;
        }
    }

    /// Adds what unit `i` holds to the counts, or takes it out of them: a unit
    /// is not in its own way.
    pub fn count_in(&mut self, i: usize, there: bool) {
        let Some((r0, r1, c0, c1)) = self.held[i] else { return };
        for r in r0..=r1 {
            for k in &mut self.count[at((r, c0))..=at((r, c1))] {
                if there {
                    *k += 1;
                } else {
                    *k -= 1;
                }
            }
        }
    }

    pub fn least(&self, i: usize, start: Cell, goal: Cell) -> i32 {
        let Some(&Some((r0, r1, c0, c1))) = self.held.get(i) else {
            return 0;
        };
        let mut n =
            1 + (goal.0 - r0).min(r1 - goal.0).min(goal.1 - c0).min(c1 - goal.1);
        if r0 <= start.0 && start.0 <= r1 && c0 <= start.1 && start.1 <= c1 {
            n = n.min(away(start, goal));
        }
        n.max(0)
    }

    #[inline]
    fn extra(&self, cell: Cell, node_cost: i32) -> i32 {
        self.count[at(cell)] as i32 * node_cost
    }

    /// The cost of an open path (`open_path`) with the units on it.
    pub fn cost_of_open(&self, start: Cell, goal: Cell, node_cost: i32) -> i32 {
        open_path(goal.0 - start.0, goal.1 - start.1)
            .iter()
            .skip(1)
            .map(|&(dr, dc)| self.extra((start.0 + dr, start.1 + dc), node_cost))
            .sum::<i32>()
            + path_cost(start, goal)
    }

    /// Starts a search: no node is known, and those out of bounds can not get
    /// any cheaper.
    pub fn begin(&mut self, start: Cell, inset: i32) {
        self.queue.iter_mut().for_each(Vec::clear);
        self.piece = 0;
        self.cost.fill(i32::MAX);
        let (top, bottom) = (at((inset - 1, -1)), at((ROWS - inset, -1)));
        self.cost[top..top + WIDE as usize].fill(OUT);
        self.cost[bottom..bottom + WIDE as usize].fill(OUT);
        for r in inset..ROWS - inset {
            self.cost[at((r, inset - 1))] = OUT;
            self.cost[at((r, COLS - inset))] = OUT;
        }
        self.cost[at(start)] = 0;
        self.put(0, 0, at(start));
    }

    #[inline]
    fn put(&mut self, total: i32, cost: i32, k: usize) {
        let piece = (total >> PIECE) as usize;
        if piece >= self.queue.len() {
            self.queue.resize_with(piece + 1, Vec::new);
        }
        self.queue[piece].push((cost, k as u16));
    }

    /// The cost of the cheapest path to any of `goals`. Every node that such a
    /// path can go through is known from then on.
    pub fn reach(&mut self, start: Cell, inset: i32, node_cost: i32, goals: &[Goal]) -> i32 {
        self.begin(start, inset);
        self.ahead.fill(-1);
        let mut best = if goals.iter().any(|g| g.cell == start) { 0 } else { i32::MAX };
        let mut piece = 0;
        while piece < self.queue.len() {
            if (piece as i32) << PIECE > best {
                self.queue[piece].clear();
                piece += 1;
                continue;
            }
            while let Some((g, cur)) = self.queue[piece].pop() {
                if g > self.cost[cur as usize] {
                    continue;
                }
                for (by, step) in AROUND {
                    let k = cur as usize + by as usize;
                    let ng = g + step + self.count[k] as i32 * node_cost;
                    if ng >= self.cost[k] {
                        continue;
                    }
                    self.cost[k] = ng;
                    if self.ahead[k] < 0 {
                        let cell = cell_of(k);
                        self.ahead[k] = goals
                            .iter()
                            .map(|g| {
                                path_cost(cell, g.cell)
                                    + node_cost * g.held.min(away(cell, g.cell))
                            })
                            .min()
                            .unwrap_or(0);
                    }
                    if self.ahead[k] == 0 {
                        best = best.min(ng);
                    }
                    let total = ng + self.ahead[k];
                    if total <= best {
                        self.put(total, ng, k);
                    }
                }
            }
            piece += 1;
        }
        best
    }

    /// Goes on with a search that `begin` started until the cheapest path to one
    /// of `goals` is known, and those to all nodes that cost no more. Returns
    /// its cost.
    pub fn flood(&mut self, node_cost: i32, goals: &[Goal]) -> i32 {
        loop {
            let best = goals.iter().map(|g| self.cost_to(g.cell)).min().unwrap_or(i32::MAX);
            if self.piece >= self.queue.len() || (self.piece as i32) << PIECE > best {
                return best;
            }
            while let Some((g, cur)) = self.queue[self.piece].pop() {
                if g > self.cost[cur as usize] {
                    continue;
                }
                for (by, step) in AROUND {
                    let k = cur as usize + by as usize;
                    let ng = g + step + self.count[k] as i32 * node_cost;
                    if ng < self.cost[k] {
                        self.cost[k] = ng;
                        self.put(ng, ng, k);
                    }
                }
            }
            self.piece += 1;
        }
    }

    /// Whether a node nobody holds lies within `reach` of a point.
    pub fn any_free(&self, x: f32, y: f32, reach: f32) -> bool {
        let (top, left) = ((y - reach - Y0) / NODE - 0.5, (x - reach - X0) / NODE - 0.5);
        let span = 2.0 * reach / NODE;
        let rows = (top.ceil() as i32).max(0)..=((top + span).floor() as i32).min(ROWS - 1);
        let (c0, c1) = ((left.ceil() as i32).max(0), ((left + span).floor() as i32).min(COLS - 1));
        for r in rows {
            let dy = to_world((r, 0)).1 - y;
            for c in c0..=c1 {
                let dx = to_world((r, c)).0 - x;
                if self.count[at((r, c))] == 0 && dx * dx + dy * dy <= reach * reach {
                    return true;
                }
            }
        }
        false
    }

    pub fn cost_to(&self, cell: Cell) -> i32 {
        self.cost[at(cell)]
    }

    /// The node before `cur` on the cheapest path from `start` to `goal`, the
    /// one of equal ones that keeps nearest to the straight line.
    fn before(&self, cur: Cell, start: Cell, goal: Cell, node_cost: i32) -> Cell {
        let (lr, lc) = (start.0 - goal.0, start.1 - goal.1);
        let k = at(cur);
        let enter = self.cost[k] - self.count[k] as i32 * node_cost;
        let mut best = (i32::MAX, start);
        for ((dr, dc), (by, step)) in NEIGHBOURS.iter().zip(AROUND) {
            let prev = (cur.0 + dr, cur.1 + dc);
            if self.cost[k + by as usize] != enter - step {
                continue;
            }
            let off = ((prev.0 - goal.0) * lc - (prev.1 - goal.1) * lr).abs();
            if off < best.0 {
                best = (off, prev);
            }
        }
        best.1
    }

    /// Where the cheapest path to `goal` ends once it is cut back (`trim`),
    /// None if it has no second node.
    pub fn end_of_path(&self, start: Cell, goal: Cell, node_cost: i32) -> Option<Cell> {
        if goal == start {
            return None;
        }
        let mut end = goal;
        loop {
            let prev = self.before(end, start, goal, node_cost);
            if prev == start || self.count[at(prev)] == 0 {
                return Some(end);
            }
            end = prev;
        }
    }

    /// The nodes of the cheapest path to `goal` (`sim.nav.Paths.to`), up to
    /// `end`.
    pub fn path_to(
        &self, start: Cell, goal: Cell, end: Cell, node_cost: i32, path: &mut Vec<Cell>,
    ) {
        path.clear();
        let (mut cur, mut on) = (goal, goal == end);
        loop {
            if on {
                path.push(cur);
            }
            if cur == start {
                break;
            }
            cur = self.before(cur, start, goal, node_cost);
            on = on || cur == end;
        }
        path.reverse();
    }

    /// The path of an open grid (`sim.nav.open_path`).
    pub fn whole_open_path_to(&self, start: Cell, goal: Cell, path: &mut Vec<Cell>) {
        path.clear();
        for &(dr, dc) in open_path(goal.0 - start.0, goal.1 - start.1) {
            path.push((start.0 + dr, start.1 + dc));
        }
    }

    /// The same, cut back (`trim`).
    pub fn open_path_to(&self, start: Cell, goal: Cell, path: &mut Vec<Cell>) {
        self.whole_open_path_to(start, goal, path);
        while path.len() > 2 && self.count[at(path[path.len() - 2])] > 0 {
            path.pop();
        }
    }
}

/// `sim.nav.STUCK_AFTER`, `STUCK_SHARE` and `STUCK_LOOK`.
pub const STUCK_AFTER: f32 = 0.5;
const STUCK_SHARE: f32 = 0.1;
const STUCK_LOOK: f32 = 0.2;

/// `sim.nav.PathFollower`.
pub struct Follower {
    waypoints: Vec<(f32, f32)>,
    index: usize,
    pick_next_dist: f32,
    look: f32,
    trail: VecDeque<(f32, f32)>,
    stuck: i32,
}

impl Follower {
    pub fn new(pick_next_dist: f32) -> Self {
        Follower {
            waypoints: Vec::new(),
            index: 0,
            pick_next_dist,
            look: pick_next_dist,
            trail: VecDeque::new(),
            stuck: 0,
        }
    }

    pub fn stop(&mut self) {
        self.waypoints.clear();
        self.index = 0;
        self.look = self.pick_next_dist;
        self.trail.clear();
        self.stuck = 0;
    }

    /// The path ends at the middle of its last node, or at the point `end` in it.
    pub fn set_path(&mut self, cells: &[Cell], x: f32, y: f32, end: Option<(f32, f32)>) {
        self.waypoints.clear();
        self.waypoints.extend(cells.iter().map(|&c| to_world(c)));
        if self.waypoints.len() == 1 {
            self.waypoints.push(self.waypoints[0]);
        }
        if let (Some(last), Some(end)) = (self.waypoints.last_mut(), end) {
            *last = end;
        }
        let w = &self.waypoints;
        let away = |i: usize| (w[i].0 - x).powi(2) + (w[i].1 - y).powi(2);
        let mut i = 0;
        while i + 2 < w.len() && away(i + 1) <= away(i) {
            i += 1;
        }
        if i > 0 && self.off(i - 1, x, y) < self.off(i, x, y) {
            i -= 1;
        }
        self.index = i;
    }

    /// A straight path, whatever is in the way.
    pub fn set_line(&mut self, x: f32, y: f32, end: (f32, f32)) {
        self.waypoints.clear();
        self.waypoints.extend([(x, y), end]);
        self.index = 0;
    }

    fn along(&self, i: usize, x: f32, y: f32) -> f32 {
        let ((ax, ay), (bx, by)) = (self.waypoints[i], self.waypoints[i + 1]);
        let (dx, dy) = (bx - ax, by - ay);
        let sq = dx * dx + dy * dy;
        if sq <= 0.0 {
            0.0
        } else {
            ((x - ax) * dx + (y - ay) * dy) / sq
        }
    }

    fn off(&self, i: usize, x: f32, y: f32) -> f32 {
        let ((ax, ay), (bx, by)) = (self.waypoints[i], self.waypoints[i + 1]);
        let f = self.along(i, x, y).clamp(0.0, 1.0);
        (ax + (bx - ax) * f - x).powi(2) + (ay + (by - ay) * f - y).powi(2)
    }

    pub fn steer(&mut self, x: f32, y: f32, step: f32) -> (f32, f32, f32) {
        let last = self.waypoints.len();
        if last == 0 {
            return (0.0, 0.0, 0.0);
        }
        let last = last - 2;
        let reach = self.look.max(2.0 * step);
        let mut i = self.index;
        while i < last && self.along(i, x, y) > 1.0 {
            i += 1;
        }
        let w = &self.waypoints;
        while i < last
            && (w[i + 1].0 - x).powi(2) + (w[i + 1].1 - y).powi(2) <= reach * reach
        {
            i += 1;
        }
        self.index = i;
        let ((ax, ay), (bx, by)) = (w[i], w[i + 1]);
        let seg = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
        let mut f = 1.0;
        if seg > 1e-5 {
            let (ux, uy) = ((bx - ax) / seg, (by - ay) / seg);
            let dot = (ax - x) * ux + (ay - y) * uy;
            let disc = dot * dot - ((ax - x).powi(2) + (ay - y).powi(2) - reach * reach);
            f = ((-dot + disc.max(0.0).sqrt()) / seg).clamp(0.0, 1.0);
        }
        let (dx, dy) = (ax + (bx - ax) * f - x, ay + (by - ay) * f - y);
        let d = (dx * dx + dy * dy).sqrt();
        let left = if i < last { f32::INFINITY } else { d + seg * (1.0 - f) };
        if d < 1e-6 {
            (0.0, 0.0, left)
        } else {
            (dx / d, dy / d, left)
        }
    }

    pub fn moved(&mut self, x: f32, y: f32, step: f32, ticks: i32) -> bool {
        self.trail.push_back((x, y));
        if (self.trail.len() as i32) < ticks + 2 {
            return false;
        }
        self.trail.pop_front();
        let (ox, oy) = self.trail[0];
        let least = STUCK_SHARE * step * (ticks + 1) as f32;
        if (x - ox).powi(2) + (y - oy).powi(2) >= least * least {
            self.look = self.pick_next_dist;
            self.stuck = 0;
            return false;
        }
        self.look = STUCK_LOOK * self.pick_next_dist;
        self.stuck += 1;
        if self.stuck <= ticks {
            return false;
        }
        self.stuck = 0;
        true
    }
}
