//! ORCA / RVO2 local collision avoidance.
//!
//! A direct port of `sim/orca.py`, which itself follows the reference RVO2
//! implementation: one half-plane per neighbour, then a 2D linear program for
//! the velocity closest to the preferred one.

pub const EPS: f64 = 1e-5;
/// `sim.orca.RECIPROCAL` and `LOCKED`.
pub const RECIPROCAL: f64 = 0.5;
pub const LOCKED: f64 = 1.0;

#[derive(Clone, Copy)]
pub struct Line {
    pub px: f64,
    pub py: f64,
    pub dx: f64,
    pub dy: f64,
}

#[inline]
fn det(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    ax * by - ay * bx
}

#[inline]
fn norm(x: f64, y: f64) -> (f64, f64) {
    let n = (x * x + y * y).sqrt();
    if n < EPS {
        (0.0, 0.0)
    } else {
        (x / n, y / n)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn orca_line(
    pos: (f64, f64),
    vel: (f64, f64),
    radius: f64,
    other_pos: (f64, f64),
    other_vel: (f64, f64),
    other_radius: f64,
    time_horizon: f64,
    dt: f64,
    share: f64,
) -> Line {
    let (rpx, rpy) = (other_pos.0 - pos.0, other_pos.1 - pos.1);
    let (rvx, rvy) = (vel.0 - other_vel.0, vel.1 - other_vel.1);
    let dist_sq = rpx * rpx + rpy * rpy;
    let r = radius + other_radius;
    let r_sq = r * r;

    let (dirx, diry, ux, uy);

    if dist_sq > r_sq {
        let inv_h = 1.0 / time_horizon;
        let (wx, wy) = (rvx - inv_h * rpx, rvy - inv_h * rpy);
        let w_len_sq = wx * wx + wy * wy;
        let dot1 = wx * rpx + wy * rpy;
        if dot1 < 0.0 && dot1 * dot1 > r_sq * w_len_sq {
            // closest point is on the cut-off circle
            let w_len = w_len_sq.sqrt();
            let (nx, ny) = (wx / w_len, wy / w_len);
            dirx = ny;
            diry = -nx;
            let f = r * inv_h - w_len;
            ux = f * nx;
            uy = f * ny;
        } else {
            // closest point is on one of the legs
            let leg = (dist_sq - r_sq).max(0.0).sqrt();
            if det(rpx, rpy, wx, wy) > 0.0 {
                dirx = (rpx * leg - rpy * r) / dist_sq;
                diry = (rpx * r + rpy * leg) / dist_sq;
            } else {
                dirx = -(rpx * leg + rpy * r) / dist_sq;
                diry = -(-rpx * r + rpy * leg) / dist_sq;
            }
            let dot2 = rvx * dirx + rvy * diry;
            ux = dot2 * dirx - rvx;
            uy = dot2 * diry - rvy;
        }
    } else {
        // already overlapping: push apart over one timestep
        let inv_dt = 1.0 / dt;
        let (wx, wy) = (rvx - inv_dt * rpx, rvy - inv_dt * rpy);
        let w_len = (wx * wx + wy * wy).sqrt();
        if w_len < EPS {
            return Line { px: vel.0, py: vel.1, dx: 1.0, dy: 0.0 };
        }
        let (nx, ny) = (wx / w_len, wy / w_len);
        dirx = ny;
        diry = -nx;
        let f = r * inv_dt - w_len;
        ux = f * nx;
        uy = f * ny;
    }

    Line { px: vel.0 + share * ux, py: vel.1 + share * uy, dx: dirx, dy: diry }
}

fn lp1(
    lines: &[Line],
    i: usize,
    radius: f64,
    opt: (f64, f64),
    direction_opt: bool,
) -> Option<(f64, f64)> {
    let ln = lines[i];
    let dot = ln.px * ln.dx + ln.py * ln.dy;
    let disc = dot * dot + radius * radius - (ln.px * ln.px + ln.py * ln.py);
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let mut t_left = -dot - sq;
    let mut t_right = -dot + sq;

    for lj in lines.iter().take(i) {
        let denom = det(ln.dx, ln.dy, lj.dx, lj.dy);
        let numer = det(lj.dx, lj.dy, ln.px - lj.px, ln.py - lj.py);
        if denom.abs() <= EPS {
            if numer < 0.0 {
                return None;
            }
            continue;
        }
        let t = numer / denom;
        if denom >= 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }
        if t_left > t_right {
            return None;
        }
    }

    let t = if direction_opt {
        if opt.0 * ln.dx + opt.1 * ln.dy > 0.0 { t_right } else { t_left }
    } else {
        (ln.dx * (opt.0 - ln.px) + ln.dy * (opt.1 - ln.py)).clamp(t_left, t_right)
    };
    Some((ln.px + t * ln.dx, ln.py + t * ln.dy))
}

fn lp2(
    lines: &[Line],
    radius: f64,
    opt: (f64, f64),
    direction_opt: bool,
) -> ((f64, f64), usize) {
    let mut result = if direction_opt {
        (opt.0 * radius, opt.1 * radius)
    } else if opt.0 * opt.0 + opt.1 * opt.1 > radius * radius {
        let (nx, ny) = norm(opt.0, opt.1);
        (nx * radius, ny * radius)
    } else {
        opt
    };

    for (i, ln) in lines.iter().enumerate() {
        if det(ln.dx, ln.dy, ln.px - result.0, ln.py - result.1) > 0.0 {
            match lp1(lines, i, radius, opt, direction_opt) {
                Some(v) => result = v,
                None => return (result, i),
            }
        }
    }
    (result, lines.len())
}

fn lp3(lines: &[Line], begin: usize, radius: f64, mut result: (f64, f64)) -> (f64, f64) {
    let mut distance = 0.0f64;
    for i in begin..lines.len() {
        let li = lines[i];
        if det(li.dx, li.dy, li.px - result.0, li.py - result.1) <= distance {
            continue;
        }
        let mut proj: Vec<Line> = Vec::with_capacity(i);
        for lj in lines.iter().take(i) {
            let d = det(li.dx, li.dy, lj.dx, lj.dy);
            let (px, py);
            if d.abs() <= EPS {
                if li.dx * lj.dx + li.dy * lj.dy > 0.0 {
                    continue;
                }
                px = 0.5 * (li.px + lj.px);
                py = 0.5 * (li.py + lj.py);
            } else {
                let t = det(lj.dx, lj.dy, li.px - lj.px, li.py - lj.py) / d;
                px = li.px + t * li.dx;
                py = li.py + t * li.dy;
            }
            let (dx, dy) = norm(lj.dx - li.dx, lj.dy - li.dy);
            proj.push(Line { px, py, dx, dy });
        }
        let (new, idx) = lp2(&proj, radius, (-li.dy, li.dx), true);
        if idx >= proj.len() {
            result = new;
        }
        distance = det(li.dx, li.dy, li.px - result.0, li.py - result.1);
    }
    result
}

/// One agent as the others see it. `share` is how much of the correction they
/// take against it.
#[derive(Clone, Copy)]
pub struct Body {
    pub pos: (f64, f64),
    pub vel: (f64, f64),
    pub radius: f64,
    pub share: f64,
    /// Nobody goes round it.
    pub through: bool,
}

/// The neighbours of agent `me`: everybody else in their order, or the
/// `most` nearest ones, nearest first, if there are more.
fn neighbours<'a>(bodies: &'a [Body], me: usize, most: usize) -> Vec<&'a Body> {
    let others =
        bodies.iter().enumerate().filter(|&(j, b)| j != me && !b.through).map(|(_, b)| b);
    if bodies.len() <= most + 1 || others.clone().nth(most).is_none() {
        return others.collect();
    }
    let pos = bodies[me].pos;
    let mut near: Vec<(f64, &Body)> = Vec::with_capacity(most + 1);
    let mut worst = f64::INFINITY;
    for b in others {
        let d = (b.pos.0 - pos.0).powi(2) + (b.pos.1 - pos.1).powi(2);
        if d >= worst {
            continue;
        }
        let mut k = near.len();
        while k > 0 && near[k - 1].0 > d {
            k -= 1;
        }
        near.insert(k, (d, b));
        near.truncate(most);
        if near.len() == most {
            worst = near[most - 1].0;
        }
    }
    near.into_iter().map(|(_, b)| b).collect()
}

/// Collision-free velocity closest to `pref_vel` for agent `me`, against its
/// `max_neighbours` nearest ones.
pub fn new_velocity(
    bodies: &[Body],
    me: usize,
    max_speed: f64,
    pref_vel: (f64, f64),
    time_horizon: f64,
    dt: f64,
    max_neighbours: usize,
) -> (f64, f64) {
    let a = &bodies[me];
    let lines: Vec<Line> = neighbours(bodies, me, max_neighbours)
        .iter()
        .map(|b| {
            orca_line(a.pos, a.vel, a.radius, b.pos, b.vel, b.radius, time_horizon, dt, b.share)
        })
        .collect();

    let (result, idx) = lp2(&lines, max_speed, pref_vel, false);
    if idx < lines.len() {
        lp3(&lines, idx, max_speed, result)
    } else {
        result
    }
}
