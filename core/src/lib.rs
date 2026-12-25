//! Fast battle core, callable over a plain C ABI.
//!
//! A port of the loop in `sim/battle.py`. The Python implementation stays the
//! oracle; this exists only to run the same fight faster. Where the two could
//! differ, this follows Python rather than what would be tidier:
//!
//!   * preferred velocities are computed for every agent BEFORE any of them
//!     move, but the ORCA pass then updates position and velocity in place, so
//!     an agent sees earlier agents already moved and later ones not yet.
//!   * the attack gate reproduces a quirk of NC-DefaultAttack: the inner
//!     Selector tries `StopIfRunning` before the cooldown check, so a unit that
//!     arrives in range while still carrying velocity starts its swing that
//!     tick regardless of cooldown.
//!   * `hit` consumes a random number for evasion in exactly the same places,
//!     including for splash victims, so the RNG streams stay aligned.
//!
//! Ported: movement (A*, follower, ORCA), the damage formula, projectiles, the
//! passive skills, the action system -- a priority-ordered action list per
//! agent with mana and cooldown gates, covering direct, AoE, heal, drain, mana
//! burn, self buffs, area debuffs, summons and spirit link -- control statuses
//! (stun, silence, panic), and the agent-level mutation passives, which hang
//! off the four hooks described in `sim/mutations.py`.
//!
//! The passive hooks consume randomness, so they are placed exactly where the
//! oracle places them: on-attack after mitigation is computed and before the
//! damage lands, on-damaged at the very end of `hit`, on-cast right after the
//! effect resolves, and the death pass after the whole per-agent loop.
//!
//! The per-unit on-death skills are in too, and with them a summon that is a
//! real unit: a template carries its class's own actions and passives, so a
//! summoned SciTower casts SciCast and a transform chain keeps going.
//!
//! Status casts and blinks are in as well, so every enemy class in the roster
//! is inside the envelope.
//!
//! NOT ported: a fight that starts with a status already running, which the ABI
//! has no way to be handed.

mod nav;
mod orca;
mod rng;

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use nav::{
    anywhere, clamp_world, closest_cell, closest_inside, path_cost, to_cell, to_world, Cell, Crowd,
    Follower, Goal, FEAR_CORNERS, NODE_COST, NODE_COST_MOST, NODE_COST_STEP, ROOM_SIZE,
    STUCK_AFTER,
};

pub const STRIDE: usize = 38;
/// One row per action: agent, kind, range, cooldown, mana cost, priority,
/// damage, radius, magical, amount, scope, duration, the four buff terms, the
/// summon template and count, the status a status cast applies, the number of
/// variants its animations have with the lengths of each one's two, and whether
/// they play at their own speed.
pub const ACTION_STRIDE: usize = 22 + 2 * MAX_VARIANTS;
const MAX_VARIANTS: usize = 3;

/// What an attack does when it lands, matching `sim/attacks.py`.
const HIT: i32 = 0;
const FLY: i32 = 1;
const NEAR: i32 = 2;
const SHOVE: i32 = 3;
const BURST: i32 = 4;
const NEAR_REACH: f32 = 16.0;
const SHOVE_RADIUS: f32 = 24.0;
const SHOVE_PUSH: (f32, f32) = (200.0, -150.0);

/// Action kinds, matching `sim/actions.py` and `sim/unit_skills.py`.
const K_ATTACK: i32 = 0;
const K_DIRECT: i32 = 1;
const K_AOE: i32 = 2;
const K_HEAL: i32 = 3;
const K_DRAIN: i32 = 4;
const K_MANABURN: i32 = 5;
const K_BUFF_SELF: i32 = 6;
const K_DEBUFF_AROUND: i32 = 7;
const K_SUMMON: i32 = 8;
const K_SPIRIT_LINK: i32 = 9;
const K_STATUS: i32 = 10;
/// `C_BlinkAwaySkill`: `amount` is when in its first clip the place is settled, 0
/// for its end, and `count` is 1 for a Mushroom's (see `Sim::blink`).
const K_BLINK: i32 = 11;
/// `C_SciCastSkill`: a percentage buff to the caster's side or a debuff to
/// the other on one random stat (see `sim.unit_skills.make_sci_cast`).
const K_SCI_CAST: i32 = 12;
/// Novicator, `C_AbsorbingSummonCSGroup` (mutation 306): the caster's side's
/// units of its class merge into one summon (see `Sim::absorb`).
const K_ABSORB: i32 = 13;
/// `C_FireballSkill` (`Sim::throw_fireball`): a ball for the target, `amount` fast.
const K_FIREBALL: i32 = 14;
/// `C_HealBotSkill`: heals its own target, then the allies around it (see
/// `sim.unit_skills.make_heal_bot`), and leaves the bot empty until K_DRAIN.
const K_HEAL_BOT: i32 = 15;
/// `C_ClusterBombingSkill`: `count` bombs over time (see `Sim::drop_bomb`),
/// the spread in `amount` and the delay between them in `duration`. When a bomb
/// lands is in `armor_pct`, and when its dead owner is a corpse in `armor_flat`.
const K_BARRAGE: i32 = 16;
/// `sim.unit_skills.make_dash`: a charge at the farthest enemy that pushes
/// whoever it meets.
const K_DASH: i32 = 17;
/// The Thrower's bomb: its area counts the bodies another way than `K_AOE`'s.
const K_BOMB: i32 = 18;
/// The Tank class skill: `K_BUFF_SELF` and a taunt for the first of a group of
/// Tanks (see `Sim::group_tanks`). TankWithBlock and the Tentacle's skill of
/// mutation 273 are a `K_BUFF_SELF` with a range, taunt as well and need no group.
const K_TANK: i32 = 19;
/// A class skill whose units cast in groups that share one summon (see
/// `Sim::group_circles`). `count` is 0 for the Cultists, 1 for the Scientists, both
/// in threes round a circle, and for the others the units of a group, which cast
/// where they stand. `amount` is the time a Cultist takes to come round, and tells
/// the skills of the others apart.
const K_CIRCLE: i32 = 20;
/// The Plant's Devour (`Sim::swallow`): `damage` is the share of its prey's
/// maximum health a bite takes, `radius` the flat part and `amount` the last
/// clip.
const K_DEVOUR: i32 = 21;
/// `C_LeechSummonSkill` (`Sim::shoot_leeches`): `count` leeches, each biting for
/// `damage` in `amount` parts over `duration`.
const K_LEECH_SUMMON: i32 = 22;
/// `C_CollectLeechesSkill`: the unit walks to a Leech of its side and eats it for
/// `amount` health.
const K_COLLECT: i32 = 23;
/// `sim.unit_skills.make_swoop`: a flight at a random enemy, out of everybody's
/// reach, at `amount` times the unit's speed.
const K_SWOOP: i32 = 24;
/// `C_PanicSkill` (`sim.unit_skills.make_panic`): the caster runs for `duration`
/// with `amount` percent more speed. One with a range, how near an enemy has to
/// be, taunts those within `radius`. `count` is its `mechanic`.
const K_PANIC: i32 = 25;
/// `sim.unit_skills.make_toss`: the unit picks up another, of its own side with
/// `count`, and throws it: `scope` is where (`TOSS_*`), `duration` when it is
/// caught, and the two armour fields are the hand.
const K_TOSS: i32 = 26;
/// MedicRetreat's way to a Medic (`Agent::retreat`), above every other action.
const K_RETREAT: i32 = 27;
/// `sim.unit_skills.make_shield`: a shield that takes `amount` damage.
const K_SHIELD: i32 = 28;
/// `C_DodgeSkill`: a blow sets it off and does nothing, and the unit jumps back
/// (`Sim::jump_back`).
const K_DODGE: i32 = 29;
/// `C_SpiderSummonSkill` (`Sim::throw_egg`): an egg for the farthest enemy, whose
/// spider takes `duration` to appear.
const K_EGG: i32 = 30;
/// The Shooters' ShooterBombing (`sim.actions.effect_shower`): one bombing for a
/// side, in the columns of `K_BARRAGE`.
const K_SHOWER: i32 = 31;
/// The Medic's heal under PlagueAntiHeal (`sim.actions.effect_plague`): `amount` is
/// the damage.
const K_PLAGUE: i32 = 32;
/// `C_ContinuousAttackSkill` (`sim.unit_skills.make_juggernaut`): a blow every
/// `amount` seconds for `duration`, while the unit goes after its target.
const K_JUGGERNAUT: i32 = 33;
/// `sim.actions.SHOWER_LONGER`, `SHOWER_LOOK` and `sim.battle.BOMB_TIE`.
const SHOWER_LONGER: f64 = 0.5;
const SHOWER_LOOK: f32 = 0.15;
const BOMB_TIE: f64 = 1e-4;
/// `TossLocation`.
const TOSS_ENEMY: i32 = 0;
const TOSS_RANDOM: i32 = 1;
const TOSS_PORTAL: i32 = 2;
/// `sim.battle.FEAR_LOOK`.
const FEAR_LOOK: f32 = 0.5;
/// `sim.bt_leaves.BITE_EVERY`.
const BITE_EVERY: f32 = 1.0;
/// `sim.bt_leaves.LEECH_NEED`, and `sim.battle`'s LEECH_KEY, LEECH_SEARCH and
/// LEECH_FLIGHT.
const LEECH_NEED: f32 = 0.5;
const LEECH_KEY: i32 = -2;
const LEECH_SEARCH: f32 = 5.0;
const LEECH_FLIGHT: f32 = 0.4;
/// `sim.battle`'s EGG_SPEED, EGG_WAVE, EGG_SPREAD and LANDING_PUSH.
const EGG_SPEED: f32 = 300.0;
const EGG_WAVE: f32 = 0.12;
const EGG_SPREAD: f32 = 8.0;
const LANDING_PUSH: (f32, f32) = (70.0, -150.0);

// `sim.actions`, CIRCLE to PLACE_LATE_LEAST, and `sim.battle.NEARER`.
const CIRCLE: usize = 3;
const CIRCLE_RADIUS: f32 = 24.0;
const CIRCLE_LEAST: f32 = 12.0;
const CIRCLE_APART: f32 = 48.0;
const PLACE_APART: f32 = 12.0;
const PLACE_REACHED: f32 = 3.0;
const PLACE_KEPT: f32 = 7.0;
const PLACE_THROUGH: f32 = 12.0;
const PLACE_LATE: f32 = 2.5;
const PLACE_LATE_LEAST: f32 = 1.0;
const NEARER: f32 = 1e-2;

// `sim.actions`, TANK_RANGE, TAUNT_EXTRA, TANK_GROUP and TANK_SPACING.
const TANK_RANGE: f32 = 70.0;
const TAUNT_EXTRA: f32 = 20.0;
/// The range with Mass Taunt, which `count` marks on a `K_TANK` row, with the
/// seconds each use adds to the cooldown in `amount` (`sim.actions`).
const MASS_TAUNT_RANGE: f32 = 1000.0;
const TANK_GROUP: usize = 3;
const TANK_SPACING: f32 = 32.0;

/// Heal scope: the class skill heals the whole team (0), a unit its own body (1)
/// or a radius (2).
const SCOPE_TEAM: i32 = 0;
const SCOPE_RADIUS: i32 = 2;

/// One row per agent-level passive: which agent, which mechanic, its gate and
/// its numbers. Laid out by `fast.pack_passives`.
pub const PASSIVE_STRIDE: usize = 22;

/// Passive kinds, matching the dispatch in `sim/mutations.py`.
const P_BUFF_ATTACK: i32 = 0;
const P_FEARSOME: i32 = 1;
const P_PASSIVE_STUN: i32 = 2;
const P_MANA_BREAK: i32 = 3;
const P_CRAGGY: i32 = 4;
const P_UNTOUCHABLE: i32 = 5;
const P_BUFF_ON_CAST: i32 = 6;
const P_MULTICAST: i32 = 7;
const P_BUFF_ON_DEATH: i32 = 8;
const P_STICKY_BLOOD: i32 = 9;
const P_RESURRECT: i32 = 10;
const P_COMPENSATION: i32 = 11;
const P_MODIFY_DAMAGE: i32 = 12;
const P_CS_LINK: i32 = 13;
/// The per-unit on-death skills, which are `Skills.json` CSClasses rather than
/// mutation Names but hang off the same death pass.
const P_DEATH_DAMAGE: i32 = 14;
const P_DEATH_SUMMON: i32 = 15;
/// Evasion and vampirism arrive as one row per source: the game runs one
/// controller per skill, so two sources are two rolls and two heals.
const P_EVASION: i32 = 16;
const P_VAMPIRISM: i32 = 17;
const P_EXPLODE: i32 = 18;
const P_KNOCKBACK: i32 = 19;
/// `C_RevengeSkill`: on death, damage to the allies around, once each.
const P_REVENGE: i32 = 20;
/// `C_SustainSkill`: a knockback-addon push lasts `1 / slowMult` as long.
const P_SUSTAIN: i32 = 21;
/// `C_AoeBurnSkill`: on each hit, a burn around the target, for mana.
const P_AOE_BURN: i32 = 22;
/// `C_StatBonusStatus.Qualify` over a buff's stats: Positive for a value above
/// 0, Negative below, each stat adding its bit (`Battle.add_stat_buff`).
fn quality(stats: &[(i32, f32, bool)]) -> i32 {
    let mut q = 0;
    for &(_, amount, _) in stats {
        if amount > 0.0 {
            q |= Q_POSITIVE;
        } else if amount < 0.0 {
            q |= Q_NEGATIVE;
        }
    }
    q
}

/// `C_StatusEvasionSkill`: a chance to turn away a status of the types in a
/// mask, as it lands (`Battle.resists`).
const P_STATUS_EVASION: i32 = 23;
/// The team's Summon-kind StatBonus, carried by a unit for what it summons
/// (`battle.summon_bonus`): the stat code and the percent.
const P_SUMMON_BONUS: i32 = 24;
/// `C_PassiveBurnSkill`: on each hit, a burn on the target (`Sim::burn`).
const P_PASSIVE_BURN: i32 = 25;
/// What a Tank's mutations add to its taunt (`Sim::fire_on_taunt`): a stat of
/// the taunted units, and mana their attacks cost.
const P_TAUNT_STAT: i32 = 26;
const P_TAUNT_MANA: i32 = 27;
/// `sim.battle.Punch`: the cooldown in the duration, mult and mana in the amounts.
const P_SUPER_PUNCH: i32 = 28;
/// `sim.battle.Rebound`, for the shots of the attack and for the Mage's lightning:
/// the count and the share in the amounts, the ray's length in the duration.
const P_REBOUND: i32 = 29;
const P_CHAIN: i32 = 30;
/// Purification: the cooldown in `duration`, the mana in `amount2`.
const P_CLEANSE: i32 = 31;
/// Revival: the same two, the health in `amount` (a percentage with `flag`), and in
/// `radius` how long the unit's death takes.
const P_REVIVAL: i32 = 32;
/// A unit summoned before the fight (`mutations.before_fight_summons`): the seconds
/// until it is there in `duration`, `flag` for a temporary one.
const P_ARRIVES: i32 = 33;
/// A push the unit starts the fight with: the direction in `chance` and `radius`,
/// the speed and the acceleration in the amounts.
const P_PUSHED: i32 = 34;
/// RandomDamage: what each cast deals to an enemy of its choice, in `amount`.
const P_RANDOM_DAMAGE: i32 = 35;
/// MedicRetreat: the two health percentages in the amounts, and its `chance`.
const P_RETREAT: i32 = 36;
/// CasualitiesEating, a row for each unit of the squad: what has to be lost in `amount`
/// (percent with `flag`), how many the food is enough for in `amount2`, and in `radius`
/// how long the unit's death takes.
const P_MEAL: i32 = 37;
/// What hunger does to the unit: the factors on damage, armour and attack speed in the
/// amounts and the duration.
const P_HUNGER: i32 = 38;
/// MineSweeper: the blast's radius, and its damage in `amount`.
const P_MINE: i32 = 39;
/// FearTentacle, on the template of the Tentacle: seconds in `duration`.
const P_FRIGHTENS: i32 = 40;
/// CSLinkDamage, on a Monk: damage in `amount`, and `radius`.
const P_CS_LINK_DAMAGE: i32 = 41;
/// An Impostor (`mutations.send_impostor`): how long its disguise lasts in `duration`,
/// and its bonus in the stats.
const P_DISGUISE: i32 = 42;
/// SeparateSpiritLinker, on a Tank: `Agent.takes_for_link` in `amount`.
const P_TAKES_FOR_LINK: i32 = 43;
/// The Medic's CSHealMana (`amount`, a percentage with `flag`), CSHealPurify and Overheal.
const P_HEAL_MANA: i32 = 44;
const P_HEAL_PURGES: i32 = 45;
const P_OVERHEALS: i32 = 46;
/// PassiveBlock: the cooldown in `duration`, the mana in `amount2`, the types in
/// `damage_mask`.
const P_WARD: i32 = 47;
/// DeferredDamage: the seconds between two beats in `duration`, how many in `amount`.
const P_DEFERRED: i32 = 48;
const P_BLINDS: i32 = 49;
/// BlindDefense, on the Tank that taunts (`mutations.brace_stats`).
const P_BRACE: i32 = 50;
/// LightningChance (`Agent.storm`): `chance`, and the damage in `amount`.
const P_STORM: i32 = 51;
/// The `source` of that bonus (`sim.battle.DISGUISE_KEY`).
const DISGUISE_KEY: i32 = -2;
const SB_HEALTH: i32 = 1;
const SB_DAMAGE: i32 = 2;
const SB_ATTACK_SPEED: i32 = 3;

/// `StatusType`, the flags `C_Status.Qualify` returns.
const Q_POSITIVE: i32 = 1;
const Q_NEGATIVE: i32 = 2;
const Q_MECHANICS: i32 = 4;

/// `StatusStackBehaviour`, as `stack_behaviour` reads it (a passive row's
/// `amount2` for the buff kinds).
const STACK_NONE: i32 = 0;
const STACK_PROLONG: i32 = 1;
const STACK_CREATE_NEW: i32 = 2;

/// `Battle.source_key`: the unit, which passive list (0 for its casts), the place.
fn source_key(i: usize, hook: usize, k: usize) -> i32 {
    (i * 128 + hook * 16 + k) as i32
}

/// `sim.battle.MUTATION_KEYS` and `MUTATION_SIDE`.
const MUTATION_KEYS: i32 = 1 << 20;
const MUTATION_SIDE: i32 = 4096;

/// `DamageType`, the flags enum from the game. Only the bits the gates read.
const DT_PHYSICAL: i32 = 1;
const DT_MAGICAL: i32 = 2;
const DT_HEAL: i32 = 8;
const DT_REFLECTED: i32 = 16;
const DT_SECONDARY: i32 = 64;
const DT_CANT_BE_EVADED: i32 = 128;
const DT_EXCEED: i32 = 256;
const DT_HEAL_CLASS_SKILL: i32 = 512;

/// `sim.battle.REBOUND_TIME`.
const REBOUND_TIME: f32 = 0.75;

/// The two literals `C_EvasionSkill.OnTryToEvade` passes to `M_Knockback.Get`.
const JUMP_BACK_SPEED: f32 = 150.0;
const JUMP_BACK_ACCEL: f32 = -280.0;

/// `C_Action.SearchUnitTargets`: seconds between a walking unit's searches, and
/// the random part on top.
const SEARCH_EVERY: f32 = 0.4;
const SEARCH_SPREAD: f32 = 0.2;

/// `sim.battle.SEARCH_AGAIN`: ticks before a unit that found no path asks again.
const SEARCH_AGAIN: i32 = 2;
/// `sim.battle.HURT_BELOW`: the share of its maximum below which a unit is hurt.
const HURT_BELOW: f32 = 1.0 - 1e-5;
/// With more enemies than this to choose from, a search without a heuristic is
/// the faster one.
const FEW: usize = 2;
/// A little more than a step between two nodes is long.
const A_STEP: f32 = 8.5;

/// `sim.actions.MANA_TIE`: mana this close to a cost pays it.
const MANA_TIE: f32 = 1e-3;
/// `sim.battle.HP_TIE`: health below this is none.
const HP_TIE: f32 = 1e-3;
/// `sim.bt_leaves.TIMER_END`: a timer with this much left has run out.
const TIMER_END: f32 = 1e-3;

/// `sim.bt_leaves.run_down`: a timer after `dt` more seconds, 0 once it has run out.
#[inline]
fn run_down(left: f32, dt: f32) -> f32 {
    let left = left - dt;
    if left > TIMER_END {
        left
    } else {
        0.0
    }
}

/// Which stat a buff triple names. Matches `BUFF_STATS` in `sim/battle.py`.
const ST_ARMOR: i32 = 0;
const ST_SPEED: i32 = 1;
const ST_ATTACK_SPEED: i32 = 2;
const ST_DAMAGE: i32 = 3;
const ST_RESISTANCE: i32 = 4;
const ST_HEALTH: i32 = 5;
const ST_MAGIC_DAMAGE: i32 = 6;

/// Control statuses, as indices into `Agent::statuses`.
const S_STUN: usize = 0;
const S_SILENCE: usize = 1;
const S_PANIC: usize = 2;
/// `C_AntiHealStatus`: heals on the unit become damage (`Sim::receive_heal`).
const S_ANTI_HEAL: usize = 3;
/// `HealBotEmpty`: the bot cannot heal until its drain.
const S_EMPTY: usize = 4;
/// A blow from close by is its attack (`Sim::blind`). Neutral.
const S_BLIND: usize = 5;
const N_STATUS: usize = 6;
/// Those of them that are Negative (`sim.battle.NEGATIVE_STATUSES`).
const NEGATIVE_STATUSES: [usize; 4] = [S_STUN, S_SILENCE, S_PANIC, S_ANTI_HEAL];
/// Outlasts any fight, `FOREVER` in `sim.unit_skills`.
const FOREVER: f32 = 1e9;

/// How many (stat, amount, percentage) triples one status may carry. The
/// widest shipped row is BuffAttack's two; `refresh_standing` can aggregate,
/// and anything past this is dropped rather than reallocating per tick.
const MAX_BUFF_STATS: usize = 4;

/// One agent-level passive, unpacked from its row.
#[derive(Clone)]
struct Passive {
    kind: i32,
    damage_mask: i32,
    chance: f32,
    duration: f32,
    radius: f32,
    cast_source: bool,
    status: i32,
    amount: f32,
    amount2: f32,
    flag: bool,
    target_class: i32,
    /// The mutation's place among its side's, 0 for a skill of the unit's own.
    place: i32,
    stats: [(i32, f32, bool); MAX_BUFF_STATS],
    nstats: usize,
}

#[derive(Clone)]
struct ActionState {
    kind: i32,
    range: f32,
    cooldown: f32,
    mana_cost: f32,
    damage: f32,
    radius: f32,
    magical: bool,
    amount: f32,
    scope: i32,
    duration: f32,
    armor_pct: f32,
    armor_flat: f32,
    speed_flat: f32,
    as_pct: f32,
    template: i32,
    count: i32,
    /// For K_STATUS: which status to apply, as an index into `Agent::statuses`.
    status: i32,
    /// The lengths of its two animations for each of their variants, none
    /// where they are the assumed ones (`sim.attacks`), and the one playing.
    clips: [(f32, f32); MAX_VARIANTS],
    variants: usize,
    variant: usize,
    /// A unit's own skill plays its animations at their own speed, however
    /// short its cooldown (`Action.own_pace`).
    own_pace: bool,
    /// It reaches as far as its unit's attack does (`Action.unit_range`).
    unit_range: bool,
    cooldown_left: f32,
    /// Of the attack: the seconds since its last swing began, up to the wait, and
    /// the rate `cooldown_left` was worked out with (`Battle.cool_attack`).
    since: f32,
    rate: f32,
    anim: f32,
    phase: Phase,
    /// A skill's own target, or -1. The default attack's is `Agent::target`,
    /// the unit it also walks to.
    aim: i32,
    /// For the default attack and the Medic's heal, which walk: the tick
    /// FollowPath last ran, the tick of its next search, and the tick of the
    /// last search that found no way.
    followed_at: i32,
    search_at: i32,
    lost_at: i32,
    /// `Action.look_at`.
    look_at: i32,
    /// A charge under way: its speed, the units it has pushed, and whether it
    /// has reached its target (`sim.unit_skills.Charge`).
    charge_speed: f32,
    knocked: Vec<usize>,
    reached: bool,
    /// A Swoop's: the clip that is on, the tick of its strike (0 when none is
    /// due) and the speed of its landing (`sim.unit_skills.Swoop`).
    clip: Clip,
    strikes_at: i32,
    landing: Option<f32>,
    /// The tick a Juggernaut's cast ends on. That of its next blow is in `strikes_at`.
    over_at: i32,
    /// That a blink or a Dodge is due (`Action.struck`). A blink's: the tick of its
    /// clip's event (0 when none is due) and where it goes (`sim.unit_skills.Blink`).
    struck: bool,
    picks_at: i32,
    place: Option<(f32, f32)>,
}

/// The three clips of a Swoop: going up, in the air and coming down.
#[derive(Clone, Copy, PartialEq)]
enum Clip {
    In,
    Loop,
    Out,
}

impl ActionState {
    /// The Medic's class skill, whose targets are its own side.
    fn heals(&self) -> bool {
        self.kind == K_HEAL && self.scope == SCOPE_TEAM
    }

    /// `Action.medic`: the Medic's class skill, the one of PlagueAntiHeal too.
    fn medic(&self) -> bool {
        self.heals() || self.kind == K_PLAGUE
    }

    /// `CastCommitPoint`: the default attack, a charge and a Juggernaut pay as their
    /// first animation starts, the other skills as it ends, and a group as the first
    /// of it starts (`Action.pays_at_start`).
    #[inline]
    fn pays_at_start(&self) -> bool {
        self.kind == K_ATTACK
            || self.kind == K_DASH
            || self.kind == K_SWOOP
            || self.kind == K_CIRCLE
            || self.kind == K_JUGGERNAUT
    }

    /// `sim.battle.attack_wait`.
    #[inline]
    fn attack_wait(&self) -> f32 {
        if self.cooldown >= FOREVER {
            return self.cooldown_left;
        }
        let left = self.cooldown - self.since * self.rate;
        if left > TIMER_END { left } else { 0.0 }
    }

    /// `sim.battle.attack_ready`.
    fn attack_ready(&mut self, rate: f32) {
        self.rate = rate;
        self.since = if rate > 0.0 { self.cooldown / rate } else { FOREVER };
        self.cooldown_left = 0.0;
    }

    /// `Battle.cool_attack`.
    #[inline]
    fn cool_attack(&mut self, rate: f32, dt: f32) {
        if rate != self.rate {
            self.rate = rate;
            self.cooldown_left = self.attack_wait();
        }
        if self.cooldown_left > 0.0 {
            self.since += dt;
            self.cooldown_left = run_down(self.cooldown_left, dt * rate);
        }
    }

    /// `Action.mass_taunt`.
    #[inline]
    fn mass_taunt(&self) -> bool {
        self.kind == K_TANK && self.count > 0
    }

    /// How near an enemy has to be for a Tank's class skill.
    #[inline]
    fn tank_range(&self) -> f32 {
        if self.mass_taunt() { MASS_TAUNT_RANGE } else { TANK_RANGE }
    }

    /// Mana a running cast holds but has not spent.
    #[inline]
    fn reserved(&self) -> f32 {
        if self.phase == Phase::AttackAnim && !self.pays_at_start() {
            self.mana_cost
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Gate,
    /// On the way to a place in a circle, and waiting there for the others.
    Walk,
    Wait,
    AttackAnim,
    RecoveryAnim,
    /// Casting for as long as the summon asks for, and a Cultist's clip after.
    Channel,
    CastEnd,
    /// A Plant's second clip, with the unit in its mouth, and between bites.
    Grab,
    Hold,
}

impl Phase {
    /// Whether it holds the unit's "AttackGuard".
    #[inline]
    fn guarded(self) -> bool {
        matches!(self, Phase::AttackAnim | Phase::RecoveryAnim | Phase::Channel)
            || self.holds_prey()
    }

    /// `Action.holding`.
    #[inline]
    fn holds_prey(self) -> bool {
        matches!(self, Phase::Grab | Phase::Hold)
    }
}

/// `sim.battle.Punch`: SuperPunch (212).
#[derive(Clone, Copy)]
struct Punch {
    cooldown: f32,
    mana_cost: f32,
    mult: f32,
    cooldown_left: f32,
    loaded: bool,
}

/// `sim.battle.Cleanse`: Purification (241).
#[derive(Clone, Copy)]
struct Cleanse {
    cooldown: f32,
    mana_cost: f32,
    cooldown_left: f32,
}

/// `sim.battle.Ward`: PassiveBlock (340).
#[derive(Clone, Copy)]
struct Ward {
    cooldown: f32,
    mana_cost: f32,
    mask: i32,
    cooldown_left: f32,
}

/// `sim.battle.Deferred`: DeferredDamage (247).
#[derive(Clone, Copy)]
struct Deferred {
    period: f32,
    parts: i32,
    damage: f32,
    left: i32,
    due: i32,
}

/// `sim.battle.Revival`: Revival (246).
#[derive(Clone, Copy)]
struct Revival {
    cooldown: f32,
    mana_cost: f32,
    value: f32,
    percentage: bool,
    death_time: f32,
    cooldown_left: f32,
    kept: f32,
    corpse_at: i32,
    back_at: i32,
}

/// `sim.battle.Retreat`: MedicRetreat (258).
#[derive(Clone, Copy)]
struct Retreat {
    below: f32,
    until: f32,
    chance: f32,
    on: bool,
    seen: Option<(f32, f32)>,
    /// The Medic it goes to, or -1.
    aim: i32,
}

/// `sim.battle.REVIVE_TIME` and `REVIVE_PUSH`.
const REVIVE_TIME: f32 = 1.8;
const REVIVE_PUSH: (f32, f32) = (29.99, -60.0);

/// What a unit has cast: an action, or one of its skills without a tree.
#[derive(Clone, Copy, PartialEq)]
enum Cast {
    Action(usize),
    Punch,
    Cleanse,
    Ward,
    Revival,
}

/// `sim.battle.Rebound`: how a unit's shots bounce.
#[derive(Clone, Copy)]
struct Rebound {
    count: i32,
    share: f32,
    ray: f32,
}

/// The attack of a blinded unit: its range and its animations. While the unit is
/// blind the animations are those of its own attack (`Sim::new_attack`).
#[derive(Clone, Copy)]
struct Blow {
    range: f32,
    clips: [(f32, f32); MAX_VARIANTS],
    variants: usize,
}

/// `sim.battle.Fear`: how far a frightened unit is with its run.
#[derive(Clone, Copy, Default)]
struct Fear {
    place: (f32, f32),
    look_at: i32,
    search_at: i32,
    cowers: bool,
}

struct Agent {
    team: i32,
    hp: f32,
    max_health: f32,
    damage: f32,
    range: f32,
    base_armor: f32,
    resistance: f32,
    base_speed: f32,
    /// `UnitSpec.mults`: the percentages already in each stat, multiplied.
    damage_kept: f32,
    armor_kept: f32,
    health_kept: f32,
    speed_kept: f32,
    /// `UnitSpec.radius` steers, `UnitSpec.body` counts for reach.
    radius: f32,
    body: f32,
    inset: i32,
    attack_kind: i32,
    projectile_speed: f32,
    projectile_end_speed: f32,
    projectile_ease: f32,
    splash_percent: f32,
    splash_radius: f32,
    crit_chance: f32,
    crit_mult: f32,
    evasions: Vec<(f32, f32, bool)>, // (chance, health threshold, jump back)
    status_evasions: Vec<(f32, i32)>, // (chance, StatusType mask)
    summon_bonus: Vec<(i32, f32)>,     // (stat code, percent) for its summons
    vampirisms: Vec<(f32, bool, i32)>, // (value, percentage, damage mask)
    fury_per_stack: f32,
    fury_stacks: i32,
    reflect_pct: f32,
    regen_stat: i32, // 0 none, 1 mana, 2 health
    regen_period: f32,
    regen_value: f32,
    /// The tick it next gives some (`regen_from`).
    regen_due: i32,
    // (chance, radius, speed, acceleration, damage mask), one per source
    knockbacks: Vec<(f32, f32, f32, f32, i32)>,
    // (damage, radius, chance, damage mask), one per source
    explodes: Vec<(f32, f32, f32, i32)>,
    /// AoeBurn, one per source: (total damage, radius, mana per burst,
    /// duration, ticks).
    aoe_burns: Vec<(f32, f32, f32, f32, i32)>,
    /// PassiveBurn, one per source: (damage mask, total, duration, ticks).
    passive_burns: Vec<(i32, f32, f32, i32)>,
    /// Burns running on this unit.
    dots: Vec<Dot>,
    proj_splash_percent: f32,
    proj_splash_radius: f32,
    attack_speed_pct: f32,
    mana: f32,
    max_mana: f32,
    actions: Vec<ActionState>,
    buffs: Vec<Buff>,
    link: Option<usize>,
    link_left: f32,
    link_group: Option<usize>,
    link_busy: bool,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    /// A push: its direction, the speed left and the (negative) acceleration.
    kb: Option<(f32, f32, f32, f32)>,
    /// A summoned unit still appearing (`UnitTrait.Spawning`), and the time
    /// its clip has left: it can be hit and affected, and does nothing.
    spawning: bool,
    spawn_left: f32,
    /// A tower whose Scientists are not all at it: it stops appearing.
    held: bool,
    /// Its circle, an index into `Sim::circles` or -1, and the tick from which
    /// it is late for its place there.
    circle: i32,
    late_at: i32,
    /// It and the others walk through each other: while it walks, or always.
    through: bool,
    intangible: bool,
    /// `UnitTrait.Temporary`: its side does not go on for it alone.
    temporary: bool,
    /// A Leech: a body in the way that does nothing and that nothing reaches.
    inert: bool,
    /// In the air, and Invulnerable until it is down (`Agent.aloft`).
    aloft: bool,
    /// An Impostor nobody has seen through yet (`Agent.disguised`).
    disguised: bool,
    /// Too much for a Plant (`UnitSpec.big`), in a Plant's mouth, and for the
    /// Plant the unit in it, or -1.
    big: bool,
    swallowed: bool,
    prey: i32,
    /// Something a Toss can pick up (`UnitSpec.throwable`), and what it plays
    /// when it is thrown (`sim.attacks.flight_clips`).
    throwable: bool,
    flight: (f32, f32, f32),
    /// The throw it is making and the one it is the unit of, places in
    /// `Sim::tosses` or -1, and whether that one has left the hand (`Agent.flung`).
    toss: i32,
    thrown: i32,
    flung: bool,
    target: i32,
    follower: Follower,
    intent_follow: bool,
    /// `M_Unit.isRunning`: set by FollowPath, cleared by `stop_walking`.
    running: bool,
    /// Moved by a charge on this tick (`dash`), so it takes no other step.
    charging: bool,
    /// What a node held by a standing unit costs it, and half the side of the
    /// square it holds when it stands (`sim.assumptions.HOLD`).
    node_cost: i32,
    hold: f32,
    /// What `find_path` saw when it last found no path.
    no_way: u64,
    // -- agent-level passives ------------------------------------------
    class_id: i32,
    /// Seconds left on stun / silence / panic, indexed by S_*.
    statuses: [f32; N_STATUS],
    /// Where a frightened unit runs to (`Sim::flee`).
    fear: Option<Fear>,
    /// The units that taunted this one and the seconds left for each
    /// (`Sim::taunt`).
    taunts: Vec<(usize, f32)>,
    /// The Tanks that cast together share a number (`Sim::group_tanks`).
    tank_group: i32,
    /// What its taunt does besides (`Agent.on_taunt`), and the mana each of its
    /// own attacks costs while one of those runs: (source, amount, seconds left).
    on_taunt: Vec<Passive>,
    attack_tolls: Vec<(i32, f32, f32)>,
    on_attack: Vec<Passive>,
    on_damaged: Vec<Passive>,
    on_cast: Vec<Passive>,
    on_death: Vec<Passive>,
    standing: Vec<Passive>,
    cs_link: Vec<Passive>,
    /// CSLinkDamage, as (damage, radius).
    cs_link_damage: Vec<(f32, f32)>,
    /// SeparateSpiritLinker: the part of what a link shares that goes to these units.
    takes_for_link: Option<f32>,
    /// The Medic's CSHealMana, as (value, percentage), CSHealPurify and Overheal.
    heal_mana: Vec<(f32, bool)>,
    heal_purges: bool,
    overheals: bool,
    max_loss: f32,
    /// ModifyDamage: (damage-type mask, amount, percentage).
    damage_bonus: Vec<(i32, f32, bool)>,
    /// ResurrectionChance: (chance%, health value, percentage).
    resurrect: Option<(f32, f32, bool)>,
    /// `Agent.mine` and `Agent.fears`: radius, damage and whose it is; seconds.
    mine: Option<(f32, f32, usize)>,
    fears: Vec<f32>,
    resurrected: bool,
    /// Holds a Revenge bonus already, which does not stack.
    revenged: bool,
    /// Sustain's `slowMult`, 1.0 without it.
    sustain: f32,
    death_handled: bool,
    /// The fight's escalation (`Sim::escalate`): BattleFury's damage
    /// multiplier, and the tick each over-time status fires next (0: not held).
    fury_mult: f32,
    punch: Option<Punch>,
    cleanse: Option<Cleanse>,
    ward: Option<Ward>,
    revival: Option<Revival>,
    retreat: Option<Retreat>,
    deferred: Option<Deferred>,
    /// Those of the first four above that the unit has, in the order they came.
    treeless: Vec<Cast>,
    /// RubberProjectile and ChainLightning (`Agent.rebounds`, `Agent.chain`).
    rebounds: Option<Rebound>,
    chain: Option<Rebound>,
    /// BlindingLightning: for how long this unit's lightning blinds (`Agent.blinds`),
    /// and what a blind leaves of its own attack.
    blinds: f32,
    blow: Blow,
    /// LightningChance: `Agent.storm`.
    storm: Option<(f32, f32)>,
    fury_due: i32,
    dying_due: i32,
    /// CasualitiesEating's row, and the factors hunger put on the damage, the armour
    /// and the attack speed (`Agent.hunger`).
    meal: Option<Passive>,
    hunger: (f32, f32, f32),
    /// TankWithBlock's Block status: hits left to void, and their type mask.
    block_left: i32,
    block_mask: i32,
    /// How many damages that status and a PassiveBlock have made nothing of.
    voided: i32,
    /// Shield: the damage it still takes in the unit's place.
    shield: Option<f32>,
    /// The one an Overheal leaves, and whether it was there before the other.
    overheal: Option<f32>,
    overheal_first: bool,
    /// Novicator (`Sim::absorb`): merged into a MegaNovice, out of the fight
    /// with its health stashed (so every `hp > 0` test already passes it over)
    /// until the MegaNovice splits back or dies.
    absorbed: bool,
    stash_hp: f32,
    /// A MegaNovice's absorbed units.
    absorbing: Vec<usize>,
}

/// A timed `M_StatBonusStatus`: a duration and up to `MAX_BUFF_STATS`
/// (stat, amount, percentage) triples, the shape the game's status carries.
#[derive(Clone, Copy)]
struct Buff {
    remaining: f32,
    stats: [(i32, f32, bool); MAX_BUFF_STATS],
    nstats: usize,
    /// Compensation's buff is recomputed every tick and replaced, not stacked.
    standing: bool,
    /// The status's `reference` for the stack rule (`Battle.source_key`), or -1.
    source: i32,
}

impl Buff {
    fn from_stats(remaining: f32, stats: &[(i32, f32, bool)]) -> Buff {
        let mut out = Buff {
            remaining,
            stats: [(-1, 0.0, false); MAX_BUFF_STATS],
            nstats: 0,
            standing: false,
            source: -1,
        };
        for &st in stats.iter().take(MAX_BUFF_STATS) {
            out.stats[out.nstats] = st;
            out.nstats += 1;
        }
        out
    }
}

/// `sim.battle.Meal`.
struct Meal {
    lost: f32,
    percentage: bool,
    stats: Vec<(i32, f32, bool)>,
    feeds: f32,
    original: i32,
    due: Vec<i32>,
    fed: i32,
}

/// The squad's CasualitiesEating, as the fight starts.
fn meal_of(agents: &[Agent]) -> Option<Meal> {
    let p = agents.iter().find_map(|a| a.meal.as_ref())?;
    Some(Meal {
        lost: p.amount,
        percentage: p.flag,
        stats: p.stats[..p.nstats].to_vec(),
        feeds: p.amount2,
        original: agents.iter().filter(|a| a.eats()).count() as i32,
        due: Vec::new(),
        fed: 0,
    })
}

impl Agent {
    /// One of `Battle.eaters`. A unit in a MegaNovice has its health in `stash_hp`.
    fn eats(&self) -> bool {
        self.meal.is_some() && (self.hp > 0.0 || (self.absorbed && self.stash_hp > 0.0))
    }

    /// `Agent.eat`: the hunger's statuses leave the unit.
    fn eat(&mut self) {
        let (damage, armor, speed) = std::mem::replace(&mut self.hunger, (1.0, 1.0, 1.0));
        if damage != 1.0 {
            self.damage /= damage;
            self.damage_kept /= damage;
            self.fury_mult = 1.0;
        }
        self.base_armor /= armor;
        self.armor_kept /= armor;
        for act in self.actions.iter_mut().filter(|x| x.kind == K_ATTACK) {
            act.cooldown *= speed;
            act.cooldown_left = act.attack_wait();
        }
    }

    /// `Agent.reviving`: dead, and its side holds a place for it.
    #[inline]
    fn reviving(&self) -> bool {
        self.revival.is_some_and(|r| r.corpse_at > 0 || r.back_at > 0)
    }

    /// `sim.battle.link_action`.
    fn link_action(&self) -> Option<&ActionState> {
        self.actions.iter().find(|x| x.kind == K_SPIRIT_LINK)
    }

    fn tick_link(&mut self, dt: f32) {
        self.link_left = run_down(self.link_left, dt);
        if self.link_left <= 0.0 {
            self.link = None;
        }
    }

    fn run_ward_down(&mut self, dt: f32) {
        if let Some(w) = self.ward.as_mut() {
            w.cooldown_left = run_down(w.cooldown_left, dt);
        }
    }

    fn run_revival_down(&mut self, dt: f32) {
        if let Some(r) = self.revival.as_mut() {
            r.cooldown_left = run_down(r.cooldown_left, dt);
        }
    }

    /// `Agent.stands`: living and in the room.
    #[inline]
    fn stands(&self) -> bool {
        self.hp > 0.0 && !self.swallowed
    }

    /// `Agent.present`: there to act, and within reach of what asks for no
    /// more than that.
    #[inline]
    fn present(&self) -> bool {
        self.stands() && !self.inert
    }

    /// `Agent.alive`: there to be gone for, which a unit in the air is not, nor one
    /// in disguise.
    #[inline]
    fn alive(&self) -> bool {
        self.present() && !self.invulnerable()
    }

    /// `Agent.invulnerable`: no damage is taken from it.
    #[inline]
    fn invulnerable(&self) -> bool {
        self.aloft || self.disguised
    }

    /// `Battle.reveal`: the bonus and the disguise are gone.
    fn reveal(&mut self) {
        self.disguised = false;
        self.drop_buffs(|b| b.source == DISGUISE_KEY);
    }

    /// `sim.battle.Agent.cant_cast`.
    #[inline]
    fn cant_cast(&self) -> bool {
        self.has(S_SILENCE)
            || self.has(S_PANIC)
            || !self.taunts.is_empty()
            || self.disguised
            || self.thrown >= 0
    }

    /// What a stat's running buffs come to: the product of the percentages
    /// and the sum of the flat ones (`Agent.buff_fold`).
    #[inline]
    fn buff_fold(&self, stat: i32) -> (f32, f32) {
        let (mut mult, mut flat) = (1.0f32, 0.0f32);
        for b in &self.buffs {
            for &(name, amount, percentage) in b.stats[..b.nstats].iter() {
                if name != stat {
                    continue;
                }
                if percentage {
                    mult *= 1.0 + amount / 100.0;
                } else {
                    flat += amount;
                }
            }
        }
        (mult, flat)
    }

    /// (base + flat) * mult. `base` holds the fight's permanent bonuses,
    /// folded the same way, and `kept` is the product of their percentages,
    /// which a flat bonus that comes now is scaled by too (`Agent._buffed`).
    #[inline]
    fn buffed(&self, stat: i32, base: f32, kept: f32, flat: f32) -> f32 {
        let (mult, more) = self.buff_fold(stat);
        (base + (flat + more) * kept) * mult
    }

    /// Mirrors `Agent.gain_buff`: a status lands, and health keeps its share.
    fn gain_buff(&mut self, b: Buff) {
        let old = self.max_hp();
        self.buffs.push(b);
        self.follow_max(old);
        self.recalculated(&b);
    }

    /// Mirrors `Agent.drop_buffs`: the statuses `ends` picks leave.
    fn drop_buffs(&mut self, ends: impl Fn(&Buff) -> bool) {
        if !self.buffs.iter().any(&ends) {
            return;
        }
        let old = self.max_hp();
        let gone: Vec<Buff> = self.buffs.iter().filter(|b| ends(b)).copied().collect();
        self.buffs.retain(|b| !ends(b));
        self.follow_max(old);
        for b in &gone {
            self.recalculated(b);
        }
    }

    /// Mirrors `Agent._recalculated`: a percentage on Damage that lands or
    /// leaves writes `damageMult` anew, without BattleFury's gain so far.
    #[inline]
    fn recalculated(&mut self, b: &Buff) {
        if b.stats[..b.nstats].iter().any(|s| s.0 == ST_DAMAGE && s.2) {
            self.fury_mult = 1.0;
        }
    }

    /// How fast the attack's cooldown runs: the class aura and the buffs,
    /// multiplied (`Agent.attack_speed_bonus_pct`).
    #[inline]
    fn attack_rate(&self) -> f32 {
        ((1.0 + self.attack_speed_pct / 100.0) * self.buff_fold(ST_ATTACK_SPEED).0).max(0.0)
    }

    /// Below 0 it adds to physical damage: the game has no floor on it.
    #[inline]
    fn armor(&self) -> f32 {
        self.buffed(ST_ARMOR, self.base_armor, self.armor_kept, 0.0)
    }

    /// FurySwipe's gains are flat damage.
    #[inline]
    fn damage_now(&self) -> f32 {
        let swipes = self.fury_stacks as f32 * self.fury_per_stack;
        self.buffed(ST_DAMAGE, self.damage, self.damage_kept, swipes).max(0.0)
    }

    /// Each percentage takes its share of what is left, up to 1, with no floor.
    #[inline]
    fn resistance_now(&self) -> f32 {
        let mut res = self.resistance;
        for b in &self.buffs {
            for &(name, amount, percentage) in b.stats[..b.nstats].iter() {
                if name == ST_RESISTANCE && percentage {
                    res = (res + (1.0 - res) * amount / 100.0).min(1.0);
                }
            }
        }
        res
    }

    #[inline]
    fn max_hp(&self) -> f32 {
        (self.buffed(ST_HEALTH, self.max_health, self.health_kept, 0.0) - self.max_loss).max(1.0)
    }

    /// `Agent.follow_max`: keep the share of health across a change of
    /// maximum health, as `CS_Units.AddStat`, `RemoveStat` and
    /// `RecalculateStatMult` do.
    #[inline]
    fn follow_max(&mut self, old_max: f32) {
        let new_max = self.max_hp();
        if self.hp > 0.0 && old_max > 0.0 && new_max != old_max {
            self.hp = new_max * (self.hp / old_max);
        }
    }

    #[inline]
    fn speed(&self) -> f32 {
        self.buffed(ST_SPEED, self.base_speed, self.speed_kept, 0.0).max(0.0)
    }

    #[inline]
    fn has(&self, status: usize) -> bool {
        self.statuses[status] > 0.0
    }

    /// `Agent.reach`: the unit's range now.
    #[inline]
    fn reach(&self) -> f32 {
        if self.has(S_BLIND) { self.blow.range } else { self.range }
    }

    /// `Agent.attack_kind`.
    #[inline]
    fn attack_kind(&self) -> i32 {
        if self.has(S_BLIND) { HIT } else { self.attack_kind }
    }

    #[inline]
    fn apply_status(&mut self, status: usize, seconds: f32) {
        if seconds > 0.0 && seconds > self.statuses[status] {
            self.statuses[status] = seconds;
        }
    }
}

/// A burn on a unit, `sim.battle.Dot`: `damage` every `period` ticks, the next
/// at tick `due`, the last no later than tick `end`.
#[derive(Clone, Copy)]
struct Dot {
    key: i32,
    team: i32,
    owner: i32,
    damage: f32,
    period: i32,
    due: i32,
    end: i32,
    /// A leech's bite: the Leeches that hatch as it ends, the unit that shot
    /// them, and their template.
    eggs: i32,
    mother: usize,
    template: i32,
}

/// A leech on its way to `target`, `sim.battle.LeechShot`.
#[derive(Clone, Copy)]
struct LeechShot {
    due: i32,
    target: usize,
    owner: usize,
    action: usize,
}

/// A unit that another one throws, `sim.battle.Toss`.
#[derive(Clone, Copy)]
struct Toss {
    by: usize,
    unit: usize,
    location: i32,
    radius: f32,
    damage: f32,
    hand: (f32, f32),
    catch_at: i32,
    caught: bool,
    foe: i32,
    place: (f32, f32),
    dx: f32,
    dy: f32,
    speed: f32,
    slow: f32,
    moves_at: i32,
    lands_at: i32,
    ends_at: i32,
}

/// The blow of a thrown unit that has come down, `sim.battle.Landing`.
#[derive(Clone, Copy)]
struct Landing {
    due: i32,
    unit: usize,
    x: f32,
    y: f32,
    radius: f32,
    damage: f32,
}

/// A SpiderSummoner's egg on its way, `sim.battle.Egg`.
#[derive(Clone, Copy)]
struct Egg {
    due: i32,
    owner: usize,
    action: usize,
    x: f32,
    y: f32,
}

/// `sim.battle.STRIKE_TIME`.
const STRIKE_TIME: f32 = 0.04;
/// `sim.battle.MINE_TIME`.
const MINE_TIME: f32 = 0.08;

/// The blast where a unit fell, `sim.battle.Mine`.
#[derive(Clone, Copy)]
struct Mine {
    due: i32,
    unit: usize,
    x: f32,
    y: f32,
    radius: f32,
    damage: f32,
    by: usize,
}

/// `sim.battle.BLAST_TIME`.
const BLAST_TIME: f32 = 0.08;
/// `sim.battle.LIGHTNING_TIME`.
const LIGHTNING_TIME: f32 = 0.08;

/// A Mage's ball of fire, `sim.battle.Fireball`.
#[derive(Clone, Copy)]
struct Fireball {
    x: f32,
    y: f32,
    target: usize,
    caster: usize,
    speed: f32,
    damage: f32,
    radius: f32,
    goal: Option<(f32, f32)>,
    due: i32,
}

/// Damage on its way to a unit across the room, `sim.battle.Strike`.
#[derive(Clone, Copy)]
struct Strike {
    due: i32,
    target: usize,
    caster: usize,
    damage: f32,
    lightning: bool,
}

/// `sim.unit_skills.PULSE_TIME`, and `PULSE_PUSH` and `SAME_PLACE` in `sim.battle`.
const PULSE_TIME: f32 = 0.12;
const PULSE_PUSH: (f32, f32) = (70.0, -150.0);
const SAME_PLACE: f32 = 1e-4;

/// What a blink does to those around it, `sim.battle.Pulse`.
#[derive(Clone, Copy)]
struct Pulse {
    due: i32,
    by: usize,
    x: f32,
    y: f32,
    radius: f32,
    duration: f32,
    pushes: bool,
}

/// `sim.battle.Barrage`: bombs that fall round a fixed point over time.
struct Barrage {
    owner: usize,
    team: i32,
    x: f32,
    y: f32,
    spread: f32,
    radius: f32,
    damage: f32,
    magical: bool,
    count: f64,
    delay: f64,
    land: f32,
    /// How long after its death its owner is a corpse.
    death: f32,
    shared: bool,
    start: i32,
    base: f64,
    done: i32,
    until: i32,
}

/// `sim.battle.Bomb`: one of them on its way down.
#[derive(Clone, Copy)]
struct Bomb {
    due: i32,
    owner: usize,
    team: i32,
    x: f32,
    y: f32,
    radius: f32,
    damage: f32,
    magical: bool,
}

/// `sim.battle.SpiritLink`, less its time, which each unit counts for itself
/// (`Agent.link_left`).
struct Link {
    share_pct: f32,
    threshold: f32,
    members: Vec<usize>,
}

/// `sim.battle.LinkGroup`: three Monks and the units that one of them will link.
#[derive(Default)]
struct LinkGroup {
    units: Vec<usize>,
    related: Vec<usize>,
    linked: bool,
    /// It is linked or has no Monk left, and is on the oracle's list no more.
    over: bool,
}

/// `sim.actions`: LINK_GROUP and LINK_LEAST.
const LINK_GROUP: usize = 3;
const LINK_LEAST: f32 = 0.1;

struct Projectile {
    x: f32,
    y: f32,
    target: usize,
    damage: f32,
    speed: f32,
    // One that slows down: to this speed, over this long, and how long it has
    // flown (`Projectile.speed_now`).
    end_speed: f32,
    ease: f32,
    age: f32,
    team: i32,
    splash_percent: f32,
    splash_radius: f32,
    // The damage's source unit, or -1. M_Damage carries it whatever delivered
    // the hit, so a ranged attacker still owns vampirism, fury and knockback.
    attacker: i32,
    dtype: i32,
    // The bounces left, the share of the damage each keeps, the units already
    // hit for a shot that hits each one once, and how long a ray takes to hit
    // (`Sim::bounce`).
    bounces: i32,
    share: f32,
    struck: Option<Vec<usize>>,
    ray: f32,
}

#[inline]
fn apply_damage(amount: f32, armor: f32, resistance: f32, magical: bool) -> f32 {
    if magical {
        (1.0 - resistance) * amount
    } else {
        let floor = amount.max(0.0).min(1.0);
        (amount - armor).max(floor)
    }
}

/// `sim.battle.Circle`: the units that share one summon, which appears at `x`, `y`.
/// `kind` is the `count` of their skill, and only a circle has `places`.
#[derive(Clone)]
struct Circle {
    kind: i32,
    x: f32,
    y: f32,
    members: Vec<usize>,
    places: Vec<(f32, f32)>,
    started: bool,
    summoned: bool,
    summon: Option<usize>,
    broken: bool,
}

pub struct Sim {
    agents: Vec<Agent>,
    /// The units of each side that cast in groups, with the `count` of their skill
    /// (`summoners_of`), and the groups they make.
    summoners: Vec<(i32, Vec<usize>)>,
    circles: Vec<Circle>,
    /// The units of each side with the Tank class skill, and the last number
    /// given to a group of them.
    tanks: [Vec<usize>; 2],
    tank_groups: i32,
    projectiles: Vec<Projectile>,
    barrages: Vec<Barrage>,
    bombs: Vec<Bomb>,
    leeches: Vec<LeechShot>,
    tosses: Vec<Toss>,
    landings: Vec<Landing>,
    eggs: Vec<Egg>,
    strikes: Vec<Strike>,
    pulses: Vec<Pulse>,
    mines: Vec<Mine>,
    fireballs: Vec<Fireball>,
    dt: f32,
    attack_anim: f32,
    recovery_anim: f32,
    time_horizon: f32,
    max_neighbours: usize,
    templates: Vec<Vec<f32>>,
    /// One entry per template: the action and passive rows a summoned unit of
    /// that class gets, so it is a real unit rather than a walking stat block.
    template_actions: Vec<Vec<f32>>,
    template_passives: Vec<Vec<f32>>,
    links: Vec<Link>,
    /// `Battle.link_groups` and `no_link_yet`, and the Monks of each side.
    link_groups: Vec<LinkGroup>,
    no_link_yet: [bool; 2],
    monks: [Vec<usize>; 2],
    crowd: Crowd,
    /// Where `search` keeps the path it finds, between searches.
    path: Vec<Cell>,
    rng: rng::PyRandom,
    damage: [f32; 2],
    ticks: i32,
    /// `escalation_ticks`: BattleFury from, DyingDot from, and their periods.
    fury_from: i32,
    dying_from: i32,
    fury_period: i32,
    dying_period: i32,
    fury_on: bool,
    dying_on: bool,
    meal: Option<Meal>,
}

/// `sim.battle.MEAL_DURATION`, for the rest of the fight.
const MEAL_DURATION: f32 = 1e9;
/// `sim.battle.FIGHT_DELAY`: how far the fight's clock is ahead of the sim's.
const FIGHT_DELAY: f32 = 0.5;
/// The team that is not the player's.
const ENEMY: i32 = 1;

/// `C_Fight`'s escalation in ticks, as `sim.battle.escalation_ticks` has it:
/// BattleFury (damageMult x1.1 every 2 s) from `_MIDDLE_FIGHT_TIME`, 120 s or
/// 1200 s against the final boss, and DyingDot (10% of maximum health as
/// Magical damage every 3 s) from `_LONG_FIGHT_TIME`, 180 s or 1320 s.
fn escalation_ticks(tick_hz: f32, final_boss: bool) -> (i32, i32, i32, i32) {
    let (middle, long) = if final_boss { (1200.0f32, 1320.0f32) } else { (120.0, 180.0) };
    (
        ((middle - FIGHT_DELAY) * tick_hz).round() as i32,
        ((long - FIGHT_DELAY) * tick_hz).round() as i32,
        (2.0 * tick_hz).round() as i32,
        (3.0 * tick_hz).round() as i32,
    )
}

/// The units of each side that have a class skill of this kind.
fn holders_of(agents: &[Agent], kind: i32) -> [Vec<usize>; 2] {
    [0, 1].map(|team| {
        (0..agents.len())
            .filter(|&i| agents[i].team == team && agents[i].actions.iter().any(|x| x.kind == kind))
            .collect()
    })
}

/// The units of each side that cast one `K_CIRCLE` skill, with its `count`: for each
/// side the Cultists, the Scientists and then the other skills.
fn summoners_of(agents: &[Agent]) -> Vec<(i32, Vec<usize>)> {
    let skill = |a: &Agent| {
        a.actions
            .iter()
            .find(|x| x.kind == K_CIRCLE)
            .map(|x| (a.team, x.count.min(2), if x.count > 1 { x.amount as i32 } else { 0 }))
    };
    let mut skills: Vec<_> = agents.iter().filter_map(skill).collect();
    skills.sort_unstable();
    skills.dedup();
    let holders = |s| (0..agents.len()).filter(|&i| skill(&agents[i]) == Some(s)).collect();
    let count = |units: &[usize]| {
        let act = agents[units[0]].actions.iter().find(|x| x.kind == K_CIRCLE);
        act.map_or(0, |x| x.count)
    };
    skills
        .into_iter()
        .map(|s| {
            let units: Vec<usize> = holders(s);
            (count(&units), units)
        })
        .collect()
}

const FURY_MULT: f32 = 1.1;
// `sim.assumptions`, per point of a unit's Size.
const AVOID: f32 = 6.0;
const BODY: f32 = 8.0;
const PICK_NEXT: f32 = 12.0;
// `sim.unit_skills`, DASH_REACH, DASH_SPEEDS and DASH_PUSH.
const DASH_REACH: f32 = 16.0;
const DASH_START: f32 = 50.0;
const DASH_ACCEL: f32 = 350.0;
const DASH_END: f32 = 200.0;
const DASH_PUSH: f32 = 150.0;
const DASH_PUSH_ACCEL: f32 = -400.0;
// `sim.unit_skills`, SWOOP_REACH, SWOOP_FAST, SWOOP_STRIKE and SWOOP_TOUCH.
const SWOOP_REACH: f32 = 60.0;
const SWOOP_FAST: f32 = 0.25;
const SWOOP_STRIKE: f32 = 0.42;
const SWOOP_TOUCH: f32 = 0.01;
// `sim.battle`: TOSS_SPEED, TOSS_SLOW, TOSS_FALL and TOSS_BLOW, PORTAL_SHARE,
// PORTAL_WAIT and PORTAL_DOWN, TOSS_ROOM, CELL, and NEARER as TOSS_SLACK.
const TOSS_SPEED: f32 = 400.0;
const TOSS_SLOW: f32 = 80000.0;
const TOSS_FALL: f32 = 240.0;
const TOSS_BLOW: f32 = 0.12;
const PORTAL_SHARE: f32 = 0.45;
const PORTAL_WAIT: f32 = 0.2;
const PORTAL_DOWN: f32 = 0.5;
const TOSS_ROOM: (usize, usize) = (20, 8);
const CELL: f32 = 24.0;
const TOSS_SLACK: f32 = 1e-2;
const DYING_PCT: f32 = 10.0;

impl Sim {
    /// `Agent.living`: it counts for its side, and its statuses go on.
    #[inline]
    fn living(&self, i: usize) -> bool {
        self.agents[i].hp > 0.0
    }

    /// `Agent.alive`: living, and there to be gone for.
    #[inline]
    fn alive(&self, i: usize) -> bool {
        self.agents[i].alive()
    }

    /// `Agent.present`: the same, or in the air.
    #[inline]
    fn present(&self, i: usize) -> bool {
        self.agents[i].present()
    }

    /// `Battle.is_hurt`: below its maximum health, by more than rounding.
    #[inline]
    fn is_hurt(&self, i: usize) -> bool {
        self.agents[i].hp < self.agents[i].max_hp() * HURT_BELOW
    }

    /// `Battle.can_heal`: a Medic in the room with the free mana for a heal.
    fn can_heal(&self, i: usize) -> bool {
        let a = &self.agents[i];
        a.stands() && a.actions.iter().any(|x| x.medic() && self.free_mana(i) >= x.mana_cost - MANA_TIE)
    }

    /// `Battle.check_retreat`: whether a unit with MedicRetreat retreats now, if
    /// its health or the maximum changed since the last time.
    fn check_retreat(&mut self, i: usize) {
        let (hp, max) = (self.agents[i].hp, self.agents[i].max_hp());
        let Some(r) = self.agents[i].retreat.as_mut() else { return };
        if r.seen == Some((hp, max)) {
            return;
        }
        r.seen = Some((hp, max));
        let (share, on) = (hp * 100.0 / max, r.on);
        let low = share < r.below;
        let goes_on = on && share < r.until;
        if low != on && !(goes_on && self.may_retreat(i)) {
            if let Some(r) = self.agents[i].retreat.as_mut() {
                r.on = low;
            }
        }
    }

    /// `Battle.may_retreat`: the unit keeps its Medic while that one can heal, else
    /// takes the nearest that can, and without one the retreat is over.
    fn may_retreat(&mut self, i: usize) -> bool {
        let Some(mut r) = self.agents[i].retreat else { return false };
        if r.on && (r.aim < 0 || !self.can_heal(r.aim as usize)) {
            let team = self.agents[i].team;
            r.aim = self.nearest(i, |&j| self.agents[j].team == team && self.can_heal(j));
            r.on = r.aim >= 0;
            self.agents[i].retreat = Some(r);
        }
        r.on
    }

    /// `Battle.slips`: whether a unit that retreats evades a damage, for which a
    /// Medic of its side has to live.
    fn slips(&mut self, i: usize) -> bool {
        self.check_retreat(i);
        let Some(r) = self.agents[i].retreat else { return false };
        let team = self.agents[i].team;
        r.on
            && self
                .agents
                .iter()
                .any(|o| o.team == team && o.hp > 0.0 && o.actions.iter().any(|x| x.medic()))
            && (self.rng.random() as f32) * 100.0 < r.chance
    }

    /// The enemies of `i`, for its default attack while it is taunted the ones
    /// that taunted it, for the Medic's heal its hurt allies, or any ally with
    /// Overheal and nobody hurt, and for a retreat the Medics that can heal:
    /// `Battle.foes_of`.
    fn may_go_for(&self, i: usize, ai: usize) -> impl Fn(&usize) -> bool + '_ {
        let a = &self.agents[i];
        let retreats = a.actions[ai].kind == K_RETREAT;
        let heals = a.actions[ai].heals();
        let taunted =
            a.actions[ai].kind == K_ATTACK && a.taunts.iter().any(|&(j, _)| self.alive(j));
        let small = a.actions[ai].kind == K_DEVOUR;
        let ally = move |j: usize| j != i && self.agents[j].team == a.team && self.present(j);
        let whole_too =
            heals && a.overheals && !(0..self.agents.len()).any(|j| ally(j) && self.is_hurt(j));
        move |&j| {
            if retreats {
                return self.agents[j].team == a.team && self.can_heal(j);
            }
            if heals {
                return ally(j) && (whole_too || self.is_hurt(j));
            }
            self.agents[j].team != a.team
                && self.alive(j)
                && (!taunted || a.taunts.iter().any(|&(t, _)| t == j))
                && !(small && self.agents[j].big)
        }
    }

    fn pick_target(&self, i: usize, ai: usize) -> i32 {
        if self.agents[i].actions[ai].kind == K_EGG {
            return self.farthest(i, self.may_go_for(i, ai));
        }
        self.nearest(i, self.may_go_for(i, ai))
    }

    /// The farthest from `i` of the units that `may` lets through, or -1.
    fn farthest(&self, i: usize, may: impl Fn(&usize) -> bool) -> i32 {
        let (ax, ay) = (self.agents[i].x, self.agents[i].y);
        let mut best = -1i32;
        let mut best_d = -1.0f32;
        for (j, o) in self.agents.iter().enumerate() {
            let d = (o.x - ax).powi(2) + (o.y - ay).powi(2);
            if d > best_d && may(&j) {
                best_d = d;
                best = j as i32;
            }
        }
        best
    }

    /// The nearest to `i` of the units that `may` lets through, or -1.
    fn nearest(&self, i: usize, may: impl Fn(&usize) -> bool) -> i32 {
        let (ax, ay) = (self.agents[i].x, self.agents[i].y);
        let mut best = -1i32;
        let mut best_d = f32::INFINITY;
        for (j, o) in self.agents.iter().enumerate() {
            if !may(&j) {
                continue;
            }
            let d = (o.x - ax).powi(2) + (o.y - ay).powi(2);
            if d < best_d {
                best_d = d;
                best = j as i32;
            }
        }
        best
    }

    /// `C_Action.InRange`: the range is between the two bodies.
    fn in_range(&self, i: usize, ai: usize, tgt: usize) -> bool {
        self.near(i, tgt, self.reach_to(i, ai, tgt))
    }

    /// How far apart the middles of `i` and `tgt` may be for the action.
    #[inline]
    fn reach_to(&self, i: usize, ai: usize, tgt: usize) -> f32 {
        let a = &self.agents[i];
        let act = &a.actions[ai];
        let range =
            if act.kind == K_ATTACK || act.unit_range { a.reach() } else { act.range };
        range + a.body + self.agents[tgt].body
    }

    /// `sim.nav.near`: within `reach`, centre to centre.
    #[inline]
    fn near(&self, i: usize, j: usize, reach: f32) -> bool {
        let (a, o) = (&self.agents[i], &self.agents[j]);
        (o.x - a.x).powi(2) + (o.y - a.y).powi(2) <= reach * reach
    }

    /// `sim.unit_skills._targets_in_radius`: the living units of a side (the
    /// given team's enemies, or its own) within `radius` of unit `i`, plus
    /// `own` of its body and `other` of theirs.
    fn around_unit(
        &self, i: usize, radius: f32, team: i32, enemies: bool, own: f32, other: f32,
    ) -> Vec<usize> {
        let mut near = self.all_around(i, radius, team, enemies, own, other);
        near.retain(|&j| !self.agents[j].invulnerable());
        near
    }

    /// The same with the units in the air, for what reaches those too.
    fn all_around(
        &self, i: usize, radius: f32, team: i32, enemies: bool, own: f32, other: f32,
    ) -> Vec<usize> {
        let reach = radius + own * self.agents[i].body;
        (0..self.agents.len())
            .filter(|&j| {
                let o = &self.agents[j];
                (o.team != team) == enemies && o.present() && self.near(i, j, reach + other * o.body)
            })
            .collect()
    }

    /// `Battle.acquire` (`C_Action.ReadyToAct`): the action keeps its target
    /// while that one lives and is in range, and for a heal is still one to heal, else
    /// takes the nearest it may go for if that one is in range.
    fn acquire(&mut self, i: usize, ai: usize) -> bool {
        let attack = self.agents[i].actions[ai].kind == K_ATTACK;
        let cur = if attack { self.agents[i].target } else { self.agents[i].actions[ai].aim };
        let heals = self.agents[i].actions[ai].heals();
        if cur >= 0
            && (self.alive(cur as usize) || (heals && self.present(cur as usize)))
            && self.in_range(i, ai, cur as usize)
            && (!heals || self.may_go_for(i, ai)(&(cur as usize)))
        {
            return true;
        }
        let t = self.pick_target(i, ai);
        if t < 0 || !self.in_range(i, ai, t as usize) {
            return false;
        }
        if attack {
            self.agents[i].target = t;
        } else {
            self.agents[i].actions[ai].aim = t;
        }
        true
    }

    /// `C_Action.IsStillApplicable`: a swing goes on while its target lives,
    /// wherever it has walked to, else turns to another enemy in range.
    fn still_applicable(&mut self, i: usize, ai: usize) -> bool {
        let act = &self.agents[i].actions[ai];
        let (kind, aim) = (act.kind, act.aim);
        let self_cast = kind != K_ATTACK && act.range <= 0.0;
        match kind {
            // `C_HealCSkill`: it turns to no other ally, and one that is whole
            // by now is still healed.
            K_HEAL if act.heals() => aim >= 0 && self.present(aim as usize),
            K_HEAL_BOT => {
                (aim >= 0
                    && self.alive(aim as usize)
                    && self.agents[aim as usize].hp < self.agents[aim as usize].max_hp())
                    || self.heal_bot_ready(i, ai)
            }
            K_BARRAGE => {
                if aim >= 0 && self.alive(aim as usize) {
                    return true;
                }
                if self.far_enemies(i, ai).is_empty() {
                    return false;
                }
                self.barrage_pick(i, ai);
                true
            }
            K_DASH => {
                (aim >= 0 && self.alive(aim as usize))
                    || (!self.agents[i].actions[ai].reached && self.dash_ready(i, ai))
            }
            K_SWOOP => {
                (aim >= 0 && self.alive(aim as usize))
                    || (!self.agents[i].actions[ai].reached && self.swoop_pick(i, ai))
            }
            K_COLLECT => (aim >= 0 && self.living(aim as usize)) || self.leech_ready(i, ai),
            // NC-BlinkAway has no Interruptor.
            K_PANIC | K_BLINK => true,
            // `shower_still`.
            K_SHOWER => true,
            // `juggernaut_still`.
            K_JUGGERNAUT => {
                if aim < 0 || !self.alive(aim as usize) {
                    self.agents[i].actions[ai].aim = self.pick_target(i, ai);
                }
                true
            }
            K_TOSS => self.toss_still(i, ai),
            _ => {
                let t = if kind == K_ATTACK { self.agents[i].target } else { aim };
                self_cast || (t >= 0 && self.alive(t as usize)) || self.acquire(i, ai)
            }
        }
    }

    /// `barrage_start`: a uniform pick among the far enemies.
    fn barrage_pick(&mut self, i: usize, ai: usize) {
        let pool = self.far_enemies(i, ai);
        let k = self.rng.choice(pool.len());
        self.agents[i].actions[ai].aim = pool[k as usize] as i32;
    }

    /// `Battle.search` (`SearchUnitTargets` and `PathFound`): as a unit starts
    /// to walk, and every 0.4 to 0.6 s while it walks, it goes for the enemy
    /// with the cheapest path, and keeps to that path in between. A Medic walks
    /// to its hurt allies in the same way, a unit that retreats to a Medic
    /// (`walk_to_medic`), and a LeechSummoner to a Leech in a way of its own
    /// (`walk_to_leech`). True while the unit walks.
    fn search(&mut self, i: usize, ai: usize) -> bool {
        let (ticks, medic) = (self.ticks, self.agents[i].actions[ai].medic());
        let act = &mut self.agents[i].actions[ai];
        let following = act.followed_at == ticks - 1;
        act.followed_at = ticks;
        if following && ticks < act.search_at {
            // A heal that found no way gives the attack below it its turn.
            let gives_way = medic && act.lost_at == ticks - 1;
            return self.agents[i].running && !gives_way;
        }
        if self.agents[i].actions[ai].kind == K_COLLECT {
            return self.walk_to_leech(i, ai);
        }
        if self.agents[i].actions[ai].kind == K_RETREAT {
            return self.walk_to_medic(i, ai);
        }
        if medic && self.pick_target(i, ai) < 0 {
            self.agents[i].actions[ai].followed_at = -2;
            return false;
        }
        let mut path = std::mem::take(&mut self.path);
        self.crowd.count_in(i, false);
        let found = self.find_path(i, ai, &mut path);
        self.crowd.count_in(i, true);
        if let Some(t) = found {
            let a = &mut self.agents[i];
            if medic || a.actions[ai].kind == K_JUGGERNAUT {
                a.actions[ai].aim = t as i32;
            } else {
                a.target = t as i32;
            }
            a.no_way = 0;
            a.through = false;
            a.follower.set_path(&path, a.x, a.y, None);
        }
        self.path = path;
        if found.is_none() {
            self.raise_node_cost(i);
            self.agents[i].actions[ai].lost_at = ticks;
            self.agents[i].actions[ai].search_at = ticks + SEARCH_AGAIN;
            return self.agents[i].running;
        }
        let wait = SEARCH_EVERY + SEARCH_SPREAD * self.rng.random() as f32;
        self.agents[i].actions[ai].search_at = ticks + self.in_ticks(wait);
        true
    }

    /// `Battle.advance` (`BT.DefaultAttack.Move`): it walks as one that attacks does,
    /// and stands once its target's middle is within the range.
    fn advance(&mut self, i: usize, ai: usize) {
        if self.search(i, ai) {
            self.agents[i].intent_follow = true;
            self.agents[i].running = true;
        }
        let a = &self.agents[i];
        let (aim, range) = (a.actions[ai].aim, a.actions[ai].range);
        if !a.running || aim < 0 {
            return;
        }
        let o = &self.agents[aim as usize];
        if (o.x - a.x).powi(2) + (o.y - a.y).powi(2) < range * range {
            self.agents[i].intent_follow = false;
            self.stop_walking(i);
        }
    }

    /// `Battle.strike_on`: a Juggernaut's blows up to the last, which `tick_actions`
    /// deals as the cast ends.
    fn strike_on(&mut self, i: usize, ai: usize) {
        let act = &self.agents[i].actions[ai];
        let due = act.strikes_at <= self.ticks && self.ticks < act.over_at;
        if due && self.agents[i].hp > 0.0 {
            let wait = self.in_ticks(act.amount);
            self.agents[i].actions[ai].strikes_at += wait;
            self.fire_effect(i, ai);
        }
    }

    /// `Battle.walk_to_medic`: in range the unit goes on along the path it has, or
    /// stands where it is. It stands without a way too.
    fn walk_to_medic(&mut self, i: usize, ai: usize) -> bool {
        let mut path = std::mem::take(&mut self.path);
        path.clear();
        self.crowd.count_in(i, false);
        let found = self.find_path(i, ai, &mut path);
        self.crowd.count_in(i, true);
        let a = &mut self.agents[i];
        if let Some(r) = a.retreat.as_mut() {
            r.aim = found.map_or(-1, |t| t as i32);
        }
        if found.is_none() {
            a.running = false;
            self.raise_node_cost(i);
        } else if !path.is_empty() {
            a.no_way = 0;
            a.through = false;
            a.follower.set_path(&path, a.x, a.y, None);
            a.running = true;
        }
        self.path = path;
        let running = self.agents[i].running;
        let wait = if running {
            let wait = SEARCH_EVERY + SEARCH_SPREAD * self.rng.random() as f32;
            self.in_ticks(wait)
        } else {
            SEARCH_AGAIN
        };
        self.agents[i].actions[ai].search_at = self.ticks + wait;
        running
    }

    /// `Battle.find_path`: the unit to walk to, and the path there in `path`,
    /// which is left empty for a retreat with its Medic in range already. The unit
    /// itself is not counted among those that hold nodes while this runs.
    fn find_path(&mut self, i: usize, ai: usize, path: &mut Vec<Cell>) -> Option<usize> {
        let a = &self.agents[i];
        let (x, y, inset, cost) = (a.x, a.y, a.inset, a.node_cost);
        let here = to_cell(x, y, inset);
        let mut foes: Vec<(f32, usize)> = (0..self.agents.len())
            .filter(self.may_go_for(i, ai))
            .map(|j| ((self.agents[j].x - x).powi(2) + (self.agents[j].y - y).powi(2), j))
            .collect();
        if foes.is_empty() {
            return None;
        }
        // A unit with no way to its enemies asks again every other tick. While
        // nothing has changed since, neither does the answer.
        let mut seen = DefaultHasher::new();
        (self.crowd.version, here, cost, ai).hash(&mut seen);
        for &(_, j) in &foes {
            (j, self.agents[j].x.to_bits(), self.agents[j].y.to_bits()).hash(&mut seen);
        }
        let seen = seen.finish();
        let retreats = self.agents[i].actions[ai].kind == K_RETREAT;
        // The range of a retreat counts from where the unit is, which `seen` holds
        // only to the node.
        if self.agents[i].no_way == seen && !retreats {
            return None;
        }
        foes.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let goals: Vec<Goal> = foes
            .iter()
            .map(|&(_, j)| {
                let cell = to_cell(self.agents[j].x, self.agents[j].y, inset);
                Goal { cell, held: self.crowd.least(j, here, cell) }
            })
            .collect();

        // Where nobody stands in the way the path is that of an open grid. Its
        // cost is also the most that the cheapest path can cost.
        let bound = |g: &Goal| path_cost(here, g.cell) + cost * g.held;
        let mut first = (0..goals.len()).min_by_key(|&k| bound(&goals[k])).unwrap_or(0);
        let open = self.crowd.cost_of_open(here, goals[first].cell, cost);
        let mut flooding = false;
        if open == bound(&goals[first]) {
            if retreats && self.in_range(i, ai, foes[first].1) {
                return Some(foes[first].1);
            }
            self.crowd.open_path_to(here, goals[first].cell, path);
            if path.len() > 1 && self.reaches(i, ai, path[path.len() - 1], foes[first].1) {
                return Some(foes[first].1);
            }
        } else {
            if !foes.iter().any(|&(d, j)| self.may_reach(i, ai, j, d)) {
                self.agents[i].no_way = seen;
                return None;
            }
            let near: Vec<Goal> = goals.iter().filter(|g| bound(g) <= open).copied().collect();
            // A unit that just found no way will likely have to try others than
            // the cheapest, and can go on with this search for them.
            flooding = near.len() > FEW || self.agents[i].no_way != 0;
            let least = if flooding {
                self.crowd.begin(here, inset);
                self.crowd.flood(cost, &near)
            } else {
                self.crowd.reach(here, inset, cost, &near)
            };
            first = goals.iter().position(|g| self.crowd.cost_to(g.cell) == least).unwrap_or(first);
            if retreats && self.in_range(i, ai, foes[first].1) {
                return Some(foes[first].1);
            }
            if let Some(end) = self.way_to(i, ai, here, goals[first].cell, foes[first].1) {
                self.crowd.path_to(here, goals[first].cell, end, cost, path);
                return Some(foes[first].1);
            }
        }
        if !flooding {
            self.crowd.begin(here, inset);
        }
        for k in (0..foes.len()).filter(|&k| k != first) {
            if !self.may_reach(i, ai, foes[k].1, foes[k].0) {
                continue;
            }
            if retreats && self.in_range(i, ai, foes[k].1) {
                path.clear();
                return Some(foes[k].1);
            }
            self.crowd.flood(cost, &goals[k..=k]);
            if let Some(end) = self.way_to(i, ai, here, goals[k].cell, foes[k].1) {
                self.crowd.path_to(here, goals[k].cell, end, cost, path);
                return Some(foes[k].1);
            }
        }
        self.agents[i].no_way = seen;
        None
    }

    /// Whether a path to `foe`, at the squared distance `d`, can end near enough
    /// to it. The node before the last of a path that was cut back is free, or it
    /// is the one the unit is on.
    fn may_reach(&self, i: usize, ai: usize, foe: usize, d: f32) -> bool {
        let o = &self.agents[foe];
        let reach = self.reach_to(i, ai, foe) + A_STEP;
        d <= (reach + A_STEP).powi(2) || self.crowd.any_free(o.x, o.y, reach)
    }

    /// The end of the cheapest path to `foe`, if the action reaches it there.
    fn way_to(&self, i: usize, ai: usize, here: Cell, goal: Cell, foe: usize) -> Option<Cell> {
        self.crowd
            .end_of_path(here, goal, self.agents[i].node_cost)
            .filter(|&end| self.reaches(i, ai, end, foe))
    }

    /// `Battle.reaches`: whether the action would reach `foe` from a node.
    fn reaches(&self, i: usize, ai: usize, cell: Cell, foe: usize) -> bool {
        let o = &self.agents[foe];
        let (x, y) = to_world(cell);
        let reach = self.reach_to(i, ai, foe);
        (o.x - x).powi(2) + (o.y - y).powi(2) <= reach * reach
    }

    /// `Battle.nearest_leech`, or -1.
    fn nearest_leech(&self, i: usize) -> i32 {
        let (team, ax, ay) = (self.agents[i].team, self.agents[i].x, self.agents[i].y);
        let (mut best, mut best_d) = (-1i32, f32::INFINITY);
        for (j, o) in self.agents.iter().enumerate() {
            if !o.inert || o.team != team || o.hp <= 0.0 {
                continue;
            }
            let d = (o.x - ax).powi(2) + (o.y - ay).powi(2);
            if d < best_d {
                best = j as i32;
                best_d = d;
            }
        }
        best
    }

    /// `Battle.walk_to_leech`: straight at the nearest one, through everybody.
    fn walk_to_leech(&mut self, i: usize, ai: usize) -> bool {
        let leech = self.nearest_leech(i);
        if leech < 0 {
            self.agents[i].actions[ai].followed_at = -2;
            return false;
        }
        let end = (self.agents[leech as usize].x, self.agents[leech as usize].y);
        let search_at = self.ticks + self.in_ticks(LEECH_SEARCH);
        let a = &mut self.agents[i];
        a.follower.set_line(a.x, a.y, end);
        a.through = true;
        a.actions[ai].search_at = search_at;
        true
    }

    /// `leech_ready`: it keeps its Leech while that one is there and in range,
    /// else takes the nearest if that one is.
    fn leech_ready(&mut self, i: usize, ai: usize) -> bool {
        let aim = self.agents[i].actions[ai].aim;
        if aim >= 0 && self.living(aim as usize) && self.in_range(i, ai, aim as usize) {
            return true;
        }
        let leech = self.nearest_leech(i);
        if leech < 0 || !self.in_range(i, ai, leech as usize) {
            return false;
        }
        self.agents[i].actions[ai].aim = leech;
        true
    }

    fn raise_node_cost(&mut self, i: usize) {
        let a = &mut self.agents[i];
        a.node_cost = (a.node_cost + NODE_COST_STEP).min(NODE_COST_MOST);
    }

    /// `Battle.stop_walking` (`V_Unit.Stop`).
    fn stop_walking(&mut self, i: usize) {
        let a = &mut self.agents[i];
        a.running = false;
        a.through = false;
        a.node_cost = NODE_COST;
        a.follower.stop();
    }

    /// `dash_ready`: the farthest enemy, if it is far enough, is the target.
    fn dash_ready(&mut self, i: usize, ai: usize) -> bool {
        let far = self.farthest(i, self.may_go_for(i, ai));
        if far < 0 {
            return false;
        }
        let (a, o) = (&self.agents[i], &self.agents[far as usize]);
        if (o.x - a.x).powi(2) + (o.y - a.y).powi(2) < DASH_REACH * DASH_REACH {
            return false;
        }
        self.agents[i].actions[ai].aim = far;
        true
    }

    /// `make_dash`: one tick of the charge, true once it reaches the target.
    fn dash(&mut self, i: usize, ai: usize) -> bool {
        self.agents[i].charging = true;
        let tgt = self.agents[i].actions[ai].aim as usize;
        let (ax, ay, team) = (self.agents[i].x, self.agents[i].y, self.agents[i].team);
        let (dx, dy) = (self.agents[tgt].x - ax, self.agents[tgt].y - ay);
        let act = &self.agents[i].actions[ai];
        let (damage, magical) = (act.damage, act.magical);
        let mut hit_target = false;
        for j in 0..self.agents.len() {
            if self.agents[j].team == team
                || !self.alive(j)
                || self.agents[i].actions[ai].knocked.contains(&j)
            {
                continue;
            }
            let (ox, oy) = (self.agents[j].x - ax, self.agents[j].y - ay);
            if ox * ox + oy * oy >= DASH_REACH * DASH_REACH || ox * dx + oy * dy < 0.0 {
                continue;
            }
            self.agents[i].actions[ai].knocked.push(j);
            hit_target = hit_target || j == tgt;
            if damage > 0.0 {
                self.hit(team, j, damage, magical, i as i32);
            }
            self.push(j, ax, ay, DASH_PUSH, DASH_PUSH_ACCEL);
        }
        if hit_target {
            self.agents[i].actions[ai].reached = true;
            return true;
        }
        let act = &mut self.agents[i].actions[ai];
        act.charge_speed = (act.charge_speed + DASH_ACCEL * self.dt).min(DASH_END);
        let d = (dx * dx + dy * dy).sqrt();
        if d > 1e-5 {
            let step = act.charge_speed * self.dt / d;
            let (cx, cy) = clamp_world(ax + dx * step, ay + dy * step, self.agents[i].inset);
            self.agents[i].x = cx;
            self.agents[i].y = cy;
        }
        false
    }

    /// `swoop_ready` and `swoop_pick`: a uniform pick among the enemies. False
    /// if there is none to go for.
    fn swoop_pick(&mut self, i: usize, ai: usize) -> bool {
        let team = self.agents[i].team;
        let pool: Vec<usize> = (0..self.agents.len())
            .filter(|&j| self.agents[j].team != team && self.alive(j))
            .collect();
        if pool.is_empty() {
            return false;
        }
        let k = self.rng.choice(pool.len());
        self.agents[i].actions[ai].aim = pool[k as usize] as i32;
        true
    }

    /// The way from `i` to its action's target, and how long it is.
    fn way_to_aim(&self, i: usize, ai: usize) -> (f32, f32, f32) {
        let (a, o) = (&self.agents[i], &self.agents[self.agents[i].actions[ai].aim as usize]);
        let (dx, dy) = (o.x - a.x, o.y - a.y);
        (dx, dy, (dx * dx + dy * dy).sqrt())
    }

    fn fly(&mut self, i: usize, dx: f32, dy: f32, share: f32) {
        let a = &mut self.agents[i];
        (a.x, a.y) = clamp_world(a.x + dx * share, a.y + dy * share, a.inset);
    }

    /// `make_swoop`: one tick of the flight. `anim` is what is left of the clip
    /// on this tick.
    fn swoop(&mut self, i: usize, ai: usize) {
        self.agents[i].charging = true;
        let (dx, dy, d) = self.way_to_aim(i, ai);
        if d <= SWOOP_REACH {
            let strikes_at = self.ticks + self.in_ticks(SWOOP_STRIKE);
            let act = &mut self.agents[i].actions[ai];
            act.reached = true;
            if act.clip != Clip::Out {
                act.clip = Clip::Out;
                act.anim = act.clips[act.variant].1;
                act.strikes_at = strikes_at;
            }
        } else {
            let act = &self.agents[i].actions[ai];
            let mult = act.amount * if act.anim > SWOOP_FAST { 1.0 } else { 2.0 };
            self.fly(i, dx, dy, self.agents[i].speed() * mult * self.dt / d);
        }
        self.swoop_strike(i, ai);
    }

    /// `swoop_land`: one tick of the landing, down to where the bodies touch.
    fn swoop_land(&mut self, i: usize, ai: usize) {
        self.agents[i].charging = true;
        let (dx, dy, d) = self.way_to_aim(i, ai);
        let act = &self.agents[i].actions[ai];
        let gap = d - (self.agents[i].body + self.agents[act.aim as usize].body);
        if gap > SWOOP_TOUCH {
            let left = (act.strikes_at - self.ticks) as f32 * self.dt;
            let speed = act.landing.unwrap_or(gap / left.max(0.01));
            self.agents[i].actions[ai].landing = Some(speed);
            self.fly(i, dx, dy, speed * self.dt / d);
        }
        self.swoop_strike(i, ai);
    }

    /// `swoop_strike`: the landing clip's one event.
    fn swoop_strike(&mut self, i: usize, ai: usize) {
        let act = &mut self.agents[i].actions[ai];
        if act.strikes_at == 0 || self.ticks < act.strikes_at {
            return;
        }
        act.strikes_at = 0;
        let (aim, damage, magical) = (act.aim as usize, act.damage, act.magical);
        if self.living(aim) {
            self.hit(self.agents[i].team, aim, damage, magical, i as i32);
        }
    }

    /// The tick of a Swoop's first half: the flight beside the first clip, and
    /// on to the landing once both are over.
    fn tick_swoop(&mut self, i: usize, ai: usize) {
        let over = self.agents[i].actions[ai].anim <= 0.0;
        if over {
            self.agents[i].actions[ai].clip = Clip::Loop;
        }
        self.swoop(i, ai);
        let act = &mut self.agents[i].actions[ai];
        if over && act.reached {
            // Its target has gone too far again: it ends in the air.
            let ends = act.anim <= 0.0;
            act.phase = if ends { Phase::Gate } else { Phase::RecoveryAnim };
            if !ends {
                self.swoop_land(i, ai);
            }
        }
    }

    /// `Action.flying`: a bird whose cast is over or was broken off is down, and
    /// so is a unit that was about to blink.
    #[inline]
    fn touch_down(&mut self, i: usize) {
        if self.agents[i].aloft
            && self.agents[i].thrown < 0
            && !self.agents[i].actions.iter().any(|a| match a.kind {
                K_SWOOP => a.phase.guarded(),
                K_BLINK => a.phase == Phase::AttackAnim,
                _ => false,
            })
        {
            self.agents[i].aloft = false;
        }
    }

    /// `Action.cancel` (`OnAbort`): a cast stopped before it was paid for
    /// costs neither mana nor cooldown.
    fn cancel(&mut self, i: usize, ai: usize) {
        let act = &mut self.agents[i].actions[ai];
        let stopped = act.phase == Phase::AttackAnim && !act.pays_at_start();
        if stopped {
            act.cooldown_left = 0.0;
        }
        act.phase = Phase::Gate;
        act.anim = 0.0;
        if stopped && act.kind == K_SPIRIT_LINK {
            self.leave_link_group(i);
        }
    }

    fn cancel_all(&mut self, i: usize) {
        for ai in 0..self.agents[i].actions.len() {
            self.cancel(i, ai);
        }
    }

    /// Mirrors `Battle.swallow`: the unit in a Plant's mouth does nothing and
    /// nobody goes for it.
    fn swallow(&mut self, i: usize, prey: usize) {
        self.agents[i].prey = prey as i32;
        self.agents[prey].swallowed = true;
        self.agents[prey].vx = 0.0;
        self.agents[prey].vy = 0.0;
        self.stop_walking(prey);
        self.cancel_all(prey);
    }

    /// `BT.Devour.OnChannel` and `sim.unit_skills.make_devour`: a bite, and the
    /// last clip once the prey is dead.
    fn bite(&mut self, i: usize, ai: usize) {
        let prey = self.agents[i].prey as usize;
        let held = |s: &Self| s.agents[prey].swallowed && s.living(prey);
        if held(self) {
            let act = &self.agents[i].actions[ai];
            let damage = act.radius * self.agents[i].fury_mult
                + act.damage / 100.0 * self.agents[prey].max_hp();
            self.hit(self.agents[i].team, prey, damage, true, i as i32);
        }
        let on = held(self);
        let act = &mut self.agents[i].actions[ai];
        if on {
            act.anim = BITE_EVERY;
            return;
        }
        act.aim = -1;
        act.phase = Phase::RecoveryAnim;
        act.anim = act.amount;
        self.agents[i].prey = -1;
    }

    /// A Plant whose cast was broken off lets go.
    #[inline]
    fn open_mouth(&mut self, i: usize) {
        if self.agents[i].prey >= 0 && !self.agents[i].actions.iter().any(|a| a.phase.holds_prey())
        {
            self.let_out(i);
        }
    }

    /// Mirrors `Battle.let_out`: a Plant that is stopped gives back a unit that
    /// still lives.
    fn let_out(&mut self, i: usize) {
        let prey = std::mem::replace(&mut self.agents[i].prey, -1) as usize;
        if !self.agents[prey].swallowed || !self.living(prey) {
            return;
        }
        let (mut x, mut y) = (self.agents[i].x, self.agents[i].y);
        if self.living(i) {
            (x, y) = self.free_place(prey, x, y);
        }
        let a = &mut self.agents[prey];
        (a.x, a.y) = clamp_world(x, y, a.inset);
        a.swallowed = false;
        for act in &mut a.actions {
            act.followed_at = -2;
        }
    }

    /// `Battle.free_place`: the nearest place where the unit's body is free of
    /// everybody's.
    fn free_place(&self, i: usize, x: f32, y: f32) -> (f32, f32) {
        let body = self.agents[i].body;
        closest_cell(x, y, |px, py| {
            self.agents.iter().enumerate().all(|(j, o)| {
                j == i
                    || !o.stands()
                    || o.flung
                    || (o.x - px).powi(2) + (o.y - py).powi(2) > (body + o.body).powi(2)
            })
        })
    }

    /// `sim.unit_skills.can_toss`.
    fn can_toss(&self, i: usize, ai: usize, j: usize) -> bool {
        let (a, o) = (&self.agents[i], &self.agents[j]);
        let ally = a.actions[ai].count != 0;
        j != i
            && (o.team == a.team) == ally
            && o.alive()
            && o.throwable
            && o.kb.is_none()
            && o.toss < 0
    }

    /// `sim.unit_skills.toss_ready`.
    fn toss_ready(&mut self, i: usize, ai: usize) -> bool {
        let team = self.agents[i].team;
        if !(0..self.agents.len()).any(|j| self.agents[j].team != team && self.living(j)) {
            return false;
        }
        let free = |j: usize| self.can_toss(i, ai, j) && self.agents[j].thrown < 0;
        let aim = self.agents[i].actions[ai].aim;
        if aim >= 0 && free(aim as usize) && self.in_range(i, ai, aim as usize) {
            return true;
        }
        let j = self.nearest(i, |&j| free(j));
        if j < 0 || !self.in_range(i, ai, j as usize) {
            return false;
        }
        self.agents[i].actions[ai].aim = j;
        true
    }

    /// `sim.unit_skills.toss_start`.
    fn toss_start(&mut self, i: usize, ai: usize) {
        let act = &self.agents[i].actions[ai];
        let unit = act.aim as usize;
        let toss = Toss {
            by: i,
            unit,
            location: act.scope,
            radius: act.radius,
            damage: act.damage,
            hand: (act.armor_pct, act.armor_flat),
            catch_at: self.ticks + self.in_ticks(act.duration),
            caught: false,
            foe: -1,
            place: (0.0, 0.0),
            dx: 0.0,
            dy: 0.0,
            speed: 0.0,
            slow: 0.0,
            moves_at: 0,
            lands_at: 0,
            ends_at: 0,
        };
        let k = self.tosses.len() as i32;
        self.tosses.push(toss);
        self.agents[i].toss = k;
        self.agents[unit].thrown = k;
        self.agents[unit].vx = 0.0;
        self.agents[unit].vy = 0.0;
        self.agents[unit].intent_follow = false;
        self.stop_walking(unit);
        self.cancel_all(unit);
    }

    /// `sim.unit_skills.toss_still`.
    fn toss_still(&mut self, i: usize, ai: usize) -> bool {
        let k = self.agents[i].toss;
        if k < 0 {
            return false;
        }
        let toss = self.tosses[k as usize];
        if self.agents[toss.unit].thrown != k {
            return false;
        }
        if toss.caught {
            return true;
        }
        if !self.can_toss(i, ai, toss.unit) {
            return false;
        }
        if self.ticks >= toss.catch_at {
            self.catch(k as usize);
        }
        true
    }

    /// A uniform pick among the enemies of a thrown unit that can be gone for.
    fn toss_foe(&mut self, unit: usize) -> Option<usize> {
        let team = self.agents[unit].team;
        let pool: Vec<usize> = (0..self.agents.len())
            .filter(|&j| self.agents[j].team != team && self.alive(j))
            .collect();
        if pool.is_empty() {
            return None;
        }
        Some(pool[self.rng.choice(pool.len())])
    }

    /// Mirrors `Battle.catch`: the unit is off the ground, and where it will be
    /// thrown is drawn.
    fn catch(&mut self, k: usize) {
        self.tosses[k].caught = true;
        let Toss { by, unit, location, radius, .. } = self.tosses[k];
        self.agents[unit].swallowed = true;
        self.agents[unit].aloft = true;
        if location == TOSS_ENEMY {
            let mut foe = self.toss_foe(unit);
            if foe.is_none() {
                let team = self.agents[unit].team;
                let left: Vec<usize> = (0..self.agents.len())
                    .filter(|&j| self.agents[j].team != team && self.living(j))
                    .collect();
                if !left.is_empty() {
                    foe = Some(left[self.rng.choice(left.len())]);
                }
            }
            self.tosses[k].foe = foe.map_or(-1, |j| j as i32);
        } else if location == TOSS_RANDOM {
            let (col, row) = (self.rng.choice(TOSS_ROOM.0), self.rng.choice(TOSS_ROOM.1));
            let x = ((col as f64 + self.rng.random()) * CELL as f64) as f32;
            let y = ((row as f64 + self.rng.random()) * CELL as f64) as f32;
            let (bx, by) = (self.agents[by].x, self.agents[by].y);
            let (dx, dy) = (x - bx, y - by);
            let share = (radius / (dx * dx + dy * dy).sqrt().max(1e-3)).min(1.0);
            self.tosses[k].place = (bx + dx * share, by + dy * share);
        }
    }

    /// Mirrors `Battle.launch`: the unit leaves the hand, or goes through the
    /// portal.
    fn launch(&mut self, k: usize) {
        let Toss { by, unit, location, hand, .. } = self.tosses[k];
        if location == TOSS_ENEMY
            && (self.tosses[k].foe < 0 || !self.alive(self.tosses[k].foe as usize))
        {
            if let Some(j) = self.toss_foe(unit) {
                self.tosses[k].foe = j as i32;
            }
            if self.tosses[k].foe < 0 {
                self.drop_toss(by);
                return;
            }
        }
        self.agents[by].toss = -1;
        self.agents[unit].flung = true;
        let (bx, by_, inset) = (self.agents[by].x, self.agents[by].y, self.agents[unit].inset);
        if location == TOSS_PORTAL {
            let (w, h) = ROOM_SIZE;
            let side = if bx < w / 2.0 { 1.0 } else { -1.0 };
            let up = PORTAL_SHARE * (2.0 * self.rng.random() - 1.0) as f32;
            let at = clamp_world(w * (0.5 + side * PORTAL_SHARE), h * (0.5 - up), inset);
            (self.agents[unit].x, self.agents[unit].y) = at;
            self.tosses[k].lands_at = self.ticks + self.in_ticks(PORTAL_WAIT);
            return;
        }
        let (x, y) = if location == TOSS_ENEMY {
            let o = &self.agents[self.tosses[k].foe as usize];
            (o.x, o.y)
        } else {
            self.tosses[k].place
        };
        let across = if x >= bx { hand.0 } else { -hand.0 };
        let a = &mut self.agents[unit];
        (a.x, a.y) = clamp_world(bx + across, by_ - hand.1, inset);
        a.swallowed = false;
        let (dx, dy) = (x - a.x, y - a.y);
        let d = (dx * dx + dy * dy).sqrt().max(1e-3);
        let toss = &mut self.tosses[k];
        (toss.dx, toss.dy) = (dx / d, dy / d);
        (toss.speed, toss.slow) = (TOSS_SPEED, TOSS_SLOW / d);
    }

    /// Mirrors `Battle.fly_on`: one tick of a throw, up to where the unit gets
    /// up.
    fn fly_on(&mut self, i: usize) {
        let k = self.agents[i].thrown as usize;
        let (dt, now) = (self.dt, self.ticks);
        let (into, out, touch) = self.agents[i].flight;
        let mut toss = self.tosses[k];
        if toss.location == TOSS_PORTAL {
            if toss.ends_at == 0 {
                if now >= toss.lands_at {
                    self.agents[i].swallowed = false;
                    self.agents[i].aloft = false;
                    self.tosses[k].ends_at = now + self.in_ticks(out.max(PORTAL_DOWN));
                    let team = self.agents[toss.by].team;
                    self.hit(team, i, toss.damage, true, toss.by as i32);
                }
                return;
            }
        } else {
            if toss.moves_at == 0 {
                toss.moves_at = now + (into / dt + 1e-3) as i32 + 2;
                self.tosses[k] = toss;
            }
            if now < toss.moves_at {
                return;
            }
            if toss.speed > 0.0 {
                let a = &mut self.agents[i];
                let (nx, ny) =
                    (a.x + toss.dx * toss.speed * dt, a.y + toss.dy * toss.speed * dt);
                (a.x, a.y) = clamp_world(nx, ny, a.inset);
                toss.speed -= toss.slow * dt;
                let blocked = (a.x - nx).abs() > 1e-3 || (a.y - ny).abs() > 1e-3;
                if toss.speed <= TOSS_SLACK || blocked {
                    toss.speed = 0.0;
                }
            }
            if toss.ends_at == 0 && toss.speed <= TOSS_FALL + TOSS_SLACK {
                toss.ends_at = now + self.in_ticks(out);
                toss.lands_at =
                    if touch >= 0.0 { now + self.in_ticks(touch) } else { toss.ends_at };
            }
            self.tosses[k] = toss;
            if toss.ends_at == 0 {
                return;
            }
            if self.agents[i].aloft && now >= toss.lands_at {
                self.agents[i].aloft = false;
                if toss.location == TOSS_ENEMY {
                    let landing = Landing {
                        due: now + self.in_ticks(TOSS_BLOW),
                        unit: i,
                        x: self.agents[i].x,
                        y: self.agents[i].y,
                        radius: toss.radius,
                        damage: toss.damage,
                    };
                    self.landings.push(landing);
                }
            }
        }
        if toss.speed > 0.0 || now < toss.ends_at {
            return;
        }
        let (x, y) = self.free_place(i, self.agents[i].x, self.agents[i].y);
        let a = &mut self.agents[i];
        (a.x, a.y) = clamp_world(x, y, a.inset);
        self.let_go(i);
    }

    /// Mirrors `Battle._blow`.
    fn blow(&mut self, landing: Landing) {
        let a = &self.agents[landing.unit];
        let team = a.team;
        let damage =
            if landing.damage < 0.0 { a.damage_now() * a.fury_mult } else { landing.damage };
        for j in (0..self.agents.len()).rev() {
            let o = &self.agents[j];
            if o.team != team
                && o.alive()
                && (o.x - landing.x).powi(2) + (o.y - landing.y).powi(2)
                    <= (landing.radius + o.body).powi(2)
            {
                self.hit(team, j, damage, true, landing.unit as i32);
            }
        }
    }

    /// Mirrors `Battle.blow_up`.
    fn blow_up(&mut self, mine: Mine) {
        let team = self.agents[mine.unit].team;
        let reach = mine.radius + self.agents[mine.unit].body;
        let by = self.agents[mine.by].team;
        for j in (0..self.agents.len()).rev() {
            let o = &self.agents[j];
            if o.team == team
                && o.alive()
                && (o.x - mine.x).powi(2) + (o.y - mine.y).powi(2)
                    <= (reach + o.body / 2.0).powi(2)
            {
                self.hit(by, j, mine.damage, true, mine.by as i32);
            }
        }
    }

    /// Mirrors `Battle.frighten`.
    fn frighten(&mut self, i: usize, seconds: f32) {
        let team = self.agents[i].team;
        let foes: Vec<usize> = (0..self.agents.len())
            .filter(|&j| self.agents[j].team != team && self.alive(j))
            .collect();
        if !foes.is_empty() {
            let j = foes[self.rng.choice(foes.len())];
            self.afflict(j, S_PANIC, seconds);
        }
    }

    /// Mirrors `Battle.strike_random`.
    fn strike_random(&mut self, i: usize, damage: f32) {
        let team = self.agents[i].team;
        let foes: Vec<usize> = (0..self.agents.len())
            .filter(|&j| self.agents[j].team != team && self.alive(j))
            .collect();
        if !foes.is_empty() {
            let target = foes[self.rng.choice(foes.len())];
            let due = self.ticks + self.in_ticks(STRIKE_TIME);
            self.strikes.push(Strike { due, target, caster: i, damage, lightning: false });
        }
    }

    /// Mirrors `Battle.drop`: a throw broken off before it is made.
    fn drop_toss(&mut self, i: usize) {
        let k = std::mem::replace(&mut self.agents[i].toss, -1);
        let Toss { unit, caught, .. } = self.tosses[k as usize];
        if self.agents[unit].thrown == k {
            if caught {
                self.agents[unit].swallowed = false;
                self.agents[unit].aloft = false;
            }
            self.let_go(unit);
        }
    }

    /// Mirrors `Battle.let_go`: a thrown unit is its own again.
    fn let_go(&mut self, i: usize) {
        let a = &mut self.agents[i];
        a.thrown = -1;
        a.flung = false;
        for act in &mut a.actions {
            act.followed_at = -2;
        }
    }

    /// What `Battle.step` looks at once a unit's tree has run: a cast that was
    /// broken off lets go of whom it held, and a thrown unit flies on.
    #[inline]
    fn after_turn(&mut self, i: usize) {
        self.open_mouth(i);
        if self.agents[i].toss >= 0
            && !self.agents[i]
                .actions
                .iter()
                .any(|a| a.kind == K_TOSS && a.phase == Phase::AttackAnim)
        {
            self.drop_toss(i);
        }
        if self.agents[i].flung {
            self.fly_on(i);
        } else {
            self.touch_down(i);
        }
    }

    /// Mirrors `Battle.can_answer`.
    fn can_answer(&self, i: usize, ai: usize) -> bool {
        let a = &self.agents[i];
        let held: f32 = a.actions.iter().map(|x| x.reserved()).sum();
        a.hp > 0.0
            && a.actions[ai].cooldown_left <= 0.0
            && a.mana - held >= a.actions[ai].mana_cost - MANA_TIE
            && !a.has(S_STUN)
            && !a.spawning
            && !a.swallowed
            && a.kb.is_none()
            && !a.cant_cast()
    }

    /// Mirrors `Battle.try_blink`.
    fn try_blink(&mut self, i: usize, ai: usize) {
        if self.can_answer(i, ai) {
            self.agents[i].actions[ai].struck = true;
        }
    }

    /// Mirrors `Battle.jump_back`, from the enemy `foe`.
    fn jump_back(&mut self, i: usize, ai: usize, foe: usize) {
        let (x, y) = (self.agents[foe].x, self.agents[foe].y);
        self.push(i, x, y, JUMP_BACK_SPEED, JUMP_BACK_ACCEL);
        let a = &mut self.agents[i];
        let act = &mut a.actions[ai];
        act.struck = false;
        act.cooldown_left = act.cooldown;
        a.mana = (a.mana - act.mana_cost).max(0.0);
        self.fire_on_cast(i, Cast::Action(ai));
    }

    /// Mirrors `Battle.blink_place`.
    fn blink_place(&mut self, i: usize, onto: bool) -> (f32, f32) {
        let a = &self.agents[i];
        let (x, y, team, body, reach) = (a.x, a.y, a.team, a.body, a.reach());
        if onto {
            let (mut far, mut most) = (None, -1.0);
            for o in &self.agents {
                let d = (o.x - x).powi(2) + (o.y - y).powi(2);
                if o.team != team && o.alive() && d > most {
                    (far, most) = (Some((o.x, o.y)), d);
                }
            }
            if let Some(place) = far {
                return place;
            }
        }
        let place = closest_cell(x, y, |px, py| {
            self.agents.iter().enumerate().all(|(j, o)| {
                let apart = body + if o.team == team { o.body } else { reach };
                j == i
                    || !o.stands()
                    || o.flung
                    || (o.x - px).powi(2) + (o.y - py).powi(2) > apart.powi(2)
            })
        });
        if place != (x, y) {
            return place;
        }
        let across = self.rng.random();
        let (x, y) = anywhere(across, self.rng.random());
        self.free_place(i, x, y)
    }

    /// `sim.unit_skills.blink_pick`.
    fn blink_pick(&mut self, i: usize, ai: usize) {
        let pushes = self.agents[i].actions[ai].count != 0;
        let place = self.blink_place(i, pushes);
        let due = self.ticks + self.in_ticks(PULSE_TIME);
        let a = &mut self.agents[i];
        let act = &mut a.actions[ai];
        act.place = Some(place);
        act.picks_at = 0;
        let (radius, duration) = (act.radius, act.duration);
        self.pulses.push(Pulse { due, by: i, x: a.x, y: a.y, radius, duration, pushes });
    }

    /// `sim.unit_skills.make_blink`: the unit is where it goes, and looks for a new
    /// path at once.
    fn blink(&mut self, i: usize, ai: usize) {
        if self.agents[i].actions[ai].place.is_none() {
            self.blink_pick(i, ai);
        }
        let a = &mut self.agents[i];
        if let Some((x, y)) = a.actions[ai].place.take() {
            (a.x, a.y) = clamp_world(x, y, a.inset);
        }
        a.aloft = false;
        a.target = -1;
        self.stop_walking(i);
        for act in &mut self.agents[i].actions {
            act.followed_at = -2;
        }
    }

    /// Mirrors `Battle._pulse`.
    fn pulse(&mut self, pulse: Pulse) {
        let i = pulse.by;
        let (team, body) = (self.agents[i].team, self.agents[i].body);
        if !pulse.pushes {
            for j in 0..self.agents.len() {
                let o = &self.agents[j];
                if o.team != team
                    && o.present()
                    && (o.x - pulse.x).powi(2) + (o.y - pulse.y).powi(2)
                        <= (pulse.radius + body + o.body / 2.0).powi(2)
                {
                    self.afflict(j, S_STUN, pulse.duration);
                }
            }
            return;
        }
        let damage = self.agents[i].damage_now() * self.agents[i].fury_mult;
        for (own, radius) in [(true, body), (false, pulse.radius)] {
            for j in 0..self.agents.len() {
                let o = &self.agents[j];
                if j == i
                    || (o.team == team) != own
                    || !self.living(j)
                    || o.inert
                    || !self.near(i, j, radius + body + o.body / 2.0)
                {
                    continue;
                }
                if !own {
                    self.hit(team, j, damage, true, i as i32);
                }
                let (mut x, mut y) = (self.agents[i].x, self.agents[i].y);
                if self.near(i, j, SAME_PLACE) {
                    x += (0.5 - self.rng.random()) as f32;
                    y += (0.5 - self.rng.random()) as f32;
                }
                let slow = PULSE_PUSH.1 * self.agents[j].sustain;
                self.push(j, x, y, PULSE_PUSH.0, slow);
            }
        }
    }

    /// `Battle.push`: directly away from a point, slowing down by `accel`,
    /// which is negative. One that is thrown flies on.
    fn push(&mut self, tgt: usize, from_x: f32, from_y: f32, speed: f32, accel: f32) {
        if self.agents[tgt].flung {
            return;
        }
        let (dx, dy) = (self.agents[tgt].x - from_x, self.agents[tgt].y - from_y);
        let d = (dx * dx + dy * dy).sqrt().max(1e-6);
        self.agents[tgt].kb = Some((dx / d, dy / d, speed, accel));
    }

    /// `Battle.push_away`: unit `i` has just come out and pushes away everybody it
    /// touches, first of its own side and then of the other.
    fn push_away(&mut self, i: usize) {
        let (team, body) = (self.agents[i].team, self.agents[i].body);
        for own in [true, false] {
            for j in 0..self.agents.len() {
                let o = &self.agents[j];
                if j == i
                    || (o.team == team) != own
                    || !o.stands()
                    || !self.near(i, j, body + o.body)
                {
                    continue;
                }
                let (mut x, mut y) = (self.agents[i].x, self.agents[i].y);
                if self.near(i, j, SAME_PLACE) {
                    x += (0.5 - self.rng.random()) as f32;
                    y += (0.5 - self.rng.random()) as f32;
                }
                let slow = LANDING_PUSH.1 * self.agents[j].sustain;
                self.push(j, x, y, LANDING_PUSH.0, slow);
            }
        }
    }

    /// `Battle._slide`: one tick of a push, which a wall ends.
    fn slide(&mut self, i: usize) {
        let Some((ux, uy, speed, accel)) = self.agents[i].kb else { return };
        let (nx, ny) =
            (self.agents[i].x + ux * speed * self.dt, self.agents[i].y + uy * speed * self.dt);
        let (cx, cy) = clamp_world(nx, ny, self.agents[i].inset);
        self.agents[i].x = cx;
        self.agents[i].y = cy;
        let speed = speed + accel * self.dt;
        let over = (cx - nx).abs() > 1e-3 || (cy - ny).abs() > 1e-3 || speed <= 0.0;
        self.agents[i].kb = if over { None } else { Some((ux, uy, speed, accel)) };
    }

    // ---------------------------------------------------------------------
    // Agent-level passives.
    //
    // Every one of these consumes randomness where the oracle consumes it, so
    // the placement matters as much as the arithmetic: `fire_on_attack` runs
    // after mitigation is computed and before the damage lands, `fire_on_damaged`
    // at the very end of `hit`, `fire_on_cast` right after the effect resolves,
    // and `process_deaths` once, after the whole per-agent loop.

    /// The gate both damage hooks share, plus the chance roll.
    ///
    /// `(damage.type & skill.damageType) == skill.damageType` is a subset test,
    /// so an absent mask matches everything; `Secondary` never triggers a
    /// passive, which is what keeps splash from doubling every on-hit effect.
    #[inline]
    fn passive_gate(&mut self, p: &Passive, dtype: i32) -> bool {
        if p.damage_mask != 0 && (dtype & p.damage_mask) != p.damage_mask {
            return false;
        }
        if dtype & DT_SECONDARY != 0 {
            return false;
        }
        p.chance >= 100.0 || (self.rng.random() as f32) * 100.0 < p.chance
    }

    /// `Battle.passive_key`: a mutation is one source for its whole side.
    fn passive_key(&self, i: usize, hook: usize, k: usize, p: &Passive) -> i32 {
        if p.place > 0 {
            MUTATION_KEYS + self.agents[i].team * MUTATION_SIDE + p.place
        } else {
            source_key(i, hook, k)
        }
    }

    /// `Battle.holds`.
    fn holds(&self, i: usize, source: i32) -> bool {
        self.agents[i].buffs.iter().any(|b| b.source == source && b.remaining > 0.0)
    }

    /// `Battle.add_stat_buff`, with its stack rule. False when status evasion
    /// turned the status away.
    fn add_stats(
        &mut self,
        i: usize,
        duration: f32,
        stats: &[(i32, f32, bool)],
        source: i32,
        stack: i32,
    ) -> bool {
        if duration <= 0.0 || stats.is_empty() {
            return true;
        }
        let running = if source >= 0 && stack != STACK_CREATE_NEW {
            self.agents[i].buffs.iter().position(|b| b.source == source && b.remaining > 0.0)
        } else {
            None
        };
        if running.is_some() && stack == STACK_NONE {
            return true;
        }
        let q = match running {
            Some(k) => {
                let b = &self.agents[i].buffs[k];
                quality(&b.stats[..b.nstats])
            }
            None => quality(stats),
        };
        if self.resists(i, q) {
            return false;
        }
        if let Some(k) = running {
            let b = &mut self.agents[i].buffs[k];
            b.remaining = b.remaining.max(duration);
        } else {
            let mut b = Buff::from_stats(duration, stats);
            b.source = source;
            self.agents[i].gain_buff(b);
        }
        true
    }

    /// The end of `add_stats` under ProlongDuration, once the status has got
    /// past the status evasion.
    fn prolong_stats(&mut self, i: usize, duration: f32, stats: &[(i32, f32, bool)], source: i32) {
        let a = &mut self.agents[i];
        if let Some(b) = a.buffs.iter_mut().find(|b| b.source == source && b.remaining > 0.0) {
            b.remaining = b.remaining.max(duration);
        } else {
            let mut b = Buff::from_stats(duration, stats);
            b.source = source;
            a.gain_buff(b);
        }
    }

    fn add_stat_buff(&mut self, i: usize, duration: f32, p: &Passive, source: i32, stack: i32) {
        self.add_stats(i, duration, &p.stats[..p.nstats], source, stack);
    }

    /// `C_StatusEvasionSkill.OnStatusConfirm`, once per source, as
    /// `Battle.resists` has it: Mechanics is never turned away, a source whose
    /// mask misses the status does not roll, and the first that rejects it
    /// settles it.
    fn resists(&mut self, i: usize, q: i32) -> bool {
        if q & Q_MECHANICS != 0 || self.agents[i].status_evasions.is_empty() {
            return false;
        }
        for k in 0..self.agents[i].status_evasions.len() {
            let (chance, mask) = self.agents[i].status_evasions[k];
            if mask & q == 0 {
                continue;
            }
            if (self.rng.random() as f32) * 100.0 < chance {
                return true;
            }
        }
        false
    }

    /// A control status (stun, silence, panic), Negative: `Battle.afflict`.
    fn afflict(&mut self, i: usize, status: usize, seconds: f32) {
        if seconds <= 0.0 {
            return;
        }
        if self.resists(i, Q_NEGATIVE) {
            return;
        }
        self.agents[i].apply_status(status, seconds);
    }

    /// `C_PassiveSkill.OnDamageCreated`, for the unit that dealt the damage.
    fn fire_on_attack(&mut self, attacker: usize, tgt: usize, dtype: i32) {
        for k in 0..self.agents[attacker].on_attack.len() {
            let p = self.agents[attacker].on_attack[k].clone();
            // A heal sets off only what asks for one.
            if dtype & DT_HEAL != 0 && p.damage_mask == 0 || !self.passive_gate(&p, dtype) {
                continue;
            }
            match p.kind {
                P_BUFF_ATTACK => {
                    // `castTarget` picks which end of the damage it lands on.
                    let who = if p.cast_source { attacker } else { tgt };
                    let source = self.passive_key(attacker, 1, k, &p);
                    let mut p = p;
                    if dtype & DT_HEAL_CLASS_SKILL != 0 && dtype & DT_HEAL == 0 {
                        // PlagueAntiHeal: the bonus turns round.
                        p.stats[..p.nstats].iter_mut().for_each(|s| s.1 = -s.1);
                    }
                    self.add_stat_buff(who, p.duration, &p, source, p.amount2 as i32);
                }
                P_FEARSOME => self.afflict(tgt, S_PANIC, p.duration),
                P_MINE if dtype & DT_PHYSICAL != 0 => {
                    if !self.resists(tgt, Q_NEGATIVE) && self.agents[tgt].mine.is_none() {
                        self.agents[tgt].mine = Some((p.radius, p.amount, attacker));
                    }
                }
                P_PASSIVE_STUN => self.afflict(tgt, S_STUN, p.duration),
                P_MANA_BREAK => {
                    self.agents[tgt].mana = (self.agents[tgt].mana - p.amount).max(0.0);
                }
                _ => {}
            }
        }
    }

    /// `C_DamageReactionSkill`: the reaction lands on whoever hit this unit.
    fn fire_on_damaged(&mut self, victim: usize, attacker: usize, dtype: i32) {
        if self.agents[attacker].hp <= 0.0 {
            return;
        }
        for k in 0..self.agents[victim].on_damaged.len() {
            let p = self.agents[victim].on_damaged[k].clone();
            if !self.passive_gate(&p, dtype) {
                continue;
            }
            match p.kind {
                P_CRAGGY => {
                    let st = if p.status == 2 { S_SILENCE } else { S_STUN };
                    self.afflict(attacker, st, p.duration);
                }
                P_UNTOUCHABLE => {
                    let source = self.passive_key(victim, 5, k, &p);
                    self.add_stat_buff(attacker, p.duration, &p, source, STACK_PROLONG)
                }
                _ => {}
            }
        }
    }

    /// `C_OnSkillCastedSkill.OnSkillCasted`, after a skill's effect resolves.
    fn fire_on_cast(&mut self, i: usize, cast: Cast) {
        for k in 0..self.agents[i].on_cast.len() {
            let p = self.agents[i].on_cast[k].clone();
            match p.kind {
                P_BUFF_ON_CAST => {
                    let source = self.passive_key(i, 2, k, &p);
                    self.add_stat_buff(i, p.duration, &p, source, p.amount2 as i32)
                }
                // `ignoreMulticast`, read before the roll.
                P_MULTICAST
                    if matches!(cast, Cast::Action(k) if self.agents[i].actions[k].mass_taunt()) => {}
                P_MULTICAST => {
                    if p.chance <= 0.0 || (self.rng.random() as f32) * 100.0 >= p.chance {
                        continue;
                    }
                    // `MakeFreeCast`: the shares the row names come back.
                    let a = &mut self.agents[i];
                    let (cost, cooldown, left) = match cast {
                        Cast::Action(k) => {
                            let act = &mut a.actions[k];
                            (act.mana_cost, act.cooldown, &mut act.cooldown_left)
                        }
                        Cast::Punch => {
                            let Some(x) = a.punch.as_mut() else { continue };
                            (x.mana_cost, x.cooldown, &mut x.cooldown_left)
                        }
                        Cast::Cleanse => {
                            let Some(x) = a.cleanse.as_mut() else { continue };
                            (x.mana_cost, x.cooldown, &mut x.cooldown_left)
                        }
                        Cast::Ward => {
                            let Some(x) = a.ward.as_mut() else { continue };
                            (x.mana_cost, x.cooldown, &mut x.cooldown_left)
                        }
                        Cast::Revival => {
                            let Some(x) = a.revival.as_mut() else { continue };
                            (x.mana_cost, x.cooldown, &mut x.cooldown_left)
                        }
                    };
                    *left = (cooldown * (1.0 - p.amount2 / 100.0)).max(0.0);
                    a.mana = (a.mana + cost * p.amount / 100.0).min(a.max_mana);
                }
                P_RANDOM_DAMAGE => self.strike_random(i, p.amount),
                _ => {}
            }
        }
    }

    /// Mirrors `Battle._link_addons`: what CSLinkStatBonus and CSLinkDamage add to
    /// the cast of `i`.
    fn fire_cs_link(&mut self, i: usize, duration: f32, members: &[usize]) {
        for k in 0..self.agents[i].cs_link.len() {
            let p = self.agents[i].cs_link[k].clone();
            let source = self.passive_key(i, 4, k, &p);
            for &m in members {
                if self.agents[m].class_id == p.target_class && self.living(m) {
                    self.add_stat_buff(m, duration, &p, source, STACK_PROLONG);
                }
            }
        }
        if members.len() < 2 {
            return;
        }
        let team = self.agents[i].team;
        for k in 0..self.agents[i].cs_link_damage.len() {
            let (damage, radius) = self.agents[i].cs_link_damage[k];
            let mut foes: Vec<usize> =
                (0..self.agents.len()).rev().filter(|&j| self.agents[j].team != team).collect();
            for &m in members {
                let reach = radius + self.agents[m].body;
                foes.retain(|&j| {
                    if !self.alive(j) {
                        return false;
                    }
                    let near = self.near(m, j, reach + self.agents[j].body / 2.0);
                    if near {
                        self.hit(team, j, damage, true, i as i32);
                    }
                    !near
                });
            }
        }
    }

    /// `Compensation`: a bonus recomputed from the squad, every tick.
    ///
    /// `SetBonus` counts the allies under `healthThreshold` percent of their
    /// maximum and multiplies the row's bonus by that count, so it grows as the
    /// squad is worn down. Held as one buff that is replaced, not stacked.
    fn refresh_standing(&mut self, i: usize) {
        let mut stats: Vec<(i32, f32, bool)> = Vec::new();
        for k in 0..self.agents[i].standing.len() {
            let p = self.agents[i].standing[k].clone();
            if p.kind != P_COMPENSATION {
                continue;
            }
            let team = self.agents[i].team;
            let threshold = p.amount / 100.0;
            let hurt = (0..self.agents.len())
                .filter(|&j| {
                    self.agents[j].team == team
                        && self.agents[j].hp > 0.0
                        && self.agents[j].hp < self.agents[j].max_hp() * threshold
                })
                .count();
            if hurt == 0 {
                continue;
            }
            for &(stat, amount, pct) in p.stats[..p.nstats].iter() {
                stats.push((stat, amount * hurt as f32, pct));
            }
        }
        // `OnValueChanged` removes the old value and applies the new one, and
        // each keeps the share of health, as in `mutations.refresh_standing`.
        let mut b = Buff::from_stats(f32::INFINITY, &stats);
        b.standing = true;
        let same = match self.agents[i].buffs.iter().find(|b| b.standing) {
            Some(old) => old.stats[..old.nstats] == b.stats[..b.nstats],
            None => stats.is_empty(),
        };
        if same {
            return;
        }
        self.agents[i].drop_buffs(|b| b.standing);
        if !stats.is_empty() {
            self.agents[i].gain_buff(b);
        }
    }

    /// The oracle's `_process_deaths`, minus the per-unit on-death skills,
    /// which are still an envelope blocker.
    ///
    /// Resurrection runs first: a unit that comes back never counts as dead, so
    /// nothing keyed off its death should have fired.
    fn process_deaths(&mut self) {
        // A MegaNovice that dies takes its absorbed units with it
        // (`OnSummonDying`), and the oracle handles their deaths in another
        // pass of the same call.
        let mut again = true;
        while again {
            again = false;
            for i in 0..self.agents.len() {
                if self.agents[i].death_handled || self.agents[i].hp > 0.0 {
                    continue;
                }
                self.hatch(i, true); // before anything else
                if self.agents[i].prey >= 0 {
                    self.let_out(i);
                }
                if self.agents[i].toss >= 0 {
                    self.drop_toss(i);
                }
                if self.agents[i].thrown >= 0 {
                    self.let_go(i);
                    self.agents[i].aloft = false;
                }
                self.agents[i].swallowed = false;
                if self.agents[i].resurrect.is_some() && self.try_resurrect(i) {
                    continue;
                }
                self.agents[i].death_handled = true;
                if let Some((radius, damage, by)) = self.agents[i].mine.take() {
                    let due = self.ticks + self.in_ticks(MINE_TIME);
                    let (x, y) = (self.agents[i].x, self.agents[i].y);
                    self.mines.push(Mine { due, unit: i, x, y, radius, damage, by });
                }
                if let Some(seconds) = self.agents[i].meal.as_ref().map(|p| p.radius) {
                    let at = self.ticks + self.in_ticks(seconds);
                    if let Some(meal) = self.meal.as_mut() {
                        meal.due.push(at);
                    }
                }
                if self.agents[i].revival.is_some() {
                    self.fall(i);
                }
                if !self.agents[i].absorbing.is_empty() {
                    let members = std::mem::take(&mut self.agents[i].absorbing);
                    let n = members.len();
                    for (m, &j) in members.iter().enumerate() {
                        let (x, y) = self.around(i, m, n);
                        let a = &mut self.agents[j];
                        a.absorbed = false;
                        a.stash_hp = 0.0;
                        a.hp = 0.0;
                        a.death_handled = false;
                        a.x = x;
                        a.y = y;
                    }
                    again = true;
                }
                if !self.agents[i].on_death.is_empty() {
                    // the oracle runs the unit's own skills first, then the
                    // mutation passives, and both consume randomness
                    self.run_unit_death_skills(i);
                    self.run_death_passives(i);
                }
            }
        }
    }

    /// `Battle.check_meal`: a unit of the squad has become a corpse.
    fn check_meal(&mut self) {
        let squad: Vec<usize> =
            (0..self.agents.len()).filter(|&i| self.agents[i].eats()).collect();
        let n = squad.len() as i32;
        let Some(meal) = self.meal.as_mut() else { return };
        let mut lost = meal.original - n;
        if meal.percentage {
            lost = lost * 100 / meal.original.max(1);
        }
        if n == 0 || (lost as f32) < meal.lost || n as f32 > meal.feeds {
            return;
        }
        meal.fed = n;
        let stats = meal.stats.clone();
        for &i in &squad {
            self.agents[i].eat();
        }
        for stat in stats {
            for &i in &squad {
                self.add_stats(i, MEAL_DURATION, &[stat], -1, STACK_CREATE_NEW);
            }
        }
    }

    /// `ResurrectionChance`: one roll, once, back at `healthValue`.
    fn try_resurrect(&mut self, i: usize) -> bool {
        if self.agents[i].resurrected {
            return false;
        }
        self.check_retreat(i); // at 0 health
        let (chance, value, percentage) = self.agents[i].resurrect.unwrap();
        self.agents[i].resurrected = true;
        if (self.rng.random() as f32) * 100.0 >= chance {
            return false;
        }
        self.agents[i].hp = if percentage {
            self.agents[i].max_hp() * value / 100.0
        } else {
            value
        };
        let blind = self.agents[i].has(S_BLIND);
        self.agents[i].statuses = [0.0; N_STATUS];
        if blind {
            self.new_attack(i);
        }
        self.agents[i].dots.clear();
        if let Some(d) = self.agents[i].deferred.as_mut() {
            d.left = 0;
        }
        self.agents[i].hp > 0.0
    }

    /// `C_BaseOnDeathSkill.OnDeath`, once, after the unit is confirmed dead.
    fn run_death_passives(&mut self, i: usize) {
        for k in 0..self.agents[i].on_death.len() {
            let p = self.agents[i].on_death[k].clone();
            if p.nstats == 0 {
                continue;
            }
            let team = self.agents[i].team;
            let victims: Vec<usize> = match p.kind {
                // OnDeath walks the dead unit's own team, with no radius term.
                P_BUFF_ON_DEATH => (0..self.agents.len())
                    .filter(|&j| self.agents[j].team == team && self.present(j))
                    .collect(),
                // ApplyStatus takes an `enemy`, inside `radius` of the corpse.
                P_STICKY_BLOOD => self.all_around(i, p.radius, team, true, 1.0, 0.5),
                // `C_RevengeSkill.OnDeath`: allies inside `radius` that hold
                // no Revenge bonus yet.
                P_REVENGE => {
                    let mut near = self.all_around(i, p.radius, team, false, 0.5, 1.0);
                    near.retain(|&j| !self.agents[j].revenged);
                    near
                }
                _ => Vec::new(),
            };
            let source = self.passive_key(i, 3, k, &p);
            let (source, stack) = match p.kind {
                P_BUFF_ON_DEATH => (source, p.amount2 as i32),
                P_STICKY_BLOOD => (source, STACK_PROLONG),
                _ => (-1, STACK_CREATE_NEW),
            };
            for j in victims {
                if p.kind == P_REVENGE {
                    self.agents[j].revenged = true;
                }
                self.add_stat_buff(j, p.duration, &p, source, stack);
            }
        }
    }

    /// The per-unit on-death skills, fired from the same death pass.
    ///
    /// The no-radius branch of the damage one picks a living foe with
    /// `random.choice`, which is `_randbelow(len)` -- getrandbits, not a float
    /// -- so the core needs CPython's rejection loop to keep the stream aligned.
    fn run_unit_death_skills(&mut self, i: usize) {
        for k in 0..self.agents[i].on_death.len() {
            let p = self.agents[i].on_death[k].clone();
            match p.kind {
                P_DEATH_DAMAGE => {
                    if p.amount == 0.0 {
                        continue;
                    }
                    let team = self.agents[i].team;
                    if p.radius > 0.0 {
                        // `run_death_effects`: whose body counts whole.
                        let (own, other) = if p.flag { (1.0, 0.5) } else { (0.5, 1.0) };
                        for j in self.around_unit(i, p.radius, team, true, own, other) {
                            self.hit(team, j, p.amount, false, -1);
                        }
                    } else {
                        let foes: Vec<usize> = (0..self.agents.len())
                            .filter(|&j| self.agents[j].team != team && self.alive(j))
                            .collect();
                        if !foes.is_empty() {
                            let pick = foes[self.rng.choice(foes.len())];
                            self.hit(team, pick, p.amount, false, -1);
                        }
                    }
                }
                P_DEATH_SUMMON => {
                    self.turn_into(i, p.target_class, p.amount as i32);
                }
                _ => {}
            }
        }
    }

    /// ModifyDamage: a flat or percentage addition to one damage type, and what an
    /// ImprovedSciCast adds to magic.
    #[inline]
    fn damage_bonus(&self, attacker: usize, mut raw: f32, dtype: i32) -> f32 {
        if dtype & DT_REFLECTED != 0 {
            return raw; // a copy of a damage that has it
        }
        for &(mask, amount, percentage) in &self.agents[attacker].damage_bonus {
            if mask != 0 && (dtype & mask) != mask {
                continue;
            }
            raw = if percentage { raw * (1.0 + amount / 100.0) } else { raw + amount };
        }
        if dtype & DT_MAGICAL != 0 {
            raw *= self.agents[attacker].buff_fold(ST_MAGIC_DAMAGE).0;
        }
        raw.max(0.0)
    }

    /// Mirrors `Battle.give_back`: what a Reflection does with a Physical blow.
    fn give_back(&mut self, tgt: usize, attacker: usize, dealt: f32) {
        if !self.living(attacker) || self.agents[attacker].invulnerable() || self.slips(attacker) {
            return;
        }
        let mut back = dealt * self.agents[tgt].reflect_pct / 100.0;
        if let Some(li) = self.agents[attacker].link {
            if self.links[li].share_pct > 0.0 {
                back -= self.share_out(attacker, li, back);
            }
        }
        let team = self.agents[tgt].team as usize;
        self.damage[team] += self.lose(attacker, back, false);
    }

    /// `C_EvasionSkill.OnTryToEvade`, once per evasion source. Only Physical
    /// damage is evadable, and Secondary or CantBeEvaded never is, so splash
    /// cannot be dodged. A row's `healthThreshold` gates it on the unit being
    /// hurt, which is what `OnHealthChanged` computes.
    fn evaded(&mut self, tgt: usize, attacker: i32, dtype: i32) -> bool {
        if dtype & DT_PHYSICAL == 0 || dtype & (DT_SECONDARY | DT_CANT_BE_EVADED) != 0 {
            return false;
        }
        let max_hp = self.agents[tgt].max_hp();
        let hp_pct = if max_hp > 0.0 {
            100.0 * self.agents[tgt].hp / max_hp
        } else {
            0.0
        };
        for k in 0..self.agents[tgt].evasions.len() {
            let (chance, threshold, jump_back) = self.agents[tgt].evasions[k];
            if threshold < hp_pct {
                continue;
            }
            if (self.rng.random() as f32) * 100.0 >= chance {
                continue;
            }
            if jump_back && attacker >= 0 && self.agents[tgt].kb.is_none() {
                let a = attacker as usize;
                let (ax, ay) = (self.agents[a].x, self.agents[a].y);
                self.push(tgt, ax, ay, JUMP_BACK_SPEED, JUMP_BACK_ACCEL);
            }
            return true;
        }
        false
    }

    /// Mirrors `Battle.hit`, including where it consumes randomness. False if
    /// the damage was evaded.
    fn hit(&mut self, team: i32, tgt: usize, raw: f32, magical: bool, attacker: i32) -> bool {
        let dtype = if magical { DT_MAGICAL } else { DT_PHYSICAL };
        self.hit_typed(team, tgt, raw, magical, attacker, dtype)
    }

    fn hit_typed(
        &mut self,
        team: i32,
        tgt: usize,
        raw: f32,
        magical: bool,
        attacker: i32,
        dtype: i32,
    ) -> bool {
        // `CS_Damage.InflictDamage` takes nothing from an Invulnerable unit.
        if self.agents[tgt].invulnerable() {
            return false;
        }
        let mut raw = raw;
        if attacker >= 0 {
            raw = self.damage_bonus(attacker as usize, raw, dtype);
            self.call_lightning(attacker as usize, tgt, dtype);
        }
        // `C_DodgeSkill.OnTryToEvade`, as `Battle.hit` has it.
        let blow = dtype & DT_PHYSICAL != 0 && dtype & (DT_SECONDARY | DT_CANT_BE_EVADED) == 0;
        if blow {
            for ai in 0..self.agents[tgt].actions.len() {
                if self.agents[tgt].actions[ai].kind == K_DODGE && self.can_answer(tgt, ai) {
                    self.agents[tgt].actions[ai].struck = true;
                    return false;
                }
            }
        }
        if !self.agents[tgt].evasions.is_empty() && self.evaded(tgt, attacker, dtype) {
            return false;
        }
        if dtype & DT_CANT_BE_EVADED == 0 && self.slips(tgt) {
            return false;
        }
        if self.wards_off(tgt, raw, dtype) {
            self.agents[tgt].voided += 1;
            return true;
        }
        // `C_BlockStatus.OnDamage`, as `Battle.hit` has it.
        if self.agents[tgt].block_left > 0
            && raw > 0.0
            && (dtype & self.agents[tgt].block_mask) == dtype
        {
            self.agents[tgt].block_left -= 1;
            self.agents[tgt].voided += 1;
            return true;
        }
        // `C_BlinkAwaySkill.OnPhysicalDamage`, as `Battle.hit` has it.
        if blow {
            for ai in 0..self.agents[tgt].actions.len() {
                let act = &self.agents[tgt].actions[ai];
                if act.kind == K_BLINK && act.count == 0 {
                    self.try_blink(tgt, ai);
                }
            }
        }

        let mut dealt = apply_damage(
            raw,
            self.agents[tgt].armor(),
            self.agents[tgt].resistance_now(),
            magical,
        );

        // The on-attack passives hang off `C_PassiveSkill.OnDamageCreated`,
        // which fires while the damage is being built -- so before it lands,
        // and while the target is still standing.
        if attacker >= 0
            && !self.agents[attacker as usize].on_attack.is_empty()
            && self.agents[tgt].hp > 0.0
        {
            self.fire_on_attack(attacker as usize, tgt, dtype);
        }

        if let Some(li) = self.agents[tgt].link {
            if self.links[li].share_pct > 0.0 {
                dealt -= self.share_out(tgt, li, dealt);
            }
        }

        let victim_hp = self.agents[tgt].hp;
        let lost = self.lose(tgt, dealt, false);
        self.damage[team as usize] += lost;

        if self.agents[tgt].reflect_pct != 0.0
            && attacker >= 0
            && dtype & DT_PHYSICAL != 0
            && dtype & DT_SECONDARY == 0
        {
            self.give_back(tgt, attacker as usize, dealt);
        }
        if attacker >= 0 {
            let a = attacker as usize;
            // `C_VampirismSkill.Addon.OnApply`: a share of the damage capped
            // at what the victim had left, or a flat value for FixedVampirism.
            for k in 0..self.agents[a].vampirisms.len() {
                let (value, percentage, mask) = self.agents[a].vampirisms[k];
                // `C_VampirismSkill.OnDamageCreated`: only damage of the
                // skill's type, and never `Secondary`.
                if dtype & mask != mask || dtype & DT_SECONDARY != 0 {
                    continue;
                }
                let heal = if percentage {
                    (dealt * value / 100.0).min(victim_hp.max(0.0))
                } else {
                    value
                };
                self.receive_heal(a, heal);
            }
            if self.agents[a].fury_per_stack != 0.0
                && dtype & DT_PHYSICAL != 0
                && dtype & DT_SECONDARY == 0
            {
                // FurySwipe: `amount` more flat damage from the next hit on.
                self.agents[a].fury_stacks += 1;
            }
            for k in 0..self.agents[a].knockbacks.len() {
                let (chance, radius, speed, accel, mask) = self.agents[a].knockbacks[k];
                if !self.addon_gate(dtype, mask, chance) {
                    continue;
                }
                let slow = if accel != 0.0 { -accel.abs() } else { -5.0 * speed };
                let (ax, ay) = (self.agents[a].x, self.agents[a].y);
                if radius > 0.0 {
                    // `KnockbackDamageAddon.OnApply` walks the victim's team
                    // when Radius is set.
                    let tteam = self.agents[tgt].team;
                    for o in self.all_around(tgt, radius, tteam, false, 0.0, 1.0) {
                        let s = slow * self.agents[o].sustain;
                        self.push(o, ax, ay, speed, s);
                    }
                } else if self.alive(tgt) {
                    let s = slow * self.agents[tgt].sustain;
                    self.push(tgt, ax, ay, speed, s);
                }
            }
        }
        // `C_DamageReactionSkill` subscribes to the victim's `C_Unit.OnDamage`,
        // so its passives read the damage after it has been applied.
        if !self.agents[tgt].on_damaged.is_empty() && attacker >= 0 {
            let a = attacker as usize;
            if self.agents[a].team != self.agents[tgt].team {
                self.fire_on_damaged(tgt, a, dtype);
            }
        }

        if attacker >= 0 && !self.agents[attacker as usize].explodes.is_empty() {
            self.explode(attacker as usize, tgt, dtype);
        }
        if attacker >= 0 && !self.agents[attacker as usize].aoe_burns.is_empty() {
            self.aoe_burn(attacker as usize, tgt, dtype);
        }
        if attacker >= 0 {
            // `C_PassiveBurnSkill.OnDamageCreated`: the unit's own damage of
            // the row's type burns what it hits.
            let a = attacker as usize;
            for k in 0..self.agents[a].passive_burns.len() {
                let (mask, total, duration, ticks) = self.agents[a].passive_burns[k];
                if dtype & mask == mask && dtype & DT_SECONDARY == 0 {
                    let ateam = self.agents[a].team;
                    self.burn(tgt, attacker, ateam, source_key(a, 1, k), total, duration, ticks);
                }
            }
        }
        true
    }

    #[inline]
    fn in_ticks(&self, seconds: f32) -> i32 {
        ((seconds / self.dt + 0.5) as i32).max(1)
    }

    /// `Battle.burn`: a running burn from the same source is prolonged, a new
    /// one rolls against status evasion.
    #[allow(clippy::too_many_arguments)]
    fn burn(
        &mut self,
        tgt: usize,
        owner: i32,
        team: i32,
        key: i32,
        total: f32,
        duration: f32,
        ticks: i32,
    ) {
        if total <= 0.0 || duration <= 0.0 || ticks <= 0 || !self.living(tgt) {
            return;
        }
        let end = self.ticks + self.in_ticks(duration);
        if let Some(d) = self.agents[tgt].dots.iter_mut().find(|d| d.key == key) {
            d.end = d.end.max(end);
            return;
        }
        if self.resists(tgt, Q_NEGATIVE) {
            return;
        }
        let period = self.in_ticks(duration / ticks as f32);
        self.agents[tgt].dots.push(Dot {
            key,
            team,
            owner,
            damage: total / ticks as f32,
            period,
            due: self.ticks + period,
            end,
            eggs: 0,
            mother: 0,
            template: -1,
        });
    }

    /// `Battle._tick_dots`.
    fn tick_dots(&mut self, i: usize) {
        for k in 0..self.agents[i].dots.len() {
            let d = self.agents[i].dots[k];
            if self.ticks < d.due || d.due > d.end {
                continue;
            }
            self.agents[i].dots[k].due += d.period;
            let owner = if d.owner >= 0 && self.living(d.owner as usize) { d.owner } else { -1 };
            self.hit_typed(d.team, i, d.damage, true, owner, DT_MAGICAL);
            if !self.living(i) {
                return;
            }
        }
        self.hatch(i, false);
        self.agents[i].dots.retain(|d| d.eggs > 0 || (d.key != LEECH_KEY && d.due <= d.end));
    }

    /// `Battle.shoot_leeches`: `count` leeches, each at another enemy drawn at
    /// random, those that carry one already last.
    fn shoot_leeches(&mut self, i: usize, ai: usize) {
        let team = self.agents[i].team;
        let mut left = self.agents[i].actions[ai].count;
        let mut pool: Vec<usize> = (0..self.agents.len())
            .filter(|&j| self.agents[j].team != team && self.alive(j))
            .collect();
        let mut passed = Vec::new();
        let due = self.ticks + self.in_ticks(LEECH_FLIGHT);
        while left > 0 && !pool.is_empty() {
            let target = pool.remove(self.rng.choice(pool.len()));
            if self.agents[target].dots.iter().any(|d| d.key == LEECH_KEY) {
                passed.push(target);
                continue;
            }
            self.leeches.push(LeechShot { due, target, owner: i, action: ai });
            left -= 1;
        }
        while left > 0 {
            let Some(target) = passed.pop() else { break };
            self.leeches.push(LeechShot { due, target, owner: i, action: ai });
            left -= 1;
        }
    }

    /// `Battle._leech_lands`: a bite, or more time and one more Leech for the one
    /// the unit carries.
    fn leech_lands(&mut self, shot: LeechShot) {
        if !self.alive(shot.target) || self.resists(shot.target, Q_NEGATIVE) {
            return;
        }
        let act = &self.agents[shot.owner].actions[shot.action];
        let (seconds, beats, damage) = (act.duration, act.amount, act.damage);
        let (team, template) = (self.agents[shot.owner].team, act.template);
        let end = self.ticks + self.in_ticks(seconds);
        let dots = &mut self.agents[shot.target].dots;
        if let Some(d) = dots.iter_mut().find(|d| d.key == LEECH_KEY) {
            d.end = d.end.max(end);
            d.eggs += 1;
            return;
        }
        let period = self.in_ticks(seconds / beats);
        self.agents[shot.target].dots.push(Dot {
            key: LEECH_KEY,
            team,
            owner: -1,
            damage: damage / beats,
            period,
            due: self.ticks + period,
            end,
            eggs: 1,
            mother: shot.owner,
            template,
        });
    }

    /// `Battle.hatch`, for the bites on `i` that are over, or for all of them as
    /// it dies.
    fn hatch(&mut self, i: usize, dead: bool) {
        for k in 0..self.agents[i].dots.len() {
            let d = self.agents[i].dots[k];
            if d.eggs == 0 || !(dead || self.ticks >= d.end) {
                continue;
            }
            let here = (self.agents[i].x, self.agents[i].y);
            for _ in 0..d.eggs {
                if let Some(j) = self.summon(d.mother, d.template, 0.0, Some(here), true) {
                    self.agents[j].inert = true;
                    self.push_away(j);
                }
            }
            self.agents[i].dots[k].eggs = 0;
        }
    }

    /// `Battle.throw_egg`: an egg flies to where the target is now.
    fn throw_egg(&mut self, i: usize, ai: usize) {
        let aim = std::mem::replace(&mut self.agents[i].actions[ai].aim, -1);
        if aim < 0 {
            return;
        }
        let (a, o) = (&self.agents[i], &self.agents[aim as usize]);
        let (x, y) = (o.x, o.y);
        let flight = ((x - a.x).powi(2) + (y - a.y).powi(2)).sqrt() / EGG_SPEED;
        let due = self.ticks + self.in_ticks(flight + EGG_WAVE);
        self.eggs.push(Egg { due, owner: i, action: ai, x, y });
    }

    /// `Battle._egg_breaks`: the wave, and the spider.
    fn egg_breaks(&mut self, egg: Egg) {
        let team = self.agents[egg.owner].team;
        let act = &self.agents[egg.owner].actions[egg.action];
        let (damage, radius, template, spawn) =
            (act.damage, act.radius, act.template, act.duration);
        for j in (0..self.agents.len()).rev() {
            let o = &self.agents[j];
            if o.team != team
                && o.alive()
                && (o.x - egg.x).powi(2) + (o.y - egg.y).powi(2) <= (radius + o.body).powi(2)
            {
                self.hit(team, j, damage, true, egg.owner as i32);
            }
        }
        let x = egg.x - EGG_SPREAD + 2.0 * EGG_SPREAD * self.rng.random() as f32;
        let y = egg.y - EGG_SPREAD + 2.0 * EGG_SPREAD * self.rng.random() as f32;
        if let Some(j) = self.summon(egg.owner, template, spawn, Some((x, y)), team == 0) {
            self.push_away(j);
        }
    }

    /// `Battle.throw_fireball`: a ball flies at the target.
    fn throw_fireball(&mut self, i: usize, ai: usize) {
        let a = &mut self.agents[i];
        let aim = std::mem::replace(&mut a.actions[ai].aim, -1);
        if aim < 0 {
            return;
        }
        let act = &a.actions[ai];
        self.fireballs.push(Fireball {
            x: a.x,
            y: a.y,
            target: aim as usize,
            caster: i,
            speed: act.amount,
            damage: act.damage,
            radius: act.radius,
            goal: None,
            due: 0,
        });
    }

    /// `Battle._step_fireballs`: it follows its target, and flies on to where that one
    /// died or left the ground.
    fn step_fireballs(&mut self) {
        let mut balls = std::mem::take(&mut self.fireballs);
        for ball in balls.iter_mut().filter(|b| b.due == 0) {
            let t = &self.agents[ball.target];
            if ball.goal.is_none() && (!self.living(ball.target) || t.invulnerable()) {
                ball.goal = Some((t.x, t.y));
            }
            let (x, y) = ball.goal.unwrap_or((t.x, t.y));
            let (dx, dy) = (x - ball.x, y - ball.y);
            let d = (dx * dx + dy * dy).sqrt();
            let travel = ball.speed * self.dt;
            if d <= travel {
                ball.due = self.ticks + self.in_ticks(BLAST_TIME);
            } else {
                ball.x += dx / d * travel;
                ball.y += dy / d * travel;
            }
        }
        self.fireballs = balls;
    }

    /// `Battle._fire_blast`: Magical damage to the target's side, around the target.
    fn fire_blast(&mut self, ball: Fireball) {
        let t = &self.agents[ball.target];
        let (x, y, side) = (t.x, t.y, t.team);
        let team = self.agents[ball.caster].team;
        for j in 0..self.agents.len() {
            let o = &self.agents[j];
            if o.team == side
                && o.alive()
                && (o.x - x).powi(2) + (o.y - y).powi(2) <= (ball.radius + o.body).powi(2)
            {
                self.hit(team, j, ball.damage, true, ball.caster as i32);
            }
        }
    }

    /// `Battle.turn_into`: one new unit stands where the dead one fell, of several
    /// each somewhere around it.
    fn turn_into(&mut self, i: usize, template: i32, amount: i32) {
        let here = (self.agents[i].x, self.agents[i].y);
        for _ in 0..amount.max(0) {
            let Some(j) = self.summon(i, template, 0.0, Some(here), false) else { continue };
            if amount == 1 {
                continue;
            }
            let r = self.agents[i].body - self.agents[j].body / 2.0;
            self.agents[j].x += -r + 2.0 * r * self.rng.random() as f32;
            self.agents[j].y += -r + 2.0 * r * self.rng.random() as f32;
            self.push_away(j);
        }
    }

    /// `Battle.add_barrage`: the first bomb now, the circle inside the room.
    fn add_barrage(&mut self, i: usize, act: &ActionState, shared: bool) {
        if act.count <= 0 {
            return;
        }
        let (w, h) = ROOM_SIZE;
        let aim = &self.agents[act.aim as usize];
        let mut bar = Barrage {
            owner: i,
            team: self.agents[i].team,
            x: aim.x.max(act.amount).min(w - act.amount),
            y: aim.y.min(h - act.amount).max(act.amount),
            spread: act.amount,
            radius: act.radius,
            damage: act.damage,
            magical: act.magical,
            count: act.count as f64,
            delay: act.duration as f64,
            land: act.armor_pct,
            death: act.armor_flat,
            shared,
            start: self.ticks,
            base: 0.0,
            done: 0,
            until: 0,
        };
        if self.drop_bombs(&mut bar) {
            self.barrages.push(bar);
        }
    }

    /// `Battle.shower_of`, as an index into `barrages`.
    fn shower_of(&self, team: i32) -> Option<usize> {
        self.barrages.iter().position(|b| b.shared && b.team == team)
    }

    /// `sim.actions.shower_ready`.
    fn shower_ready(&mut self, i: usize, ai: usize) -> bool {
        if !self.acquire(i, ai) {
            return false;
        }
        let team = self.agents[i].team;
        let Some(k) = self.shower_of(team) else { return true };
        if self.ticks < self.agents[i].actions[ai].look_at {
            return false;
        }
        self.agents[i].actions[ai].look_at = self.ticks + self.in_ticks(SHOWER_LOOK);
        let bar = &self.barrages[k];
        self.agents.iter().any(|o| {
            o.team != team
                && o.alive()
                && (o.x - bar.x).powi(2) + (o.y - bar.y).powi(2) <= (bar.spread + o.body).powi(2)
        })
    }

    /// `sim.actions.effect_shower` and `Battle.join_shower`.
    fn shower(&mut self, i: usize, act: &ActionState) {
        let Some(k) = self.shower_of(self.agents[i].team) else {
            return self.add_barrage(i, act, true);
        };
        let bar = &mut self.barrages[k];
        let lasts = bar.count * bar.delay;
        bar.count = (bar.count / lasts + 1.0) * (lasts + SHOWER_LONGER);
        bar.delay = (lasts + SHOWER_LONGER) / bar.count;
    }

    /// `Battle._bombard`: one tick of a bombing. True while more is to come.
    fn bombard(&mut self, bar: &mut Barrage) -> bool {
        if self.living(bar.owner) {
            bar.until = 0;
        } else if bar.until == 0 {
            bar.until = self.ticks - 1 + self.in_ticks(bar.death);
        }
        if bar.until > 0 && self.ticks >= bar.until && !self.agents[bar.owner].reviving() {
            let heir = (0..self.agents.len()).find_map(|o| {
                let a = &self.agents[o];
                let act = a.actions.iter().find(|x| x.kind == K_SHOWER)?;
                let takes = bar.shared && a.team == bar.team && self.living(o);
                takes.then_some((o, act.armor_flat))
            });
            let Some((heir, death)) = heir else { return false };
            (bar.owner, bar.death, bar.until) = (heir, death, 0);
            (bar.start, bar.base) = (self.ticks, bar.done as f64 * bar.delay);
        }
        self.drop_bombs(bar)
    }

    /// `Battle._drop_bombs`: those due by now, each at a random point of the circle.
    fn drop_bombs(&mut self, bar: &mut Barrage) -> bool {
        let passed = (self.ticks - bar.start) as f64 * self.dt as f64 + bar.base;
        let last = (bar.count + BOMB_TIE) as i32;
        let n = ((passed / bar.delay + BOMB_TIE) as i32 + 1).min(last);
        while bar.done < n {
            let mut ox = (2.0 * self.rng.random() - 1.0) as f32 * bar.spread;
            let mut oy = (2.0 * self.rng.random() - 1.0) as f32 * bar.spread;
            let d = (ox * ox + oy * oy).sqrt();
            if d > bar.spread {
                ox = ox / d * bar.spread;
                oy = oy / d * bar.spread;
            }
            bar.done += 1;
            self.bombs.push(Bomb {
                due: self.ticks + self.in_ticks(bar.land),
                owner: bar.owner,
                team: bar.team,
                x: bar.x + ox,
                y: bar.y + oy,
                radius: bar.radius,
                damage: bar.damage,
                magical: bar.magical,
            });
        }
        n < last
    }

    /// `Battle._bomb_lands`: it hurts whoever is there by now.
    fn bomb_lands(&mut self, bomb: Bomb) {
        let owner = if self.living(bomb.owner) { bomb.owner as i32 } else { -1 };
        for o in 0..self.agents.len() {
            if self.agents[o].team == bomb.team || !self.alive(o) {
                continue;
            }
            let reach = bomb.radius + self.agents[o].body;
            let (dx, dy) = (self.agents[o].x - bomb.x, self.agents[o].y - bomb.y);
            if dx.powi(2) + dy.powi(2) <= reach * reach {
                self.hit(bomb.team, o, bomb.damage, bomb.magical, owner);
            }
        }
    }

    /// `Battle._wards_off`: a PassiveBlock makes a damage of its types Empty.
    fn wards_off(&mut self, i: usize, raw: f32, dtype: i32) -> bool {
        let Some(w) = self.agents[i].ward else { return false };
        if raw <= 0.0 || dtype & w.mask != dtype || w.cooldown_left > 0.0 {
            return false;
        }
        let held: f32 = self.agents[i].actions.iter().map(|a| a.reserved()).sum();
        let a = &mut self.agents[i];
        if a.mana - held < w.mana_cost - MANA_TIE {
            return false;
        }
        a.mana = (a.mana - w.mana_cost).max(0.0);
        a.ward = Some(Ward { cooldown_left: w.cooldown, ..w });
        self.fire_on_cast(i, Cast::Ward);
        true
    }

    /// `Battle._defer`: a DeferredDamage puts a damage off, and spreads it with what
    /// is left of the others over all its beats again.
    fn defer(&mut self, i: usize, dealt: f32) -> bool {
        let Some(mut d) = self.agents[i].deferred else { return false };
        if d.left == 0 {
            d.due = self.ticks + self.in_ticks(d.period);
        }
        d.damage = (d.damage * d.left as f32 + dealt) / d.parts as f32;
        d.left = d.parts;
        self.agents[i].deferred = Some(d);
        true
    }

    /// `Battle._tick_deferred`: one part of it, Direct and from nobody.
    fn tick_deferred(&mut self, i: usize) {
        let Some(mut d) = self.agents[i].deferred else { return };
        if d.left == 0 || self.ticks < d.due {
            return;
        }
        d.due += self.in_ticks(d.period);
        d.left -= 1;
        self.agents[i].deferred = Some(d);
        if self.living(i) && !self.agents[i].invulnerable() && !self.slips(i) {
            self.lose(i, d.damage, true);
        }
    }

    /// `Battle.lose`: the damage less what the unit's shield takes of it, and nothing
    /// for now where a DeferredDamage puts it off.
    fn lose(&mut self, i: usize, dealt: f32, direct: bool) -> f32 {
        if !direct && dealt > 0.0 && self.defer(i, dealt) {
            return 0.0;
        }
        let a = &mut self.agents[i];
        let mut lost = dealt;
        if a.shield.is_some() || a.overheal.is_some() {
            for overheal in [a.overheal_first, !a.overheal_first] {
                let shield = if overheal { &mut a.overheal } else { &mut a.shield };
                if let (Some(held), true) = (*shield, lost > 0.0) {
                    let left = held - lost;
                    lost = (-left).max(0.0);
                    *shield = if left >= 0.0 { Some(left) } else { None };
                }
            }
        }
        a.hp -= lost;
        if a.hp > 0.0 && a.hp < HP_TIE {
            a.hp = 0.0;
        }
        lost
    }

    /// `Battle.heal`: up to the ceiling, or Magical damage under AntiHeal.
    fn receive_heal(&mut self, i: usize, amount: f32) {
        if self.agents[i].has(S_ANTI_HEAL) {
            if self.agents[i].invulnerable() {
                return;
            }
            let dealt = apply_damage(
                amount.max(0.0),
                self.agents[i].armor(),
                self.agents[i].resistance_now(),
                true,
            );
            self.lose(i, dealt, false);
            return;
        }
        let most = self.agents[i].max_hp();
        let hp = self.agents[i].hp;
        self.agents[i].hp = if amount >= most - hp { most } else { hp + amount.max(0.0) };
    }

    /// `heal_bot_ready`: the HealBot's target, kept while it is still damaged,
    /// else the nearest damaged ally, the bot included; true when in range.
    fn heal_bot_ready(&mut self, i: usize, ai: usize) -> bool {
        if self.agents[i].has(S_EMPTY) {
            return false;
        }
        let (team, ax, ay) = (self.agents[i].team, self.agents[i].x, self.agents[i].y);
        let aim = self.agents[i].actions[ai].aim;
        let keep = aim >= 0
            && self.alive(aim as usize)
            && self.agents[aim as usize].hp < self.agents[aim as usize].max_hp();
        if !keep {
            let (mut best, mut best_d) = (-1i32, f32::INFINITY);
            for (j, o) in self.agents.iter().enumerate() {
                if o.team != team || !o.alive() || o.hp >= o.max_hp() {
                    continue;
                }
                let d = (o.x - ax).powi(2) + (o.y - ay).powi(2);
                if d < best_d {
                    best = j as i32;
                    best_d = d;
                }
            }
            self.agents[i].actions[ai].aim = best;
        }
        let aim = self.agents[i].actions[ai].aim;
        if aim < 0 {
            return false;
        }
        let o = &self.agents[aim as usize];
        self.agents[i].actions[ai].range.powi(2) > (o.x - ax).powi(2) + (o.y - ay).powi(2)
    }

    /// `_far_enemies`: the enemies a ClusterBombing may pick.
    fn far_enemies(&self, i: usize, ai: usize) -> Vec<usize> {
        let a = &self.agents[i];
        let r2 = a.actions[ai].range.powi(2);
        (0..self.agents.len())
            .filter(|&j| {
                let o = &self.agents[j];
                o.team != a.team
                    && o.alive()
                    && (o.x - a.x).powi(2) + (o.y - a.y).powi(2) > r2
            })
            .collect()
    }

    /// `C_AoeBurnSkill.BurnAround`, as `Battle._aoe_burn` has it: a burn on
    /// every enemy within radius of the hit, for mana.
    fn aoe_burn(&mut self, ag: usize, tgt: usize, dtype: i32) {
        if dtype & DT_PHYSICAL == 0 || dtype & DT_SECONDARY != 0 {
            return;
        }
        for k in 0..self.agents[ag].aoe_burns.len() {
            let (damage, radius, cost, duration, ticks) = self.agents[ag].aoe_burns[k];
            let held: f32 = self.agents[ag].actions.iter().map(|a| a.reserved()).sum();
            if self.agents[ag].mana - held < cost - MANA_TIE || damage <= 0.0 || radius <= 0.0 {
                continue;
            }
            let team = self.agents[ag].team;
            // The one area without bodies.
            for o in self.all_around(tgt, radius, team, true, 0.0, 0.0) {
                self.burn(o, -1, team, source_key(ag, 0, k), damage, duration, ticks);
            }
            self.agents[ag].mana = (self.agents[ag].mana - cost).max(0.0);
        }
    }

    /// The gate a damage addon runs before it attaches: Physical, not
    /// Secondary, then the chance. Same shape as `passive_gate`, and like it a
    /// chance of 100 consumes no randomness.
    fn addon_gate(&mut self, dtype: i32, mask: i32, chance: f32) -> bool {
        if mask != 0 && (dtype & mask) != mask {
            return false;
        }
        if dtype & DT_PHYSICAL == 0 || dtype & (DT_SECONDARY) != 0 {
            return false;
        }
        chance >= 100.0 || (self.rng.random() as f32) * 100.0 < chance
    }

    /// `ExplodeAddon.OnApply`: a flat magical hit to every enemy within radius
    /// of the victim, the victim included.
    fn explode(&mut self, ag: usize, tgt: usize, dtype: i32) {
        for k in 0..self.agents[ag].explodes.len() {
            let (damage, radius, chance, mask) = self.agents[ag].explodes[k];
            if !self.addon_gate(dtype, mask, chance) {
                continue;
            }
            if radius <= 0.0 || damage <= 0.0 {
                continue;
            }
            let (team, body) = (self.agents[ag].team, self.agents[ag].body);
            for o in self.around_unit(tgt, radius + body, team, true, 0.0, 0.5) {
                self.hit(team, o, damage, true, ag as i32);
            }
        }
    }

    /// The Medic's class skill (`sim/actions.py: effect_heal`): the ally it
    /// walked to, and what that one does not need goes to the hurt ally with the
    /// lowest health, wherever it stands, as long as there is 1 or more to give.
    fn heal_ally(&mut self, i: usize, ai: usize) {
        let mut amount = self.agents[i].actions[ai].amount;
        let first = self.agents[i].actions[ai].aim;
        if first < 0 || !self.present(first as usize) {
            return;
        }
        self.before_heal(i, first as usize);
        let mut aim = first;
        let mut dtype = DT_HEAL | DT_HEAL_CLASS_SKILL;
        while aim >= 0 {
            let j = aim as usize;
            self.fire_on_attack(i, j, dtype);
            dtype |= DT_EXCEED;
            let missing = self.agents[j].max_hp() - self.agents[j].hp;
            let turned = self.agents[j].has(S_ANTI_HEAL);
            self.receive_heal(j, amount);
            if turned || missing >= amount || amount < 1.0 {
                return;
            }
            amount -= missing;
            aim = -1;
            let mut lowest = f32::INFINITY;
            for k in (0..self.agents.len()).filter(self.may_go_for(i, ai)) {
                if self.is_hurt(k) && self.agents[k].hp < lowest {
                    lowest = self.agents[k].hp;
                    aim = k as i32;
                }
            }
        }
        if self.agents[i].overheals {
            let a = &mut self.agents[first as usize];
            if a.overheal.is_none() {
                a.overheal_first = a.shield.is_none();
            }
            a.overheal = Some(a.overheal.unwrap_or(0.0) + amount);
        }
    }

    /// `Battle.before_heal`.
    fn before_heal(&mut self, i: usize, j: usize) {
        for k in 0..self.agents[i].heal_mana.len() {
            let (value, percentage) = self.agents[i].heal_mana[k];
            let a = &mut self.agents[j];
            if a.mana < a.max_mana {
                let gain = if percentage { value / 100.0 * a.max_mana } else { value };
                a.mana = (a.mana + gain).min(a.max_mana);
            }
        }
        if self.agents[i].heal_purges {
            self.cleanse(j);
        }
    }

    /// `sim.actions.effect_plague`, with `Battle.before_plague` and `Battle.wither`.
    fn plague(&mut self, i: usize, ai: usize) {
        let (amount, aim) = (self.agents[i].actions[ai].amount, self.agents[i].actions[ai].aim);
        if aim < 0 || !self.alive(aim as usize) {
            return;
        }
        let (j, team) = (aim as usize, self.agents[i].team);
        for k in 0..self.agents[i].heal_mana.len() {
            let (value, percentage) = self.agents[i].heal_mana[k];
            let a = &mut self.agents[j];
            let loss = if percentage { value / 100.0 * a.max_mana } else { value };
            a.mana = (a.mana - loss).max(0.0);
        }
        if self.agents[i].heal_purges {
            self.cleanse(i);
        }
        self.hit_typed(team, j, amount, true, i as i32, DT_MAGICAL | DT_HEAL_CLASS_SKILL);
        if self.agents[i].overheals && !self.resists(j, Q_NEGATIVE) {
            self.agents[j].max_loss += amount;
        }
    }

    fn heal(&mut self, i: usize, ai: usize) {
        if self.agents[i].actions[ai].heals() {
            return self.heal_ally(i, ai);
        }
        let (scope, radius, amount) = (
            self.agents[i].actions[ai].scope,
            self.agents[i].actions[ai].radius,
            self.agents[i].actions[ai].amount,
        );
        let team = self.agents[i].team;
        let pool: Vec<usize> = match scope {
            SCOPE_RADIUS => self.around_unit(i, radius, team, false, 0.5, 1.0),
            _ => vec![i],
        };
        let mut best: Option<usize> = None;
        let mut worst = 0.0f32;
        for j in pool {
            let missing = self.agents[j].max_hp() - self.agents[j].hp;
            if missing > worst {
                worst = missing;
                best = Some(j);
            }
        }
        if let Some(j) = best {
            self.receive_heal(j, amount);
        }
    }

    fn add_buff(&mut self, i: usize, act: &ActionState, source: i32, stack: i32) -> bool {
        let mut stats: Vec<(i32, f32, bool)> = Vec::new();
        for (stat, amount, percentage) in [
            (ST_ARMOR, act.armor_pct, true),
            (ST_ARMOR, act.armor_flat, false),
            (ST_SPEED, act.speed_flat, false),
            (ST_ATTACK_SPEED, act.as_pct, true),
        ] {
            if amount != 0.0 {
                stats.push((stat, amount, percentage));
            }
        }
        self.add_stats(i, act.duration, &stats, source, stack)
    }

    /// What `Battle._init_agent` does as a unit joins the fight: an enemy waits
    /// for its skills (`_not_ready`), and Regeneration keeps to whole periods of
    /// the fight's clock (`regen_from`).
    fn enters(&self, a: &mut Agent) {
        let rate = a.attack_rate();
        for x in a.actions.iter_mut().filter(|x| x.kind == K_ATTACK) {
            x.attack_ready(rate);
        }
        if a.team == ENEMY {
            for x in a.actions.iter_mut().filter(|x| x.kind != K_ATTACK) {
                x.cooldown_left = x.cooldown;
            }
            if let Some(x) = a.punch.as_mut() {
                x.cooldown_left = x.cooldown;
            }
            if let Some(x) = a.cleanse.as_mut() {
                x.cooldown_left = x.cooldown;
            }
            if let Some(x) = a.ward.as_mut() {
                x.cooldown_left = x.cooldown;
            }
            if let Some(x) = a.revival.as_mut() {
                x.cooldown_left = x.cooldown;
            }
        }
        if a.regen_stat != 0 {
            let every = self.in_ticks(a.regen_period);
            let ahead = (FIGHT_DELAY / self.dt).round() as i32;
            a.regen_due = ((self.ticks + ahead) / every + 1) * every - ahead;
        }
    }

    /// Spawn a summoned unit from a template.
    ///
    /// The offset consumes two random draws through `uniform(-r, r)`, exactly
    /// as the oracle does, so the RNG streams stay aligned. The unit takes
    /// `spawn` seconds to appear (`Battle.start_spawn`).
    /// A `temporary` one does not keep its side in the fight.
    fn summon(
        &mut self,
        i: usize,
        template: i32,
        spawn: f32,
        place: Option<(f32, f32)>,
        temporary: bool,
    ) -> Option<usize> {
        if template < 0 || template as usize >= self.templates.len() {
            return None;
        }
        let row = self.templates[template as usize].clone();
        let (x, y) = place.unwrap_or_else(|| {
            let radius = row[8] * AVOID;
            let ox = -radius + 2.0 * radius * self.rng.random() as f32;
            let oy = -radius + 2.0 * radius * self.rng.random() as f32;
            (self.agents[i].x + ox, self.agents[i].y + oy)
        });
        let mut new = build_agent(&row, x, y);
        new.team = self.agents[i].team;
        new.temporary = temporary;
        if spawn > 0.0 {
            new.spawning = true;
            new.spawn_left = run_down(spawn, self.dt);
        }
        // `Battle.summon` runs `_init_agent`, which gives the summon its class's
        // own Skills.json entries on top of the default attack -- so a SciTower
        // casts SciCast and an OstrichRider2 transforms again when it dies. The
        // packer resolved both into these two tables.
        let t = template as usize;
        let acts = self.template_actions[t].clone();
        let pas = self.template_passives[t].clone();
        let mut one = [new];
        attach_actions(&mut one, &acts);
        attach_passives(&mut one, &pas);
        let [mut new] = one;
        // The team's summon bonus, as `battle.summon_bonus` builds the spec:
        // health and damage multiply, and attack speed divides the attack's
        // cooldown, which is where the spec's rate lands.
        let bonus = self.agents[i].summon_bonus.clone();
        for &(stat, pct) in &bonus {
            let m = 1.0 + pct / 100.0;
            match stat {
                SB_HEALTH => {
                    new.hp *= m;
                    new.max_health *= m;
                    new.health_kept *= m;
                }
                SB_DAMAGE => {
                    new.damage *= m;
                    new.damage_kept *= m;
                }
                SB_ATTACK_SPEED => {
                    for a in new.actions.iter_mut() {
                        if a.kind == K_ATTACK {
                            a.cooldown /= m;
                        }
                    }
                }
                _ => {}
            }
        }
        new.summon_bonus = bonus;
        self.enters(&mut new);
        // `SubscribeUnits`: a unit that joins after a threshold gets the status.
        if self.fury_on {
            new.fury_due = self.ticks + self.fury_period;
        }
        if self.dying_on {
            new.dying_due = self.ticks + self.dying_period;
        }
        let fears = new.fears.clone();
        self.agents.push(new);
        let k = self.agents.len() - 1;
        for seconds in fears {
            self.frighten(k, seconds);
        }
        Some(k)
    }

    /// Novicator, mirroring `Battle.absorb`: every unit of the caster's side
    /// and class that is alive and not stunned, silenced or panicked merges
    /// into one summon from `template`. `OnSummoned` replaces the summon's own
    /// numbers: health and maximum health, mana and maximum mana, damage and
    /// armour become the sums of the absorbed units'. Each absorbed unit
    /// leaves the fight with its health stashed and its death already handled.
    fn absorb(&mut self, i: usize, template: i32, spawn: f32) {
        if template < 0 || template as usize >= self.templates.len() {
            return;
        }
        let (team, class) = (self.agents[i].team, self.agents[i].class_id);
        let members: Vec<usize> = (0..self.agents.len())
            .filter(|&j| {
                let a = &self.agents[j];
                a.team == team
                    && a.class_id == class
                    && a.alive()
                    && !a.absorbed
                    && !a.spawning
                    && !a.has(S_STUN)
                    && !a.cant_cast()
            })
            .collect();
        if !members.contains(&i) {
            return;
        }
        self.summon(i, template, spawn, None, false);
        let k = self.agents.len() - 1;
        let (mut hp, mut max_hp, mut damage, mut armor, mut mana, mut max_mana) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &j in &members {
            let a = &self.agents[j];
            hp += a.hp;
            max_hp += a.max_hp();
            damage += a.damage;
            armor += a.base_armor;
            mana += a.mana;
            max_mana += a.max_mana;
        }
        {
            let m = &mut self.agents[k];
            m.hp = hp;
            m.max_health = max_hp;
            m.damage = damage;
            m.base_armor = armor;
            m.mana = mana;
            m.max_mana = max_mana;
            m.absorbing = members.clone();
        }
        // The summon bonus on the sums (`summon` already sped up the attack).
        let bonus = self.agents[i].summon_bonus.clone();
        for &(stat, pct) in &bonus {
            let f = 1.0 + pct / 100.0;
            let m = &mut self.agents[k];
            match stat {
                SB_HEALTH => {
                    m.hp *= f;
                    m.max_health *= f;
                }
                SB_DAMAGE => m.damage *= f,
                _ => {}
            }
        }
        for &j in &members {
            let a = &mut self.agents[j];
            a.absorbed = true;
            a.stash_hp = a.hp;
            a.hp = 0.0;
            a.death_handled = true;
            a.target = -1;
            a.vx = 0.0;
            a.vy = 0.0;
        }
    }

    /// `BreakApart`, mirroring `Battle.break_apart`: when the fight ends with
    /// a MegaNovice standing, each absorbed unit gets max(1, (health /
    /// healthMult - healthBonus) / count), capped at its own maximum, and the
    /// MegaNovice is unsummoned (no death pass). Its running Health buffs are
    /// the `healthMult` and `healthBonus`; the summon bonus is in its maximum
    /// and stays in.
    fn break_apart(&mut self) {
        for k in 0..self.agents.len() {
            if self.agents[k].absorbing.is_empty() || self.agents[k].hp <= 0.0 {
                continue;
            }
            let members = std::mem::take(&mut self.agents[k].absorbing);
            let (mult, flat) = self.agents[k].buff_fold(ST_HEALTH);
            let hp = self.agents[k].hp;
            let flat = flat * self.agents[k].health_kept;
            let left = if mult > 0.0 { hp / mult - flat } else { hp };
            let share = (left / members.len() as f32).max(1.0);
            let n = members.len();
            for (m, &j) in members.iter().enumerate() {
                let cap = self.agents[j].max_hp();
                let (x, y) = self.around(k, m, n);
                let a = &mut self.agents[j];
                a.absorbed = false;
                a.death_handled = false;
                a.stash_hp = 0.0;
                a.hp = share.min(cap);
                a.x = x;
                a.y = y;
            }
            self.agents[k].hp = 0.0;
            self.agents[k].death_handled = true;
        }
    }

    /// Mirrors `Battle._around`: the m-th of n absorbed units comes out on a
    /// ring of the MegaNovice's radius, with no draw from the fight's generator.
    fn around(&self, k: usize, m: usize, n: usize) -> (f32, f32) {
        let a = 2.0 * std::f64::consts::PI * m as f64 / n.max(1) as f64;
        let r = self.agents[k].radius as f64;
        let (cx, cy) = (self.agents[k].x as f64, self.agents[k].y as f64);
        clamp_world((cx + r * a.cos()) as f32, (cy + r * a.sin()) as f32, 0)
    }

    /// `C_Fight._Fight`: at the first step past each threshold, every living
    /// unit gets the status, its first tick one period later.
    fn escalate(&mut self) {
        if !self.fury_on && self.ticks >= self.fury_from {
            self.fury_on = true;
            for i in 0..self.agents.len() {
                if self.living(i) {
                    self.agents[i].fury_due = self.ticks + self.fury_period;
                }
            }
        }
        if !self.dying_on && self.ticks >= self.dying_from {
            self.dying_on = true;
            for i in 0..self.agents.len() {
                if self.living(i) {
                    self.agents[i].dying_due = self.ticks + self.dying_period;
                }
            }
        }
    }

    /// One DyingDot tick: 10% of maximum health, Direct, with no source.
    fn dying_dot(&mut self, i: usize) {
        if !self.living(i) || self.agents[i].invulnerable() || self.slips(i) {
            return;
        }
        self.lose(i, self.agents[i].max_hp() * DYING_PCT / 100.0, true);
    }

    fn fire_effect(&mut self, i: usize, ai: usize) {
        let act = self.agents[i].actions[ai].clone();
        let t = act.aim;
        let team = self.agents[i].team;
        match act.kind {
            K_ATTACK => self.land_attack(i, ai),
            K_DIRECT => {
                if t >= 0 && self.alive(t as usize) && act.damage != 0.0 {
                    // The Mage's lightning is marked in `count`.
                    if act.count > 0 {
                        self.lightning(i, t as usize, act.damage, Some(ai));
                    } else {
                        self.hit(team, t as usize, act.damage, act.magical, i as i32);
                    }
                }
            }
            K_JUGGERNAUT => {
                if t >= 0 && self.alive(t as usize) {
                    let damage = self.agents[i].damage_now();
                    self.hit(team, t as usize, damage, act.magical, i as i32);
                }
            }
            K_AOE | K_BOMB => {
                if t >= 0 && self.alive(t as usize) && act.damage != 0.0 {
                    let (radius, other) = if act.kind == K_BOMB {
                        (act.radius + self.agents[i].body, 0.5)
                    } else {
                        (act.radius, 1.0)
                    };
                    for j in self.around_unit(t as usize, radius, team, true, 0.0, other) {
                        self.hit(team, j, act.damage, act.magical, i as i32);
                    }
                }
            }
            K_HEAL => self.heal(i, ai),
            K_PLAGUE => self.plague(i, ai),
            K_DRAIN => {
                // `make_drain`: refills the bot, hits around the target.
                if t >= 0 && self.alive(t as usize) {
                    self.agents[i].statuses[S_EMPTY] = 0.0;
                    for j in self.around_unit(t as usize, act.radius, team, true, 0.0, 1.0) {
                        self.hit(team, j, act.damage, act.magical, i as i32);
                    }
                }
            }
            K_HEAL_BOT => {
                if act.aim >= 0 && self.alive(act.aim as usize) {
                    let aim = act.aim as usize;
                    self.receive_heal(aim, act.amount);
                    self.agents[i].apply_status(S_EMPTY, FOREVER);
                    let reach = act.radius + self.agents[aim].body;
                    for j in 0..self.agents.len() {
                        if self.agents[j].team != team || !self.alive(j) {
                            continue;
                        }
                        if j == i || self.near(aim, j, reach + self.agents[j].body) {
                            self.receive_heal(j, act.amount);
                        }
                    }
                }
            }
            K_BARRAGE => {
                if act.aim >= 0 && self.alive(act.aim as usize) {
                    self.add_barrage(i, &act, false);
                }
            }
            K_SHOWER => self.shower(i, &act),
            K_SCI_CAST => {
                // The draws `make_sci_cast` takes, in its order: the cast type,
                // then the stat from (Armor, Damage, AttackSpeed).
                let debuff = !(self.rng.random() < 0.5);
                let k = self.rng.choice(3);
                let (stat, buff, deb) = match k {
                    0 => (ST_ARMOR, act.armor_pct, act.armor_flat),
                    // ImprovedSciCast, the flag in `count`: the bonus goes on magic.
                    1 if act.count > 0 && !debuff => (ST_MAGIC_DAMAGE, act.damage, 0.0),
                    1 => (ST_DAMAGE, act.damage, act.amount),
                    _ => (ST_ATTACK_SPEED, act.as_pct, act.speed_flat),
                };
                let value = if debuff { -deb } else { buff };
                let team = self.agents[i].team;
                for o in 0..self.agents.len() {
                    let ours = self.agents[o].team == team;
                    if self.alive(o) && ours != debuff {
                        self.add_stats(o, act.duration, &[(stat, value, true)],
                                       source_key(i, 0, ai), STACK_PROLONG);
                    }
                }
            }
            K_BUFF_SELF => {
                // One with a range is a Tank's skill, and taunts.
                let tank = act.range > 0.0;
                let stack = if tank { STACK_PROLONG } else { STACK_NONE };
                if self.add_buff(i, &act, source_key(i, 0, ai), stack) && tank {
                    self.taunt(i, act.duration, TANK_RANGE, true);
                }
                // TankWithBlock: `count` charges against the `status` mask.
                if act.count > 0 && act.status > 0 {
                    self.agents[i].block_left = act.count;
                    self.agents[i].block_mask = act.status;
                }
            }
            K_SHIELD => {
                let a = &mut self.agents[i];
                if a.shield.is_none() {
                    a.overheal_first = a.overheal.is_some();
                }
                a.shield = Some(act.amount.max(0.0));
            }
            K_TANK => {
                if self.leave_tank_group(i)
                    && self.add_buff(i, &act, source_key(i, 0, ai), STACK_PROLONG)
                {
                    self.taunt(i, act.duration, act.tank_range(), true);
                }
            }
            K_TOSS => {
                // A repeat by MultiCast finds its unit in the air.
                let k = self.agents[i].toss;
                if k >= 0 {
                    if !self.tosses[k as usize].caught {
                        self.catch(k as usize);
                    }
                    self.launch(k as usize);
                }
            }
            K_PANIC => {
                let mechanic = if act.count != 0 { Q_MECHANICS } else { 0 };
                if self.resists(i, Q_NEGATIVE | Q_POSITIVE | mechanic) {
                    return;
                }
                self.agents[i].apply_status(S_PANIC, act.duration);
                if act.amount != 0.0 {
                    let faster = [(ST_SPEED, act.amount, true)];
                    self.prolong_stats(i, act.duration, &faster, source_key(i, 0, ai));
                }
                if act.range > 0.0 {
                    self.taunt(i, act.duration, act.radius - TAUNT_EXTRA, false);
                }
            }
            K_DEBUFF_AROUND => {
                for j in self.around_unit(i, act.radius, team, true, 1.0, 0.5) {
                    self.add_buff(j, &act, source_key(i, 0, ai), STACK_PROLONG);
                }
            }
            K_STATUS => {
                // `make_status`: the target, with a radius the enemies around
                // it too. Damage, when the row carries any, lands on them all.
                let victims: Vec<usize> = if t < 0 || !self.alive(t as usize) {
                    Vec::new()
                } else if act.radius > 0.0 {
                    self.around_unit(t as usize, act.radius, team, true, 1.0, 0.5)
                } else {
                    vec![t as usize]
                };
                let slot = act.status.max(0) as usize;
                for j in victims {
                    if slot < N_STATUS {
                        self.afflict(j, slot, act.duration);
                    }
                    if act.damage != 0.0 {
                        self.hit(team, j, act.damage, act.magical, i as i32);
                    }
                }
            }
            K_BLINK => self.blink(i, ai),
            K_SPIRIT_LINK => {
                self.cast_link(i, &act);
            }
            K_SUMMON => {
                // `C_SummonSkill.TraitsAfterSpawn`: Temporary for the player alone.
                for _ in 0..act.count.max(0) {
                    self.summon(i, act.template, act.duration, None, team == 0);
                }
            }
            K_EGG => self.throw_egg(i, ai),
            K_FIREBALL => self.throw_fireball(i, ai),
            K_LEECH_SUMMON => self.shoot_leeches(i, ai),
            // `Battle.eat_leech`: the Leech is gone, without a death's effects.
            K_COLLECT => {
                if t >= 0 && self.living(t as usize) {
                    self.agents[t as usize].hp = 0.0;
                    self.agents[t as usize].death_handled = true;
                    self.receive_heal(i, act.amount);
                }
            }
            K_DEVOUR => self.swallow(i, t as usize),
            K_ABSORB => self.absorb(i, act.template, act.duration),
            K_MANABURN => {
                if t >= 0 && self.alive(t as usize) {
                    for j in self.around_unit(t as usize, act.radius, team, true, 0.5, 1.0) {
                        self.agents[j].mana = (self.agents[j].mana - act.amount).max(0.0);
                    }
                }
            }
            _ => {}
        }
    }

    /// SplashAround and Splash: percent% of the hit to others within radius.
    fn splash(&mut self, i: usize, tgt: usize, dmg: f32, pct: f32, radius: f32) {
        let team = self.agents[i].team;
        if radius <= 0.0 || pct <= 0.0 {
            return;
        }
        let victims = self.around_unit(tgt, radius, team, true, 1.0, 0.5);
        for j in victims.into_iter().filter(|&j| j != tgt) {
            self.hit_typed(
                team,
                j,
                dmg * pct / 100.0,
                false,
                i as i32,
                DT_PHYSICAL | DT_SECONDARY,
            );
        }
    }

    /// `Battle.animation`: how long the first or the second animation of a cast
    /// plays. An attack's and a class skill's are squeezed into its cooldown.
    fn animation(&self, i: usize, ai: usize, second: bool) -> f32 {
        let (first, last) = self.clips(i, ai);
        (if second { last } else { first }) / self.pace(i, ai)
    }

    fn clips(&self, i: usize, ai: usize) -> (f32, f32) {
        let act = &self.agents[i].actions[ai];
        if act.variants > 0 {
            act.clips[act.variant]
        } else {
            (self.attack_anim, self.recovery_anim)
        }
    }

    /// `Battle.pace`: how many times faster than their own speed they play.
    fn pace(&self, i: usize, ai: usize) -> f32 {
        let act = &self.agents[i].actions[ai];
        if act.own_pace || act.cooldown <= 0.0 {
            return 1.0;
        }
        let (first, last) = self.clips(i, ai);
        let rate = if act.kind == K_ATTACK { self.agents[i].attack_rate() } else { 1.0 };
        ((first + last) * rate / act.cooldown).max(1.0)
    }

    /// `Battle._load_punch`.
    fn load_punch(&mut self, i: usize) {
        let dt = self.dt;
        let held: f32 = self.agents[i].actions.iter().map(|a| a.reserved()).sum();
        let a = &mut self.agents[i];
        let Some(punch) = a.punch.as_mut() else { return };
        punch.cooldown_left = run_down(punch.cooldown_left, dt);
        if punch.loaded || punch.cooldown_left > 0.0 || a.hp <= 0.0 {
            return;
        }
        let (cost, mult) = (punch.mana_cost, punch.mult);
        if a.mana - held < cost - MANA_TIE
            || a.has(S_SILENCE)
            || a.has(S_PANIC)
            || !a.taunts.is_empty()
            || a.disguised
        {
            return;
        }
        let a = &mut self.agents[i];
        a.mana = (a.mana - cost).max(0.0);
        if let Some(punch) = a.punch.as_mut() {
            punch.cooldown_left = punch.cooldown;
            punch.loaded = true;
        }
        self.fire_on_cast(i, Cast::Punch);
        self.agents[i].fury_mult *= mult;
    }

    /// `Battle._purify`.
    fn purify(&mut self, i: usize) {
        let dt = self.dt;
        let held: f32 = self.agents[i].actions.iter().map(|a| a.reserved()).sum();
        let a = &mut self.agents[i];
        let Some(skill) = a.cleanse.as_mut() else { return };
        skill.cooldown_left = run_down(skill.cooldown_left, dt);
        if skill.cooldown_left > 0.0 || a.hp <= 0.0 || a.mana - held < skill.mana_cost - MANA_TIE {
            return;
        }
        let negative = |b: &Buff| quality(&b.stats[..b.nstats]) & Q_NEGATIVE != 0;
        if a.taunts.is_empty()
            && a.dots.is_empty()
            && !NEGATIVE_STATUSES.iter().any(|&s| a.statuses[s] > 0.0)
            && !a.buffs.iter().any(negative)
        {
            return;
        }
        a.mana = (a.mana - skill.mana_cost).max(0.0);
        skill.cooldown_left = skill.cooldown;
        self.fire_on_cast(i, Cast::Cleanse);
        self.cleanse(i);
    }

    /// `Battle.cleanse`.
    fn cleanse(&mut self, i: usize) {
        let negative = |b: &Buff| quality(&b.stats[..b.nstats]) & Q_NEGATIVE != 0;
        let a = &mut self.agents[i];
        for s in NEGATIVE_STATUSES {
            a.statuses[s] = 0.0;
        }
        if a.taunts.iter().any(|t| t.0 as i32 == a.target) {
            a.target = -1;
        }
        a.taunts.clear();
        a.drop_buffs(negative);
        a.max_loss = 0.0;
        self.hatch(i, true);
        self.agents[i].dots.clear();
    }

    /// `Battle._fall`.
    fn fall(&mut self, i: usize) {
        self.cancel_all(i);
        let Some(r) = self.agents[i].revival else { return };
        if self.agents[i].mana < r.mana_cost - MANA_TIE {
            return;
        }
        let corpse_at = self.ticks + self.in_ticks(r.death_time);
        let a = &mut self.agents[i];
        a.revival = Some(Revival { kept: a.mana, corpse_at, ..r });
    }

    /// `Battle._lie`.
    fn lie(&mut self, i: usize) {
        let dt = self.dt;
        let now = self.ticks;
        if self.agents[i].revival.is_some_and(|r| r.back_at > 0 && now >= r.back_at) {
            self.rise(i);
            return;
        }
        let every = self.in_ticks(self.agents[i].regen_period);
        let a = &mut self.agents[i];
        if a.regen_stat != 0 && now >= a.regen_due {
            a.regen_due += every;
        }
        a.buffs.iter_mut().for_each(|b| b.remaining = run_down(b.remaining, dt));
        a.drop_buffs(|b| b.remaining <= 0.0);
        a.tick_link(dt);
        let blind = a.has(S_BLIND);
        a.statuses.iter_mut().for_each(|s| *s = run_down(*s, dt));
        let sees = blind && !a.has(S_BLIND);
        a.attack_tolls.iter_mut().for_each(|t| t.2 = run_down(t.2, dt));
        a.attack_tolls.retain(|t| t.2 > 0.0);
        if a.fury_due > 0 && now >= a.fury_due {
            a.fury_mult *= FURY_MULT;
            a.fury_due += self.fury_period;
        }
        if a.dying_due > 0 && now >= a.dying_due {
            a.dying_due += self.dying_period;
        }
        for d in a.dots.iter_mut() {
            if now >= d.due {
                d.due += d.period;
            }
        }
        a.dots.retain(|d| d.key != LEECH_KEY && d.due <= d.end);
        if sees {
            self.new_attack(i);
        }
        self.tick_deferred(i);
        let Some(r) = self.agents[i].revival.as_mut() else { return };
        if r.corpse_at > 0 && now >= r.corpse_at {
            r.corpse_at = 0;
            if r.cooldown_left <= 0.0 {
                self.pay_revival(i);
                let back_at = now + self.in_ticks(REVIVE_TIME);
                if let Some(r) = self.agents[i].revival.as_mut() {
                    r.back_at = back_at;
                }
            }
        }
    }

    fn pay_revival(&mut self, i: usize) {
        let a = &mut self.agents[i];
        let Some(r) = a.revival.as_mut() else { return };
        a.mana = (a.mana - r.mana_cost).max(0.0);
        r.cooldown_left = r.cooldown;
        self.fire_on_cast(i, Cast::Revival);
    }

    /// `Battle._rise`.
    fn rise(&mut self, i: usize) {
        self.check_retreat(i); // at 0 health
        let a = &mut self.agents[i];
        let max = a.max_hp();
        let Some(r) = a.revival.as_mut() else { return };
        r.back_at = 0;
        a.hp = (if r.percentage { max * r.value / 100.0 } else { r.value }).min(max);
        a.mana = (r.kept - r.mana_cost).max(0.0).min(a.max_mana);
        a.death_handled = false;
        for s in [S_STUN, S_SILENCE, S_PANIC] {
            a.statuses[s] = 0.0;
        }
        a.taunts.clear();
        a.fear = None;
        a.target = -1;
        let circle = a.circle;
        if circle >= 0 {
            self.break_circle(circle as usize);
        }
        self.stop_walking(i);
        let (ticks, fury, dying) = (self.ticks, self.fury_period, self.dying_period);
        let a = &mut self.agents[i];
        a.vx = 0.0;
        a.vy = 0.0;
        a.kb = Some((0.0, 0.0, REVIVE_PUSH.0, REVIVE_PUSH.1));
        if self.fury_on && a.fury_due == 0 {
            a.fury_due = ticks + fury;
        }
        if self.dying_on && a.dying_due == 0 {
            a.dying_due = ticks + dying;
        }
    }

    /// The part of `Battle._end` for a unit that is coming back.
    fn end_revival(&mut self, i: usize) {
        let Some(r) = self.agents[i].revival.as_mut() else { return };
        if r.corpse_at > 0 {
            r.corpse_at = 0;
            if r.cooldown_left > 0.0 {
                return;
            }
            self.pay_revival(i);
        }
        self.rise(i);
    }

    fn land_attack(&mut self, i: usize, ai: usize) {
        let t = self.agents[i].target;
        let kind = self.agents[i].attack_kind();
        if t < 0 || !self.alive(t as usize) || kind == BURST {
            return;
        }
        let tgt = t as usize;
        // The crit roll happens for every swing of a unit that can crit, before
        // any damage, so the RNG stream stays aligned with the oracle's.
        let crit = self.agents[i].crit_chance > 0.0
            && (self.rng.random() as f32) * 100.0 < self.agents[i].crit_chance;
        // `C_DefaultAttack.CreateDamage`: damage * damageMult (BattleFury), then critMult.
        let dmg = self.agents[i].damage_now()
            * self.agents[i].fury_mult
            * if crit { self.agents[i].crit_mult } else { 1.0 };
        // The punch goes with the first attack, a shot at its launch.
        let a = &mut self.agents[i];
        if let Some(punch) = a.punch.as_mut().filter(|p| p.loaded) {
            a.fury_mult /= punch.mult;
            punch.loaded = false;
        }
        if a.disguised {
            a.reveal(); // `TryResetUnit` hears of the same damage
        }
        let team = self.agents[i].team;
        let bodies = self.agents[i].body + self.agents[tgt].body;
        // A plain blow does not bounce.
        let rebounds = self.agents[i].rebounds.filter(|_| !self.agents[i].has(S_BLIND));
        let mut shot = Projectile {
            x: self.agents[i].x,
            y: self.agents[i].y,
            target: tgt,
            damage: dmg,
            speed: self.agents[i].projectile_speed,
            end_speed: self.agents[i].projectile_end_speed,
            ease: self.agents[i].projectile_ease,
            age: 0.0,
            team,
            splash_percent: self.agents[i].proj_splash_percent,
            splash_radius: self.agents[i].proj_splash_radius,
            attacker: i as i32,
            dtype: DT_PHYSICAL,
            bounces: rebounds.map_or(0, |r| r.count),
            share: rebounds.map_or(0.0, |r| r.share),
            struck: None,
            ray: 0.0,
        };
        if kind == FLY || (kind == NEAR && !self.near(i, tgt, NEAR_REACH + bodies)) {
            self.projectiles.push(shot);
        } else if kind == SHOVE {
            // `C_KnockbackAttack.Interact`, as `Battle.land_attack` has it.
            self.shove(i, tgt, dmg);
            for o in 0..self.agents.len() {
                if o != tgt
                    && self.agents[o].team != team
                    && self.alive(o)
                    && self.near(tgt, o, SHOVE_RADIUS)
                {
                    self.shove(i, o, dmg);
                }
            }
        } else {
            // A ray has run its course by now, and its bounces go on from there.
            shot.ray = rebounds.map_or(0.0, |r| r.ray / self.pace(i, ai));
            shot.age = shot.ray;
            if shot.ray <= 0.0 {
                shot.bounces = 0;
            }
            shot.splash_percent = self.agents[i].splash_percent;
            shot.splash_radius = self.agents[i].splash_radius;
            let onward = self.land(shot);
            self.projectiles.extend(onward);
        }
    }

    /// `Battle.blind`.
    fn blind(&mut self, by: usize, tgt: usize) {
        let seconds = self.agents[by].blinds;
        if seconds <= 0.0 || !self.living(tgt) {
            return;
        }
        let sees = !self.agents[tgt].has(S_BLIND);
        self.agents[tgt].apply_status(S_BLIND, seconds);
        if sees {
            self.new_attack(tgt);
        }
    }

    /// `Battle.new_attack`, each time a unit goes blind or sees again.
    fn new_attack(&mut self, i: usize) {
        self.cancel_all(i);
        self.stop_walking(i);
        let a = &mut self.agents[i];
        a.target = -1;
        let rate = a.attack_rate();
        let Some(act) = a.actions.iter_mut().find(|x| x.kind == K_ATTACK) else { return };
        (act.variant, act.search_at, act.followed_at) = (0, 0, -2);
        std::mem::swap(&mut act.clips, &mut a.blow.clips);
        std::mem::swap(&mut act.variants, &mut a.blow.variants);
        if act.cooldown < FOREVER {
            act.attack_ready(rate); // a SciTower has no attack (`CantAttack`)
        }
    }

    /// `Battle.call_lightning`.
    fn call_lightning(&mut self, i: usize, target: usize, dtype: i32) {
        let Some((chance, damage)) = self.agents[i].storm else { return };
        if dtype & DT_PHYSICAL != 0
            && dtype & (DT_SECONDARY | DT_REFLECTED) == 0
            && (chance >= 100.0 || (self.rng.random() as f32) * 100.0 < chance)
        {
            let due = self.ticks + self.in_ticks(LIGHTNING_TIME);
            self.strikes.push(Strike { due, target, caster: i, damage, lightning: true });
        }
    }

    /// `Battle.lightning`.
    fn lightning(&mut self, i: usize, tgt: usize, dmg: f32, ai: Option<usize>) {
        if let Some(chain) = self.agents[i].chain {
            self.chain_lightning(i, ai, tgt, dmg, chain);
            return;
        }
        let voided = self.agents[tgt].voided;
        if self.hit(self.agents[i].team, tgt, dmg, true, i as i32)
            && self.agents[tgt].voided == voided
        {
            self.blind(i, tgt);
        }
    }

    /// `Battle.chain_lightning`.
    fn chain_lightning(
        &mut self,
        i: usize,
        ai: Option<usize>,
        tgt: usize,
        dmg: f32,
        chain: Rebound,
    ) {
        let ray = chain.ray / ai.map_or(1.0, |ai| self.pace(i, ai));
        self.projectiles.push(Projectile {
            x: self.agents[tgt].x,
            y: self.agents[tgt].y,
            target: tgt,
            damage: self.damage_bonus(i, dmg, DT_MAGICAL),
            speed: 0.0,
            end_speed: 0.0,
            ease: 0.0,
            age: chain.ray,
            team: self.agents[i].team,
            splash_percent: 0.0,
            splash_radius: 0.0,
            attacker: i as i32,
            dtype: DT_MAGICAL | DT_REFLECTED,
            bounces: chain.count,
            share: chain.share,
            struck: Some(Vec::new()),
            ray,
        });
    }

    /// A hit that also pushes the unit away, unless it was evaded.
    fn shove(&mut self, i: usize, tgt: usize, dmg: f32) {
        if self.hit(self.agents[i].team, tgt, dmg, false, i as i32) {
            let (x, y) = (self.agents[i].x, self.agents[i].y);
            let slow = SHOVE_PUSH.1 * self.agents[tgt].sustain;
            self.push(tgt, x, y, SHOVE_PUSH.0, slow);
        }
    }

    /// One tick of the agent's action list.
    ///
    /// The base tree puts every action in a dynamic Selector ordered by
    /// priority, so they are tried highest first. A skill (NC-Skill) whose
    /// gates fail returns Failure and the next action is tried; the default
    /// attack (NC-DefaultAttack) always consumes the tick once reached, either
    /// swinging, waiting out its cooldown, or walking toward the target.
    fn tick_actions(&mut self, i: usize) {
        // `Guard "AttackGuard"`, one token per unit across all its action
        // trees: while one action is swinging or recovering, no other starts.
        // Those above it in the Selector still test their conditions, which
        // may give them a target (`acquire`). NC-BlinkAway has no guard.
        let mut busy = self.agents[i]
            .actions
            .iter()
            .position(|a| a.phase.guarded() && a.kind != K_BLINK);

        for ai in 0..self.agents[i].actions.len() {
            if self.agents[i].actions[ai].kind == K_CIRCLE {
                if self.agents[i].actions[ai].phase != Phase::CastEnd && !self.in_circle(i, ai) {
                    self.cancel(i, ai);
                    if busy == Some(ai) {
                        busy = None;
                    }
                } else if self.tick_circle(i, ai, busy) {
                    return;
                }
                continue;
            }
            match self.agents[i].actions[ai].phase {
                Phase::AttackAnim => {
                    // The Interruptor around the first animation.
                    if !self.still_applicable(i, ai) {
                        if self.agents[i].actions[ai].kind == K_DASH {
                            self.dash(i, ai); // the Parallel ticks all its children
                        }
                        self.cancel(i, ai);
                        if self.agents[i].actions[ai].kind == K_ATTACK {
                            return;
                        }
                        busy = None;
                        continue;
                    }
                    if self.agents[i].actions[ai].kind == K_JUGGERNAUT
                        && self.ticks < self.agents[i].actions[ai].over_at
                    {
                        self.advance(i, ai);
                        return;
                    }
                    let left = run_down(self.agents[i].actions[ai].anim, self.dt);
                    self.agents[i].actions[ai].anim = left;
                    if self.agents[i].actions[ai].kind == K_DASH {
                        // The charge runs beside the animation and is over
                        // when both are; it has no recovery.
                        self.dash(i, ai);
                        if left <= 0.0 && self.agents[i].actions[ai].reached {
                            self.agents[i].actions[ai].phase = Phase::Gate;
                        }
                        return;
                    }
                    if self.agents[i].actions[ai].kind == K_SWOOP {
                        self.tick_swoop(i, ai);
                        return;
                    }
                    let picks_at = self.agents[i].actions[ai].picks_at;
                    if left > 0.0 && picks_at != 0 && self.ticks >= picks_at {
                        self.blink_pick(i, ai);
                    }
                    if left <= 0.0 {
                        // `CastCommitPoint`: an ordinary skill pays here.
                        if !self.agents[i].actions[ai].pays_at_start() {
                            let cost = self.agents[i].actions[ai].mana_cost;
                            self.agents[i].mana = (self.agents[i].mana - cost).max(0.0);
                        }
                        self.agents[i].actions[ai].phase =
                            if self.agents[i].actions[ai].kind == K_DEVOUR {
                                Phase::Grab
                            } else {
                                Phase::RecoveryAnim
                            };
                        self.fire_effect(i, ai);
                        // `C_OnSkillCastedSkill` hangs off the skill cast, not
                        // the swing, so the default attack does not fire it. A
                        // Juggernaut did as it started.
                        if !self.agents[i].on_cast.is_empty()
                            && !matches!(self.agents[i].actions[ai].kind, K_ATTACK | K_JUGGERNAUT)
                        {
                            self.fire_on_cast(i, Cast::Action(ai));
                        }
                        let recovery = self.animation(i, ai, true);
                        self.agents[i].actions[ai].anim = recovery;
                        if recovery <= 0.0 {
                            // Without a recovery clip the action is over now.
                            self.agents[i].actions[ai].phase = Phase::Gate;
                        } else if self.agents[i].actions[ai].kind == K_JUGGERNAUT {
                            // Nothing has stopped its walk.
                            self.agents[i].intent_follow = self.agents[i].running;
                        }
                    }
                    return;
                }
                Phase::RecoveryAnim => {
                    let left = run_down(self.agents[i].actions[ai].anim, self.dt);
                    self.agents[i].actions[ai].anim = left;
                    if left <= 0.0 {
                        self.agents[i].actions[ai].phase = Phase::Gate;
                    } else if self.agents[i].actions[ai].kind == K_SWOOP {
                        self.swoop_land(i, ai);
                    } else if self.agents[i].actions[ai].kind == K_JUGGERNAUT {
                        self.agents[i].intent_follow = self.agents[i].running;
                    }
                    return;
                }
                Phase::Grab | Phase::Hold => {
                    let left = run_down(self.agents[i].actions[ai].anim, self.dt);
                    self.agents[i].actions[ai].anim = left;
                    if left <= 0.0 {
                        if self.agents[i].actions[ai].phase == Phase::Hold {
                            self.bite(i, ai);
                        } else {
                            self.agents[i].actions[ai].phase = Phase::Hold;
                            self.agents[i].actions[ai].anim = BITE_EVERY;
                        }
                    }
                    return;
                }
                _ => {
                    let act = &self.agents[i].actions[ai];
                    let (kind, range, cost) = (act.kind, act.range, act.mana_cost);
                    let cooling = act.cooldown_left > 0.0;

                    if kind == K_ATTACK {
                        if !self.acquire(i, ai) {
                            if self.search(i, ai) {
                                self.agents[i].intent_follow = true;
                                self.agents[i].running = true;
                            }
                            return;
                        }
                        // StopIfRunning: a unit that walked here swings at
                        // once, whatever its cooldown.
                        if self.agents[i].running || !cooling {
                            self.start(i, ai);
                        }
                        return;
                    }

                    // NC-PassiveSkill: a unit that retreats does nothing else. It
                    // asks for no mana, and a silence or a taunt does not stop it.
                    if kind == K_RETREAT {
                        self.check_retreat(i);
                        if !self.may_retreat(i) {
                            continue;
                        }
                        self.cancel_all(i);
                        let medic = self.agents[i].retreat.map_or(i, |r| r.aim as usize);
                        let (a, o) = (&self.agents[i], &self.agents[medic]);
                        if (o.x - a.x).powi(2) + (o.y - a.y).powi(2) < range * range {
                            self.stop_walking(i);
                        } else {
                            self.agents[i].intent_follow = self.search(i, ai);
                        }
                        return;
                    }

                    // NC-TankCSkill, which the Monk's skill has too, has no gate but
                    // the group and no guard, so it breaks into whatever the unit is
                    // doing below it.
                    if kind == K_TANK || kind == K_SPIRIT_LINK {
                        let a = &self.agents[i];
                        if a.tank_group != 0 && kind == K_TANK
                            || a.link_group.is_some() && kind == K_SPIRIT_LINK
                        {
                            if let Some(running) = busy {
                                self.cancel(i, running);
                            }
                            self.start(i, ai);
                            return;
                        }
                        continue;
                    }

                    // NC-BlinkAway asks only whether something has set it off, and
                    // has no guard either.
                    if kind == K_BLINK {
                        if self.agents[i].actions[ai].count != 0 {
                            self.try_blink(i, ai);
                        }
                        if self.agents[i].actions[ai].struck {
                            self.start(i, ai);
                            return;
                        }
                        continue;
                    }

                    // NC-DodgeCSkill, which asks the same and is over at once.
                    if kind == K_DODGE {
                        let struck = self.agents[i].actions[ai].struck;
                        let foe = if struck { self.pick_target(i, ai) } else { -1 };
                        if foe >= 0 {
                            self.cancel_all(i);
                            self.stop_walking(i);
                            self.jump_back(i, ai, foe as usize);
                            return;
                        }
                        continue;
                    }

                    // NC-HealCSkill: a Medic with the mana goes to a hurt ally
                    // and waits out the cooldown there, and either stops what is
                    // running below it. Like the attack it casts as it arrives.
                    if self.agents[i].actions[ai].medic() {
                        if self.agents[i].mana < cost - MANA_TIE || self.agents[i].cant_cast() {
                            continue;
                        }
                        let runs = if self.acquire(i, ai) {
                            cooling && !self.agents[i].running
                        } else if self.search(i, ai) {
                            self.agents[i].intent_follow = true;
                            self.agents[i].running = true;
                            true
                        } else if self.agents[i].actions[ai].lost_at == self.ticks {
                            true // the answer to the search is still to come
                        } else {
                            continue;
                        };
                        if runs {
                            if let Some(below) = busy {
                                self.cancel(i, below);
                            }
                            return;
                        }
                        if busy.is_none() {
                            self.start(i, ai);
                            return;
                        }
                        continue;
                    }

                    // NC-CollectLeeches: once hurt enough and off its cooldown
                    // the unit goes to a Leech, which stops what is running below
                    // it. It has no `IsEnoughMana`, which is what refuses a
                    // skill to a unit that cannot cast.
                    if kind == K_COLLECT {
                        let a = &self.agents[i];
                        let missing = a.max_hp() - a.hp;
                        if missing <= LEECH_NEED * a.actions[ai].amount || cooling {
                            continue;
                        }
                        if !self.leech_ready(i, ai) {
                            if !self.search(i, ai) {
                                continue;
                            }
                            self.agents[i].intent_follow = true;
                            self.agents[i].running = true;
                            if let Some(below) = busy {
                                self.cancel(i, below);
                            }
                            return;
                        }
                        if busy.is_none() {
                            self.start(i, ai);
                            return;
                        }
                        continue;
                    }

                    // NC-Skill gates: mana, then cooldown, then ReadyToAct.
                    // Any failure falls through to the next action. A unit that
                    // is silenced or taunted has no mana for any of them; a
                    // grouped cast also needs its partners
                    // (`HasUnitsForSubgroup`); range 0 marks a self cast.
                    let ready = self.agents[i].mana >= cost - MANA_TIE
                        && !cooling
                        && !self.agents[i].cant_cast()
                        && match kind {
                            K_HEAL_BOT => self.heal_bot_ready(i, ai),
                            K_BARRAGE => !self.far_enemies(i, ai).is_empty(),
                            K_SHOWER => self.shower_ready(i, ai),
                            K_DRAIN => self.agents[i].has(S_EMPTY) && self.acquire(i, ai),
                            K_DASH => self.dash_ready(i, ai),
                            K_TOSS => self.toss_ready(i, ai),
                            K_SWOOP => {
                                let team = self.agents[i].team;
                                self.agents.iter().any(|o| o.team != team && o.alive())
                            }
                            // `C_StatBonusCastSkill.ReadyToAct`; a Tank's skill has a range.
                            K_BUFF_SELF if range <= 0.0 => !self.holds(i, source_key(i, 0, ai)),
                            // `shield_ready`.
                            K_SHIELD => {
                                let whole = self.agents[i].actions[ai].amount;
                                self.agents[i].shield.is_none_or(|left| left < whole)
                            }
                            _ => range <= 0.0 || self.acquire(i, ai),
                        };
                    if ready && busy.is_none() {
                        self.start(i, ai);
                        return;
                    }
                }
            }
        }
    }

    fn start(&mut self, i: usize, ai: usize) {
        // What is under way below it and needs no guard gives way.
        for below in 0..self.agents[i].actions.len() {
            if below != ai && self.agents[i].actions[below].phase != Phase::Gate {
                self.cancel(i, below);
            }
        }
        self.stop_walking(i);
        self.agents[i].actions[ai].phase = Phase::AttackAnim;
        let variants = self.agents[i].actions[ai].variants;
        if variants > 1 {
            self.agents[i].actions[ai].variant = self.rng.choice(variants);
        }
        self.agents[i].actions[ai].anim = self.animation(i, ai, false);
        // M_Action tracks elapsedCooldown, so it runs during the animations.
        // A cast that is stopped first gets it back (`cancel`).
        let cd = self.agents[i].actions[ai].cooldown;
        self.agents[i].actions[ai].cooldown_left = cd;
        self.agents[i].actions[ai].since = 0.0;
        if self.agents[i].actions[ai].pays_at_start() {
            let mut cost = self.agents[i].actions[ai].mana_cost;
            // Despiritualization puts a price on the attack alone.
            if self.agents[i].actions[ai].kind == K_ATTACK {
                cost += self.agents[i].attack_tolls.iter().map(|t| t.1).sum::<f32>();
            }
            self.agents[i].mana = (self.agents[i].mana - cost).max(0.0);
        }
        if self.agents[i].actions[ai].kind == K_BARRAGE {
            self.barrage_pick(i, ai);
        }
        if self.agents[i].actions[ai].kind == K_TOSS {
            self.toss_start(i, ai);
        }
        if self.agents[i].actions[ai].kind == K_BLINK {
            let event = self.agents[i].actions[ai].amount;
            let picks_at = if event > 0.0 { self.ticks + self.in_ticks(event) } else { 0 };
            let act = &mut self.agents[i].actions[ai];
            (act.struck, act.picks_at, act.place) = (false, picks_at, None);
            self.agents[i].aloft = true;
        }
        if self.agents[i].actions[ai].kind == K_DASH {
            let act = &mut self.agents[i].actions[ai];
            act.charge_speed = DASH_START;
            act.knocked.clear();
            act.reached = false;
            self.dash(i, ai);
        }
        if self.agents[i].actions[ai].kind == K_SWOOP {
            self.swoop_pick(i, ai);
            let act = &mut self.agents[i].actions[ai];
            act.reached = false;
            act.clip = Clip::In;
            act.strikes_at = 0;
            act.landing = None;
            self.agents[i].aloft = true;
            self.tick_swoop(i, ai);
        }
        if self.agents[i].actions[ai].kind == K_JUGGERNAUT {
            // `juggernaut_start`. The cast ends by its tick and not by its clip.
            let act = &self.agents[i].actions[ai];
            let first = self.ticks + self.in_ticks(act.amount);
            let over = self.ticks + self.in_ticks(act.duration);
            let act = &mut self.agents[i].actions[ai];
            (act.strikes_at, act.over_at, act.anim) = (first, over, 0.0);
            if !self.agents[i].on_cast.is_empty() {
                self.fire_on_cast(i, Cast::Action(ai));
            }
            self.advance(i, ai);
        }
        if self.agents[i].actions[ai].kind == K_ATTACK && self.agents[i].attack_kind() == BURST {
            self.agents[i].hp = 0.0; // `C_BurstAttack.StartExecution`
        }
    }

    /// Mirrors `Battle.group_tanks`: three Tanks near one another cast together,
    /// and with Mass Taunt all that are ready.
    fn group_tanks(&mut self) {
        for team in 0..2 {
            let mut ready: Vec<usize> =
                self.tanks[team].iter().copied().filter(|&i| self.tank_ready(i)).collect();
            if ready.len() >= TANK_GROUP
                && self.agents[ready[0]].actions.iter().any(|x| x.mass_taunt())
            {
                self.tank_groups += 1;
                for j in ready {
                    self.agents[j].tank_group = self.tank_groups;
                }
                continue;
            }
            while ready.len() >= TANK_GROUP {
                let Some(first) = ready.pop() else { break };
                if self.agents[first].tank_group != 0 {
                    continue;
                }
                let (x, y) = (self.agents[first].x, self.agents[first].y);
                let mut others: Vec<(f32, usize)> = ready
                    .iter()
                    .map(|&j| {
                        let o = &self.agents[j];
                        ((o.x - x).powi(2) + (o.y - y).powi(2), j)
                    })
                    .collect();
                others.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut group = vec![first];
                for (_, j) in others {
                    let o = &self.agents[j];
                    let half = o.body / 2.0;
                    let joins = o.tank_group == 0
                        && group.iter().any(|&m| {
                            self.near(m, j, TANK_SPACING + self.agents[m].body + half)
                        });
                    if joins {
                        group.push(j);
                        if group.len() == TANK_GROUP {
                            break;
                        }
                    }
                }
                if group.len() == TANK_GROUP {
                    self.tank_groups += 1;
                    for j in group {
                        self.agents[j].tank_group = self.tank_groups;
                    }
                }
            }
        }
    }

    /// Mirrors `Battle.group_links`: three Monks that could cast do it together,
    /// and which units they will link is settled now.
    fn group_links(&mut self) {
        if self.monks.iter().all(|m| m.len() < LINK_GROUP) {
            return;
        }
        self.leave_dead_links();
        for g in 0..self.link_groups.len() {
            if !self.link_groups[g].over {
                self.keep_related(g);
            }
        }
        for team in 0..2 {
            let mut ready: Vec<usize> = self.monks[team]
                .iter()
                .copied()
                .filter(|&i| !self.agents[i].link_busy && self.link_ready(i))
                .collect();
            if ready.len() < LINK_GROUP {
                continue;
            }
            let (mut late, mut others) = (Vec::new(), Vec::new());
            for i in 0..self.agents.len() {
                let a = &self.agents[i];
                if a.team != team as i32 || a.link_busy || !a.present() {
                    continue;
                }
                if a.link_action().is_none() {
                    others.push(i);
                } else if self.no_link_yet[team] && a.link.is_none() && !ready.contains(&i) {
                    late.push(i);
                }
            }
            let most = self.agents[ready[0]].link_action().map_or(0, |x| x.count.max(0) as usize);
            let mut lead = ready[0];
            for &j in &ready[1..] {
                let (a, o) = (&self.agents[lead], &self.agents[j]);
                if o.x + o.y < a.x + a.y {
                    lead = j;
                }
            }
            ready.sort_by(|&j, &k| {
                let (dj, dk) = (self.apart(j, lead), self.apart(k, lead));
                dj.partial_cmp(&dk).unwrap_or(std::cmp::Ordering::Equal)
            });
            while ready.len() >= LINK_GROUP {
                let g = self.link_groups.len();
                let mut units: Vec<usize> = ready.drain(..LINK_GROUP).collect();
                for &m in &units {
                    self.agents[m].link_group = Some(g);
                }
                if ready.len() < LINK_GROUP {
                    // One or two are left over: they are units like the others.
                    let spare = if self.no_link_yet[team] {
                        ready.len()
                    } else {
                        most.saturating_sub(LINK_GROUP + others.len() + late.len()).min(ready.len())
                    };
                    late.extend(ready.drain(..spare));
                }
                let n = most.min(late.len());
                units.extend(late.drain(..n).rev());
                self.join_nearest(&mut units, &mut others, most - n);
                for &m in &units {
                    self.agents[m].link_busy = true;
                }
                let mut related = Vec::new();
                for &m in &units {
                    let Some(li) = self.agents[m].link else { continue };
                    for k in 0..self.links[li].members.len() {
                        let o = self.links[li].members[k];
                        if self.living(o) && !self.agents[o].link_busy {
                            self.agents[o].link_busy = true;
                            related.push(o);
                        }
                    }
                }
                for some in [&mut ready, &mut late, &mut others] {
                    some.retain(|&o| !self.agents[o].link_busy);
                }
                self.link_groups.push(LinkGroup { units, related, ..LinkGroup::default() });
            }
        }
    }

    /// The square of the distance between two units' middles.
    #[inline]
    fn apart(&self, i: usize, j: usize) -> f32 {
        let (a, o) = (&self.agents[i], &self.agents[j]);
        (a.x - o.x).powi(2) + (a.y - o.y).powi(2)
    }

    /// Mirrors `Battle._join_nearest`.
    fn join_nearest(&self, units: &mut Vec<usize>, others: &mut Vec<usize>, n: usize) {
        let mut far = vec![f32::INFINITY; others.len()];
        let mut seen = 0;
        for _ in 0..n.min(others.len()) {
            let mut pick = 0;
            for k in 0..others.len() {
                for &m in &units[seen..] {
                    far[k] = far[k].min(self.apart(others[k], m));
                }
                if far[k] < far[pick] {
                    pick = k;
                }
            }
            seen = units.len();
            far.remove(pick);
            units.push(others.remove(pick));
        }
    }

    /// Mirrors `Battle._link_ready`.
    fn link_ready(&self, i: usize) -> bool {
        let a = &self.agents[i];
        let Some(act) = a.link_action() else { return false };
        let held: f32 = a.actions.iter().map(|x| x.reserved()).sum();
        a.present()
            && act.phase == Phase::Gate
            && act.cooldown_left <= 0.0
            && !(a.spawning || a.has(S_STUN) || a.cant_cast())
            && a.mana - held >= act.mana_cost - MANA_TIE
    }

    /// Mirrors `Battle._keep_related`.
    fn keep_related(&mut self, g: usize) {
        let mut related = std::mem::take(&mut self.link_groups[g].related);
        related.retain(|&m| {
            let a = &mut self.agents[m];
            a.link_busy = a.hp > 0.0 && a.link.is_some();
            a.link_busy
        });
        self.link_groups[g].related = related;
    }

    /// Mirrors `Battle.leave_broken_links` for the Monks that died. One whose cast is
    /// broken off leaves at once (`cancel`).
    fn leave_dead_links(&mut self) {
        for i in 0..self.agents.len() {
            if self.agents[i].link_group.is_some() && !self.living(i) {
                self.leave_link_group(i);
            }
        }
    }

    fn leave_link_group(&mut self, i: usize) {
        let Some(g) = self.agents[i].link_group.take() else { return };
        self.agents[i].link_busy = false;
        if self.link_groups[g].linked {
            return;
        }
        self.link_groups[g].units.retain(|&m| m != i);
        let units = &self.link_groups[g].units;
        if !units.iter().any(|&m| self.agents[m].link_action().is_some()) {
            for k in 0..units.len() {
                let m = self.link_groups[g].units[k];
                self.agents[m].link_busy = false;
            }
            self.link_groups[g].over = true;
        }
    }

    /// Mirrors `Battle.cast_link`: the first Monk of a group whose cast lands links
    /// its units, and the casts of the other two do nothing.
    fn cast_link(&mut self, i: usize, act: &ActionState) {
        self.leave_dead_links();
        let team = self.agents[i].team as usize;
        self.no_link_yet[team] = false;
        let Some(g) = self.agents[i].link_group else { return };
        if !self.link_groups[g].linked {
            self.keep_related(g);
            let all = |s: &Self| {
                let group = &s.link_groups[g];
                [&group.units[..], &group.related[..]].concat()
            };
            let members = all(self);
            self.fire_cs_link(i, act.duration, &members);
            self.keep_related(g);
            let members = all(self);
            let units: Vec<usize> =
                members.iter().copied().filter(|&m| self.present(m)).collect();
            let li = self.links.len();
            for &m in &units {
                self.agents[m].link = Some(li);
                self.agents[m].link_left = act.duration;
            }
            self.links.push(Link {
                share_pct: act.amount,
                threshold: act.radius,
                members: units,
            });
            for m in members {
                if self.agents[m].link_group.is_none() {
                    self.agents[m].link_busy = false;
                }
            }
            self.link_groups[g].linked = true;
            self.link_groups[g].over = true;
        }
        self.agents[i].link_group = None;
        self.agents[i].link_busy = false;
    }

    /// Mirrors `Battle.share_out`: what the units linked to `tgt` take of its damage.
    fn share_out(&mut self, tgt: usize, li: usize, dealt: f32) -> f32 {
        let (share, threshold) = (self.links[li].share_pct, self.links[li].threshold);
        let members = self.links[li].members.clone();
        let (mut rest, mut given) = (dealt * share / 100.0, 0.0);
        if members.iter().any(|&m| m != tgt && self.agents[m].takes_for_link.is_some()) {
            return self.share_apart(tgt, &members, rest);
        }
        let mut room: Vec<f32> = members
            .iter()
            .map(|&m| {
                if m == tgt || !self.living(m) {
                    return 0.0;
                }
                self.agents[m].hp - self.agents[m].max_hp() * threshold / 100.0
            })
            .collect();
        let mut parts = vec![0.0f32; room.len()];
        while rest > LINK_LEAST {
            let takers = room.iter().filter(|&&r| r > 0.0).count();
            if takers == 0 {
                break;
            }
            let each = rest / takers as f32;
            for (part, r) in parts.iter_mut().zip(room.iter_mut()).filter(|(_, r)| **r > 0.0) {
                let takes = each.min(*r);
                *part += takes;
                given += takes;
                rest -= takes;
                *r -= each;
            }
        }
        for (m, part) in members.into_iter().zip(parts) {
            self.take_share(m, part);
        }
        given
    }

    fn take_share(&mut self, m: usize, part: f32) {
        if part > 0.0 && self.living(m) && !self.agents[m].invulnerable() && !self.slips(m) {
            self.lose(m, part, true);
        }
    }

    /// Mirrors `Battle.share_apart` (347): the Tanks of a link take their part of what
    /// is shared, dead or alive, and the others split what is left.
    fn share_apart(&mut self, tgt: usize, members: &[usize], rest: f32) -> f32 {
        let others: Vec<usize> = members.iter().copied().filter(|&m| m != tgt).collect();
        let theirs = others.iter().find_map(|&m| self.agents[m].takes_for_link).unwrap_or(0.0);
        let tanks = others.iter().filter(|&&m| self.agents[m].takes_for_link.is_some()).count();
        let rank = (others.len() - tanks) as f32;
        for &m in &others {
            let part = if self.agents[m].takes_for_link.is_some() {
                rest * theirs / tanks as f32
            } else {
                rest * (1.0 - theirs) / rank
            };
            self.take_share(m, part);
        }
        rest
    }

    /// Mirrors `Battle.group_circles`: three Cultists, or three Scientists,
    /// share one summon, and so do the units of a group that casts where it stands.
    fn group_circles(&mut self) {
        let size = |kind: i32| if kind > 1 { kind as usize } else { CIRCLE };
        if self.summoners.iter().all(|(kind, units)| units.len() < size(*kind)) {
            return;
        }
        for c in 0..self.circles.len() {
            if !self.circles[c].broken && !self.circles[c].members.iter().any(|&m| self.living(m)) {
                self.break_circle(c);
            }
        }
        for side in 0..self.summoners.len() {
            let (kind, units) = &self.summoners[side];
            let kind = *kind;
            let ready: Vec<usize> =
                units.iter().copied().filter(|&i| self.circle_free(i)).collect();
            if ready.len() < size(kind) {
                continue;
            }
            if kind > 1 {
                self.group_in_order(kind, &ready);
                continue;
            }
            let first = self.circles.len();
            for members in self.split_in_threes(&ready) {
                let (mut x, mut y) = (0.0, 0.0);
                for &m in &members {
                    x += self.agents[m].x;
                    y += self.agents[m].y;
                }
                let Some((x, y)) = self.circle_middle(x / CIRCLE as f32, y / CIRCLE as f32) else {
                    break;
                };
                self.circles.push(Circle {
                    kind,
                    x,
                    y,
                    members: members.to_vec(),
                    places: Vec::new(),
                    started: false,
                    summoned: false,
                    summon: None,
                    broken: false,
                });
            }
            for c in first..self.circles.len() {
                if self.circle_places(c) {
                    for m in self.circles[c].members.clone() {
                        self.agents[m].circle = c as i32;
                    }
                } else {
                    self.circles[c].broken = true;
                }
            }
        }
    }

    /// Mirrors `Battle._group_in_order`, for groups of `size`.
    fn group_in_order(&mut self, size: i32, ready: &[usize]) {
        for group in ready.chunks_exact(size as usize) {
            let first = &self.agents[group[0]];
            let (x, y) = clamp_world(first.x + 2.0 * first.body, first.y, 0);
            for &m in group {
                self.agents[m].circle = self.circles.len() as i32;
            }
            self.circles.push(Circle {
                kind: size,
                x,
                y,
                members: group.to_vec(),
                places: Vec::new(),
                started: false,
                summoned: false,
                summon: None,
                broken: false,
            });
        }
    }

    /// Mirrors `Battle._circle_ready`.
    fn circle_free(&self, i: usize) -> bool {
        let a = &self.agents[i];
        let Some(act) = a.actions.iter().find(|x| x.kind == K_CIRCLE) else { return false };
        a.alive()
            && a.circle < 0
            && act.phase == Phase::Gate
            && act.cooldown_left <= 0.0
            && !(a.spawning || a.has(S_STUN) || a.cant_cast())
            && self.free_mana(i) >= act.mana_cost - MANA_TIE
    }

    fn free_mana(&self, i: usize) -> f32 {
        let a = &self.agents[i];
        a.mana - a.actions.iter().map(|x| x.reserved()).sum::<f32>()
    }

    /// Mirrors `Battle._split_in_threes`.
    fn split_in_threes(&self, units: &[usize]) -> Vec<[usize; CIRCLE]> {
        let at = |k: usize| (self.agents[units[k]].x, self.agents[units[k]].y);
        let three_of = |k: usize, left: &[usize]| -> (f32, [usize; CIRCLE]) {
            let (ax, ay) = at(k);
            let mut near: Vec<(f32, usize)> = left
                .iter()
                .filter(|&&j| j != k)
                .map(|&j| ((at(j).0 - ax).powi(2) + (at(j).1 - ay).powi(2), j))
                .collect();
            near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let three = [k, near[0].1, near[1].1];
            let x = three.iter().map(|&j| at(j).0).sum::<f32>() / CIRCLE as f32;
            let y = three.iter().map(|&j| at(j).1).sum::<f32>() / CIRCLE as f32;
            let wide = three
                .iter()
                .map(|&j| (at(j).0 - x).powi(2) + (at(j).1 - y).powi(2))
                .fold(0.0, f32::max);
            (wide, three)
        };
        let (mut best, mut most, mut total) = (Vec::new(), f32::INFINITY, f32::INFINITY);
        for first in 0..units.len() {
            let mut left: Vec<usize> = (0..units.len()).collect();
            let mut split: Vec<[usize; CIRCLE]> = Vec::new();
            let (mut wide, mut both) = (0.0f32, 0.0f32);
            while left.len() >= CIRCLE {
                let (width, mut three) = if split.is_empty() {
                    three_of(first, &left)
                } else {
                    let mut tightest = three_of(left[0], &left);
                    for &k in &left[1..] {
                        let t = three_of(k, &left);
                        if t.0 < tightest.0 {
                            tightest = t;
                        }
                    }
                    tightest
                };
                left.retain(|k| !three.contains(k));
                three.sort_unstable();
                split.push(three);
                wide = wide.max(width);
                both += width;
            }
            if wide < most - NEARER || (wide < most + NEARER && both < total - NEARER) {
                (best, most, total) = (split, wide, both);
            }
            if units.len() == CIRCLE {
                break;
            }
        }
        best.sort_unstable();
        best.into_iter().map(|t| t.map(|k| units[k])).collect()
    }

    /// Mirrors `Battle._circle_middle`.
    fn circle_middle(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let (w, h) = nav::ROOM_SIZE;
        let taken: Vec<(f32, f32)> = self
            .circles
            .iter()
            .filter(|c| {
                c.kind < 2
                    && (!c.broken || (c.kind == 1 && c.summon.is_some_and(|s| self.alive(s))))
            })
            .map(|c| (c.x, c.y))
            .collect();
        let fits = |px: f32, py: f32| {
            (CIRCLE_RADIUS..=w - CIRCLE_RADIUS).contains(&px)
                && (CIRCLE_RADIUS..=h - CIRCLE_RADIUS).contains(&py)
                && taken
                    .iter()
                    .all(|t| (px - t.0).powi(2) + (py - t.1).powi(2) >= CIRCLE_APART * CIRCLE_APART)
        };
        if fits(x, y) {
            return Some((x, y));
        }
        let (r0, c0) = ((y / PLACE_APART).floor() as i32, (x / PLACE_APART).floor() as i32);
        let mut best = None;
        for r in 0..(h / PLACE_APART) as i32 {
            for c in 0..(w / PLACE_APART) as i32 {
                let (dr, dc) = ((r - r0).abs(), (c - c0).abs());
                let key = (dr.max(dc), dr * dr + dc * dc);
                if best.is_some_and(|(least, _)| key >= least) {
                    continue;
                }
                let (px, py) = ((c as f32 + 0.5) * PLACE_APART, (r as f32 + 0.5) * PLACE_APART);
                if fits(px, py) {
                    best = Some((key, (px, py)));
                }
            }
        }
        best.map(|(_, middle)| middle)
    }

    /// Mirrors `Battle._circle_places`.
    fn circle_places(&mut self, c: usize) -> bool {
        let (w, h) = nav::ROOM_SIZE;
        let taken: Vec<(f32, f32)> = self
            .circles
            .iter()
            .filter(|o| !o.broken)
            .flat_map(|o| o.places.iter().copied())
            .collect();
        let (x, y) = (self.circles[c].x, self.circles[c].y);
        let mut radius = CIRCLE_RADIUS;
        while radius > CIRCLE_LEAST - NEARER {
            for turn in 0..12 {
                let places: [(f32, f32); CIRCLE] = std::array::from_fn(|i| {
                    let angle = ((270 + 30 * turn + 120 * i as i32) % 360) as f64;
                    let (sin, cos) = angle.to_radians().sin_cos();
                    (x + radius * cos as f32, y + radius * sin as f32)
                });
                let inside = |p: f32, side: f32| {
                    (PLACE_APART - NEARER..=side - PLACE_APART + NEARER).contains(&p)
                };
                let free = places.iter().all(|&(px, py)| {
                    inside(px, w)
                        && inside(py, h)
                        && taken.iter().all(|&(tx, ty)| {
                            (px - tx).powi(2) + (py - ty).powi(2)
                                >= PLACE_APART * PLACE_APART - NEARER
                        })
                });
                if free {
                    self.circles[c].places = self.deal_places(&self.circles[c].members, places);
                    return true;
                }
            }
            radius -= CIRCLE_RADIUS / 10.0;
        }
        false
    }

    /// Mirrors `Battle._deal_places`.
    fn deal_places(&self, members: &[usize], places: [(f32, f32); CIRCLE]) -> Vec<(f32, f32)> {
        const ORDERS: [[usize; CIRCLE]; 6] =
            [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let (mut best, mut least) = (ORDERS[0], f32::INFINITY);
        for order in ORDERS {
            let mut longest = 0.0f32;
            for (&m, &k) in members.iter().zip(&order) {
                let a = &self.agents[m];
                longest = longest.max((a.x - places[k].0).powi(2) + (a.y - places[k].1).powi(2));
            }
            if longest < least - NEARER {
                (best, least) = (order, longest);
            }
        }
        best.map(|k| places[k]).to_vec()
    }

    /// Mirrors `Battle.place_of`, for a unit that has a circle with places.
    fn place_of(&self, i: usize) -> (f32, f32) {
        let c = &self.circles[self.agents[i].circle as usize];
        c.places[c.members.iter().position(|&m| m == i).unwrap_or(0)]
    }

    fn at_place(&self, i: usize, reach: f32) -> bool {
        if self.circles[self.agents[i].circle as usize].places.is_empty() {
            return true;
        }
        let ((x, y), a) = (self.place_of(i), &self.agents[i]);
        (a.x - x).powi(2) + (a.y - y).powi(2) <= reach * reach
    }

    /// Mirrors `Battle.circle_ready`.
    fn circle_ready(&self, c: usize) -> bool {
        self.circles[c].members.iter().all(|&m| {
            let a = &self.agents[m];
            a.alive() && !a.has(S_STUN) && self.at_place(m, PLACE_KEPT)
        })
    }

    /// Mirrors `Battle.in_circle`.
    fn in_circle(&mut self, i: usize, ai: usize) -> bool {
        let act = &self.agents[i].actions[ai];
        if self.agents[i].circle < 0 {
            return act.phase == Phase::Channel;
        }
        let (c, cost) = (self.agents[i].circle as usize, act.mana_cost);
        let circle = &self.circles[c];
        if circle.started
            || circle.members.iter().all(|&m| self.living(m) && self.free_mana(m) >= cost - MANA_TIE)
        {
            return true;
        }
        self.break_circle(c);
        false
    }

    /// Mirrors `Battle.start_circle`.
    fn start_circle(&mut self, c: usize) {
        self.circles[c].started = true;
        for m in self.circles[c].members.clone() {
            let Some(ai) = self.agents[m].actions.iter().position(|x| x.kind == K_CIRCLE) else {
                continue;
            };
            let act = &mut self.agents[m].actions[ai];
            act.cooldown_left = act.cooldown;
            let cost = act.mana_cost;
            self.agents[m].mana = (self.agents[m].mana - cost).max(0.0);
            if !self.agents[m].on_cast.is_empty() {
                self.fire_on_cast(m, Cast::Action(ai));
            }
        }
    }

    /// Mirrors `Battle.still_channelling`.
    fn still_channelling(&mut self, i: usize) -> bool {
        if self.agents[i].circle < 0 {
            return false;
        }
        let c = self.agents[i].circle as usize;
        let cultists = self.circles[c].kind == 0;
        let summon = self.circles[c]
            .summon
            .filter(|&s| self.alive(s) && (cultists || self.agents[s].spawning));
        let whole = self.circles[c].members.iter().all(|&m| self.living(m));
        let (Some(s), true) = (summon, whole) else {
            self.break_circle(c);
            return false;
        };
        self.agents[s].held = !cultists && !self.circle_ready(c);
        true
    }

    /// Mirrors `Battle.break_circle`.
    fn break_circle(&mut self, c: usize) {
        self.circles[c].broken = true;
        for m in self.circles[c].members.clone() {
            self.agents[m].circle = -1;
        }
        if let Some(s) = self.circles[c].summon {
            if self.alive(s) && (self.circles[c].kind == 0 || self.agents[s].spawning) {
                self.agents[s].hp = 0.0;
            }
        }
    }

    /// Mirrors `Battle.walk_to_place`.
    fn walk_to_place(&mut self, i: usize, ai: usize) {
        let ticks = self.ticks;
        let act = &mut self.agents[i].actions[ai];
        let following = act.followed_at == ticks - 1;
        act.followed_at = ticks;
        if following && ticks < act.search_at {
            return;
        }
        let end = self.place_of(i);
        let next = self.path_to(i, end);
        let a = &mut self.agents[i];
        a.actions[ai].search_at = next;
        a.through = ticks >= a.late_at
            || (a.x - end.0).powi(2) + (a.y - end.1).powi(2) <= PLACE_THROUGH * PLACE_THROUGH;
    }

    /// Mirrors `Battle.path_to`: the cheapest path to a point. Returns the tick of
    /// the next search.
    fn path_to(&mut self, i: usize, end: (f32, f32)) -> i32 {
        let a = &self.agents[i];
        let (inset, cost) = (a.inset, a.node_cost);
        let (here, goal) = (to_cell(a.x, a.y, inset), to_cell(end.0, end.1, inset));
        let mut path = std::mem::take(&mut self.path);
        self.crowd.count_in(i, false);
        if self.crowd.cost_of_open(here, goal, cost) > path_cost(here, goal) {
            self.crowd.begin(here, inset);
            self.crowd.flood(cost, &[Goal { cell: goal, held: 0 }]);
            self.crowd.path_to(here, goal, goal, cost, &mut path);
        } else {
            self.crowd.whole_open_path_to(here, goal, &mut path);
        }
        self.crowd.count_in(i, true);
        let a = &mut self.agents[i];
        a.follower.set_path(&path, a.x, a.y, Some(end));
        self.path = path;
        let wait = SEARCH_EVERY + SEARCH_SPREAD * self.rng.random() as f32;
        self.ticks + self.in_ticks(wait)
    }

    /// Mirrors `Battle.flee`: NC-Fear, for a unit under a fear.
    fn flee(&mut self, i: usize) {
        let a = &self.agents[i];
        let held = !a.stands() || a.has(S_STUN) || a.kb.is_some();
        let cowers = a.fear.is_some_and(|f| f.cowers);
        if held || cowers || a.fear.is_none() {
            self.stop_walking(i);
        }
        if held && !cowers {
            self.agents[i].fear = None;
        }
        if held || cowers {
            return;
        }
        let mut fear = self.agents[i].fear.unwrap_or_default();
        let runs = self.run_away(i, &mut fear);
        self.agents[i].fear = Some(fear);
        if runs {
            self.agents[i].intent_follow = true;
            self.agents[i].running = true;
        } else {
            self.stop_walking(i);
        }
    }

    /// The rest of `Battle.flee`: where to, and whether the unit walks.
    fn run_away(&mut self, i: usize, fear: &mut Fear) -> bool {
        if self.ticks >= fear.look_at {
            let Some((place, cowers)) = self.refuge(i) else {
                return false;
            };
            fear.cowers = cowers;
            if cowers {
                return false;
            }
            fear.look_at = self.ticks + self.in_ticks(FEAR_LOOK);
            if place != fear.place {
                fear.place = place;
                fear.search_at = self.ticks;
            }
        }
        let ((x, y), a) = (fear.place, &self.agents[i]);
        if (a.x - x).powi(2) + (a.y - y).powi(2) <= PLACE_REACHED * PLACE_REACHED {
            return false;
        }
        if self.ticks >= fear.search_at {
            fear.search_at = self.path_to(i, fear.place);
        }
        true
    }

    /// Mirrors `Battle.refuge`: where a frightened unit runs to, and whether it is
    /// there already. None without an enemy to run from.
    fn refuge(&self, i: usize) -> Option<((f32, f32), bool)> {
        let a = &self.agents[i];
        let (ax, ay, body) = (a.x, a.y, a.body);
        let foe = self.nearest(i, |&j| self.agents[j].team != a.team && self.alive(j));
        if foe < 0 {
            return None;
        }
        let (dx, dy) = (ax - self.agents[foe as usize].x, ay - self.agents[foe as usize].y);
        let away = (dx * dx + dy * dy).sqrt();
        let (ux, uy) = if away > 1e-5 { (dx / away, dy / away) } else { (0.0, 0.0) };
        let to_wall = |at: f32, u: f32, size: f32| match u {
            u if u > 0.0 => (size - at) / u,
            u if u < 0.0 => -at / u,
            _ => f32::INFINITY,
        };
        let far = to_wall(ax, ux, ROOM_SIZE.0).min(to_wall(ay, uy, ROOM_SIZE.1));
        let far = if far.is_finite() { far } else { 0.0 };
        let place = closest_inside(ax + ux * far, ay + uy * far, body);
        let there = |(x, y): (f32, f32)| (x - ax).powi(2) + (y - ay).powi(2) < body * body;
        if (place.0 - ax).abs() >= body && (place.1 - ay).abs() >= body {
            return Some((place, there(place)));
        }
        let (mut corner, mut most) = ((0.0, 0.0), -2.0);
        for (x, y) in FEAR_CORNERS.map(to_world) {
            let d = ((x - ax).powi(2) + (y - ay).powi(2)).sqrt();
            let cos = if d > 1e-5 && away > 1e-5 {
                ((x - ax) * ux + (y - ay) * uy) / d
            } else {
                1.0
            };
            if cos > most {
                (corner, most) = ((x, y), cos);
            }
        }
        let place = closest_cell(corner.0, corner.1, |px, py| {
            self.agents.iter().enumerate().all(|(j, o)| {
                j == i
                    || o.team != a.team
                    || !o.stands()
                    || !o.fear.is_some_and(|f| f.cowers)
                    || (o.x - px).powi(2) + (o.y - py).powi(2) > body * body
            })
        });
        Some((place, there(place) || there(corner)))
    }

    /// NC-CultistCSkill, NC-ScientistCSkill and NC-SummonSimpleCSkill for a unit that
    /// is in its circle or group, or past needing one. False if the actions below it
    /// get their turn.
    fn tick_circle(&mut self, i: usize, ai: usize, busy: Option<usize>) -> bool {
        let kind = self.agents[i].actions[ai].count;
        let mut phase = self.agents[i].actions[ai].phase;
        if matches!(phase, Phase::Gate | Phase::Walk | Phase::Wait) {
            let c = self.agents[i].circle as usize;
            if phase == Phase::Gate && !self.circles[c].places.is_empty() {
                let ((x, y), a) = (self.place_of(i), &self.agents[i]);
                let away = ((a.x - x).powi(2) + (a.y - y).powi(2)).sqrt();
                let walk = away / a.speed().max(1e-3);
                self.agents[i].late_at =
                    self.ticks + self.in_ticks((PLACE_LATE * walk).max(PLACE_LATE_LEAST));
            }
            let mut waits = None;
            if phase != Phase::Wait && !self.at_place(i, PLACE_REACHED) {
                self.walk_to_place(i, ai);
                self.agents[i].intent_follow = true;
                self.agents[i].running = true;
                waits = Some(Phase::Walk);
            } else {
                if phase != Phase::Wait {
                    self.stop_walking(i);
                }
                if !self.circles[c].summoned && !self.circle_ready(c) {
                    waits = Some(Phase::Wait);
                }
            }
            if let Some(phase) = waits {
                if let Some(below) = busy {
                    self.cancel(i, below);
                }
                self.agents[i].actions[ai].phase = phase;
                return true;
            }
            if busy.is_some() {
                // The guard is taken: the tree fails and starts over.
                self.agents[i].actions[ai].phase = Phase::Walk;
                return false;
            }
            self.stop_walking(i);
            let variants = self.agents[i].actions[ai].variants;
            if variants > 1 {
                self.agents[i].actions[ai].variant = self.rng.choice(variants);
            }
            self.agents[i].actions[ai].anim = self.animation(i, ai, false);
            let first = !self.circles[c].started;
            if first {
                self.start_circle(c);
            }
            // But for the Cultists the summon comes at once, whatever their clip, and
            // the Scientists' tree does not wait for the clip.
            if first && kind != 0 {
                self.circle_summon(i, ai);
            }
            if kind != 1 {
                self.agents[i].actions[ai].phase = Phase::AttackAnim;
                return true;
            }
            phase = Phase::Channel;
        }
        if phase != Phase::Channel {
            let left = run_down(self.agents[i].actions[ai].anim, self.dt);
            self.agents[i].actions[ai].anim = left;
            if left > 0.0 {
                return true;
            }
            match phase {
                Phase::AttackAnim => {
                    self.circle_summon(i, ai);
                    let recovery = self.animation(i, ai, true);
                    self.agents[i].actions[ai].anim = recovery;
                    self.agents[i].actions[ai].phase = Phase::RecoveryAnim;
                    if recovery > 0.0 {
                        return true;
                    }
                }
                Phase::CastEnd => {
                    self.agents[i].actions[ai].phase = Phase::Gate;
                    return true;
                }
                _ => {}
            }
        }
        self.agents[i].actions[ai].phase = if self.still_channelling(i) {
            Phase::Channel
        } else if kind == 0 && self.agents[i].actions[ai].amount > 0.0 {
            self.agents[i].actions[ai].anim = self.agents[i].actions[ai].amount;
            Phase::CastEnd
        } else {
            Phase::Gate
        };
        true
    }

    /// Mirrors `sim.actions.effect_summon`.
    fn circle_summon(&mut self, i: usize, ai: usize) {
        if self.agents[i].circle < 0 {
            return;
        }
        let c = self.agents[i].circle as usize;
        if self.circles[c].summoned {
            return;
        }
        self.circles[c].summoned = true;
        let act = &self.agents[i].actions[ai];
        let (template, spawn, tentacle) = (act.template, act.duration, act.count == 0);
        let middle = (self.circles[c].x, self.circles[c].y);
        let new = self.summon(i, template, spawn, Some(middle), true);
        if let Some(s) = new {
            self.agents[s].intangible = tentacle;
        }
        self.circles[c].summon = new;
    }

    /// Mirrors `Battle._tank_ready`.
    fn tank_ready(&self, i: usize) -> bool {
        let a = &self.agents[i];
        let Some(act) = a.actions.iter().find(|x| x.kind == K_TANK) else { return false };
        if !a.alive() || a.tank_group != 0 || a.has(S_STUN) || a.cant_cast() {
            return false;
        }
        let held: f32 = a.actions.iter().map(|x| x.reserved()).sum();
        act.cooldown_left <= 0.0
            && a.mana - held >= act.mana_cost - MANA_TIE
            && (0..self.agents.len()).any(|j| {
                let o = &self.agents[j];
                o.team != a.team
                    && o.present()
                    && self.near(i, j, act.tank_range() + a.body + o.body / 2.0)
            })
    }

    /// Mirrors `Battle.leave_tank_group`: the first Tank of a group whose cast
    /// lands ends the group. False if `i` is in none any more. With Mass Taunt
    /// every Tank of the side goes on from this one's elapsed time, against a
    /// cooldown one step longer.
    fn leave_tank_group(&mut self, i: usize) -> bool {
        let group = self.agents[i].tank_group;
        if group == 0 {
            return false;
        }
        for a in self.agents.iter_mut().filter(|a| a.tank_group == group) {
            a.tank_group = 0;
        }
        let team = self.agents[i].team;
        let since = self.agents[i]
            .actions
            .iter()
            .find(|x| x.mass_taunt())
            .map(|x| x.cooldown - x.cooldown_left);
        if let Some(since) = since {
            for a in self.agents.iter_mut().filter(|a| a.team == team) {
                if let Some(act) = a.actions.iter_mut().find(|x| x.kind == K_TANK) {
                    act.cooldown += act.amount;
                    act.cooldown_left = (act.cooldown - since).max(0.0);
                }
            }
        }
        true
    }

    /// Mirrors `Battle.taunt`: the enemies around drop their target, and for
    /// `duration` attack nobody but who has them taunted and cast no skill. The
    /// taunt of a Panic (not `tank`) takes the target of the units it lands on
    /// alone, and of those only where nobody else has them taunted.
    fn taunt(&mut self, i: usize, duration: f32, range: f32, tank: bool) {
        let (team, own) = (self.agents[i].team, self.agents[i].body);
        let hit = self.all_around(i, range + TAUNT_EXTRA, team, true, 1.0, 0.5);
        for &j in &hit {
            if tank {
                self.agents[j].target = -1;
            }
            let reach = range + TAUNT_EXTRA + own / 2.0 + self.agents[j].body;
            if self.resists(j, Q_NEGATIVE) || !self.near(i, j, reach) {
                continue;
            }
            let a = &mut self.agents[j];
            if a.taunts.is_empty() && a.target != i as i32 {
                a.target = -1;
            }
            a.taunts.retain(|t| t.0 != i);
            a.taunts.push((i, duration));
        }
        if tank && !self.agents[i].on_taunt.is_empty() {
            self.fire_on_taunt(i, &hit, duration);
        }
    }

    /// Mirrors `mutations.fire_on_taunt`: one status per unit and mutation for
    /// as long as the taunt, whichever Tank it came from. Status evasion meets
    /// the stat each time, also when it would only prolong it.
    fn fire_on_taunt(&mut self, i: usize, hit: &[usize], duration: f32) {
        for k in 0..self.agents[i].on_taunt.len() {
            let p = self.agents[i].on_taunt[k].clone();
            if p.kind == P_BRACE {
                self.add_stat_buff(i, duration, &p, source_key(i, 6, k), STACK_PROLONG);
                continue;
            }
            let source = -2 - 2 * k as i32 - self.agents[i].team;
            for &j in hit {
                if p.kind == P_TAUNT_MANA {
                    let tolls = &mut self.agents[j].attack_tolls;
                    match tolls.iter_mut().find(|t| t.0 == source) {
                        Some(t) => t.2 = t.2.max(duration),
                        None => tolls.push((source, p.amount, duration)),
                    }
                    continue;
                }
                if self.resists(j, Q_NEGATIVE) {
                    continue;
                }
                self.prolong_stats(j, duration, &p.stats[..p.nstats], source);
            }
        }
    }

    /// Mirrors `Battle._tick_taunts`: a taunt ends with its time or its taunter,
    /// and the target goes with it.
    fn tick_taunts(&mut self, i: usize) {
        let mut taunts = std::mem::take(&mut self.agents[i].taunts);
        let target = self.agents[i].target;
        for t in taunts.iter_mut() {
            t.1 = run_down(t.1, self.dt);
            if target == t.0 as i32 && (t.1 <= 0.0 || !self.living(t.0)) {
                self.agents[i].target = -1;
            }
        }
        taunts.retain(|&(j, left)| left > 0.0 && self.living(j));
        self.agents[i].taunts = taunts;
    }

    fn preferred_velocity(&mut self, i: usize) -> (f32, f32) {
        if self.agents[i].kb.is_some() || self.agents[i].has(S_STUN) {
            return (0.0, 0.0);
        }
        if self.agents[i].charging || !self.agents[i].intent_follow {
            return (0.0, 0.0);
        }
        let (dt, ticks) = (self.dt, self.in_ticks(STUCK_AFTER));
        let a = &mut self.agents[i];
        let (x, y, speed) = (a.x, a.y, a.speed());
        let stuck = a.follower.moved(x, y, speed * dt, ticks);
        let (ux, uy, left) = a.follower.steer(x, y, speed * dt);
        if stuck {
            self.raise_node_cost(i);
        }
        let speed = speed.min(left / dt);
        (ux * speed, uy * speed)
    }

    fn step(&mut self) {
        self.ticks += 1;
        if !self.bombs.is_empty() {
            let bombs = std::mem::take(&mut self.bombs);
            for &bomb in &bombs {
                if self.ticks >= bomb.due {
                    self.bomb_lands(bomb);
                }
            }
            self.bombs = bombs;
            let now = self.ticks;
            self.bombs.retain(|x| now < x.due);
        }
        if !self.barrages.is_empty() {
            let mut bars = std::mem::take(&mut self.barrages);
            bars.retain_mut(|bar| self.bombard(bar));
            self.barrages = bars;
        }
        if !self.leeches.is_empty() {
            let shots = std::mem::take(&mut self.leeches);
            for &shot in &shots {
                if self.ticks >= shot.due {
                    self.leech_lands(shot);
                }
            }
            self.leeches = shots;
            let now = self.ticks;
            self.leeches.retain(|s| now < s.due);
        }
        if !self.landings.is_empty() {
            let landings = std::mem::take(&mut self.landings);
            for &landing in &landings {
                if self.ticks >= landing.due {
                    self.blow(landing);
                }
            }
            self.landings = landings;
            let now = self.ticks;
            self.landings.retain(|x| now < x.due);
        }
        if !self.eggs.is_empty() {
            let eggs = std::mem::take(&mut self.eggs);
            for &egg in &eggs {
                if self.ticks >= egg.due {
                    self.egg_breaks(egg);
                }
            }
            self.eggs = eggs;
            let now = self.ticks;
            self.eggs.retain(|x| now < x.due);
        }
        if !self.strikes.is_empty() {
            let strikes = std::mem::take(&mut self.strikes);
            for x in &strikes {
                if self.ticks >= x.due && self.alive(x.target) {
                    let team = self.agents[x.caster].team;
                    if x.lightning {
                        self.lightning(x.caster, x.target, x.damage, None);
                    } else {
                        self.hit(team, x.target, x.damage, true, x.caster as i32);
                    }
                }
            }
            self.strikes = strikes;
            let now = self.ticks;
            self.strikes.retain(|x| now < x.due);
        }
        if !self.pulses.is_empty() {
            let pulses = std::mem::take(&mut self.pulses);
            for &x in &pulses {
                if self.ticks >= x.due {
                    self.pulse(x);
                }
            }
            self.pulses = pulses;
            let now = self.ticks;
            self.pulses.retain(|x| now < x.due);
        }
        if !self.mines.is_empty() {
            let mines = std::mem::take(&mut self.mines);
            for &x in &mines {
                if self.ticks >= x.due {
                    self.blow_up(x);
                }
            }
            self.mines = mines;
            let now = self.ticks;
            self.mines.retain(|x| now < x.due);
        }
        if !self.fireballs.is_empty() {
            let balls = std::mem::take(&mut self.fireballs);
            for &x in &balls {
                if x.due > 0 && self.ticks >= x.due {
                    self.fire_blast(x);
                }
            }
            self.fireballs = balls;
            let now = self.ticks;
            self.fireballs.retain(|x| x.due == 0 || now < x.due);
        }
        let n = self.agents.len();
        for i in 0..n {
            if self.agents[i].reviving() {
                self.lie(i);
            }
        }
        let living: Vec<usize> = (0..n).filter(|&i| self.living(i)).collect();
        for (i, a) in self.agents.iter().enumerate() {
            let stands = a.stands() && !a.running && !a.charging && !a.flung;
            self.crowd.hold(i, stands.then(|| Crowd::square(a.x, a.y, a.hold)));
        }
        self.group_tanks();
        self.group_links();
        self.group_circles();

        for &i in &living {
            if self.agents[i].absorbed || self.agents[i].inert {
                // Merged into a MegaNovice earlier this tick, or a Leech, which can
                // still be pushed.
                if self.agents[i].inert {
                    self.slide(i);
                }
                continue;
            }
            // auras and buffs speed the attack cooldown up; skills tick at 1x,
            // matching `rate` in Battle.step
            let rate = self.agents[i].attack_rate();
            for a in self.agents[i].actions.iter_mut() {
                if a.kind == K_ATTACK {
                    a.cool_attack(rate, self.dt);
                } else if a.cooldown_left > 0.0 {
                    a.cooldown_left = run_down(a.cooldown_left, self.dt);
                }
            }
            for ai in 0..self.agents[i].actions.len() {
                let act = &self.agents[i].actions[ai];
                if act.kind == K_JUGGERNAUT && act.phase == Phase::AttackAnim {
                    self.strike_on(i, ai);
                }
            }
            for k in 0..self.agents[i].treeless.len() {
                match self.agents[i].treeless[k] {
                    Cast::Punch => self.load_punch(i),
                    Cast::Cleanse => self.purify(i),
                    Cast::Ward => self.agents[i].run_ward_down(self.dt),
                    _ => self.agents[i].run_revival_down(self.dt),
                }
            }
            if !self.agents[i].buffs.is_empty() {
                let dt = self.dt;
                let mut ended = false;
                for b in self.agents[i].buffs.iter_mut() {
                    b.remaining = run_down(b.remaining, dt);
                    ended |= b.remaining <= 0.0;
                }
                if ended {
                    // A Health bonus that ends keeps the share of health.
                    let a = &mut self.agents[i];
                    a.drop_buffs(|b| b.remaining <= 0.0);
                    if a.disguised && !a.buffs.iter().any(|b| b.source == DISGUISE_KEY) {
                        a.reveal();
                    }
                }
            }
            let dt = self.dt;
            self.agents[i].tick_link(dt);
            let blind = self.agents[i].has(S_BLIND);
            for st in self.agents[i].statuses.iter_mut() {
                if *st > 0.0 {
                    *st = run_down(*st, dt);
                }
            }
            if blind && !self.agents[i].has(S_BLIND) {
                self.new_attack(i);
            }
            if !self.agents[i].taunts.is_empty() {
                self.tick_taunts(i);
            }
            if !self.agents[i].attack_tolls.is_empty() {
                let dt = self.dt;
                let tolls = &mut self.agents[i].attack_tolls;
                tolls.iter_mut().for_each(|t| t.2 = run_down(t.2, dt));
                tolls.retain(|t| t.2 > 0.0);
            }
            // The escalation's two statuses tick here, where `Battle.step` has them.
            if self.agents[i].fury_due > 0 && self.ticks >= self.agents[i].fury_due {
                self.agents[i].fury_mult *= FURY_MULT;
                self.agents[i].fury_due += self.fury_period;
            }
            if self.agents[i].dying_due > 0 && self.ticks >= self.agents[i].dying_due {
                self.dying_dot(i);
                self.agents[i].dying_due += self.dying_period;
            }
            if !self.agents[i].dots.is_empty() {
                self.tick_dots(i);
            }
            self.tick_deferred(i);

            // `C_Unit.ApplyPushKnockback`: the push slows down to a stop, and
            // a wall ends it. A unit still appearing is not moved.
            if !self.agents[i].spawning {
                self.slide(i);
            }

            if self.agents[i].regen_stat != 0 && self.ticks >= self.agents[i].regen_due {
                let every = self.in_ticks(self.agents[i].regen_period);
                let a = &mut self.agents[i];
                a.regen_due += every;
                if a.regen_stat == 1 {
                    a.mana = (a.mana + a.regen_value).min(a.max_mana);
                } else {
                    a.hp = (a.hp + a.regen_value).min(a.max_hp());
                }
            }

            if !self.agents[i].standing.is_empty() {
                self.refresh_standing(i);
            }
            self.agents[i].intent_follow = false;
            self.agents[i].charging = false;
            // `C_FearStatus.RemoveStatus`.
            if self.agents[i].fear.is_some() && !self.agents[i].has(S_PANIC) {
                self.agents[i].fear = None;
                self.stop_walking(i);
            }
            // `living` is taken before the loop, so an agent can be killed by an
            // earlier agent in the same tick and still be walked here. The
            // oracle's tree stops it: NC-BaseUnit's first branch is
            // `ShouldDie -> Die`, which sets the intent to stop and never
            // reaches the action Selector. Without this the core gave a unit a
            // free swing from beyond the grave, which is exactly the swing a
            // death effect makes visible.
            if self.agents[i].hp <= 0.0 {
                self.cancel_all(i);
                self.after_turn(i);
                continue;
            }
            // NC-BaseUnit's second branch: a unit still appearing waits. On the
            // tick its clip is over it drops any push and acts (`EndSpawn`).
            if self.agents[i].spawning {
                if self.agents[i].held {
                    self.after_turn(i);
                    continue;
                }
                if self.agents[i].spawn_left > 0.0 {
                    self.agents[i].spawn_left = run_down(self.agents[i].spawn_left, self.dt);
                    self.after_turn(i);
                    continue;
                }
                self.agents[i].spawning = false;
                self.agents[i].kb = None;
            }
            // NC-BaseUnit stops a unit that is pushed or stunned before it
            // reaches its actions, which cancels a swing, and NC-Fear, which comes
            // next, does the same for a frightened one, that runs (`flee`) unless
            // somebody throws it.
            let afraid = self.agents[i].has(S_PANIC) && self.agents[i].thrown < 0;
            if self.agents[i].kb.is_some() || self.agents[i].has(S_STUN) || afraid {
                self.cancel_all(i);
                if afraid {
                    self.flee(i);
                } else {
                    self.stop_walking(i);
                }
                self.after_turn(i);
                continue;
            }
            // `CanFight`: a unit in a mouth or in a thrower's hands is Disabled.
            if !self.agents[i].swallowed && self.agents[i].thrown < 0 {
                self.tick_actions(i);
            }
            self.after_turn(i);
        }

        self.process_deaths();
        let ticks = self.ticks;
        if let Some(meal) = self.meal.as_mut().filter(|m| m.fed == 0) {
            let before = meal.due.len();
            meal.due.retain(|&t| t > ticks);
            if meal.due.len() < before {
                self.check_meal();
            }
        }

        let living: Vec<usize> = living
            .into_iter()
            .filter(|&i| {
                let a = &self.agents[i];
                !a.absorbed && !a.swallowed && !a.flung
            })
            .collect();
        let mut prefs = vec![(0.0f32, 0.0f32); n];
        for &i in &living {
            prefs[i] = self.preferred_velocity(i);
        }

        // `RVOController.lockWhenNotMoving`: a unit that stands is not moved by
        // the others, who have to go round it. A charge sets the position
        // itself, through everybody.
        let locked = |i: usize| prefs[i] == (0.0, 0.0);
        // In double precision, as the oracle: units on top of each other leave
        // nearly parallel constraints, which single precision resolves another
        // way.
        let wide = |x: f32, y: f32| (x as f64, y as f64);
        let mut bodies = Vec::with_capacity(living.len());
        for &i in &living {
            let a = &mut self.agents[i];
            if locked(i) {
                a.vx = 0.0;
                a.vy = 0.0;
            }
            bodies.push(orca::Body {
                pos: wide(a.x, a.y),
                vel: wide(a.vx, a.vy),
                radius: a.radius as f64,
                share: if locked(i) { orca::LOCKED } else { orca::RECIPROCAL },
                through: a.through || a.intangible,
            });
        }

        for (k, &i) in living.iter().enumerate() {
            if locked(i) {
                continue;
            }
            let a = &mut self.agents[i];
            // One that walks through the others is on its own.
            let (others, k_me) = if a.through { (&bodies[k..=k], 0) } else { (&bodies[..], k) };
            let (vx, vy) = orca::new_velocity(
                others,
                k_me,
                a.speed() as f64,
                wide(prefs[i].0, prefs[i].1),
                self.time_horizon as f64,
                self.dt as f64,
                self.max_neighbours,
            );
            a.vx = vx as f32;
            a.vy = vy as f32;
            (a.x, a.y) = clamp_world(a.x + a.vx * self.dt, a.y + a.vy * self.dt, a.inset);
            bodies[k].pos = wide(a.x, a.y);
            bodies[k].vel = wide(a.vx, a.vy);
        }

        self.step_projectiles();
        self.step_fireballs();
        self.escalate();
    }

    fn step_projectiles(&mut self) {
        let mut keep: Vec<Projectile> = Vec::with_capacity(self.projectiles.len());
        let taken = std::mem::take(&mut self.projectiles);
        for mut p in taken {
            // One that will bounce flies on to where its target fell.
            if !self.present(p.target) && p.bounces == 0 {
                continue;
            }
            let (dx, dy) = (self.agents[p.target].x - p.x, self.agents[p.target].y - p.y);
            let d = (dx * dx + dy * dy).sqrt();
            let speed = if p.ease > 0.0 {
                let t = (p.age / p.ease).min(1.0);
                p.end_speed + (p.speed - p.end_speed) * (t * std::f32::consts::FRAC_PI_2).cos()
            } else {
                p.speed
            };
            let travel = speed * self.dt;
            p.age += self.dt;
            if if p.ray > 0.0 { p.age >= p.ray } else { d <= travel } {
                keep.extend(self.land(p));
                continue;
            }
            if p.ray <= 0.0 {
                p.x += dx / d * travel;
                p.y += dy / d * travel;
            }
            keep.push(p);
        }
        self.projectiles = keep;
    }

    /// `Battle._land`: a shot arrives, and maybe another bounces on from there.
    fn land(&mut self, p: Projectile) -> Option<Projectile> {
        if self.alive(p.target) {
            let voided = self.agents[p.target].voided;
            let magical = p.dtype & DT_MAGICAL != 0;
            let landed = self.hit_typed(p.team, p.target, p.damage, magical, p.attacker, p.dtype);
            self.splash(p.attacker as usize, p.target, p.damage, p.splash_percent, p.splash_radius);
            if !landed || self.agents[p.target].voided > voided {
                return None;
            }
            if p.struck.is_some() {
                self.blind(p.attacker as usize, p.target); // a lightning, chained
            }
        }
        if p.bounces > 0 { self.bounce(p) } else { None }
    }

    /// `Battle._bounce`: to the nearest unit of the same side, however far.
    fn bounce(&self, mut p: Projectile) -> Option<Projectile> {
        let from = p.target;
        p.damage = self.damage_bonus(p.attacker as usize, p.damage, p.dtype) * p.share;
        if p.damage < 1.0 {
            return None;
        }
        if let Some(struck) = p.struck.as_mut() {
            struck.push(from);
        }
        let (x, y, team) = (self.agents[from].x, self.agents[from].y, self.agents[from].team);
        let mut least = f32::INFINITY;
        for (o, a) in self.agents.iter().enumerate() {
            if o == from
                || a.team != team
                || !self.alive(o)
                || p.struck.as_ref().is_some_and(|s| s.contains(&o))
            {
                continue;
            }
            let d = (a.x - x) * (a.x - x) + (a.y - y) * (a.y - y);
            if d < least {
                (p.target, least) = (o, d);
            }
        }
        if p.target == from {
            return None;
        }
        (p.x, p.y) = (x, y);
        p.dtype |= DT_REFLECTED;
        p.age *= REBOUND_TIME;
        p.bounces -= 1;
        Some(p)
    }

    fn run(&mut self, max_ticks: i32) -> i32 {
        let mut agents = std::mem::take(&mut self.agents);
        agents.iter_mut().for_each(|a| self.enters(a));
        self.agents = agents;
        loop {
            // `C_Team.CheckDeath`: Temporary units do not keep a side in it, and one
            // that is coming back or an egg in the air does.
            let mut alive = [0i32, 0i32];
            for a in &self.agents {
                if (a.hp > 0.0 && !a.temporary) || a.reviving() {
                    alive[a.team as usize] += 1;
                }
            }
            for egg in &self.eggs {
                alive[self.agents[egg.owner].team as usize] += 1;
            }
            if alive[0] == 0 || alive[1] == 0 {
                self.end();
                return if alive[0] == alive[1] {
                    -1
                } else if alive[0] > 0 {
                    0
                } else {
                    1
                };
            }
            if self.ticks >= max_ticks {
                self.end();
                return -1;
            }
            self.step();
        }
    }

    /// `Battle._end`.
    fn end(&mut self) {
        // The fight waits for the dead to be corpses, and they still count.
        if self.meal.as_ref().is_some_and(|m| m.fed == 0 && !m.due.is_empty()) {
            self.check_meal();
        }
        for i in 0..self.agents.len() {
            if self.agents[i].reviving() {
                self.end_revival(i);
            }
            if self.agents[i].prey >= 0 {
                self.let_out(i);
            }
            if self.agents[i].toss >= 0 {
                self.drop_toss(i);
            }
            if self.agents[i].flung {
                self.agents[i].swallowed = false;
                self.let_go(i);
            }
            self.agents[i].aloft = false;
            if self.agents[i].disguised {
                self.agents[i].reveal();
            }
        }
        self.break_apart();
        self.end_buffs();
    }

    /// `Battle.end_buffs`: the fight's buffs end with it (`C_Status.AfterFight`
    /// disposes every status that is not Permanent, through `RemoveStatus`),
    /// and a Health bonus takes its share of health with it, so `hp` comes back
    /// against the unit's own maximum.
    fn end_buffs(&mut self) {
        for a in self.agents.iter_mut() {
            if !a.buffs.is_empty() {
                let old = a.max_hp();
                a.buffs.clear();
                a.follow_max(old);
            }
        }
    }
}

fn build_agent(s: &[f32], x: f32, y: f32) -> Agent {
    Agent {
        team: s[0] as i32,
        hp: s[1],
        max_health: s[23],
        damage: s[2],
        range: s[4],
        base_armor: s[5],
        resistance: s[6],
        base_speed: s[7],
        radius: s[8] * AVOID,
        body: s[8] * BODY,
        inset: i32::from(s[8] >= 3.0),
        attack_kind: s[9] as i32,
        projectile_speed: s[10],
        projectile_end_speed: s[27],
        projectile_ease: s[28],
        damage_kept: s[29],
        armor_kept: s[30],
        health_kept: s[31],
        speed_kept: s[32],
        splash_percent: s[11],
        splash_radius: s[12],
        crit_chance: s[13],
        crit_mult: s[14],
        evasions: Vec::new(),
        status_evasions: Vec::new(),
        summon_bonus: Vec::new(),
        vampirisms: Vec::new(),
        fury_per_stack: s[15],
        fury_stacks: 0,
        reflect_pct: s[16],
        regen_stat: s[17] as i32,
        regen_period: s[18],
        regen_value: s[19],
        regen_due: 0,
        knockbacks: Vec::new(),
        explodes: Vec::new(),
        aoe_burns: Vec::new(),
        passive_burns: Vec::new(),
        dots: Vec::new(),
        proj_splash_percent: s[20],
        proj_splash_radius: s[21],
        attack_speed_pct: s[22],
        mana: s[24],
        max_mana: s[25],
        actions: Vec::new(),
        buffs: Vec::new(),
        link: None,
        link_left: 0.0,
        link_group: None,
        link_busy: false,
        x,
        y,
        vx: 0.0,
        vy: 0.0,
        kb: None,
        spawning: false,
        spawn_left: 0.0,
        held: false,
        circle: -1,
        late_at: 0,
        through: false,
        intangible: false,
        temporary: false,
        inert: false,
        aloft: false,
        disguised: false,
        big: s[33] != 0.0,
        swallowed: false,
        prey: -1,
        throwable: s[34] != 0.0,
        flight: (s[35], s[36], s[37]),
        toss: -1,
        thrown: -1,
        flung: false,
        target: -1,
        follower: Follower::new(s[8] * PICK_NEXT),
        intent_follow: false,
        running: false,
        charging: false,
        node_cost: NODE_COST,
        no_way: 0,
        hold: if s[8] >= 3.0 {
            24.0
        } else if s[8] >= 2.0 {
            16.0
        } else {
            12.0
        },
        class_id: s[26] as i32,
        statuses: [0.0; N_STATUS],
        fear: None,
        taunts: Vec::new(),
        tank_group: 0,
        on_taunt: Vec::new(),
        attack_tolls: Vec::new(),
        on_attack: Vec::new(),
        on_damaged: Vec::new(),
        on_cast: Vec::new(),
        on_death: Vec::new(),
        standing: Vec::new(),
        cs_link: Vec::new(),
        cs_link_damage: Vec::new(),
        takes_for_link: None,
        heal_mana: Vec::new(),
        heal_purges: false,
        overheals: false,
        max_loss: 0.0,
        damage_bonus: Vec::new(),
        resurrect: None,
        mine: None,
        fears: Vec::new(),
        resurrected: false,
        revenged: false,
        sustain: 1.0,
        death_handled: false,
        fury_mult: 1.0,
        punch: None,
        cleanse: None,
        ward: None,
        revival: None,
        retreat: None,
        deferred: None,
        treeless: Vec::new(),
        rebounds: None,
        chain: None,
        blinds: 0.0,
        blow: Blow { range: 0.0, clips: [(0.0, 0.0); MAX_VARIANTS], variants: 0 },
        storm: None,
        fury_due: 0,
        dying_due: 0,
        meal: None,
        hunger: (1.0, 1.0, 1.0),
        block_left: 0,
        block_mask: 0,
        voided: 0,
        shield: None,
        overheal: None,
        overheal_first: false,
        absorbed: false,
        stash_hp: 0.0,
        absorbing: Vec::new(),
    }
}

/// Split a flat table into one bucket per owner, keyed by column 0.
///
/// The template action and passive tables are addressed by template index
/// rather than by agent, and the rows are rewritten to point at agent 0 so
/// `attach_actions` and `attach_passives` can be reused verbatim on the single
/// summoned unit.
unsafe fn split_by_owner(
    ptr: *const f32,
    n_rows: i32,
    stride: usize,
    owners: usize,
) -> Vec<Vec<f32>> {
    let mut out = vec![Vec::new(); owners];
    if n_rows <= 0 || owners == 0 {
        return out;
    }
    for row in std::slice::from_raw_parts(ptr, (n_rows as usize) * stride).chunks_exact(stride) {
        let who = row[0] as i32;
        if who < 0 || who as usize >= owners {
            continue;
        }
        let mut r = row.to_vec();
        r[0] = 0.0;
        out[who as usize].extend_from_slice(&r);
    }
    out
}

/// Attach passive rows to their agents, filing each onto the list its hook
/// reads. A padding row (agent < 0) is skipped, as with the action table.
fn attach_passives(agents: &mut [Agent], rows: &[f32]) {
    for row in rows.chunks_exact(PASSIVE_STRIDE) {
        let who = row[0] as i32;
        if who < 0 || who as usize >= agents.len() {
            continue;
        }
        let mut p = Passive {
            kind: row[1] as i32,
            damage_mask: row[2] as i32,
            chance: row[3],
            duration: row[4],
            radius: row[5],
            cast_source: row[6] != 0.0,
            status: row[7] as i32,
            amount: row[8],
            amount2: row[9],
            flag: row[10] != 0.0,
            target_class: row[11] as i32,
            place: row[21] as i32,
            stats: [(-1, 0.0, false); MAX_BUFF_STATS],
            nstats: 0,
        };
        for k in 0..3 {
            let stat = row[12 + k * 3] as i32;
            if stat < 0 {
                continue;
            }
            p.stats[p.nstats] = (stat, row[13 + k * 3], row[14 + k * 3] != 0.0);
            p.nstats += 1;
        }
        let a = &mut agents[who as usize];
        match p.kind {
            P_BUFF_ATTACK | P_FEARSOME | P_PASSIVE_STUN | P_MANA_BREAK | P_MINE => {
                a.on_attack.push(p)
            }
            P_FRIGHTENS => a.fears.push(p.duration),
            P_CRAGGY | P_UNTOUCHABLE => a.on_damaged.push(p),
            P_BUFF_ON_CAST | P_MULTICAST | P_RANDOM_DAMAGE => a.on_cast.push(p),
            P_BUFF_ON_DEATH | P_STICKY_BLOOD | P_DEATH_DAMAGE | P_DEATH_SUMMON | P_REVENGE => {
                a.on_death.push(p)
            }
            P_COMPENSATION => a.standing.push(p),
            P_TAUNT_STAT | P_TAUNT_MANA | P_BRACE => a.on_taunt.push(p),
            P_CS_LINK => a.cs_link.push(p),
            P_CS_LINK_DAMAGE => a.cs_link_damage.push((p.amount, p.radius)),
            P_TAKES_FOR_LINK => a.takes_for_link = Some(p.amount),
            P_HEAL_MANA => a.heal_mana.push((p.amount, p.flag)),
            P_HEAL_PURGES => a.heal_purges = true,
            P_OVERHEALS => a.overheals = true,
            P_DISGUISE => {
                a.disguised = true;
                let mut bonus = Buff::from_stats(p.duration, &p.stats[..p.nstats]);
                bonus.source = DISGUISE_KEY;
                a.buffs.push(bonus);
            }
            P_MODIFY_DAMAGE => a.damage_bonus.push((p.damage_mask, p.amount, p.flag)),
            P_RESURRECT => a.resurrect = Some((p.chance, p.amount, p.flag)),
            P_EVASION => a.evasions.push((p.chance, p.amount, p.flag)),
            P_STATUS_EVASION => a.status_evasions.push((p.chance, p.status)),
            P_SUMMON_BONUS => a.summon_bonus.push((p.status, p.amount)),
            P_VAMPIRISM => a.vampirisms.push((p.amount, p.flag, p.damage_mask)),
            P_EXPLODE => a.explodes.push((p.amount, p.radius, p.chance, p.damage_mask)),
            P_KNOCKBACK => {
                a.knockbacks
                    .push((p.chance, p.radius, p.amount, p.amount2, p.damage_mask))
            }
            P_SUSTAIN => a.sustain = p.amount,
            P_SUPER_PUNCH => {
                a.punch = Some(Punch {
                    cooldown: p.duration,
                    mana_cost: p.amount2,
                    mult: p.amount,
                    cooldown_left: 0.0,
                    loaded: false,
                });
                a.treeless.push(Cast::Punch);
            }
            P_CLEANSE => {
                a.cleanse = Some(Cleanse {
                    cooldown: p.duration,
                    mana_cost: p.amount2,
                    cooldown_left: 0.0,
                });
                a.treeless.push(Cast::Cleanse);
            }
            P_WARD => {
                a.ward = Some(Ward {
                    cooldown: p.duration,
                    mana_cost: p.amount2,
                    mask: p.damage_mask,
                    cooldown_left: 0.0,
                });
                a.treeless.push(Cast::Ward);
            }
            P_DEFERRED => {
                a.deferred = Some(Deferred {
                    period: p.duration,
                    parts: p.amount as i32,
                    damage: 0.0,
                    left: 0,
                    due: 0,
                });
            }
            P_BLINDS => a.blinds = p.duration,
            P_STORM => a.storm = Some((p.chance, p.amount)),
            P_REVIVAL => {
                a.revival = Some(Revival {
                    cooldown: p.duration,
                    mana_cost: p.amount2,
                    value: p.amount,
                    percentage: p.flag,
                    death_time: p.radius,
                    cooldown_left: 0.0,
                    kept: 0.0,
                    corpse_at: 0,
                    back_at: 0,
                });
                a.treeless.push(Cast::Revival);
            }
            P_RETREAT => {
                a.retreat = Some(Retreat {
                    below: p.amount,
                    until: p.amount2,
                    chance: p.chance,
                    on: false,
                    seen: None,
                    aim: -1,
                });
            }
            P_MEAL => a.meal = Some(p),
            P_HUNGER => a.hunger = (p.amount, p.amount2, p.duration),
            P_ARRIVES => {
                a.spawning = true;
                a.spawn_left = p.duration;
                a.temporary = p.flag;
            }
            P_PUSHED => a.kb = Some((p.chance, p.radius, p.amount, p.amount2)),
            P_REBOUND | P_CHAIN => {
                let bounce = Some(Rebound {
                    count: p.amount as i32,
                    share: p.amount2,
                    ray: p.duration,
                });
                if p.kind == P_CHAIN {
                    a.chain = bounce;
                } else {
                    a.rebounds = bounce;
                }
            }
            P_AOE_BURN => {
                a.aoe_burns
                    .push((p.amount, p.radius, p.amount2, p.duration, p.chance as i32))
            }
            P_PASSIVE_BURN => {
                a.passive_burns
                    .push((p.damage_mask, p.amount, p.duration, p.chance as i32))
            }
            _ => {}
        }
    }
}

/// Attach action rows to their agents, keeping the caller's order (which is
/// priority-descending, as the base tree's Selector expects).
fn attach_actions(agents: &mut [Agent], rows: &[f32]) {
    for row in rows.chunks_exact(ACTION_STRIDE) {
        // Batched calls pad every battle to the widest action count; padding
        // rows carry kind -1 and must not become phantom actions that consume
        // an agent's tick.
        if row[1] < 0.0 {
            continue;
        }
        let idx = row[0] as usize;
        if idx >= agents.len() {
            continue;
        }
        if row[1] as i32 == K_ATTACK {
            // What a blind would leave of it, where `action_rows` puts it.
            agents[idx].blow = Blow {
                range: row[9],
                clips: [(row[11], row[12]), (row[13], row[14]), (row[15], row[7])],
                variants: row[17] as usize,
            };
        }
        agents[idx].actions.push(ActionState {
            kind: row[1] as i32,
            range: row[2],
            cooldown: row[3],
            mana_cost: row[4],
            damage: row[6],
            radius: row[7],
            magical: row[8] != 0.0,
            amount: row[9],
            scope: row[10] as i32,
            duration: row[11],
            armor_pct: row[12],
            armor_flat: row[13],
            speed_flat: row[14],
            as_pct: row[15],
            template: row[16] as i32,
            count: row[17] as i32,
            status: row[18] as i32,
            clips: std::array::from_fn(|k| (row[20 + 2 * k], row[21 + 2 * k])),
            variants: row[19] as usize,
            variant: 0,
            own_pace: row[20 + 2 * MAX_VARIANTS] != 0.0,
            unit_range: row[21 + 2 * MAX_VARIANTS] != 0.0,
            cooldown_left: 0.0,
            since: 0.0,
            rate: 1.0,
            anim: 0.0,
            phase: Phase::Gate,
            aim: -1,
            followed_at: -2,
            search_at: 0,
            lost_at: -2,
            look_at: 0,
            charge_speed: 0.0,
            knocked: Vec::new(),
            reached: false,
            clip: Clip::In,
            strikes_at: 0,
            landing: None,
            over_at: 0,
            struck: false,
            picks_at: 0,
            place: None,
        });
    }
}

/// Emit `n` doubles from a Python-seeded MT19937, for verifying RNG parity.
///
/// # Safety
/// `out` must have room for `n` doubles.
/// `random.choice` over a sequence of `len[k]` items, drawn from one stream.
///
/// `choice` goes through `_randbelow`, which is getrandbits with a rejection
/// loop rather than a float, so it consumes a different number of words than
/// `random()` does -- and how many depends on the values drawn. The on-death
/// damage skills pick their victim that way, so this is worth pinning.
#[no_mangle]
pub unsafe extern "C" fn despot_choice_probe(
    seed: u64,
    lens: *const i32,
    n: i32,
    out: *mut i32,
) {
    let mut r = rng::PyRandom::seed_u64(seed);
    let lens = std::slice::from_raw_parts(lens, n as usize);
    let out = std::slice::from_raw_parts_mut(out, n as usize);
    for k in 0..n as usize {
        out[k] = r.choice(lens[k].max(1) as usize) as i32;
    }
}

#[no_mangle]
pub unsafe extern "C" fn despot_rng_probe(seed: u64, n: i32, out: *mut f64) {
    let mut r = rng::PyRandom::seed_u64(seed);
    let slice = std::slice::from_raw_parts_mut(out, n as usize);
    for v in slice.iter_mut() {
        *v = r.random();
    }
}

/// Run one battle. `specs` is `n_units * STRIDE` floats; `sim/fast.py` owns the
/// field order. Returns the winner (0, 1, or -1 for a draw).
///
/// # Safety
/// All pointers must be valid for the lengths implied by `n_units`. `out_hp`
/// must have room for `n_units` floats.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn despot_battle(
    specs: *const f32,
    positions: *const f32,
    n_units: i32,
    tick_hz: f32,
    max_seconds: f32,
    final_boss: i32,
    attack_anim: f32,
    recovery_anim: f32,
    time_horizon: f32,
    max_neighbours: i32,
    actions: *const f32,
    n_actions: i32,
    passives: *const f32,
    n_passives: i32,
    templates: *const f32,
    n_templates: i32,
    tmpl_actions: *const f32,
    n_tmpl_actions: i32,
    tmpl_passives: *const f32,
    n_tmpl_passives: i32,
    seed: u64,
    out_ticks: *mut i32,
    out_damage: *mut f32,
    out_hp: *mut f32,
    out_fed: *mut i32,
) -> i32 {
    let n = n_units as usize;
    let specs = std::slice::from_raw_parts(specs, n * STRIDE);
    let positions = std::slice::from_raw_parts(positions, n * 2);

    let agents: Vec<Agent> = (0..n)
        .map(|i| {
            build_agent(
                &specs[i * STRIDE..(i + 1) * STRIDE],
                positions[i * 2],
                positions[i * 2 + 1],
            )
        })
        .collect();

    let template_rows: Vec<Vec<f32>> = if n_templates > 0 {
        std::slice::from_raw_parts(templates, (n_templates as usize) * STRIDE)
            .chunks_exact(STRIDE)
            .map(|c| c.to_vec())
            .collect()
    } else {
        Vec::new()
    };
    let tmpl_act_rows = split_by_owner(
        tmpl_actions, n_tmpl_actions, ACTION_STRIDE, template_rows.len());
    let tmpl_pas_rows = split_by_owner(
        tmpl_passives, n_tmpl_passives, PASSIVE_STRIDE, template_rows.len());
    let mut agents = agents;
    attach_actions(
        &mut agents,
        std::slice::from_raw_parts(actions, (n_actions as usize) * ACTION_STRIDE),
    );
    if n_passives > 0 {
        attach_passives(
            &mut agents,
            std::slice::from_raw_parts(passives, (n_passives as usize) * PASSIVE_STRIDE),
        );
    }

    let esc = escalation_ticks(tick_hz, final_boss != 0);
    let mut sim = Sim {
        tanks: holders_of(&agents, K_TANK),
        monks: holders_of(&agents, K_SPIRIT_LINK),
        tank_groups: 0,
        summoners: summoners_of(&agents),
        meal: meal_of(&agents),
        circles: Vec::new(),
        agents,
        projectiles: Vec::new(),
        barrages: Vec::new(),
        bombs: Vec::new(),
        leeches: Vec::new(),
        tosses: Vec::new(),
        landings: Vec::new(),
        eggs: Vec::new(),
        strikes: Vec::new(),
        pulses: Vec::new(),
        mines: Vec::new(),
        fireballs: Vec::new(),
        dt: 1.0 / tick_hz,
        attack_anim,
        recovery_anim,
        time_horizon,
        max_neighbours: max_neighbours as usize,
        templates: template_rows.clone(),
        template_actions: tmpl_act_rows,
        template_passives: tmpl_pas_rows,
        links: Vec::new(),
        link_groups: Vec::new(),
        no_link_yet: [true; 2],
        crowd: Crowd::new(),
        path: Vec::new(),
        rng: rng::PyRandom::seed_u64(seed),
        damage: [0.0, 0.0],
        ticks: 0,
        fury_from: esc.0,
        dying_from: esc.1,
        fury_period: esc.2,
        dying_period: esc.3,
        fury_on: false,
        dying_on: false,
    };

    let winner = sim.run((max_seconds * tick_hz) as i32);

    *out_ticks = sim.ticks;
    *out_fed = sim.meal.as_ref().map_or(0, |m| m.fed);
    let dmg = std::slice::from_raw_parts_mut(out_damage, 2);
    dmg[0] = sim.damage[0];
    dmg[1] = sim.damage[1];
    // Summons append to the agent vector, so only the units the caller passed
    // in have a slot in out_hp.
    let hp = std::slice::from_raw_parts_mut(out_hp, n);
    for (i, a) in sim.agents.iter().take(n).enumerate() {
        hp[i] = a.hp;
    }
    winner
}

/// Run `n_battles` independent battles across `threads` OS threads.
///
/// # Safety
/// As `despot_battle`, with each array holding `n_battles` consecutive blocks.
/// `seeds` must have `n_battles` entries.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn despot_battle_batch(
    specs: *const f32,
    positions: *const f32,
    units_per_battle: i32,
    n_battles: i32,
    tick_hz: f32,
    max_seconds: f32,
    final_boss: i32,
    attack_anim: f32,
    recovery_anim: f32,
    time_horizon: f32,
    max_neighbours: i32,
    actions: *const f32,
    actions_per_battle: i32,
    passives: *const f32,
    passives_per_battle: i32,
    templates: *const f32,
    n_templates: i32,
    tmpl_actions: *const f32,
    n_tmpl_actions: i32,
    tmpl_passives: *const f32,
    n_tmpl_passives: i32,
    seeds: *const u64,
    threads: i32,
    out_winner: *mut i32,
    out_ticks: *mut i32,
    out_damage: *mut f32,
) -> i32 {
    let esc = escalation_ticks(tick_hz, final_boss != 0);
    let nb = n_battles as usize;
    let upb = units_per_battle as usize;
    let specs = std::slice::from_raw_parts(specs, nb * upb * STRIDE);
    let positions = std::slice::from_raw_parts(positions, nb * upb * 2);
    let seeds = std::slice::from_raw_parts(seeds, nb);
    let template_rows: Vec<Vec<f32>> = if n_templates > 0 {
        std::slice::from_raw_parts(templates, (n_templates as usize) * STRIDE)
            .chunks_exact(STRIDE)
            .map(|c| c.to_vec())
            .collect()
    } else {
        Vec::new()
    };
    let apb = actions_per_battle.max(0) as usize;
    let action_rows: &[f32] = if apb > 0 {
        std::slice::from_raw_parts(actions, nb * apb * ACTION_STRIDE)
    } else {
        &[]
    };
    let tmpl_act_rows = split_by_owner(
        tmpl_actions, n_tmpl_actions, ACTION_STRIDE, template_rows.len());
    let tmpl_pas_rows = split_by_owner(
        tmpl_passives, n_tmpl_passives, PASSIVE_STRIDE, template_rows.len());
    let ppb = passives_per_battle.max(0) as usize;
    let passive_rows: &[f32] = if ppb > 0 {
        std::slice::from_raw_parts(passives, nb * ppb * PASSIVE_STRIDE)
    } else {
        &[]
    };

    let winners_ptr = out_winner as usize;
    let ticks_ptr = out_ticks as usize;
    let damage_ptr = out_damage as usize;

    let nthreads = (threads.max(1) as usize).min(nb.max(1));
    let chunk = nb.div_ceil(nthreads);

    std::thread::scope(|scope| {
        for t in 0..nthreads {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(nb);
            if lo >= hi {
                continue;
            }
            let action_rows = action_rows;
            let passive_rows = passive_rows;
            let template_rows = &template_rows;
            let tmpl_act_rows = &tmpl_act_rows;
            let tmpl_pas_rows = &tmpl_pas_rows;
            scope.spawn(move || {
                for b in lo..hi {
                    let agents: Vec<Agent> = (0..upb)
                        .map(|i| {
                            let base = (b * upb + i) * STRIDE;
                            let p = (b * upb + i) * 2;
                            build_agent(
                                &specs[base..base + STRIDE],
                                positions[p],
                                positions[p + 1],
                            )
                        })
                        .filter(|a| a.hp > 0.0)
                        .collect();
                    let mut agents = agents;
                    if apb > 0 {
                        let lo = b * apb * ACTION_STRIDE;
                        attach_actions(&mut agents, &action_rows[lo..lo + apb * ACTION_STRIDE]);
                    }
                    if ppb > 0 {
                        let lo = b * ppb * PASSIVE_STRIDE;
                        attach_passives(&mut agents, &passive_rows[lo..lo + ppb * PASSIVE_STRIDE]);
                    }
                    let mut sim = Sim {
                        tanks: holders_of(&agents, K_TANK),
                        monks: holders_of(&agents, K_SPIRIT_LINK),
                        tank_groups: 0,
                        summoners: summoners_of(&agents),
                        meal: meal_of(&agents),
                        circles: Vec::new(),
                        agents,
                        projectiles: Vec::new(),
                        barrages: Vec::new(),
                        bombs: Vec::new(),
                        leeches: Vec::new(),
                        tosses: Vec::new(),
                        landings: Vec::new(),
                        eggs: Vec::new(),
                        strikes: Vec::new(),
                        pulses: Vec::new(),
                        mines: Vec::new(),
                        fireballs: Vec::new(),
                        dt: 1.0 / tick_hz,
                        attack_anim,
                        recovery_anim,
                        time_horizon,
                        max_neighbours: max_neighbours as usize,
                        templates: template_rows.clone(),
                        template_actions: tmpl_act_rows.clone(),
                        template_passives: tmpl_pas_rows.clone(),
                        links: Vec::new(),
                        link_groups: Vec::new(),
                        no_link_yet: [true; 2],
                        crowd: Crowd::new(),
                        path: Vec::new(),
                        rng: rng::PyRandom::seed_u64(seeds[b]),
                        damage: [0.0, 0.0],
                        ticks: 0,
                        fury_from: esc.0,
                        dying_from: esc.1,
                        fury_period: esc.2,
                        dying_period: esc.3,
                        fury_on: false,
                        dying_on: false,
                    };
                    let w = sim.run((max_seconds * tick_hz) as i32);
                    unsafe {
                        *(winners_ptr as *mut i32).add(b) = w;
                        *(ticks_ptr as *mut i32).add(b) = sim.ticks;
                        *(damage_ptr as *mut f32).add(b * 2) = sim.damage[0];
                        *(damage_ptr as *mut f32).add(b * 2 + 1) = sim.damage[1];
                    }
                }
            });
        }
    });
    0
}
