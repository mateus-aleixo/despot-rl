"""Per-unit skills from `Skills.json`.

`Units.json` rows carry up to eight `SkillN` ids into `Skills.json`, whose
`CSClass` names the mechanic and whose `ParamNName`/`ParamNValue` pairs give its
numbers. `Meta.ActiveSkills` and `Meta.PassiveSkills` say which are cast and
which are always on.

Every CSClass in use is registered here with an explicit kind, so coverage is a
measurable number rather than an impression:

    NOOP           real, but nothing for this sim to do (see each entry's note)
    PASSIVE        an always-on modifier or hook
    ACTIVE         cast on cooldown, driven by the generic NC-Skill tree
    UNIMPLEMENTED  declared, not implemented; the unit simply will not use it

An unregistered CSClass raises, so a new skill cannot slip in silently.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .actions import BLOW_BLINKS, EVERYWHERE, UNIT_SKILL
from .attacks import first_event, spawn_time
from .bt_leaves import run_down
from .model_defaults import TOSS_DAMAGE, TOSS_LOCATION, TOSS_RANGE, TOSS_TARGETS
from .nav import ROOM, inset_of, near

NOOP = "noop"
PASSIVE = "passive"
ACTIVE = "active"
UNIMPLEMENTED = "unimplemented"


class UnknownSkill(NotImplementedError):
    pass


@dataclass(frozen=True)
class Handler:
    kind: str
    effect: str = ""      # for ACTIVE: which generic effect to build
    note: str = ""


# --------------------------------------------------------------------- registry

REGISTRY: dict[str, Handler] = {
    # -- nothing to do ----------------------------------------------------
    # Every unit carrying this has a nonzero Resistance stat and every unit
    # without it has zero, so the skill is the marker and the stat is the
    # value. The stat is already applied in the damage formula.
    "Resistance": Handler(NOOP, note="marker for the Resistance stat"),
    "Text": Handler(NOOP, note="UI label only"),
    "EnemyAnimationPrefix": Handler(NOOP, note="picks an animation set"),
    "DespotStartDialogue": Handler(NOOP, note="dialogue trigger"),
    "DespotMidDialogue": Handler(NOOP, note="dialogue trigger"),
    # Flying matters for walls and ground-only effects. The room grid has no
    # obstacles yet and no ground-only effects are modelled, so it is inert.
    "Flying": Handler(NOOP, note="no obstacles or ground-only effects modelled"),

    # -- passives ---------------------------------------------------------
    "SplashAround": Handler(PASSIVE, note="attacks splash for percent% in radius"),
    "Evasion": Handler(PASSIVE, note="Chance% to evade an incoming hit"),
    "StatusEvasion": Handler(PASSIVE, note="turns away incoming statuses of a type, by chance"),
    "CriticalStrike": Handler(PASSIVE, note="chance% for mult x damage"),
    "Regeneration": Handler(PASSIVE, note="+value of a stat every period"),
    "Vampirism": Handler(PASSIVE, note="heals the attacker for a share of damage"),
    "FurySwipe": Handler(PASSIVE, note="flat damage gained per physical hit"),
    "TransformAfterDeath": Handler(PASSIVE, note="spawns Class x amount on death"),
    "FireheadDeath": Handler(PASSIVE, note="on death, damages a random enemy"),
    "DamageOnDeath": Handler(PASSIVE, note="on death, damages nearby enemies"),
    "FirestarterDeath": Handler(PASSIVE, note="on death, damages nearby enemies"),

    # -- actives ----------------------------------------------------------
    "Clap": Handler(ACTIVE, "direct"),
    "DespotClap": Handler(ACTIVE, "direct"),
    "Charge": Handler(ACTIVE, "direct"),
    "DespotCharge": Handler(ACTIVE, "direct"),
    "Bruh": Handler(ACTIVE, "direct"),
    "ShiftingEffect": Handler(ACTIVE, "direct"),
    "ElectroWave": Handler(ACTIVE, "direct"),
    "HipThrow": Handler(ACTIVE, "direct"),
    "Blurp": Handler(ACTIVE, "aoe"),
    "FirePunch": Handler(ACTIVE, "aoe"),
    "DespotBlast": Handler(ACTIVE, "aoe"),
    # `C_AoeBurnSkill` is a passive: every damage the unit creates carries an
    # addon that burns the enemies around the target on impact, for mana
    # (`Battle._aoe_burn`). It was an active cast here until 2026-11-06.
    "AoeBurn": Handler(PASSIVE, note="on each hit, burns enemies around the target, for mana"),
    "Venom": Handler(ACTIVE, "direct"),
    "Swoop": Handler(ACTIVE, "swoop"),
    "SkeletonHandToss": Handler(ACTIVE, "toss"),
    # Away from its target by 25 here until 2026-12-24, whenever it was ready and
    # with no stun and no push. Mutation 308 gives the Throwers the first of them.
    "BlinkAway": Handler(ACTIVE, "blink"),
    "HumanBlinkAway": Handler(ACTIVE, "blink"),
    "MushroomBlink": Handler(ACTIVE, "blink"),
    "ClusterBombing": Handler(ACTIVE, "barrage"),
    "Dash": Handler(ACTIVE, "dash"),
    "Juggernaut": Handler(ACTIVE, "juggernaut"),
    "HealBot": Handler(ACTIVE, "heal_bot"),
    "HealChannel": Handler(ACTIVE, "heal"),
    "HealBotDrain": Handler(ACTIVE, "drain"),
    "ManaBurn": Handler(ACTIVE, "manaburn"),
    "Animate": Handler(ACTIVE, "summon"),
    "SpiderSummon": Handler(ACTIVE, "egg"),
    "Fireball": Handler(ACTIVE, "fireball"),
    # Not a summon at the cast: `Battle.shoot_leeches`.
    "LeechSummon": Handler(ACTIVE, "leeches"),
    "Summon": Handler(ACTIVE, "summon"),
    "DespotClawSummon": Handler(ACTIVE, "summon"),
    "StatBonusCast": Handler(ACTIVE, "buff_self"),
    "Shield": Handler(ACTIVE, "shield"),
    "TankWithBlock": Handler(ACTIVE, "buff_self"),
    # `C_TankSkill`, a Tank's skill on a unit that is none: mutation 273 gives it to
    # the Tentacles.
    "TankSkill": Handler(ACTIVE, "buff_self"),
    # `C_SciCastSkill`: a buff to the caster's side or a debuff to the other,
    # on one random stat (`make_sci_cast`). It was a self buff with no stat
    # here until 2026-11-06, which did nothing.
    "SciCast": Handler(ACTIVE, "sci_cast"),
    "ReduceStatAround": Handler(ACTIVE, "debuff_around"),

    # -- declared, not implemented ---------------------------------------
    # Each needs a mechanic this sim does not have: displacement, control
    # effects, channels, or bespoke targeting.
    "Toss": Handler(ACTIVE, "toss"),
    "PassiveKnockback": Handler(PASSIVE, note="knocks the target back on hit"),
    "EventualKnockback": Handler(PASSIVE, note="knocks the target back on hit"),
    "Stun": Handler(ACTIVE, "status"),
    "Silence": Handler(ACTIVE, "status"),
    # `C_PanicSkill` frightens its own unit (`make_panic`). It froze the unit's
    # target here until 2026-12-22.
    "Panic": Handler(ACTIVE, "panic"),
    "Fear": Handler(ACTIVE, "status"),
    "WatcherDisable": Handler(ACTIVE, "status"),
    "Devour": Handler(ACTIVE, "devour"),
    "CollectLeeches": Handler(ACTIVE, "eat_leech"),
    "Dodge": Handler(ACTIVE, "dodge"),
    "Punisher": Handler(UNIMPLEMENTED, note="multi-shot burst"),
    "AntiHeal": Handler(ACTIVE, "status"),
    # An aura on the Rat alone that turns AntiHeal away; no run meets a Rat.
    "AntiAntiHeal": Handler(UNIMPLEMENTED, note="status evasion aura"),
    "Feast": Handler(UNIMPLEMENTED, note="corpse consumption"),
    "Reflection": Handler(PASSIVE, note="reflects percent% of damage taken"),
    "Damaged": Handler(UNIMPLEMENTED, note="on-damaged trigger"),
    "BuffAttack": Handler(PASSIVE, note="on-attack timed stat status"),
    "BuffOnCasted": Handler(PASSIVE, note="timed self stat status on every cast"),
    "BuffOnForeignDeath": Handler(UNIMPLEMENTED, note="on-ally-death buff"),
    "LoveOfPain": Handler(UNIMPLEMENTED, note="on-damaged buff"),
    "Craggy": Handler(PASSIVE, note="on-damaged stun or silence on the attacker"),
    "Compensation": Handler(PASSIVE, note="stat x allies below a health threshold"),
    "HunterMark": Handler(UNIMPLEMENTED, note="target marking"),
    "Splash": Handler(PASSIVE, note="projectile splashes for percent% in radius"),
    "ExplodeProjectile": Handler(PASSIVE, note="projectile splashes on impact"),
    "ExplodeOnDeath": Handler(UNIMPLEMENTED, note="death explosion with a projectile"),
    "ResurrectionChance": Handler(PASSIVE, note="chance to revive at healthValue"),
    "PassiveBurn": Handler(PASSIVE, note="on each hit, burns the target over time"),
    "DespotMassSummon": Handler(UNIMPLEMENTED, note="styled mass summon"),
    "SummonSimple": Handler(UNIMPLEMENTED, note="bespoke summon"),
    "OgriMagi": Handler(UNIMPLEMENTED, note="bespoke animation-driven attack"),
    "OctopusCast": Handler(UNIMPLEMENTED, note="bespoke buff/debuff cast"),
    "SciTowerManaAura": Handler(UNIMPLEMENTED, note="mana aura"),
}


# A status that outlasts any fight.
FOREVER = 1e9


def handler_for(cs_class: str) -> Handler:
    h = REGISTRY.get(cs_class)
    if h is None:
        raise UnknownSkill(cs_class)
    return h


def param(params: dict, *names, default=0.0) -> float:
    """Skills.json is inconsistent about capitalisation (damage vs Damage)."""
    for n in names:
        if n in params and params[n] is not None:
            v = params[n]
            if isinstance(v, str):
                if v.lower() in ("true", "false"):
                    return 1.0 if v.lower() == "true" else 0.0
                try:
                    return float(v)
                except ValueError:
                    return default
            return float(v)
    return default


def str_param(params: dict, *names, default=None):
    for n in names:
        if params.get(n) is not None:
            return params[n]
    return default


def evasion_entry(params: dict) -> tuple[float, float, bool]:
    """One `M_EvasionSkill` row: chance, healthThreshold and jumpBack.

    Both extra properties carry `[DefaultValueAttribute]` and most rows omit
    them. `OnHealthChanged` computes `_active = healthThreshold >= health%`,
    and the model's default is 100, so a plain evasion works at full health
    (`sim/model_defaults.py`).
    """
    from .model_defaults import EVASION_HEALTH_THRESHOLD
    return (param(params, "chance", "Chance"),
            param(params, "healthThreshold", "HealthThreshold",
                  default=EVASION_HEALTH_THRESHOLD),
            str(str_param(params, "jumpBack", "JumpBack", default="")).lower() == "true")


def status_evasion_entry(params: dict) -> tuple[float, int]:
    """One `M_StatusEvasionSkill` row: `chance` and the `StatusType` mask
    `C_StatusEvasionSkill.Init` builds, Negative for `clearNegative` and
    Positive for `clearPositive`.

    It is an active skill with no behaviour tree (`BTName` is null): all it
    does is answer `OnStatusConfirm` (`Battle.resists`). Until 2026-11-23 the
    sim read it as an evasion of attacks, a dodge the game never rolls, for
    the units that carry it: Despot2Hard (skill 122, 50%), the MegaNovice
    (142, 20%), Scientists and Cultists holding mutation 324, and the grid's
    node. Both flags carry `[DefaultValueAttribute]`; every
    shipped row sets them, `clearNegative` true and `clearPositive` false,
    which is also what a row without them is taken to mean here.
    """
    from .battle import Q_NEGATIVE, Q_POSITIVE
    from .model_defaults import CHANCE

    def flag(name, default):
        v = str_param(params, name, name[0].upper() + name[1:])
        return default if v is None else str(v).lower() == "true"

    mask = ((Q_NEGATIVE if flag("clearNegative", True) else 0)
            | (Q_POSITIVE if flag("clearPositive", False) else 0))
    return (param(params, "chance", "Chance", default=CHANCE), mask)


def vampirism_entry(params: dict) -> tuple[float, bool, int]:
    """One `M_VampirismSkill` row: `value`, whether it is a percentage, and
    the damage type it feeds on.

    Every row in `Skills.json` and `Mutations.json` names the number `value`,
    never `percent`: reading it as `percent` is how this fired nowhere at all.
    Only mutation 263 carries `percentage: false`, and the model's default is
    true, a percentage share. The mutation rows name the `damageType` Physical,
    and the skill rows name none and take the model's, which is the same
    (`sim/model_defaults.py`): `C_VampirismSkill.OnDamageCreated` attaches the
    heal only to damage carrying that type and not `Secondary`.
    """
    from .model_defaults import VAMPIRISM_PERCENTAGE, with_model_defaults
    from .mutations import _mask
    pct = str_param(params, "percentage", "Percentage")
    return (param(params, "value", "Value", default=0.0),
            VAMPIRISM_PERCENTAGE if pct is None
            else str(pct).lower() == "true",
            _mask(with_model_defaults("Vampirism", params)))


def explode_entry(params: dict) -> tuple[float, float, float, int]:
    """One `M_ExplodeProjectileSkill` row: damage, radius, chance and the
    damageType gate. Its parent `M_ExplodeSkill` names the number `damage` and
    it is absolute, not a share of the hit -- `ExplodeAddon.OnApply` passes
    `get_damage()` straight to `M_Damage.Get`, with nothing multiplied by the
    triggering hit. Reading it as `percent` gave every row 100."""
    from .mutations import _mask
    return (param(params, "damage", "Damage", default=0.0),
            param(params, "radius", "Radius", default=0.0),
            param(params, "chance", "Chance", default=100.0),
            _mask(params))


def knockback_entry(params: dict) -> tuple[float, float, float, float, int]:
    """One `KnockbackDamageAddon`: chance, radius, speed and acceleration.

    `M_EventualKnockbackSkill` names them `speed` and `acceleration`; the older
    `PassiveKnockback` row spells the same two `knockbackSpeed` and
    `knockbackAcceleration`, so both spellings are read. The defaults were what
    every row silently fell back to while only the second pair was looked up.
    `knockbackType` (Push against Fly) is not modelled, see
    `knockback_type_is_uniform`.
    """
    from .mutations import _mask
    return (param(params, "chance", "Chance", default=100.0),
            param(params, "radius", "Radius", default=0.0),
            param(params, "speed", "Speed", "knockbackSpeed", default=180.0),
            param(params, "acceleration", "Acceleration",
                  "knockbackAcceleration", default=-350.0),
            _mask(params))


def coverage(tables: dict) -> dict:
    """How much of what units actually reference is implemented, by uses."""
    from .data import skills_by_id
    by_id = skills_by_id(tables)
    counts: dict[str, int] = {}
    unknown: set[str] = set()
    for u in tables["Units"]:
        for i in range(1, 9):
            sid = u.get(f"Skill{i}")
            if not sid:
                continue
            row = by_id.get(int(sid))
            if row is None:
                continue
            cs = row.get("CSClass")
            try:
                kind = handler_for(cs).kind
            except UnknownSkill:
                unknown.add(cs)
                kind = "UNREGISTERED"
            counts[kind] = counts.get(kind, 0) + 1
    return {"by_kind": counts, "unregistered": sorted(unknown)}


# ------------------------------------------------------------------- effects
# Generic active effects. Skills.json is inconsistent about capitalisation, so
# every lookup accepts both spellings.

def _targets_in_radius(battle, centre, radius, team, enemies=True, own=0.0, other=1.0):
    """The living units of a side within `radius` of a unit, plus `own` of its
    body and `other` of theirs. The defaults are `MakeAoeDamage`'s; where
    `DistanceUtils.InRadius` is asked, the unit it takes as the source counts
    whole and the other one half."""
    radius += own * centre.spec.body
    return [o for o in battle.agents
            if o.alive and (o.team != team) == enemies
            and near(centre, o, radius + other * o.spec.body)]


def _magical(params) -> bool:
    return str_param(params, "damageType", "DamageType", default="") == "Magical"


def make_direct(params):
    dmg = param(params, "damage", "Damage")
    magical = _magical(params)

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is not None and tgt.alive and dmg:
            battle.hit(agent.team, tgt, dmg, magical=magical, attacker=agent)
    return effect


def make_juggernaut(params):
    """One blow of `C_ContinuousAttackSkill`, with its unit's own damage of that
    moment (`UseUnitDamage`) and without the `damageMult` of an attack."""
    magical = _magical(params)

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is not None and tgt.alive:
            battle.hit(agent.team, tgt, agent.damage, magical=magical, attacker=agent)
    return effect


def juggernaut_start(action, agent, battle) -> None:
    """Paid for as it starts, so this is where the cast is announced."""
    params = action.params
    action.strikes_at = battle.tick_count + battle.in_ticks(param(params, "tickDelay"))
    action.over_at = battle.tick_count + battle.in_ticks(param(params, "duration"))
    if agent.on_cast:
        from .mutations import fire_on_cast
        fire_on_cast(battle, agent, action)


def juggernaut_still(action, agent, battle) -> bool:
    """`C_ContinuousAttackSkill.IsStillApplicable`: it goes on whatever becomes of its
    target, and turns to the nearest enemy, however far, once that is dead."""
    if action.aim is None or not action.aim.alive:
        action.aim = battle.pick_target(agent, action)
    return True


def make_aoe(params):
    dmg = param(params, "damage", "Damage")
    radius = param(params, "radius", "Radius")
    magical = _magical(params)

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is None or not tgt.alive or not dmg:
            return
        for o in _targets_in_radius(battle, tgt, radius, agent.team):
            battle.hit(agent.team, o, dmg, magical=magical, attacker=agent)
    return effect


def make_heal(params):
    amount = param(params, "amount", "Amount", "healPerSecond")
    radius = param(params, "radius", "Radius", default=0.0)

    def effect(action, agent, battle):
        pool = (_targets_in_radius(battle, agent, radius, agent.team, enemies=False, own=0.5)
                if radius else [agent])
        best, worst = None, 0.0
        for o in pool:
            missing = o.max_hp - o.hp
            if missing > worst:
                best, worst = o, missing
        if best is not None:
            battle.heal(best, amount, agent.team)
    return effect


def make_heal_bot(params):
    """`C_HealBotSkill.Interact`: the target is healed, the bot is left empty
    until its drain refills it, then every ally within `radius` of the TARGET
    is healed, and the bot wherever it stands. The second pass does not skip
    the target, so the target is healed twice."""
    amount = param(params, "amount", "Amount")
    radius = param(params, "radius", "Radius")

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is None or not tgt.alive:
            return
        battle.heal(tgt, amount, agent.team)
        # `HealBotEmpty` is a Mechanics status with no end: never evaded.
        agent.apply_status("empty", FOREVER)
        for o in battle.agents:
            if o.team != agent.team or not o.alive:
                continue
            if o is agent or near(tgt, o, radius + tgt.spec.body + o.spec.body):
                battle.heal(o, amount, agent.team)
    return effect


def heal_bot_ready(action, agent, battle) -> bool:
    """`C_HealBotSkill.ReadyToAct`: not while empty, and a damaged ally in
    range. The target stays the one it had while that one is still damaged;
    otherwise it is the nearest damaged ally, the bot itself included."""
    if agent.has("empty"):
        return False
    aim = action.aim
    if aim is None or not aim.alive or aim.hp >= aim.max_hp:
        aim, best = None, float("inf")
        for o in battle.agents:
            if o.team != agent.team or not o.alive or o.hp >= o.max_hp:
                continue
            d = (o.x - agent.x) ** 2 + (o.y - agent.y) ** 2
            if d < best:
                aim, best = o, d
        action.aim = aim
    return aim is not None and battle.in_range(agent, action, aim)


def heal_bot_still(action, agent, battle) -> bool:
    """An ally healed to the full during the cast is no target any more."""
    aim = action.aim
    if aim is not None and aim.alive and aim.hp < aim.max_hp:
        return True
    return heal_bot_ready(action, agent, battle)


def make_drain(params):
    """`C_HealBotDrainSkill.Interact`: the bot is no longer empty, then the
    attack skill's own hit: the damage to every enemy within `radius` of the
    target. It heals nobody."""
    dmg = param(params, "damage", "Damage")
    radius = param(params, "radius", "Radius")
    magical = _magical(params)

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is None or not tgt.alive:
            return
        agent.statuses.pop("empty", None)
        for o in _targets_in_radius(battle, tgt, radius, agent.team):
            battle.hit(agent.team, o, dmg, magical=magical, attacker=agent)
    return effect


def drain_ready(action, agent, battle) -> bool:
    """`C_HealBotDrainSkill.ReadyToAct`: only an empty bot drains."""
    return agent.has("empty") and battle.acquire(agent, action)


def _far_enemies(action, agent, battle) -> list:
    r2 = action.range_world ** 2
    return [o for o in battle.agents if o.team != agent.team and o.alive
            and (o.x - agent.x) ** 2 + (o.y - agent.y) ** 2 > r2]


def barrage_ready(action, agent, battle) -> bool:
    """`C_ClusterBombingSkill` needs an enemy farther than `range`: its row
    calls it the "minimal range to random enemy"."""
    return bool(_far_enemies(action, agent, battle))


def barrage_start(action, agent, battle) -> None:
    """The target, a uniform pick among the far enemies (`RND.TryElement`)."""
    action.aim = battle.rng.choice(_far_enemies(action, agent, battle))


def barrage_still(action, agent, battle) -> bool:
    """A target that died during the cast gives way to another far one."""
    if action.aim is not None and action.aim.alive:
        return True
    if not barrage_ready(action, agent, battle):
        return False
    barrage_start(action, agent, battle)
    return True


# When the clip `cluster-bomblet` raises its event.
CLUSTER_LANDS = 0.64


def make_barrage(params):
    """`C_ClusterBombingSkill.Interact`: `attacksCount` bombs, one every
    `tickDelay`, at random points around where the target stood
    (`Battle.add_barrage`)."""
    def effect(action, agent, battle):
        if action.aim is not None and action.aim.alive:
            battle.add_barrage(
                agent, action.aim.x, action.aim.y,
                spread=param(params, "totalAttackRadius"),
                radius=param(params, "radius", "Radius"),
                damage=param(params, "damage", "Damage"),
                magical=_magical(params),
                count=param(params, "attacksCount"),
                delay=param(params, "tickDelay"),
                land=CLUSTER_LANDS)
    return effect


# `C_ChargeSkill<M_DashSkill>` and `C_DashSkill`, whose getters return constants.
DASH_REACH = 16.0               # SkillRange, centre to centre; also triggerDistance
DASH_SPEEDS = 50.0, 350.0, 200.0        # startSpeed, acceleration, endSpeed
DASH_PUSH = 150.0, -400.0       # knockbackSpeed, knockbackAcceleration


@dataclass
class Charge:
    """A charge under way (`M_ChargeSkill`)."""
    speed: float
    clip: str = "in"                                # the clip that is on
    knocked: list = field(default_factory=list)     # `knockedUnits`
    reached: bool = False                           # the target has been hit


def dash_ready(action, agent, battle) -> bool:
    """`C_ChargeSkill.ReadyToAct`: the farthest enemy, if it is at least
    `triggerDistance` away, becomes the target."""
    far, best = None, -1.0
    for o in battle.agents:
        if o.team == agent.team or not o.alive:
            continue
        d = (o.x - agent.x) ** 2 + (o.y - agent.y) ** 2
        if d > best:
            far, best = o, d
    if far is None or best < DASH_REACH ** 2:
        return False
    action.aim = far
    return True


def dash_start(action, agent, battle) -> None:
    action.charge = Charge(DASH_SPEEDS[0])


def dash_still(action, agent, battle) -> bool:
    """A target that dies before the charge reaches it gives way to another."""
    if action.aim is not None and action.aim.alive:
        return True
    return not action.charge.reached and dash_ready(action, agent, battle)


def make_dash(params):
    """`C_ChargeSkill.OnChanneling`, every tick of the charge: each enemy
    within reach and not behind the unit is pushed, once per charge, and the
    target ends it. Otherwise the unit moves straight at the target, faster and
    faster. The charge lasts at least as long as the first animation, so after
    a near target it follows it."""
    dmg = param(params, "damage", "Damage")
    magical = _magical(params)

    def channel(action, agent, battle):
        tgt, ch = action.aim, action.charge
        agent.charging = True
        dx, dy = tgt.x - agent.x, tgt.y - agent.y
        hit_target = False
        for o in battle.agents:
            if o.team == agent.team or not o.alive or o in ch.knocked:
                continue
            ox, oy = o.x - agent.x, o.y - agent.y
            if ox * ox + oy * oy >= DASH_REACH ** 2 or ox * dx + oy * dy < 0.0:
                continue
            ch.knocked.append(o)
            hit_target = hit_target or o is tgt
            if dmg > 0.0:
                battle.hit(agent.team, o, dmg, magical=magical, attacker=agent)
            battle.push(o, agent.x, agent.y, *DASH_PUSH)
        if hit_target:
            ch.reached = True
            return True
        ch.speed = min(ch.speed + DASH_SPEEDS[1] * battle.dt, DASH_SPEEDS[2])
        d = math.hypot(dx, dy)
        if d > 1e-5:
            step = ch.speed * battle.dt / d
            agent.x, agent.y = ROOM.clamp_world(agent.x + dx * step, agent.y + dy * step,
                                                inset_of(agent.spec.size))
        return False
    return channel


# `C_SwoopSkill`: how near its target a bird begins to come down, centre to
# centre, how long before the end of its first clip it doubles its speed, and
# when in the last clip it strikes.
SWOOP_REACH, SWOOP_FAST, SWOOP_STRIKE = 60.0, 0.25, 0.42
# The landing's speed brings the gap between the bodies to nothing on the very
# tick of the strike, where rounding alone would say whether one more step of
# about a pixel is due. Less than this is touching, for both engines.
SWOOP_TOUCH = 0.01

# How long after `C_BlinkAwaySkill.CreateEffects` its effect does what it does: the
# one event of the clip "aoe-stun".
PULSE_TIME = 0.12


@dataclass
class Swoop:
    """A Swoop under way (`M_SwoopSkill`)."""
    clip: str = "in"                # the clip that is on: "in", "loop" or "out"
    reached: bool = False           # it has been near its target
    strikes_at: int = 0             # the tick of its strike, 0 when none is due
    landing: float | None = None    # `landingSpeed`


def swoop_ready(action, agent, battle) -> bool:
    """`C_Action.FindValidTarget` with `TakeRandomTarget`: any enemy, at any
    distance."""
    return any(o.team != agent.team and o.alive for o in battle.agents)


def swoop_pick(action, agent, battle) -> None:
    """The target, a uniform pick. The game draws one each time it looks at the
    skill, and the last draw is the one that counts."""
    action.aim = battle.rng.choice([o for o in battle.agents
                                    if o.team != agent.team and o.alive])


def swoop_start(action, agent, battle) -> None:
    """The bird is Invulnerable from here to the end of the cast."""
    swoop_pick(action, agent, battle)
    action.charge = Swoop()
    action.flying = agent.aloft = True


def swoop_still(action, agent, battle) -> bool:
    """A target that can no longer be gone for gives way to another as long as
    the bird has not been near it. After that the cast is over."""
    if action.aim is not None and action.aim.alive:
        return True
    if not action.charge.reached and swoop_ready(action, agent, battle):
        swoop_pick(action, agent, battle)
        return True
    action.flying = False
    return False


def make_swoop(params):
    """`C_SwoopSkill.OnChanneling`, every tick of the flight: straight at the
    target, at `speedMult` times the unit's speed and twice that from the end of
    the first clip on, until it is near.

    A bird that starts close to its target is near it before its first clip is
    over. It then strikes from where it is, and once that clip has ended it lands
    and strikes a second time, if the target is still near."""
    mult = param(params, "speedMult", default=1.0)

    def channel(action, agent, battle):
        if not action.flying:
            return True             # broken off on this tick
        sw, tgt = action.charge, action.aim
        agent.charging = True
        dx, dy = tgt.x - agent.x, tgt.y - agent.y
        d = math.hypot(dx, dy)
        near_it = d <= SWOOP_REACH
        if near_it:
            sw.reached = True
            if sw.clip != "out":
                # With the first clip over, the landing begins on this tick and
                # counts this tick itself.
                last = action.clips[action.variant][1]
                action.anim_timer = last if sw.clip == "loop" else run_down(last, battle.dt)
                sw.clip = "out"
                sw.strikes_at = battle.tick_count + battle.in_ticks(SWOOP_STRIKE)
        else:
            left = action.anim_timer + battle.dt        # this tick is taken off already
            step = agent.speed * mult * (1.0 if left > SWOOP_FAST else 2.0) * battle.dt / d
            agent.x, agent.y = ROOM.clamp_world(agent.x + dx * step, agent.y + dy * step,
                                                inset_of(agent.spec.size))
        swoop_strike(action, agent, battle)
        return near_it
    return channel


def swoop_land(action, agent, battle) -> bool:
    """`C_SwoopSkill.OnFinishing`, every tick of the landing: down to where the
    two bodies touch, at the speed that gets it there for the strike. True when
    it is there."""
    sw, tgt = action.charge, action.aim
    agent.charging = True
    dx, dy = tgt.x - agent.x, tgt.y - agent.y
    d = math.hypot(dx, dy)
    gap = d - (agent.spec.body + tgt.spec.body)
    if gap > SWOOP_TOUCH:
        if sw.landing is None:
            left = (sw.strikes_at - battle.tick_count) * battle.dt
            sw.landing = gap / max(0.01, left)
        step = sw.landing * battle.dt / d
        agent.x, agent.y = ROOM.clamp_world(agent.x + dx * step, agent.y + dy * step,
                                            inset_of(agent.spec.size))
    swoop_strike(action, agent, battle)
    return gap <= SWOOP_TOUCH


def swoop_strike(action, agent, battle) -> None:
    """The landing clip's one event: Magical damage without a crit."""
    sw = action.charge
    if sw.strikes_at and battle.tick_count >= sw.strikes_at:
        sw.strikes_at = 0
        if action.aim.living:
            battle.hit(agent.team, action.aim, param(action.params, "damage", "Damage"),
                       magical=True, attacker=agent)


def can_toss(action, agent, o) -> bool:
    """`C_TossSkill.CanBeTargeted`: a Throwable unit of the side the row names,
    not the thrower itself, that nothing keeps from being touched, that is not
    being pushed and that is not throwing another."""
    ally = str_param(action.params, "targetsIdentity", default=TOSS_TARGETS) == "Ally"
    return (o is not agent and (o.team == agent.team) == ally and o.alive
            and o.spec.throwable and o.knockback is None and o.toss is None)


def toss_ready(action, agent, battle) -> bool:
    """`C_TossSkill.ReadyToAct`: the target it has, if that one is still in range,
    else the nearest, if that is. Units already in a thrower's hands are passed
    over. It does not walk to any."""
    if not any(o.team != agent.team and o.living for o in battle.agents):
        return False

    def free(o) -> bool:
        return can_toss(action, agent, o) and o.thrown is None

    if (action.aim is not None and free(action.aim)
            and battle.in_range(agent, action, action.aim)):
        return True
    near_by = min((o for o in battle.agents if free(o)), default=None,
                  key=lambda o: (o.x - agent.x) ** 2 + (o.y - agent.y) ** 2)
    if near_by is None or not battle.in_range(agent, action, near_by):
        return False
    action.aim = near_by
    return True


def toss_start(action, agent, battle) -> None:
    """The unit is Disabled from here on: it stands there, can still be hit, and
    is picked up at the event of the thrower's clip."""
    from .battle import Toss
    unit, p = action.aim, action.params
    agent.toss = unit.thrown = Toss(
        agent, unit, str_param(p, "tossLocation", default=TOSS_LOCATION),
        param(p, "radius"), param(p, "damage", "Damage", default=TOSS_DAMAGE),
        battle.tick_count + battle.in_ticks(first_event(agent.spec.attack.avatar, "toss")))
    action.holding = True
    unit.vx = unit.vy = 0.0
    unit.intent = "stop"
    battle.stop_walking(unit)
    unit.tree.reset()


def toss_still(action, agent, battle) -> bool:
    """`C_TossSkill.IsStillApplicable`: once the unit is off the ground the throw
    goes on, whatever happens around it."""
    toss = agent.toss
    if toss is not None and toss.unit.thrown is toss:
        if not toss.caught and can_toss(action, agent, toss.unit):
            if battle.tick_count >= toss.catch_at:
                battle.catch(toss)
            return True
        if toss.caught:
            return True
    action.holding = False
    return False


@dataclass
class Blink:
    """A blink under way (`M_BlinkAwaySkill`)."""
    picks_at: int = 0       # the tick of its clip's event, 0 when none is due
    place: tuple[float, float] | None = None        # `targetPos`


def blink_ready(action, agent, battle) -> bool:
    """`C_BlinkAwaySkill.ReadyToAct`: something has set it off. A Mushroom does
    that itself, whenever it can."""
    if action.name not in BLOW_BLINKS:
        battle.try_blink(agent, action)
    return action.struck


def blink_start(action, agent, battle) -> None:
    """The unit is Invulnerable from here until it is where it goes."""
    action.struck = False
    event = first_event(agent.spec.attack.avatar, "blink")
    action.charge = Blink(battle.tick_count + battle.in_ticks(event) if event else 0)
    action.flying = agent.aloft = True


def blink_wait(action, agent, battle) -> None:
    """The event of the RangeBlinkers' clip."""
    if action.charge.picks_at and battle.tick_count >= action.charge.picks_at:
        blink_pick(action, agent, battle)


def blink_pick(action, agent, battle) -> None:
    """`C_BlinkAwaySkill.CreateEffects`: where it goes is settled, and the effect
    that stuns those around it, or pushes them, starts."""
    from .battle import Pulse
    p, pushes = action.params, action.name not in BLOW_BLINKS
    action.charge = Blink(place=battle.blink_place(agent, pushes))
    battle.pulses.append(Pulse(
        battle.tick_count + battle.in_ticks(PULSE_TIME), agent, agent.x, agent.y,
        param(p, "radius", "Radius"), param(p, "duration", "Duration"), pushes))


def make_blink(params):
    """`C_BlinkAwaySkill.Interact`, as its first clip ends: the unit is there, on
    the ground again and without a target. Without an event in its clip, which is
    every one but the RangeBlinkers', the place is settled only now."""
    def effect(action, agent, battle):
        if action.charge.place is None:
            blink_pick(action, agent, battle)
        agent.x, agent.y = ROOM.clamp_world(*action.charge.place, inset_of(agent.spec.size))
        action.flying = agent.aloft = False
        agent.target = None
        battle.stop_walking(agent)
        for act in agent.actions:
            act.followed_at = -2    # it looks for a new path at once
    return effect


def make_toss(params):
    def effect(action, agent, battle):
        toss = agent.toss
        if toss is None:
            return              # a repeat by MultiCast: its unit is in the air
        action.holding = False
        if not toss.caught:
            battle.catch(toss)
        battle.launch(toss)
    return effect


def make_devour(params):
    """One bite of the Plant (`C_DevourSkill.CreateDamage`): a flat amount and a
    share of the maximum health of the unit in its mouth, Magical, without a
    crit. BattleFury raises the flat part alone."""
    flat = param(params, "FixedDamage")
    share = param(params, "PercentDamage") / 100.0

    def effect(action, agent, battle):
        prey = agent.prey
        battle.hit(agent.team, prey, flat * agent.fury_mult + share * prey.max_hp,
                   magical=True, attacker=agent)
    return effect


def make_manaburn(params):
    amount = param(params, "amount", "Amount")
    radius = param(params, "radius", "Radius")

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is None or not tgt.alive:
            return
        for o in _targets_in_radius(battle, tgt, radius, agent.team, own=0.5):
            o.mana = max(0.0, o.mana - amount)
    return effect


def make_summon(params):
    cls = str_param(params, "class", "Class", "summonClass")
    # Animate (mutation 230) spells it `summonLevel`.
    level = int(param(params, "level", "Level", "summonLevel", default=1) or 1)
    amount = int(param(params, "amount", "Amount", default=1) or 1)

    # `C_SummonSkill.TraitsAfterSpawn`: Temporary on the player's side alone.
    def effect(action, agent, battle):
        if not cls:
            return
        for _ in range(amount):
            battle.summon(agent, cls, level, spawn_time(cls), temporary=agent.team == 0)
    return effect


def make_egg(params):
    def effect(action, agent, battle):
        battle.throw_egg(agent, action)
    return effect


def make_fireball(params):
    damage, radius = param(params, "damage"), param(params, "radius")

    def effect(action, agent, battle):
        battle.throw_fireball(agent, action, damage, radius)
    return effect


def make_leeches(params):
    def effect(action, agent, battle):
        battle.shoot_leeches(agent, action)
    return effect


# `C_CollectLeechesSkill.SkillRange`, between the two bodies.
LEECH_REACH = 8.0


def leech_ready(action, agent, battle) -> bool:
    """It keeps its Leech while that one is there and in range, else takes the
    nearest if that one is."""
    if (action.aim is not None and action.aim.living
            and battle.in_range(agent, action, action.aim)):
        return True
    leech = battle.nearest_leech(agent)
    if leech is None or not battle.in_range(agent, action, leech):
        return False
    action.aim = leech
    return True


def leech_still(action, agent, battle) -> bool:
    return ((action.aim is not None and action.aim.living)
            or leech_ready(action, agent, battle))


def make_eat_leech(params):
    def effect(action, agent, battle):
        battle.eat_leech(agent, action)
    return effect


def make_buff_self(params):
    duration = param(params, "duration", "Duration")
    stat = str_param(params, "stat", "Stat", default="")
    value = param(params, "value", "Value")
    percentage = param(params, "percentage", default=1.0) >= 1.0
    armor_bonus = param(params, "armorBonus", "ArmorBuff")
    speed_bonus = param(params, "speedBonus")
    # A Tank's skill (`C_TankSkill.Interact`) taunts as well. TankWithBlock then gives
    # the caster a "Block" status of `blockAmount` charges against
    # `blockDamageType` (see `Battle.hit`). It has no time limit
    # (`C_BlockStatus.GetInfiniteProgress`); a new cast sets the charges again.
    tank = is_tank_skill(params)
    block = int(param(params, "blockAmount") or 0)
    block_type = str_param(params, "blockDamageType", default="Physical")

    # `C_StatBonusCastSkill.ApplyStatus` does nothing while the last cast's status
    # runs (a repeat from MultiCast; `buff_self_ready` stops the unit's own casts).
    def effect(action, agent, battle):
        from .battle import STACK_NONE, STACK_PROLONG, damage_type_mask
        landed = battle.add_buff(
            agent, duration=duration,
            armor_pct=armor_bonus,
            speed_flat=speed_bonus,
            attack_speed_pct=value if (stat == "AttackSpeed" and percentage) else 0.0,
            source=battle.cast_key(agent, action),
            stack=STACK_PROLONG if tank else STACK_NONE,
        )
        if tank and landed:
            battle.taunt(agent, duration)
        if block > 0:
            agent.block_left, agent.block_mask = block, damage_type_mask(block_type)
    return effect


def is_tank_skill(params) -> bool:
    """Whether a self buff is a `C_TankSkill` with that skill's own armour bonus."""
    return "armorBonus" in params


def buff_self_ready(action, agent, battle) -> bool:
    """`C_StatBonusCastSkill.ReadyToAct`: not while the bonus of the last cast
    runs. A Tank's skill has no such test, and needs an enemy in its range."""
    if is_tank_skill(action.params):
        return battle.acquire(agent, action)
    return not battle.holds(agent, battle.cast_key(agent, action))


def make_shield(params):
    """`C_ShieldSkill.Interact`: the unit's one shield, new or as good as new. It
    has no time limit, and `Battle.lose` is what uses it up."""
    amount = max(0.0, param(params, "amount"))

    def effect(action, agent, battle):
        if agent.shield is None:
            agent.overheal_first = agent.overheal is not None
        agent.shield = amount
    return effect


def shield_ready(action, agent, battle) -> bool:
    """`C_ShieldSkill.ReadyToAct`: no shield, or one that is not whole."""
    return agent.shield is None or agent.shield < param(action.params, "amount")


def make_debuff_around(params):
    duration = param(params, "duration", "Duration")
    amount = param(params, "amount", "Amount")
    stat = str_param(params, "stat", "Stat", default="")
    percentage = param(params, "percentage", "Percentage", default=0.0) >= 1.0
    radius = param(params, "radius", "Radius", default=60.0)

    # `M_DelayedDebuffEffect.OnApply`: a target holds one status per caster.
    def effect(action, agent, battle):
        from .battle import STACK_PROLONG
        key = battle.cast_key(agent, action)
        for o in _targets_in_radius(battle, agent, radius, agent.team, own=1.0, other=0.5):
            if stat == "Armor":
                battle.add_buff(o, duration=duration,
                                armor_pct=-amount if percentage else 0.0,
                                armor_flat=0.0 if percentage else -amount,
                                source=key, stack=STACK_PROLONG)
            elif stat == "AttackSpeed":
                battle.add_buff(o, duration=duration, attack_speed_pct=-amount,
                                source=key, stack=STACK_PROLONG)
    return effect


# `C_SciCastSkill..cctor`: the stats a cast picks from, in this order.
SCI_CAST_STATS = ("armor", "damage", "attack_speed")


def make_sci_cast(params):
    """SciCast (the SciTower): `ReadyToAct` draws the cast type, Buff when
    the draw is under 0.5 and Debuff otherwise, then a stat from
    {Armor, Damage, AttackSpeed} (`RND.Element`); `ConstructStatus` builds a
    "SciCast" `M_StatBonusStatus` of the row's `<Stat>Buff`, or minus its
    `<Stat>Debuff`, always as a percentage, and `AddStatusesToUnits` puts it
    on every unit of the caster's side (Buff) or the other side (Debuff) for
    `Duration`. A unit that still holds this tower's last one keeps that one,
    stat and all, and only its time goes up. With ImprovedSciCast the bonus on Damage
    goes on magic in place of the attacks (`C_MagicDamageBonusStatus`), and the other
    five casts are the same (`Agent.sci_magic`). The game draws from its global
    generator each time the skill is checked; here the two draws come from the
    fight's, at the cast."""
    duration = param(params, "Duration", "duration")
    values = {"damage": (param(params, "DamageBuff"), param(params, "DamageDebuff")),
              "armor": (param(params, "ArmorBuff"), param(params, "ArmorDebuff")),
              "attack_speed": (param(params, "ASBuff"), param(params, "ASDebuff"))}

    def effect(action, agent, battle):
        from .battle import STACK_PROLONG
        debuff = not battle.rng.random() < 0.5
        stat = SCI_CAST_STATS[battle.rng.randrange(len(SCI_CAST_STATS))]
        buff, deb = values[stat]
        amount = -deb if debuff else buff
        if agent.sci_magic and stat == "damage" and not debuff:
            stat = "magic_damage"
        key = battle.cast_key(agent, action)
        for o in list(battle.agents):
            if o.alive and ((o.team != agent.team) if debuff else (o.team == agent.team)):
                battle.add_stat_buff(o, duration, [(stat, amount, True)],
                                     source=key, stack=STACK_PROLONG)
    return effect


def panic_ready(action, agent, battle) -> bool:
    """`C_PanicSkill.ReadyToAct`: an enemy within `triggerRadius`, or at once
    without one (the Rat)."""
    return action.range_world <= 0.0 or battle.acquire(agent, action)


def panic_still(action, agent, battle) -> bool:
    """NC-PanicSkill never asks whether the cast still applies."""
    return True


def make_panic(params):
    """`C_PanicSkill.Interact`: the caster itself takes a fear and a share more
    speed, as one status (`M_CombinedStatus`), and runs (`Battle.flee`). With a
    `triggerRadius` the enemies within `tauntRadius` go after it for as long."""
    from .actions import TAUNT_EXTRA
    duration = param(params, "Duration", "duration")
    speed = param(params, "speedBonus")
    taunts = param(params, "triggerRadius") > 0.0
    radius = param(params, "tauntRadius")
    mechanic = param(params, "mechanic") >= 1.0

    def effect(action, agent, battle):
        from .battle import Q_MECHANICS, Q_NEGATIVE, Q_POSITIVE, STACK_PROLONG
        if battle.resists(agent, Q_NEGATIVE | Q_POSITIVE | (Q_MECHANICS if mechanic else 0)):
            return
        agent.apply_status("panic", duration)
        if speed:
            # Its one say was above: `mechanic` keeps evasion from a second.
            battle.add_stat_buff(agent, duration, [("speed", speed, True)], mechanic=True,
                                 source=battle.cast_key(agent, action), stack=STACK_PROLONG)
        if taunts:
            battle.taunt(agent, duration, radius - TAUNT_EXTRA, tank=False)
    return effect


EFFECT_BUILDERS = {
    "direct": make_direct,
    "aoe": make_aoe,
    "juggernaut": make_juggernaut,
    "heal": make_heal,
    "heal_bot": make_heal_bot,
    "drain": make_drain,
    "barrage": make_barrage,
    "dash": make_dash,
    "swoop": make_swoop,
    "toss": make_toss,
    "devour": make_devour,
    "manaburn": make_manaburn,
    "summon": make_summon,
    "egg": make_egg,
    "fireball": make_fireball,
    "leeches": make_leeches,
    "eat_leech": make_eat_leech,
    "buff_self": make_buff_self,
    "shield": make_shield,
    "debuff_around": make_debuff_around,
    "sci_cast": make_sci_cast,
    "panic": make_panic,
}


# Effects whose cast has a condition of its own, those that pick their target
# as the cast starts, and those that keep it by a rule of their own
# (`Action.ready`, `Action.on_start`, `Action.still`).
READY_OF = {"buff_self": buff_self_ready, "heal_bot": heal_bot_ready, "drain": drain_ready, "barrage": barrage_ready,
            "dash": dash_ready, "swoop": swoop_ready, "eat_leech": leech_ready,
            "panic": panic_ready, "toss": toss_ready, "shield": shield_ready,
            "blink": blink_ready}
ON_START_OF = {"barrage": barrage_start, "dash": dash_start, "swoop": swoop_start,
               "toss": toss_start, "blink": blink_start, "juggernaut": juggernaut_start}
ON_WAIT_OF = {"blink": blink_wait}
STILL_OF = {"heal_bot": heal_bot_still, "barrage": barrage_still, "dash": dash_still,
            "swoop": swoop_still, "eat_leech": leech_still, "panic": panic_still,
            "toss": toss_still, "juggernaut": juggernaut_still}
FINISH_OF = {"swoop": swoop_land}
# Those with a tree of their own.
TREE_OF = {"dash": "NC-ChargeSkill", "swoop": "NC-SwoopSkill",
           "devour": "NC-DevourSkill", "eat_leech": "NC-CollectLeeches",
           "panic": "NC-PanicSkill", "blink": "NC-BlinkAway",
           "juggernaut": "NC-SkillWalking"}
# `C_DevourSkill`: how near its target the Plant has to be, body to body.
DEVOUR_REACH = 12.0


# --------------------------------------------------------- applying to a unit

def apply_unit_skills(agent, tables: dict) -> list:
    """Attach a unit's Skills.json entries. Returns extra Actions to run.

    Passives become fields on the agent; actives become Actions driven by the
    generic NC-Skill tree, exactly like class skills.
    """
    from .data import skills_by_id

    by_id = skills_by_id(tables)
    extra: list = []
    for prio, sid in enumerate(agent.spec.skills):
        row = by_id.get(sid)
        if row is None:
            continue
        cs = row.get("CSClass")
        h = handler_for(cs)
        p = {}
        for i in range(1, 11):
            n = row.get(f"Param{i}Name")
            if n:
                p[n] = row.get(f"Param{i}Value")
        from .model_defaults import with_model_defaults
        p = with_model_defaults(cs, p)

        if h.kind in (NOOP, UNIMPLEMENTED):
            continue

        if h.kind == PASSIVE:
            if cs == "SplashAround":
                agent.splash = (param(p, "percent", "Percent", default=100.0),
                                param(p, "radius", "Radius", default=0.0))
            elif cs == "Evasion":
                agent.evasions.append(evasion_entry(p))
            elif cs == "StatusEvasion":
                agent.status_evasions.append(status_evasion_entry(p))
            elif cs == "CriticalStrike":
                agent.crit_chance = max(agent.crit_chance, param(p, "chance", "Chance"))
                agent.crit_mult = max(agent.crit_mult, param(p, "mult", "value", default=1.0))
            elif cs == "Regeneration":
                agent.regen = (str_param(p, "stat", default="Mana"),
                               param(p, "period", default=10.0),
                               param(p, "value", default=0.0))
            elif cs == "Vampirism":
                agent.vampirisms.append(vampirism_entry(p))
            elif cs == "FurySwipe":
                agent.fury_per_stack += param(p, "amount", default=0.0)
            elif cs == "Reflection":
                agent.reflect_pct = param(p, "percent", "Percent")
            elif cs == "Splash":
                agent.projectile_splash = (
                    param(p, "percent", "Percent", default=100.0),
                    param(p, "radius", "Radius", default=0.0))
            elif cs == "ExplodeProjectile":
                agent.explodes.append(explode_entry(p))
            elif cs == "AoeBurn":
                agent.aoe_burns.append((param(p, "Damage", "damage"),
                                        param(p, "Radius", "radius"),
                                        param(p, "ManaCost", "manaCost", "manacost"),
                                        param(p, "Duration", "duration"),
                                        int(param(p, "Ticks", "ticks", default=1))))
            elif cs == "PassiveBurn":
                from .battle import damage_type_mask
                agent.passive_burns.append(
                    (damage_type_mask(str(str_param(p, "damageType", "DamageType",
                                                    default="Physical"))),
                     param(p, "Damage", "damage"),
                     param(p, "Duration", "duration"),
                     int(param(p, "Ticks", "ticks", default=1))))
            elif cs in ("PassiveKnockback", "EventualKnockback"):
                agent.knockbacks.append(knockback_entry(p))
            elif cs in ("TransformAfterDeath", "FireheadDeath", "DamageOnDeath",
                        "FirestarterDeath"):
                agent.on_death.append((cs, p))
            else:
                # The hook passives: the same mechanics the mutation table
                # names, reached here when a unit carries one as a skill.
                from .mutations import ON_ATTACK, ON_CAST, ON_DAMAGED, STANDING
                if cs in ON_ATTACK:
                    agent.on_attack.append((cs, p))
                elif cs in ON_DAMAGED:
                    agent.on_damaged.append((cs, p))
                elif cs in ON_CAST:
                    agent.on_cast.append((cs, p))
                elif cs in STANDING:
                    agent.standing.append((cs, p))
                elif cs == "ResurrectionChance":
                    agent.resurrect = (
                        param(p, "chance", "Chance"),
                        param(p, "healthValue", "HealthValue"),
                        str(p.get("percentage", "false")).lower() == "true")
            continue

        # ACTIVE
        act = active_action(cs, p, agent.spec, priority=UNIT_SKILL + prio)
        if act is not None:
            extra.append(act)
    return extra


def active_action(cs: str, p: dict, spec, priority: int):
    """An active skill as an Action driven by the generic NC-Skill tree: a
    unit's Skills.json entry, or an active mutation's row (which spells the
    mana cost `manaCost`). None when no generic effect covers it."""
    from .actions import SELF_CAST, TANK_RANGE, Action, dodge_action
    from .attacks import clip_length, skill_clips
    h = handler_for(cs)
    if h.effect == "dodge":
        return dodge_action(p, priority)
    builder = EFFECT_BUILDERS.get(h.effect)
    if builder is None:
        return None
    if cs == "AntiHeal":
        # `C_AntiHealSkill`: an infinite range, and every enemy gets the status.
        p = dict(p, range=EVERYWHERE, radius=EVERYWHERE)
    eff = builder(p, cs) if h.effect == "status" else builder(p)
    own = param(p, "range", "Range", default=0.0)
    rng = own or spec.range_world
    if h.effect == "heal_bot":
        rng = param(p, "radius", "Radius")      # `C_HealBotSkill.SkillRange`
    if cs in ("TankWithBlock", "TankSkill"):
        rng = TANK_RANGE
    if cs in SELF_CAST:
        rng = 0.0
    channels = h.effect in ("dash", "swoop")
    if h.effect == "dash":
        rng = DASH_REACH
    devour = h.effect == "devour"
    if devour:
        rng = DEVOUR_REACH
    if h.effect in ("leeches", "swoop"):
        rng = EVERYWHERE
    if h.effect == "eat_leech":
        rng = LEECH_REACH
    if h.effect == "panic":
        rng = param(p, "triggerRadius")
    if h.effect == "blink":
        rng = 0.0
    if h.effect == "toss":
        rng = param(p, "range", "Range", default=TOSS_RANGE)
    clips = skill_clips(spec.attack.avatar, cs)
    if h.effect == "juggernaut":
        # Its first clip is stretched to the length of the cast.
        clips = tuple((param(p, "duration"), end) for _, end in clips)
    return Action(
        name=cs, tree_name=TREE_OF.get(h.effect, "NC-Skill"),
        range_world=rng, unit_range=not own and rng == spec.range_world,
        cooldown=param(p, "cooldown", "Cooldown", default=0.0),
        mana_cost=param(p, "manacost", "ManaCost", "manaCost", default=0.0),
        effect=None if channels else eff, channel=eff if channels else None,
        params=p, priority=priority,
        ready=READY_OF.get(h.effect), on_start=ON_START_OF.get(h.effect),
        still=STILL_OF.get(h.effect), finish=FINISH_OF.get(h.effect),
        on_wait=ON_WAIT_OF.get(h.effect),
        clips=clips,
        end_clip=clip_length(spec.attack.avatar, "cast-recovery") if devour else 0.0,
        # `C_BaseChannelSkill` is an `IAnimationSequenceProvider`, and of the
        # units' skills only the healing channel is built on it.
        own_pace=cs != "HealChannel",
    )


def run_death_effects(agent, battle) -> None:
    """Fire a unit's on-death skills once."""
    for cs, p in agent.on_death:
        if cs == "TransformAfterDeath":
            # The new unit is not Spawning: it can act from the next tick.
            cls = str_param(p, "Class", "class")
            amount = int(param(p, "amount", "Amount", default=1) or 1)
            if cls:
                battle.turn_into(agent, cls, int(param(p, "level", default=1) or 1), amount)
        elif cs in ("FireheadDeath", "DamageOnDeath", "FirestarterDeath"):
            dmg = param(p, "value", "Value", "damage", "Damage")
            radius = param(p, "radius", "Radius", default=0.0)
            if not dmg:
                continue
            if radius:
                own, other = (0.5, 1.0) if cs == "DamageOnDeath" else (1.0, 0.5)
                for o in _targets_in_radius(battle, agent, radius, agent.team,
                                            own=own, other=other):
                    battle.hit(agent.team, o, dmg)
            else:
                foes = [o for o in battle.agents if o.team != agent.team and o.alive]
                if foes:
                    battle.hit(agent.team, battle.rng.choice(foes), dmg)


# Status names each CSClass applies, and the field its duration comes from.
STATUS_OF = {
    "Stun": "stun",
    "Silence": "silence",
    "Fear": "panic",
    "WatcherDisable": "silence",
    "AntiHeal": "anti_heal",
}


def make_status(params, cs_class=""):
    duration = param(params, "duration", "Duration")
    radius = param(params, "radius", "Radius", default=0.0)
    dmg = param(params, "damage", "Damage")
    status = STATUS_OF.get(cs_class, "stun")
    magical = _magical(params)

    def effect(action, agent, battle):
        tgt = action.aim
        if tgt is None or not tgt.alive:
            return
        # `C_SilenceSkill.Interact`: the target and the enemies around it.
        victims = [tgt] if not radius else _targets_in_radius(
            battle, tgt, radius, agent.team, own=1.0, other=0.5)
        for o in victims:
            battle.afflict(o, status, duration)
            if dmg:
                battle.hit(agent.team, o, dmg, magical=magical, attacker=agent)
    return effect


EFFECT_BUILDERS["status"] = make_status
EFFECT_BUILDERS["blink"] = make_blink
