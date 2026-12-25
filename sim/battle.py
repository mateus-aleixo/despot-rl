"""The reference battle simulation.

Fixed-timestep loop. Each agent runs the game's own behaviour trees: NC-BaseUnit
with one subtree per action injected into the dynamic Selector the runtime fills
via `C_Unit.TryResolveAction`. Actions are the default attack plus the unit's
class skill; the tree leaves are generic and act on whichever action the
enclosing `ActionScope` has bound.

Verified against the game binary:
  * damage: `CS_Damage.Apply` runs resistance, then armor
      resistance:  amount = (1 - resistance) * amount
      armor:       amount = max(amount - (armor + bonusArmor) * armorMult,
                                min(max(amount, 0), 1.0))
  * a unit starts with all its mana (`CS_Units.PopulateUnitModel`), and only
    Regeneration and a few skills give any back: `CS_Damage.InflictDamage` takes
    mana from the target for `DamageType.Mana` (0x20) and gives none
  * in-range test: `BT.DefaultAttack.ReachedTarget` is
      SkillRange^2 > sqrDistance   (plain centre-to-centre, no radii)
  * SkillRange comes from the class-skill group if there is one, else the
    unit's own Range (`C_Action.get_SkillRange`)
  * an item's base value adds: Novice Speed 80 + broadsword Speed 20 = 100,
    matching `UnitMovement.speed` on the shipped Swordsman prefab. Its
    per-level term does not add -- see `sim/spec.py`
  * class skill levels: `Meta.Classes[cls].Skill` plus ClassSkills.json's
    `HumansRequired`

Everything else that carries a number is declared in `assumptions.py`.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import random
import dataclasses
from dataclasses import dataclass, field

from .actions import (BLOW_BLINKS, CIRCLE, CIRCLE_APART, CIRCLE_LEAST, CIRCLE_RADIUS,
                      GROUP_SUMMONS, LINK_GROUP, LINK_LEAST, LINK_THRESHOLD, MANA_TIE,
                      MASS_TAUNT_RANGE,
                      PLACE_APART, PLACE_KEPT, PLACE_LATE, PLACE_LATE_LEAST, PLACE_REACHED,
                      PLACE_THROUGH, SHOWER_LONGER,
                      SUMMONS, TANK_GROUP, TANK_RANGE, TANK_SPACING, TAUNT_EXTRA, Action,
                      build_actions, resolve_class_skills)
from .assumptions import CELL, DEFAULT, PICK_NEXT, ROOM_SIZE, Assumptions
from .attacks import (BURST, FLY, HIT, NEAR, NEAR_REACH, SHOVE, SHOVE_PUSH, SHOVE_RADIUS,
                      TOSS_HAND, TOSS_HANDS, clip_length, fireball_speed, flight_clips,
                      plain_clips, spawn_time)
from .bt import ActionScope, Node, build_tree
from .bt_leaves import TIMER_END, BTContext, run_down
from .nav import (NODE_COST, NODE_COST_MOST, NODE_COST_STEP, ROOM, STUCK_AFTER, Crowd,
                  Grid, PathFollower, Paths, anywhere, closest_cell, inset_of, near,
                  open_path, path_cost, trim)
from .orca import LOCKED, RECIPROCAL, new_velocity
from .spec import UnitSpec, body_of, build_unit

ENEMY = 1           # the team that is not the player's

# Distances (or their squares) this close count as the same: the engines keep
# positions in floats of different sizes.
NEARER = 1e-2
RVO_TIME_HORIZON = 0.5
RVO_MAX_NEIGHBOURS = 10

BT_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "extracted" / "bt"
_GRAPH_CACHE: dict[str, dict] = {}


def load_graph(name: str) -> dict:
    if name not in _GRAPH_CACHE:
        _GRAPH_CACHE[name] = json.loads((BT_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return _GRAPH_CACHE[name]


def build_unit_tree(actions: list[Action]) -> Node:
    """Base tree with one ActionScope-wrapped subtree per action, by priority."""
    root = build_tree(load_graph("NC-BaseUnit"))
    slot = _find_action_slot(root)
    if slot is None:
        raise RuntimeError("no action slot found in NC-BaseUnit")
    for act in sorted(actions, key=lambda a: -a.priority):
        slot.children.append(ActionScope(act, build_tree(load_graph(act.tree_name))))
    return root


def _find_action_slot(node: Node) -> Node | None:
    """The empty dynamic Selector under BinarySelector<CanFight>."""
    if node.kind == "BinarySelector":
        cond = node.raw.get("_condition") or {}
        if cond.get("$type") == "CanFight" and node.children:
            first = node.children[0]
            if first.kind == "Selector" and not first.children:
                return first
    for c in node.children:
        found = _find_action_slot(c)
        if found is not None:
            return found
    return None


def apply_damage(amount: float, armor: float, resistance: float,
                 magical: bool = False, armor_mult: float = 1.0,
                 bonus_armor: float = 0.0) -> float:
    """Damage after mitigation. Mirrors CS_Damage.Apply's order."""
    if magical:
        amount = (1.0 - resistance) * amount
    else:
        eff_armor = (armor + bonus_armor) * armor_mult
        floor = min(max(amount, 0.0), 1.0)
        amount = max(amount - eff_armor, floor)
    return amount


# `C_Fight.Start` holds both sides still for `DELAY_SINGLE` (0.5 s of real time, 3.5
# in King of the Hill) with `C_Fight.delayed`, and the fight's clock,
# `C_Fight.time`, runs meanwhile (`SimulationStep` 0x180710b90). The sim starts as
# the units do, so its clock is this far ahead. Regeneration and the escalation
# go by it.
FIGHT_DELAY = 0.5

# `C_Fight`'s escalation, read 2026-11-06 (`_Fight`, `EnhanceUnit`,
# `ExhaustUnit`). Once the fight's time reaches `_MIDDLE_FIGHT_TIME` (1200 in
# the final boss room) every unit of both sides, and every unit that joins
# later (`TeamExtensions.SubscribeUnits`), gets "BattleFury", a
# `M_DamageBonusOverTimeStatus` with tickTimer 2, percentage and value 10 that
# never ends: each tick sets damageMult to damageMult * (1 + 10/100), which the
# default attack multiplies its damage by. At `_LONG_FIGHT_TIME` (1320) each
# also gets an `M_DyingDotStatus` with tickTimer 3, percentage and damage 10:
# each tick deals 10% of the unit's own `totalMaxHealth` as Direct damage. A
# status's first tick comes one tickTimer after it is applied (`ApplyStatus`
# sets timeRemaining = tickTimer).
MIDDLE_FIGHT_TIME, MIDDLE_FIGHT_TIME_FINAL_BOSS = 120.0, 1200.0
LONG_FIGHT_TIME, LONG_FIGHT_TIME_FINAL_BOSS = 180.0, 1320.0
FURY_TICK, FURY_MULT = 2.0, 1.1
DYING_TICK, DYING_PCT = 3.0, 10.0

# `StatusType` (dump.cs): what `C_Status.Qualify` says a status is, a flags
# set. Stun, silence, fear (the sim's "panic"), taunt, hex, anti-heal and the
# damage-over-time statuses are Negative; a `M_StatBonusStatus` is Positive or
# Negative by the sign of its value, with Mechanics added when the row says
# `mechanic`; DyingDot always carries Mechanics. `C_StatusEvasionSkill` reads
# it (see `Battle.resists`).
Q_POSITIVE, Q_NEGATIVE, Q_MECHANICS = 1, 2, 4
# The `Agent.statuses` that are Negative. `HealBotEmpty` is Mechanics.
NEGATIVE_STATUSES = ("stun", "silence", "panic", "anti_heal")

# Revival (246). A unit without a `death` clip of its own, as most humans are, plays
# a `universal-death`, and all ten of them last this long. The `revive` effect gives
# the unit back `REVIVE_TIME` into its clip, with a push (speed, acceleration) that
# goes nowhere. The push is a little short of the game's 30, so that rounding cannot
# add a tick to its half second.
UNIVERSAL_DEATH, REVIVE_TIME, REVIVE_PUSH = 0.5, 1.8, (29.99, -60.0)


def quality(stats) -> int:
    """`C_StatBonusStatus.Qualify`, over all the stats a buff carries."""
    q = 0
    for _, amount, _ in stats:
        q |= Q_POSITIVE if amount > 0.0 else (Q_NEGATIVE if amount < 0.0 else 0)
    return q


# `StatusStackBehaviour` (dump.cs): what a status does when its source already
# has one running on the unit (`StatusExtensions.ApplyBehaviour`). None leaves
# the running one alone and adds nothing; ProlongDuration sets it up again and
# raises its time left to the new duration when that is longer
# (`C_Status.ProlongTime`); CreateNew adds another. BuffAttack, BuffOnCasted,
# BuffOnDeath and BuffOnForeignDeath default to ProlongDuration: their models'
# `[DefaultValue]` boxes 1.
STACK_NONE, STACK_PROLONG, STACK_CREATE_NEW = 0, 1, 2
_STACK = {"none": STACK_NONE, "prolongduration": STACK_PROLONG, "createnew": STACK_CREATE_NEW}

# A mutation's place among its side's, in the parameters `apply_to_agents` hands
# its passives, and where the keys built from it start (`Battle.passive_key`):
# above any `source_key`.
MUTATION_PLACE = "mutation place"
MUTATION_KEYS = 1 << 20
MUTATION_SIDE = 4096


def stack_behaviour(params: dict) -> int:
    """A row's `stackBehaviour`, ProlongDuration when it names none."""
    v = params.get("stackBehaviour", params.get("StackBehaviour"))
    return _STACK.get(str(v).lower(), STACK_PROLONG) if v is not None else STACK_PROLONG


# `DamageType`, verbatim from the dumped enum. It is a flags set, and the
# agent-level passives gate on it: a skill with `damageType: Physical` fires
# only when the damage it sees carries that flag, and `Secondary` (splash and
# other knock-on damage) never triggers a passive at all.
DT_PHYSICAL = 1
DT_MAGICAL = 2
DT_DIRECT = 4
DT_HEAL = 8
DT_REFLECTED = 16
DT_MANA = 32
DT_SECONDARY = 64
DT_CANT_BE_EVADED = 128
DT_EXCEED = 256
DT_HEAL_CLASS_SKILL = 512

# `RubberBulletAddon.EffectTimeReduction`: what a bounce keeps of a shot's time.
REBOUND_TIME = 0.75

# `C_EvasionSkill.OnTryToEvade` builds its jump-back with these two literals,
# read out of the two rip-relative floats it passes to `M_Knockback.Get`.
JUMP_BACK_SPEED = 150.0
JUMP_BACK_ACCEL = -280.0

# `C_Action.SearchUnitTargets`: a walking unit looks for its target again after
# 0.4 s plus a random part of 0.2 s.
SEARCH_EVERY, SEARCH_SPREAD = 0.4, 0.2
# `C_FearAction.SetTarget`: a frightened unit looks where to run every 0.5 s. The
# corners it can turn to, (row, column) of `ROOM`, in the order of `GetCorners`.
FEAR_LOOK = 0.5
FEAR_CORNERS = ((32, 1), (0, 0), (32, 77), (0, 77))
# `C_CollectLeechesSkill` searches every 5 s, and a leech flies for 0.4 s.
LEECH_SEARCH, LEECH_FLIGHT = 5.0, 0.4
# Ticks before a unit that found no path asks again. The game does it as soon as
# the answer is back, a frame or two later.
SEARCH_AGAIN = 2
# Health below this is none: the rounding of a sum of hits that comes to it exactly.
HP_TIE = 1e-3
# The share of its maximum below which a unit counts as hurt (`Battle.is_hurt`).
HURT_BELOW = 1.0 - 1e-5

DAMAGE_TYPES = {
    "Physical": DT_PHYSICAL, "Magical": DT_MAGICAL, "Direct": DT_DIRECT,
    "Heal": DT_HEAL, "Reflected": DT_REFLECTED, "Mana": DT_MANA,
    "Secondary": DT_SECONDARY, "CantBeEvaded": DT_CANT_BE_EVADED,
    "Exceed": DT_EXCEED, "HealClassSkill": DT_HEAL_CLASS_SKILL,
}


def damage_type_mask(name: str | None) -> int:
    """A `damageType` parameter as its flags value. Absent means "any"."""
    if not name:
        return 0
    return sum(DAMAGE_TYPES.get(part.strip(), 0) for part in str(name).split(","))


# The stat names a timed status can carry, mapped onto what the agent folds
# them into. `M_StatBonusStatus` is one (stat, value, percentage) triple, and
# every buff in this sim -- class skill, unit skill or mutation -- is a list of
# them with a duration.
BUFF_STATS = ("armor", "speed", "attack_speed", "damage", "resistance", "health", "magic_damage")

STAT_TO_BUFF = {
    "Armor": "armor", "Speed": "speed", "AttackSpeed": "attack_speed",
    "Damage": "damage", "Resistance": "resistance", "Health": "health",
}


@dataclass
class Buff:
    remaining: float
    # (stat, amount, percentage) triples, the shape M_StatBonusStatus carries.
    stats: tuple = ()
    # The status's `reference`, the source the stack rule matches on
    # (`Battle.source_key`); -1 for a buff that stacks whatever it meets.
    source: int = -1


# The `source` of the bonus an Impostor has while its disguise lasts
# (`mutations.send_impostor`). No other status has a negative one but -1.
DISGUISE_KEY = -2


@dataclass
class SpiritLink:
    """`M_SpiritLinkStatus`: what one unit has of a link, with a time of its own."""
    remaining: float
    share_pct: float
    members: list = field(default_factory=list)
    # The percentage of its health that no unit goes below for another.
    threshold: float = 0.0


@dataclass
class LinkGroup:
    """Three Monks and the units that one of them will link (`Battle.group_links`)."""
    units: list
    related: list = field(default_factory=list)
    linked: bool = False


@dataclass
class Circle:
    """Three Cultists or Scientists that share one summon, or the units of a
    group that casts where it stands (`Battle.group_circles`)."""
    skill: str
    x: float                    # its middle, where the summon appears
    y: float
    members: list = field(default_factory=list)
    places: list = field(default_factory=list)      # one for each, or none
    started: bool = False       # they have paid, and it can not be called off
    summoned: bool = False
    summon: Agent | None = None
    broken: bool = False


@dataclass
class Fear:
    """How far a frightened unit is with its run (`Battle.flee`)."""
    place: tuple[float, float] | None = None
    look_at: int = 0            # the tick it looks where to run again
    search_at: int = 0          # and the one it looks for a path
    cowers: bool = False        # `UnitTrait.Catatonic`


# `C_TossSkill`: the speed of a throw, what it loses each second times the way to
# go, so that it stops there, the speed at which the unit comes down
# (`fallTreshold`), and how long after it touches the ground the blow falls.
TOSS_SPEED, TOSS_SLOW, TOSS_FALL, TOSS_BLOW = 400.0, 80000.0, 240.0, 0.12
# `C_SkeletonHandTossSkill`: how far from the middle of the room the portal is, as
# a share of the room, how long the unit is gone, and the least it lies there.
PORTAL_SHARE, PORTAL_WAIT, PORTAL_DOWN = 0.45, 0.2, 0.5
# The columns and rows of the layout a Claw throws in: it is met in one pack, the
# last boss's, which has one layout.
TOSS_ROOM = 20, 8


@dataclass
class Toss:
    """A unit that another one throws, from the start of the cast to the end of
    the flight (`sim.unit_skills.toss_start`)."""
    by: Agent
    unit: Agent
    location: str                   # `TossLocation`: Enemy, RandomPlace or PortalEffect
    radius: float
    damage: float                   # below 0: the thrown unit's own
    catch_at: int                   # the tick it leaves the ground
    caught: bool = False
    foe: Agent | None = None      # whom it is thrown at
    place: tuple[float, float] = (0.0, 0.0)     # where to, with RandomPlace
    # The flight, once it has left the hand: the way it goes, its speed and what
    # that loses each second, and the ticks from which it moves, touches the
    # ground and may get up. 0 is not known yet.
    flying: bool = False
    dx: float = 0.0
    dy: float = 0.0
    speed: float = 0.0
    slow: float = 0.0
    moves_at: int = 0
    lands_at: int = 0
    ends_at: int = 0


@dataclass
class Landing:
    """The blow of a thrown unit that has come down (`Battle.land`)."""
    due: int
    unit: Agent
    x: float
    y: float
    radius: float
    damage: float


# `C_SpiderSummonSkill`: how fast the egg flies, and when the clip `Spider_wave`
# raises its event after it has landed.
EGG_SPEED, EGG_WAVE = 300.0, 0.12
# How far from there the spider comes out, at most, on each axis.
EGG_SPREAD = 8.0


@dataclass
class Egg:
    """A SpiderSummoner's egg on its way (`Battle.throw_egg`)."""
    due: int
    owner: Agent
    x: float
    y: float
    skill: Action


# `C_CasualitiesEatingMutation.Trigger` builds its statuses with duration -1, for the
# rest of the fight.
MEAL_DURATION = 1e9
# The range of a blinded unit's attack (`C_BlindSkillStatus.SetupSkill`).
BLIND_RANGE = 10.0
# When the clip `random-damage` raises its event, the same in its five variants.
STRIKE_TIME = 0.04


@dataclass
class Pulse:
    """What a blink does to those around it (`sim.unit_skills.blink_pick`): it stuns
    the enemies where the unit was, or, a Mushroom's, pushes everybody away from
    where it is by then (`Battle._pulse`)."""
    due: int
    by: Agent
    x: float
    y: float
    radius: float
    duration: float
    pushes: bool


# `C_MushroomBlinkSkill.Addon`: the speed of the push and its slowing down. The sim
# takes two bodies for one on the other under the last of these.
PULSE_PUSH = 70.0, -150.0
SAME_PLACE = 1e-4
# `TeamExtensions.PushBack`, when a summoned unit lands on others: the same two,
# which push a unit about 16 away.
LANDING_PUSH = 70.0, -150.0


# When the clips `nanobomb` and `nanobomb-big` raise their event.
MINE_TIME = 0.08


@dataclass
class Mine:
    """The blast a unit with a mine on it leaves where it fell (`Battle.blow_up`)."""
    due: int
    unit: Agent
    x: float
    y: float
    radius: float
    damage: float
    by: Agent


# When the clip `fireball-blast` raises its event.
BLAST_TIME = 0.08
# When the clip `lightning-strike` does.
LIGHTNING_TIME = 0.08


@dataclass
class Fireball:
    """A Mage's ball of fire (`Battle.throw_fireball`): in the air, and from `due` on
    a blast."""
    x: float
    y: float
    target: Agent
    caster: Agent
    speed: float
    damage: float
    radius: float
    # Where its target died or left the ground, which is then where it goes.
    goal: tuple[float, float] | None = None
    due: int = 0


@dataclass
class Strike:
    """Damage on its way to a unit across the room (`Battle.strike_random`)."""
    due: int
    target: Agent
    caster: Agent
    damage: float
    # One of LightningChance (`Battle.call_lightning`), which can chain and blind.
    lightning: bool = False


@dataclass
class Punch:
    """SuperPunch (212), an active skill that has no tree. Whenever it can,
    whatever else the unit is doing, `C_SuperPunchSkill.Update` pays for it and
    multiplies the unit's `damageMult`, until the unit's next physical damage is
    created. The time counts from the payment."""
    cooldown: float
    mana_cost: float
    mult: float
    cooldown_left: float = 0.0
    loaded: bool = False
    mass_taunt = False          # `fire_on_cast` asks it of every skill


@dataclass
class Cleanse:
    """Purification (241), the other active skill without a tree
    (`Battle._purify`)."""
    cooldown: float
    mana_cost: float
    cooldown_left: float = 0.0
    mass_taunt = False


@dataclass
class Ward:
    """PassiveBlock (340): for mana, a damage of the types in `mask` does nothing at
    all (`Battle._wards_off`)."""
    cooldown: float
    mana_cost: float
    mask: int
    cooldown_left: float = 0.0
    mass_taunt = False


@dataclass
class Deferred:
    """DeferredDamage (247): what would hurt the unit is lost over the next `parts`
    beats, `period` seconds apart (`Battle._defer`). `left` of `damage` each are still
    to come, the next at tick `due`."""
    period: float
    parts: int
    damage: float = 0.0
    left: int = 0
    due: int = 0


@dataclass
class Revival:
    """Revival (246): a unit that dies with the mana for it comes back
    (`Battle._fall`, `_lie`, `_rise`). `kept` is the mana it died with. While it is
    down, one of the two ticks is set: the one its death clip ends on, and then
    the one it is back on."""
    cooldown: float
    mana_cost: float
    value: float
    percentage: bool
    cooldown_left: float = 0.0
    kept: float = 0.0
    corpse_at: int = 0
    back_at: int = 0
    mass_taunt = False


@dataclass
class Retreat:
    """MedicRetreat (258): below `below` percent of its health a unit goes to the
    nearest Medic that has the mana for a heal, until it is back at `until`
    percent, and evades damage while it does (`Battle.check_retreat`, `slips`).
    `seen` is the health and the maximum the last check went by."""
    below: float
    until: float
    chance: float
    act: Action
    on: bool = False
    seen: tuple[float, float] | None = None


@dataclass
class Meal:
    """CasualitiesEating (305), one for the whole squad: once `lost` of it has fallen
    (percent of who started with `percentage`, else units), the living eat, which takes
    the hunger off them, and each keeps a bonus of `stats` for the rest of the fight
    (`Battle.check_meal`). `feeds` is how many units the food is enough for. `due` holds
    the ticks on which the fallen are corpses, and `fed` how many ate."""
    lost: float
    percentage: bool
    stats: tuple
    feeds: float = math.inf
    original: int = 0
    due: list = field(default_factory=list)
    fed: int = 0


@dataclass(frozen=True)
class Rebound:
    """How a unit's shots bounce (`Battle._bounce`): how many times, the share of
    the damage each bounce keeps, and the seconds the ray lasts, 0 for a shot that
    flies."""
    count: int
    share: float
    ray: float = 0.0


@dataclass
class Agent:
    spec: UnitSpec
    team: int
    x: float
    y: float
    hp: float
    # None is all of it, as every unit has at the start (`Battle._init_agent`).
    mana: float | None = None
    vx: float = 0.0
    vy: float = 0.0
    target: Agent | None = None
    intent: str = "stop"
    anim_timer: float = 0.0
    # A summoned unit still appearing (`UnitTrait.Spawning`): it can be hit and
    # affected, and neither moves nor acts. `anim_timer` holds the time left.
    spawning: bool = False
    tick_again: bool = False
    dying: bool = False
    corpse: bool = False
    summoned: bool = False
    tree: Node | None = None
    actions: list[Action] = field(default_factory=list)
    guards: dict = field(default_factory=dict)
    follower: PathFollower | None = None
    # `M_Unit.isRunning`: FollowPath sets it, and StopIfRunning, a stun or a
    # knockback clears it. A unit that arrives running swings at once.
    running: bool = False
    # Moved by a charge on this tick (`make_dash`), so it takes no other step.
    charging: bool = False
    # What a node held by a standing unit costs it (`nav.NODE_COST`).
    node_cost: int = NODE_COST
    # The circle it casts in with two others (`Battle.group_circles`), and the
    # tick from which it is late for its place there.
    circle: Circle | None = None
    late_at: int = 0
    # `V_Unit.Move` without RVO: it and the others walk through each other, for
    # as long as it walks, or always (`UnitTrait.Intangible`, a Tentacle's).
    through: bool = False
    intangible: bool = False
    # A tower whose Scientists are not all at it: it stops appearing.
    held: bool = False
    # `UnitTrait.Temporary`: its side does not go on for it alone.
    temporary: bool = False
    # A Leech: a body in the way that does nothing and that nothing reaches,
    # there for the LeechSummoner to eat (`Battle.hatch`).
    inert: bool = False
    # passive class skills
    crit_chance: float = 0.0
    crit_mult: float = 1.0
    attack_speed_pct: float = 0.0
    buffs: list[Buff] = field(default_factory=list)
    link: SpiritLink | None = None
    # Of a Monk, the three it casts with, and of any unit, that a group has taken
    # it (`Battle.group_links`).
    link_group: LinkGroup | None = None
    link_busy: bool = False
    # per-unit skills
    splash: tuple[float, float] | None = None      # (percent, radius)
    # One entry per evasion source, because `C_EvasionSkill` is one controller
    # per skill and each subscribes to the damage separately: two sources are
    # two independent rolls, not the better of the two.
    evasions: list = field(default_factory=list)   # (chance, threshold, jump_back)
    # `C_StatusEvasionSkill`, one per source: (chance, the `StatusType` mask it
    # turns away). Not an evasion of attacks; see `Battle.resists`.
    status_evasions: list = field(default_factory=list)
    # What the units it summons get as they join (`summon_bonus`), as (spec field,
    # percent): the team's Summon-kind StatBonus rows and the Shooters' aura.
    summon_bonus: list = field(default_factory=list)
    # Its Summon-kind SwapAttack rows, as (summoned class, the row's
    # parameters): how such a unit attacks (`mutations.swap_summon`).
    summon_swaps: tuple = ()
    # The evasions its side's DodgeAura gives a summoned unit.
    summon_evasions: tuple = ()
    # ImprovedSciCast: the Damage bonus of its side's SciTowers, and of this unit if it
    # is one, goes on magic (`sim.unit_skills.make_sci_cast`).
    sci_magic: bool = False
    # Its FearTentacle rows, as (summoned class, seconds), and the seconds this unit
    # frightens an enemy for as it is summoned (`Battle.frighten`).
    summon_fears: tuple = ()
    # The skills its side's mutations give a summoned unit, as (class, skill, params).
    summon_skills: tuple = ()
    fears: tuple = ()
    # MineSweeper: what goes off where this unit falls (`Battle.blow_up`), as
    # (radius, damage, the unit whose damage it is).
    mine: tuple | None = None
    # Same reasoning for vampirism: one `C_VampirismSkill` per source, each
    # with its own damage addon, so two sources heal twice.
    vampirisms: list = field(default_factory=list)  # (value, percentage, damage mask)
    fury_per_stack: float = 0.0
    fury_stacks: int = 0
    # Regeneration, as (stat, period, value), and the tick it next gives some.
    regen: tuple[str, float, float] | None = None
    regen_due: int = 0
    on_death: list = field(default_factory=list)   # (cs_class, params)
    death_handled: bool = False
    # control effects: name -> seconds remaining
    statuses: dict = field(default_factory=dict)
    # Where a frightened unit runs to (`Battle.flee`).
    fear: Fear | None = None
    # The units that taunted this one and the seconds left for each, as pairs
    # (`Battle.taunt`): its default attack goes for nobody else.
    taunts: list = field(default_factory=list)
    # The Tanks that cast together share a number (`Battle.group_tanks`).
    tank_group: int = 0
    # What the Tanks' mutations add to a taunt (`Battle.taunt`), and the mana
    # each of this unit's attacks costs it while one of them runs, as
    # [source, amount, seconds left].
    on_taunt: list = field(default_factory=list)
    attack_tolls: list = field(default_factory=list)
    knockback: tuple | None = None      # (direction x, y, speed, acceleration)
    # KnockbackDamageAddon, one per source: (chance, radius, speed, accel, mask)
    knockbacks: list = field(default_factory=list)
    # ExplodeAddon, one per source: (damage, radius, chance, mask)
    explodes: list = field(default_factory=list)
    reflect_pct: float = 0.0
    projectile_splash: tuple[float, float] | None = None   # (percent, radius)
    # agent-level mutation passives. Each list holds (Name, params) pairs and
    # is dispatched by `sim.mutations`; the hook each one hangs off is the
    # game's own -- C_PassiveSkill.OnDamageCreated, C_DamageReactionSkill's
    # subscription to C_Unit.OnDamage, C_OnSkillCastedSkill.OnSkillCasted and
    # C_BaseOnDeathSkill.OnDeath.
    on_attack: list = field(default_factory=list)     # this agent dealt damage
    on_damaged: list = field(default_factory=list)    # an enemy damaged this agent
    on_cast: list = field(default_factory=list)       # this agent cast a skill
    on_death_passives: list = field(default_factory=list)
    standing: list = field(default_factory=list)      # recomputed every tick
    standing_buff: Buff | None = None                 # what `standing` resolved to
    # ModifyDamage: (damage-type mask, amount, percentage) added to outgoing damage
    damage_bonus: list = field(default_factory=list)
    # ResurrectionChance: (chance%, health value, percentage)
    resurrect: tuple[float, float, bool] | None = None
    resurrected: bool = False
    # Holds a Revenge bonus already, which does not stack.
    revenged: bool = False
    # Sustain's `slowMult` ("can't be knocked down"), 1 without it.
    # `C_SustainSkill.OnBeforeKnockback` multiplies a decelerating knockback's
    # (negative) acceleration by it, so the push stops that many times sooner;
    # a `Dodge` knockback (an evasion's jump back) it leaves alone.
    sustain: float = 1.0
    # CSLinkStatBonus: params applied to the class skill's targets on cast
    cs_link_bonus: list = field(default_factory=list)
    # CSLinkDamage, as (damage, radius): what the same cast does around its targets
    cs_link_damage: list = field(default_factory=list)
    # SeparateSpiritLinker, on its class (the Tank): the part of what a link shares
    # that goes to the units with this.
    takes_for_link: float | None = None
    # The Medic's: CSHealMana, as (value, percentage), CSHealPurify and Overheal.
    heal_mana: list = field(default_factory=list)
    heal_purges: bool = False
    overheals: bool = False
    # What a plague with Overheal has taken from its maximum health (`Battle.wither`).
    max_loss: float = 0.0
    # The fight's escalation (`C_Fight`, see `Battle.escalate`): the BattleFury
    # damage multiplier and the tick each over-time status fires next, 0 while
    # the unit does not hold it.
    fury_mult: float = 1.0
    punch: Punch | None = None
    revival: Revival | None = None
    retreat: Retreat | None = None
    ward: Ward | None = None
    deferred: Deferred | None = None
    # The squad's CasualitiesEating, the same for all of it, and what hunger does to
    # this unit, as (spec field, factor).
    meal: Meal | None = None
    hunger: tuple = ()
    # The skills without a tree, three of those among them, in the order they came:
    # `C_Unit.Update` goes through the unit's actions first to last.
    treeless: list = field(default_factory=list)
    # RubberProjectile for the shots of its attack, ChainLightning for the
    # lightning of the Mage's class skill.
    rebounds: Rebound | None = None
    chain: Rebound | None = None
    # BlindingLightning: the seconds that lightning blinds for (`Battle.blind`).
    blinds: float = 0.0
    # LightningChance: the chance and the damage of the lightning that comes with its
    # own blows (`Battle.call_lightning`).
    storm: tuple[float, float] | None = None
    fury_due: int = 0
    dying_due: int = 0
    # TankWithBlock's "Block" status (`C_BlockStatus`): hits left to void,
    # and the damage types it voids.
    block_left: int = 0
    block_mask: int = 0
    # How many damages that status and a PassiveBlock have made nothing of.
    voided: int = 0
    # Shield's status (`C_ShieldStatus`): the damage it still takes in the unit's
    # place, None without one. A hit of just what is left leaves it on, with 0.
    shield: float | None = None
    # The one an Overheal leaves (`C_OverhealStatus`), beside the other. The one that
    # was there first takes the damage first.
    overheal: float | None = None
    overheal_first: bool = False
    # AoeBurn, one per source: (total damage, radius, mana per burst, duration,
    # ticks)
    aoe_burns: list = field(default_factory=list)
    # PassiveBurn, one per source: (damage mask, total damage, duration, ticks)
    passive_burns: list = field(default_factory=list)
    # Burns running on this unit (`Battle.burn`).
    dots: list = field(default_factory=list)
    # Novicator (`C_AbsorbingSummonCSGroup`): a unit merged into a MegaNovice
    # is out of the fight (the game makes it Unrendered) until the MegaNovice
    # splits back; the MegaNovice holds the units it absorbed.
    absorbed: bool = False
    absorbing: list = field(default_factory=list)
    # In a Plant's mouth (`Battle.swallow`), and for the Plant the unit in it.
    swallowed: bool = False
    prey: Agent | None = None
    # In the air (`sim.unit_skills.make_swoop`), and Invulnerable until it is down.
    aloft: bool = False
    # An Impostor nobody has seen through yet (`Battle.reveal`): Invulnerable and Silent.
    disguised: bool = False
    # The throw it is making, and the throw it is the unit of, during which it is
    # Disabled.
    toss: Toss | None = None
    thrown: Toss | None = None
    # A MegaNovice that split back at the end of the fight: gone, not dead.
    unsummoned: bool = False

    @property
    def living(self) -> bool:
        """It counts for its side, and its statuses go on."""
        return self.hp > 0.0 and not self.corpse and not self.absorbed

    @property
    def counts(self) -> bool:
        """It keeps its side in the fight (`C_Team.CheckDeath`)."""
        return self.living and not self.temporary

    @property
    def reviving(self) -> bool:
        """Dead, and its side holds a place for it (`M_Team.reservedUnits`)."""
        return self.revival is not None and bool(self.revival.corpse_at or self.revival.back_at)

    @property
    def stands(self) -> bool:
        """Living and in the room: a swallowed unit is Hidden and Disabled."""
        return self.living and not self.swallowed

    @property
    def present(self) -> bool:
        """There to act, and within reach of what asks for no more than that."""
        return self.stands and not self.inert

    @property
    def alive(self) -> bool:
        """There to be gone for: a unit in the air is not, nor one in disguise."""
        return self.present and not self.aloft and not self.disguised

    @property
    def invulnerable(self) -> bool:
        """`UnitTrait.Invulnerable`: no damage is taken from it."""
        return self.aloft or self.disguised

    @property
    def flung(self) -> bool:
        """Out of a thrower's hands and not up again: it is in nobody's way."""
        return self.thrown is not None and self.thrown.flying

    def has(self, status: str) -> bool:
        return self.statuses.get(status, 0.0) > 0.0

    @property
    def reach(self) -> float:
        """The unit's range now (`M_Unit.range`): its attack's, and that of a skill
        without one of its own."""
        return self.blind_reach if self.has("blind") else self.spec.range_world

    @property
    def blind_reach(self) -> float:
        return BLIND_RANGE * self.spec.mult("range_world")

    @property
    def attack_kind(self) -> int:
        """What its attack does now. A blinded unit strikes a plain blow."""
        return HIT if self.has("blind") else self.spec.attack_kind

    @property
    def cant_cast(self) -> bool:
        """The traits `CantCast` (0x84c300) that the sim has: Silent, Fearful and
        Taunted. `C_Action.IsEnoughMana` asks for none of them. A disguise is Silent
        too. A unit that is being thrown is Disabled, and does nothing at all."""
        return (self.has("silence") or self.has("panic") or bool(self.taunts)
                or self.disguised or self.thrown is not None)

    @property
    def attack_toll(self) -> float:
        """Mana an attack costs this unit now (`M_ManaAttackStatus`)."""
        return sum(amount for _, amount, _ in self.attack_tolls)

    @property
    def free_mana(self) -> float:
        """Mana less what a running cast holds (`Action.reserved`)."""
        return self.mana - sum(a.reserved for a in self.actions)

    def can_pay(self, cost: float) -> bool:
        return self.free_mana >= cost - MANA_TIE

    def apply_status(self, status: str, seconds: float) -> None:
        if seconds <= 0.0:
            return
        self.statuses[status] = max(self.statuses.get(status, 0.0), seconds)

    @property
    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)

    def buff_fold(self, stat: str) -> tuple[float, float]:
        """What a stat's running buffs come to: the product of the percentages
        (`CS_Units.RecalculateStatMult`) and the sum of the flat ones."""
        mult, flat = 1.0, 0.0
        for b in self.buffs:
            for name, amount, percentage in b.stats:
                if name != stat:
                    continue
                if percentage:
                    mult *= 1.0 + amount / 100.0
                else:
                    flat += amount
        return mult, flat

    def _buffed(self, stat: str, flat: float = 0.0) -> float:
        """(base + flat) * mult, as the game totals a stat. The spec's value
        holds the fight's permanent bonuses, folded the same way, so a flat
        bonus that comes now is scaled by their percentages too."""
        mult, more = self.buff_fold(stat)
        base, flat = getattr(self.spec, stat), flat + more
        if flat:
            base += flat * self.spec.mult(stat)
        return base * mult

    def gain_buff(self, buff: Buff) -> None:
        """A status lands: health keeps its share (`follow_max`)."""
        old = self.max_hp
        self.buffs.append(buff)
        self.follow_max(old)
        self._recalculated(buff)

    def drop_buffs(self, ends) -> None:
        """The statuses `ends` picks leave, the same way."""
        gone = [b for b in self.buffs if ends(b)]
        if not gone:
            return
        old = self.max_hp
        self.buffs = [b for b in self.buffs if not ends(b)]
        self.follow_max(old)
        for b in gone:
            self._recalculated(b)

    def _recalculated(self, buff: Buff) -> None:
        """`RecalculateStatMult` writes `damageMult` anew from the statuses,
        and BattleFury multiplies that number in place
        (`C_DamageBonusOverTimeStatus.Tick`), so a percentage on Damage that
        lands or leaves takes the escalation's gain so far with it."""
        if any(name == "damage" and percentage for name, _, percentage in buff.stats):
            self.fury_mult = 1.0

    def eat(self) -> None:
        """`C_Food.OnHungerLevelChanged` at level 0: the hunger's statuses leave the
        unit. One on Damage takes BattleFury's gain with it (`_recalculated`), and one
        on attack speed changes how long the wait under way is (`attack_wait`)."""
        for name, by in self.hunger:
            self.spec = self.spec.scaled(name, 1.0 / by)
            if name == "damage":
                self.fury_mult = 1.0
            elif name == "attack_speed":
                for act in self.actions:
                    if act.name == "attack":
                        act.cooldown *= by
                        act.cooldown_left = attack_wait(act)
        self.hunger = ()

    @property
    def armor(self) -> float:
        """Below 0 it adds to physical damage: the game has no floor on it."""
        return self._buffed("armor")

    @property
    def damage(self) -> float:
        """FurySwipe's gains are in `bonusDamage`, with the flat bonuses."""
        return max(0.0, self._buffed("damage", self.fury_stacks * self.fury_per_stack))

    @property
    def resistance(self) -> float:
        """Each percentage takes its share of what is left, up to 1, with no
        floor (`CS_Units.RecalculateResistance`). A flat one does nothing."""
        res = self.spec.resistance
        for b in self.buffs:
            for name, amount, percentage in b.stats:
                if name == "resistance" and percentage:
                    res = min(1.0, res + (1.0 - res) * amount / 100.0)
        return res

    @property
    def max_hp(self) -> float:
        return max(1.0, self._buffed("health") - self.max_loss)

    def follow_max(self, old_max: float) -> None:
        """Keep the share of health across a change of maximum health.

        `CS_Units.AddStat` and `RemoveStat` (a flat Health bonus) and
        `CS_Units.RecalculateStatMult` (a percentage one, after `AddStatMult`
        or `RemoveStatMult`) read `health / totalMaxHealth` before the change
        and write `health = totalMaxHealth * share` after it. So a unit at
        half health given +200% health is still at half, of three times the
        maximum, and a unit at full health stays at full when the bonus ends.
        `Agent::follow_max` in the core is the same."""
        new_max = self.max_hp
        if self.hp > 0.0 and old_max > 0.0 and new_max != old_max:
            self.hp = new_max * (self.hp / old_max)

    @property
    def attack_speed_bonus_pct(self) -> float:
        """The class aura and the buffs, multiplied, as one percentage. A flat
        bonus on attack speed does nothing (`CS_Units.AddStat`)."""
        mult, _ = self.buff_fold("attack_speed")
        return (max(0.0, (1.0 + self.attack_speed_pct / 100.0) * mult) - 1.0) * 100.0

    @property
    def speed(self) -> float:
        return max(0.0, self._buffed("speed"))


@dataclass
class Projectile:
    x: float
    y: float
    target: Agent
    damage: float
    speed: float
    team: int
    crit: bool = False
    splash: tuple[float, float] | None = None
    # One that slows down: the speed it ends at, how long that takes, and how
    # long it has flown (`speed_now`).
    end_speed: float = 0.0
    ease: float = 0.0
    age: float = 0.0
    # The damage's source unit. `M_Damage` carries it whatever delivered the
    # hit, so a ranged attacker still owns vampirism, fury and the on-attack
    # passives; without this a Shooter's mutations would silently do nothing.
    attacker: Agent | None = None
    dtype: int = DT_PHYSICAL
    # The bounces left (`Battle._bounce`), the share of the damage each keeps, and
    # the units already hit, for a shot that hits each one once.
    bounces: int = 0
    share: float = 0.0
    struck: list | None = None
    # A ray does not fly: it hits once its `age` is this many seconds.
    ray: float = 0.0

    @property
    def speed_now(self) -> float:
        """DOTween's InSine from `speed` to `end_speed` over `ease` seconds."""
        if self.ease <= 0.0:
            return self.speed
        t = min(self.age / self.ease, 1.0)
        return self.end_speed + (self.speed - self.end_speed) * math.cos(t * math.pi / 2)


@dataclass
class Dot:
    """A burn on a unit (`Battle.burn`): `damage` every `period` ticks, the
    next at tick `due`, the last no later than tick `end`."""
    key: int
    team: int
    owner: Agent | None
    damage: float
    period: int
    due: int
    end: int
    # A leech's bite: the Leeches that hatch as it ends, the unit that shot them
    # and its skill.
    eggs: int = 0
    mother: Agent | None = None
    skill: Action | None = None


# The key of a leech's bite: a unit has one, whoever shot at it.
LEECH_KEY = -2


@dataclass
class LeechShot:
    """A leech on its way to `target` (`Battle.shoot_leeches`)."""
    due: int
    target: Agent
    owner: Agent
    skill: Action


@dataclass
class Barrage:
    """Bombs that fall round a fixed point, one every `delay` seconds
    (`Battle.add_barrage`)."""
    owner: Agent
    team: int
    x: float
    y: float
    spread: float
    radius: float
    damage: float
    magical: bool
    count: float
    delay: float
    land: float             # seconds from a bomb's drop to its blast
    shared: bool            # the Shooters', which another of them goes on with
    start: int              # the tick it began, or was taken over
    base: float = 0.0       # and the seconds it had been going by then
    done: int = 0
    until: int = 0          # the tick its dead owner is a corpse


@dataclass
class Bomb:
    """One of them on its way down (`Battle._bomb_lands`)."""
    due: int
    owner: Agent
    team: int
    x: float
    y: float
    radius: float
    damage: float
    magical: bool


# A sum of ticks that comes to a whole number of delays can miss it in the last digit.
BOMB_TIE = 1e-4


@dataclass
class BattleResult:
    winner: int | None
    ticks: int
    seconds: float
    survivors: dict[int, int]
    total_damage: dict[int, float]
    healing: dict[int, float]
    casts: dict[str, int]
    # How many units ate in the fight (`Meal.fed`): the food they cost is the run's.
    fed: int = 0


def escalation_ticks(tick_hz: float, final_boss: bool = False) -> tuple[int, int, int, int]:
    """The escalation schedule in ticks: (BattleFury from, DyingDot from,
    BattleFury period, DyingDot period). Counting ticks keeps both engines on
    the same tick where a running float would drift by one."""
    middle = MIDDLE_FIGHT_TIME_FINAL_BOSS if final_boss else MIDDLE_FIGHT_TIME
    long_ = LONG_FIGHT_TIME_FINAL_BOSS if final_boss else LONG_FIGHT_TIME
    return (round((middle - FIGHT_DELAY) * tick_hz), round((long_ - FIGHT_DELAY) * tick_hz),
            round(FURY_TICK * tick_hz), round(DYING_TICK * tick_hz))


def start_spawn(new: Agent, seconds: float, dt: float) -> None:
    """The Spawning trait and the time it lasts. The clip starts with the
    summon and the unit's tree first runs a tick later."""
    new.spawning = seconds > 0.0
    new.anim_timer = run_down(seconds, dt) if new.spawning else 0.0


def attack_wait(act: Action) -> float:
    """What is left of the wait after `act.since` seconds of it, as seconds at an
    attack rate of 1, which `Battle.cool_attack` takes off by the rate."""
    left = act.cooldown - act.since * act.rate if act.cooldown < math.inf else math.inf
    return left if left > TIMER_END else 0.0


def attack_ready(ag: Agent, act: Action) -> None:
    """`IC_Action.BeforeFight` of the attack: its whole wait is over, at the attack
    speed the unit has."""
    act.rate = 1.0 + ag.attack_speed_bonus_pct / 100.0
    act.since = act.cooldown / act.rate if act.rate > 0.0 else 1e9
    act.cooldown_left = 0.0


def summon_bonus(caster: Agent, spec):
    """What a summoned unit gets from its team's Summon-kind StatBonus rows
    (the grid's Fhtagn, Mglw'nafh and Wgah'nagl) and from the Shooters' aura
    (`apply_class_skills`). Every summon skill and
    summon class-skill group creates its unit with `SummonKind` 4, Summon
    (`C_SummonSkill.get_SummonKind`; Animate and BlackSwan override it), and
    `C_StatBonusMutation.OnTeamInserted` gives the unit the status as it
    joins the team. Percentages of health, damage and attack speed, each
    multiplying in turn, as `RecalculateStatMult` does."""
    for name, pct in caster.summon_bonus:
        spec = spec.scaled(name, 1.0 + pct / 100.0)
    return spec


def summoned_agent(tables: dict | None, caster: Agent, cls: str, level: int,
                   temporary: bool = False) -> Agent | None:
    """A unit that `caster` summons, where the caster stands and not yet in a
    fight. None for a class the tables do not have."""
    if tables is None:
        return None
    from .data import units_by_class
    ubc = units_by_class(tables)
    if cls not in ubc:
        return None
    spec = build_unit(ubc, cls, level, name=f"{cls}(summon)", **body_of(tables, cls))
    if caster.summon_swaps:
        from .mutations import swap_summon
        spec = swap_summon(spec, caster)
    spec = summon_bonus(caster, spec)
    new = Agent(spec=spec, team=caster.team, x=caster.x, y=caster.y, hp=spec.health,
                summoned=True, temporary=temporary)
    new.summon_bonus = list(caster.summon_bonus)
    new.summon_swaps, new.summon_fears = caster.summon_swaps, caster.summon_fears
    new.summon_evasions = caster.summon_evasions
    new.evasions = list(caster.summon_evasions)
    new.sci_magic = caster.sci_magic
    new.fears = tuple(seconds for of, seconds in caster.summon_fears if of == cls)
    new.summon_skills = caster.summon_skills
    new.actions = build_actions(spec, None) + granted_actions(new)
    return new


def granted_actions(ag: Agent) -> list:
    """The skills that a summoned unit has from a mutation, as actions."""
    from .unit_skills import UNIT_SKILL, active_action
    return [active_action(skill, p, ag.spec, priority=UNIT_SKILL)
            for cls, skill, p in ag.summon_skills if cls == ag.spec.cls]


def pushed_from(ag: Agent, x: float, y: float, speed: float, accel: float) -> tuple:
    """`Agent.knockback` for a push directly away from a point."""
    dx, dy = ag.x - x, ag.y - y
    d = math.hypot(dx, dy) or 1.0
    return dx / d, dy / d, speed, accel


class Battle:
    def __init__(self, grid: Grid, agents: list[Agent],
                 assumptions: Assumptions = DEFAULT, seed: int = 0,
                 tables: dict | None = None, build_trees: bool = True,
                 final_boss: bool = False):
        self.grid = grid
        self.agents = agents
        self.a = assumptions
        self.dt = 1.0 / assumptions.tick_hz
        (self.fury_from, self.dying_from,
         self.fury_period, self.dying_period) = escalation_ticks(assumptions.tick_hz, final_boss)
        self.fury_on = self.dying_on = False
        self.rng = random.Random(seed)
        self.tables = tables
        self.projectiles: list[Projectile] = []
        self.barrages: list[Barrage] = []
        self.bombs: list[Bomb] = []
        self.leeches: list[LeechShot] = []
        self.landings: list[Landing] = []
        self.eggs: list[Egg] = []
        self.strikes: list[Strike] = []
        self.pulses: list[Pulse] = []
        self.mines: list[Mine] = []
        self.fireballs: list[Fireball] = []
        self.damage_done: dict[int, float] = {0: 0.0, 1: 0.0}
        self.healing_done: dict[int, float] = {0: 0.0, 1: 0.0}
        self.casts: dict[str, int] = {}
        self.tick_count = 0
        self.in_fight = True
        self.crowd = Crowd()
        self.stuck_ticks = self.in_ticks(STUCK_AFTER)
        self.tank_groups = 0
        self.link_groups: list[LinkGroup] = []
        self.no_link_yet = [True, True]
        self.circles: list[Circle] = []
        self.build_trees = build_trees
        for ag in agents:
            self._init_agent(ag)
        self.meal = next((ag.meal for ag in agents if ag.meal is not None), None)
        if self.meal is not None:
            self.meal.original = len(self.eaters())
            self.meal.due, self.meal.fed = [], 0

    def _init_agent(self, ag: Agent) -> None:
        ag.follower = PathFollower(ROOM, PICK_NEXT * ag.spec.size)
        if not ag.actions:
            ag.actions = build_actions(ag.spec, None)
        if self.tables is not None and ag.spec.skills:
            from .unit_skills import apply_unit_skills
            ag.actions = ag.actions + apply_unit_skills(ag, self.tables)
        if ag.mana is None:
            ag.mana = ag.spec.mana
        if ag.team == ENEMY:
            self._not_ready(ag)
        for act in ag.actions:
            if act.name == "attack":
                attack_ready(ag, act)
        if ag.regen is not None:
            ag.regen_due = self.regen_from(ag.regen[1])
        # Building a behaviour tree per agent is pure waste when the fight is
        # about to be handed to the Rust core.
        if self.build_trees:
            ag.tree = build_unit_tree(ag.actions)

    @staticmethod
    def _not_ready(ag: Agent) -> None:
        """`C_Action.BeforeFight`, which runs on every unit as the fight starts and
        on one that joins later. An action starts ready where
        `ResetCooldownBeforeFight` holds, else its whole cooldown is still to come.
        It holds for the player's team and for the default attack. For the enemy it
        is `Options.resetEnemyCooldownsBeforeFight`, which is off, outside King of
        the Hill and the Arcade's boss rooms."""
        for act in ag.actions:
            if act.name != "attack":
                act.cooldown_left = act.cooldown
        for skill in ag.treeless:
            skill.cooldown_left = skill.cooldown

    def regen_from(self, period: float) -> int:
        """The tick Regeneration next gives something to a unit that is there from
        now on: `_Periodical` counts whole periods of the fight's clock, whenever
        the unit came."""
        every, ahead = self.in_ticks(period), round(FIGHT_DELAY / self.dt)
        return ((self.tick_count + ahead) // every + 1) * every - ahead

    # -- targeting ---------------------------------------------------------
    def foes_of(self, ag: Agent, act: Action | None) -> list[Agent]:
        """The units an action may go for: the enemies, and for the Medic's heal
        its hurt allies, for a retreat the Medics that can heal. With Overheal and
        nobody hurt it may go for any ally (`C_HealCSkill.ReadyToAct`). For the default
        attack of a taunted unit they are the ones that taunted it
        (`M_Action.priorityTargets`)."""
        if act is not None and act.retreats:
            return [o for o in self.agents if o.team == ag.team and self.can_heal(o)]
        if act is not None and act.heals:
            allies = [o for o in self.agents if o.team == ag.team and o is not ag and o.present]
            hurt = [o for o in allies if self.is_hurt(o)]
            return allies if ag.overheals and not hurt else hurt
        if act is None or act.name == "attack":
            taunters = [o for o, _ in ag.taunts if o.alive]
            if taunters:
                return taunters
        # `C_DevourSkill.IsInvalidTarget`: a Big unit is too much for a Plant.
        small = act is not None and act.name == "Devour"
        return [o for o in self.agents if o.team != ag.team and o.alive
                and not (small and o.spec.big)]

    @staticmethod
    def is_hurt(ag: Agent) -> bool:
        """Below its maximum health, by more than rounding explains: the two
        engines keep it in floats of different sizes."""
        return ag.hp < ag.max_hp * HURT_BELOW

    @staticmethod
    def can_heal(ag: Agent) -> bool:
        """`C_MedicRetreatSkill.CanBeTargeted`: a Medic in the room, with the mana
        for a heal beside what a cast under way holds."""
        return ag.stands and any(x.medic and ag.can_pay(x.mana_cost) for x in ag.actions)

    def check_retreat(self, ag: Agent) -> None:
        """`C_MedicRetreatMutation.CheckThreshold`, which the game runs at every
        change of the unit's health or its maximum. Here it runs before anything
        asks whether the unit retreats, if one of them has changed since. A unit
        at 0 health retreats too, and one that comes back goes on with it."""
        r = ag.retreat
        now = (ag.hp, ag.max_hp)
        if now == r.seen:
            return
        r.seen = now
        share = ag.hp * 100.0 / ag.max_hp
        low = share < r.below
        if low != r.on and not (r.on and share < r.until and self.may_retreat(ag)):
            r.on = low

    def may_retreat(self, ag: Agent) -> bool:
        """`C_MedicRetreatSkill.ReadyToAct`: the unit keeps its Medic while that one
        can heal, else takes the nearest that can. Without one the retreat is over."""
        r = ag.retreat
        if not r.on:
            return False
        if r.act.aim is None or not self.can_heal(r.act.aim):
            r.act.aim = self.pick_target(ag, r.act)
            r.on = r.act.aim is not None
        return r.on

    def slips(self, ag: Agent) -> bool:
        """`C_MedicRetreatMutation.TryToEvadeDamage`: a unit that retreats has a
        chance to evade any damage, splash and burns included, while a Medic of its
        side lives, whatever that one's mana."""
        if ag.retreat is None:
            return False
        self.check_retreat(ag)
        return (ag.retreat.on
                and any(o.team == ag.team and o.living and any(x.medic for x in o.actions)
                        for o in self.agents)
                and self.rng.random() * 100.0 < ag.retreat.chance)

    def reach_of(self, ag: Agent, act: Action | None) -> float:
        if act is None or act.name == "attack" or act.unit_range:
            return ag.reach
        return act.range_world

    def pick_target(self, ag: Agent, act: Action | None = None) -> Agent | None:
        """The nearest, or for a SpiderSummoner's egg the farthest
        (`C_Action.TargetsSortDirection`)."""
        best, best_d = None, float("inf")
        way = -1.0 if act is not None and act.name == "SpiderSummon" else 1.0
        for other in self.foes_of(ag, act):
            d = way * ((other.x - ag.x) ** 2 + (other.y - ag.y) ** 2)
            if d < best_d:
                best, best_d = other, d
        return best

    def target_of(self, ag: Agent, act: Action | None) -> Agent | None:
        return ag.target if act is None or act.name == "attack" else act.aim

    def in_range(self, ag: Agent, act: Action | None, tgt: Agent) -> bool:
        """`C_Action.InRange`: the range is between the two bodies."""
        return near(ag, tgt, self.reach_of(ag, act) + ag.spec.body + tgt.spec.body)

    def acquire(self, ag: Agent, act: Action | None) -> bool:
        """`C_Action.ReadyToAct`: the action keeps its target while that one
        lives and is in range, and for a heal is still one of its allies to heal; otherwise the
        nearest it may go for (`FindValidTarget`) becomes its target if it is in
        range."""
        t = self.target_of(ag, act)
        if (t is not None and (t.present if act.heals else t.alive) and self.in_range(ag, act, t)
                and (act is None or not act.heals or any(o is t for o in self.foes_of(ag, act)))):
            return True
        t = self.pick_target(ag, act)
        if t is None or not self.in_range(ag, act, t):
            return False
        if act is None or act.name == "attack":
            ag.target = t
        else:
            act.aim = t
        return True

    def search(self, ag: Agent, act: Action) -> bool:
        """`FollowPath` with `SearchUnitTargets` and `PathFound`: as a unit
        starts to walk, and every 0.4 to 0.6 s while it walks, it asks for a
        path to every enemy and goes for the one with the cheapest. In between
        it keeps to that path, even if the enemy has moved or died.

        Units that stand make the nodes around them dearer, and a path ends
        where they begin (`trim`). If the attack would not reach its target from
        there, the other enemies are tried, nearest first. When no path will do,
        a unit that was walking goes on as before, its node cost goes up and it
        asks again at once. True while the unit walks.

        A Medic walks to its hurt allies in the same way, a unit that retreats to a
        Medic (`walk_to_medic`), and a LeechSummoner to a Leech in a way of its own
        (`walk_to_leech`). Each action has its
        own time for the next search, and FollowPath clears it as it stops
        (`OnStop`), so a unit that turns from one to the other searches at once."""
        following = act.followed_at == self.tick_count - 1
        act.followed_at = self.tick_count
        if following and self.tick_count < act.search_at:
            # A heal that found no way gives the attack below it its turn.
            return ag.running and not (act.medic and act.lost_at == self.tick_count - 1)
        if act.name == "CollectLeeches":
            return self.walk_to_leech(ag, act)
        if act.retreats:
            return self.walk_to_medic(ag, act)
        if act.medic and not self.foes_of(ag, act):
            act.followed_at = -2        # nobody to heal: no search, and the leaf fails
            return False
        found = self.find_path(ag, act)
        if found is None:
            self.raise_node_cost(ag)
            act.lost_at = self.tick_count
            act.search_at = self.tick_count + SEARCH_AGAIN
            return ag.running
        target, path = found
        if act.medic or act.continuous:
            act.aim = target
        else:
            ag.target = target
        ag.through = False
        ag.follower.set_path(path, ag.x, ag.y)
        act.search_at = self.tick_count + self.in_ticks(
            SEARCH_EVERY + SEARCH_SPREAD * self.rng.random())
        return True

    def advance(self, ag: Agent, act: Action) -> None:
        """`BT.DefaultAttack.Move`, for as long as a Juggernaut's cast lasts: the unit
        walks as one that attacks does, and stands once its target's middle is within
        the range."""
        if self.search(ag, act):
            ag.intent, ag.running = "follow", True
        aim = act.aim
        if (ag.running and aim is not None
                and (aim.x - ag.x) ** 2 + (aim.y - ag.y) ** 2 < act.range_world ** 2):
            ag.intent = "stop"
            self.stop_walking(ag)

    def strike_on(self, ag: Agent, act: Action) -> None:
        """`C_ContinuousAttackSkill.Update`: a blow every `tickDelay` seconds while the
        cast is on, at its target wherever that is. The last comes with the end of the
        cast, from its tree."""
        if ag.hp > 0.0 and act.strikes_at <= self.tick_count < act.over_at:
            act.strikes_at += self.in_ticks(float(act.params["tickDelay"]))
            act.effect(act, ag, self)

    def find_path(self, ag: Agent, act: Action) -> tuple[Agent, list[tuple[int, int]]] | None:
        """The unit to walk to and the path there, or None (`PathFound`). The path
        of a retreat is empty when the Medic is in range already."""
        edge = inset_of(ag.spec.size)
        here = ROOM.to_cell(ag.x, ag.y, edge)
        foes = sorted(self.foes_of(ag, act),
                      key=lambda o: (o.x - ag.x) ** 2 + (o.y - ag.y) ** 2)
        if not foes:
            return None
        goals = [ROOM.to_cell(o.x, o.y, edge) for o in foes]
        paths = Paths(self.crowd, id(ag), here, edge, ag.node_cost)

        # Where nobody stands in the way the path is that of an open grid.
        bounds = [path_cost(here, g) + ag.node_cost * self.crowd.least(id(o), here, g)
                  for o, g in zip(foes, goals)]
        first = bounds.index(min(bounds))
        path = open_path(here, goals[first])
        if paths.cost_of(path) > bounds[first]:
            least = paths.reach(goals)
            first = next(i for i, g in enumerate(goals) if paths.cost.get(g) == least)
            path = None
        for i in [first] + [i for i in range(len(foes)) if i != first]:
            if act.retreats and self.in_range(ag, act, foes[i]):
                return foes[i], []
            path = trim(self.crowd, id(ag), path or paths.to(goals[i]))
            if len(path) > 1 and self.reaches(ag, act, path[-1], foes[i]):
                return foes[i], path
            path = None
        return None

    def reaches(self, ag: Agent, act: Action, cell: tuple[int, int], foe: Agent) -> bool:
        """Whether the action would reach `foe` from the middle of a node."""
        x, y = ROOM.to_world(*cell)
        return (math.hypot(foe.x - x, foe.y - y)
                <= self.reach_of(ag, act) + ag.spec.body + foe.spec.body)

    def walk_to_place(self, ag: Agent, act: Action) -> None:
        """`FollowPath` to a place on the floor (`C_UnitDungeon.Search`): the
        cheapest path, all the way, asked for as often as one to an enemy. The
        unit goes round nobody on the last 12, or once it is late."""
        following = act.followed_at == self.tick_count - 1
        act.followed_at = self.tick_count
        if following and self.tick_count < act.search_at:
            return
        x, y = self.place_of(ag)
        act.search_at = self.path_to(ag, x, y)
        ag.through = (self.tick_count >= ag.late_at
                      or (ag.x - x) ** 2 + (ag.y - y) ** 2 <= PLACE_THROUGH ** 2)

    def path_to(self, ag: Agent, x: float, y: float) -> int:
        """`C_UnitDungeon.Search`. Returns the tick of the next one."""
        edge = inset_of(ag.spec.size)
        here, goal = ROOM.to_cell(ag.x, ag.y, edge), ROOM.to_cell(x, y, edge)
        paths = Paths(self.crowd, id(ag), here, edge, ag.node_cost)
        path = open_path(here, goal)
        if paths.cost_of(path) > path_cost(here, goal):
            path = paths.to(goal)
        ag.follower.set_path(path, ag.x, ag.y, end=(x, y))
        return self.tick_count + self.in_ticks(
            SEARCH_EVERY + SEARCH_SPREAD * self.rng.random())

    def flee(self, ag: Agent) -> None:
        """NC-Fear, for a unit under a fear: it runs from the nearest enemy, looks
        again every half second, and cowers where it is (Catatonic) for the rest
        of the fear once it gets to where it was going. The tree sits below the
        stun and the push, which stop it; it looks again at once after them."""
        fear = ag.fear
        held = not ag.stands or ag.has("stun") or ag.knockback is not None
        if held or fear is None or fear.cowers:
            self.stop_walking(ag)
        if held:
            if fear is not None and not fear.cowers:
                ag.fear = None
            return
        if fear is None:
            fear = ag.fear = Fear()
        if fear.cowers:
            return
        if self.tick_count >= fear.look_at:
            found = self.refuge(ag)
            if found is None:
                self.stop_walking(ag)
                return
            place, fear.cowers = found
            if fear.cowers:
                self.stop_walking(ag)
                return
            fear.look_at = self.tick_count + self.in_ticks(FEAR_LOOK)
            if place != fear.place:
                fear.place, fear.search_at = place, self.tick_count
        x, y = fear.place
        if (ag.x - x) ** 2 + (ag.y - y) ** 2 <= PLACE_REACHED ** 2:
            self.stop_walking(ag)
            return
        if self.tick_count >= fear.search_at:
            fear.search_at = self.path_to(ag, x, y)
        ag.intent, ag.running = "follow", True

    def refuge(self, ag: Agent) -> tuple[tuple[float, float], bool] | None:
        """`C_FearAction.SetTarget`: where a frightened unit runs to, and whether
        it is there already. None without an enemy to run from.

        It is the wall straight away from the nearest enemy, or rather the
        nearest node the unit's body fits on. A unit already level with that one,
        across or down, turns to the corner that lies closest to its direction,
        and stops short of it if others of its side cower there."""
        foe = min((o for o in self.agents if o.team != ag.team and o.alive),
                  key=lambda o: (o.x - ag.x) ** 2 + (o.y - ag.y) ** 2, default=None)
        if foe is None:
            return None
        body = ag.spec.body
        ux, uy = ag.x - foe.x, ag.y - foe.y
        away = math.hypot(ux, uy)
        ux, uy = (ux / away, uy / away) if away > 1e-5 else (0.0, 0.0)
        far = min(((ROOM_SIZE[k] if u > 0.0 else 0.0) - at) / u if u else math.inf
                  for k, (at, u) in enumerate(((ag.x, ux), (ag.y, uy))))
        far = far if far < math.inf else 0.0
        edge = body // ROOM.tile * ROOM.tile
        right = ROOM.x0 + ROOM.cols * ROOM.tile - edge
        low = ROOM.y0 + ROOM.rows * ROOM.tile - edge
        place = closest_cell(ROOM, ag.x + ux * far, ag.y + uy * far, lambda px, py: (
            ROOM.x0 + edge < px < right and ROOM.y0 + edge < py < low))

        def there(at) -> bool:
            return (at[0] - ag.x) ** 2 + (at[1] - ag.y) ** 2 < body * body

        if abs(place[0] - ag.x) >= body and abs(place[1] - ag.y) >= body:
            return place, there(place)
        corner, most = None, -2.0
        for cell in FEAR_CORNERS:
            x, y = ROOM.to_world(*cell)
            d = math.hypot(x - ag.x, y - ag.y)
            cos = ((x - ag.x) * ux + (y - ag.y) * uy) / d if d > 1e-5 and away > 1e-5 else 1.0
            if cos > most:
                corner, most = (x, y), cos
        cowering = [o for o in self.agents if o is not ag and o.team == ag.team
                    and o.stands and o.fear is not None and o.fear.cowers]
        place = closest_cell(ROOM, *corner, lambda px, py: all(
            (o.x - px) ** 2 + (o.y - py) ** 2 > body * body for o in cowering))
        return place, there(place) or there(corner)

    def nearest_leech(self, ag: Agent) -> Agent | None:
        """The nearest Leech of the unit's side (`FindValidTarget`)."""
        return min((o for o in self.agents if o.inert and o.team == ag.team and o.living),
                   key=lambda o: (o.x - ag.x) ** 2 + (o.y - ag.y) ** 2, default=None)

    def walk_to_leech(self, ag: Agent, act: Action) -> bool:
        """`C_CollectLeechesSkill.SearchUnitTargets`: straight at the nearest
        Leech, through everybody, and no new search for 5 s."""
        leech = self.nearest_leech(ag)
        if leech is None:
            act.followed_at = -2
            return False
        ag.follower.set_line(ag.x, ag.y, (leech.x, leech.y))
        ag.through = True
        act.search_at = self.tick_count + self.in_ticks(LEECH_SEARCH)
        return True

    def walk_to_medic(self, ag: Agent, act: Action) -> bool:
        """`SearchUnitTargets` and `PathFound` for a retreat. The range counts the
        two bodies here, though the unit goes on until the middles are that close
        (`beside_medic`). In range it gets no new path: it goes on along the one it
        has, or stands where it is. It stands without a way too, and then asks again
        at once. The game lets the actions below have a frame in between and breaks
        them off with the next search, so none of them lands."""
        found = self.find_path(ag, act)
        if found is None:
            self.raise_node_cost(ag)
            act.aim, ag.running = None, False
        else:
            act.aim, path = found
            if path:
                ag.through = False
                ag.follower.set_path(path, ag.x, ag.y)
                ag.running = True
        act.search_at = self.tick_count + (
            self.in_ticks(SEARCH_EVERY + SEARCH_SPREAD * self.rng.random())
            if ag.running else SEARCH_AGAIN)
        return ag.running

    @staticmethod
    def beside_medic(ag: Agent, act: Action) -> bool:
        """`C_RetreatSkill.ReachedTarget`."""
        return (act.aim.x - ag.x) ** 2 + (act.aim.y - ag.y) ** 2 < act.range_world ** 2

    def raise_node_cost(self, ag: Agent) -> None:
        ag.node_cost = min(ag.node_cost + NODE_COST_STEP, NODE_COST_MOST)

    def stop_walking(self, ag: Agent) -> None:
        """`V_Unit.Stop`: the unit stands, and its node cost is the usual one."""
        ag.running = ag.through = False
        ag.node_cost = NODE_COST
        ag.follower.stop()

    # -- one tick ----------------------------------------------------------
    def step(self) -> None:
        dt = self.dt
        self.tick_count += 1
        for bomb in self.bombs:
            if self.tick_count >= bomb.due:
                self._bomb_lands(bomb)
        self.bombs = [x for x in self.bombs if self.tick_count < x.due]
        self.barrages = [bar for bar in self.barrages if self._bombard(bar)]
        for shot in self.leeches:
            if self.tick_count >= shot.due:
                self._leech_lands(shot)
        self.leeches = [s for s in self.leeches if self.tick_count < s.due]
        for landing in self.landings:
            if self.tick_count >= landing.due:
                self._blow(landing)
        self.landings = [x for x in self.landings if self.tick_count < x.due]
        for egg in self.eggs:
            if self.tick_count >= egg.due:
                self._egg_breaks(egg)
        self.eggs = [x for x in self.eggs if self.tick_count < x.due]
        for x in self.strikes:
            if self.tick_count >= x.due and x.target.alive:
                if x.lightning:
                    self.lightning(x.caster, x.target, x.damage)
                else:
                    self.hit(x.caster.team, x.target, x.damage, magical=True, attacker=x.caster)
        self.strikes = [x for x in self.strikes if self.tick_count < x.due]
        for pulse in self.pulses:
            if self.tick_count >= pulse.due:
                self._pulse(pulse)
        self.pulses = [x for x in self.pulses if self.tick_count < x.due]
        for mine in self.mines:
            if self.tick_count >= mine.due:
                self.blow_up(mine)
        self.mines = [x for x in self.mines if self.tick_count < x.due]
        for ball in self.fireballs:
            if ball.due and self.tick_count >= ball.due:
                self._fire_blast(ball)
        self.fireballs = [x for x in self.fireballs if not x.due or self.tick_count < x.due]
        for ag in self.agents:
            if ag.reviving:
                self._lie(ag)
        living = [a for a in self.agents if a.living]
        for ag in self.agents:
            moving = ag.running or ag.charging
            self.crowd.hold(id(ag), None if moving or not ag.stands or ag.flung else
                            Crowd.square(ag.x, ag.y, ag.spec.size))
        self.group_tanks()
        self.group_links()
        self.group_circles()

        for ag in living:
            if ag.absorbed or ag.inert:
                # Merged into a MegaNovice earlier this tick, or a Leech, which can
                # still be pushed.
                if ag.inert and ag.knockback is not None:
                    self._slide(ag)
                continue
            for act in ag.actions:
                if act.name == "attack":
                    self.cool_attack(ag, act)
                elif act.cooldown_left > 0.0:
                    act.cooldown_left = run_down(act.cooldown_left, dt)
                if act.swinging and act.continuous:
                    self.strike_on(ag, act)
            for skill in ag.treeless:
                skill.cooldown_left = run_down(skill.cooldown_left, dt)
                if skill is ag.punch:
                    self._load_punch(ag)
                elif isinstance(skill, Cleanse):
                    self._purify(ag, skill)
            for bf in ag.buffs:
                bf.remaining = run_down(bf.remaining, dt)
            if any(bf.remaining <= 0.0 for bf in ag.buffs):
                # `C_StatBonusStatus.RemoveStatus`: a Health bonus that ends
                # takes the same share of health with it (`drop_buffs`).
                ag.drop_buffs(lambda b: b.remaining <= 0.0)
                if ag.disguised and not any(b.source == DISGUISE_KEY for b in ag.buffs):
                    self.reveal(ag)
            if ag.link is not None:
                ag.link.remaining = run_down(ag.link.remaining, dt)
                if ag.link.remaining <= 0.0:
                    ag.link = None
            if ag.statuses:
                for k in list(ag.statuses):
                    ag.statuses[k] = run_down(ag.statuses[k], dt)
                    if ag.statuses[k] <= 0.0:
                        del ag.statuses[k]
                        if k == "blind":
                            self.new_attack(ag)
            if ag.taunts:
                self._tick_taunts(ag)
            if ag.attack_tolls:
                for toll in ag.attack_tolls:
                    toll[2] = run_down(toll[2], dt)
                ag.attack_tolls = [x for x in ag.attack_tolls if x[2] > 0.0]
            if ag.fury_due and self.tick_count >= ag.fury_due:
                ag.fury_mult *= FURY_MULT
                ag.fury_due += self.fury_period
            if ag.dying_due and self.tick_count >= ag.dying_due:
                self._dying_dot(ag)
                ag.dying_due += self.dying_period
            if ag.dots:
                self._tick_dots(ag)
            if ag.deferred is not None:
                self._tick_deferred(ag)
            if ag.knockback is not None and not ag.spawning:
                # NC-BaseUnit calls it below its spawn branch, so a unit still
                # appearing is not moved.
                self._slide(ag)
            if ag.regen is not None and self.tick_count >= ag.regen_due:
                stat, period, value = ag.regen
                ag.regen_due += self.in_ticks(period)
                if stat == "Mana":
                    ag.mana = min(ag.spec.mana, ag.mana + value)
                elif stat == "Health":
                    # `C_RegenerationSkill.Trigger` writes the health
                    # itself: no heal, so AntiHeal does not turn it.
                    ag.hp = min(ag.max_hp, ag.hp + value)
            if ag.standing:
                from .mutations import refresh_standing
                refresh_standing(self, ag)
            ag.intent = "stop"
            ag.charging = False
            # Fear runs here instead of in a leaf. NC-Fear is a tree of its own,
            # which `C_FearAction` puts above the unit's actions (priority 400)
            # and below the stun and the push of NC-BaseUnit, so building the
            # base tree never reaches it (`flee`). Like a stun it cancels a
            # swing; that the action does so is assumed.
            if ag.fear is not None and not ag.has("panic"):
                ag.fear = None      # `C_FearStatus.RemoveStatus`
                self.stop_walking(ag)
            while True:
                ag.tick_again = False
                if ag.has("panic") and not ag.spawning and ag.thrown is None:
                    ag.tree.reset()
                    self.flee(ag)
                    break
                ag.tree.tick(BTContext(ag, self))
                if not ag.tick_again:
                    break
            if ag.prey is not None and not any(x.holding for x in ag.actions):
                self.let_out(ag)
            if ag.toss is not None and not any(x.holding for x in ag.actions):
                self.drop(ag)
            if ag.flung:
                self.fly_on(ag)
            elif ag.aloft and ag.thrown is None and not any(x.flying for x in ag.actions):
                ag.aloft = False

        self._process_deaths()
        if self.meal is not None and not self.meal.fed:
            due = self.meal.due
            self.meal.due = [t for t in due if t > self.tick_count]
            if len(self.meal.due) < len(due):
                self.check_meal()

        living = [a for a in living if not a.absorbed and not a.swallowed and not a.flung]
        prefs = {id(ag): self._preferred_velocity(ag, dt) for ag in living}
        # `RVOController.lockWhenNotMoving`: a unit that stands is not moved by
        # the others, who have to go round it. A charge sets the position
        # itself, through everybody.
        locked = {id(ag) for ag in living if prefs[id(ag)] == (0.0, 0.0)}
        for ag in living:
            if id(ag) in locked:
                ag.vx = ag.vy = 0.0

        for ag in living:
            if id(ag) in locked:
                continue
            neighbours = [] if ag.through else [
                ((o.x, o.y), (o.vx, o.vy), o.spec.radius,
                 LOCKED if id(o) in locked else RECIPROCAL)
                for o in living if o is not ag and not o.through and not o.intangible]
            vx, vy = new_velocity(
                ag.pos, (ag.vx, ag.vy), ag.spec.radius, ag.speed,
                prefs[id(ag)], neighbours,
                time_horizon=RVO_TIME_HORIZON, dt=dt,
                max_neighbours=RVO_MAX_NEIGHBOURS,
            )
            ag.vx, ag.vy = vx, vy
            ag.x, ag.y = ROOM.clamp_world(ag.x + vx * dt, ag.y + vy * dt,
                                          inset_of(ag.spec.size))

        self._step_projectiles(dt)
        self._step_fireballs(dt)
        self.escalate()

    def escalate(self) -> None:
        """`C_Fight._Fight` checks the fight's time after each simulation
        step and, at the first step past each threshold, applies the status to
        every unit on both sides; units that join later get it on arrival
        (`summon`)."""
        if not self.fury_on and self.tick_count >= self.fury_from:
            self.fury_on = True
            for ag in self.agents:
                if ag.living:
                    ag.fury_due = self.tick_count + self.fury_period
        if not self.dying_on and self.tick_count >= self.dying_from:
            self.dying_on = True
            for ag in self.agents:
                if ag.living:
                    ag.dying_due = self.tick_count + self.dying_period

    def _dying_dot(self, ag: Agent) -> None:
        """One DyingDot tick: 10% of the unit's maximum health. It is Direct, so
        nothing resists, dodges or shares it, and it has no source, so nothing that
        keys on an attacker fires and no side is credited with it. A retreat to a
        Medic can evade it and a shield takes it, as with any damage."""
        if ag.living and not ag.invulnerable and not self.slips(ag):
            self.lose(ag, ag.max_hp * DYING_PCT / 100.0, direct=True)

    def _preferred_velocity(self, ag: Agent, dt: float) -> tuple[float, float]:
        if ag.has("stun") or ag.knockback is not None:
            return (0.0, 0.0)
        if ag.charging or ag.intent != "follow":
            return (0.0, 0.0)
        step = ag.speed * dt
        if ag.follower.moved(ag.x, ag.y, step, self.stuck_ticks):
            self.raise_node_cost(ag)
        ux, uy, left = ag.follower.steer(ag.x, ag.y, step)
        speed = min(ag.speed, left / dt)
        return (ux * speed, uy * speed)

    # -- effects -----------------------------------------------------------
    def burn(self, tgt: Agent, owner: Agent | None, team: int, key: int,
             total: float, duration: float, ticks: int) -> None:
        """An `M_BurningStatus`: `total` Magical damage in `ticks` equal parts
        over `duration`. A burn from the same source still running is only
        prolonged (the parts keep their size and their beat), with no new roll
        against status evasion; a new one is Negative and can be evaded."""
        if total <= 0.0 or duration <= 0.0 or ticks <= 0 or not tgt.living:
            return
        end = self.tick_count + self.in_ticks(duration)
        for d in tgt.dots:
            if d.key == key:
                d.end = max(d.end, end)
                return
        if self.resists(tgt, Q_NEGATIVE):
            return
        period = self.in_ticks(duration / ticks)
        tgt.dots.append(Dot(key, team, owner, total / ticks, period,
                            self.tick_count + period, end))

    def _slide(self, ag: Agent) -> None:
        """`C_Unit.ApplyPushKnockback`: the push slows down to a stop, and a wall
        ends it."""
        ux, uy, speed, accel = ag.knockback
        nx, ny = ag.x + ux * speed * self.dt, ag.y + uy * speed * self.dt
        ag.x, ag.y = ROOM.clamp_world(nx, ny, inset_of(ag.spec.size))
        speed += accel * self.dt
        blocked = abs(ag.x - nx) > 1e-3 or abs(ag.y - ny) > 1e-3
        ag.knockback = None if blocked or speed <= 0.0 else (ux, uy, speed, accel)

    def in_ticks(self, seconds: float) -> int:
        return max(1, int(seconds / self.dt + 0.5))

    def _tick_dots(self, ag: Agent) -> None:
        for d in ag.dots:
            if self.tick_count < d.due or d.due > d.end:
                continue
            d.due += d.period
            owner = d.owner if d.owner is not None and d.owner.living else None
            self.hit(d.team, ag, d.damage, magical=True, attacker=owner, dtype=DT_MAGICAL)
            if not ag.living:
                return
        for d in ag.dots:
            if d.eggs and self.tick_count >= d.end:
                self.hatch(ag, d)
        ag.dots = [d for d in ag.dots if d.eggs or (d.key != LEECH_KEY and d.due <= d.end)]

    def shoot_leeches(self, ag: Agent, act: Action) -> None:
        """`C_LeechSummonSkill.Interact`: `targetCount` leeches, each at another
        enemy drawn at random. Those that carry one already are passed over, and
        get what is left once everybody else has been drawn, the last passed
        over first."""
        left = int(act.params["targetCount"])
        pool = [o for o in self.agents if o.team != ag.team and o.alive]
        passed: list[Agent] = []
        due = self.tick_count + self.in_ticks(LEECH_FLIGHT)
        while left > 0 and pool:
            o = pool.pop(self.rng.choice(range(len(pool))))
            if any(d.key == LEECH_KEY for d in o.dots):
                passed.append(o)
                continue
            self.leeches.append(LeechShot(due, o, ag, act))
            left -= 1
        while left > 0 and passed:
            self.leeches.append(LeechShot(due, passed.pop(), ag, act))
            left -= 1

    def _leech_lands(self, shot: LeechShot) -> None:
        """The bite, an `M_LeechStatus`: `damage` Magical damage in `Ticks` parts
        over `Duration`, credited to no unit. One that lands on a unit already
        bitten starts the time over and adds one Leech. Each can be turned away
        as any Negative status."""
        tgt, p = shot.target, shot.skill.params
        if not tgt.alive or self.resists(tgt, Q_NEGATIVE):
            return
        seconds, beats = float(p["Duration"]), int(p["Ticks"])
        end = self.tick_count + self.in_ticks(seconds)
        for d in tgt.dots:
            if d.key == LEECH_KEY:
                d.end = max(d.end, end)
                d.eggs += 1
                return
        period = self.in_ticks(seconds / beats)
        tgt.dots.append(Dot(LEECH_KEY, shot.owner.team, None, float(p["damage"]) / beats,
                            period, self.tick_count + period, end,
                            eggs=1, mother=shot.owner, skill=shot.skill))

    def hatch(self, ag: Agent, d: Dot) -> None:
        """The bite is over or its carrier is dead: the Leeches come out where the
        carrier is, and each pushes away whoever it touches, the ones before it
        too. `C_LeechSummonSkill.TraitsAfterSpawn` makes them Temporary and
        Invulnerable."""
        p = d.skill.params
        for _ in range(d.eggs):
            new = self.summon(d.mother, str(p["class"]), int(p["level"]),
                              at=(ag.x, ag.y), temporary=True)
            if new is not None:
                new.inert = True
                self.push_away(new)
        d.eggs = 0

    def throw_egg(self, ag: Agent, act: Action) -> None:
        """`C_SpiderSummonSkill.Interact`: an egg flies to where the target is now,
        and the next one looks for a target anew."""
        tgt, act.aim = act.aim, None
        if tgt is None:
            return
        flight = math.hypot(tgt.x - ag.x, tgt.y - ag.y) / EGG_SPEED
        self.eggs.append(Egg(self.tick_count + self.in_ticks(flight + EGG_WAVE),
                             ag, tgt.x, tgt.y, act))

    def _egg_breaks(self, egg: Egg) -> None:
        """`C_SpiderSummonSkill.SpawnEffectAddon.OnApply`: Magical damage, without a
        crit, to every enemy around, then the spider comes out and pushes away
        whoever it touches."""
        ag, p = egg.owner, egg.skill.params
        damage, radius = float(p["damage"]), float(p["radius"])
        for o in reversed(self.agents):
            if o.team != ag.team and o.alive and near(egg, o, radius + o.spec.body):
                self.hit(ag.team, o, damage, magical=True, attacker=ag)
        x = egg.x + self.rng.uniform(-EGG_SPREAD, EGG_SPREAD)
        y = egg.y + self.rng.uniform(-EGG_SPREAD, EGG_SPREAD)
        cls = str(p["class"])
        new = self.summon(ag, cls, int(p["level"]), spawn_time(cls), at=(x, y),
                          temporary=ag.team == 0)
        if new is not None:
            self.push_away(new)

    def throw_fireball(self, ag: Agent, act: Action, damage: float, radius: float) -> None:
        """`C_AttackSkill.Interact`: a ball flies at the target, and the next one looks for
        a target anew."""
        tgt, act.aim = act.aim, None
        if tgt is not None:
            self.fireballs.append(Fireball(ag.x, ag.y, tgt, ag, fireball_speed(), damage, radius))

    def _step_fireballs(self, dt: float) -> None:
        """`ProjectileDefaultStrategy.GetNextPosition`: it follows its target, and flies on
        to where that one died or left the ground. It hurts nobody by itself."""
        for ball in self.fireballs:
            if ball.due:
                continue
            tgt = ball.target
            if ball.goal is None and (not tgt.living or tgt.invulnerable):
                ball.goal = tgt.x, tgt.y
            x, y = ball.goal or (tgt.x, tgt.y)
            d = math.hypot(x - ball.x, y - ball.y)
            travel = ball.speed * dt
            if d <= travel:
                ball.due = self.tick_count + self.in_ticks(BLAST_TIME)
            else:
                ball.x += (x - ball.x) / d * travel
                ball.y += (y - ball.y) / d * travel

    def _fire_blast(self, ball: Fireball) -> None:
        """`C_AttackSkill.MakeAoeDamage`: Magical damage, without a crit, to the target's
        side. The blast hangs on the target (`AttachEffectToUnit`), so its centre is where
        that one is by now, alive or dead, and not where the ball came down."""
        tgt = ball.target
        for o in self.agents:
            if o.team == tgt.team and o.alive and near(tgt, o, ball.radius + o.spec.body):
                self.hit(ball.caster.team, o, ball.damage, magical=True, attacker=ball.caster)

    def eat_leech(self, ag: Agent, act: Action) -> None:
        """`C_CollectLeechesSkill.Interact`: the Leech is gone, with nothing that
        a death sets off, and the eater is healed."""
        leech = act.aim
        if leech is None or not leech.living:
            return
        leech.hp = 0.0
        leech.death_handled = True
        self.heal(ag, float(act.params["HealthRestored"]), ag.team)

    def add_barrage(self, ag: Agent, x: float, y: float, *, spread: float, radius: float,
                    damage: float, magical: bool, count: float, delay: float, land: float,
                    shared: bool = False) -> None:
        """The bombs of ClusterBombing and ShooterBombing: the first falls now, then
        one every `delay`. The circle they fall in is moved inside the room when the
        target stands near a wall."""
        if count <= 0:
            return
        w, h = ROOM_SIZE
        y = max(min(y, h - spread), spread)
        x = min(max(x, spread), w - spread)
        bar = Barrage(ag, ag.team, x, y, spread, radius, damage, magical, count, delay,
                      land, shared, self.tick_count)
        if self._drop_bombs(bar):
            self.barrages.append(bar)

    def shower_of(self, team: int) -> Barrage | None:
        """The ShooterBombing a side has running: it has one at a time."""
        return next((bar for bar in self.barrages if bar.shared and bar.team == team), None)

    def join_shower(self, bar: Barrage) -> None:
        """One more Shooter has cast. The bombing keeps the time it began at, so the
        bombs that the new pace had due by now fall at the next tick."""
        lasts = bar.count * bar.delay
        bar.count = (bar.count / lasts + 1.0) * (lasts + SHOWER_LONGER)
        bar.delay = (lasts + SHOWER_LONGER) / bar.count

    def _bombard(self, bar: Barrage) -> bool:
        """One tick of a bombing, which ends when its owner has become a corpse. The
        Shooters' own goes on with the first of them that lives, whether it has cast
        or not. A unit that Revival brings back keeps its bombing. True while more
        is to come."""
        if bar.owner.living:
            bar.until = 0
        elif not bar.until:
            bar.until = self.tick_count - 1 + self.in_ticks(death_time(bar.owner.spec))
        if bar.until and self.tick_count >= bar.until and not bar.owner.reviving:
            heir = next((o for o in self.agents if bar.shared and o.team == bar.team and o.living
                         and any(x.name == "ShooterBombing" for x in o.actions)), None)
            if heir is None:
                return False
            bar.owner, bar.until = heir, 0
            bar.start, bar.base = self.tick_count, bar.done * bar.delay
        return self._drop_bombs(bar)

    def _drop_bombs(self, bar: Barrage) -> bool:
        """The bombs due by now, each at a random point of the circle. True while
        there are more to come."""
        passed = (self.tick_count - bar.start) * self.dt + bar.base
        last = int(bar.count + BOMB_TIE)
        n = min(int(passed / bar.delay + BOMB_TIE) + 1, last)
        while bar.done < n:
            ox = (2.0 * self.rng.random() - 1.0) * bar.spread
            oy = (2.0 * self.rng.random() - 1.0) * bar.spread
            d = math.hypot(ox, oy)
            if d > bar.spread:
                ox, oy = ox / d * bar.spread, oy / d * bar.spread
            bar.done += 1
            self.bombs.append(Bomb(self.tick_count + self.in_ticks(bar.land), bar.owner, bar.team,
                                   bar.x + ox, bar.y + oy, bar.radius, bar.damage, bar.magical))
        return n < last

    def _bomb_lands(self, bomb: Bomb) -> None:
        """It hurts whoever is there by now."""
        owner = bomb.owner if bomb.owner.living else None
        for o in list(self.agents):
            if o.team == bomb.team or not o.alive:
                continue
            reach = bomb.radius + o.spec.body
            if (o.x - bomb.x) ** 2 + (o.y - bomb.y) ** 2 <= reach * reach:
                self.hit(bomb.team, o, bomb.damage, magical=bomb.magical, attacker=owner)

    def animation(self, ag: Agent, act: Action, second: bool) -> float:
        """How long the first or the second animation of a cast plays.

        `V_UnitAnimator.Play`: if the two together are longer than the
        action's cooldown, both play faster by that ratio. The attack's
        cooldown is the one its bonuses give at that moment. That holds for the
        attacks and the class skills, which hand the animator the pair
        (`IAnimationSequenceProvider`); a unit's own skill hands it one clip at
        a time, and each plays at its own speed."""
        return self._clips(act)[second] / self.pace(ag, act)

    def _clips(self, act: Action) -> tuple[float, float]:
        return act.clips[act.variant] if act.clips else (
            self.a.attack_anim_s, self.a.recovery_anim_s)

    def pace(self, ag: Agent, act: Action) -> float:
        """How many times faster than their own speed a cast's animations play."""
        if act.own_pace or act.cooldown <= 0.0:
            return 1.0
        rate = 1.0 + (ag.attack_speed_bonus_pct / 100.0 if act.name == "attack" else 0.0)
        return max(1.0, sum(self._clips(act)) * rate / act.cooldown)

    def cool_attack(self, ag: Agent, act: Action) -> None:
        """`C_Action.Update` of the default attack. The game counts the seconds since
        the swing began and asks if they reach the attack period of that moment
        (`OnAttackPeriodChanged`), so a new attack speed counts for the whole wait.
        One of 0 lets nobody attack, and the seconds go on meanwhile."""
        rate = 1.0 + ag.attack_speed_bonus_pct / 100.0
        if rate != act.rate:
            act.rate = rate
            act.cooldown_left = attack_wait(act)
        if act.cooldown_left > 0.0:
            act.since += self.dt
            act.cooldown_left = run_down(act.cooldown_left, self.dt * rate)

    def _pay(self, ag: Agent, skill: Punch | Cleanse | Ward | Revival, name: str) -> None:
        """`C_Action.CommitCast` for a skill without a tree: the mana, the
        cooldown, and what answers to a cast."""
        ag.mana = max(0.0, ag.mana - skill.mana_cost)
        skill.cooldown_left = skill.cooldown
        self.casts[name] = self.casts.get(name, 0) + 1
        if ag.on_cast:
            from .mutations import fire_on_cast
            fire_on_cast(self, ag, skill)

    def _load_punch(self, ag: Agent) -> None:
        """`C_SuperPunchSkill.Update`. A stun does not stop it: `IsEnoughMana`
        asks for the traits `CantCast` alone, and a unit in the air has none."""
        punch = ag.punch
        if (punch.loaded or punch.cooldown_left > 0.0 or ag.hp <= 0.0
                or not ag.can_pay(punch.mana_cost)
                or ag.has("silence") or ag.has("panic") or ag.taunts or ag.disguised):
            return
        self._pay(ag, punch, "SuperPunch")
        ag.fury_mult *= punch.mult
        punch.loaded = True

    def _wards_off(self, ag: Agent, raw: float, dtype: int) -> bool:
        """`C_PassiveBlockSkill.BeforeDamage`: with the mana for it and its cooldown
        over, a damage whose every type bit is in the skill's is made Empty before
        anything else is counted. That is a cast like any other. Nothing asks whether
        the unit could cast, so a stun or a silence does not stop it."""
        w = ag.ward
        if (w is None or raw <= 0.0 or dtype & w.mask != dtype or w.cooldown_left > 0.0
                or not ag.can_pay(w.mana_cost)):
            return False
        self._pay(ag, w, "PassiveBlock")
        return True

    def _purify(self, ag: Agent, skill: Cleanse) -> None:
        """`C_PurificationSkill.Update`: with a Negative status on the unit it
        casts as soon as it can, and all of them end. Its own `IsEnoughMana` asks
        for the mana alone, so no stun, silence, panic or taunt stops it.

        `Deactivate` ends each as its time would: a bite leaves its Leeches, and a
        taunt takes the target with it. DyingDot is Mechanics, and the toll of a
        ManaBurnTaunt and the Cultists' link qualify as nothing, so they stay."""
        if (skill.cooldown_left > 0.0 or ag.hp <= 0.0
                or not ag.can_pay(skill.mana_cost)
                or not (ag.taunts or ag.dots or any(ag.has(s) for s in NEGATIVE_STATUSES)
                        or any(quality(b.stats) & Q_NEGATIVE for b in ag.buffs))):
            return
        self._pay(ag, skill, "Purification")
        self.cleanse(ag)

    def cleanse(self, ag: Agent) -> None:
        """End every Negative status on a unit."""
        for status in NEGATIVE_STATUSES:
            ag.statuses.pop(status, None)
        if any(o is ag.target for o, _ in ag.taunts):
            ag.target = None
        ag.taunts = []
        ag.drop_buffs(lambda b: quality(b.stats) & Q_NEGATIVE)
        ag.max_loss = 0.0
        dots, ag.dots = ag.dots, []
        for d in dots:
            if d.eggs:
                self.hatch(ag, d)

    def _fall(self, ag: Agent) -> None:
        """`C_RevivalSkill.OnDead`. With the mana for it the unit may come back, and
        its side is not beaten until that is settled. The cooldown is asked for
        later. What it was casting is off, and costs it nothing."""
        r = ag.revival
        ag.tree.reset()
        if ag.mana < r.mana_cost - MANA_TIE:
            return
        r.kept = ag.mana
        r.corpse_at = self.tick_count + self.in_ticks(death_time(ag.spec))

    def _lie(self, ag: Agent) -> None:
        """One tick of a unit that is down and may come back. Its statuses run on and
        its cooldowns do not (`C_Unit.Update` tests for the dead before the actions
        alone), Regeneration skips its turn, and a burn finds nothing to hurt.
        `OnCorpse`, once the death clip has ended, pays for the return or gives it
        up, and the `revive` effect brings the unit back."""
        r, dt = ag.revival, self.dt
        if r.back_at and self.tick_count >= r.back_at:
            self._rise(ag)              # and this tick is one of the living
            return
        if ag.regen is not None and self.tick_count >= ag.regen_due:
            ag.regen_due += self.in_ticks(ag.regen[1])
        for bf in ag.buffs:
            bf.remaining = run_down(bf.remaining, dt)
        ag.drop_buffs(lambda b: b.remaining <= 0.0)
        if ag.link is not None:
            ag.link.remaining = run_down(ag.link.remaining, dt)
            if ag.link.remaining <= 0.0:
                ag.link = None
        blind = ag.has("blind")
        ag.statuses = {k: left for k, s in ag.statuses.items() if (left := run_down(s, dt)) > 0.0}
        if blind and not ag.has("blind"):
            self.new_attack(ag)
        for toll in ag.attack_tolls:
            toll[2] = run_down(toll[2], dt)
        ag.attack_tolls = [x for x in ag.attack_tolls if x[2] > 0.0]
        if ag.fury_due and self.tick_count >= ag.fury_due:
            ag.fury_mult *= FURY_MULT
            ag.fury_due += self.fury_period
        if ag.dying_due and self.tick_count >= ag.dying_due:
            ag.dying_due += self.dying_period
        for d in ag.dots:
            if self.tick_count >= d.due:
                d.due += d.period
        ag.dots = [d for d in ag.dots if d.key != LEECH_KEY and d.due <= d.end]
        if ag.deferred is not None:
            self._tick_deferred(ag)
        if r.corpse_at and self.tick_count >= r.corpse_at:
            r.corpse_at = 0
            if r.cooldown_left <= 0.0:
                self._pay(ag, r, "Revival")
                r.back_at = self.tick_count + self.in_ticks(REVIVE_TIME)

    def _rise(self, ag: Agent) -> None:
        """`C_Team.Resurrect`, where the unit fell. It gets a share of its health and
        the mana it died with less the cost, so what MultiCast gave back of that is
        lost. Its other traits are cleared, and with them a stun, a silence, a panic
        or a taunt. It lands as a unit that was thrown does, before it can act."""
        r = ag.revival
        r.back_at = 0
        if ag.retreat is not None:
            self.check_retreat(ag)      # at 0 health
        ag.hp = min(ag.max_hp, ag.max_hp * r.value / 100.0 if r.percentage else r.value)
        ag.mana = min(ag.spec.mana, max(0.0, r.kept - r.mana_cost))
        ag.death_handled = ag.corpse = ag.dying = False
        for status in ("stun", "silence", "panic"):
            ag.statuses.pop(status, None)
        ag.taunts, ag.fear, ag.target = [], None, None
        if ag.circle is not None:
            self.break_circle(ag.circle)
        ag.vx = ag.vy = 0.0
        self.stop_walking(ag)
        ag.knockback = (0.0, 0.0, *REVIVE_PUSH)
        # The team's list has it again, as it does a unit that joins.
        if self.fury_on and not ag.fury_due:
            ag.fury_due = self.tick_count + self.fury_period
        if self.dying_on and not ag.dying_due:
            ag.dying_due = self.tick_count + self.dying_period

    def land_attack(self, ag: Agent, action: Action) -> None:
        tgt = ag.target
        kind = ag.attack_kind
        if tgt is None or not tgt.alive or kind == BURST:
            return
        crit = ag.crit_chance > 0.0 and self.rng.random() * 100.0 < ag.crit_chance
        # `C_DefaultAttack.CreateDamage`: (damage + bonusDamage) * damageMult,
        # times critMult on a crit; BattleFury is what moves damageMult here.
        dmg = ag.damage * ag.fury_mult * (ag.crit_mult if crit else 1.0)
        if ag.punch is not None and ag.punch.loaded:
            # `OnDamageCreated` spends it on the first damage that is Physical and
            # not Secondary, which for the classes that have it is the attack's: a
            # shot takes it along, and one that is evaded has used it up.
            # `RemoveStatus` divides, also when a bonus on Damage has written
            # `damageMult` anew in between (`Agent._recalculated`).
            ag.fury_mult /= ag.punch.mult
            ag.punch.loaded = False
        if ag.disguised:
            self.reveal(ag)     # `TryResetUnit` hears of the same damage
        count, share = (ag.rebounds.count, ag.rebounds.share) if ag.rebounds else (0, 0.0)
        if kind == FLY or (kind == NEAR and not near(
                ag, tgt, NEAR_REACH + ag.spec.body + tgt.spec.body)):
            shot = ag.spec.attack
            self.projectiles.append(Projectile(
                ag.x, ag.y, tgt, dmg, shot.speed, ag.team, crit,
                splash=ag.projectile_splash, end_speed=shot.end_speed,
                ease=shot.ease, attacker=ag, bounces=count, share=share))
        elif kind == SHOVE:
            # `C_KnockbackAttack.Interact`: the same damage and the same push
            # to the target and to its side's units around it. One that evades
            # the damage is not pushed.
            speed, slow = SHOVE_PUSH
            if self.hit(ag.team, tgt, dmg, attacker=ag):
                self.push(tgt, ag.x, ag.y, speed, slow * tgt.sustain)
            for o in self.agents:
                if o is tgt or o.team == ag.team or not o.alive:
                    continue
                if near(tgt, o, SHOVE_RADIUS) and self.hit(ag.team, o, dmg, attacker=ag):
                    self.push(o, ag.x, ag.y, speed, slow * o.sustain)
        else:
            # A ray has run its course by now, and its bounces go on from there.
            ray = (ag.rebounds.ray / self.pace(ag, action)
                   if ag.rebounds and not ag.has("blind") else 0.0)
            onward = self._land(Projectile(
                ag.x, ag.y, tgt, dmg, ag.spec.attack.speed, ag.team, crit, splash=ag.splash,
                attacker=ag, bounces=count if ray > 0.0 else 0, share=share, ray=ray, age=ray))
            if onward is not None:
                self.projectiles.append(onward)

    @staticmethod
    def reveal(ag: Agent) -> None:
        """`C_ImpostorMutation.ResetUnit`: the bonus and the disguise are gone."""
        ag.disguised = False
        ag.drop_buffs(lambda b: b.source == DISGUISE_KEY)

    def _splash(self, ag: Agent, tgt: Agent, dmg: float, splash: tuple[float, float]) -> None:
        """SplashAround and Splash: percent% of the hit to others within radius."""
        percent, radius = splash
        if radius <= 0:
            return
        for o in self.agents:
            if o is tgt or o.team == ag.team or not o.alive:
                continue
            if near(tgt, o, radius + tgt.spec.body + o.spec.body / 2):
                self.hit(ag.team, o, dmg * percent / 100.0, attacker=ag,
                         dtype=DT_PHYSICAL | DT_SECONDARY)

    def call_lightning(self, ag: Agent, tgt: Agent, dtype: int) -> None:
        """LightningChance (`C_LightningChanceSkill.OnDamageCreated`): with a Physical
        damage of the unit, even one that is then evaded, a lightning like the Mages'
        may come down on the same target. It hurts when its clip raises its event."""
        chance, damage = ag.storm
        if (dtype & DT_PHYSICAL and not dtype & (DT_SECONDARY | DT_REFLECTED)
                and (chance >= 100.0 or self.rng.random() * 100.0 < chance)):
            self.strikes.append(Strike(self.tick_count + self.in_ticks(LIGHTNING_TIME),
                                       tgt, ag, damage, lightning=True))

    def lightning(self, ag: Agent, tgt: Agent, dmg: float, action: Action | None = None) -> None:
        """A lightning strikes, a Mage's class skill (`action`) or a LightningChance."""
        if ag.chain is not None:
            self.chain_lightning(ag, action, tgt, dmg)
            return
        voided = tgt.voided
        if self.hit(ag.team, tgt, dmg, magical=True, attacker=ag) and tgt.voided == voided:
            self.blind(ag, tgt)

    def chain_lightning(self, ag: Agent, action: Action | None, tgt: Agent, dmg: float) -> None:
        """ChainLightning (`C_MageCSGroup.ChainLightningDamage.SpawnProjectile`): the
        Mage's lightning becomes a ray that starts at its target, so late in its
        course that it hits at once, and goes on to units it has not hit.

        Its damage is a clone of the lightning's, `Reflected`, that takes along what
        ModifyDamage added to it."""
        if dmg <= 0.0:
            return
        self.projectiles.append(Projectile(
            tgt.x, tgt.y, tgt, self._damage_bonus(ag, dmg, DT_MAGICAL), 0.0, ag.team,
            attacker=ag, age=ag.chain.ray, dtype=DT_MAGICAL | DT_REFLECTED,
            bounces=ag.chain.count, share=ag.chain.share, struck=[],
            ray=ag.chain.ray / (self.pace(ag, action) if action else 1.0)))

    def blind(self, by: Agent, tgt: Agent) -> None:
        """BlindingLightning (`C_BlindingLightningMutation.OnLightning`): what a Mage's
        lightning strikes, and does not kill, loses its attack for a time and has a plain
        blow from close by in its place. Another strike only puts the time up again. The
        status is Neutral: nothing clears it or turns it away."""
        if by.blinds <= 0.0 or not tgt.living:
            return
        sees = not tgt.has("blind")
        tgt.apply_status("blind", by.blinds)
        if sees:
            self.new_attack(tgt)

    def new_attack(self, ag: Agent) -> None:
        """`C_Unit.ReinitDefaultAttack`, as a unit goes blind and as it sees again: its
        tree starts anew, so what it was doing is broken off, and the attack is as at the
        start of a fight, ready and without a target (`IC_Action.BeforeFight`)."""
        ag.tree.reset()
        self.stop_walking(ag)
        ag.target = None
        act = next(x for x in ag.actions if x.name == "attack")
        act.variant, act.search_at, act.followed_at = 0, 0, -2
        act.clips = (plain_clips(ag.spec.attack) if ag.has("blind")
                     else ag.spec.attack.clips)
        if act.cooldown < math.inf:         # a SciTower has no attack (`CantAttack`)
            attack_ready(ag, act)

    def hit(self, team: int, tgt: Agent, raw: float, magical: bool = False,
            attacker: Agent | None = None, dtype: int = 0) -> bool:
        """Deal damage to a unit. False if it was evaded, or if the unit is in the
        air: `CS_Damage.InflictDamage` takes nothing from an Invulnerable one."""
        if tgt.invulnerable:
            return False
        if not dtype:
            dtype = DT_MAGICAL if magical else DT_PHYSICAL
        if attacker is not None:
            raw = self._damage_bonus(attacker, raw, dtype)
        if attacker is not None and attacker.storm is not None:
            self.call_lightning(attacker, tgt, dtype)
        # Physical, and neither splash nor meant to land: what a Dodge and an
        # Evasion avoid, and what sets off a blink.
        blow = dtype & DT_PHYSICAL and not dtype & (DT_SECONDARY | DT_CANT_BE_EVADED)
        if blow:
            # `C_DodgeSkill.OnTryToEvade`. Its cooldown starts with the jump back, so
            # what lands before that is avoided too.
            for act in tgt.actions:
                if act.name == "Dodge" and self.can_answer(tgt, act):
                    act.struck = True
                    return False
        if tgt.evasions and self._evaded(tgt, attacker, dtype):
            return False                                  # Evasion skill
        if not dtype & DT_CANT_BE_EVADED and self.slips(tgt):
            return False                                  # MedicRetreat
        if self._wards_off(tgt, raw, dtype):
            tgt.voided += 1
            return True                                   # PassiveBlock
        # `C_BlockStatus.OnDamage`: a damage still standing, above 0, whose
        # every type bit is in the block's type uses up one charge and has
        # its type set to Empty, so it does nothing. Splash (Physical |
        # Secondary) and magic go through.
        if tgt.block_left > 0 and raw > 0.0 and dtype & tgt.block_mask == dtype:
            tgt.block_left -= 1
            tgt.voided += 1
            return True
        # `C_BlinkAwaySkill.OnPhysicalDamage`, before armour. What a spirit link
        # shares is Direct and what a Reflection gives back Secondary: neither
        # comes here, and neither sets off a blink.
        if blow:
            for act in tgt.actions:
                if act.name in BLOW_BLINKS:
                    self.try_blink(tgt, act)
        dealt = apply_damage(raw, tgt.armor, tgt.resistance, magical=magical)

        # The on-attack passives hang off `C_PassiveSkill.OnDamageCreated`,
        # which fires while the damage is being built -- so before it lands,
        # and while the target is still standing.
        if attacker is not None and attacker.on_attack and tgt.living:
            from .mutations import fire_on_attack
            fire_on_attack(self, attacker, tgt, dtype)

        if tgt.link is not None and tgt.link.share_pct > 0.0:
            dealt -= self.share_out(tgt, dealt)

        victim_hp = tgt.hp
        lost = self.lose(tgt, dealt)
        self.damage_done[team] += lost
        if (tgt.reflect_pct and attacker is not None
                and dtype & DT_PHYSICAL and not dtype & DT_SECONDARY):
            self.give_back(tgt, attacker, dealt)
        if attacker is not None:
            for value, percentage, mask in attacker.vampirisms:
                # `C_VampirismSkill.OnDamageCreated` attaches the heal only to
                # damage of the skill's type (Physical unless the row says
                # otherwise) that is not `Secondary`.
                if (dtype & mask) != mask or dtype & DT_SECONDARY:
                    continue
                # `C_VampirismSkill.Addon.OnApply`: a percentage share of the
                # damage, capped at what the victim actually had left, or a
                # flat `value` when `percentage` is false (the FixedVampirism
                # variant). The game then splits the heal between the damage's
                # healer list and the attacker; nothing fills that list here,
                # so it all lands on the attacker (`vampirism_shares_with_healers`).
                if percentage:
                    heal = min(dealt * value / 100.0, max(0.0, victim_hp))
                else:
                    heal = value
                self.heal(attacker, heal, team)
            if attacker.fury_per_stack and dtype & DT_PHYSICAL and not dtype & DT_SECONDARY:
                # `C_FurySwipeSkill.Addon.OnApply`: `amount` more flat damage
                # from the next hit on, until the fight ends.
                attacker.fury_stacks += 1
            for chance, radius, speed, accel, mask in attacker.knockbacks:
                if not self._addon_gate(dtype, mask, chance):
                    continue
                # The push stops after v/|a| seconds, v^2/(2|a|) away; Sustain
                # multiplies the slowing down.
                slow = -abs(accel) if accel else -5.0 * speed
                if radius > 0.0:
                    # `KnockbackDamageAddon.OnApply` walks the victim's team
                    # when Radius is set, so one hit scatters the group.
                    for o in self.agents:
                        if o.team != tgt.team or not o.present:
                            continue
                        if near(tgt, o, radius + o.spec.body):
                            self.push(o, attacker.x, attacker.y, speed, slow * o.sustain)
                elif tgt.alive:
                    self.push(tgt, attacker.x, attacker.y, speed, slow * tgt.sustain)

        # `C_DamageReactionSkill` subscribes to the victim's `C_Unit.OnDamage`,
        # so its passives read the damage after it has been applied.
        if tgt.on_damaged and attacker is not None and attacker.team != tgt.team:
            from .mutations import fire_on_damaged
            fire_on_damaged(self, tgt, attacker, dtype)

        if attacker is not None and attacker.explodes:
            self._explode(attacker, tgt, dtype)
        if attacker is not None and attacker.aoe_burns:
            self._aoe_burn(attacker, tgt, dtype)
        if attacker is not None and attacker.passive_burns:
            # `C_PassiveBurnSkill.OnDamageCreated`: the unit's own damage of
            # the row's type burns what it hits.
            for k, (mask, total, duration, ticks) in enumerate(attacker.passive_burns):
                if (dtype & mask) == mask and not dtype & DT_SECONDARY:
                    self.burn(tgt, attacker, attacker.team,
                              self.source_key(attacker, 1, k), total, duration, ticks)
        return True

    def give_back(self, tgt: Agent, attacker: Agent, dealt: float) -> None:
        """`C_ReflectionSkill.OnDamage`: a share of a Physical blow, as the armour and
        the spirit link of `tgt` left it, goes back to who dealt it. What goes back is
        Secondary, which nothing dodges, blocks or answers, and no armour lowers it.
        A retreat to a Medic can evade it, and a link and a shield take their part."""
        if not attacker.living or attacker.invulnerable or self.slips(attacker):
            return
        back = dealt * tgt.reflect_pct / 100.0
        if attacker.link is not None and attacker.link.share_pct > 0.0:
            back -= self.share_out(attacker, back)
        self.damage_done[tgt.team] += self.lose(attacker, back)

    def _aoe_burn(self, ag: Agent, tgt: Agent, dtype: int) -> None:
        """AoeBurn: `C_AoeBurnSkill.BurnAround`, from the addon its
        `OnDamageCreated` attaches. While the unit has `ManaCost` mana, every
        enemy within `Radius` of the hit gets an `M_BurningStatus` worth
        `Damage` in all (`Ticks` ticks over `Duration`, Magical, the status
        default), and the mana is spent once per burst. An enemy already
        burning from this unit keeps that one burn, prolonged (`burn`); it has
        no damage source, so it feeds nobody's mana but the victim's.
        Only the unit's own Physical, non-Secondary damage carries the addon."""
        if not (dtype & DT_PHYSICAL) or dtype & DT_SECONDARY:
            return
        for k, (damage, radius, cost, duration, ticks) in enumerate(ag.aoe_burns):
            if not ag.can_pay(cost) or damage <= 0.0 or radius <= 0.0:
                continue
            for o in list(self.agents):
                if o.team == ag.team or not o.present:
                    continue
                if near(tgt, o, radius):        # the one area without bodies
                    self.burn(o, None, ag.team, self.source_key(ag, 0, k),
                              damage, duration, ticks)
            ag.mana = max(0.0, ag.mana - cost)

    def _addon_gate(self, dtype: int, mask: int, chance: float) -> bool:
        """`OnDamageCreated` for a damage addon: the damage has to be Physical
        and not Secondary before the chance is even rolled. It is the same gate
        `sim.mutations._gate` implements, because it is the same code in the
        game -- and, as there, a chance of 100 consumes no randomness."""
        if mask and (dtype & mask) != mask:
            return False
        if not (dtype & DT_PHYSICAL) or dtype & DT_SECONDARY:
            return False
        return chance >= 100.0 or self.rng.random() * 100.0 < chance

    def _explode(self, ag: Agent, tgt: Agent, dtype: int) -> None:
        """ExplodeProjectile: `ExplodeAddon.OnApply` walks the attacker's enemy
        team and deals a **flat** `damage` to everyone within `radius` of the
        hit, the victim included. It is built as Magical (`M_Damage.Get` is
        called with type 2), so it cannot be evaded and cannot chain into
        another explosion, but it does feed the on-attack passives."""
        for damage, radius, chance, mask in ag.explodes:
            if not self._addon_gate(dtype, mask, chance):
                continue
            if radius <= 0.0 or damage <= 0.0:
                continue
            for o in list(self.agents):
                if o.team == ag.team or not o.alive:
                    continue
                if near(tgt, o, radius + ag.spec.body + o.spec.body / 2):
                    self.hit(ag.team, o, damage, magical=True, attacker=ag,
                             dtype=DT_MAGICAL)

    def _evaded(self, tgt: Agent, attacker: Agent | None, dtype: int) -> bool:
        """`C_EvasionSkill.OnTryToEvade`, once per evasion source.

        The gate is the damage's own flags: only Physical damage is evadable
        (`test al, 1`), and Secondary or CantBeEvaded (`test eax, 0xc0`) never
        is -- so splash cannot be dodged. `_active` comes from
        `OnHealthChanged`, which is `healthThreshold >= health / totalMaxHealth
        * 100`, meaning a threshold row only guards while the unit is hurt.
        The roll is `PseudoRandom.Get(chance)`, a shuffle bag; it is taken here
        as a uniform draw (`pseudo_random_is_uniform`).
        """
        if not (dtype & DT_PHYSICAL) or dtype & (DT_SECONDARY | DT_CANT_BE_EVADED):
            return False
        hp_pct = 100.0 * tgt.hp / tgt.max_hp if tgt.max_hp > 0.0 else 0.0
        for chance, threshold, jump_back in tgt.evasions:
            if threshold < hp_pct:
                continue
            if self.rng.random() * 100.0 >= chance:
                continue
            if jump_back and attacker is not None and tgt.knockback is None:
                self.push(tgt, attacker.x, attacker.y, JUMP_BACK_SPEED, JUMP_BACK_ACCEL)
            return True
        return False

    def lose(self, ag: Agent, dealt: float, direct: bool = False) -> float:
        """Take `dealt` damage from a unit, its armour already counted, and return
        the health it lost: less what its shields took, and nothing for now where a
        DeferredDamage puts it off, which it does with all but Direct damage.

        `C_ShieldStatus.OnDamage` hangs on `C_Unit.OnModifiedDamage`, the last
        change to a damage. The spirit link has taken its share by then, and life
        steal and Reflection have read the damage, so those see all of it. The
        DeferredDamage hangs there too, since the unit was made, so it comes before
        any shield."""
        if ag.deferred is not None and dealt > 0.0 and not direct:
            self._defer(ag, dealt)
            return 0.0
        if ag.shield is not None or ag.overheal is not None:
            for name in ("overheal", "shield") if ag.overheal_first else ("shield", "overheal"):
                held = getattr(ag, name)
                if held is not None and dealt > 0.0:
                    left = held - dealt
                    dealt = max(0.0, -left)
                    setattr(ag, name, left if left >= 0.0 else None)
        ag.hp -= dealt
        if 0.0 < ag.hp < HP_TIE:
            ag.hp = 0.0
        return dealt

    def _defer(self, ag: Agent, dealt: float) -> None:
        """`C_DeferredDamageSkill.OnDamage`. The first damage starts a status that
        deals it back in equal parts; what comes while that runs is added to what is
        left (`DotStatusExtensions.Recalculate`), which is spread over all the beats
        again, and the beat is kept."""
        d = ag.deferred
        if d.left == 0:
            d.due = self.tick_count + self.in_ticks(d.period)
        d.damage = (d.damage * d.left + dealt) / d.parts
        d.left = d.parts

    def _tick_deferred(self, ag: Agent) -> None:
        """One part of it: Direct and from nobody, as DyingDot is. The status is
        neither good nor bad for the unit, so nothing clears it."""
        d = ag.deferred
        if d.left == 0 or self.tick_count < d.due:
            return
        d.due += self.in_ticks(d.period)
        d.left -= 1
        if ag.living and not ag.invulnerable and not self.slips(ag):
            self.lose(ag, d.damage, direct=True)

    def _damage_bonus(self, attacker: Agent, raw: float, dtype: int) -> float:
        """ModifyDamage: a flat or percentage addition to one damage type, and what an
        ImprovedSciCast adds to magic (`C_MagicDamageBonusStatus`). A `Reflected` damage
        gets none: it is a copy of one that has it."""
        if dtype & DT_REFLECTED:
            return raw
        for mask, amount, percentage in attacker.damage_bonus:
            if mask and (dtype & mask) != mask:
                continue
            raw = raw * (1.0 + amount / 100.0) if percentage else raw + amount
        if attacker.buffs and dtype & DT_MAGICAL:
            raw *= attacker.buff_fold("magic_damage")[0]
        return max(0.0, raw)

    def heal(self, ag: Agent, amount: float, team: int | None = None) -> float:
        """Heal a unit up to its ceiling. Returns what was actually restored.

        Under AntiHeal (`C_AntiHealStatus.OnDamage`) the heal becomes Magical
        damage: the whole amount, not what was missing, less the resistance.
        Regeneration writes the health itself and is no heal, so it does not
        come through here (`step`)."""
        if ag.has("anti_heal"):
            if ag.invulnerable:
                return 0.0
            dealt = apply_damage(max(0.0, amount), ag.armor, ag.resistance, magical=True)
            self.lose(ag, dealt)
            return 0.0
        missing = ag.max_hp - ag.hp
        healed = min(max(0.0, amount), missing)
        ag.hp = ag.max_hp if healed == missing else ag.hp + healed
        if team is not None:
            self.healing_done[team] += healed
        return healed

    def before_heal(self, ag: Agent, target: Agent) -> None:
        """`C_CSHealManaSkill` and `C_CSHealPurifySkill.OnCasted`: what else the cast of
        a Medic does to the ally it is for. The cast counts as made before the heal
        lands (`C_Action.EndAttackAnimation`), so an AntiHeal is gone by then."""
        most = target.spec.mana
        for value, percentage in ag.heal_mana:
            if target.mana < most:
                target.mana = min(most, target.mana + (value / 100.0 * most if percentage else value))
        if ag.heal_purges:
            self.cleanse(target)

    def before_plague(self, ag: Agent, foe: Agent) -> None:
        """The same two on a Medic with PlagueAntiHeal (`IPlagueable`): CSHealMana takes
        its mana from the enemy, and CSHealPurify cleanses the Medic itself."""
        for value, percentage in ag.heal_mana:
            foe.mana = max(0.0, foe.mana - (value / 100.0 * foe.spec.mana if percentage else value))
        if ag.heal_purges:
            self.cleanse(ag)

    def wither(self, foe: Agent, amount: float) -> None:
        """Overheal with PlagueAntiHeal (`M_MaxHealthCompositeStatus`): a Negative
        status for good that takes `amount` more from the maximum with each cast. The
        health itself stays as it is, and the maximum never goes under 1."""
        if not self.resists(foe, Q_NEGATIVE):
            foe.max_loss += amount

    @staticmethod
    def overheal(ag: Agent, rest: float) -> None:
        """What nobody needed of a heal goes on top of the shield of the ally it was
        for. The shield has no limit, in size or in time."""
        if ag.overheal is None:
            ag.overheal, ag.overheal_first = 0.0, ag.shield is None
        ag.overheal += rest

    def push(self, ag: Agent, from_x: float, from_y: float,
             speed: float, accel: float) -> None:
        """Knock a unit directly away from a point, at `speed` and slowing
        down by `accel`, which is negative (`step` moves it). One that is
        thrown flies on."""
        if not ag.flung:
            ag.knockback = pushed_from(ag, from_x, from_y, speed, accel)

    def push_away(self, new: Agent) -> None:
        """`TeamExtensions.PushBack`: a unit that has just come out pushes away
        everybody it touches, first of its own side and then of the other. One on
        the very same point goes in a random direction (`UnitExtensions.PushBack`)."""
        speed, slow = LANDING_PUSH
        for own in (True, False):
            for o in self.agents:
                if (o is new or (o.team == new.team) != own or not o.stands
                        or not near(new, o, new.spec.body + o.spec.body)):
                    continue
                x, y = new.pos
                if near(new, o, SAME_PLACE):
                    x += 0.5 - self.rng.random()
                    y += 0.5 - self.rng.random()
                self.push(o, x, y, speed, slow * o.sustain)

    @staticmethod
    def can_answer(ag: Agent, act: Action) -> bool:
        """What a Dodge and a blink ask of a unit when a blow comes: that it can act
        and cast, with the cooldown over and the mana there. One that is being
        pushed is Disabled."""
        return (ag.hp > 0.0 and act.cooldown_left <= 0.0 and ag.can_pay(act.mana_cost)
                and not ag.has("stun") and not ag.spawning and not ag.swallowed
                and ag.knockback is None and not ag.cant_cast)

    def try_blink(self, ag: Agent, act: Action) -> None:
        """`C_BlinkAwaySkill.TryBlink`: the unit will blink as soon as its tree comes
        to it."""
        if self.can_answer(ag, act):
            act.struck = True

    def jump_back(self, ag: Agent, act: Action) -> None:
        """`C_DodgeSkill.StartExecution`: away from the nearest enemy, whoever struck,
        and Sustain does not shorten it. It pays there and then."""
        act.struck = False
        self.push(ag, act.aim.x, act.aim.y, JUMP_BACK_SPEED, JUMP_BACK_ACCEL)
        act.cooldown_left = act.cooldown
        ag.mana = max(0.0, ag.mana - act.mana_cost)
        self.casts[act.name] = self.casts.get(act.name, 0) + 1
        if ag.on_cast:
            from .mutations import fire_on_cast
            fire_on_cast(self, ag, act)

    def blink_place(self, ag: Agent, onto: bool) -> tuple[float, float]:
        """`GetTargetPosition`. A Mushroom goes to the farthest enemy, onto it. The
        others go to the nearest place that is out of reach of every enemy by their
        own range (`DistanceUtils.GetSafePosition`), and if that is where they are,
        or there is none, to anywhere in the room."""
        foes = [o for o in self.agents if onto and o.team != ag.team and o.alive]
        if foes:
            return max(foes, key=lambda o: (o.x - ag.x) ** 2 + (o.y - ag.y) ** 2).pos
        body, reach = ag.spec.body, ag.reach
        place = closest_cell(ROOM, ag.x, ag.y, lambda px, py: all(
            o is ag or not o.stands or o.flung or (o.x - px) ** 2 + (o.y - py) ** 2
            > (body + (o.spec.body if o.team == ag.team else reach)) ** 2
            for o in self.agents))
        if place != ag.pos:
            return place
        across = self.rng.random()
        return self.free_place(ag, *anywhere(across, self.rng.random()))

    def _pulse(self, pulse: Pulse) -> None:
        """`C_BlinkAwaySkill.Addon.OnApply`, also when the unit is dead by now: the
        enemies around where it was are stunned, those in the air too.

        `C_MushroomBlinkSkill.Addon.OnApply`: the units of its own side that touch it
        are pushed away, then the enemies around, who first take its attack's damage
        as Magical, without a crit. Two that stand on one another part in a random
        direction (`UnitExtensions.PushBack`)."""
        ag, body = pulse.by, pulse.by.spec.body
        if not pulse.pushes:
            for o in self.agents:
                if (o.team != ag.team and o.present
                        and near(pulse, o, pulse.radius + body + o.spec.body / 2)):
                    self.afflict(o, "stun", pulse.duration)
            return
        damage = ag.damage * ag.fury_mult
        speed, slow = PULSE_PUSH
        for own, radius in ((True, body), (False, pulse.radius)):
            for o in list(self.agents):
                if (o is ag or (o.team == ag.team) != own or not o.living or o.inert
                        or not near(ag, o, radius + body + o.spec.body / 2)):
                    continue
                if not own:
                    self.hit(ag.team, o, damage, magical=True, attacker=ag)
                x, y = ag.pos
                if near(ag, o, SAME_PLACE):
                    x += 0.5 - self.rng.random()
                    y += 0.5 - self.rng.random()
                self.push(o, x, y, speed, slow * o.sustain)

    def add_buff(self, ag: Agent, duration: float, armor_pct: float = 0.0,
                 speed_flat: float = 0.0, armor_flat: float = 0.0,
                 attack_speed_pct: float = 0.0, source: int = -1,
                 stack: int = STACK_CREATE_NEW) -> bool:
        stats = tuple((n, v, p) for n, v, p in (
            ("armor", armor_pct, True), ("armor", armor_flat, False),
            ("speed", speed_flat, False), ("attack_speed", attack_speed_pct, True),
        ) if v)
        return self.add_stat_buff(ag, duration, stats, source=source, stack=stack)

    def source_key(self, agent: Agent, hook: int, k: int) -> int:
        """A status's `reference` as one number both engines build alike: the
        unit's index, which of its passive lists (1 on-attack, 2 on-cast, 3
        on-death, 4 spirit link, 5 on-damaged) and the passive's place in it.
        0 is a cast (`cast_key`)."""
        return self.agents.index(agent) * 128 + hook * 16 + k

    def passive_key(self, agent: Agent, hook: int, k: int, p: dict) -> int:
        """`M_PassiveSkill.sourceMutation`, or the skill itself without one.

        The game looks for a running status by this reference. A mutation is one
        model for the whole side, so all the units that carry it share the status
        a target holds. A skill of the unit's own is a reference of its own."""
        place = p.get(MUTATION_PLACE, 0)
        if place:
            return MUTATION_KEYS + agent.team * MUTATION_SIDE + place
        return self.source_key(agent, hook, k)

    def cast_key(self, agent: Agent, action) -> int:
        """The reference of a cast's status: the caster's skill."""
        k = next((k for k, a in enumerate(agent.actions) if a is action), 15)
        return self.source_key(agent, 0, k)

    def holds(self, ag: Agent, source: int) -> bool:
        """Is a status from `source` still running on `ag`?"""
        return any(b.source == source and b.remaining > 0.0 for b in ag.buffs)

    def add_stat_buff(self, ag: Agent, duration: float, stats,
                      mechanic: bool = False, source: int = -1,
                      stack: int = STACK_CREATE_NEW) -> bool:
        """A timed `M_StatBonusStatus`: (stat, amount, percentage) triples.

        A Health bonus keeps the unit's share of health, when it lands and
        when it ends (`Agent.follow_max`): `C_StatBonusStatus.ApplyStatus` is
        the one caller of `CS_Units.AddStat` and `AddStatMult`, and both keep
        `health / totalMaxHealth`. A unit at half health given +200 Health
        gains 100 hp; one at full health gains all 200.

        `C_StatBonusStatus.Qualify` makes it Positive for a value above 0 and
        Negative below, with Mechanics when `mechanic`; the unit's status
        evasions get their say before it lands (`resists`). A buff here can
        carry several stats, so it takes the bits of each.

        `source` and `stack` are the stack rule (`stack_behaviour`): with a
        buff from the same source still running, None adds nothing and
        ProlongDuration raises its time left. `C_Status.Activate` asks for the
        confirmation before it looks at the time, so status evasion rolls for a
        status that is prolonged too, and turns the new time away.

        Returns what `Activate` does: False when the status was turned away.
        """
        stats = tuple(stats)
        if duration <= 0.0 or not stats:
            return True
        running = None
        if source >= 0 and stack != STACK_CREATE_NEW:
            running = next((b for b in ag.buffs
                            if b.source == source and b.remaining > 0.0), None)
            if running is not None and stack == STACK_NONE:
                return True
        q = quality(stats if running is None else running.stats)
        if self.resists(ag, q | (Q_MECHANICS if mechanic else 0)):
            return False
        if running is not None:
            running.remaining = max(running.remaining, duration)
        else:
            ag.gain_buff(Buff(remaining=duration, stats=stats, source=source))
        return True

    def resists(self, ag: Agent, qualification: int) -> bool:
        """`C_StatusEvasionSkill.OnStatusConfirm`, once per source, as a status
        is about to land on `ag`.

        `Init` builds the skill's mask from its row: `clearNegative` turns
        Negative away, `clearPositive` Positive. A status carrying Mechanics
        is never turned away, nor one whose bits miss the mask; otherwise
        `PseudoRandom.Get(chance)` (taken as a uniform draw,
        `pseudo_random_is_uniform`) rejects it. The first source that rejects
        it settles it: the next one sees `confirm` already false.
        """
        if qualification & Q_MECHANICS or not ag.status_evasions:
            return False
        for chance, mask in ag.status_evasions:
            if not mask & qualification:
                continue
            if self.rng.random() * 100.0 < chance:
                return True
        return False

    def afflict(self, ag: Agent, status: str, seconds: float) -> None:
        """A control status on `ag` (stun, silence, panic): each is Negative
        (`C_StunStatus`, `C_SilentStatus`, `C_FearStatus` qualify as 2), so
        the unit's status evasions get their roll first."""
        if seconds <= 0.0:
            return
        if self.resists(ag, Q_NEGATIVE):
            return
        ag.apply_status(status, seconds)

    # -- the Monks' link ---------------------------------------------------
    def group_links(self) -> None:
        """`C_SpiritLinkCSGroup.Update`: three Monks that could cast do it together,
        and which units they will link is settled now.

        The Monk with the smallest x + y leads, and the two nearest to it go with it.
        Up to `additional allied units` of the others join them, one after another,
        each time the one that stands nearest to any that is in. Until the side's
        first link the Monks that can not cast yet go before the others. The units
        that these are still linked to join on top of that number. A unit is in one
        group at a time, and is free again once the link is made. The game looks at
        those still linked every 0.1 s, here it is every tick."""
        self.leave_broken_links()
        for g in self.link_groups:
            self._keep_related(g)
        for team in (0, 1):
            ready, late, others = [], [], []
            for o in self.agents:
                if o.team != team or o.link_busy:
                    continue
                act = link_action(o)
                if act is None:
                    if o.present:
                        others.append(o)
                elif self._link_ready(o, act):
                    ready.append(o)
                elif self.no_link_yet[team] and o.present and o.link is None:
                    late.append(o)
            if len(ready) < LINK_GROUP:
                continue
            most = int(link_action(ready[0]).params.get("additional allied units") or 0)
            lead = min(ready, key=lambda o: o.x + o.y)
            ready.sort(key=lambda o: (o.x - lead.x) ** 2 + (o.y - lead.y) ** 2)
            while len(ready) >= LINK_GROUP:
                three, ready = ready[:LINK_GROUP], ready[LINK_GROUP:]
                group = LinkGroup(units=list(three))
                self.link_groups.append(group)
                for m in three:
                    m.link_group = group
                    link_action(m).broken_off = False
                if len(ready) < LINK_GROUP:
                    # One or two are left over: they are units like the others.
                    spare = (len(ready) if self.no_link_yet[team] else
                             max(0, most - LINK_GROUP - len(others) - len(late)))
                    late, ready = late + ready[:spare], ready[spare:]
                n = min(most, len(late))
                group.units += reversed(late[:n])
                late = late[n:]
                self._join_nearest(group.units, others, most - n)
                for m in group.units:
                    m.link_busy = True
                for m in group.units:
                    for o in m.link.members if m.link is not None else ():
                        if o.living and not o.link_busy:
                            o.link_busy = True
                            group.related.append(o)
                ready, late, others = ([o for o in some if not o.link_busy]
                                       for some in (ready, late, others))

    @staticmethod
    def _join_nearest(units: list[Agent], others: list[Agent], n: int) -> None:
        """Move `n` of the others to `units`, the nearest to any of those first."""
        far = [math.inf] * len(others)
        seen = 0
        for _ in range(min(n, len(others))):
            for k, o in enumerate(others):
                for m in units[seen:]:
                    far[k] = min(far[k], (o.x - m.x) ** 2 + (o.y - m.y) ** 2)
            seen = len(units)
            k = min(range(len(others)), key=far.__getitem__)
            far.pop(k)
            units.append(others.pop(k))

    @staticmethod
    def _link_ready(ag: Agent, act: Action) -> bool:
        """`C_SpiritLinkCSGroup.IsReadyToCast`. A Monk whose last cast is not over
        yet is not ready, even if MultiCast gave it its cooldown back."""
        return (ag.present and not act.casting and act.cooldown_left <= 0.0
                and not (ag.spawning or ag.has("stun") or ag.cant_cast)
                and ag.can_pay(act.mana_cost))

    @staticmethod
    def _keep_related(group: LinkGroup) -> None:
        """Those that died or whose link ended are free again."""
        for m in group.related:
            if not m.living or m.link is None:
                m.link_busy = False
        group.related = [m for m in group.related if m.link_busy]

    def leave_broken_links(self) -> None:
        """`C_SpiritLinkCSkill.OnAbort`: a Monk that died or whose cast was broken off
        leaves its group. The rest go on while there is a Monk among them. When there
        is none the group is over, and the game forgets to free the units that were
        in it for an earlier link: no Monk links those again."""
        for ag in self.agents:
            group = ag.link_group
            if group is None or ag.living and not link_action(ag).broken_off:
                continue
            ag.link_group, ag.link_busy = None, False
            if group.linked:
                continue
            group.units = [m for m in group.units if m is not ag]
            if not any(link_action(m) for m in group.units):
                for m in group.units:
                    m.link_busy = False
                self.link_groups = [g for g in self.link_groups if g is not group]

    def cast_link(self, ag: Agent, act: Action) -> None:
        """`C_SpiritLinkCSGroup.Cast`: the first Monk of a group whose cast lands links
        its units, and the casts of the other two do nothing. The mutations of the
        cast come just before the link (`OnSkillCasted`)."""
        self.leave_broken_links()
        self.no_link_yet[ag.team] = False
        group = ag.link_group
        if group is None:
            return
        if not group.linked:
            duration = float(act.params.get("duration") or 0)
            self._keep_related(group)
            self._link_addons(ag, group.units + group.related, duration)
            self._keep_related(group)
            units = [m for m in group.units + group.related if m.present]
            self.link_units(units, duration, float(act.params.get("share percent") or 0),
                            float(act.params.get(LINK_THRESHOLD) or 0))
            for m in group.units + group.related:
                if m.link_group is None:
                    m.link_busy = False
            group.linked = True
            self.link_groups = [g for g in self.link_groups if g is not group]
        ag.link_group, ag.link_busy = None, False

    @staticmethod
    def link_units(units: list[Agent], duration: float, share_pct: float,
                   threshold: float = 0.0) -> None:
        for m in units:
            m.link = SpiritLink(duration, share_pct, units, threshold)

    def _link_addons(self, ag: Agent, members: list[Agent], duration: float) -> None:
        """What CSLinkStatBonus and CSLinkDamage add to the cast of `ag`."""
        # `C_CSLinkStatBonusSkill.OnCasted`: the targets whose class matches
        # `targetClass`, for the class skill's own duration.
        if ag.cs_link_bonus:
            from .mutations import status_stats
            from .unit_skills import str_param
            for k, p in enumerate(ag.cs_link_bonus):
                want = str_param(p, "targetClass", "TargetClass")
                stats = status_stats(p)
                for m in members:
                    if m.spec.cls == want and m.living:
                        self.add_stat_buff(m, duration, stats,
                                           source=self.passive_key(ag, 4, k, p),
                                           stack=STACK_PROLONG)
        # `C_CSLinkDamageSkill.OnCasted`: every enemy near one of the targets takes
        # the damage once, from the caster. A target that died since still counts.
        for damage, radius in ag.cs_link_damage:
            foes = [o for o in reversed(self.agents) if o.team != ag.team]
            for m in members if len(members) > 1 else ():
                reach = radius + m.spec.body
                far = []
                for o in foes:
                    if not o.alive:
                        continue
                    if near(m, o, reach + o.spec.body / 2):
                        self.hit(ag.team, o, damage, magical=True, attacker=ag)
                    else:
                        far.append(o)
                foes = far

    def share_out(self, tgt: Agent, dealt: float) -> float:
        """`C_SpiritLinkStatus.OnDamage`: the units linked to `tgt` take a share of its
        damage in equal parts, but none goes below the threshold for it. What one can
        not take goes to the rest, and what nobody can stays with `tgt`. Returns what
        they took. The parts are Direct damage, which sets off no other link."""
        link = tgt.link
        rest, given = dealt * link.share_pct / 100.0, 0.0
        if any(m.takes_for_link is not None for m in link.members if m is not tgt):
            return self.share_apart(tgt, rest)
        room = [0.0 if m is tgt or not m.living else
                m.hp - m.max_hp * link.threshold / 100.0 for m in link.members]
        parts = [0.0] * len(room)
        while rest > LINK_LEAST and (takers := sum(r > 0.0 for r in room)):
            each = rest / takers
            for k, r in enumerate(room):
                if r > 0.0:
                    part = min(each, r)
                    parts[k] += part
                    given += part
                    rest -= part
                    room[k] = r - each
        for m, part in zip(link.members, parts, strict=True):
            self._take_share(m, part)
        return given

    def _take_share(self, m: Agent, part: float) -> None:
        if part > 0.0 and m.living and not m.invulnerable and not self.slips(m):
            self.lose(m, part, direct=True)

    def share_apart(self, tgt: Agent, rest: float) -> float:
        """`C_SeparatedSpiritLinkStatus.OnDamage` (347), while a Tank other than `tgt`
        is in the link: the Tanks take their part of `rest` and the others split what
        is left, with no threshold for anybody. The part of one that has died since
        is lost."""
        others = [m for m in tgt.link.members if m is not tgt]
        tanks = [m for m in others if m.takes_for_link is not None]
        theirs = tanks[0].takes_for_link
        for m in others:
            if m.takes_for_link is not None:
                self._take_share(m, rest * theirs / len(tanks))
            else:
                self._take_share(m, rest * (1.0 - theirs) / (len(others) - len(tanks)))
        return rest

    def start_spawn(self, new: Agent, seconds: float) -> None:
        start_spawn(new, seconds, self.dt)

    def summon(self, ag: Agent, cls: str, level: int, spawn: float = 0.0,
               at: tuple[float, float] | None = None,
               temporary: bool = False) -> Agent | None:
        """Put a unit next to `ag`, or `at` a point; it takes `spawn` seconds to
        appear. A `temporary` one does not keep its side in the fight."""
        new = summoned_agent(self.tables, ag, cls, level, temporary)
        if new is None:
            return None
        r = new.spec.radius
        new.x, new.y = at or (ag.x + self.rng.uniform(-r, r), ag.y + self.rng.uniform(-r, r))
        self.start_spawn(new, spawn)
        # `SubscribeUnits`: a unit that joins after a threshold gets the status
        # when it arrives.
        if self.fury_on:
            new.fury_due = self.tick_count + self.fury_period
        if self.dying_on:
            new.dying_due = self.tick_count + self.dying_period
        self._init_agent(new)
        self.agents.append(new)
        for seconds in new.fears:
            self.frighten(new, seconds)
        return new

    def turn_into(self, ag: Agent, cls: str, level: int, amount: int) -> None:
        """`C_TransformAfterDeathSkill`: one new unit stands where the dead one
        fell. Of several each stands somewhere around it and pushes away whoever
        it touches."""
        for _ in range(amount):
            new = self.summon(ag, cls, level, at=ag.pos)
            if new is None or amount == 1:
                continue
            r = ag.spec.body - new.spec.body / 2
            new.x += self.rng.uniform(-r, r)
            new.y += self.rng.uniform(-r, r)
            self.push_away(new)

    def frighten(self, ag: Agent, seconds: float) -> None:
        """`C_FearTentacleSkill.BeforeFight`, which a unit that joins a fight runs as
        it is created, before its spawn clip: one enemy, any of them and however
        far, is afraid."""
        foes = [o for o in self.agents if o.team != ag.team and o.alive]
        if foes:
            self.afflict(self.rng.choice(foes), "panic", seconds)

    def lay_mine(self, ag: Agent, radius: float, damage: float, by: Agent) -> None:
        """`M_ExplodeAfterDeathStatus`, from `C_MineSweeperSkill.OnDamageCreated`: a
        Negative status with no end. A unit has one, and it stays the first one's."""
        if not self.resists(ag, Q_NEGATIVE) and ag.mine is None:
            ag.mine = radius, damage, by

    def blow_up(self, mine: Mine) -> None:
        """`C_ExplodeAfterDeathStatus.Addon.OnApply`: Magical damage, without a crit,
        to every unit of the dead one's side around where it fell. It is the damage
        of the unit that laid the mine, which may be dead by now."""
        ag = mine.unit
        for o in reversed(self.agents):
            if (o.team == ag.team and o.alive
                    and near(mine, o, mine.radius + ag.spec.body + o.spec.body / 2)):
                self.hit(mine.by.team, o, mine.damage, magical=True, attacker=mine.by)

    def absorb(self, caster: Agent, action) -> None:
        """Novicator, `C_AbsorbingSummonCSGroup` (mutation 306).

        One Novice opens a pool (`AbsorbingCircleStrategy`, one unit) and every
        other Novice of its side that can still act walks in and is absorbed
        (`InProgress`: health above 0, none of Dead, Hidden, Disabled, Spawning,
        DeSpawning, Stunned, Unrendered or TurnedOff, and not Fearful,
        Catatonic, Taunted, Silent, Resurrecting or Hexed). Here the merge is
        instant (no walk to the pool); the MegaNovice then takes its spawn time.

        `OnSummoned` throws away the MegaNovice's own table numbers: health is
        its health bonus plus the sum of the absorbed units' health, maximum
        health the sum of their total maximums, mana likewise, damage and armour
        the sums of their base values, experience 0 out of infinity. Its attack
        speed, range, speed, size and StatusEvasion stay its own.
        """
        if self.tables is None:
            return
        from .data import units_by_class
        ubc = units_by_class(self.tables)
        cls = str(action.params.get("summonClass") or "MegaNovice")
        level = int(action.params.get("unit level") or 1)
        if cls not in ubc:
            return
        members = [o for o in self.agents
                   if o.team == caster.team and o.spec.cls == caster.spec.cls and o.alive
                   and not (o.spawning or o.has("stun") or o.cant_cast)]
        if caster not in members:
            return
        base = build_unit(ubc, cls, level, name=f"{cls}(summon)", **body_of(self.tables, cls))
        spec = dataclasses.replace(
            base,
            health=sum(o.max_hp for o in members),
            damage=sum(o.spec.damage for o in members),
            armor=sum(o.spec.armor for o in members),
            mana=sum(o.spec.mana for o in members),
        )
        hp = sum(o.hp for o in members)
        # The summon bonus on top of the sums; when the game's status lands
        # against `OnSummoned` replacing the numbers was not read.
        boosted = summon_bonus(caster, spec)
        if spec.health > 0.0:
            hp *= boosted.health / spec.health
        spec = boosted
        new = Agent(spec=spec, team=caster.team,
                    x=caster.x + self.rng.uniform(-spec.radius, spec.radius),
                    y=caster.y + self.rng.uniform(-spec.radius, spec.radius),
                    hp=hp, summoned=True)
        self.start_spawn(new, spawn_time(cls) / action.cast_speed)
        new.summon_bonus = list(caster.summon_bonus)
        new.summon_swaps, new.sci_magic = caster.summon_swaps, caster.sci_magic
        new.summon_evasions = caster.summon_evasions
        new.evasions = list(caster.summon_evasions)
        new.mana = sum(o.mana for o in members)
        new.actions = build_actions(spec, None)
        if self.fury_on:
            new.fury_due = self.tick_count + self.fury_period
        if self.dying_on:
            new.dying_due = self.tick_count + self.dying_period
        self._init_agent(new)
        for o in members:
            o.absorbed = True
            o.target = None
            o.vx = o.vy = 0.0
        new.absorbing = members
        self.agents.append(new)

    def group_tanks(self) -> None:
        """`C_TankCSGroup.Update`: three Tanks near one another cast together.

        Each Tank that could cast (mana, cooldown, an enemy within 70) is asked in
        turn, from the last of its side to the first, and leaves the list as it is
        asked. The others are tried from the nearest to it on, once each, and
        join if they stand within 32 of one that has joined, until there are three.
        The three stay a group until one of them has cast (`leave_tank_group`).
        With Mass Taunt all that are ready are one group, from three up, wherever
        they stand."""
        for team in (0, 1):
            ready = [a for a in self.agents if a.team == team and self._tank_ready(a)]
            if len(ready) >= TANK_GROUP and tank_action(ready[0]).mass_taunt:
                self.tank_groups += 1
                for o in ready:
                    o.tank_group = self.tank_groups
                continue
            while len(ready) >= TANK_GROUP:
                first = ready.pop()
                if first.tank_group:
                    continue
                group = [first]
                for o in sorted(ready, key=lambda o: (o.x - first.x) ** 2 + (o.y - first.y) ** 2):
                    if not o.tank_group and any(
                            near(m, o, TANK_SPACING + m.spec.body + o.spec.body / 2)
                            for m in group):
                        group.append(o)
                        if len(group) == TANK_GROUP:
                            break
                if len(group) == TANK_GROUP:
                    self.tank_groups += 1
                    for o in group:
                        o.tank_group = self.tank_groups

    # -- summoning circles -------------------------------------------------
    def group_circles(self) -> None:
        """`C_CSGroup.Update` with a `CircleStrategy`: three Cultists, or three
        Scientists, share one summon.

        All of a side that could cast are split into threes, those that stand
        together first. Each three get a circle where they stand: its middle at
        least 48 from every other, with a place for each, 24 from the middle and
        120 degrees apart (`_circle_places`). They walk there and cast once all
        are in place (`start_circle`). Without room there is no circle, and it is
        tried again on the next tick.

        The units of a `GROUP_SUMMONS` skill cast where they stand
        (`_group_in_order`)."""
        for c in self.circles:
            if not c.broken and not any(m.living for m in c.members):
                self.break_circle(c)
        for team in (0, 1):
            for skill in SUMMONS:
                ready = [a for a in self.agents if a.team == team
                         and self._circle_ready(a, skill)]
                if len(ready) < CIRCLE:
                    continue
                made = []
                for three in self._split_in_threes(ready):
                    middle = self._circle_middle(sum(a.x for a in three) / CIRCLE,
                                                 sum(a.y for a in three) / CIRCLE)
                    if middle is None:
                        break
                    made.append(Circle(skill, *middle, members=three))
                    self.circles.append(made[-1])
                for c in made:
                    if self._circle_places(c):
                        for m in c.members:
                            m.circle = c
                    else:
                        c.broken = True
            for skill in GROUP_SUMMONS:
                self._group_in_order(team, skill)

    def _group_in_order(self, team: int, skill: str) -> None:
        """`SimpleStrategy.CreateSubgroups`: the units that could cast make full
        groups in the order they are listed. The summon is to appear on the right of
        the first of the group, two `pixelSize` from where that one stands now."""
        ready = [a for a in self.agents if a.team == team and self._circle_ready(a, skill)]
        if not ready:
            return
        size = next(x for x in ready[0].actions if x.name == skill).group
        for k in range(0, len(ready) - size + 1, size):
            group = ready[k:k + size]
            at = ROOM.clamp_world(group[0].x + 2.0 * group[0].spec.body, group[0].y)
            self.circles.append(Circle(skill, *at, members=group))
            for m in group:
                m.circle = self.circles[-1]

    @staticmethod
    def _circle_ready(ag: Agent, skill: str) -> bool:
        """`IsUnitValidForSubgroup` and `IsReadyToCast`."""
        if not ag.alive or ag.circle is not None:
            return False
        act = next((x for x in ag.actions if x.name == skill), None)
        return (act is not None and not act.casting and act.cooldown_left <= 0.0
                and not (ag.spawning or ag.has("stun") or ag.cant_cast)
                and ag.can_pay(act.mana_cost))

    @staticmethod
    def _split_in_threes(units: list[Agent]) -> list[list[Agent]]:
        """`GroupSplit`: threes whose members stand near their middle, the worst
        of them as near as can be. The game looks for them with a random swarm;
        here every unit in turn starts the first three with the two nearest to
        it, the tightest three that is left follows, and the best split wins."""
        def three_of(k: int, left: list[int]) -> tuple[float, list[int]]:
            a = units[k]
            near_first = sorted((j for j in left if j != k),
                                key=lambda j: (units[j].x - a.x) ** 2 + (units[j].y - a.y) ** 2)
            three = [k] + near_first[:CIRCLE - 1]
            x = sum(units[j].x for j in three) / CIRCLE
            y = sum(units[j].y for j in three) / CIRCLE
            return max((units[j].x - x) ** 2 + (units[j].y - y) ** 2 for j in three), three

        best, most, total = [], math.inf, math.inf
        for first in range(len(units)):
            left, split, widths = list(range(len(units))), [], []
            while len(left) >= CIRCLE:
                width, three = (three_of(first, left) if not split else
                                min((three_of(k, left) for k in left), key=lambda t: t[0]))
                split.append(three)
                widths.append(width)
                left = [k for k in left if k not in three]
            # The same split comes back in another order, and is no better.
            wide, both = max(widths), sum(widths)
            if wide < most - NEARER or (wide < most + NEARER and both < total - NEARER):
                best, most, total = split, wide, both
            if len(units) == CIRCLE:
                break
        return [[units[k] for k in three] for three in sorted(sorted(t) for t in best)]

    def _circle_middle(self, x: float, y: float) -> tuple[float, float] | None:
        """`C_Grid.GetClosestCell` on cells of 12: the point itself if a circle
        fits there, else the middle of the nearest cell where one does."""
        w, h = ROOM_SIZE
        taken = [(c.x, c.y) for c in self.circles if c.skill in SUMMONS and (
            not c.broken or (
                c.skill == "Scientist" and c.summon is not None and c.summon.alive))]

        def fits(px: float, py: float) -> bool:
            return (CIRCLE_RADIUS <= px <= w - CIRCLE_RADIUS
                    and CIRCLE_RADIUS <= py <= h - CIRCLE_RADIUS
                    and all((px - tx) ** 2 + (py - ty) ** 2 >= CIRCLE_APART ** 2
                            for tx, ty in taken))

        if fits(x, y):
            return x, y
        r0, c0 = int(y // PLACE_APART), int(x // PLACE_APART)
        best, best_key = None, None
        for r in range(int(h // PLACE_APART)):
            for c in range(int(w // PLACE_APART)):
                key = (max(abs(r - r0), abs(c - c0)), (r - r0) ** 2 + (c - c0) ** 2)
                if best_key is not None and key >= best_key:
                    continue
                px, py = (c + 0.5) * PLACE_APART, (r + 0.5) * PLACE_APART
                if fits(px, py):
                    best, best_key = (px, py), key
        return best

    def _circle_places(self, circle: Circle) -> bool:
        """`FindSubgroupPositions` and `SetSubgroupPositions`: the first of
        twelve rotations whose three places are free and inside the room, with a
        smaller circle if none is, down to half; then the way of dealing them out
        with the shortest longest walk. False if there is no room."""
        w, h = ROOM_SIZE
        taken = [p for c in self.circles if not c.broken for p in c.places]
        radius = CIRCLE_RADIUS
        while radius > CIRCLE_LEAST - NEARER:
            for turn in range(12):
                places = []
                for i in range(CIRCLE):
                    angle = math.radians((270 + 30 * turn + 120 * i) % 360)
                    places.append((circle.x + radius * math.cos(angle),
                                   circle.y + radius * math.sin(angle)))
                if all(PLACE_APART - NEARER <= px <= w - PLACE_APART + NEARER
                       and PLACE_APART - NEARER <= py <= h - PLACE_APART + NEARER
                       and all((px - tx) ** 2 + (py - ty) ** 2 >= PLACE_APART ** 2 - NEARER
                               for tx, ty in taken)
                       for px, py in places):
                    circle.places = self._deal_places(circle.members, places)
                    return True
            radius -= CIRCLE_RADIUS / 10
        return False

    @staticmethod
    def _deal_places(members: list[Agent], places: list) -> list:
        best, least = None, math.inf
        for order in itertools.permutations(range(CIRCLE)):
            longest = max((m.x - places[k][0]) ** 2 + (m.y - places[k][1]) ** 2
                          for m, k in zip(members, order))
            if longest < least - NEARER:
                best, least = order, longest
        return [places[k] for k in best]

    @staticmethod
    def place_of(ag: Agent) -> tuple[float, float]:
        c = ag.circle
        return c.places[next(k for k, m in enumerate(c.members) if m is ag)]

    def set_out(self, ag: Agent) -> None:
        """`SetTarget`: the time from which the unit is late for its place."""
        if not ag.circle.places:
            self.stop_walking(ag)       # it is where it should be
            return
        x, y = self.place_of(ag)
        walk = math.hypot(ag.x - x, ag.y - y) / max(ag.speed, 1e-3)
        ag.late_at = self.tick_count + self.in_ticks(max(PLACE_LATE * walk, PLACE_LATE_LEAST))

    def at_place(self, ag: Agent, reach: float) -> bool:
        if not ag.circle.places:
            return True
        x, y = self.place_of(ag)
        return (ag.x - x) ** 2 + (ag.y - y) ** 2 <= reach * reach

    def circle_ready(self, circle: Circle) -> bool:
        """`IsSubgroupReady`: every one of it can act (`CantAct`) and is in place."""
        return all(m.alive and not m.has("stun") and self.at_place(m, PLACE_KEPT)
                   for m in circle.members)

    def in_circle(self, ag: Agent, act: Action) -> bool:
        """`InProgress`, which every tick decides whether the tree of the skill
        goes on. Until it starts, a circle breaks up when one of its units has
        died or no longer has the mana."""
        c = ag.circle
        if c is None:
            return act.channelling
        if c.started or all(m.living and m.can_pay(act.mana_cost) for m in c.members):
            return True
        self.break_circle(c)
        return False

    def start_circle(self, circle: Circle) -> None:
        """`Start`: as the first of the group casts, all pay and their cooldowns
        begin. Whoever casts later, or again after a stun, does it for free."""
        circle.started = True
        for m in circle.members:
            act = next(x for x in m.actions if x.name == circle.skill)
            m.mana = max(0.0, m.mana - act.mana_cost)
            act.cooldown_left = act.cooldown
            self.casts[act.name] = self.casts.get(act.name, 0) + 1
            if m.on_cast:
                from .mutations import fire_on_cast
                fire_on_cast(self, m, act)

    def still_channelling(self, ag: Agent) -> bool:
        """`IsStillChanneling`, asked by each member every tick. Cultists go on
        until the Tentacle dies, the others until their summon has appeared, and
        they hold it up while one of them is stunned or out of its place. A dead
        member ends either."""
        c = ag.circle
        if c is None:
            return False
        s = c.summon
        lasts = s is not None and s.alive and (c.skill == "Cultist" or s.spawning)
        if not lasts or not all(m.living for m in c.members):
            self.break_circle(c)
            return False
        s.held = c.skill != "Cultist" and not self.circle_ready(c)
        return True

    @staticmethod
    def break_circle(circle: Circle) -> None:
        """`DestroySubgroup`: its units are free. A Tentacle dies with it, and so
        does any other summon that has not appeared yet."""
        circle.broken = True
        for m in circle.members:
            m.circle = None
        s = circle.summon
        if s is not None and s.alive and (circle.skill == "Cultist" or s.spawning):
            s.hp = 0.0

    def _tank_ready(self, ag: Agent) -> bool:
        """`C_TankCSGroup.IsReadyToCast`, for a Tank that is in no group."""
        act = tank_action(ag)
        reach = MASS_TAUNT_RANGE if act is not None and act.mass_taunt else TANK_RANGE
        return (act is not None and ag.alive and not ag.tank_group
                and not ag.has("stun") and not ag.cant_cast
                and act.cooldown_left <= 0.0 and ag.can_pay(act.mana_cost)
                and any(o.team != ag.team and o.present
                        and near(ag, o, reach + ag.spec.body + o.spec.body / 2)
                        for o in self.agents))

    def leave_tank_group(self, ag: Agent) -> bool:
        """`C_TankCSGroup.Interacted`: the first Tank of a group whose cast lands
        ends the group, and the casts of the others do nothing. False if `ag` is in
        no group any more.

        With Mass Taunt every Tank of the side, whether it took part or not, goes
        on from the time this one has counted since its cast began, against a
        cooldown that has grown by the mutation's step."""
        group = ag.tank_group
        if not group:
            return False
        for o in self.agents:
            if o.tank_group == group:
                o.tank_group = 0
        lead = tank_action(ag)
        if lead.mass_taunt:
            since = lead.cooldown - lead.cooldown_left
            for o in self.agents:
                act = tank_action(o) if o.team == ag.team else None
                if act is not None:
                    act.cooldown += act.cooldown_step
                    act.cooldown_left = max(0.0, act.cooldown - since)
        return True

    def taunt(self, ag: Agent, duration: float, cast_range: float = TANK_RANGE,
              tank: bool = True) -> None:
        """`C_TankSkill.Interact`: every enemy within 90 drops its target, and for
        `duration` its default attack goes for `ag`, or for whoever else has it
        taunted, and it casts no skill. The status is Negative, and asks for the
        same 90 the other way round: the whole body counts for the unit it is on
        and half of it for `ag`.

        `C_CSTankMutation.OnTaunt` comes after, for every unit that was in reach,
        also one whose status evasion turned the taunt away.

        The taunt of a Panic (not `tank`) has neither: only the units it lands on
        drop their target, and of those the ones that nobody had taunted
        (`C_Action.AddPriorityTarget`)."""
        reach, own = cast_range + TAUNT_EXTRA, ag.spec.body
        hit = [o for o in self.agents if o.team != ag.team and o.present
               and near(ag, o, reach + own + o.spec.body / 2)]
        for o in hit:
            if tank:
                o.target = None
            if (self.resists(o, Q_NEGATIVE)
                    or not near(ag, o, reach + own / 2 + o.spec.body)):
                continue
            if not o.taunts and o.target is not ag:
                o.target = None
            o.taunts = [t for t in o.taunts if t[0] is not ag] + [(ag, duration)]
        if tank and ag.on_taunt:
            from .mutations import fire_on_taunt
            fire_on_taunt(self, ag, hit, duration)

    def _tick_taunts(self, ag: Agent) -> None:
        """`C_TauntedStatus.OnTimer`: a taunt ends with its time or its taunter, and
        the target goes with it."""
        left = [(o, run_down(s, self.dt)) for o, s in ag.taunts]
        ag.taunts = [(o, s) for o, s in left if s > 0.0 and o.living]
        if (ag.target is not None and any(o is ag.target for o, _ in left)
                and not any(o is ag.target for o, _ in ag.taunts)):
            ag.target = None

    def swallow(self, ag: Agent, prey: Agent) -> None:
        """`C_DevourSkill`, as the grab's first clip ends: the target is Hidden
        and Disabled. It does nothing, nobody goes for it and no area reaches
        it, and what it was casting is off. Its cooldowns, statuses and burns
        go on, and it still counts for its side."""
        ag.prey = prey
        prey.swallowed = True
        prey.vx = prey.vy = 0.0
        self.stop_walking(prey)
        prey.tree.reset()

    def let_out(self, ag: Agent) -> None:
        """`C_DevourSkill.OnAbort`: a Plant that is stopped, by a stun, a push,
        a panic or its death, gives back a unit that still lives. A living Plant
        puts it on the nearest path node where the two bodies are free of
        everybody's (`C_Grid.GetFreePosition`), a dead one leaves it where the
        Plant stood."""
        prey, ag.prey = ag.prey, None
        if not prey.swallowed or prey.hp <= 0.0:
            return
        prey.x, prey.y = ROOM.clamp_world(
            *(self.free_place(prey, ag.x, ag.y) if ag.hp > 0.0 else (ag.x, ag.y)),
            inset_of(prey.spec.size))
        prey.swallowed = False
        for act in prey.actions:
            act.followed_at = -2    # it looks for a new path at once

    def free_place(self, ag: Agent, x: float, y: float) -> tuple[float, float]:
        """`C_Grid.GetFreePosition`: the nearest place where a unit's body is
        free of everybody's."""
        return closest_cell(ROOM, x, y, lambda px, py: all(
            o is ag or not o.stands or o.flung
            or (o.x - px) ** 2 + (o.y - py) ** 2 > (ag.spec.body + o.spec.body) ** 2
            for o in self.agents))

    def catch(self, toss: Toss) -> None:
        """`C_TossSkill.OnTargetCaught`, at the event of the thrower's clip: the
        unit is off the ground and out of everybody's reach, and where it will
        be thrown is drawn."""
        toss.caught = True
        toss.unit.swallowed = toss.unit.aloft = True
        if toss.location == "Enemy":
            foes = [o for o in self.agents if o.team != toss.unit.team and o.living]
            pool = [o for o in foes if o.alive] or foes
            if pool:
                toss.foe = self.rng.choice(pool)
        elif toss.location == "RandomPlace":
            # `GetRandomPosition`: a cell of the layout, then a point of the cell.
            # `radius` is how far from the thrower it can be.
            col, row = (self.rng.choice(range(n)) for n in TOSS_ROOM)
            x = (col + self.rng.random()) * CELL
            y = (row + self.rng.random()) * CELL
            dx, dy = x - toss.by.x, y - toss.by.y
            share = min(1.0, toss.radius / max(math.hypot(dx, dy), 1e-3))
            toss.place = toss.by.x + dx * share, toss.by.y + dy * share

    def launch(self, toss: Toss) -> None:
        """`C_TossSkill.Interact`, as the thrower's first clip ends: the unit
        leaves its hand for where the enemy is now, or for the place drawn. It
        starts at 400 and slows down to a stop there.

        `C_SkeletonHandTossSkill` puts it at the other end of the room instead,
        at a random height."""
        by, unit = toss.by, toss.unit
        if toss.location == "Enemy" and (toss.foe is None or not toss.foe.alive):
            pool = [o for o in self.agents if o.team != unit.team and o.alive]
            if pool:
                toss.foe = self.rng.choice(pool)
            if toss.foe is None:
                self.drop(by)
                return
        by.toss = None
        toss.flying = True
        inset = inset_of(unit.spec.size)
        if toss.location == "PortalEffect":
            w, h = ROOM_SIZE
            side = 1.0 if by.x < w / 2 else -1.0
            up = PORTAL_SHARE * (2.0 * self.rng.random() - 1.0)
            unit.x, unit.y = ROOM.clamp_world(w * (0.5 + side * PORTAL_SHARE),
                                              h * (0.5 - up), inset)
            toss.lands_at = self.tick_count + self.in_ticks(PORTAL_WAIT)
            return
        x, y = toss.foe.pos if toss.location == "Enemy" else toss.place
        across, up = TOSS_HANDS.get(by.spec.attack.avatar, TOSS_HAND)
        unit.x, unit.y = ROOM.clamp_world(by.x + (across if x >= by.x else -across),
                                          by.y - up, inset)
        unit.swallowed = False
        dx, dy = x - unit.x, y - unit.y
        d = max(math.hypot(dx, dy), 1e-3)
        toss.dx, toss.dy = dx / d, dy / d
        toss.speed, toss.slow = TOSS_SPEED, TOSS_SLOW / d

    def fly_on(self, ag: Agent) -> None:
        """One tick of a throw (`C_Unit.ApplyFlyKnockback`). The unit moves once
        its "fly-in" clip is over. When it is slow enough, or at a wall, it comes
        down with its "fly-out" clip, whose event is its touching the ground, and
        slides on to a stop. Then it gets up in the nearest free place."""
        toss, dt, now = ag.thrown, self.dt, self.tick_count
        into, out, touch = flight_clips(ag.spec.attack.avatar)
        if toss.location == "PortalEffect":
            if not toss.ends_at:
                if now >= toss.lands_at:
                    ag.swallowed = ag.aloft = False
                    toss.ends_at = now + self.in_ticks(max(out, PORTAL_DOWN))
                    self.hit(toss.by.team, ag, toss.damage, magical=True, attacker=toss.by)
                return
        else:
            if not toss.moves_at:
                # The clip ends on the first tick past its length, and the unit
                # moves from the one after.
                toss.moves_at = now + int(into / dt + 1e-3) + 2
            if now < toss.moves_at:
                return
            if toss.speed > 0.0:
                nx, ny = ag.x + toss.dx * toss.speed * dt, ag.y + toss.dy * toss.speed * dt
                ag.x, ag.y = ROOM.clamp_world(nx, ny, inset_of(ag.spec.size))
                toss.speed -= toss.slow * dt
                if toss.speed <= NEARER or abs(ag.x - nx) > 1e-3 or abs(ag.y - ny) > 1e-3:
                    toss.speed = 0.0
            if not toss.ends_at:
                if toss.speed > TOSS_FALL + NEARER:
                    return
                toss.ends_at = now + self.in_ticks(out)
                toss.lands_at = now + self.in_ticks(touch) if touch >= 0.0 else toss.ends_at
            if ag.aloft and now >= toss.lands_at:
                self.land(ag)
        if toss.speed > 0.0 or now < toss.ends_at:
            return
        ag.x, ag.y = ROOM.clamp_world(*self.free_place(ag, ag.x, ag.y),
                                      inset_of(ag.spec.size))
        self.let_go(ag)

    def land(self, ag: Agent) -> None:
        """A thrown unit touches the ground. It can be hit from here on, and
        where it is now the blow falls a moment later."""
        ag.aloft = False
        toss = ag.thrown
        if toss.location == "Enemy":
            self.landings.append(Landing(self.tick_count + self.in_ticks(TOSS_BLOW), ag,
                                         ag.x, ag.y, toss.radius, toss.damage))

    def strike_random(self, ag: Agent, damage: float) -> None:
        """`C_RandomDamageSkill.OnSkillCasted`: one enemy, any of them and however
        far, takes Magical damage from the caster a moment later."""
        foes = [o for o in self.agents if o.team != ag.team and o.alive]
        if foes:
            self.strikes.append(Strike(self.tick_count + self.in_ticks(STRIKE_TIME),
                                       self.rng.choice(foes), ag, damage))

    def _blow(self, landing: Landing) -> None:
        """`C_TossSkill.Addon`: Magical damage, without a crit, to every enemy of
        the thrown unit around. It is that unit's damage: its own attack's, unless
        the row has a number."""
        ag, damage = landing.unit, landing.damage
        if damage < 0.0:
            damage = ag.damage * ag.fury_mult
        for o in reversed(self.agents):
            if (o.team != ag.team and o.alive
                    and near(landing, o, landing.radius + o.spec.body)):
                self.hit(ag.team, o, damage, magical=True, attacker=ag)

    def drop(self, ag: Agent) -> None:
        """`C_TossSkill.OnAbort`: a throw that is broken off before it is made
        leaves the unit where it stood."""
        toss, ag.toss = ag.toss, None
        if toss.unit.thrown is toss:
            if toss.caught:
                toss.unit.swallowed = toss.unit.aloft = False
            self.let_go(toss.unit)

    @staticmethod
    def let_go(ag: Agent) -> None:
        """A thrown unit is its own again."""
        ag.thrown = None
        for act in ag.actions:
            act.followed_at = -2    # it looks for a new path at once

    def break_apart(self) -> None:
        """`EnemyTeamDying` -> `BreakApart` -> `Unsummon` -> `OnSummonDeclined`:
        when the fight ends with a MegaNovice standing, it splits back into the
        units it absorbed. `afterFightHealth` is max(1, (health / healthMult -
        healthBonus) / count), and each unit gets that, capped at its own total
        maximum. The MegaNovice is unsummoned, not killed.

        Its Health buffs are the `healthMult` and `healthBonus` here: one that
        lands raises its health with the share it has (`Agent.follow_max`),
        and the split takes the bonus back out. The summon bonus is part of
        its spec and stays in, as it did before
        (`break_apart_keeps_summon_bonus`)."""
        for ag in self.agents:
            if not ag.absorbing or not ag.alive:
                continue
            mult, flat = ag.buff_fold("health")
            left = ag.hp / mult - flat * ag.spec.mult("health") if mult > 0.0 else ag.hp
            share = max(1.0, left / len(ag.absorbing))
            for k, o in enumerate(ag.absorbing):
                o.absorbed = False
                o.hp = min(share, o.max_hp)
                o.x, o.y = self._around(ag, k, len(ag.absorbing))
            ag.absorbing = []
            ag.corpse = True
            ag.unsummoned = True
            ag.death_handled = True

    def _around(self, centre: Agent, k: int, n: int) -> tuple[float, float]:
        """Where the k-th of n absorbed units comes out: on a ring of the
        MegaNovice's radius around it. `Unsummon` and `OnSummonDying` put each
        unit's view at a random offset around the summon with Unity's own
        generator, which no fight number depends on; an even ring keeps the
        fight's generator untouched in both engines."""
        a = 2.0 * math.pi * k / max(1, n)
        r = centre.spec.radius
        return ROOM.clamp_world(centre.x + r * math.cos(a), centre.y + r * math.sin(a))

    def eaters(self) -> list[Agent]:
        """`C_CasualitiesMutation.CountMatchingUnits`: the squad's living units and no
        summons. One that is part of a MegaNovice counts."""
        return [ag for ag in self.agents if ag.meal is not None and ag.hp > 0.0]

    def check_meal(self) -> None:
        """`C_CasualitiesMutation.OnUnitRemoved`, as a unit of the squad becomes a corpse:
        with enough of it lost and food for all who live, they eat, once a fight."""
        meal, squad = self.meal, self.eaters()
        n = len(squad)
        lost = meal.original - n
        if meal.percentage:
            lost = lost * 100 // max(1, meal.original)
        if n == 0 or lost < meal.lost or n > meal.feeds:
            return
        meal.fed = n
        for ag in squad:
            ag.eat()
        for stat in meal.stats:
            for ag in squad:
                self.add_stat_buff(ag, MEAL_DURATION, (stat,))

    def _process_deaths(self) -> None:
        """Fire on-death skills once per unit, then the on-death passives.

        Resurrection runs first: a unit that comes back never counts as dead,
        so nothing that keys off its death should have fired.

        A MegaNovice that dies takes its absorbed units with it
        (`OnSummonDying` sets each one's health to 0), and their deaths are
        handled in the same pass. The leeches on a unit hatch before anything
        else.
        """
        from .mutations import run_death_passives, try_resurrect
        from .unit_skills import run_death_effects
        again = True
        while again:
            again = False
            for ag in list(self.agents):
                if ag.death_handled or ag.hp > 0.0:
                    continue
                for d in ag.dots:
                    if d.eggs:
                        self.hatch(ag, d)
                if ag.prey is not None:
                    self.let_out(ag)
                if ag.toss is not None:
                    self.drop(ag)
                if ag.thrown is not None:
                    self.let_go(ag)
                    ag.aloft = False
                ag.swallowed = False
                if ag.resurrect is not None and try_resurrect(self, ag):
                    continue
                ag.death_handled = True
                if ag.mine is not None:
                    radius, damage, by = ag.mine
                    ag.mine = None
                    self.mines.append(Mine(self.tick_count + self.in_ticks(MINE_TIME), ag,
                                           ag.x, ag.y, radius, damage, by))
                if ag.meal is not None:
                    ag.meal.due.append(self.tick_count + self.in_ticks(death_time(ag.spec)))
                if ag.revival is not None:
                    self._fall(ag)
                if ag.absorbing:
                    for k, o in enumerate(ag.absorbing):
                        o.absorbed = False
                        o.hp = 0.0
                        o.x, o.y = self._around(ag, k, len(ag.absorbing))
                    ag.absorbing = []
                    again = True
                if ag.on_death:
                    run_death_effects(ag, self)
                if ag.on_death_passives:
                    run_death_passives(ag, self)

    def _step_projectiles(self, dt: float) -> None:
        still = []
        for p in self.projectiles:
            # One that will bounce flies on to where its target fell.
            if not p.target.present and not p.bounces:
                continue
            dx, dy = p.target.x - p.x, p.target.y - p.y
            d = math.hypot(dx, dy)
            travel = p.speed_now * dt
            p.age += dt
            if p.age >= p.ray if p.ray > 0.0 else d <= travel:
                onward = self._land(p)
                if onward is not None:
                    still.append(onward)
                continue
            if p.ray <= 0.0:
                p.x += dx / d * travel
                p.y += dy / d * travel
            still.append(p)
        self.projectiles = still

    def _land(self, p: Projectile) -> Projectile | None:
        """A shot arrives: its damage, its splash, and the shot that bounces on from
        there, if one does.

        `V_Projectile.DamageTarget` does nothing to a unit that has died or is in the
        air, but the shot still bounces off it. It does not bounce off one that evaded
        it or blocked it."""
        tgt = p.target
        if tgt.alive:
            voided = tgt.voided
            landed = self.hit(p.team, tgt, p.damage, magical=bool(p.dtype & DT_MAGICAL),
                              attacker=p.attacker, dtype=p.dtype)
            if p.splash is not None:
                self._splash(p.attacker, tgt, p.damage, p.splash)
            if not landed or tgt.voided > voided:
                return None
            if p.struck is not None:
                self.blind(p.attacker, tgt)     # a chain lightning strikes as the first does
        return self._bounce(p) if p.bounces > 0 else None

    def _bounce(self, p: Projectile) -> Projectile | None:
        """`RubberBulletAddon.Reflect`: a copy of the shot goes from its target to
        the nearest unit of the same side, however far, with a share of the damage
        before armour and resistance (a crit's included), and stops under 1. A ray's
        copy starts at three quarters of the time the ray has run."""
        tgt = p.target
        damage = self._damage_bonus(p.attacker, p.damage, p.dtype) * p.share
        if damage < 1.0:
            return None
        if p.struck is not None:
            p.struck.append(tgt)
        goal, least = None, math.inf
        for o in self.agents:
            if (o is tgt or o.team != tgt.team or not o.alive
                    or any(o is s for s in p.struck or ())):
                continue
            d = (o.x - tgt.x) ** 2 + (o.y - tgt.y) ** 2
            if d < least:
                goal, least = o, d
        if goal is None:
            return None
        return dataclasses.replace(
            p, x=tgt.x, y=tgt.y, target=goal, damage=damage, dtype=p.dtype | DT_REFLECTED,
            age=p.age * REBOUND_TIME, bounces=p.bounces - 1)

    # -- driving -----------------------------------------------------------
    def run(self) -> BattleResult:
        max_ticks = int(self.a.max_fight_seconds * self.a.tick_hz)
        while self.tick_count < max_ticks:
            # `C_Team.CheckDeath`: a side with nothing left but Temporary units
            # has lost, unless one of its own is coming back or an egg of its own
            # is in the air.
            alive = {t: sum(1 for a in self.agents if (a.counts or a.reviving) and a.team == t)
                     + sum(1 for x in self.eggs if x.owner.team == t)
                     for t in (0, 1)}
            if alive[0] == 0 or alive[1] == 0:
                winner = None if alive[0] == alive[1] else (0 if alive[0] else 1)
                return self._end(winner)
            self.step()
        return self._end(None)

    def _end(self, winner: int | None) -> BattleResult:
        # The fight waits for the dead to be corpses, and they still count.
        if self.meal is not None and not self.meal.fed and self.meal.due:
            self.check_meal()
        for ag in self.agents:
            # `C_Fight._Fight` waits for the dead to be corpses and for the effects,
            # so a unit that is coming back does.
            if ag.reviving:
                if ag.revival.corpse_at and ag.revival.cooldown_left > 0.0:
                    ag.revival.corpse_at = 0
                else:
                    if ag.revival.corpse_at:
                        ag.revival.corpse_at = 0
                        self._pay(ag, ag.revival, "Revival")
                    self._rise(ag)
            if ag.prey is not None:
                self.let_out(ag)
            if ag.toss is not None:
                self.drop(ag)
            if ag.flung:
                ag.swallowed = False
                self.let_go(ag)
            ag.aloft = False
            if ag.disguised:
                self.reveal(ag)
        self.break_apart()
        self.end_buffs()
        alive = {t: sum(1 for a in self.agents if a.alive and a.team == t) for t in (0, 1)}
        return self._result(winner, alive)

    def end_buffs(self) -> None:
        """The fight's buffs end with it. `C_Status.AfterFight` disposes every
        status whose `StatusScope` is not Permanent, and `Dispose` reaches
        `RemoveStatus` through `Deactivate`, so a Health bonus leaves as it
        does mid-fight, keeping the share (`Agent.follow_max`). Every unit
        then holds the health it walks out with, of its own maximum, and
        `Sim::end_buffs` does the same before the core hands health back."""
        for ag in self.agents:
            if ag.buffs:
                old = ag.max_hp
                ag.buffs = []
                ag.standing_buff = None
                ag.follow_max(old)

    def _result(self, winner, alive) -> BattleResult:
        return BattleResult(
            winner=winner, ticks=self.tick_count, seconds=self.tick_count * self.dt,
            survivors=alive, total_damage=dict(self.damage_done),
            healing=dict(self.healing_done), casts=dict(self.casts),
            fed=self.meal.fed if self.meal is not None else 0,
        )


def death_time(spec: UnitSpec) -> float:
    """Seconds from a unit's death until it is a corpse."""
    return clip_length(spec.attack.avatar, "death") or UNIVERSAL_DEATH


def tank_action(ag: Agent):
    """The Tank's class skill among a unit's actions, or None."""
    return next((x for x in ag.actions if x.name == "Tank"), None)


def link_action(ag: Agent):
    """The Monk's class skill among a unit's actions, or None."""
    return next((x for x in ag.actions if x.name == "SpiritLink"), None)


# ------------------------------------------------------------------ squad setup

def apply_class_skills(tables: dict, agents: list[Agent],
                       mutations: list[dict] | None = None) -> dict[str, dict]:
    """Resolve and attach class skills for one side, by its composition.

    Each held `ClassSkill` mutation gives every unit of its class one more class
    skill, after its own (`sim.mutations.granted_class_skills`,
    `build_granted_action`)."""
    counts: dict[str, int] = {}
    for ag in agents:
        counts[ag.spec.cls] = counts.get(ag.spec.cls, 0) + 1
    resolved = resolve_class_skills(tables, counts)

    for ag in agents:
        skill = resolved.get(ag.spec.cls)
        ag.actions = build_actions(ag.spec, skill)
        if skill is None:
            continue
        p, name = skill["params"], skill["name"]
        if name == "CriticalStrike":
            ag.crit_chance = float(p.get("chance") or 0)
            ag.crit_mult = float(p.get("value") or 1)
        elif name == "ASAura":
            pass          # applied squad-wide below

    aura = next(((cls, s) for cls, s in resolved.items() if s["name"] == "ASAura"), None)
    if aura:
        # `C_StatBonusCSGroup.Activate` and `OnInserted`: a status for good on
        # every unit of the side, and on each one that joins it, so on what it
        # summons too. `value` is a percentage.
        from .mutations import aura_values
        own, summons = aura_values(aura[0], float(aura[1]["params"].get("value") or 0),
                                   mutations or [])
        for ag in agents:
            ag.attack_speed_pct = own
            ag.summon_bonus.append(("attack_speed", summons))

    if mutations:
        from .actions import build_granted_action
        from .mutations import granted_class_skills
        for granted in granted_class_skills(mutations, sorted(counts)):
            extra = resolve_class_skills(tables, counts, granted)
            for ag in agents:
                skill = extra.get(ag.spec.cls)
                if skill is not None:
                    ag.actions.append(build_granted_action(skill, ag.spec))
    return resolved


def place_at(grid: Grid, specs: list[UnitSpec], cells, team: int = 0) -> list[Agent]:
    """Place units on explicitly chosen cells, one per spec.

    This is what a learned placement policy drives. Cells beyond the list are
    reused cyclically so a short list still deploys everyone.
    """
    cells = list(cells) or [(0, 0)]
    out = []
    for i, spec in enumerate(specs):
        r, c = cells[i % len(cells)]
        x, y = grid.to_world(r, c, spec.size)
        out.append(Agent(spec=spec, team=team, x=x, y=y, hp=spec.health))
    return out


def deploy(grid: Grid, layout, specs: list[UnitSpec], team: int,
           zone: str, rng: random.Random) -> list[Agent]:
    """Place units on the layout's spawn cells for a side."""
    if zone != "p":
        # Not every layout defines every zone.
        for alt in (zone, "e1", "e2"):
            if layout.places(alt, 1):
                return _deploy_pack(grid, layout, specs, team, alt, rng)
    cells = layout.zone("p")
    if not cells:
        cells = [(r, c) for r, row in enumerate(layout.grid) for c, _ in enumerate(row)]
    if not cells:
        cells = [(0, 0)]
    chosen = list(cells)
    rng.shuffle(chosen)
    agents = []
    for i, spec in enumerate(specs):
        r, c = chosen[i % len(chosen)]
        x, y = grid.to_world(r, c, spec.size)
        jitter = 0.0 if i < len(chosen) else spec.radius
        agents.append(Agent(
            spec=spec, team=team,
            x=x + rng.uniform(-jitter, jitter),
            y=y + rng.uniform(-jitter, jitter),
            hp=spec.health,
        ))
    return agents


def _deploy_pack(grid: Grid, layout, specs: list[UnitSpec], team: int,
                 zone: str, rng: random.Random) -> list[Agent]:
    """`M_EnemyPack.Create`: each unit goes to a random place for its size in
    the zone's first sub-zone that still has one, and the plain cells fill up
    last. The game gives a pack no more units than its zone has places; here
    the rest start again on the same ones."""
    agents, taken = [], set()
    for spec in specs:
        size = spec.size if layout.places(zone, spec.size) else 1
        places = layout.places(zone, size)
        free = [p for p in places if not any(b in taken for b in _block(p[0], size))]
        jitter = 0.0 if free else spec.radius
        free = free or places
        sub = min((s for _, subs in free for s in subs), key=lambda s: (s == 0, s))
        (r, c), _ = rng.choice([p for p in free if sub in p[1]])
        taken.update(_block((r, c), size))
        x, y = grid.to_world(r, c, size)
        agents.append(Agent(
            spec=spec, team=team,
            x=x + rng.uniform(-jitter, jitter),
            y=y + rng.uniform(-jitter, jitter),
            hp=spec.health,
        ))
    return agents


def _block(cell: tuple[int, int], size: int) -> list[tuple[int, int]]:
    return [(cell[0] + i, cell[1] + j) for i in range(size) for j in range(size)]
