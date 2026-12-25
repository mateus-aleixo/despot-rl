"""Actions: the default attack and the class skills.

The behaviour trees do not hardcode "attack". NC-DefaultAttack, NC-Skill and
NC-HealCSkill all drive the same `BT.DefaultAttack.*` leaves; what differs is
the action those leaves are bound to. So a unit is a list of actions, each with
its own range, cooldown, mana cost and effect, and each gets its own subtree
inside the base tree's dynamic Selector -- which is the priority list the
runtime fills via `C_Unit.TryResolveAction`.

Class skills come from `Meta.Classes[cls].Skill` and `ClassSkills.json`, whose
level is chosen by how many humans of that class are in the squad
(`HumansRequired`). Their parameters are exact, read straight from the table;
the `comment1..6` columns name them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any

from .attacks import clip_length, skill_clips, spawn_time
from .nav import near

# Class skills that modify the unit rather than being cast. Applied once at
# setup instead of running as an action.
PASSIVE_SKILLS = {"CriticalStrike", "ASAura"}

# Class skills that target the caster, so they need no approach.
# `ReadyToAct` of the last four asks for no target either. The skills of
# `GROUP_SUMMONS` are added below.
SELF_CAST = {"Tank", "Cultist", "Scientist", "SpiritLink", "Novicator",
             "StatBonusCast", "SciCast", "ReduceStatAround", "Shield"}

# `C_Action.priority`: the base tree tries a unit's actions from the highest down,
# and equal ones in the order the unit got them (`C_Unit.AddAction`). An active
# skill stands at 300 when it has a class group (`C_ActiveSkill.priority`), which
# the class's own skill and the granted ones do, and at 200 otherwise.
CLASS_SKILL, UNIT_SKILL, ATTACK = 300, 200, 0
# The Medic's retreat stands above everything a unit does, except the Dodge of a
# Dodger, who goes on dodging as it retreats.
RETREAT, DODGER_RETREAT = 350, 250

# The skills that a blow sets off (`C_BlinkAwaySkill`), and the Mushroom's, which
# it sets off by itself. NC-BlinkAway asks only whether that has happened.
BLOW_BLINKS = "BlinkAway", "HumanBlinkAway"
BLINKS = *BLOW_BLINKS, "MushroomBlink"

# Class skills a `ClassSkill` mutation grants, as (classSkillName, csGroupName)
# pairs the sim can run. `C_ClassSkillMutation.OnInserted` gives every unit of
# the class one more action, in a CS group of its own, so the class keeps its
# own skill. 306 (the Pit's reward) gives the Novice `Novicator`
# (AbsorbingSummon). The SummonSimple ones: 320 Shooter `SummonDalek`, 360
# Warrior `Samurai`, 361 Tank `DeathKnight`, 362 Dodger `BladeMailer`, 363 Monk
# `CatBot` and 364 Thrower `Fish`. 357 gives the Shooters `ShooterBombing`. 300
# (`SciTowerManaAura`) stays off.
GRANTED_CLASS_SKILLS = {("Novicator", "AbsorbingSummon"), ("ShooterBombing", "MassiveAttack"),
                        *((name, "SummonSimple") for name in (
                            "SummonDalek", "Samurai", "DeathKnight", "BladeMailer", "CatBot", "Fish"))}
# Those whose units cast in groups and share a summon as the Scientists do, but
# where they stand (`Battle.group_circles`).
GROUP_SUMMONS = tuple(sorted(name for name, group in GRANTED_CLASS_SKILLS
                             if group == "SummonSimple"))
SELF_CAST.update(GROUP_SUMMONS)

# The range of a skill that reaches the whole room.
EVERYWHERE = 1e6
# ShooterBombing (`C_MassiveAttackSkill`): how far round the target its bombs fall, how
# far one of them reaches, and when the clip `bullet-shower` raises its event.
SHOWER_SPREAD, SHOWER_RADIUS, SHOWER_LANDS = 70.0, 5.0, 0.14
# A Shooter that joins a running one makes it this many seconds longer and one bomb a
# second faster. While one runs, each of them looks whether an enemy is within it no
# more often than this.
SHOWER_LONGER, SHOWER_LOOK = 0.5, 0.15

# A mutation-granted self buff also needs no approach.
SELF_CAST_PREFIX = "Mutation:"

# `C_TankSkill`: how near an enemy has to be for the cast, and how much farther
# the taunt reaches.
TANK_RANGE, TAUNT_EXTRA = 70.0, 20.0
# The same range for a squad with Mass Taunt (`C_MasterTauntMutation`), which is
# the whole room.
MASS_TAUNT_RANGE = 1000.0
# `C_TankCSGroup`: the Tanks that cast together, and how near one another.
TANK_GROUP, TANK_SPACING = 3, 32.0

# `C_SpiritLinkCSGroup`: the Monks that cast together, the table's own spelling of
# the health below which a linked unit takes nothing for the others, and the least
# damage worth sharing.
LINK_GROUP, LINK_LEAST = 3, 0.1
# Mana this close to a cost pays it. A sum of gains that comes to the cost exactly
# can miss it in the last digit, and the two engines then part.
MANA_TIE = 1e-3
LINK_THRESHOLD = "helth threshold; when to turn off"

# How far the Medic's heal reaches, between the two bodies (`C_HealCSkill.Init`).
# CSRange (mutation 233) sets another.
HEAL_RANGE = 24.0

# The class skills with a behaviour tree of their own.
TREES = {"Tank": "NC-TankCSkill", "SpiritLink": "NC-TankCSkill", "Heal": "NC-HealCSkill",
         "Cultist": "NC-CultistCSkill", "Scientist": "NC-ScientistCSkill"}

# Class skill -> the unit class it summons. Both are real Units.json classes,
# and the "tentacle level" / "tower level" parameter is the summon's Level.
SUMMONS = {"Cultist": "Tentacle", "Scientist": "SciTower"}
# `CircleStrategy`: how many of them share one summon, how far from its middle
# each stands and the least it can be, and the room a circle and a place take up.
CIRCLE, CIRCLE_RADIUS, CIRCLE_LEAST = 3, 24.0, 12.0
CIRCLE_APART, PLACE_APART = 48.0, 12.0
# How near its place a member stops, how far from it still counts as there, and
# how near to it others no longer make it go round them.
PLACE_REACHED, PLACE_KEPT, PLACE_THROUGH = 3.0, 7.0, 12.0
# A member still on its way after this many times what the walk should take, and
# at least this many seconds, walks through the others.
PLACE_LATE, PLACE_LATE_LEAST = 2.5, 1.0


@dataclass
class Action:
    """One thing a unit can do, with its own gates and timers."""
    name: str
    tree_name: str
    range_world: float
    cooldown: float
    mana_cost: float
    effect: Callable[[Action, Any, Any], None] | None = None
    params: dict = field(default_factory=dict)
    priority: int = 0
    # How many units share one summon in a `GROUP_SUMMONS` skill
    # (`SimpleStrategy(summonersCount)`).
    group: int = 1
    # Mass Taunt (666), for the Tank's class skill: every Tank that is ready
    # casts at once, and each use adds `cooldown_step` seconds to the cooldown
    # of all of them for the rest of the fight (`Battle.leave_tank_group`).
    mass_taunt: bool = False
    cooldown_step: float = 0.0
    # `C_CSGroup.castSpeed`, for the class skills that summon: how many times
    # faster than its clip the summoned unit appears (CastSpeed, mutation 218).
    cast_speed: float = 1.0
    # The lengths of its two animations, a pair for each variant of them
    # (`sim.attacks`). Empty: the assumed pair.
    clips: tuple[tuple[float, float], ...] = ()
    # A skill without a range of its own (`C_Action.SkillRange`) reaches as far as
    # its unit's attack does (`Agent.reach`).
    unit_range: bool = False
    # per-unit runtime state
    variant: int = 0
    cooldown_left: float = 0.0      # 0: ready, as the player's units start
    # Of the attack: the seconds since its last swing began, up to the wait, and
    # the attack rate `cooldown_left` was worked out with (`Battle.cool_attack`).
    since: float = 0.0
    rate: float = 1.0
    anim_timer: float = 0.0
    swinging: bool = False
    # A skill that picks its own target (`C_HealBotSkill`,
    # `C_ClusterBombingSkill`) or has a condition of its own: `ready` replaces
    # the range test of `ReadyToAct`, `on_start` runs as the cast starts, and
    # `still` replaces the test of `IsStillApplicable`.
    ready: Callable[[Action, Any, Any], bool] | None = None
    on_start: Callable[[Action, Any, Any], None] | None = None
    still: Callable[[Action, Any, Any], bool] | None = None
    # For the skills cast in groups (`Battle.group_circles`): its tree is
    # past SetTarget, and it is on the part that lasts as long as its summon
    # asks for. The Cultist then takes `end_clip` seconds to come round.
    # `casting` is also a Monk's, from the start of its cast to the end of it.
    casting: bool = False
    channelling: bool = False
    end_clip: float = 0.0
    # A Monk's cast was stopped before it landed (`Battle.leave_broken_links`).
    broken_off: bool = False
    # The Plant has a unit in its mouth (`Agent.prey`) and bites on, or a thrower
    # has one in its hands (`Agent.toss`). A cast that is broken off stops
    # holding, and `Battle.step` lets the unit out.
    holding: bool = False
    # A Swoop has its unit in the air (`Agent.aloft`), until it is down or the
    # cast is broken off. A blink has too, until it is where it goes.
    flying: bool = False
    # A blink is due (`M_BlinkAwaySkill.blinked`), or the jump back of a Dodge
    # (`M_DodgeSkill.dodged`), and what a blink does each tick of its clips.
    struck: bool = False
    on_wait: Callable[[Action, Any, Any], None] | None = None
    # A unit's own skill plays its clips at their own speed, however short its
    # cooldown (`Battle.animation`).
    own_pace: bool = False
    # What a charge or a Swoop does each tick; true on the tick it reaches its
    # target. `charge` is what it has to remember, or a blink.
    channel: Callable[[Action, Any, Any], bool] | None = None
    # What a Swoop does each tick while it lands; true once it is down.
    finish: Callable[[Action, Any, Any], bool] | None = None
    charge: Any = None
    # A skill's own target (`M_Action.target`). The default attack's is
    # `Agent.target`, the unit it also walks to.
    aim: Any = None
    # For those that walk, among them the default attack and the Medic's heal:
    # the tick FollowPath last ran, the tick of its next search (`M_Action.
    # nextSearchTime`), and the tick of the last search that found no way.
    followed_at: int = -2
    search_at: int = 0
    lost_at: int = -2
    # The next tick a Shooter looks at a running ShooterBombing (`shower_ready`).
    look_at: int = 0
    # Of a `continuous` cast: the tick of its next blow and the one it ends on.
    strikes_at: int = 0
    over_at: int = 0

    @property
    def heals(self) -> bool:
        """The Medic's class skill, whose targets are its own side."""
        return self.name == "Heal"

    @property
    def medic(self) -> bool:
        """The Medic's class skill, the one of PlagueAntiHeal too: its tree walks to
        its target."""
        return self.name in ("Heal", "Plague")

    @property
    def retreats(self) -> bool:
        """MedicRetreat, whose targets are the Medics of its own side."""
        return self.name == "MedicRetreat"

    @property
    def continuous(self) -> bool:
        """`C_ContinuousAttackSkill`: a blow every so often while the unit goes after
        its target (`Battle.strike_on`, `Battle.advance`)."""
        return self.name == "Juggernaut"

    @property
    def pays_at_start(self) -> bool:
        """`CastCommitPoint`: the default attack commits as its first
        animation starts, and so do a charge and a Juggernaut; the other skills as
        it ends. A group pays by itself, as the first of it starts."""
        return (self.name == "attack" or self.channel is not None or self.circles
                or self.continuous)

    @property
    def circles(self) -> bool:
        """Cast by several units together, who pay as the first of them starts
        (`Battle.start_circle`): the Cultists' and the Scientists' class skill,
        and `GROUP_SUMMONS`."""
        return self.name in SUMMONS or self.name in GROUP_SUMMONS

    @property
    def reserved(self) -> float:
        """Mana a running cast holds but has not spent (`ReserveManaCost`)."""
        return self.mana_cost if self.swinging and not self.pays_at_start else 0.0

    def cancel(self) -> None:
        """`OnAbort`: a cast stopped before it committed costs neither mana
        nor cooldown."""
        if self.swinging and not self.pays_at_start:
            self.cooldown_left = 0.0
            self.broken_off = True
        self.swinging = self.casting = self.channelling = self.holding = self.flying = False
        self.anim_timer = 0.0

    @property
    def is_self_cast(self) -> bool:
        return self.name in SELF_CAST or self.name.startswith(SELF_CAST_PREFIX)


# --------------------------------------------------------------- class skills

def class_skill_rows(tables: dict) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    for r in tables["ClassSkills"]:
        rows.setdefault(r["Name"], []).append(r)
    for v in rows.values():
        v.sort(key=lambda r: r["HumansRequired"])
    return rows


def named_params(row: dict) -> dict[str, Any]:
    """Collapse Param1..6 onto the names in comment1..6."""
    out = {}
    for i in range(1, 7):
        name = row.get(f"comment{i}")
        if name:
            out[name] = row.get(f"Param{i}")
    return out


def skill_for_class(tables: dict, cls: str) -> str | None:
    return (tables["Meta"]["Classes"].get(cls) or {}).get("Skill")


def resolve_class_skills(tables: dict, class_counts: dict[str, int],
                         granted: dict[str, str] | None = None) -> dict[str, dict]:
    """`class -> {name, level, params}` for the squad's composition.

    The level is the highest ClassSkills row whose `HumansRequired` is met by
    the number of humans of that class. With `granted` (class -> skill name,
    from `ClassSkill` mutations) it resolves those skills instead of the
    classes' own, by the same rule (`C_ClassSkillMutation.Init` reads the
    group's `humansRequired`).
    """
    rows = class_skill_rows(tables)
    out: dict[str, dict] = {}
    for cls, count in class_counts.items():
        name = granted.get(cls) if granted is not None else skill_for_class(tables, cls)
        if not name or name not in rows:
            continue
        eligible = [r for r in rows[name] if r["HumansRequired"] <= count]
        if not eligible:
            continue
        row = eligible[-1]
        out[cls] = {"name": name, "level": row["Level"], "params": named_params(row)}
    return out


# ------------------------------------------------------------------- effects

def effect_attack(action, agent, battle):
    """The default attack."""
    battle.land_attack(agent, action)


def effect_heal(action, agent, battle):
    """Medic (`C_HealCSkill.Interact`): heal the ally it walked to, and pass on
    what that one did not need.

    The target is the nearest hurt ally (`Battle.foes_of`, `Battle.acquire`).
    While a heal is larger than what it restored, and is at least 1, the rest
    goes to the hurt ally with the lowest health, wherever it stands: 60 of 100
    comes before 500 of 1000, and the first in side order of two equals. The
    Medic itself is never among them (`DetermineTargets` takes the caster out).
    A heal that AntiHeal turns into damage ends it. With Overheal, what is left once
    nobody is hurt becomes a shield on the first of them, who may have been whole.
    """
    from .battle import DT_EXCEED, DT_HEAL, DT_HEAL_CLASS_SKILL
    from .mutations import fire_on_attack
    amount = float(action.params.get("heal") or 0)
    first = target = action.aim
    if first is None or not first.present:
        return
    battle.before_heal(agent, first)
    dtype = DT_HEAL | DT_HEAL_CLASS_SKILL
    while target is not None:
        # Each of them is told of before it lands, the rest of a heal too, and a
        # BuffAttack that asks for this type goes with it (234, 331).
        if agent.on_attack:
            fire_on_attack(battle, agent, target, dtype)
        dtype |= DT_EXCEED
        turned = target.has("anti_heal")
        restored = battle.heal(target, amount, agent.team)
        if turned or restored >= amount or amount < 1.0:
            return
        amount -= restored
        target = min((o for o in battle.foes_of(agent, action) if battle.is_hurt(o)),
                     key=lambda o: o.hp, default=None)
    if agent.overheals:
        battle.overheal(first, amount)


def effect_plague(action, agent, battle):
    """PlagueAntiHeal (`C_PlagueHealCSkill.Interact`): the Medic's heal, `mult` times
    as large, is magical damage to the nearest enemy, and nothing of it is passed on.

    With Overheal each cast also takes as much from that one's maximum health, for
    the rest of the fight."""
    from .battle import DT_HEAL_CLASS_SKILL, DT_MAGICAL
    foe = action.aim
    if foe is None or not foe.alive:
        return
    amount = float(action.params.get("heal") or 0) * float(action.params["mult"])
    battle.before_plague(agent, foe)
    battle.hit(agent.team, foe, amount, magical=True, attacker=agent,
               dtype=DT_MAGICAL | DT_HEAL_CLASS_SKILL)
    if agent.overheals:
        battle.wither(foe, amount)


def effect_magic(action, agent, battle):
    """Mage: magical damage to the skill's target (resistance, not armor)."""
    tgt = action.aim
    if tgt is None or not tgt.alive:
        return
    battle.lightning(agent, tgt, float(action.params.get("damage") or 0), action)


def effect_bomb(action, agent, battle):
    """Thrower: AoE at the target, `radius` from the table. The damage is
    Magical (`C_BombCSkill.ExplodeAddon.GetDamage`)."""
    tgt = action.aim
    if tgt is None or not tgt.alive:
        return
    dmg = float(action.params.get("damage") or 0)
    radius = float(action.params.get("radius") or 0)
    for o in battle.agents:
        if o.team == agent.team or not o.alive:
            continue
        if near(tgt, o, radius + agent.spec.body + o.spec.body / 2):
            battle.hit(agent.team, o, dmg, magical=True, attacker=agent)


def effect_tank(action, agent, battle):
    """Tank (`C_TankCSkill.Interact`): more armour and less speed for a time, and
    the enemies around have to attack this unit for as long. Three Tanks cast
    together, and only the first of them to finish does anything."""
    if not battle.leave_tank_group(agent):
        return
    from .battle import STACK_PROLONG
    duration = float(action.params.get("duration") or 0)
    # One status per Tank, prolonged by its next cast. Turned away, it taunts nobody.
    if not battle.add_buff(agent, duration=duration,
                           armor_pct=float(action.params.get("armor bonus (%)") or 0),
                           speed_flat=float(action.params.get("speed nerf (abs.)") or 0),
                           source=battle.cast_key(agent, action), stack=STACK_PROLONG):
        return
    battle.taunt(agent, duration,
                 MASS_TAUNT_RANGE if action.mass_taunt else TANK_RANGE)


def effect_spirit_link(action, agent, battle):
    """Monk (`C_SpiritLinkCSkill.Interact`): the units of its group share the damage
    that any of them takes. Three Monks cast together, and one of them links."""
    battle.cast_link(agent, action)


def effect_summon(action, agent, battle):
    """A skill cast in groups: the first of the group to get here puts a unit of
    the table's level at the group's place, for a circle its middle."""
    circle = agent.circle
    if circle is None or circle.summoned:
        return
    circle.summoned = True
    p = action.params
    cls = SUMMONS.get(action.name) or str(p.get("summonClass"))
    level = int(p.get("tentacle level") or p.get("tower level") or p.get("unit level") or 1)
    circle.summon = battle.summon(agent, cls, level, spawn_time(cls) / action.cast_speed,
                                  at=(circle.x, circle.y), temporary=True)
    if circle.summon is not None:
        # `SummonTraits`: nobody goes round a Tentacle.
        circle.summon.intangible = action.name == "Cultist"


def effect_absorb(action, agent, battle):
    """Novicator: the side's Novices merge into one MegaNovice (`Battle.absorb`)."""
    battle.absorb(agent, action)


def shower_ready(action, agent, battle) -> bool:
    """ShooterBombing (`C_MassiveAttackSkill.ReadyToAct`): it goes for the nearest
    enemy, wherever that is. While its side has a bombing running, one of the enemies
    also has to be within that, and the unit looks only every so often: in between,
    the answer is no."""
    if not battle.acquire(agent, action):
        return False
    bar = battle.shower_of(agent.team)
    if bar is None:
        return True
    if battle.tick_count < action.look_at:
        return False
    action.look_at = battle.tick_count + battle.in_ticks(SHOWER_LOOK)
    return any(o.team != agent.team and o.alive and
               (o.x - bar.x) ** 2 + (o.y - bar.y) ** 2 <= (bar.spread + o.spec.body) ** 2
               for o in battle.agents)


def shower_still(action, agent, battle) -> bool:
    """The cast goes on if its target has died, and bombs where it fell."""
    return True


def effect_shower(action, agent, battle):
    """ShooterBombing (`C_MassiveAttackSkill.Interact`): the first Shooter starts a
    bombing round its target, and the others make that one longer and faster."""
    bar = battle.shower_of(agent.team)
    if bar is not None:
        battle.join_shower(bar)
        return
    p = action.params
    battle.add_barrage(agent, action.aim.x, action.aim.y, spread=SHOWER_SPREAD,
                       radius=SHOWER_RADIUS, damage=float(p["damage"]), magical=True,
                       count=float(p["attacksCount"]), delay=float(p["tick delay"]),
                       land=SHOWER_LANDS, shared=True)


def build_granted_action(skill: dict, spec) -> Action:
    """The action a `ClassSkill` mutation adds (`C_ClassSkillMutation.OnInserted`
    -> `C_Unit.AddAction`), from its ClassSkills row: a class skill, listed
    after the class's own."""
    name, params = skill["name"], skill["params"]
    shower = name == "ShooterBombing"
    return Action(
        name=name, range_world=EVERYWHERE if shower else 0.0,
        tree_name="NC-SummonSimpleCSkill" if name in GROUP_SUMMONS else "NC-Skill",
        cooldown=float(params.get("cooldown") or 0),
        mana_cost=float(params.get("manacost") or params.get("mana") or 0),
        effect=EFFECTS[name], params=params, priority=CLASS_SKILL,
        group=int(params.get("summonersCount") or 1),
        clips=skill_clips(spec.attack.avatar, name),
        ready=shower_ready if shower else None, still=shower_still if shower else None,
    )


EFFECTS = {
    "attack": effect_attack,
    "Heal": effect_heal,
    "Mage": effect_magic,
    "Bomb": effect_bomb,
    "Tank": effect_tank,
    "SpiritLink": effect_spirit_link,
    "Cultist": effect_summon,
    "Scientist": effect_summon,
    "Novicator": effect_absorb,
    "ShooterBombing": effect_shower,
    **dict.fromkeys(GROUP_SUMMONS, effect_summon),
}


class UnsupportedClassSkill(NotImplementedError):
    pass


def dodge_action(params: dict, priority: int) -> Action:
    """`C_DodgeSkill`, the Dodgers' class skill and a unit's own. A blow sets it off
    and does nothing (`Battle.hit`), and the unit jumps back when its tree gets
    there (`Battle.jump_back`)."""
    return Action(
        name="Dodge", tree_name="NC-DodgeCSkill", range_world=0.0,
        cooldown=float(params.get("cooldown") or params.get("Cooldown") or 0),
        mana_cost=float(params.get("mana") or params.get("manaCost") or 0),
        params=params, priority=priority, ready=dodge_ready,
    )


def dodge_ready(action, agent, battle) -> bool:
    """`C_DodgeSkill.ReadyToAct`: it has avoided a blow, and there is an enemy to
    jump away from."""
    if action.struck:
        action.aim = battle.pick_target(agent, action)
    return action.struck and action.aim is not None


def build_actions(spec, skill: dict | None) -> list[Action]:
    """The unit's action list: default attack first, then its class skill.

    Priority order matches the base tree's dynamic Selector: the class skill is
    listed before the default attack so it is tried first when its gates pass,
    which is what makes cooldown-gated skills fire at all.
    """
    attack = Action(
        name="attack", tree_name="NC-DefaultAttack",
        range_world=spec.range_world,
        cooldown=spec.attack_period, mana_cost=0.0,
        effect=effect_attack, priority=ATTACK, clips=spec.attack.clips,
    )
    if not skill or skill["name"] in PASSIVE_SKILLS:
        return [attack]

    name, params = skill["name"], skill["params"]
    if name == "Dodge":
        return [dodge_action(params, priority=CLASS_SKILL), attack]
    effect = EFFECTS.get(name)
    if effect is None:
        raise UnsupportedClassSkill(name)

    # Only Bomb carries an explicit range, and the heal has its own. For the
    # others the real value comes from M_CSGroup.get_range, which has not been
    # extracted; self-cast skills need none, and the rest fall back to the
    # unit's own reach.
    unit_range = False
    if name in SELF_CAST:
        rng = 0.0
    elif name == "Heal":
        rng = HEAL_RANGE
    elif params.get("range") is not None:
        rng = float(params["range"])
    else:
        rng, unit_range = spec.range_world, True

    skill_action = Action(
        name=name, tree_name=TREES.get(name, "NC-Skill"),
        range_world=rng, unit_range=unit_range,
        cooldown=float(params.get("cooldown") or 0),
        mana_cost=float(params.get("mana") or params.get("manacost") or 0),
        effect=effect, params=params, priority=CLASS_SKILL,
        clips=skill_clips(spec.attack.avatar, name),
        end_clip=clip_length(spec.attack.avatar, "cast-end") if name == "Cultist" else 0.0,
    )
    return [skill_action, attack]
