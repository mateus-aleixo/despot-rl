"""Mutations: the run-level upgrades applied to a squad.

`Mutations.json` holds the definitions (ID, Name, Class, Param1..8 pairs);
`MutationGrid.json` holds the shop grid, the always-on `SimpleMutations` and the
`CombinedMutations`; `MutationsByLevel.json` says which ids are offered at each
level.

`Name` reuses the same effect vocabulary as `Skills.json`'s `CSClass`, so 23 of
the names route straight to the handlers in `unit_skills`. The rest are
mutation-only, dominated by `StatBonus`.

`Class` selects who a mutation applies to: "All", "Random", a single class, or a
comma-separated list. Player humans carry their item's class (Warrior, Medic,
...), which is what these names refer to.

As with skills, every Name in use is registered with an explicit kind so
coverage is measurable, and an unregistered one raises.
"""
from __future__ import annotations

import dataclasses
import math
import random
from typing import Any

from .actions import CLASS_SKILL, DODGER_RETREAT, RETREAT, UNIT_SKILL
from .assumptions import DEFAULT
from .attacks import spawn_time
from .nav import ROOM, inset_of, near
from .unit_skills import NOOP, PASSIVE, ACTIVE, UNIMPLEMENTED, Handler, param, str_param

# Stats StatBonus can name, mapped onto UnitSpec fields.
STAT_FIELDS = {
    "Damage": "damage",
    "Health": "health",
    "AttackSpeed": "attack_speed",
    "Armor": "armor",
    "Resistance": "resistance",
    "Speed": "speed",
    "Mana": "mana",
    "Range": "range_world",
}


class UnknownMutation(NotImplementedError):
    pass


# `SkillType`, a flags enum (dump.cs): what kind of action a skill filter
# covers. An action here is the default attack (Attack), the class skill
# (ClassSkill, with the priority of one) or a unit or mutation skill.
SKILL_TYPES = {"None": 0, "Attack": 1, "ClassSkill": 2, "ActiveSkill": 4,
               "PassiveSkill": 8, "UnitSkill": 12, "Skill": 14, "Any": 15}


# Mutation-only names, i.e. those with no matching skill CSClass.
MUTATION_REGISTRY: dict[str, Handler] = {
    "StatBonus": Handler(PASSIVE, note="flat or percentage change to one stat"),
    "BuffAttack": Handler(PASSIVE, note="on-attack timed stat status"),
    "BuffOnCasted": Handler(PASSIVE, note="timed self stat status on every cast"),
    "Craggy": Handler(PASSIVE, note="on-damaged stun or silence on the attacker"),
    "Compensation": Handler(PASSIVE, note="stat x allies below a health threshold"),
    "ModifyDamage": Handler(PASSIVE, note="adds to damage of one damage type"),
    "ResurrectionChance": Handler(PASSIVE, note="chance to revive at healthValue"),
    "OraStatBonus": Handler(PASSIVE, note="stat bonus variant"),
    "CSLinkStatBonus": Handler(PASSIVE, note="targetClass allies buffed by the Monk cast"),
    # 306 (the Pit): the Novice gets `Novicator`; 320 and 360 to 364 a class a
    # SummonSimple skill; 357 the Shooters `ShooterBombing`. Added by
    # `battle.apply_class_skills` through `granted_class_skills`; 300 stays off
    # (`handler_for_row`).
    "ClassSkill": Handler(PASSIVE, note="adds a class skill: 306, 320, 357, 360 to 364"),
    "ClassDiversity": Handler(PASSIVE, note="one unit gains stat x count(otherClass)"),
    "ClassDiversityMagicalDamage": Handler(PASSIVE, note="magical damage x count(otherClass)"),
    "SwapAttack": Handler(PASSIVE, note="replaces the default attack"),
    "BeforeFightSummon": Handler(PASSIVE, note="summons a unit as the fight starts"),
    "FearsomeAttack": Handler(PASSIVE, note="on-attack fear"),
    "ChanceIncrease": Handler(PASSIVE, note="raises every chance its units carry"),
    # At fight start, against the enemy count: `underdog`.
    "Underdog": Handler(PASSIVE, note="armour per enemy beyond the squad's count"),
    "PassiveStun": Handler(PASSIVE, note="on-attack stun"),
    "ManaBreak": Handler(PASSIVE, note="mana burn on hit"),
    "RailProjectile": Handler(UNIMPLEMENTED, note="piercing projectile"),
    "RubberProjectile": Handler(PASSIVE, note="the attack's shots bounce"),
    # Not a fight effect, so it is still NOOP to the battle layer, but it is not
    # nothing: `C_BossVisionMutation.OnNewLevel` reveals the boss room, and the
    # run layer applies it in `RunState.next_level` via `RoomMap.reveal_boss`.
    "BossVision": Handler(NOOP, note="run layer: reveals the boss room on a new level"),
    "Afk": Handler(NOOP, note="idle-progress meta, outside a fight"),
    "SuperPunch": Handler(PASSIVE, note="for mana, the next attack deals mult times the damage"),
    "CooldownReduction": Handler(PASSIVE, note="scales every action's cooldown"),
    "CastSpeed": Handler(PASSIVE, note="how fast what a class skill summons appears"),
    # Stat bonuses that follow the run: see `apply_to_specs`.
    "HungerFury": Handler(PASSIVE, note="stat bonus by hunger level"),
    "HoboFury": Handler(PASSIVE, note="stat bonus while the purse is nearly empty"),
    # Run layer: `RunState.gain_experience` applies it.
    "Intelligence": Handler(PASSIVE, note="more experience per gain"),
    # Run layer and fight: `RunState.feed_cost` and `apply_to_specs`.
    "UnderFeed": Handler(PASSIVE, note="food needed per move, and a slow"),
    "CSRange": Handler(PASSIVE, note="how far the Medic's heal reaches"),
    "ChainLightning": Handler(PASSIVE, note="the Mage's lightning goes on to more units"),
    "PlagueAntiHeal": Handler(PASSIVE, note="the Medic's heal is damage to an enemy"),
    "Untouchable": Handler(PASSIVE, note="on-damaged stat debuff on the attacker"),
    "Purification": Handler(PASSIVE, note="for mana, ends every negative status on the unit"),
    "Sustain": Handler(PASSIVE, note="knockbacks cut short"),
    "Revival": Handler(PASSIVE, note="for mana, a unit that dies comes back with some health"),
    "DeferredDamage": Handler(PASSIVE, note="what hurts the unit is lost over some seconds"),
    "RandomDamage": Handler(PASSIVE, note="each skill cast also hurts a random enemy"),
    "MedicRetreat": Handler(PASSIVE, note="a badly hurt unit goes to a Medic and evades"),
    "Tank": Handler(ACTIVE, "buff_self", note="a summoned Tentacle has the Tanks' skill"),
    "MultiCast": Handler(PASSIVE, note="chance to repeat a cast, refunding its cost"),
    "StickyBlood": Handler(PASSIVE, note="on death, slows enemies in radius"),
    "CasualitiesEating": Handler(PASSIVE, note="with half the squad lost, the rest eat "
                                                "and hit harder"),
    "GetItemBack": Handler(NOOP, note="shop economy, outside a fight"),
    "AdditionalRerolls": Handler(NOOP, note="shop economy, outside a fight"),
    "RoomCount": Handler(NOOP, note="level generation, outside a fight"),
    "GiveGold": Handler(NOOP, note="economy, outside a fight"),
    "ItemDiscount": Handler(NOOP, note="shop economy, outside a fight"),
    "CheapReroll": Handler(NOOP, note="shop economy, outside a fight"),
    # The mutation grid's run-side nodes and the always-on rows of other
    # chips (`sim/grid.py`). `RunState` applies the grid's; AdditionalBuys
    # and HumanCostStack belong to Sprint (`shortpvp`), which the sim does
    # not play.
    "Deposit": Handler(NOOP, note="run layer: interest at each new level"),
    "HealAfterFight": Handler(NOOP, note="run layer: humans heal after a fight"),
    "AdditionalBuys": Handler(NOOP, note="altar takes, outside a fight"),
    "HumanCostStack": Handler(NOOP, note="human price, outside a fight"),
    # Class-skill variants and auras: each modifies a specific class skill or
    # adds an aura, which needs per-skill plumbing this sim does not have.
    # Both in `aura_values`, from `battle.apply_class_skills`.
    "CSBoostAura": Handler(PASSIVE, note="adds to the Shooters' attack speed aura"),
    "CSDodgeDash": Handler(UNIMPLEMENTED, note="class-skill variant"),
    "CSDoubleAura": Handler(PASSIVE, note="the Shooters' aura counts twice for summons"),
    "CSHealMana": Handler(PASSIVE, note="the Medic's heal gives its target mana"),
    "CSHealPurify": Handler(PASSIVE, note="the Medic's heal rids its target of what is bad"),
    "CSLinkDamage": Handler(PASSIVE, note="the Monk's cast hurts the enemies near those it links"),
    "CSTankTauntedStat": Handler(PASSIVE, note="on a taunt, a stat of the taunted units"),
    # `C_CSTauntTimeMutation.Handle(M_TankCSGroup)`: see `apply_to_agents`.
    "CSTauntTime": Handler(PASSIVE, note="seconds added to the Tank class skill's duration"),
    "ImprovedSciCast": Handler(PASSIVE, note="the SciTower's Damage bonus goes on magic"),
    "SeparateSpiritLinker": Handler(PASSIVE, note="the Tanks of a link take what the others would"),
    # `C_DodgeAuraMutation`: see `dodge_aura`.
    "DodgeAura": Handler(PASSIVE, note="who is not a Dodger evades, more with more Dodgers"),
    # `C_MasterTauntMutation`: see `mass_taunt`.
    "MasterTaunt": Handler(PASSIVE, note="the Tank class skill taunts the whole room"),
    "ManaBurnTaunt": Handler(PASSIVE, note="on a taunt, the taunted units' attacks cost mana"),
    "FearTentacle": Handler(PASSIVE, note="a Tentacle frightens an enemy as it appears"),
    # Triggers and conditional effects.
    "BuffOnDeath": Handler(PASSIVE, note="on death, buffs the surviving team"),
    # Verified as an on-death buff to allies in radius, but its *stat* lives on
    # the status prefab rather than in the shipped data, so there is no number
    # to implement it from.
    "Revenge": Handler(PASSIVE, note="on death, damage to the allies around, once each"),
    "Rage": Handler(UNIMPLEMENTED, note="conditional buff"),
    "Overheal": Handler(PASSIVE, note="what nobody needs of a Medic's heal becomes a shield"),
    "PassiveBlock": Handler(PASSIVE, note="for mana, a damage of one type does nothing"),
    "BlindDefense": Handler(PASSIVE, note="a Tank that taunts gains armour, stands and does not hit"),
    # As the fight starts: `send_impostor`.
    "Impostor": Handler(PASSIVE, note="the healthiest unit starts behind the enemy, in disguise"),
    "MineSweeper": Handler(PASSIVE, note="what its units hit blows up as it dies"),
    "BlindingLightning": Handler(PASSIVE, note="a Mage's lightning leaves a blow for an attack"),
    "LightningChance": Handler(PASSIVE, note="with Mages, a Dodger's blows call down lightning"),
    # Not a fight effect either: `C_FoodPackHealMutation.UpdateHealth` heals
    # every unit `goldSpent * koefficient` percent of its health whenever a
    # food pack is bought, which `RunState.apply("buy_food")` does. It was
    # worth nothing while every fight started at full health.
    "FoodPackHeal": Handler(NOOP, note="run layer: buying food heals the squad"),
    "Combined": Handler(UNIMPLEMENTED, note="composite of child mutations"),
}


def handler_for(name: str) -> Handler:
    """Skill handlers first, since the vocabularies overlap."""
    from .unit_skills import REGISTRY as SKILLS
    h = MUTATION_REGISTRY.get(name) or SKILLS.get(name)
    if h is None:
        raise UnknownMutation(name)
    return h


def handler_for_row(m: dict) -> Handler:
    """`handler_for`, per row: a `ClassSkill` row is implemented only when the
    sim runs the class skill it grants (`sim.actions.GRANTED_CLASS_SKILLS`).
    300's SciTowerManaAura stays unimplemented, so coverage, the audit and the
    policy's `implemented` bit do not count it."""
    h = handler_for(m["Name"])
    if m["Name"] == "ClassSkill":
        from .actions import GRANTED_CLASS_SKILLS
        p = mutation_params(m)
        key = (str(p.get("classSkillName") or ""), str(p.get("csGroupName") or ""))
        if key not in GRANTED_CLASS_SKILLS:
            return Handler(UNIMPLEMENTED, note=h.note)
    return h


def mutation_params(m: dict) -> dict[str, Any]:
    """The row's parameters, plus the model defaults it leaves out
    (`sim/model_defaults.py`)."""
    from .model_defaults import with_model_defaults
    return with_model_defaults(m.get("Name"), {
        m[f"Param{i}Name"]: m[f"Param{i}Value"]
        for i in range(1, 9) if m.get(f"Param{i}Name")})


# `Const.UpgradedClassValues`, built in `Const..cctor` as Class 2 to 11: the
# classes a "random" mutation can be offered for.
UPGRADED_CLASSES = ("Tank", "Warrior", "Dodger", "Monk", "Medic", "Thrower",
                    "Shooter", "Cultist", "Mage", "Scientist")


def offer_classes(row: dict) -> list[str]:
    """`C_Mutations.ExtractClasses`: the classes a mutation row can be offered
    for, each its own (id, class) pair.

    "all" is the single pair `Class.Empty`, which covers every unit; "random"
    is every class in `UPGRADED_CLASSES`; a comma list is its classes; a name
    is itself. `Class` is not a flags enum, so an offered mutation carries one
    class and covers that class alone.
    """
    spec = str(row.get("Class") or "All").strip()
    if spec.lower() == "all":
        return ["All"]
    if spec.lower() == "random":
        return list(UPGRADED_CLASSES)
    return [c.strip() for c in spec.split(",") if c.strip()]


def for_class(row: dict, cls: str) -> dict:
    """A mutation as it is offered and held: its row with its one class."""
    return {**row, "Class": cls}


def by_id(tables: dict) -> dict[int, dict]:
    return {m["ID"]: m for m in tables["SimpleMutations"]}


def granted_class_skills(mutations: list[dict], classes: list[str]) -> list[dict[str, str]]:
    """`ClassSkill`: for each held row, the class skill it gives the classes it
    covers, for the (classSkillName, csGroupName) pairs the sim can run
    (`sim.actions.GRANTED_CLASS_SKILLS`), which is eight of the nine
    ClassSkill rows; see `handler_for_row`. A Shooter can hold two of them."""
    from .actions import GRANTED_CLASS_SKILLS
    out: list[dict[str, str]] = []
    for m in mutations:
        if m.get("Name") != "ClassSkill":
            continue
        p = mutation_params(m)
        key = (str(p.get("classSkillName") or ""), str(p.get("csGroupName") or ""))
        if key not in GRANTED_CLASS_SKILLS:
            continue
        got = {cls: key[0] for cls in classes
               if applies_to(m, cls) and all(held.get(cls) != key[0] for held in out)}
        if got:
            out.append(got)
    return out


def offered_at_level(tables: dict, level: int) -> list[dict]:
    """Mutation definitions offered at a given run level."""
    ids = {r["Mutation"] for r in tables["MutationsByLevel"] if r.get("Level") == level}
    defs = by_id(tables)
    return [defs[i] for i in sorted(ids) if i in defs]


def applies_to(mutation: dict, cls: str, rng: random.Random | None = None,
               random_class: str | None = None, spec=None) -> bool:
    """Whether a mutation's `Class` selector covers a unit class, and, given
    the unit's spec, whether its `kind` does (`kind_applies`)."""
    if spec is not None and not kind_applies(mutation, spec):
        return False
    sel = mutation.get("Class")
    if not sel or sel == "All":
        return True
    if sel == "Random":
        # "Random" picks one class for the run; the caller supplies which.
        return random_class is None or cls == random_class
    return cls in {c.strip() for c in sel.split(",")}


# `M_Mutation.Kinds`, a flags enum (dump.cs).
MUTATION_KINDS = {"None": 0, "Melee": 1, "Range": 2, "Summon": 4, "Human": 8, "Undead": 16,
                  "Robot": 32, "TeamMember": 64, "Class": 128, "HumanTeamMember": 72}


def _kind_name(mutation: dict) -> str | None:
    """The row's `kind` parameter, as written, or None."""
    for i in range(1, 10):
        if mutation.get(f"Param{i}Name") == "kind":
            return str(mutation.get(f"Param{i}Value"))
    return None


def kind_applies(mutation: dict, spec) -> bool:
    """`C_Mutation.IsApplicable`: `(mutation.kind & unit.kind) == mutation.kind`.

    A row without `kind` is None, 0, and covers everyone. Five StatBonus rows
    set it: Melee (294, damage), which leaves ranged units out, and TeamMember
    (161, 190, 283, 298). The rest that do are for Summon, which no unit here
    has, and TeamMember (667). A unit's own kind is taken as
    TeamMember for everything a squad fields, Melee or Range by its reach, and
    Human for the item classes; Summon, Undead and Robot are not modelled.
    """
    name = None
    for i in range(1, 10):
        if mutation.get(f"Param{i}Name") == "kind":
            name = mutation.get(f"Param{i}Value")
    want = MUTATION_KINDS.get(str(name), 0) if name is not None else 0
    if not want:
        return True
    have = MUTATION_KINDS["TeamMember"] | (MUTATION_KINDS["Melee"] if spec.melee
                                           else MUTATION_KINDS["Range"])
    if spec.cls in UPGRADED_CLASSES or spec.cls == "Novice":
        have |= MUTATION_KINDS["Human"]
    return want & have == want


# ---------------------------------------------------------------- application

def is_timed(params: dict) -> bool:
    """A StatBonus carrying a duration is a timed cast, not a permanent change.

    The 19 rows named StatBonus are all permanent and use `bonus`. The timed
    ones have names of their own (222 OraStatBonus, 323 StatBonusCast) and use
    `value`.
    """
    return any(k in params for k in ("duration", "Duration"))


def apply_stat_bonus(spec, params: dict):
    """Return a UnitSpec with one stat changed. Specs are frozen, so replace.

    The game keeps the flat bonuses of a stat in one sum and its percentages in
    one list (`CS_Units.AddStat`, `AddStatMult`), and `RecalculateStatMult`
    multiplies the list: (base + flat) * (1 + a/100) * (1 + b/100), whatever the
    order they came in. So a percentage scales the stat and is kept in
    `UnitSpec.mults`, and a flat bonus is added times what is kept there.
    `AddStat` has no case for AttackSpeed or Resistance: a flat bonus on either
    does nothing, and no shipped row has one.
    """
    stat = str_param(params, "stat", "Stat", default="")
    field = STAT_FIELDS.get(stat)
    if field is None:
        return spec
    bonus = param(params, "bonus", "Bonus", "value", "Value")
    percentage = str(params.get("percentage", params.get("Percentage", "false"))).lower() == "true"
    current = getattr(spec, field)
    if field == "resistance" and percentage:
        # `C_StatBonusStatus.ApplyStatus` -> `CS_Units.AddStatMult`, and for
        # Resistance `RecalculateStatMult` hands over to
        # `RecalculateResistance`, which compounds each percentage into what is
        # left: `res + (1 - res) * pct / 100`. A human starts at 0, so "+20%
        # magic defense" is 0.2, where scaling the 0 left it at 0. It stops at
        # 1 and has no floor: below 0 a unit takes more than the damage.
        return dataclasses.replace(
            spec, resistance=min(1.0, current + (1.0 - current) * bonus / 100.0))
    if percentage:
        return spec.scaled(field, max(0.0, 1.0 + bonus / 100.0))
    if field in ("attack_speed", "resistance"):
        return spec
    new = current + bonus * spec.mult(field)
    if field != "armor":        # armour may go below 0, and then adds damage
        new = max(0.0, new)
    return dataclasses.replace(spec, **{field: new})


def swap_attack(spec, p: dict):
    """SwapAttack, `C_SwapAttackSkill.UpdateUnitMeta`: another attack for a unit.

    It writes the unit's base numbers, before any bonus and again at each level:
    the range always, in world units, the damage and the attack speed only if the
    row gives them. The unit keeps the clips it has, and `isRanged` moves nothing
    but the point it shoots from, so a Monk stays a melee unit (294).
    """
    from .attacks import swapped_attack
    given = {field: param(p, key) for field, key in
             (("damage", "damage"), ("attack_speed", "attackSpeed")) if key in p}
    return dataclasses.replace(
        spec, range_world=param(p, "range"), **given,
        attack=swapped_attack(spec.attack, str_param(p, "attackName", default=""),
                              str_param(p, "projectileAddress", default="")))


def swap_summon(spec, summoner):
    """A summoned unit with the attack its `summoner`'s team gives its class."""
    for cls, p in summoner.summon_swaps if summoner is not None else ():
        if cls == spec.cls:
            spec = swap_attack(spec, p)
    return spec


def apply_to_specs(specs: list, mutations: list[dict],
                   rng: random.Random | None = None, gold: float | None = None,
                   hunger: int | None = None) -> list:
    """Apply the stat-changing mutations to a squad's specs.

    Returns new specs; the originals are untouched. Everything that is a hook
    rather than a standing number is handled at agent level by
    `apply_to_agents`.

    Two shapes land here. `StatBonus`/`OraStatBonus` change one stat on
    everyone the `Class` selector covers. `ClassDiversity` changes one stat on
    a single randomly chosen member of its class, by `bonus x count(otherClass)`
    -- the game applies it at fight start and re-picks when that unit dies, so
    reading it as a standing pre-fight change is the approximation here.

    Two more follow the run, and need its state: `gold` and `hunger` (the
    food's hunger level). Without them they do nothing.

      * `HoboFury`: `C_HoboFuryMutation.OnGold` turns a `StatBonus` status on
        for every live unit while `goldAmount >= floor(gold)` and off again
        above it. The shipped row is Damage +30, flat, at 10 gold or less.
      * `UnderFeed` slows every covered unit by `slowValue` percent in a
        fight ("UnderFeeding", a `StatBonus` on Speed); its other half, the
        food, is `under_feed` on `RunState.feed_cost`.
      * `HungerFury` hands its units `C_HungerFurySkill`, whose
        `Food_HungerLevelChanged` sets the bonus to nothing at hunger level 0,
        `lowValue` at 1 and `highValue` above. The shipped row is AttackSpeed
        +40% and +60%.

    Gold and hunger change between fights and not inside one here, so the
    bonus is read once, when the squad's specs are built for the fight.
    """
    rng = rng or random.Random(0)
    classes = sorted({s.cls for s in specs})
    out = list(specs)
    # SwapAttack goes first: it writes the base the bonuses build on.
    for m in sorted(mutations, key=lambda m: m["Name"] != "SwapAttack"):
        name = m["Name"]
        if handler_for_row(m).kind != PASSIVE:
            continue
        p = mutation_params(m)
        if name == "SwapAttack":
            out = [swap_attack(s, p) if applies_to(m, s.cls, rng, spec=s) else s for s in out]
        elif name in ("StatBonus", "OraStatBonus"):
            if is_timed(p):
                continue      # handled as a cast in apply_to_agents
            random_class = (rng.choice(classes)
                            if m.get("Class") == "Random" and classes else None)
            out = [apply_stat_bonus(s, p) if applies_to(m, s.cls, rng, random_class, spec=s) else s
                   for s in out]
        elif name == "ClassDiversity":
            i = diversity_target(out, m, rng)
            bonus = class_diversity_bonus(out, p)
            if i >= 0 and bonus:
                out[i] = apply_stat_bonus(out[i], dict(p, bonus=bonus))
        elif name == "HoboFury":
            if gold is not None and param(p, "goldAmount") >= math.floor(gold):
                out = [apply_stat_bonus(s, p) if applies_to(m, s.cls, rng) else s
                       for s in out]
        elif name == "UnderFeed":
            slow = param(p, "slowValue")
            if slow:
                bonus = {"stat": "Speed", "value": -slow,
                         "percentage": p.get("percentage", "true")}
                out = [apply_stat_bonus(s, bonus) if applies_to(m, s.cls, rng) else s
                       for s in out]
        elif name == "HungerFury":
            if hunger:
                value = param(p, "lowValue") if hunger == 1 else param(p, "highValue")
                bonus = dict(p, value=value)
                out = [apply_stat_bonus(s, bonus) if applies_to(m, s.cls, rng) else s
                       for s in out]
    return out


def under_feed(needed: int, params: dict) -> int:
    """`C_UnderFeedMutation.Modify`, the compositor on `M_Food.needed`.

    `needed * (1 - value / 100)` when `percentage` (the model's default),
    `needed - value` otherwise, through `Math.Round` (to even) and up to at
    least 1. When the rounding leaves the number where it was and it is above
    1, it moves one step the way `value` points, so a small cut on a small
    squad still cuts.
    """
    v = param(params, "value")
    pct = str(params.get("percentage", "true")).lower() == "true"
    out = max(1, round(needed * (1.0 - v / 100.0) if pct else needed - v))
    if out == needed and needed > 1:
        out += -1 if v > 0 else (1 if v < 0 else 0)
    return out


def hobo_fury_active(mutations: list[dict], gold: float) -> tuple:
    """Which held `HoboFury` mutations are on at this purse, for a cache key."""
    return tuple(param(mutation_params(m), "goldAmount") >= math.floor(gold)
                 for m in mutations if m["Name"] == "HoboFury")


# The stats a mutation can move that this sim resolves into a spec, and what a
# reasonable size for each one is, so a caller can normalise them against each
# other. Everything else a mutation might do lands in `apply_to_agents` or in
# `UNIMPLEMENTED`, and shows up here as a zero.
EFFECT_STATS = ("damage", "health", "armor", "attack_speed", "range",
                "speed", "resistance")


def effect_on(specs: list, mutation: dict,
              rng: random.Random | None = None) -> dict:
    """What one mutation would do to this squad, stat by stat.

    Returns the **relative** change in each stat, summed over the squad -- the
    squad's total Damage rises 8%, say -- plus the share of the squad it
    touches and whether the sim models it at all.

    Not a Power delta. `UnitSpec.power` is the game's own strength statistic and
    it is a *stored* number, `Units.Power` plus the item's, so a mutation that
    raises Damage by 15% moves no Power at all and a Power delta would read zero
    for every mutation in the table. What a mutation changes is the stats, so
    that is what this reports.

    The stat deltas only ever fire for `StatBonus` and `OraStatBonus`, which is
    32 of the 1,094 offers across the twelve levels. The other numbers are what
    carries the rest: `kind` is the handler's, and 823 of those 1,094 offers are
    `unimplemented` -- this sim does nothing at all with three quarters of what a
    mutation shop shows, so `implemented` is the honest first thing to tell a
    policy about a slot.
    """
    rng = rng or random.Random(0)
    out = {"kind": UNIMPLEMENTED, "implemented": False, "stats": False,
           "passive": False, "fraction": 0.0,
           **{s: 0.0 for s in EFFECT_STATS}}
    if not specs:
        return out
    try:
        handler = handler_for_row(mutation)
    except UnknownMutation:
        return out
    out["kind"] = handler.kind
    out["implemented"] = handler.kind in (PASSIVE, ACTIVE)
    out["passive"] = (out["implemented"]
                      and mutation["Name"] in PASSIVE_ATTACHING)

    classes = sorted({s.cls for s in specs})
    random_class = (rng.choice(classes)
                    if mutation.get("Class") == "Random" and classes else None)
    touched = [applies_to(mutation, s.cls, rng, random_class) for s in specs]
    if (mutation["Name"] in ("FearTentacle", "ImprovedSciCast", "Tank")
            or mutation["Name"] == "SwapAttack" and _kind_name(mutation) == "Summon"):
        # The row names what is summoned: count who summons it.
        from .actions import SUMMONS
        touched = [SUMMONS.get(s.cls) == mutation["Class"] for s in specs]
    elif mutation["Name"] in ("ChainLightning", "BlindingLightning"):
        # The rows cover every class, and the lightning is the Mage's.
        touched = [s.cls == "Mage" for s in specs]
    elif mutation["Name"] == "LightningChance" and sum(s.cls == "Mage" for s in specs) < 3:
        touched = [False] * len(specs)      # no Mages' skill, no lightning
    out["fraction"] = sum(touched) / len(specs)

    params = mutation_params(mutation)
    if (handler.kind != PASSIVE
            or mutation["Name"] not in ("StatBonus", "OraStatBonus")
            or is_timed(params)):
        # Not a standing stat bonus: a cast, an agent-level passive, or nothing
        # this sim implements. `kind` and `fraction` are all there is to say.
        return out
    after = [apply_stat_bonus(s, params) if hit else s
             for s, hit in zip(specs, touched)]
    out["stats"] = True
    for stat in EFFECT_STATS:
        before_total = sum(getattr(s, stat, 0.0) or 0.0 for s in specs)
        after_total = sum(getattr(s, stat, 0.0) or 0.0 for s in after)
        if before_total:
            out[stat] = (after_total - before_total) / before_total
        elif after_total:
            out[stat] = 1.0
    return out


# --------------------------------------------------- agent-level passives
#
# The game hangs each of these off a named hook, and the hooks are what this
# section reproduces. Read out of `GameAssembly.dll`:
#
#   C_PassiveSkill.OnDamageCreated      fires while this unit's damage is being
#                                       built, so before it lands
#   C_DamageReactionSkill.OnDamageInternal
#                                       subscribes to the victim's
#                                       C_Unit.OnDamage and re-fires OnDamage
#                                       with the *attacker* as its argument
#   C_OnSkillCastedSkill.OnSkillCasted  fires on a skill cast, not on a swing
#   C_BaseOnDeathSkill.OnDeath          fires once, on this unit's death
#
# `C_PassiveSkillMutation<TMutation, TSkill>` is the game's own name for the
# category: a mutation that installs one of these on every unit it covers.
#
# Both damage hooks share one gate, verified in OnDamageCreated and again in
# OnDamageInternal:
#
#   (damage.type & skill.damageType) == skill.damageType   a subset test, so an
#                                       absent damageType matches everything
#   damage.type & Secondary            -> never triggers (splash and knock-on)
#   the other unit is alive, and for the reaction hook, an enemy
#   PseudoRandom.Get(chance)           -> the roll; an absent chance is always

# Which hook each Name hangs off. `apply_to_agents` files the mutation onto the
# matching per-agent list, and the hook reads it back.
ON_ATTACK = ("BuffAttack", "FearsomeAttack", "PassiveStun", "ManaBreak", "MineSweeper")
ON_DAMAGED = ("Craggy", "Untouchable")
ON_CAST = ("BuffOnCasted", "MultiCast", "RandomDamage")
ON_DEATH = ("BuffOnDeath", "StickyBlood", "Revenge")

# `C_RevengeSkill.OnDeath` builds its status with duration -1, for the rest
# of the fight; both engines read this stand-in for "never runs out".
REVENGE_DURATION = 1e9
# Every class group has its levels at 2, 3, 4 and 5 humans (`humansRequired`).
GROUP_MOST = 5
# `C_RetreatSkill`: how close a unit that retreats gets to its Medic.
RETREAT_RANGE = 18.0
STANDING = ("Compensation",)
# `C_CSTankMutation.OnTaunt`, as a Tank's class skill taunts.
ON_TAUNT = ("CSTankTauntedStat", "ManaBurnTaunt", "BlindDefense")

# Every mutation that lands as an agent-level passive rather than a stat. The
# first line is handled in `apply_to_agents` directly; the rest resolve through
# the unit-skill registry, which `handler_for` falls back to, and are listed
# here so "passives off" means all of them and not most of them.
AGENT_PASSIVES = ("ClassDiversity", "ClassDiversityMagicalDamage",
                  "CSLinkStatBonus", "CSLinkDamage", "SeparateSpiritLinker",
                  "CSHealMana", "CSHealPurify", "Overheal",
                  "ModifyDamage", "ResurrectionChance",
                  "Evasion", "StatusEvasion", "Vampirism", "CriticalStrike",
                  "FurySwipe", "ExplodeProjectile", "EventualKnockback",
                  "CooldownReduction", "CastSpeed", "CSRange", "MasterTaunt",
                  "SuperPunch", "Purification", "Revival", "SwapAttack",
                  "PassiveBlock", "DeferredDamage",
                  "RubberProjectile", "ChainLightning", "MedicRetreat",
                  "CasualitiesEating", "FearTentacle", "Impostor",
                  "BlindingLightning", "ImprovedSciCast",
                  "CSBoostAura", "CSDoubleAura", "DodgeAura", "LightningChance")

# The union of everything `disable_agent_passives` strips, which is the same
# thing as everything the shelf is worth: with these inert the shelf measures
# +0.00 levels over 2,000 paired seeds against +0.13 with them live. `effect_on`
# reports membership because `implemented` does not separate it -- 507 of the
# 1,094 offers attach one of these, and another 96 are implemented and attach
# nothing, so a policy told only "this slot is modelled" cannot tell the two
# apart and 96 of the offers it rates are worth nothing.
PASSIVE_ATTACHING = frozenset(
    ON_ATTACK + ON_DAMAGED + ON_CAST + ON_DEATH + STANDING + ON_TAUNT + AGENT_PASSIVES)


def disable_agent_passives() -> None:
    """Put every hook back to `unimplemented`, leaving the offers untouched.

    The shadowing is the point: `handler_for` reads `MUTATION_REGISTRY` before
    it falls back to the unit-skill registry, so a name that only exists in the
    skill registry has to be *inserted* here rather than rewritten in place. An
    earlier version guarded on `name in MUTATION_REGISTRY` and so left evasion,
    vampirism, crit, fury swipe and the two projectile shapes live in the arm
    that was supposed to be the control. Class skills are untouched either way:
    units resolve theirs through `unit_skills.handler_for`, which never looks
    here, so this strips what a *mutation* grants and nothing else.
    """
    from .unit_skills import REGISTRY as SKILLS
    for name in (ON_ATTACK + ON_DAMAGED + ON_CAST + ON_DEATH + STANDING + ON_TAUNT
                 + AGENT_PASSIVES):
        handler = MUTATION_REGISTRY.get(name) or SKILLS.get(name)
        if handler is not None:
            MUTATION_REGISTRY[name] = Handler(UNIMPLEMENTED, note=handler.note)


def _mask(params: dict) -> int:
    from .battle import damage_type_mask
    return damage_type_mask(str_param(params, "damageType", "DamageType"))


def _is_pct(params: dict, *names) -> bool:
    for n in names:
        v = params.get(n)
        if v is not None:
            return str(v).lower() == "true"
    return False


# Where each mechanic keeps its roll. Everything implements `IProbable`, but
# `FearsomeAttack` names the property `percent` and its explicit
# `IProbable.get_chance` is a straight `jmp` to `get_percent`, so the two are
# the same number under different names.
CHANCE_PARAM = {"FearsomeAttack": ("percent", "Percent")}


def chance_of(name: str, params: dict) -> float:
    """The roll a passive gates on. Absent means it always fires."""
    return param(params, *CHANCE_PARAM.get(name, ("chance", "Chance")), default=100.0)


def _gate(battle, params: dict, dtype: int, name: str = "") -> bool:
    """The shared damage gate, plus the chance roll."""
    from .battle import DT_SECONDARY
    mask = _mask(params)
    if mask and (dtype & mask) != mask:
        return False
    if dtype & DT_SECONDARY:
        return False
    chance = chance_of(name, params)
    return chance >= 100.0 or battle.rng.random() * 100.0 < chance


def chance_bonuses(mutations: list[dict], cls: str) -> list[tuple[float, bool]]:
    """The held ChanceIncrease mutations covering `cls`, as (value, percentage)."""
    out = []
    for m in mutations:
        if m["Name"] == "ChanceIncrease" and applies_to(m, cls):
            p = mutation_params(m)
            out.append((param(p, "value"),
                        str(p.get("percentage", "true")).lower() == "true"))
    return out


def boost_chance(chance: float, bonuses) -> float:
    """`C_ChanceIncreaseSkill.Modify`: `chance * (1 + value / 100)` with
    `percentage`, `chance + value` without, held to 0..100, once per bonus."""
    for value, pct in bonuses:
        chance = chance * (1.0 + value / 100.0) if pct else chance + value
        chance = min(100.0, max(0.0, chance))
    return chance


def _boost_hook(name: str, p: dict, bonuses) -> dict:
    for key in CHANCE_PARAM.get(name, ("chance", "Chance")):
        if p.get(key) is not None:
            return {**p, key: boost_chance(float(p[key]), bonuses)}
    return p      # no chance named: the default 100 stays 100


def boost_agent_chances(agent, bonuses) -> None:
    """ChanceIncrease on one unit, after its skills and mutations are on it.

    `C_ChanceIncreaseSkill` decorates the `chance` of every action and
    passive skill its unit has or gains (`IProbable`), and the mutation side
    the `chance` of every held mutation, so here every chance the agent
    carries goes through `boost_chance` once: the crit, each evasion,
    knockback and explosion, the resurrection, and the hooks' rolls. Whether
    a mutation's own skill gets the bonus twice, once on the mutation and
    once on the unit's copy, was not read (`chance_increase_applies_once`).
    """
    if not bonuses:
        return
    if agent.crit_chance:
        agent.crit_chance = boost_chance(agent.crit_chance, bonuses)
    agent.evasions = [(boost_chance(c, bonuses), t, j) for c, t, j in agent.evasions]
    agent.status_evasions = [(boost_chance(c, bonuses), m) for c, m in agent.status_evasions]
    agent.knockbacks = [(boost_chance(c, bonuses), r, s, a, m)
                        for c, r, s, a, m in agent.knockbacks]
    agent.explodes = [(d, r, boost_chance(c, bonuses), m) for d, r, c, m in agent.explodes]
    if agent.resurrect:
        c, hp, pct = agent.resurrect
        agent.resurrect = (boost_chance(c, bonuses), hp, pct)
    for attr in ("on_attack", "on_damaged", "on_cast"):
        setattr(agent, attr, [(n, _boost_hook(n, p, bonuses)) for n, p in getattr(agent, attr)])


def aura_values(cls: str, value: float, mutations: list[dict]) -> tuple[float, float]:
    """What the aura of `cls` gives a unit of the squad and one it summons.

    `C_StatBonusCSGroup.ActivateStatus` asks the held `C_CSAuraModifyMutation`s of
    the class what to change for each unit, and takes the flat changes first.
    CSBoostAura adds its `value` for everyone. CSDoubleAura multiplies, for the
    units of its `targetKind` and `targetClass`: the one row is for summons."""
    held = [(m["Name"], mutation_params(m)) for m in mutations
            if m["Name"] in ("CSBoostAura", "CSDoubleAura") and applies_to(m, cls)]
    value += sum(param(p, "value") for name, p in held if name == "CSBoostAura")
    summons = value
    for name, p in held:
        if name == "CSDoubleAura" and str_param(p, "targetKind") == "Summon":
            summons *= param(p, "multiplier", default=1.0)
    return value, summons


def underdog(team0: list, n_enemies: int, mutations: list[dict]) -> None:
    """`C_UnderdogMutation.OnFightBegin`, once the fight's agents are built.

    With `diff` the enemy team's unit count less the squad's, a positive
    `diff` gives every covered unit an "Underdog" `StatBonus` of
    `amount * diff * coefficient`, flat, on the row's stat (Armor; the
    model's `coefficient` defaults to 1). The units counted are the ones in
    the fight at its start, summoned allies included.
    """
    diff = n_enemies - len(team0)
    if diff <= 0:
        return
    for m in mutations:
        if m["Name"] != "Underdog":
            continue
        p = mutation_params(m)
        bonus = {"stat": p.get("stat") or "Armor",
                 "value": param(p, "amount") * diff * param(p, "coefficient", default=1.0),
                 "percentage": "false"}
        for a in team0:
            if applies_to(m, a.spec.cls):
                a.spec = apply_stat_bonus(a.spec, bonus)


def send_impostor(team0: list, team1: list, mutations: list[dict]) -> None:
    """`C_ImpostorMutation.TryFindNewUnit`, before the fight's own clock starts.

    The unit of the row's class with the most health goes to the far side of the
    enemy farthest from it, whoever stands there, and starts the fight in disguise.
    Until its first attack or the end of `timer` nothing can hurt it, no enemy goes
    for it, it casts nothing, and its damage has the row's bonus (`Battle.reveal`).
    The timer runs from the start of the fight, `FIGHT_DELAY` before the sim's."""
    from .battle import DISGUISE_KEY, FIGHT_DELAY, Buff
    for m in mutations:
        if m["Name"] != "Impostor" or handler_for_row(m).kind != PASSIVE:
            continue
        own = [a for a in team0 if applies_to(m, a.spec.cls)]
        if not own or not team1:
            continue
        p = mutation_params(m)
        unit = max(own, key=lambda a: a.hp)
        foe = max(team1, key=lambda o: (o.x - unit.x) ** 2 + (o.y - unit.y) ** 2)
        unit.x, unit.y = foe.x + unit.spec.body + foe.spec.body, foe.y
        unit.disguised = True
        unit.gain_buff(Buff(param(p, "timer") - FIGHT_DELAY,
                            (("damage", param(p, "value"), _is_pct(p, "percentage")),),
                            DISGUISE_KEY))


# `C_SummonSkill.DetermineTargetPlace`: how far a place outside the room is moved
# again, at most, once it has been brought to the edge.
PLACE_SPREAD = 16.0


def summon_place(layout, grid, size: int, rng: random.Random) -> tuple[float, float] | None:
    """Where `summonTarget` RandomLayoutPlace puts a unit: at a random point of a
    random cell of the squad's zone, taken or not. In a room whose zone is the
    standard 7 by 7 square it is a cell of the column nearest the enemy
    (`TryGetForwardPosition`), and elsewhere any (`TryGetRandomPosition`)."""
    cells = layout.zone("p")
    if not cells:
        return None
    if layout.type == 0 and is_standard_zone(cells):
        front = max(c for _, c in cells)
        cells = [(r, c) for r, c in cells if c == front]
    r, c = rng.choice(cells)
    at = grid.x0 + (c + rng.random()) * grid.tile, grid.y0 + (r + rng.random()) * grid.tile
    inset = inset_of(size)
    inside = ROOM.clamp_world(*at, inset)
    if inside == at:
        return at
    return ROOM.clamp_world(inside[0] + rng.uniform(-PLACE_SPREAD, PLACE_SPREAD),
                            inside[1] + rng.uniform(-PLACE_SPREAD, PLACE_SPREAD), inset)


def is_standard_zone(cells: list) -> bool:
    """`M_RoomLayout.ArePlayerCellsEqual` with layout "-1", which
    `RoomLayouts.CreateReferenceLayout` builds: a square of 7 by 7 cells."""
    top, left = min(r for r, _ in cells), min(c for _, c in cells)
    return {(r - top, c - left) for r, c in cells} == {(r, c) for r in range(7) for c in range(7)}


def before_fight_summons(tables: dict, grid, layout, team0: list, team1: list,
                         mutations: list[dict], rng: random.Random) -> None:
    """`C_BeforeFightSummonMutation.OnFightBegin`: the squad's first unit summons
    one more, that joins the end of `team0`, for this fight only. It pays no mana.

    The new unit is Temporary, so it cannot keep the squad in the fight, and it
    takes the time of its spawn clip to appear. With `pushAway` every unit of
    either side that it lands on is pushed away from it. It is not there yet when
    Underdog counts the sides, which listens to an earlier event."""
    from .battle import LANDING_PUSH, pushed_from, start_spawn, summoned_agent
    for m in mutations:
        if m["Name"] != "BeforeFightSummon" or not team0:
            continue
        p = mutation_params(m)
        for _ in range(int(param(p, "summonCount"))):
            cls = str_param(p, "summonClass")
            new = summoned_agent(tables, team0[0], cls, int(param(p, "summonLevel", default=1)),
                                 temporary=True)
            at = new and summon_place(layout, grid, new.spec.size, rng)
            if not at:
                continue
            new.x, new.y = at
            start_spawn(new, spawn_time(cls), 1.0 / DEFAULT.tick_hz)
            if _is_pct(p, "pushAway"):
                speed, slow = LANDING_PUSH
                for o in team0 + team1:
                    if near(new, o, new.spec.body + o.spec.body):
                        o.knockback = pushed_from(o, *at, speed, slow * o.sustain)
            team0.append(new)


def status_stats(params: dict, numbered: bool = False) -> tuple:
    """The (stat, amount, percentage) triples a status carries.

    `BuffAttack` numbers its pairs -- stat1/value1/percentage1, stat2/... --
    while every other status uses a single unnumbered set. `StickyBlood` names
    several stats at once in one comma-separated `stats`.
    """
    from .battle import STAT_TO_BUFF
    out = []
    if numbered:
        for i in ("1", "2", "3"):
            field = STAT_TO_BUFF.get(str_param(params, "stat" + i, "Stat" + i))
            if field is None:
                continue
            out.append((field, param(params, "value" + i, "Value" + i),
                        _is_pct(params, "percentage" + i, "percentage")))
        if out:
            return tuple(out)
    names = str_param(params, "stat", "Stat", "stats", "Stats", default="") or ""
    pct = _is_pct(params, "percentage", "Percentage")
    amount = param(params, "value", "Value", "bonus", "Bonus", "amount", "Amount")
    for name in str(names).split(","):
        field = STAT_TO_BUFF.get(name.strip())
        if field is not None:
            out.append((field, amount, pct))
    return tuple(out)


def fire_on_attack(battle, attacker, target, dtype: int) -> None:
    """`C_PassiveSkill.OnDamageCreated` for every passive this unit carries."""
    from .battle import DT_HEAL, DT_HEAL_CLASS_SKILL, DT_PHYSICAL, stack_behaviour
    for k, (name, p) in enumerate(attacker.on_attack):
        if dtype & DT_HEAL and not _mask(p):
            continue          # a heal sets off only what asks for one
        if not _gate(battle, p, dtype, name):
            continue
        if name == "BuffAttack":
            # `castTarget` picks which end of the damage the status lands on:
            # Source is the attacker (the armour-stacking rows), Target the
            # victim (the slows and the armour shreds).
            who = (attacker if str_param(p, "castTarget", "CastTarget") == "Source"
                   else target)
            stats = status_stats(p, numbered=True)
            if dtype & DT_HEAL_CLASS_SKILL and not dtype & DT_HEAL:
                # The heal of a Medic with PlagueAntiHeal: the bonus turns round.
                stats = [(stat, -value, pct) for stat, value, pct in stats]
            battle.add_stat_buff(who, param(p, "duration", "Duration"), stats,
                                 source=battle.passive_key(attacker, 1, k, p),
                                 stack=stack_behaviour(p))
        elif name == "FearsomeAttack":
            battle.afflict(target, "panic", param(p, "Duration", "duration"))
        elif name == "PassiveStun":
            battle.afflict(target, "stun", param(p, "duration", "Duration"))
        elif name == "MineSweeper" and dtype & DT_PHYSICAL:
            battle.lay_mine(target, param(p, "radius"), param(p, "damage"), attacker)
        elif name == "ManaBreak":
            target.mana = max(0.0, target.mana - param(p, "amount", "Amount"))


def fire_on_damaged(battle, victim, attacker, dtype: int) -> None:
    """`C_DamageReactionSkill`: the reaction lands on the attacker."""
    from .battle import STACK_PROLONG
    if not attacker.living:
        return
    for k, (name, p) in enumerate(victim.on_damaged):
        if not _gate(battle, p, dtype, name):
            continue
        duration = param(p, "duration", "Duration")
        if name == "Craggy":
            # DebuffType is None/Stun/Silence, and the model's default is
            # Stun (`sim/model_defaults.py`).
            from .model_defaults import CRAGGY_DEBUFF
            debuff = str_param(p, "debuff", "Debuff", default=CRAGGY_DEBUFF)
            battle.afflict(attacker, "silence" if debuff == "Silence" else "stun",
                           duration)
        elif name == "Untouchable":
            # `C_UntouchableSkill.OnDamage`: one status per attacker, prolonged.
            battle.add_stat_buff(attacker, duration, status_stats(p),
                                 source=battle.passive_key(victim, 5, k, p),
                                 stack=STACK_PROLONG)


def fire_on_cast(battle, agent, action) -> None:
    """`C_OnSkillCastedSkill.OnSkillCasted`, after a skill's effect resolves.

    MultiCast repeats nothing itself: `C_MultiCastSkill.MakeFreeCast` gives the
    shares of the mana and of the cooldown back, and the unit casts again when its
    tree next gets there.
    """
    from .battle import stack_behaviour
    for k, (name, p) in enumerate(agent.on_cast):
        if name == "BuffOnCasted":
            battle.add_stat_buff(agent, param(p, "duration", "Duration"),
                                 status_stats(p),
                                 source=battle.passive_key(agent, 2, k, p),
                                 stack=stack_behaviour(p))
        elif name == "MultiCast":
            if action.mass_taunt:
                continue          # `ignoreMulticast`, read before the roll
            chance = param(p, "chance", "Chance")
            if chance <= 0.0 or battle.rng.random() * 100.0 >= chance:
                continue
            agent.mana = min(agent.spec.mana, agent.mana
                             + action.mana_cost * param(p, "saveManaPercent") / 100.0)
            # It writes the time counted, whatever that was.
            action.cooldown_left = max(
                0.0, action.cooldown * (1.0 - param(p, "saveCooldownPercent") / 100.0))
        elif name == "RandomDamage":
            battle.strike_random(agent, param(p, "amount"))


def brace_stats(p: dict) -> tuple:
    """`C_BlindDefenseMutation.Init`: what the Tank itself gets for as long as its
    taunt lasts, one status with the row's armour that leaves it neither speed nor
    attack speed."""
    return (("armor", param(p, "value"), False), ("attack_speed", -100.0, True),
            ("speed", -100.0, True))


def fire_on_taunt(battle, agent, taunted, duration: float) -> None:
    """`C_CSTankMutation.OnTaunt`, one mutation after another over the units a
    Tank's cast reached (`Battle.taunt`), each status for as long as the taunt.

    A unit holds one status per mutation, whichever Tank it came from: another
    taunt only raises its time left. It outlives the Tank that caused it.
    """
    from .battle import Q_NEGATIVE, STACK_PROLONG, Buff
    for k, (name, p) in enumerate(agent.on_taunt):
        source = -2 - 2 * k - agent.team      # `source_key` counts up from 0
        if name == "CSTankTauntedStat":
            # Status evasion rolls every time and leaves a running one as it was,
            # as in `Battle.add_stat_buff`.
            stats = status_stats(p)
            for o in taunted:
                if battle.resists(o, Q_NEGATIVE):
                    continue
                old = next((b for b in o.buffs if b.source == source and b.remaining > 0.0),
                           None)
                if old is not None:
                    old.remaining = max(old.remaining, duration)
                    continue
                o.gain_buff(Buff(remaining=duration, stats=stats, source=source))
        elif name == "ManaBurnTaunt":
            # `M_ManaAttackStatus` qualifies as nothing, so no evasion meets it.
            for o in taunted:
                old = next((x for x in o.attack_tolls if x[0] == source), None)
                if old is not None:
                    old[2] = max(old[2], duration)
                else:
                    o.attack_tolls.append([source, param(p, "manaCost"), duration])
        elif name == "BlindDefense":
            battle.add_stat_buff(agent, duration, brace_stats(p),
                                 source=battle.source_key(agent, 6, k), stack=STACK_PROLONG)


def run_death_passives(agent, battle) -> None:
    """`C_BaseOnDeathSkill.OnDeath`, once, after the unit is confirmed dead."""
    from .battle import STACK_PROLONG, stack_behaviour
    for k, (name, p) in enumerate(agent.on_death_passives):
        if name == "Revenge":
            # `C_RevengeSkill.OnDeath`: every living ally within `radius` of
            # the dead unit gets a "Revenge" status of `amount` damage for the
            # rest of the fight ("increase the damage of allies"), and an ally
            # that has one gets no second ("this bonus doesn't stack").
            radius = param(p, "radius")
            for o in battle.agents:
                if o.team != agent.team or not o.present or o.revenged:
                    continue
                if near(agent, o, radius + agent.spec.body / 2 + o.spec.body):
                    o.revenged = True
                    battle.add_stat_buff(o, REVENGE_DURATION,
                                         (("damage", param(p, "amount"), False),))
            continue
        duration = param(p, "duration", "Duration")
        stats = status_stats(p)
        if not stats:
            continue
        if name == "BuffOnDeath":
            # OnDeath walks the dead unit's own team, with no radius term.
            for o in battle.agents:
                if o.team == agent.team and o.present:
                    battle.add_stat_buff(o, duration, stats,
                                         source=battle.passive_key(agent, 3, k, p),
                                         stack=stack_behaviour(p))
        elif name == "StickyBlood":
            # ApplyStatus takes an `enemy`, inside `radius` of the corpse.
            radius = param(p, "radius", "Radius")
            for o in battle.agents:
                if o.team == agent.team or not o.present:
                    continue
                if near(agent, o, radius + agent.spec.body + o.spec.body / 2):
                    battle.add_stat_buff(o, duration, stats,
                                         source=battle.passive_key(agent, 3, k, p),
                                         stack=STACK_PROLONG)


def try_resurrect(battle, agent) -> bool:
    """`ResurrectionChance`: one roll, once, back at `healthValue`."""
    if agent.resurrected:
        return False
    chance, value, percentage = agent.resurrect
    agent.resurrected = True
    if agent.retreat is not None:
        battle.check_retreat(agent)     # at 0 health
    if battle.rng.random() * 100.0 >= chance:
        return False
    agent.hp = agent.max_hp * value / 100.0 if percentage else value
    blind = agent.has("blind")
    agent.statuses.clear()
    if blind:
        battle.new_attack(agent)
    agent.dots.clear()
    if agent.deferred is not None:
        agent.deferred.left = 0
    # A burn kills a unit before its tree runs, which then calls it a corpse.
    agent.corpse = agent.dying = False
    return agent.hp > 0.0


def refresh_standing(battle, agent) -> None:
    """`Compensation`: a bonus recomputed from the squad, every tick.

    `SetBonus` counts the allies under `healthThreshold` percent of their
    maximum and multiplies the row's bonus by that count, so the buff grows as
    the squad is worn down. It is one status that is replaced, not stacked.
    """
    stats = []
    for name, p in agent.standing:
        if name != "Compensation":
            continue
        threshold = param(p, "healthThreshold", "HealthThreshold") / 100.0
        hurt = sum(1 for o in battle.agents
                   if o.team == agent.team and o.living and o.hp < o.max_hp * threshold)
        if not hurt:
            continue
        for field, amount, pct in status_stats(p):
            stats.append((field, amount * hurt, pct))
    # `C_StatBonusStatus.OnValueChanged` removes the old value and applies the
    # new one, and each keeps the share of health (`Agent.follow_max`). No
    # shipped Compensation row carries Health; this keeps the rule if one does.
    old = agent.standing_buff
    if tuple(stats) == (old.stats if old is not None else ()):
        return
    if old is not None:
        # by identity: two buffs can hold identical numbers, and `remove` would
        # drop whichever compared equal first.
        agent.drop_buffs(lambda b: b is old)
    agent.standing_buff = None
    if stats:
        from .battle import Buff
        agent.standing_buff = Buff(remaining=float("inf"), stats=tuple(stats))
        agent.gain_buff(agent.standing_buff)


def class_diversity_bonus(specs: list, params: dict) -> float:
    """`bonus x count(otherClass)`, the multiplier `TryFindNewTarget` applies.

    Verified: the method looks up the `otherClass` group, takes its unit count,
    converts it to a float and multiplies the row's bonus by it, then applies
    the result to **one randomly chosen unit** of the mutation's own Class.
    """
    other = str_param(params, "otherClass", "OtherClass", default="")
    count = sum(1 for s in specs if getattr(s, "cls", None) == other)
    return param(params, "bonus", "Bonus", "value", "Value") * count


def diversity_target(specs: list, mutation: dict, rng) -> int:
    """Which squad member a ClassDiversity row lands on, or -1 for none.

    `TryFindNewTarget` takes `RND.Element` of the mutation Class's group, so it
    is one unit, chosen at random, not the whole class. The game re-picks when
    that unit dies; this picks once, before the fight.
    """
    hits = [i for i, s in enumerate(specs) if applies_to(mutation, s.cls, rng)]
    return rng.choice(hits) if hits else -1


def dodge_aura(agents: list, m: dict) -> None:
    """DodgeAura (`C_DodgeAuraMutation`): every unit of the side outside the Dodgers'
    group, a summoned one too, has a status for good that is an Evasion of its own
    (`C_DodgeSkillStatus`), without a jump back. Its chance is `chanceMultiplier` for
    each level of the group, so nothing with a single Dodger."""
    from .unit_skills import evasion_entry
    level = min(sum(1 for a in agents if a.spec.cls == m["Class"]), GROUP_MOST) - 1
    if level < 1:
        return
    entry = evasion_entry({"chance": param(mutation_params(m), "chanceMultiplier") * level})
    for a in agents:
        a.summon_evasions += (entry,)
        if a.spec.cls != m["Class"]:
            a.evasions.append(entry)


def storm_of(agents: list, p: dict) -> tuple[float, float] | None:
    """LightningChance (`C_LightningChanceSkill.Init`): the chance and the damage of a
    unit's lightning, a share of what the three Mages of a cast do together. Without a
    group of Mages there is none."""
    skill = next((act for a in agents if a.spec.cls == "Mage" for act in a.actions
                  if act.name == "Mage"), None)
    if skill is None:
        return None
    return param(p, "chance"), 3 * float(skill.params["damage"]) * param(p, "percent") / 100.0


def mass_taunt(agents: list, p: dict) -> None:
    """Mass Taunt (666, `C_MasterTauntMutation`) on the squad's Tanks.

    Their class skill reaches the whole room, and all of them that are ready cast
    together. It lasts `tanksMassTauntBonus` seconds more for each full
    `tanksAmount` of Tanks in the squad, and each use in a fight adds
    `massTauntCooldownTimer` to the cooldown. `durationMult` and `cooldownMult`
    are in the row, and no code reads them.
    """
    tanks = [act for a in agents for act in a.actions if act.name == "Tank"]
    size = int(param(p, "tanksAmount"))
    extra = (len(tanks) // size if size > 0 else 0) * param(p, "tanksMassTauntBonus")
    for act in tanks:
        act.mass_taunt = True
        act.cooldown_step = param(p, "massTauntCooldownTimer")
        # A copy: the squad's Tanks share the dict.
        act.params = {**act.params, "duration": param(act.params, "duration") + extra}


def apply_to_agents(agents: list, mutations: list[dict],
                    rng: random.Random | None = None) -> dict[str, int]:
    """Apply agent-level mutation passives. Returns a count per kind."""
    from .battle import MUTATION_PLACE
    rng = rng or random.Random(0)
    classes = sorted({a.spec.cls for a in agents})
    specs = [a.spec for a in agents]
    counts: dict[str, int] = {}
    # First, whatever the order held: CSTauntTime and CooldownReduction read it.
    for m in mutations:
        if m["Name"] == "MasterTaunt" and handler_for_row(m).kind == PASSIVE:
            mass_taunt(agents, mutation_params(m))
    # CooldownReduction goes last: `C_CooldownReductionSkill.Init` decorates the
    # actions the unit has and `DecorateSkill` each one it gains later.
    for place, m in sorted(enumerate(mutations, 1),
                           key=lambda x: x[1]["Name"] == "CooldownReduction"):
        name = m["Name"]
        h = handler_for_row(m)
        counts[h.kind] = counts.get(h.kind, 0) + 1
        p = mutation_params(m)
        p[MUTATION_PLACE] = place
        if name in ("StatBonus", "OraStatBonus") and is_timed(p):
            # A timed stat mutation becomes an action, like a class skill.
            from .actions import Action
            from .attacks import skill_clips
            from .unit_skills import EFFECT_BUILDERS, READY_OF
            random_class = (rng.choice(classes)
                            if m.get("Class") == "Random" and classes else None)
            for a in agents:
                if not applies_to(m, a.spec.cls, rng, random_class):
                    continue
                a.actions.append(Action(
                    name=f"Mutation:{name}", tree_name="NC-Skill",
                    range_world=0.0,
                    cooldown=param(p, "cooldown", "Cooldown"),
                    mana_cost=param(p, "manaCost", "ManaCost", "manacost"),
                    effect=EFFECT_BUILDERS["buff_self"](p), params=p, priority=UNIT_SKILL,
                    ready=READY_OF["buff_self"],
                    clips=skill_clips(a.spec.attack.avatar, name),
                ))
            continue
        if h.kind == ACTIVE:
            # `C_ActiveSkillMutation<TMutation, TSkill>`: each covered unit gets
            # the skill, with the row's own numbers, as an action of its own,
            # the way a unit's Skills.json entry becomes one. Until 2026-11-06
            # these rows (Stun, ManaBurn, Venom, Juggernaut, ShiftingEffect,
            # StatBonusCast, Animate, Panic) counted as implemented and nothing
            # applied them (`tools/audit_mutations.py`).
            from .unit_skills import active_action
            if name == "Tank":
                for a in agents:
                    a.summon_skills += ((m["Class"], "TankSkill", p),)
                continue
            if h.effect in ("direct", "aoe") and not param(p, "damage", "Damage"):
                # Juggernaut (304) is `M_ContinuousAttackSkill`, a spell of
                # repeated attacks with no damage of its own, which the generic
                # direct effect cannot express: left out rather than cast as a
                # no-op that spends mana.
                continue
            random_class = rng.choice(classes) if m.get("Class") == "Random" and classes else None
            for a in agents:
                if applies_to(m, a.spec.cls, rng, random_class):
                    act = active_action(name, p, a.spec, priority=UNIT_SKILL)
                    if act is not None:
                        a.actions.append(act)
            continue
        if name == "StatBonus" and _kind_name(m) == "Summon":
            # The grid's summon nodes: what the team's summons get, carried by
            # every unit that can summon (`battle.summon_bonus`). Percentages
            # of health, damage and attack speed are all the rows hold.
            field_ = STAT_FIELDS.get(str(str_param(p, "stat", "Stat", default="")))
            if (field_ in ("health", "damage", "attack_speed")
                    and _is_pct(p, "percentage", "Percentage")):
                bonus = param(p, "bonus", "Bonus", "value", "Value")
                for a in agents:
                    if applies_to(m, a.spec.cls, rng, None):
                        a.summon_bonus.append((field_, bonus))
            continue
        if h.kind != PASSIVE or name in ("StatBonus", "OraStatBonus"):
            continue
        if name == "SwapAttack":
            # The squad's own units got theirs in `apply_to_specs`.
            if _kind_name(m) == "Summon":
                for a in agents:
                    a.summon_swaps += ((m["Class"], p),)
            continue
        if name == "FearTentacle":
            for a in agents:
                a.summon_fears += ((m["Class"], param(p, "duration")),)
            continue
        if name == "ImprovedSciCast":
            for a in agents:
                a.sci_magic = True
            continue
        if name == "DodgeAura":
            dodge_aura(agents, m)
            continue
        if name in ("CSBoostAura", "CSDoubleAura"):
            continue          # `aura_values`, from apply_class_skills
        if name == "ClassSkill":
            continue          # a class skill, attached in apply_class_skills
        if name == "ClassDiversity":
            continue          # a standing stat change, done in apply_to_specs
        if name == "ClassDiversityMagicalDamage":
            # Same rule as ClassDiversity, but the bonus is to magical damage,
            # which is not a UnitSpec field, so it lands on the agent instead.
            from .battle import DT_MAGICAL
            i = diversity_target(specs, m, rng)
            bonus = class_diversity_bonus(specs, p)
            if i >= 0 and bonus:
                agents[i].damage_bonus.append(
                    (DT_MAGICAL, bonus, _is_pct(p, "percentage", "Percentage")))
            continue
        if name == "CasualitiesEating":
            # `C_CasualitiesMutation.IsUnitMatch`: everyone but the summons, whatever
            # the row's class. Food without end, unless a run says otherwise
            # (`RunState.fight`).
            from .battle import STAT_TO_BUFF, Meal
            value, pct = param(p, "bonusValue"), _is_pct(p, "bonusPercentage")
            meal = Meal(lost=param(p, "humansLost"), percentage=_is_pct(p, "percentage"),
                        stats=tuple((STAT_TO_BUFF[s.strip()], value, pct)
                                    for s in str_param(p, "stats").split(",")))
            for a in agents:
                a.meal = meal
            continue
        random_class = rng.choice(classes) if m.get("Class") == "Random" and classes else None
        for a in agents:
            if not applies_to(m, a.spec.cls, rng, random_class):
                continue
            if name in ON_ATTACK:
                a.on_attack.append((name, p))
            elif name in ON_DAMAGED:
                a.on_damaged.append((name, p))
            elif name in ON_CAST:
                a.on_cast.append((name, p))
            elif name in ON_DEATH:
                a.on_death_passives.append((name, p))
            elif name in STANDING:
                a.standing.append((name, p))
            elif name in ON_TAUNT:
                a.on_taunt.append((name, p))
            elif name == "ModifyDamage":
                a.damage_bonus.append((
                    _mask(p), param(p, "Value", "value", "amount", "Amount"),
                    _is_pct(p, "percentage", "Percentage")))
            elif name == "Sustain":
                # `C_SustainSkill.OnBeforeKnockback`: see `Agent.sustain`.
                a.sustain = param(p, "slowMult", default=1.0) or 1.0
            elif name == "ResurrectionChance":
                a.resurrect = (param(p, "chance", "Chance"),
                               param(p, "healthValue", "HealthValue"),
                               _is_pct(p, "percentage", "Percentage"))
            elif name == "CSLinkStatBonus":
                # `C_CSLinkStatBonusSkill.OnCasted` buffs the cast's targets of
                # `targetClass` for the class skill's own duration, so it rides
                # along on the caster's class-skill action.
                a.cs_link_bonus.append(p)
            elif name == "CSLinkDamage":
                a.cs_link_damage.append((param(p, "damage", "Damage"),
                                         param(p, "radius", "Radius")))
            elif name == "SeparateSpiritLinker":
                a.takes_for_link = param(p, "separateShare", "SeparateShare")
            elif name == "CSHealMana":
                a.heal_mana.append((param(p, "value", "Value"),
                                    _is_pct(p, "percentage", "Percentage")))
            elif name == "CSHealPurify":
                a.heal_purges = True
            elif name == "Overheal":
                a.overheals = True
            elif name == "Evasion":
                from .unit_skills import evasion_entry
                a.evasions.append(evasion_entry(p))
            elif name == "StatusEvasion":
                from .unit_skills import status_evasion_entry
                a.status_evasions.append(status_evasion_entry(p))
            elif name == "Vampirism":
                from .unit_skills import vampirism_entry
                a.vampirisms.append(vampirism_entry(p))
            elif name == "Regeneration":
                # `C_PassiveSkillMutation<M_RegenerationMutation,
                # M_RegenerationSkill>`: `value` of `stat` every `period`. No
                # `Mutations.json` row is one; the grid's Mana regeneration is.
                # An agent keeps one regeneration, and only the enemy Samurai
                # carry their own, so a squad's slot is free.
                if a.regen is None:
                    a.regen = (str_param(p, "stat", default="Mana"),
                               param(p, "period", default=10.0),
                               param(p, "value", default=0.0))
            elif name == "CriticalStrike":
                a.crit_chance = max(a.crit_chance, param(p, "chance", "Chance"))
                a.crit_mult = max(a.crit_mult, param(p, "mult", "value", default=1.0))
            elif name == "FurySwipe":
                a.fury_per_stack += param(p, "amount")
            elif name == "SuperPunch":
                from .battle import Punch
                a.punch = Punch(cooldown=param(p, "cooldown", "Cooldown"),
                                mana_cost=param(p, "manaCost", "ManaCost"),
                                mult=param(p, "mult", default=1.0))
                a.treeless.append(a.punch)
            elif name == "Purification":
                # The row clears what is Negative and leaves what is Positive.
                from .battle import Cleanse
                a.treeless.append(Cleanse(cooldown=param(p, "cooldown", "Cooldown"),
                                          mana_cost=param(p, "manaCost", "ManaCost")))
            elif name == "PassiveBlock":
                from .battle import Ward, damage_type_mask
                a.ward = Ward(cooldown=param(p, "cooldown", "Cooldown"),
                              mana_cost=param(p, "manacost", "manaCost", "ManaCost"),
                              mask=damage_type_mask(str_param(p, "damageType")))
                a.treeless.append(a.ward)
            elif name == "DeferredDamage":
                from .battle import Deferred
                period = param(p, "tickDelay")
                a.deferred = Deferred(period, int(param(p, "duration") / period + 1e-6))
            elif name == "Revival":
                from .battle import Revival
                a.revival = Revival(cooldown=param(p, "cooldown", "Cooldown"),
                                    mana_cost=param(p, "manaCost", "ManaCost"),
                                    value=param(p, "healthValue"),
                                    percentage=_is_pct(p, "percentage"))
                a.treeless.append(a.revival)
            elif name == "MedicRetreat":
                # `improveHealValue` is 0 in the row, so there is no ImprovedHeal.
                from .actions import Action
                from .battle import Retreat
                act = Action(name=name, tree_name="NC-PassiveSkill", range_world=RETREAT_RANGE,
                             cooldown=0.0, mana_cost=0.0, effect=None, params=p,
                             priority=(DODGER_RETREAT if any(x.name == "Dodge" for x in a.actions)
                                       else RETREAT))
                a.actions.append(act)
                a.retreat = Retreat(param(p, "statThreshold"), param(p, "statLimit"),
                                    param(p, "chance"), act)
            elif name in ("RubberProjectile", "ChainLightning"):
                # `RubberBulletAddon`, on every shot of the unit or on the lightning
                # of its class skill, which only the Mage has.
                from .attacks import lightning_ray
                from .battle import Rebound
                bounce = Rebound(int(param(p, "reboundCount")), param(p, "damageReduction"),
                                 a.spec.attack.ray if name == "RubberProjectile"
                                 else lightning_ray())
                if name == "RubberProjectile":
                    a.rebounds = bounce
                else:
                    a.chain = bounce
            elif name == "LightningChance":
                a.storm = storm_of(agents, p)
            elif name == "BlindingLightning":
                a.blinds = param(p, "duration")
            elif name == "ExplodeProjectile":
                from .unit_skills import explode_entry
                a.explodes.append(explode_entry(p))
            elif name in ("EventualKnockback", "PassiveKnockback"):
                from .unit_skills import knockback_entry
                a.knockbacks.append(knockback_entry(p))
            elif name == "CooldownReduction":
                # `C_CooldownReductionSkill.Modify`: max(0, cooldown * (1 -
                # value/100)) with `percentage`, else max(0, cooldown - value),
                # on the actions whose `SkillType` is in the row's `skillType`.
                # The shipped row (214) says `Skill` (ClassSkill | ActiveSkill |
                # PassiveSkill), so the default attack, `Attack`, keeps its
                # cooldown; until 2026-11-06 it was cut too, which was 11% more
                # attack speed on every unit.
                mask = SKILL_TYPES.get(str_param(p, "skillType", default="Any"), 15)
                value = param(p, "value", "percent", default=0.0)
                pct = _is_pct(p, "percentage", "Percentage")
                for skill in a.treeless if mask & 4 else ():
                    skill.cooldown = max(0.0, skill.cooldown * (1.0 - value / 100.0) if pct
                                         else skill.cooldown - value)
                for act in a.actions:
                    kind = 1 if act.name == "attack" else (2 if act.priority == CLASS_SKILL else 4)
                    if mask & kind:
                        act.cooldown = max(0.0, act.cooldown * (1.0 - value / 100.0) if pct
                                           else act.cooldown - value)
                        if pct:
                            # It scales the group's cooldown as Mass Taunt left it.
                            act.cooldown_step *= max(0.0, 1.0 - value / 100.0)
            elif name == "CastSpeed":
                # `C_CastSpeedMutation.Modify` on the class-skill group's
                # `castSpeed`: max(0, speed * (1 + value/100)) with `percentage`,
                # else max(0, speed + value). Only the groups that summon read
                # it, for the clip of what they summon (`Battle.start_spawn`),
                # so 218 makes the Scientists' tower appear four times faster.
                value = param(p, "value", "Value")
                for act in a.actions:
                    if act.priority == CLASS_SKILL:
                        act.cast_speed = max(0.0, act.cast_speed * (1.0 + value / 100.0)
                                             if _is_pct(p, "percentage", "Percentage")
                                             else act.cast_speed + value)
            elif name == "CSRange":
                # `C_CSRangeMutation.SetupCsGroup` sets the class-skill group's
                # range to the row's, and `C_HealCSkill.Init` leaves a range that
                # is not 0 as it is.
                for act in a.actions:
                    if act.medic:
                        act.range_world = param(p, "range", "Range")
            elif name == "PlagueAntiHeal":
                # `C_PlagueAntiHealSkill.Init` puts `C_PlagueHealCSkill` in the place
                # of the Medic's class skill, with the group, the range, the cooldown
                # and the mana of the heal, and clips of its own.
                from .actions import effect_plague
                from .attacks import skill_clips
                for act in a.actions:
                    if act.heals:
                        act.name, act.effect, act.own_pace = "Plague", effect_plague, True
                        act.params = {**act.params, "mult": param(p, "mult", default=1.0)}
                        act.clips = skill_clips(a.spec.attack.avatar, "Plague")
            elif name == "CSTauntTime":
                # `C_CSTauntTimeMutation.Handle(M_TankCSGroup)` sets the group's
                # duration to duration + value, or duration + value * duration *
                # 0.01 with `percentage`, once the group has a level (three Tanks
                # in Default). The Tank class skill is the sim's timed armour
                # buff, so the buff lasts that much longer. The params dict is
                # shared by every Tank of the squad, so each action gets a copy.
                # With Mass Taunt it adds nothing: `RefreshDuration` starts from
                # the table's duration again.
                for act in a.actions:
                    if act.name != "Tank" or act.mass_taunt:
                        continue
                    d = param(act.params, "duration")
                    add = param(p, "value", "Value")
                    if _is_pct(p, "percentage", "Percentage"):
                        add *= d * 0.01
                    act.params = {**act.params, "duration": d + add}
    return counts


def coverage(tables: dict) -> dict:
    """How many mutation definitions are handled, by kind."""
    counts: dict[str, int] = {}
    unknown: set[str] = set()
    for m in tables["SimpleMutations"]:
        try:
            kind = handler_for_row(m).kind
        except UnknownMutation:
            unknown.add(m["Name"])
            kind = "UNREGISTERED"
        counts[kind] = counts.get(kind, 0) + 1
    return {"by_kind": counts, "unregistered": sorted(unknown)}
