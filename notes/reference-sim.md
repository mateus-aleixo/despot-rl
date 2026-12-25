# The reference battle sim

`sim/` is the readable, slow implementation. Its job is to be the oracle the
fast Rust core is differential-tested against, so it is written to be diffed
against the decompiled game rather than to run quickly.

    sim/data.py         ruleset loading and the game's own override layering
    sim/spec.py         unit + item -> resolved stats
    sim/nav.py          room grid, A*, waypoint following
    sim/orca.py         RVO2 / ORCA local avoidance
    sim/bt.py           NodeCanvas behaviour tree executor
    sim/bt_leaves.py    the trees' conditions and actions, bound to sim state
    sim/attacks.py      what each attack does and how long its animations last
    sim/actions.py      the default attack and the class skills
    sim/unit_skills.py  per-unit skills from Skills.json
    sim/mutations.py    run-level mutations
    sim/battle.py       the fixed-timestep loop
    sim/run.py          levels, rooms, economy, shops, progression
    sim/assumptions.py  every number that is still a guess

Run `tools/validate_sim.py` for the check suite and `tools/smoke_battle.py` for
a single narrated fight.

## What is verified against the game

Each of these was read out of `GameAssembly.dll` or the shipped data, not
inferred:

- **Damage.** `CS_Damage.Apply` runs resistance, then armor.
  - resistance: `amount = (1 - resistance) * amount`
  - armor: `amount = max(amount - (armor + bonusArmor) * armorMult, min(max(amount, 0), 1.0))`
  - So armor is a flat subtraction with a floor of 1 damage, and resistance is a
    multiplicative fraction. `DamageType` is a flags enum (Physical 1, Magical 2,
    Direct 4, Heal 8, Reflected 16, Mana 32, CantBeEvaded 128, ...).
- **In-range test.** `C_Action.InRange`: the range plus both bodies, see
  "Scale" at the end.
- **What SkillRange is.** `C_Action.get_SkillRange` returns the class-skill
  group's range if there is one, otherwise `M_Unit.get_range`, i.e. the unit's
  own composed Range stat.
- **Stat composition.** Novice Speed 80 + broadsword Speed 20 = 100, which is
  exactly `UnitMovement.speed` on the shipped Swordsman prefab. An item's base
  value adds; its `*PerLevel` term does **not**, except for Range.
  `CS_Item.GetBonus` is `value * powf(perLevel/100 + 1, level - 1)`, a
  compounding percentage, and `CS_Item` is one Apply function per stat with
  five different rules between them. The table is in the progression section
  below. This was modelled as a flat `+ perLevel * (level - 1)` for every stat,
  which is right for none of them.
- **Scales.** A layout cell is 24 world units, a point of Range is 16, and a
  path node is 6. Speed is world units per second. See "Scale" at the end.
- **Steering parameters.** From the prefabs: `agentTimeHorizon 0.5`,
  `maxNeighbours 10`, `priority 0.5`, and for each point of a unit's Size
  `RVOController.radius 6` and `UnitMovement.pickNextWaypointDist 12`.
- **Class skill mapping.** `Meta.Classes[cls].Skill` names each class's skill
  and `ClassSkills.json` gives its parameters per level, selected by
  `HumansRequired` against the squad's count of that class.
- **Mana is taken through the damage pipeline.**
  `CS_Damage.InflictDamage` tests `DamageType.Mana` (0x20) and routes that
  branch to `get_mana`/`set_mana`. It only takes mana away (see "Mana").

## What is still a guess

All of it is in `sim/assumptions.py`, with the reason and the way to settle it.
The ones that matter most:

- **AttackSpeed's meaning.** Read as attacks per second, so the common 0.5
  becomes one swing every 2 s. It could be a cooldown in seconds instead, which
  would be 4x faster.
- **Tick rate.** Unity's 50 Hz default; the game may override it.
- **Targeting.** Read and built since 2026-12-11, see "Choosing targets" at
  the end.
- **Attack and recovery animation lengths, and projectile speed.** Read from the
  clips and the prefabs since 2026-12-11, see "How attacks work" at the end.
- **When the cooldown starts.** At the swing, not after recovery. Reasoned from
  `M_Action.elapsedCooldown`, not read. See below.
- **Whether a unit re-targets mid-swing.** It does not while its target lives
  (read 2026-12-11, see the end).

## Fidelity gaps beyond the assumptions

- **No obstacles.** Every node of a standard room is floor in the game's own
  graph. The boss and quest rooms with walls inside are treated the same.
- **The long tail.** All 10 class skills, 92% of per-unit skill uses and the
  mutation tables are in, the last of it in the agent-level passives section at
  the end of this file. What remains is bespoke: 20 skill uses (Devour, in since
  2026-12-22, Feast, heal inversion, target marking) and 70 of 155 mutation definitions -- the
  economy, taunt and threat, the projectile shapes, and the class-skill
  variants. `remover` and `cloner` are still the two merge strategies
  `sim/data.py` refuses to fake, but no file in the Default ruleset uses them.
- **The bespoke skill trees are unused.** NC-MageCSkill,
  NC-DodgeCSkill and friends build and are leaf-complete, but class skills run
  through the generic NC-Skill tree instead, since they share its leaves.
  (NC-DodgeCSkill runs since 2026-12-24.)

## Behaviour so far

Fights terminate, are deterministic per seed, and reconcile arithmetically:
6 broadswords vs 6 Mancrack deals 1242 damage, which is exactly 18 hits of
(80 - 11 armor). Composition already produces a real gradient rather than a
degenerate one:

| squad | vs 6 Mancrack | vs 10 Mancrack |
|---|---|---|
| 6 broadsword | 12/12 | 12/12 |
| 6 gun | 0/12 | 0/12 |
| 3 broadsword + 3 gun | 12/12 | 0/12 |
| 4 broadsword + 2 crossbow | 12/12 | 5/12 |

The gun squads lose because a gun human is 70 hp and 1 armor -- the gun adds no
health -- against Mancrack's 200 hp and 11 armor. They do fire first. Shooters
being glass cannons that need a front line is a genuine consequence of the data,
not a sim bug, and it is the sort of thing the placement policy should discover.

## Throughput, and why the Rust core is needed

About 2,000 ticks/s single-threaded, roughly 150 ms per battle, after the
behaviour trees and class skills. A full 12-level
run is on the order of 80 fights, so ~9 s of wall time per run. Hierarchical RL
over a million runs would be around 100 days on one core. That is the entire
argument for the native core; this implementation stays as the oracle.

## Behaviour trees

`sim/bt.py` executes the game's own NodeCanvas trees; `sim/bt_leaves.py` binds
their leaves to sim state. Units run **NC-BaseUnit with NC-DefaultAttack
injected** into the empty dynamic Selector under `BinarySelector<CanFight>` --
the slot `C_Unit.TryResolveAction` fills at runtime with the unit's resolved
actions.

**All 27 shipped trees build**, and node coverage is complete: Sequencer,
Selector (both with `dynamic`), SwitchSequence, Parallel, Switch, Guard,
Interruptor, ConditionalEvaluator, BinarySelector, Optional, ConditionNode,
ActionNode, SubTree.

Leaf coverage, checked by `tools/validate_sim.py` so it cannot rot:

| | types | uses |
|---|---|---|
| implemented | 28 | 207 |
| declared unmodelled (knockback, stun, panic, shop flow, class skills) | 39 | 52 |
| **unknown** | **0** | **0** |

An undeclared leaf raises rather than silently doing nothing, so a tree that
quietly stops behaving cannot be mistaken for one that works.

### What the trees changed

The hand-written attack loop was wrong in shape. NC-DefaultAttack is:

    Sequencer
      Sequencer [dynamic]
        Selector [dynamic]      ReadyToAct, else FollowPath
        Selector                StopIfRunning, else IsNotOnCooldownContinuous
      Guard "AttackGuard"
        SwitchSequence
          StartExecution
          Sequencer  Interruptor<!IsStillApplicable> -> WaitForAnimation, then AfterAttackAnimation
          Sequencer  WaitForAnimation, then AfterRecoveryAnimation

So a swing is three phases -- attack animation, damage on
`AfterAttackAnimation`, then a recovery animation -- not a single windup. The
outer `dynamic` Sequencer re-checks range every tick, so a unit whose target
walks away drops back to FollowPath, while the inner `SwitchSequence` runs
under a `Guard` and is *not* re-evaluated, so a swing already begun completes
unless the Interruptor aborts it.

### The cooldown question

`AfterRecoveryAnimation` looked like where the cooldown starts, which would make
the cycle `cooldown + attack + recovery` = 3.17 s and leave AttackSpeed with no
relation to the observed swing rate. `M_Action` carries both `cooldown` and
**`elapsedCooldown`** -- elapsed time since the cast, not a countdown begun
after recovery -- so the sim starts it at `StartExecution` and lets it run
through both animations. The cycle is then
`max(attack_period, attack_anim + recovery_anim)`, which for the common
AttackSpeed 0.5 is exactly 2 s, and the measured swing interval is 2.00 s.

The binary confirms it (2026-12-11). `StartExecution` stores the fight time in
`castStartTime`, and `MaybeCommitCast` sets `elapsedCooldown` to the time since
then. The default attack commits as its swing starts and a skill as its first
animation ends, so both count from the start.

### Animation lengths

Each unit's own clips since 2026-12-11, see "How attacks work" at the end of this
file.

### Two test traps worth remembering

Both cost a debugging round and neither was a sim bug:

- Pooling both teams' damage events makes the swing interval look like
  `[0.0, 2.0, 0.0, 2.0]`, because both sides engage simultaneously and swing on
  the same tick. Filter by team.
- The Interruptor could not be exercised through a live battle while `step()`
  re-targeted every tick. Since 2026-12-11 the trees choose the targets, and
  `tools/validate_sim.py` checks a swing whose target leaves or dies.

## Class skills

`sim/actions.py` resolves them; the battle loop applies them. All 10 player
class skills are implemented and all 10 demonstrably take effect.

The mapping is exact, not guessed: `Meta.Classes[cls].Skill` names the skill,
and `ClassSkills.json` gives its parameters per level with `comment1..6` naming
the columns. The level is the highest row whose `HumansRequired` the squad's
count of that class meets, so 5 Warriors give CriticalStrike L4 (55% chance,
4x damage). Plant is the only class with no skill, which matches its items:
all six have zero stats, so a "Plant human" is a naked Novice.

| class | skill | kind | what it does |
|---|---|---|---|
| Warrior | CriticalStrike | passive | chance% to deal value x damage |
| Shooter | ASAura | passive | +value% attack speed, side-wide, summons too |
| Dodger | Dodge | active | set off by a Physical blow: it does nothing and the unit jumps back, every `cooldown` s |
| Medic | Heal | active | walk to the nearest hurt ally and heal it |
| Mage | Mage | active | magical damage, so resistance not armor |
| Thrower | Bomb | active | magical AoE at the target, `radius` from the table |
| Tank | Tank | active | timed self buff, +armor% and a speed penalty |
| Monk | SpiritLink | active | three Monks link themselves and N units, who share share% of the damage ("The Monks' link" below) |
| Cultist | Cultist | active | summon a Tentacle of `tentacle level` |
| Scientist | Scientist | active | summon a SciTower of `tower level` |

### Actions, not a bolted-on system

The trees made this straightforward. NC-DefaultAttack, NC-Skill and
NC-HealCSkill all drive the *same* `BT.DefaultAttack.*` leaves -- the leaves are
generic and what differs is the action bound to them. So a unit is now a list of
actions, each with its own range, cooldown, mana cost and effect, and each gets
its own subtree inside the base tree's dynamic Selector. That Selector is the
priority list `C_Unit.TryResolveAction` fills, and `ActionScope` binds the
action the way the runtime binds an `M_Action`. No new leaves were needed.

### Mana

Read in the game's code on 2026-12-23. Until 2026-12-24 a unit of the sim started a fight with no
mana and gained half a point for each point of health it took or cost. Both rates were guesses, and
the levels measured before that day have them ("The start of a fight").

A unit starts a fight with all its mana, and damage brings none:

- `CS_Units.PopulateUnitModel` (0x18052C4C0, at 0x18052CD83) gives a new unit the same number for
  its mana and its maximum.
- `C_Unit.AfterFight` (0x18088A630, at 0x18088A74B) fills the mana of the units that live.
  `C_Unit.BeforeFight` (0x180889F80) only cuts what is above the maximum.
- A damage with the type `Mana` is made in two places, ManaBurn and ManaBreak, and
  `CS_Damage.InflictDamage` (0x180523CC0) takes that mana away. None of the 61 places that make an
  `M_Damage` gives mana.
- In a fight mana comes back from Regeneration, from CSHealMana (325) and from what MultiCast gives
  back, and it changes with the maximum.

So every unit can pay for its first casts at once, and after them only Regeneration pays for more.

## Two bugs the class-skill work surfaced

Both were mine, both were silent, and both changed real numbers.

### Item AttackSpeed is a percentage, not an addition

Item `AttackSpeed` values run -40..+70 and the heaviest weapons carry negative
ones (opm-costume: -40% at 300 damage). Composing them additively onto the
unit's 0.5 gave `lance` a 0.02 s period (6075 dps) and `throwing-grenade` an
infinite one (it never attacked at all). Corroborated by the ASAura class skill,
which uses the same convention explicitly (`percentage=true`, values 10-70).
Fixed, and DPS now tracks item Cost sensibly: broadsword 4 gold -> 40 dps,
chainsaw 18 -> 121, guts-sword 38 -> 136, plant-leaf 1 -> 10.

### Agent radius made whole classes unable to attack

Replaced on 2026-12-11: the prefab's radius of 6 was right, and the missing part
was the two bodies in the range test ("Scale" at the end).

The in-range test is centre-to-centre, so a weapon whose reach is below the
minimum separation of two bodies can never land a hit. At the prefab's
`RVOController.radius: 6`, that minimum is 12, which silently disabled:

- all five shipped Dodger weapons (reach 9)
- octopus-claws (reach 6)
- 29 unit rows, including both Despot boss forms, DeathKnight and Samurai

The Dodger squad was doing 394 damage and losing 0/6 over 23 s. Radius is now
taken from `Meta.Classes[cls].Size` (1, 2 or 3 tiles, so Size 1 -> radius 3),
after which Dodger does 1668 damage and wins 6/6 in 3.8 s.

This contradicts the shipped prefab value and is recorded as such in
`assumptions.py`. The empirical argument is what decided it: those classes
plainly work in the real game, so radius 6 cannot be what the range test sees.
`octopus-claws` still cannot connect -- reach exactly 6.0 against separation
exactly 6.0, against a strict `>` -- and is pinned as a known exception in the
check suite so a new unreachable item still fails.

## Per-unit skills

`sim/unit_skills.py`. `Units.json` rows carry up to eight `SkillN` ids into
`Skills.json`, whose `CSClass` names the mechanic and whose `ParamNName` /
`ParamNValue` pairs carry the numbers.

Every CSClass in use is registered with an explicit kind, so coverage is a
number rather than an impression. Across the 259 skill uses units actually
reference:

| kind | uses | share |
|---|---|---|
| NOOP (real, but nothing for this sim to do) | 100 | 39% |
| ACTIVE (cast on cooldown via the generic NC-Skill tree) | 76 | 29% |
| PASSIVE (always-on modifier or hook) | 57 | 22% |
| UNIMPLEMENTED (declared, unit will not use it) | 26 | 10% |
| **unregistered** | **0** | |

So 90% of uses are handled or correctly inert. An unregistered CSClass raises.

The largest NOOP is worth spelling out: **`Resistance` (66 uses) is purely a
marker.** Every unit carrying it has a nonzero `Resistance` stat and every unit
without it has zero, so the skill is the icon and the stat is the value, which
the damage formula already applies.

The 26 still-unimplemented uses are a long tail of at most 3 uses each:
Devour's grab-and-channel (done 2026-12-22), Feast's corpse consumption, heal inversion
(AntiHeal, done 2026-12-11), on-damaged and on-cast triggers, conditional mitigation (Craggy,
Compensation), resurrection, target marking, and DespotMassSummon's styled
spawn.

`tools/unit_skill_matrix.py` probes every class carrying an implemented active
skill. Since 2026-12-24 **44 fire and 8 are stopped by a real gate**: six die
before the cooldown an enemy's skill starts with is over, BaraStunner a second
after it, and SciTower's reach is 0. None is unexplained. Reporting *why* a skill did not fire is the point; "never cast"
on its own cannot tell a bug from correct behaviour, and it hid two real bugs
below.

## Three more bugs, all mine, all silent

### Resistance was a percentage read as a fraction

`Units.json` Resistance is 5..90, but `ApplyResistance` computes
`(1 - resistance) * amount` with it as a fraction. Passing the raw stat meant
a unit with Resistance 80 took `(1 - 80) x 100 = -7900` from a 100-damage
magical hit -- a massive heal. Nothing caught it because only the Mage class
skill deals magical damage and the test enemy has Resistance 0. Now scaled by
100; that hit correctly does 20.

### Melee could not touch anything bigger than itself

Also replaced by "Scale" at the end.

Melee reach was built from the attacker's own radius (`2 x radius + margin`),
but two bodies cannot be closer than the **sum** of their radii. A Size 1
attacker (radius 3, reach 7) against a Size 2 target (radius 6) needs to close
to 9 and never can. **51 of 121 classes are Size 2 and 9 are Size 3**, so melee
did nothing at all to half the roster: a 3-broadsword squad dealt literally 0
damage to a Necromancer over a full 60 s fight.

Reach is now evaluated per target pair, in `Battle.effective_range`:
`attacker.radius + target.radius + margin`. The same fight now deals 578.

This is the third distinct appearance of the melee-reach problem (first: no
melee could hit anything; second: the Dodger line; third: anything larger than
Size 1). All three come from the same root -- the verified in-range test is
centre-to-centre while the real source of melee reach is still unknown.

### Two test harnesses mutated the shared Assumptions

`b.a.max_fight_seconds = 40.0` mutates the `DEFAULT` dataclass instance that
every other battle shares, so one probe silently changed the timeout for every
later check in the same run. Both now use `dataclasses.replace`. Worth
remembering: `DEFAULT` is a singleton, not a template.


## Control effects, displacement and the last passives

A second pass took per-unit skill coverage from 82% to **90% of uses**, and the
matrix from 39 classes firing to **47**.

**Statuses are now real, and the behaviour trees already had the leaves for
them.** `IsStunned`, `Stunned`, `IsKnockedBack`, `OnPushKnockback`,
`IsPanicked`, `PanicInPlace` and `PanicFollowPath` were all sitting in
NOT_MODELLED; they are now wired to a per-agent `statuses` dict. A stunned unit
neither steers nor acts; a knocked-back one is carried by its push vector and
cannot steer.

Silence has no tree leaf of its own, so it is enforced in the range gate: a
silenced unit fails `ReadyToAct` for any action that is not the plain attack.
That keeps the distinction the game draws -- silence stops casting, not
swinging -- and the check suite pins both halves.

Also added: Reflection (percent of damage taken returned raw to the attacker),
the unit-level Dodge (distinct from the Dodger class skill -- it negates one hit
every `Cooldown` seconds; both are one action since 2026-12-24, see "Dodge, Reflection
and DyingDot"), and projectile splash (Splash, ExplodeProjectile),
which reuses the existing splash path at the moment of impact.

Knockback derives its duration from the data rather than a constant:
`PassiveKnockback` gives `knockbackSpeed 180` and `knockbackAcceleration -350`,
so the push lasts `speed / |acceleration|` seconds. (Until 2026-12-11 the sim
held the full speed for that time, which carried a unit twice as far.)

## Mutations, and the merge strategies that were blocking them

`sim/data.py` previously **raised** on `mergeGrid` and `mergeByMutationAndLevel`
rather than merging wrongly, which blocked every mutation table. Both are now
implemented, read out of the game rather than guessed.

`Loader` holds six merge functions as fields -- `jsonMerger`, `mergeByID`,
`mergeByMutationAndLevel`, `mergeGrid`, `remover`, `cloner` -- and they compile
to the lambdas `<.cctor>b__70_0` .. `b__70_5` in declaration order.

- **`mergeByMutationAndLevel`** references exactly the string literals
  `"Mutation"` and `"Level"` and builds a dictionary keyed by them. So it
  overlays rows by that pair.
- **`mergeGrid`** references only `"CombinedMutations"`: it takes that property
  off *both* sides and `Remove()`s it, merges what is left with the ordinary
  merger, then merges that one key separately. Its rows carry `ID` (10000+), so
  they key by ID.
- **`__remove`** is a general marker, not a quirk: it appears 134 times across
  MutationGrid, MutationsByLevel and Consumables overrides. A row carrying it
  deletes the base entry instead of overlaying it.

Array handling could not be read directly (the `JsonMergeSettings` setter is
inlined), but the data settles it: the Default chip's `SimpleMutations` is
byte-identical to the base list, and Newtonsoft's *default* is `Concat`, which
would produce two `AdditionalRerolls`. Mutagens also swaps `GetItemBack` for
`RoomCount` in place. So it is Replace.

The `__remove` implementation verifies cleanly against the data:
`Chips/Default/WithoutFood/MutationsByLevel.json` ships exactly 41 `__remove`
rows, and MutationsByLevel goes **1296 -> 1255**.

All six chip/WithoutFood combinations now load with `strict=True`.

### The mutations themselves

`sim/mutations.py`. 155 definitions, 90 distinct `Name`s. `Name` reuses the same
vocabulary as `Skills.json`'s `CSClass`, so 23 names route straight to the
handlers already written for per-unit skills. `Class` selects who is affected:
"All", "Random", a single class, or a comma-separated list.

| kind | definitions |
|---|---|
| UNIMPLEMENTED | 105 |
| PASSIVE | 40 |
| ACTIVE | 8 |
| NOOP (economy and UI, outside a fight) | 2 |
| **unregistered** | **0** |

Handled is **50/155 = 32%**, much lower than skills, and that is the honest
shape of the data rather than a shortfall of effort: mutations are largely
bespoke one-off mechanics (taunt and threat, absorb pools, resurrection,
conditional immunity, class-skill variants, chaining and bouncing projectiles),
each appearing once or twice. `StatBonus` alone is 19 of the 20 handled stat
definitions and is what most of the offered pool is built from.

One subtlety worth recording: **a `StatBonus` carrying a `duration` is a timed
cast, not a permanent change.** Exactly one shipped definition is like this
(ID 222, `OraStatBonus`, the Monk attack-speed buff -- note the different Name,
which is why a filter on `StatBonus` alone misses it). Permanent ones use
`bonus`; the timed one uses `value`. It is routed to an Action driven by the
generic NC-Skill tree, like a class skill, rather than being folded into the
spec.

Applying mutations moves outcomes as expected: 6 broadswords vs 10 Mancrack go
from 3284 average damage to 3803 with a single +15% damage StatBonus, and from
9/10 to 10/10 wins with a +50 health one.

Order matters when using this: `apply_to_specs` before deploying (specs are
frozen, so it returns new ones), then `apply_to_agents` **before** constructing
the `Battle`, since that is when each agent's behaviour tree is built from its
action list.

## The run layer

`sim/run.py`. A run is 12 levels; each level is a 6x6 room map from
`Rooms.json`, where `Matrix` holds the room ids and a parallel `Shops.Matrix`
gives each room its type (`i` item shop, `f` food shop, `m` mutation shrine,
`e` fight, ' ' none). You move between orthogonally adjacent rooms, plus
portal-to-portal links, from `Start` to `Boss`.

This is the surface the hierarchical agent acts on. `legal_actions()` returns
move / buy_item / reroll / upgrade_shop / buy_exp / buy_food / buy_human /
take_mutation / sacrifice / feed, and `apply()` advances the state, resolving
any fight through `Battle`.

**The hunger model was read off the JSON, and the JSON does not say what it
looks like.** `Game.Food` gives `moves`, `damagePenalties`, `armorPenalties` and
`foodPerSacrifice`, and the obvious reading -- a move allowance per hunger
stage, with feeding as something the player chooses -- is wrong on all three
counts. `C_Food.Move`, `C_Food.Feed` and `C_Food.OnMovesLeftChanged` say:

    maxMoves  = moves[0]                       # C_Food..ctor
    canFeed   = amount >= needed
    canMove   = canFeed or movesLeft > 0

    Move():   if canFeed: Feed(); return       # no move is spent
              movesLeft -= 1
              hungerLevel = 0
              for i from len(moves)-1 down to 0:
                  if movesLeft < moves[i]: hungerLevel = i + 1; break

    Feed():   amount -= needed
              movesLeft = maxMoves
              hungerLevel = 0

So **moving feeds you**. Entering a room costs `needed` food, which
`C_Food.SetUnitCount` sets to the squad's unit count, and spends no move at all.
`moves` is not an allowance: it is a list of thresholds on `movesLeft`, a
six-move reserve that only drains once the larder cannot cover a room, and
`hungerLevel` is *derived* by comparing the reserve against those thresholds
rather than incremented -- so hunger falls again the moment you eat, in one
step. With `moves = [6, 3]` a broke squad gets six more rooms: three at 30%
penalties, three at 60%, and then `canMove` is false.

**There is no feed button.** `C_Food.Feed` has exactly three callers --
`C_Food.Move`, a mutation, and the sacrifice handler -- and none of them is UI.
The sim offered `feed` as a run-level action, which made food nearly free: a
policy paid only when it chose to, so it hoarded (runs ended holding 130 food)
and food never constrained anything. Food is now the price of a room, which is
what makes a large squad expensive to walk around.

Enemy strength comes from `Levels.json`: `PowerPerRoom` scaled by `DefaultMult`
for a normal room and `BossMult` for the boss, filled from packs eligible for
the level's style via `PacksByStyle` (one style per level since 2026-12-11, see
"How a room is filled"). The ramp is steep and
real: level 1 fills a room to ~1,500 Power, level 6 to ~24,600.

### What the policy comparison found

A random policy and a simple heuristic (feed when hungry, take what a room
offers, otherwise head for the boss) are worth comparing because the gap is the
signal an agent has to learn:

| policy | mean level | max | s/run |
|---|---|---|---|
| random | 2.27 | 5 | 1.3 |
| heuristic | 4.60 | 6 | 4.6 |

Twice as deep for a policy that is a dozen lines. That is a healthy gradient to
hand to RL, and neither policy finishes 12 levels, so there is a lot of room
above.

Building that comparison also **found a modelling gap rather than a policy bug**:
the heuristic first scored *worse* than random, reaching level 1 with zero
fights, because item shops had unlimited stock and the level-1 `Price` is 0, so
it stood in the first shop buying forever. Shops now carry stock from
`ItemShopData.Quantity` (3), food shops 3, and a mutation shrine is one-use. The
lesson is that an agent will find any unbounded action, so every action needs
its real limit before training, not after.

### Three run-layer rules an RL agent found before I did

Each of these was a place the run layer was *cheaper* than the game, and each was
found the same way: by looking at what a trained agent actually did with its
actions (`tools/run_autopsy.py`) rather than at its score.

**Humans were buyable anywhere.** `legal_actions` offered `buy_human` in every
room, so a 300k-step agent spent 73% of its actions on it and one run ended with
277 humans. In the game the only caller is `C_ItemShop.BuyHuman`, which compares
`M_Team.gold` against `M_ItemShop.humanCost` -- a flat 2 that is never raised
after a sale, and is only reachable inside an item shop. Now gated on the room.

**The deployment grid was not a limit.** `place_at` cycled the player zone's
cells, so a squad of 200 stacked onto 49 cells and all of them fought.
`C_Player.FindCell` walks the layout through `C_UnitLayout.IsCellEmpty` and
returns nothing when the zone is full, so the zone *is* the roster: the sim now
fields as many units as there are cells and leaves the rest out of the fight,
untouched.

**Feeding cost a flat 10.** It is `M_Food.needed`, and `C_Food.SetUnitCount`
writes the squad's unit count straight into it (`C_Food.OnCountChanged` sums the
units and calls it), while `C_Food.Feed` is `amount -= needed` followed by
`movesLeft = maxMoves` and `hungerLevel = 0`. So feeding costs **one food per
human**, which is precisely what makes a large crowd expensive rather than free.
With a flat cost, a shaped agent bought 70 humans and fed them for the price of
ten.

The pattern is the one already recorded twice in `notes/rl.md`: an agent will
find any action that is cheaper in the sim than in the game, and it will look
like a strategy rather than a bug.

### Progression: what gold is for

The run layer had no way to turn gold into strength, which is why squad Power
sat flat at ~20,000 for four levels while the rooms grew 800 -> 7,700, and why
four different reward functions all landed on level 3.7 (`notes/rl.md`). Four
things were wrong, and the fourth was the one that mattered.

**The squad started fully armed, and that was a misread.** `RunState.new` took
the *keys* of `Game.Team.Items` as a pool and gave every human a random weapon
out of it, opening at ~20,000 Power against an 800-Power first room. But
`Team.Items` and `Team.Classes` are inventory maps whose every value is 0, and
`C_Session.LoadPlayerTeam` does not read them: it reads `Game.Team.Packs`, which
in the Default ruleset is five `Novice` rows with **no `Item` field at all**. The
run starts with five bare humans. The Power curve was not flat because nothing
made the squad stronger; it was flat because the squad began at the ceiling.

**An item cost the wrong number.** `C_ItemShop.Buy` compares `M_Team.gold`
against `M_Item.cost` and subtracts that, so an item costs its own `Items.Cost`
-- 4 for a broadsword, 43 for a casket. The sim charged `ItemShopData.Price`
instead, which is the *shop upgrade* cost (`C_ItemShop..ctor` reads
`prices[level]`, the next level's). Everything cost the same, so quality was
free.

**The shop had no quality and no identity.** It is one model for the whole run
(`M_Session._itemShop`; `C_Rooms..ctor` builds its controller once), holding
`ItemShopData.Quantity` slots at its level. Each slot draws a quality with weight
`Q<n>Prob` from that level's row -- `C_ItemShop.<FillWeightedList>b__4_0(q)` is
literally `probabilities[level - 1, q - 1]` -- and then an item of that quality.
A level-1 shop can only sell quality 1 and 2; a level-5 shop sells all five, and
quality 5 runs to 11,444 Power against quality 1's ~600. Upgrading costs
`prices[level]` and also widens the shop from 3 slots to 7.

**Nothing consumed experience.** `M_Unit` has one `level`, and
`CS_Units.LevelUp` re-reads the class row at the new level *and* re-applies the
item's bonus there, so the sim's separate `item_level` had no counterpart in the
game. Experience arrives from `C_Unit.Die`, which hands a dead enemy's
`ExpReward` to the other team, and from the shop, which sells
`ExperienceAmount` (400) for `ExperienceCost` (1 gold), but only after a won
run, never during one (see "No experience for sale during a run", 2026-12-18);
`C_Team.GetExperience` splits either evenly over the units in the room and loops
`LevelUp` while the unit is over `ExperienceForLevels[level - 1]` and under
level 5. The sim was crediting `total_damage / squad size`, a number the game
does not have anywhere.

With those four fixed, the same heuristic's squad Power goes 750 -> 3,453 ->
6,754 -> 10,425 across levels 1 to 4, and its readiness against the room it is
standing in *rises* through level 3 instead of collapsing:

| level | squad | squad Power | room Power | ratio | ratio vs level 1 |
|---|---|---|---|---|---|
| 1 | 5.0 | 750 | 800 | 0.9 | 1.00 |
| 2 | 2.7 | 4,015 | 2,450 | 1.6 | 1.75 |
| 3 | 2.9 | 7,044 | 3,920 | 1.8 | 1.92 |
| 4 | 2.9 | 9,657 | 7,700 | 1.3 | 1.34 |

#### The item bonus compounds; it does not add

`CS_Item` is one `Apply*` function per stat and they do not agree, so the sim's
single additive rule was wrong for most of them:

| stat | law |
|---|---|
| Health, Damage, Armor, Mana | `unit += item * (1 + perLevel/100) ** (level-1)` |
| Range | `unit += item + perLevel * (level-1)` |
| Speed | `unit += item` — no per-level term exists |
| AttackSpeed | `unit *= 1 + (item + perLevel*(level-1)) / 100` |
| Resistance | `unit = u + (1-u)*r`, `r = (item + perLevel*(level-1))/100` |

`CS_Item.GetBonus(value, perLevel, level)` is `value * powf(perLevel/100 + 1,
level - 1)`, and only the four compounding stats route through it. In the
Default ruleset only `DamagePerLevel` and `HealthPerLevel` are ever non-zero, so
the visible difference is there: an opm-costume at level 5 is 423 damage, not
the 336 the additive rule gave; a broadsword is 88, not 100.

#### Two things here are marked as assumptions, not facts

`C_ItemShop.Roll` is only ever reached through the UI, so there is no call site
saying *when* the shop refills a bought-out slot. It is modelled as one free
refill of empty slots the first time you enter a shop room, tracked per room so
that leaving and coming back is not a free reroll. And within one quality the
game draws from a `DynamicWeightedList` with factor 2, which biases against
repeating a recent draw; the sim draws uniformly. (Read and modelled since,
see "The anti-repeat weighting, read (2026-10-30)" below.)

The pool itself is measured, not assumed: `M_Item.neverGiven` comes from
`Meta.Items[name].NeverGiven`, true for exactly six rows (plant-leaf, leaflet,
cube-part, comic-book, rat-flute, mik-helmet), all with 0 Damage, 0 Health and
0 Power. Ten items per quality remain.

### The food shop

Read off `C_FoodShop` (`..ctor` at RVA 0x71B070, `DetermineQuantities` at
0x71BBD0, `Buy` at 0x71BEA0). It used to be a stub selling 5 food for 1 gold,
three times a shop, which was harmless while feeding was optional and became
load-bearing the moment a room started costing one food per human.

**The shelf is `Rooms.Shops.Food.Packs`**, `[[7, 2], [11, 3], [37, 9],
[120, 27], [250, 55]]`. The constructor reads index 0 into `sizes` and index 1
into `costs`, and `Buy(i)` spends `costs[i]` of `M_Team.gold` and calls
`C_Food.AddFood(sizes[i])`, so the pairs are **[food, gold]**: 3.5 food per gold
at the bottom of the shelf and 4.55 at the top. The sizes are the real
difference from the stub, not the rate -- a 250-food pack is forty rooms for a
six-human squad, where the stub capped a whole shop at fifteen food.

**`TotalFood` is a gold budget, not an amount of food.** `..ctor` sets
`M_FoodShop.totalFood = levelData["TotalFood"] / levelData["FoodShops"]` and
tail-jumps into `DetermineQuantities`, which sweeps the packs in order buying one
of each it can still afford and repeating while anything is left -- subtracting
**`costs[i]`**, the gold price, never `sizes[i]`. So a shelf costs exactly the
budget it was stocked to: 50 gold buys 4x7 + 2x11 + 37 + 120 = 207 food, priced
at 4x2 + 2x3 + 9 + 27 = 50. Pack 0 is the exception, bought whether or not the
budget covers it (`if remaining >= costs[j] || j == 0`), which is both why a
shop is never empty and what terminates the loop.

**A shop is stocked once and never restocks.** `C_Room..ctor` is the only caller
of `C_FoodShop..ctor`, so there is one controller per room, and
`DetermineQuantities` has no other call site: `Roll` reaches it but has no
callers at all, being UI-only like `C_ItemShop.Roll`. Walking out and back in
buys nothing. `CheckEmptiness` closes the shop once every pack is gone.

**One map per level, generated the way the game generates one.** Every level used to reuse the
shipped `Rooms.json` map, which is 22 rooms with six food shops, three item shops
and three mutation shrines against a level-1 row asking for 7 rooms, one food
shop, two item shops and one shrine. That put two to three times the rooms and
three to six times the shops under a food budget written for the row, and it is
why the food shop's budget had to be divided by the shops on the map rather than
by the row's `FoodShops`. `sim/mapgen.py` now generates the level the row asks
for, and `food_shop_budget` is the game's own `TotalFood / FoodShops` again.

The shape is `LevelGenerator`'s, not a stand-in for it. Growth draws open
positions by `WeighPositions`'s own weight,

    snCount^5 + nCount^10 + 2^(maxDistance - distance) * (maxDistance - distance) + 2

(`nCount` counts adjacent rooms, `snCount` adjacent nodes), and `MaybeMakeRoom`
refuses a position for good -- `state = No` -- unless the map still satisfies
`CalculateSquares() <= maxSquares` and every room's `squares <=
maxSquaresAtOnce`. Those two rations of 2x2 blocks are what keep the tenth power
from filling in a rectangle, and they are why a level comes out a thin winding
web rather than a blob: mean degree 2.17, about 2.8 dead ends, and no room with
four neighbours (`CheckNeighborCount`). `Adjust` cuts dead ends and `CloseLoops`
closes them into cycles. (Corrected 2026-10-30: `CheckNeighborCount` has no
caller, so rooms with four neighbours are allowed and common, and `Adjust` and
`CloseLoops` work differently from this description; see "The generator's last
two steps" below.) The boss room is what `CouldBeFinishRoom` allows --
never an articulation point, either a dead end or a room with exactly two
neighbours -- chosen by `ChooseFinishRoom`'s average distance, with the start
furthest from it and the shops spread by `ChooseDiversePositions`' relaxing
distance threshold.

**A level hands out no food.** The sim used to add the level row's `TotalFood`
to the larder on arrival, on the reading that the column was a level's food
allowance. It is not: `C_FoodShop..ctor` is the only thing that reads it, and
the only callers of `C_Food.AddFood` are the food shop and the `PlusFood` /
`MinusFood` dialog events -- `C_Levels.WinLevel` and `ChangeLevel` touch the
larder nowhere. That grant was up to 250 free food a level, forty rooms for a
six-human squad, and it is gone. Food for a level is bought from that level's
shops.

### Treasure rooms, and the consumables that are not reachable

`LevelGenerator.ChooseTreasureRooms` is misleadingly named: it places the three
room types that carry the `Treasure` bit (64), one per level-row column, and it
places them **uniformly at random** over the still-untyped rooms (`RND.Element`)
rather than spread out the way `ChooseDiversePositions` places the item and food
shops:

| column | `RoomType` or-ed in | what it is |
|---|---|---|
| `Shrines` | 192, `Shrine` | a free mutation -- one, on level 1 only |
| `RerollShrines` | 320, `MutationShop` | the mutation shop -- one, levels 2 to 12 |
| `StatShops` | 4160, `TalentShop` | the consumable shop -- **0 on every level** |

`TreasureMult` weights all three the same in `C_Rooms.CalculatePower`, which is
the only place it appears.

**The mutation shop.** `C_Room.InitShop` builds a `C_MutationShop` for a room of
type 320. `BaseMutationShop.Buy(index)` refuses a mutation already taken, checks
`M_Mutation.cost` against the team's gold, subtracts it and decrements
`buyCount`; `Roll` charges `M_Shop.rollCost` and is bounded by `rollCount`.
Nothing in `Mutations.json` carries a price and the shipped `m1` config is
`{RollCost 0, RollCount 0, BuyCount 2, ShowCount 10}`, so a shop shows ten
mutations, hands over two of them for nothing, and cannot be rerolled. The sim
had one mutation shrine per level of the fixed map and nothing else; a generated
run now gets one free mutation on level 1 and two more at each level after it,
which is 2.1 mutations a run for the heuristic where the old map gave 0.6.

**Consumables cannot happen in a Default run.** `C_Consumables.Add` has exactly
one caller, `C_ConsumableShop.Buy`; `C_ConsumableShop` is only constructed by
`C_Room.InitShop` for a room of type 4160 (`TalentShop`); and `StatShops` is 0
on all twelve rows of `Levels.json`. So the fourteen rows of `Consumables.json`
and the 124 of `ConsumablesByLevel.json` are unreachable content in this mode,
and the sim is not missing income by leaving them out. `tools/validate_sim.py`
asserts the `StatShops` half of that, so a ruleset that turns them on will fail
the check rather than pass silently.

### Gold is a level total, split by room type

`C_Rooms.CalculatePower` reads `PowerPerRoom` and `GoldPerRoom`, multiplies each
by `(num - 1)`, and divides by the level's total weight

    shrines+mutationShops+talentShops x TreasureMult + BossMult
      + itemShops x ItemsMult + foodShops x FoodMult
      + (everything else) x DefaultMult

before walking the rooms and giving each one `mult(type)` of the result:
`M_Room.expectedPower` and `M_Room.goldReward`, with the start room getting
Power but **no gold**. So `GoldPerRoom` is not what a room pays; it is what a
room pays *on average*, and a shop pays two to three times a corridor. At level
1: 10.5 gold for an item shop or a shrine, 6.6 for a food shop, 17.5 for the
boss, 4.4 for a plain room, and 60 for the level as a whole where the flat rule
this replaced paid 70.

That changes what walking is worth. The old rule paid the same for any room, so
a run was paid to wander; the game pays for the rooms that are worth entering
anyway, which is most of the gold in the two or three shops on a level.

### Deliberate simplifications, to revisit

These are places the run layer is thinner than the game, and each is visible in
`sim/run.py` rather than hidden:

- A generated room covers one grid square. `maxSquares` and `maxSquaresAtOnce`
  are honoured as constraints on 2x2 blocks of rooms, which is what
  `CalculateSquares` and `RoomNode.get_squares` count, rather than as a budget
  for rooms that cover several squares. (Settled 2026-10-30: `RoomNode` and
  `M_Room` each hold a single grid position, `CreateRooms` makes one node per
  `Yes` cell and links it to the cells beside it, and `get_squares` counts the
  2x2 blocks of rooms around its one cell. A room is one square in the game
  too, and the assumption is gone.)
- `maxDeadEnds` could not be recovered -- see `sim/mapgen.py` and the
  assumptions -- so `Adjust` prunes only while the map is over its room count.
- Portals, treasure rooms, secret rooms and quests are not placed. `portalsCount`
  and `minPortalDistance` are `GenerationParams` fields with no `Levels.json`
  column behind them, so there is no number to place them from.
- A talent shop is placed when a row asks for one, and no Default row does, so
  the consumable shop it would carry never appears. See the treasure section.
- The per-shop predefined pools in `Shops.Items` (`i1`, `i2`, `i3`, which pin
  the first shops to a fixed list) are parsed but not used; every item shop
  rolls from the general pool.
- A bought item goes to whoever gains the most Power by it. The game lets the
  player drop it on anyone, and `RunState.apply` takes an explicit target, but
  the run-level action space does not enumerate targets. Corrected 2026-12-10:
  only on a human holding nothing ("No item swapping" below).
- The game levels a unit the instant a kill lands, so a long fight can be won by
  a squad that grew during it. Here the fight resolves first and the levels land
  after.
- Consumables, quests, shrines other than mutation, and the `Squads.json`
  starting presets are not wired in.


## The agent-level passives

The mutation table's long tail is not a pile of one-off mechanics after all.
The game has a name for most of it: `C_PassiveSkillMutation<TMutation, TSkill>`,
a mutation that installs a `C_PassiveSkill` on every unit its `Class` selector
covers. 54 mutation types derive from it. Each of those skills hangs off one of
four hooks, and the hooks are what `sim/mutations.py` now reproduces:

| hook | when | reaches |
|---|---|---|
| `C_PassiveSkill.OnDamageCreated` | this unit's damage is being built | the victim, or the attacker |
| `C_DamageReactionSkill.OnDamageInternal` | this unit took damage | whoever hit it |
| `C_OnSkillCastedSkill.OnSkillCasted` | this unit cast a skill | itself |
| `C_BaseOnDeathSkill.OnDeath` | this unit died | its team, or the enemies nearby |

**Both damage hooks share one gate**, and it is the same code in
`OnDamageCreated` and in `OnDamageInternal`:

    (damage.type & skill.damageType) == skill.damageType   a SUBSET test, so an
                                        absent damageType matches everything
    damage.type & Secondary            -> never fires
    the other unit is alive; for the reaction hook it must also be an enemy
    PseudoRandom.Get(chance)           the roll; an absent chance is always

`Secondary` is `DamageType` bit 0x40. **Splash and knock-on damage trigger no
passive at all** -- which is worth stating because the obvious implementation
gets it wrong and doubles every on-hit effect on a splashing unit.

### What each one does, and where the number came from

- **BuffAttack** (76 of the 1,094 offers, the largest single entry on the
  shelf). A timed `M_StatBonusStatus` on `castTarget`: `Target` for the slows
  and armour shreds, `Source` for the rows that stack armour on the attacker.
  It is the only status that numbers its stat pairs -- `stat1`/`value1`/
  `percentage1`, `stat2`/... -- which is why a reader written for the
  unnumbered shape sees nothing.
- **ClassDiversity** (48) and **ClassDiversityMagicalDamage** (24).
  `TryFindNewTarget` takes `RND.Element` of the mutation Class's group, so the
  bonus lands on **one randomly chosen unit**, not on the class; and it is
  `bonus x count(otherClass)` -- the method converts the other group's unit
  count to a float and multiplies. Warrior/Novice at +300 flat is +900 Damage on
  one Warrior in a squad with three Novices. The game re-picks when that unit
  dies; this applies it once, before the fight.
- **FearsomeAttack** (24) fears, **PassiveStun** (24) stuns. Both statuses
  already existed.
- **CSLinkStatBonus** (24). Not "scales with class-skill level", which was the
  old guess. `C_CSLinkStatBonusSkill.OnCasted` walks the class skill's targets,
  keeps the ones whose class is `targetClass`, and buffs them for the skill's
  own duration -- so it rides on the Monk's spirit link.
- **Craggy** (20). A damage reaction that applies `DebuffType` to the attacker.
  The type is Stun or Silence; the shipped row without one is a 30% reaction to
  physical damage, which would do nothing whatever if the default were `None`,
  so it is read as Stun and recorded in `assumptions.py`.
- **BuffOnCasted** (20), **MultiCast** (12). On a cast: a self buff, or a
  `chance%` refund of `saveManaPercent` and `saveCooldownPercent` of what the
  cast charged, so that the unit can cast again. The shipped MultiCast row
  refunds 100% of both. (Until 2026-12-23 the sim also repeated the effect; see
  "SuperPunch" below.)
- **ManaBreak** (12) burns mana off the target. **Untouchable** (12) is a damage
  reaction, not "conditional immunity": its effect address is
  `Effects/Prefabs/slower-debuff` and it slows whoever hit it.
- **BuffOnDeath** (12) walks the dead unit's own team with no radius term;
  **StickyBlood** (8) takes an `enemy` inside `radius` of the corpse.
  **ResurrectionChance** (12) rolls once and comes back at `healthValue`.
- **Compensation** (8). `SetBonus` counts the allies under `healthThreshold`
  percent of their maximum and multiplies the row's bonus by that count, so it
  grows as the squad is worn down. Recomputed every tick, held as one status
  that is replaced rather than stacked.
- **ModifyDamage** (8) adds to one damage type only.

**Revenge is verified and still not implemented**, which is the useful kind of
gap to record: `OnDeath` picks the allies inside `radius` and applies a
`M_StatBonusStatus` with `amount`, but `M_RevengeSkill` carries only `amount`
and `radius` -- the *stat* lives on the status prefab, not in the shipped data,
so there is no number to implement it from. `PlagueAntiHeal` turned out not to
be heal inversion either: its `Init` swaps `M_Unit.classSkill`, so it is
class-skill plumbing.

### Two silent bugs this found, both about who owns a hit

Both were invisible while nothing keyed off the attacker.

**A projectile did not carry its source.** `Battle._step_projectiles` called
`hit()` with no attacker, so a ranged unit's vampirism, fury stacks and
knockback had never fired -- and every on-attack passive would have been dead
for Shooter and Mage, which is most of the classes the BuffAttack rows name.
`M_Damage` carries its source unit whatever delivered the hit, so `Projectile`
now carries one. The Rust core had the same hole and got the same field.

**Two class skills did not credit their caster.** `effect_magic` and
`effect_bomb` called `hit()` with no attacker while the Rust core's `K_DIRECT`
and `K_AOE` both passed the caster index -- so the two engines had been
disagreeing about the Mage and the Thrower all along. Python now matches the
core.

### Two more, found by porting the hooks to the Rust core

Both were in the oracle, and both were invisible until something else had to
reproduce them exactly.

**Panic did nothing.** `IsPanicked`, `PanicInPlace` and `PanicFollowPath` live
in **NC-Fear**, which is a tree of its own that the runtime overlays on a
panicked unit. It is not inside NC-BaseUnit, so `build_unit_tree` never reaches
those leaves: applying panic to every enemy for 600 ticks changed their damage
by exactly nothing. It is enforced in `Battle.step` now, next to where the base
tree stops a stunned unit, doing what NC-Fear does with the fleeing left out.
(The fleeing is in since 2026-12-22: "Panic and NC-Fear".)

**FearsomeAttack had no chance roll.** The shared gate reads `chance` with a
default of 100, and `M_FearsomeAttackSkill` names its property `percent`, so a
10% fear fired on every single hit. The model implements `IProbable` explicitly
and its `IProbable.get_chance` is a bare `jmp` to `get_percent`, so the two are
the same number under two names. `mutations.CHANCE_PARAM` records the mapping
rather than special-casing it at the call site.

### And one in the Rust core, from porting the on-death skills

The core took `living` once at the top of a tick, so an agent killed by an
earlier agent in the same tick was still walked through the action loop and got
**one free swing from beyond the grave**. The oracle stops it in the tree --
NC-BaseUnit's first branch is `ShouldDie -> Die`, which sets the intent to stop
and never reaches the action Selector.

It had been there since the action system was ported and nothing noticed,
because it only ever moves a fight by one swing and a swing is inside the noise
of a 6v6. A death effect is what made it legible: three broadswords in contact
with a 1 hp FireHead, both engines finishing on the same tick, the oracle
reporting 194 damage from team 1 and the core 299 -- exactly one FireHead swing
apart. Details in `notes/rust-core.md`.

### And `EmptyAction`, which had been failing since the trees were wired

NC-Skill's cycle ends on `BinarySelector<IsRunningOut> -> EmptyAction`, and
`EmptyAction` sat in `NOT_MODELLED`, which returns FAILURE. So the whole skill
subtree failed on the tick it finished, the base tree's Selector fell through,
and **every skill in the sim yielded a tick to the default attack the moment it
completed**. NC-DefaultAttack has no such tail, so only skills did it.

`EmptyAction` is NodeCanvas's own no-op: `EmptyAction.OnUpdate` sets the node's
status to Success. It succeeds here now, and a skill whose cooldown is shorter
than its animation cycle simply repeats -- which is what a Rat with a 0-cooldown
Panic should do rather than alternating panic and a 1-damage bite.

It surfaced from porting the status casts, where the two engines disagreed about
exactly that Rat. Fixing it cut the oracle-versus-core tick error from 15.96% to
13.82% and the damage error from 12.66% to 10.92%.

### Coverage now

| | offers on the shelf | share |
|---|---|---|
| before | 271 of 1,094 | 25% |
| after | **603 of 1,094** | **55%** |

344 offers moved, and mutation *definitions* went 50/155 to **85/155**. The
same names exist in `Skills.json`, so per-unit skill coverage moved with them:
**92% of uses** (was 90%), and `tools/unit_skill_matrix.py` reports 48 classes
firing, 4 explained by a real gate, 0 unexplained.

What is left outside is now a coherent list rather than a tail: the economy
mutations (food, gold, rerolls), taunt and threat, the projectile shapes
(bouncing, chaining, piercing), and the class-skill variants -- plus `ClassSkill`
and `SwapAttack`, which grant or replace an action rather than modifying a unit.
(SwapAttack, the bouncing and the chaining work since 2026-12-23: "SwapAttack" and
"RubberProjectile and ChainLightning" below.)


## Vampirism and Evasion, read out of the binary

Both were registered as `passive` and counted as implemented, and one of them
did nothing at all. They are worth writing up together because the failure and
the fix are the same shape: the model class names its properties, and the sim
was reading names the data never uses.

### Vampirism healed exactly nothing

`M_VampirismSkill` carries three properties: `damageType`, `value` and
`percentage`. Every row that uses it names the number **`value`**: the four
mutation rows (23, 263, 291, 377) and both `Skills.json` rows (114 on Tomato2,
140). The sim read `percent`/`Percentage`, which no row has, so
`param(..., default=0.0)` returned zero and the heal never fired -- in the
oracle, and therefore in the Rust core, which had faithfully ported a field
that was always 0.

`C_VampirismSkill.Addon.OnApply` is the whole mechanic:

    damage is non-zero, the victim is alive, the attacker is alive,
    and neither carries an excluded trait          (traits masks 0x401, 0x2c09)
    percentage -> heal = value * damage / 100, capped at the victim's health
    otherwise  -> heal = value                     (the FixedVampirism rows)
    heal /= 1 + len(damage's healer list); each of them and the attacker is
    healed that share

Only row 263 sets `percentage: false`, and the game's `Meta` calls that variant
FixedVampirism, so the unset majority is a percentage share: that is the reading
`vampirism_percentage_default` recorded, and the model's default confirmed it
(see "The model defaults, read" at the end of this file). Nothing in this sim fills the healer
list, so the attacker keeps the whole heal (`vampirism_shares_with_healers`).

The victim-health cap is real and worth keeping: a 20% vampirism swing into a
target with 3 hp left heals 3, not 20% of the damage rolled.

### Evasion had a chance and nothing else

`M_EvasionSkill` has `chance`, `healthThreshold` and `jumpBack`, and
`C_EvasionSkill` splits them across two methods.

`OnHealthChanged` is four instructions of arithmetic and one `setae`:

    _active = healthThreshold >= health / totalMaxHealth * 100

so a row with a threshold is **off until the unit is hurt**. Two shipped rows
use it -- mutation 221 (35% under 30% health, the variant `Meta` calls
LastSecondChance) and the Novice row -- and the sim had been giving both of them
away at full health. `healthThreshold` is a `[DefaultValueAttribute]` the dump
does not print; 100 is the only value that leaves a plain evasion always on,
which is what `evasion_health_threshold_default` assumed and the model's
default turned out to be.

`OnTryToEvade` gates on the damage itself before it rolls:

    the damage is not already evaded
    _active
    damage.type & Physical                        (`test al, 1`)
    damage.type & (Secondary | CantBeEvaded) == 0 (`test eax, 0xc0`)
    PseudoRandom.Get(chance)

**Splash cannot be dodged, and neither can magical damage.** The sim used to
roll evasion against everything, including its own secondary splash damage.

On a success, `jumpBack` sends the dodger away from the attacker with
`M_Knockback.Get`, whose two literals read out of the DLL as **speed 150,
acceleration -280** -- the same shape as EventualKnockback, so it reuses
`Battle.push`.

### One controller per source, so they stack

Both are `C_PassiveSkill`s, and a unit gets one controller per skill: a squad
carrying two evasion mutations rolls twice, and two vampirism sources heal
twice. The sim kept a single `max()`-ed number for each, which is the wrong
shape for both. `Agent.evasions` and `Agent.vampirisms` are lists now, and the
Rust core takes them as passive rows (`P_EVASION`, `P_VAMPIRISM`) rather than
spec columns for the same reason.

### What they are worth

84 of the 1,094 shelf offers are these two (48 Evasion, 28 Vampirism, 8
StatusEvasion), and 11 unit rows carry them as unit skills. In
`tools/mutation_value.py` at 2,000 paired seeds the shelf is worth +0.13 levels
[+0.09, +0.16] and the agent-level passives now account for **+0.08 of it
[+0.06, +0.09]**, against +0.06 before -- part of which is the control itself
widening, since "passives off" now also strips evasion, vampirism, crit, fury
and the projectile shapes instead of only the mutation hooks.

The heuristic baseline moved with the change: 2.325 to **2.283** over 240 seeds,
because the enemies collect these too and evasion on the enemy side is worth
more than vampirism on ours.

### The same bug was in two other passives, and both are fixed

Auditing every scalar branch of `apply_to_agents` for the same failure (a reader
naming a key the data does not use) found two more. `CriticalStrike`,
`FurySwipe` and `CooldownReduction` were checked the same way and read their
rows correctly. (FurySwipe's number went to the wrong stat: see "How bonuses on
one stat combine".)

**ExplodeProjectile** named its share `damage` in every row (100, 15, 80 in the
mutations, 40 on Dalek2) and the sim read `percent`, whose default is 100 -- so
rows 314 and 668 ran 6.7x and 1.25x too strong, and row 668's `Chance: 30` was
ignored outright. Worse than the numbers, the *shape* was wrong: it had been
folded in with `Splash` as a percentage of the triggering hit.
`ExplodeAddon.OnApply` passes `M_ExplodeSkill.get_damage()` straight to
`M_Damage.Get` with nothing multiplied by anything, so the explosion is a **flat
damage of its own**, dealt to every enemy within `radius` of the victim, the
victim included. `M_Damage.Get` is called with type 2, Magical -- the same first
argument that is 8 in the vampirism heal -- so the explosion cannot be evaded
and cannot chain into another explosion, but it does feed the on-attack
passives. `C_ExplodeProjectileSkill.OnDamageCreated` gates it on Physical,
non-Secondary damage and then rolls `chance`.

**EventualKnockback** named its numbers `speed` and `acceleration` (200 and 240)
and the sim read `knockbackSpeed`/`knockbackAcceleration`, so every row fell
back to the 180 / -350 defaults; its `chance` (100 and 20) was ignored, so the
20% row fired every time. The older `PassiveKnockback` row does use the
`knockback`-prefixed spelling, which is presumably where the reader came from,
so both spellings are read now. `M_EventualKnockbackSkill` also carries a
`radius`, and `KnockbackDamageAddon.OnApply` walks the victim's whole team when
it is set -- skill 27, on BladeMailer, has radius 30 and had been knocking back
one unit instead of a group. `KnockbackType` (Push against Fly) is still not
distinguished; that is `knockback_type_is_uniform`.

Both are per-source lists now, for the same reason evasion and vampirism are:
one controller per skill.

Where they appear: 31 of the 1,094 shelf offers (16 ExplodeProjectile, 15
EventualKnockback), plus Dalek2's explode, BladeMailer's knockback and both
Despot2 forms'. The run-level baseline did not move at all -- the heuristic
stays at 2.283 over 240 seeds and the mutation shelf at +0.13 levels -- because
those are rare rows in a run that mostly ends on level 2 or 3. The fight-level
effect is real; the run-level one is below measurement.


## Every room has a fight, and the shop opens after you win it

Read out of the binary on 2026-09-02, prompted by a player saying the sim did
not match the game. It does not, and this is the largest fidelity gap the
project has found: **`sim/run.py` fights only in `fight` and `boss` rooms and
treats every shop as peaceful.** The game fights in all of them.

### The evidence

`M_Room` carries, on every room:

    RoomType type        Quest questType      RoomState state
    int fightResult      bool wonMainFight    M_Shop shop, shopStorage
    float expectedPower  float goldReward     M_Shrine shrine
    bool activatesSecret bool secretIsActive  Biom biom

`wonMainFight` sitting next to `shop` is the shape of the thing. Then
`C_Room.AfterFight(bool win)` (`off=0x6b5b40`) calls, in order:

    M_Room.set_fightResult
    C_Room.OpenAll                 the doors open
    V_Shrine.Open                  the shrine opens
    M_Room.get_goldReward -> C_ResLog.RoomReward -> M_Room.set_goldReward
    M_Room.get_shop, get_wonMainFight, get_type -> M_Shop.set_open
    SubscriptionToken.Unsubscribe

So winning the room's fight is what opens its doors, its shrine and its shop,
and what pays its gold. `C_Room.InitShop` reads `M_Room.get_fightResult` when it
decides the shop's initial `set_open`, which is the same gate from the other
side, and `RoomType` carries an inactive variant of every shop for exactly this:

    Inactive = 8192   InactiveItemShop = 8196    InactiveFoodShop = 8200
    InactiveTreasure = 8256   InactiveShrine = 8384
    InactiveMutationShop = 8512   InactiveTalentShop = 12352
    InactiveConsumableShop = 24576

each being `Inactive` OR'd with the shop's own bit. `RoomType` is a flags enum
throughout, which is also why `Shrine = 192`, `MutationShop = 320` and
`TalentShop = 4160` all carry the `Treasure = 64` bit.

`C_Rooms.ChoosePacks` (`off=0x6bd6a0`) then settles it. It walks **every** room
in `M_Rooms.rooms`, looks the room up in a `Dictionary<string, M_EnemyPack>`,
and on a miss logs the error string **"No enemy pack is set for room "**. A room
without enemies is a bug in the game's own view.

### The consumer of `expectedPower`, found at last

`M_EnemyPacks` holds `packsByID`, `packsByRoom` and
**`packsByType: Dictionary<string, Dictionary<RoomType, List<M_EnemyPack>>>`**,
and `M_EnemyPack` has `ID`, `minPower`, `maxPower`, `enemiesByZone`. So a room's
`expectedPower` selects among the packs registered for that room's type. This
retires the note in `sim/assumptions.py` that `expectedPower` is set for every
room including shops and its consumer could not be found: the consumer is the
pack chooser, and it is set for shops because shops fight.

The old objection to using it, that a first food shop of 1,389 Power against a
750-Power squad makes level 1 unplayable, was reasoning from the wrong premise.
It is not an extra fight bolted onto a peaceful room; it is the room's own fight,
and the level's Power budget is spread over rooms accordingly.

### What we are throwing away

`EnemyPacks.json` ships 212 rows over 135 packs, by room type:

| RoomType | rows |
|---|---|
| Boss | 55 |
| Treasure | 53 |
| ItemShop | 47 |
| FoodShop | 32 |
| Default | 25 |

`RunState.enemy_specs` filters `p.get("RoomType") in (want, None)` with `want`
being `Boss` or `Default`, so **132 of the 212 rows, 62% of the shipped enemy
packs, have never been used by this project**, precisely the ones for the rooms
we decided were peaceful. There is no Start pack, which is consistent with the
start room not fighting.

Rows sharing an ID differ in `Min`/`Max` (78 of 135 packs are uniform, and pack
4 is `Mancrack e1 1-20` with `RangeBlinker e2 1-1`), so those are per-class
counts per zone, which is how `enemy_specs` already reads them. That part is
right; only the room-type filter is wrong.

### Also found, and unrelated to rooms

`C_Fight` carries a fight-escalation schedule the sim does not model at all:

    _MIDDLE_FIGHT_TIME = 120        _MIDDLE_FIGHT_TIME_FINAL_BOSS = 1200
    _LONG_FIGHT_TIME = 180          _LONG_FIGHT_TIME_FINAL_BOSS = 1320
    _LONG_TIME_WITHOUT_DAMAGE = 8   _LONG_TIME_WITHOUT_DAMAGE_FINAL_BOSS = 12
    DELAY_SINGLE = 0.5              DELAY_KOH = 3.5

with `_enhanceStatusController` over `M_DamageBonusOverTimeStatus` and
`_exhaustStatusController` over `M_DyingDotStatus`. So a long fight is escalated,
first by a damage bonus over time and then by a dying damage-over-time, rather
than being cut off. `sim/assumptions.py` caps a fight at
`max_fight_seconds = 120` and calls it a draw, which is the same number wearing
the wrong meaning: 120s is where the game starts *pushing*, not where it stops.

### Quests

`C_Rooms.CreateQuest` walks the rooms, reads each `type`, resolves a quest name
through `EnumUtils.ToEnum<Quest>` and reflection over `"M_" + Name` and
`"C_" + Name + "Quest"`, reads an `"outcomes"` array, and sets
`M_Room.questType`. The `Quest` enum has eleven entries (Sci, Reaper, Nurgle,
Pit, SecretRoom, Cube, Spider, Rat, Flight, Sword, Bot) with a `QuestStatus` of
Accepted, Declined, Acquired or Finished, and `Quests.json` ships alongside.
None of this is modelled. Whether a quest room fights is still open: there is no
Quest pack in `EnemyPacks.json`, which suggests not.

### Still open after this pass

- Whether the first room of a level after level 1 is a shop, and whether a level
  transition always runs an event. Both are player-visible claims that this pass
  did not settle.
- `RoomType.Portal`, `Secret`, `PermanentShop`, `ConsumableShop`, `QuestExtra`
  and `FinalBoss`, none of them modelled.
- `activatesSecret` / `secretIsActive`, with `C_Rooms.roomsToActivateSecret = 2`
  and `MaybeActivateSecretRoom`.
- `C_RoomCleanerConsumable.Use` calls `AfterFight` directly, i.e. it clears a
  room without fighting it.

## Phase 2: the level rows, the first room, and the level-entry dialog

### The multipliers say the shops fight, independently of Phase 1

| level | rooms | item | food | shrines | reroll | gold | power | I / F / T / D / B | quest | secret |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7 | 2 | 1 | 1 | 0 | 10 | 1,600 | 1.2 / 0.75 / 1.2 / 0.5 / 2 | | |
| 2 | 10-12 | 3 | 2 | 0 | 1 | 11 | 3,500 | 1.3 / 0.8 / 1.2 / 0.7 / 2 | Sci, Pit, Cube, Rat | |
| 5 | 10-15 | 3 | 2 | 0 | 1 | 12 | 14,000 | 1.1 / 0.9 / 1.2 / 0.8 / 1.6 | | |
| 6 | 10-15 | 3 | 2 | 0 | 1 | 13 | 28,000 | 1.1 / 0.9 / 1.2 / 0.8 / 1.6 | Reaper, SecretRoom, Spider | |
| 7 | 10-14 | 3 | 2 | 0 | 1 | 13 | 50,000 | 1.1 / 0.9 / 1.2 / 0.8 / 1.6 | | **true** |
| 10 | 10-14 | 3 | 2 | 0 | 1 | 15 | 85,000 | 1.1 / 0.9 / 1.2 / 0.8 / 1.6 | Nurgle, Flight, Sword | |
| 12 | 14-18 | 6 | 4 | 0 | 1 | 18 | 140,000 | 1.1 / 0.9 / 1.2 / 0.8 / 3 | | |

**`ItemsMult` is 1.1 to 1.3 and `TreasureMult` is 1.2, against a `DefaultMult`
of 0.5 to 0.8.** A shop or treasure room is a *harder* fight than a plain room,
by a factor of about two at level 1. We have been reading those columns as gold
weights only. They are the room's share of the level's Power as well, which is
what `PowerPerRoom` is for, and no reading of them makes sense if those rooms are
peaceful.

Also in the rows and not modelled: `Quest` is a shortlist per level and only
levels 2, 6 and 10 have one; `SecretRoom` is true only on level 7; `Shrines` is 1
at level 1 and 0 after, while `RerollShrines` is 1 from level 2 on, so the shrine
family after level 1 is the **reroll** shrine, which we conflate with the plain
one. `StatShops` is 0 on all twelve, which is the earlier finding that
consumables are unreachable in Default play.
(**Wrong, 2026-10-29**: every boss room but the last builds a consumable
shop, and the mutation shop's placement is right; see "What `C_Room..ctor`
builds" at the end of this file.)

### `FightInFirst`, and the first room of a level

`Rooms.json` carries a key we never read: **`FightInFirst: true`**, alongside
`Explored: false` and `InstantTransitions: false`. It is not in
`GenerationParams` and neither `FromFixedData` nor `FromGeneratedData` mentions
it, so it took a data xref to find. `tools/data_xrefs.py` is new for this: it
finds rip-relative references to a string literal, which `tools/xrefs.py` cannot
do because it only follows `call rel32`.

Both references are in `C_Rooms.<Init>d__21.MoveNext`, and the code reads:

    mov  rdx, [rip + ...]      ; "FightInFirst"
    call ...                   ; look it up in the level data
    test al, al
    je   0x180a62c94           ; not set -> the no-fight path
    ...                        ; set -> "HideLayout", V_Room.ShowLayout
  0x180a62c94:
    mov  dl, 1                 ; win = true
    call C_Room.AfterFight     ; resolve the room as already won
    call C_Rooms.SetCurrent

So when `FightInFirst` is absent or false, **the level's first room is marked won
without a fight**, which by Phase 1 opens its doors, its shrine and its shop and
pays its gold. When it is set, the room is shown and fought normally.

The shipped fixed map sets it true. No generated level row carries the key at
all, so a generated level falls down the no-fight path and opens its first room
for free. That is a per-level data switch, not a universal rule, and it matches
the player report that the first room of a level is not a fight, with level 1 on
the fixed map as the exception.

### The level-entry dialog is real, and it is not flavour

`C_Levels` owns the transition: `ChangeLevel`, `WinLevel`, `IsLastLevel`,
`LoadLevelRooms`, `DetermineLevelStyles`, and **`StartDialog(bool externalCall)`**
with an `OnDialogsClosed` beside it. `StartDialog` reads the session mode, builds
an `RND`, takes `Services.Dialogs`, picks one and **`RemoveAt`s it**, so a dialog
is used once per run, and falls back to a `"NoDialogsPlaceholder"` when the pool
runs out. `C_ResLog.NewLevel(level, dialog, roomCount, quest)` logs the chosen
dialog by name as part of a `NEW_LEVEL` event, which is how we know the dialog
belongs to the level change rather than to a room.

`M_Dialog` is not a cutscene:

    float weight       string title      string text
    string[] choices   M_Dialog[][] outcomes
    M_Event[] events   IList<M_UnlockEntry> unlocks
    bool[] enableds    bool[] hiddens    float[] weightSums, float[][] cSums

Weighted choice, branching outcomes, attached events and unlocks. So **every
level change presents a weighted choice with gameplay consequences**, and the
sim models none of it.

### The dialog table, found

It is `EncryptedMainGroup/dialogs.json`, 115 KB, **beside `DB/` rather than
inside it**, which is the whole reason the earlier sweep of
`EncryptedMainGroup/DB` came up empty. It is a flat list of 96 entries, each
`{title, body}`, where `title` is a localization key of the form
`Dialog.<Name>.Title`. Every string in the file is a localization key; the text
resolves against `EncryptedLocalizationsGroup/Languages/en.json` (2,944 keys)
and reads correctly, which is how we know it is the right table.

**The pool is `Game.Dialogs`**, and it names 46 of the 96 by bare name. All 46
resolve to an entry, with nothing missing in either direction. The remaining 50
are menu, sign-in, win, loss, Arcade and King of the Hill dialogs. `WinDialog`
is `"Win"` and `LossDialog` is `"Loss"` in every ruleset that sets them.

Per-ruleset pools, which matter for batch 3:

| ruleset | pool |
|---|---|
| Default and the 21 other rulesets that set it | the same 46 |
| `Default/WithoutFood`, `ShortPvP/WithoutFood` | 31, the same 15 dropped from both |
| `Arcade`, `KingOfTheHill` | empty, so no level-entry dialog at all |

Three entries, `Chess`, `PlayersChoice` and `Supermarket`, are in no pool and
are referenced by no other table or binary string. Treat them as dead content.
`DejaVu` is not dead and not a level-entry dialog either: it belongs to
consumable ID 10, `DejaVu`, so **the dialog system has a second entry point
through consumables**, which batch 1's consumables item has to account for.

The serialized grammar, counted over all 96 entries:

    body     text, choices, events(22), comment(1)
    choice   button, outcomes(179), events(80), link(30)
    outcome  text, choices, events(123), weight(67), comment(48)
    event    className, parameters(172)

`choices` and `outcomes` alternate, and the deepest chain is five levels below
the body. `unlocks` appears nowhere in the shipped file, so the `M_Dialog` field
is unused in practice.

**Weights are clean.** Of the 179 choices that carry outcomes, 149 have exactly
one outcome and no weight, and the other 30 carry two or three outcomes with a
weight on every one, never a mix. The weights sum to 100 in 23 of those and to
150 in the other 7, so they are raw numbers normalized by their own sum, which
is what `weightSums` and `cSums` compute at runtime. A single unweighted outcome
is a deterministic continuation, not a coin flip.

**The event vocabulary is 26 classNames** across the 46 pool dialogs (63 across
all 96, but the other 37 are menu, cheat and platform actions). By what they
touch:

| group | classNames |
|---|---|
| resources | `PlusGold`, `MinusGold`, `PlusFood`, `MinusFood`, `GiveExperience` |
| roster | `GiveUnit`, `RemoveUnit`, `CloneUnit`, `GetNames`, `RemoveHealth` |
| inventory | `GiveItem`, `RemoveItem` |
| mutations | `GiveMutation` |
| variables | `DefineVariables`, `AddToVariable`, `MultiplyVariable`, `RemoveVariables`, `CompareVariable` |
| gates | `CheckFood`, `CheckGold`, `CheckItem`, `HasClass`, `HasSlot`, `HasSlotForClones`, `Disable` |
| fight | `Ambush` |

The four heaviest are `GiveMutation` (30 uses), `PlusGold` (29), `GetNames` (23)
and `PlusFood` (16). `GiveMutation` takes a bare `id` into `Mutations.json`, so
a dialog can hand out a mutation outside the shop entirely, and 30 uses of it
across a 46-dialog pool is not flavour.

Gates are what make a choice conditional: `CompareVariable` carries `name`,
`value`, `op` and `hideIfDisabled`, and `HasClass` carries `invert`, so the
runtime evaluates them to fill the `enableds` and `hiddens` arrays before the
choice is shown. Variables are dialog-local state, declared by
`DefineVariables` (`robotsGold`, `numberOfUnitsToGive`, `foodToRemove` are the
three seen) and cleared by `RemoveVariables`.

**One parsing trap:** numeric parameters are inconsistently typed in the
shipped file, so a reader has to coerce rather than assume. `PlusGold.amount` is
an int 19 times and a string 11 times, `PlusFood.amount` a string 14 times and
an int 3, and `MinusGold`, `MinusFood` and even `GiveMutation.id` are mixed the
same way. Every one of those strings parses as an integer, so a plain `int()`
covers the whole file. The single exception is `fromVariable`, which
`PlusGold` takes instead of `amount` in `GuidingStone` and whose value
(`"itemCost"`) is a variable name.

**Dialog text interpolates the same variables.** Bodies carry `{goldLoss}`,
`{foodGain}`, `{chance}` and `{name}` placeholders, plus a pluralizer
(`{goldLoss:token|tokens}`) and a nested localization lookup
(`{class:loc:Classes.{}.Title}`). Nothing in the sim needs to render text, but
it confirms that the variables an event writes and the text a player reads share
one namespace, so a variable is not purely internal bookkeeping.

`tools/show_dialog.py` renders any dialog by name with the text resolved, which
is the fastest way to read one.

### The generation parameters we still ignore

`GenerationParams` confirms `maxDeadEnds` and `minFinishDistance` are real fields
whose values we could not recover, and lists a lot we never implemented:
`portalsCount`, `minPortalDistance`, `rerollShrinesCount`, `questCount`,
`extraQuestRoomCount`, `secretRoomCount`, `questRoomAllowedDoors`,
`questRoomGuaranteedDoors`, `finalLevel`, `mode`, `chip`, `quest`,
`longRunReward`.

### Scorecard against the player report

| claim | verdict |
|---|---|
| a fight in every room, whatever its type | **confirmed**, `ChoosePacks` errors on a room without a pack |
| the shop or shrine appears only after the fight is won | **confirmed**, `AfterFight` calls `M_Shop.set_open` |
| an event on entering every level | **confirmed**, `C_Levels.StartDialog` on the level change |
| no fight in the first room of a level | **confirmed and data-driven**, `FightInFirst` |
| that first room is a shop | **confirmed from level 2 on**: `ChooseStartRoom` makes it `Start | ItemShop` (2026-10-29) |
| quest rooms have no fight | **likely**: there is no Quest pack in `EnemyPacks.json`, but not proven |

## The run does not start from `Game.Team.Packs`

A player reported starting a run with **four** humans, one with a crossbow, one
with a shield, one with a sword and one bare. The sim starts five bare Novices
at 750 Power, on `Game.Team.Packs`, which really does read as five `Novice` rows
with `Number: 1` and every entry of `Team.Items` at 0.

The starting squad is chosen, and the choices are in a file this project never
loaded: `ChipChoice/Squads.json`.

| squad | units | unlock |
|---|---|---|
| **Squad1** | `stone-sword@4,2`, `crossbow@3,4`, unarmed`@2,3`, `shield@5,3` | **none** |
| Squad2 | `hood-dark`, unarmed, `stone-sword`, unarmed, `shaman-mask` | Cultist |
| Squad3 | `football`, `paddle-ball`, `gloves` | Scientist |
| Squad4 | `ring-green`, `lance`, `shield` | Mage |
| Squad5 | `plague-mask`, `chainsaw` | Squad5 |
| Squad6 | `burning-ring`, three unarmed | Squad6 |
| Squad7 | `pretzel`, `bed`, unarmed | Squad7 |
| Squad8 | `gun`, `mad-claws`, `gloves`, unarmed | Squad8 |

`Squad1` is the only one with no `unlockCondition`, so it is the default start,
and it is exactly what the player described. Every unit also carries its own
`cells`, so the game ships the starting **placement** as well as the roster.

**Why this matters more than four against five.** The composition is the point:
`Squad1` has a shield in front, a crossbow behind and a sword, where the sim
fields five identical unarmed bodies. Any early-fight result measured against
five bare Novices is measuring a squad the game never gives anyone, and this is
the third different answer this project has had for the opening roster. It first
read `Team.Items`' keys as a draw pool and opened at ~20,000 Power, then was
corrected to five bare Novices at 750, and both were wrong.

It also bears directly on the room-fight work on the `room-fights` branch, where
every baseline finished at level 1.000: a squad with no frontline and no ranged
unit is the worst possible test of whether a room's fight is survivable.

**How to apply.** `load_ruleset` already takes a `chip` argument and the modes
carry `Chips` (`Crazy`, `Default`, `Easy`, `Hard`, `Hunger`, `Mutagens`,
`ShortPvP`), so the loader has the shape for this; what is missing is reading
`ChipChoice/Squads.json` and starting from `Squad1` with its cells.

Two smaller confirmations from the same report. The pit that takes a human for
food is in every room, and `Game.Food.foodPerSacrifice` is **4**, which is what
`RunState.sacrifice` already pays: that mechanic is right. And `Game.json`
carries `Dialogs`, `WinDialog`, `LossDialog`, `FixedLevel` and `GenerateRooms`
at the top level, none of which this sim reads.

## Fog of war, teleports, and what the observation is quietly leaking

Three player reports, all three checked against the binary. Two are real and
unmodelled, and the third is real but not quite what was remembered.

### The map is discovered, not given

`RoomState` is `Unknown = 0`, `Unexplored = 1`, `Explored = 2`, `Current = 4`,
and `Rooms.json` ships `Explored: false`. `C_Rooms.SetCurrent` is where it
happens: it sets the entered room's `state`, then walks `M_Room.get_neighbors`
reading each neighbour's `get_state`, which is the reveal step. So a level is
uncovered a room at a time, exactly as reported.

**This sim does not model it, and the observation actively hands the policy the
whole map.** `rl/env.py:_encode` carries:

    d_here / far          distance to the boss, from `RoomMap.to_boss`
    len(rooms) / 20       the level's room count
    cleared / len(rooms)  the fraction of the level cleared
    around[base + 2]      whether a neighbour is nearer the boss

`to_boss` is a BFS over the **entire** graph, computed in `RoomMap.__init__`
before a single room is entered, so the agent knows from its first step how far
the boss is from anywhere, how big the level is, and which direction closes the
distance. A player knows none of that. `_move_targets` leans on it too, picking
which portal to expose by `min(..., key=to_boss)`.

This is the first fidelity gap found here that makes the task **easier** than the
game rather than cheaper to exploit, and it is on the agent's side of the line:
every navigation number in `notes/rl.md` was measured by a policy playing with
the lights on. Modelling it means a per-room `state`, an observation restricted
to what has been revealed, and `to_boss` computed over the known subgraph with
some convention for the unknown, which is a design decision rather than a
lookup.

### Teleport rooms exist and no generated level has one

`RoomType.Portal = 32`, `C_Room.CanBeTeleportedTo` / `CanBeTeleportedFrom`,
`C_Rooms.TeleportTo`, and `V_Room.ActivateTeleportCorners` called from
`SetCurrent`. `GenerationParams` carries `portalsCount` and `minPortalDistance`.

`RoomMap` already supports them: `__init__` links every portal room to every
other, and `from_table` reads the shipped `Portals` list. But `sim/mapgen.py`
sets `portalsCount` to 0 and places none, so **the fixed map has three portals
and every level a run actually plays has zero**. The `portal` move exists in the
action space and is never legal.

**Superseded 2026-10-29.** `portalsCount` is written, as `num / 7 + 1`, and
generated levels now carry two to four portals; see "Portals, and
`PositionRooms` read end to end" at the end of this file.

### The vision mutation is `BossVision`, and it reveals the boss

`Mutations.json` has one map-related entry, ID 188 `BossVision`
(`Quest: 1`, comment `RedStringsBar`), and `C_BossVisionMutation.OnNewLevel`
walks every room reading `get_type` and `get_state`. So it fires on each new
level and reveals a room by type: the **boss**, not a random one. The other
room-ish mutation is ID 673 `RoomCount` (`SubType: EmptyRooms`, `rooms: 1`),
which adds an empty room rather than revealing anything.

A mutation that reveals the boss is worth nothing to an agent that already knows
where the boss is, which is another reason the fog matters: it is not only a
difficulty question, it decides whether a whole mutation has any value.

### Implemented, 2026-09-02

The reveal rule is `C_Rooms.SetCurrent` read instruction by instruction, and it
is smaller than it sounds:

    previous current -> EXPLORED
    entered room     -> CURRENT
    for each door neighbour:
        if type carries QuestExtra: skip        # bt eax, 0xa
        if state is not UNKNOWN:    skip        # test eax, eax
        state -> UNEXPLORED

Two details are worth keeping. The neighbour walk is over
`Dictionary<Direction, M_Room>`, so it follows **doors only** and a portal link
reveals nothing, which is why `RoomMap` now keeps `_ortho` beside `_adj`. And
the `QuestExtra` skip means an extra quest room is never revealed by walking
past it, so those have to be found some other way.

**A revealed room shows what it is, and that was checked rather than assumed.**
`V_MinimapRoom` holds `iconsByState`, a `Dictionary<RoomState,
Dictionary<RoomType, string>>`, and its static constructor builds nine icons
under `unexplored` for the nine it builds under `explored`:
`unexplored-shop`, `unexplored-food-shop`, `unexplored-static-shop`,
`unexplored-altar`, `unexplored-inactive-altar`, `unexplored-quest`,
`unexplored-boss`, `unexplored-final-boss`, and the plain `unexplored`
background. There is no `unknown-` icon of any kind. So the fog hides a room's
**existence**, not its type: once a door reveals a room the player can see it is
a shop, and the observation is allowed to say so. That settles what would
otherwise have been a guess about how much the neighbour vector may carry.

The design decision the earlier note left open, what `to_boss` becomes, resolved
this way. `RoomMap.to_boss` stays exactly as it was, a BFS over the whole map,
because the checks and the map generator want ground truth. Beside it is
`known_to_boss`, the same BFS restricted to revealed rooms, **empty until the
boss is found**, recomputed in `set_current` rather than on demand. The
observation reads only the second, and carries a `boss_found` flag next to the
distance, because without it a distance of 0 means "standing on the boss" and
"no idea where the boss is" at once and the two want opposite moves. The
level-wide features became level-so-far features: rooms seen instead of rooms,
cleared over seen instead of cleared over all, pantries among the seen ones, and
a new frontier fraction, which is the only sense of "how much is left" that
survives hiding the level size. `_move_targets` picks its portal by
`known_to_boss` too.

`rl/heuristic.py` navigates on `known_to_boss` as well. A baseline that can see
the boss from the start room is not a baseline for a policy that cannot, and the
heuristic is what every trained agent is scored against.

**The check found a second leak, which is the point of writing checks that way.**
The test rewrites the kind and cleared flag of every room the squad has not seen
and asserts the encoding does not move; it moved by one feature. That feature was
the squad-power-against-this-room scalar, which read `st.room_power()`, and
`room_power` is `CalculatePower`'s share: a total scaled by `len(rooms)` divided
by `level_weight`, a sum over **every** room's multiplier. Faithful for the sim,
and a back door into the size and the shop density of an unwalked level for the
observation. The sim keeps `room_power`; the observation now scales by the level
row's own `PowerPerRoom` against this room's multiplier, which says the same
thing about difficulty and nothing about the unseen map. The check sweeps twelve
seeds and six hops each, 69 states and 217 hidden rooms rewritten, and the
paired check in the other direction confirms a *visible* neighbour still moves
the encoding.

`BossVision`, mutation 188, is now real: `RoomMap.reveal_boss` puts the boss on
the map and `RunState.next_level` calls it when the run holds the mutation. Its
registry note said "UI only", which was true only while this sim handed the
whole map over for free.

`tools/render_run.py` draws the map the agent is actually playing with: unknown
rooms are not drawn and edges into them are not drawn, while the bounds still
come from the whole level so the picture does not jump about as it is uncovered.

**What the fog is worth, measured.** `tools/fog_cost.py` plays the heuristic
over the same 60 seeds twice, once under the fog and once with `--lights-on`,
which reveals the level at an unchanged `obs_dim`:

    fog        3.433  (sd 1.101)
    lights on  3.983  (sd 0.922)
    paired    +0.550, lights on better on 24 of 60, worse on 12

So free sight of the map is worth **half a level** to a policy that navigates on
it. Two things follow. The lights-on arm at 3.983 sits on top of the 3.946
recorded for this heuristic over 240 seeds, which is the cross-check that
`lights_on` really does reproduce the environment as it was, and it means
**every baseline in this repo was measured with the lights on**. And the fog
widens the spread as well as lowering the mean, 0.922 to 1.101, which is what a
harder navigation problem should do.

**Not re-baselined here.** Batch 1 is the interface-breaking batch and the
measurement rule holds: RL numbers are taken at a batch boundary, not per
feature. The above is a heuristic check that the feature changes something, and
it costs minutes rather than hours. `obs_dim` moved from 203 to 210, so every
existing checkpoint is against a different observation and the `roomfight*`
numbers do not carry over.

## What is left, and in what order

"Implement every feature" is the right direction and the wrong target, for
three reasons this project has already paid for.

**Some features provably cannot fire in Default play.** `StatShops` is 0 on all
twelve level rows, `C_Consumables.Add` has exactly one caller
(`C_ConsumableShop.Buy`), and that shop is only built in a `TalentShop` room, so
consumables are unreachable. Implementing them would add code that can never
execute and a maintenance surface that can never be tested. That is not
fidelity.
(**Wrong, 2026-10-29**: the shop is also built in every boss room but the
last, from the `ConsumableShop` bit `ChooseFinishRoom` sets.)

**Every environment change invalidates every agent and every number.** This has
happened four times in a day. The cost is not the implementation, it is the
re-baselining, so features that touch the same measurement should land together
rather than one at a time.

**The thing worth being faithful about is the decision.** A gap matters if it
changes what the agent chooses between or how a fight resolves. Sorted that way:

**Tier 1, navigation. Land as one change.** Fog of war and portals. Portals are
a navigation option and fog is what makes navigation a decision at all; done
separately they cost two invalidations for one result. This also removes an
advantage the agent currently has over a player, which no other item on this
list does.

**Tier 2, fight outcomes.** `C_Fight`'s escalation schedule: a damage bonus over
time at 120s, a dying DoT at 180s, and `_LONG_TIME_WITHOUT_DAMAGE = 8`. Our
`max_fight_seconds = 120` is that number wearing the wrong meaning, and it
changes how every long fight ends. Alongside it, mutation coverage: 259 of 1,094
offers are implemented, which is what caps the shelf at +0.13 and therefore
caps every mutation result this project has measured.

**Tier 3, the decision layer that does not exist yet.** Quest rooms and the
level-entry dialog. `M_Dialog` carries `choices`, branching `outcomes`, `events`
and `unlocks`, and `C_Levels.StartDialog` fires one on every level change.
**The agent currently makes zero choices per level transition where a player
makes one**, and there are eleven quests in `Quests.json` on top. In decision
terms this is the largest hole in the sim, and it is a bigger build than
everything above it put together.

**Tier 4, completeness.** Secret rooms (`activatesSecret`,
`roomsToActivateSecret = 2`, level 7 only), `PermanentShop`, `TalentShop`,
`QuestExtra`, `FinalBoss`, and the three `GenerationParams` fields whose values
could not be recovered. Low decision impact, worth doing when the tiers above
are done.

**Consumables, corrected.** An earlier version of this list said not to
implement them because `StatShops` is 0 and they cannot fire. That was a
decision-impact judgment smuggled into a fidelity backlog: the question for a
faithful sim is whether the game has the feature, not whether the mode we happen
to train on reaches it. `StatShops` is 0 across all eight Default chips
(default, easy, hard, hunger, mutagens, crazy, shortpvp, arcade), but
`KingOfTheHill`, `Arcade` and `Tasks` are separate modes that have not been
checked, and a `TalentShop` room in any of them makes consumables live.
Implement the mechanism, then record where it fires.

### The project goal is completeness, and what that can and cannot mean

The target is every mode and every feature: `Common`, `Default`,
`KingOfTheHill`, `Arcade` and `Tasks`, with Default's eight chips underneath it.
`load_ruleset(mode, chip)` already layers them, so the plumbing exists; what is
missing is the mechanics each one turns on. `crazy` alone is two levels, one of
3 rooms and one of 100.

Two precisions, so "done" is a thing that can actually be reached.

**Bit-exact behavioural equality is out of reach, and this repository already
measured why.** Nudging every start position by `1e-4` and re-running the *same*
engine flips the winner in about 1 fight in 12 with splash, and the cross-engine
error is the same order (see "The residual error is chaos, not logic" in
`notes/rust-core.md`). float32 against float64 over a 120-second fight is a far
larger perturbation than `1e-4`. So identical inputs will not give identical
outcomes, ever, in any implementation that is not the original binary. The
reachable target is **every mechanism present and correct, with outcome
distributions matching** -- which is a real, checkable standard, and the one the
differential testing already works to.

**Some constants are unrecoverable.** `maxDeadEnds`, `minFinishDistance`,
whether a room may cover several squares, the anti-repeat weighting inside a
quality. The mechanism can be exact while the number is a choice. A complete sim
still has `sim/assumptions.py` in it; that file is the honest boundary of the
work, not a to-do list that ever empties.

**The real risk is unverifiable work, not wasted work.** With completeness as
the goal the failure mode is forty features implemented and none of them tested,
which is exactly how `vampirism` sat reading `percent` where every row says
`value`, healing nothing, while being counted as implemented. Every feature
needs a check that it *changes something*, not that it parses. Completeness
without that is completeness on paper.

### The design decision fog forces

`to_boss` is a BFS over the whole graph and four observation features read it.
Under fog there is no whole graph, so something has to replace it, and the
choice changes what the agent knows:

- drop the boss-distance features and let the policy navigate on the local view
  and the room-kind one-hot alone;
- compute distance over the **revealed** subgraph, which needs a convention for
  unreached rooms (optimistic, pessimistic, or a separate "unknown" flag);
- expose a frontier instead: how many revealed rooms are still unentered, and in
  which directions.

These are different agents, not different implementations of one agent, so the
choice wants measuring rather than picking. `obs_dim` moves either way, so it
gets the `--blind-*` treatment: hold the replacement features at zero and keep
them in the vector.

## Portals, and `PositionRooms` read end to end (2026-10-29)

Portals were next in Batch 1, with `portalsCount` noted as never written in the
Default path. It is written. Finding the write led through the rest of
`LevelGenerator.PositionRooms`, and four of its five steps turned out to differ
from the port.

### The parameters

`C_Rooms.Generate` keeps its `GenerationParams` at `rsp + 0x30` (it invokes the
`BeforeGenerationDelegate` with `lea rdx, [rsp + 0x30]`), so every field is a
fixed stack slot and its writes can be read off directly:

    field               slot         value
    portalsCount        rsp + 0x54   num / 7 + 1     0x92492493, add, sar 2: a signed divide by 7
    minPortalDistance   rsp + 0x70   3               a literal
    minFinishDistance   rsp + 0x48   IC_GameMode.GetRoomsMinFinishDistance(num)
    maxDeadEnds         rsp + 0x44   0               zeroed by a movups over rsp + 0x40, never written

`GetRoomsMinFinishDistance` is `IC_GameMode` slot 4. `C_DefaultMode` implements
it as `num / 6 + 2` (`0x2aaaaaab` is a divide by 6) and `C_ArcadeMode` as
`num - 1`. All three were in `sim/assumptions.py` as unrecoverable. They are set
after the delegate runs, so the `RoomCount` mutation's extra rooms feed into
them. `maxDeadEnds` stays open, with its obvious writers ruled out: the one
subscriber to the delegate, `C_RoomCountMutation.OnBeforeGeneration`, adds to
`num` and the shop counts and writes nothing else.

When `LevelGenerator.Generate` returns false, `C_Rooms.Generate` disposes of it
and builds another with the same parameters, with no cap. `Generate` returns
what `PositionRooms` returns, so a placement step that finds nothing rebuilds
the level. The port used to relax the predicate instead.

### The five steps

Every chooser draws uniformly from the rooms that qualify. `RND.Element` is
inlined as `list[rnd.Next(list.Count)]`, so it shows up as a virtual call on
the generator's `RND` followed by an indexed load.

1. `ChooseFinishRoom`: untyped, not an articulation point, a dead end or exactly
   two neighbours, `maxDistance >= minFinishDistance`. The port took the best of
   these by average distance.
2. `ChooseStartRoom` over `CouldBeStartRoom(room, d)`: untyped, not an
   articulation point, at least `d` from the finish, with `d` counting down from
   `minFinishDistance` until a room qualifies. The port took the furthest room.
   On every level after the first the start is `Start | ItemShop` (`or eax, 5`),
   so each later level opens in an item shop. `CalculatePower` tests `Start`
   before `ItemShop` and pays the start nothing, and its weight sum is built from
   the row's counts, so this shop adds nothing to the level's gold or Power.
3. `ChooseDiversePositions(type, count, threshold, null)` once per shop type,
   the type with more rooms first and item shops on a tie. Each draw is at least
   `threshold` from the rooms this call has already drawn; the start, the boss
   and the other shop type are not measured against. A draw that finds nothing
   discards the partial set, and after ten of those the threshold drops by one.
   The thresholds are `num >= 18 ? num / 6 : 2` for item shops and
   `num >= 16 ? num / 4 : 3` for food shops. The port started at the map's whole
   width and measured against every room placed so far.
4. `ChoosePortals(portalsCount, minPortalDistance)`, only when
   `portalsCount > 1` (with a secret room the game retries at shrinking
   distances and needs `secretRoomCount + 2`; secret rooms are not generated).
   The candidates are dead ends that may carry a portal (`roomTypesWithNoPortal
   = 34307` is `Start | Boss | Quest | QuestExtra | Secret`, so shops may),
   topped up to `2 * portalsCount` from the room list, sorted by mean distance
   to each other, and taken greedily at least `minPortalDistance` apart. Then one
   more goes on the most central room that clears the same distance, and if
   fewer than two land the step is undone. On Default levels 5 and 9 (levels 3,
   5 and 9 on a `shortpvp` chip) the start room is made a portal first and
   counts as one of them. The three comparators were read too:
   `maxAverageDistance` and `maxTmpValue` sort descending, `minAverageDistance`
   ascending.
5. `ChooseTreasureRooms`, over the rooms typed exactly `Default` or `Portal`:
   `StatShops` get `TalentShop` (`0x1040`), `RerollShrines` `MutationShop`
   (`0x140`), `Shrines` the shrine. The port had this one right.

Over 300 seeds a level, no shipped row fails placement once, and the portal
counts come out as: level 1 (7 rooms) always exactly 2, levels 2 to 11 mostly 3
with a sixth to a third at 4 where the room count reaches 14, level 12 mostly 4.
The walk from start to boss shortens from 4.2 to 8.3 rooms under the old
placement to 3.4 to 5.7, before any teleport.

### Teleporting

`C_Room.CanBeTeleportedTo` is the whole rule: the target's state is not
`UNKNOWN`, it is not the current room, the current room's `fightResult` is set,
and both rooms carry the `Portal` bit. A target only has to be on the map, so a
teleport can land in a room nobody has entered. `AfterFight` writes
`2 * win - 1`, so a lost fight counts as set.

A teleport costs nothing. `C_Food.Move` has two callers, the door walk
(`RoomTransition.OnTransitBlocked`) and `C_Rooms.InstantMove`, and the minimap
click (`V_MinimapRoom.OnLeftClick`, which calls `C_Rooms.TeleportTo`) reaches
neither. `M_Food.canMove` is read on the door path only, so a starving squad on
a portal can still teleport. `TeleportTo` runs `SetCurrent` and
`C_Room.AfterMoveInto` as a move does, so arriving reveals the room's doors and
fights a room that has not been fought.

The minimap marks portals in every revealed state (`teleportsByState` has
`unexplored-teleport`, `explored-teleport` and `current-teleport`), so the
observation may say which revealed rooms are portals.

### In the sim

- `sim/mapgen.py` runs the five steps in the game's order and regenerates on a
  failed step. `RoomMap.portals` is now filled on generated levels, and a room
  carries `extras` for a second kind (`Room.has`).
- `RunState`: a move goes through a door (`RoomMap.doors`); a teleport is its
  own action, `("teleport", rid)`, free, from `RoomMap.teleports`. A portal link
  used to be a move that charged a feeding. `stranded()` replaces "no legal
  action": a run whose only actions are teleports into cleared rooms with
  nothing to buy is lost, since otherwise free teleports would let a starving
  squad (and an agent) put off a loss for ever.
- `rl/env.py`: four teleport slots after the four directions, in the order the
  portals were revealed (`RoomMap.revealed_portals`). Ordering by name would
  have leaked: a revealed portal's place among all of a level's portals says how
  many unseen ones sort before it. Each door neighbour and slot has a portal
  bit, the room kinds are multi-hot, and a flag says whether the squad stands on
  a portal. `obs_dim` 210 to 258, actions 33 to 36, so every checkpoint is
  stale.
- `rl/heuristic.py` teleports only to an unentered room, to a room strictly
  nearer the known boss, or, when the larder cannot pay for a door, to a stocked
  food shop. On a tie a door wins.

The no-leak check now also flips whether each hidden room is a portal, and has
its own positive control: flipping a visible neighbour moves the encoding.

### What it is worth

`tools/portal_cost.py`, the heuristic over seeds 30,000 to 30,239 on the Rust
core:

    faithful       3.663  (sd 0.903)   teleports 0.80 a run, in 125 of 240 runs
    no portals     3.425  (sd 1.006)   the same levels with the portals taken off
    old placement  3.425  (sd 1.097)   sim/mapgen.py as of da2e518

    portals, paired                 +0.237 [+0.115, +0.360], better on 55, worse on 23
    faithful against old, by seed   +0.237 [+0.057, +0.418]

The Python oracle over the first 120 of those seeds agrees:

    faithful       3.675  (sd 0.950)   teleports 0.81 a run, in 71 of 120 runs
    no portals     3.450  (sd 0.973)
    old placement  3.408  (sd 1.061)

    portals, paired                 +0.225 [+0.045, +0.405], better on 28, worse on 13
    faithful against old, by seed   +0.267 [+0.012, +0.522]

`ChoosePortals` draws nothing from the random stream, so the first pair differs
in the portals and nothing else until the first teleport. The rest of the port
(uniform draws, the shop spreads, a shop at every later start) nets to about
zero for this heuristic: 0.000 on the core and +0.042 on the oracle, unpaired.
This is a check that the features change something, not a baseline; Batch 1 is
still open.

### Read and not modelled

- `ChooseFinishRoom` makes the boss `Boss | ConsumableShop` on every level but
  the last (`or edx, 0x4002`) and the final boss `Boss | FinalBoss`, plus an item
  shop unless the chip is `hard`. `C_Room.InitShop` builds its controller from
  the class of the room's shop model (`M_ConsumableShop` gives a
  `C_ConsumableShop`), so whether that bit produces a consumable shop is decided
  where the models are made, which is unread (`C_Rooms.FromGeneratedData` is the
  likely place). **The note above that consumables cannot be reached in Default
  play rested on `InitShop` alone and is open again.**
- With `longRunReward` set, the level-1 start room is a `ConsumableShop` too.
  (Modelled since, see "The long-run reward" under the boss room section.)
- The quest choosers between the start and the shops, the secret-room branch of
  the portal step, and Arcade's own predicates for the finish and the start.

## What `C_Room..ctor` builds, and what nothing heals (2026-10-29, later)

Reading `C_Rooms.FromGeneratedData` to settle the consumable shop question led
into `C_Room..ctor`, which is where every room's shop model is made, and from
there to three corrections.

### The constructor dispatches on the room bits

`FromGeneratedData` builds an `M_Room` per generator node, copies the node's
type onto it, and constructs a `C_Room(room, levelData)`, handing it the level
data only when the type carries `FoodShop`. The constructor then takes the
first branch that matches:

    type & 8                 FoodShop        C_FoodShop, budget from the level data
    type & 4                 ItemShop        the run's one C_ItemShop
    bt type, 14              ConsumableShop  M_Shop<M_Consumable>, quantity 2 + (~type & 1)
    (type & 0x140) == 0x140  MutationShop    see below
    (type & 0x1040) == 0x1040 TalentShop     C_TalentShop

`ChooseFinishRoom` made every boss but the last `Boss | ConsumableShop`
(`0x4002`), and that is neither a food shop nor an item shop, so **every boss
room before the last builds a consumable shop**: three slots (two in a start
room, where `type & 1` is set), roll cost 0, opened at construction. The note
earlier in this file that consumables cannot be reached in Default play was
wrong.

The run also does not leave the boss room when the boss dies. `C_Fight.AfterFight`
calls `C_Levels.WinLevel`, which marks the level won (and, on level 4 in
Default, sets the persistent flag behind `longRunReward`) and ends the session
only on the last level. The only gameplay caller of `C_Levels.ChangeLevel` is
`V_Pipes.<MoveInternal>`, the pipe in the boss room. So the squad stays on the
level until it takes the pipe, with the consumable shop open and the doors
open behind it; the sim moves to the next level the moment the boss falls.
Both are still to be modelled.

### A generated mutation shop is 3, 1 and 2

The mutation branch reads `ShowCount`, `BuyCount`, `RollCount` and `RollCost`
from the level data when there is any, which for a generated room there never
is, and otherwise uses its own defaults: a shelf of 3 (4 in a secret room, 6 in
Arcade), 1 take, 2 rerolls (0 in a secret room), roll cost 0, and a pool named
`default` (or `secret`). The sim had been using `Rooms.Shops.Mutations.m1`,
`{ShowCount 10, BuyCount 2, RollCount 0}`, which belongs to the shipped fixed
map's one mutation room: three times the shelf and twice the takes.

`C_MutationShop.Roll` needs `gold >= rollCost` and `rollCount > 0`, pays,
decrements `rollCount` unless it is 90 or more, and builds a whole new shelf
(`UnregisterMutations`, then `CreateMutations`). `BaseMutationShop.Buy` refuses
a bought item, a short purse or `buyCount <= 0`, decrements `buyCount` and
closes the shop at zero; with takes left and the shelf bought out, `Buy` rolls a
fresh shelf for free.

What a shelf is drawn from: `C_Mutations.OnLevelChange` rebuilds the available
mutations for the level, per mutation and per class, filtered by the player's
unlocks, and finishes by reserving every mutation the run holds and every one
already on a shelf in the level's shops. `ReserveMutation` takes an (id, class)
out of the pool. So nothing the run holds is offered again. The sim now draws
by id with the same two exclusions; the per-class granularity and the unlock
state are in `sim/assumptions.py`.

The shop has a `reroll_mutations` action, and the env four mutation slots
instead of ten. `tools/mutation_value.py --runs 600`, heuristic taking against
ignoring: **+0.04 [-0.02, +0.10]** levels, 2.2 mutations a run. On the old
shelf the same test gave +0.13.

### Nothing heals a unit between fights

`C_Unit.BeforeFight` sets `health = min(desiredHealth, totalMaxHealth)` only
when the mode is KingOfTheHill, or Arcade in a boss room for team 1.
`C_Unit.AfterFight` refills mana and resets traits, actions and passives, and
never writes health. `M_Unit.set_health` has 22 callers and the `_health`
property is written directly through `ModelExtensions.Set<float>` in 17 more
places (a scan for functions that load `M_Unit`'s statics at `+0x68` and call
`Set<float>`); none of them is a routine heal. Health comes back only from
`UnitExtensions.Heal` (a heal consumable, the Medic's channelled heal, and
`HealAfterFight`, which is the "Regeneration" perk of the meta-progression
grid in `MutationGrid.json`, not a run mutation), from in-fight healing,
resurrection, and mutation 356 `FoodPackHeal`. `CS_Units.LevelUp` and
`CS_Item.ApplyBonus` both rescale it as `totalMaxHealth * ratio`.

So in Default **wounds carry over**, and the sim had been rebuilding every unit
at full health for every fight. `Human.hp` is now the share of health a unit
carries, set from the survivors after each fight and handed to the next;
`RunState.carry_hp = False` is the old behaviour, kept for measuring. A share
rather than a number of hit points is exactly what level-ups and item swaps
preserve. The pit takes the most wounded human. `FoodPackHeal` is implemented:
`UpdateHealth` heals every unit `goldSpent * koefficient / 100` of its health
when a pack is bought.

`tools/hp_cost.py --seeds 240 --fast`, the heuristic on seeds 30,000 to
30,239:

    wounds carried       2.688  (sd 0.746)   lowest health in a run, mean 0.12
    healed every fight   3.688  (sd 0.903)

    paired -1.000 [-1.105, -0.895], better on 1 of 240, worse on 169

A full level, the largest effect any single change has had in this project, and
in the direction of a harder game: the sim was handing out a free full heal
after every fight. It also changes what several things are worth. Heal
consumables, the Medic, vampirism, `FoodPackHeal` and resurrection all heal
something that now stays hurt.

The observation carries the squad's mean and lowest health share; `obs_dim`
217 to 219.

### The boss room, the pipe and the consumables, implemented

**The pipe.** A boss win calls `RunState.win_level`, which ends the run on the
last level and otherwise sets `level_won`. The squad stays where it is, doors
open; `descend` (legal in the won boss room) is the pipe, and calls
`next_level`. Before this the next level started the moment the boss fell.

**The shop.** On every level but the last the won boss room shows three
consumables, drawn from `ConsumablesByLevel` for the level (a consumable
listed twice weighs twice), no consumable twice and nothing the run carries.
`C_ConsumableShop.Buy` never reads the purse and every shipped row costs 0, so
taking one is free and the only limit is room: `M_Consumables..cctor` builds
the inventory size as `new ReactiveProperty<int>(2)`. `C_Consumable.Sell`
removes one and pays `Rooms.Shops.Consumables.SellCost`, 5 gold.

**The fourteen**, from each controller's `Use` (`C_Consumable.Use` spends a
charge of the row's `Count` and the item goes when they run out):

    1  Heal, Direct      one unit +100%                    C_HealConsumable, target = a unit
    2  Heal              every unit +30%                   range 0, so the whole team
    3  RoomCleaner       an unfought, non-boss room won     C_Room.AfterFight(true), the room's exp
                         without a fight
    4  Reserve           three Novices join                kind TeamMember|Human
    5-7 Reserve          one temporary ally for a fight    no TeamMember bit; C_Team.AfterFight
                         (Dalek, FireHead, SwoopBird)      removes temporary units
    8  Resurrection      the corpses in this room revive   C_Room.CreateCorpse, after the fight only
    9  Teleport          a random room nobody has seen     collects UNKNOWN rooms, RND.Element
    10 DejaVu            a dialog                          not modelled (no dialogs yet)
    11 AntiHunger        hunger penalties held off         M_AntiHungerStatus wraps hunger
    12 DamageAllEnemies  -                                 on no Default level's list
    13 Event             a dialog                          not modelled
    14 Reroll            a free reroll of this shop        RoomType.ShopWithChoices

RoomCleaner and Resurrection both check the room: the cleaner does nothing
(and still spends its charge) in a room whose fight has a result or in a boss
room, and the resurrection only works in one whose fight has. The sim has no
stage between entering a room and fighting it, so a cleaner is used beforehand
and spent on the next room entered; `sim/assumptions.py` lists that and the
other choices.

Corpses are kept per room (`Room.corpses`), the observation shows the two
carried consumables with their charges, the shelf, and what is waiting on the
next fight, and the env has `descend`, three `take_consumable`, two
`use_consumable` and two `sell_consumable` actions: `obs_dim` 219 to 281,
actions 31 to 39. The heuristic takes the shelf best first, sells what it has
no rule for, heals below half health (one unit) or 70% (the team), resurrects
where corpses lie, calls reserves at once, and arms a cleaner or an AntiHunger
just before walking into a fight.

`tools/consumable_value.py --seeds 240 --fast`, the shop against the same
seeds with `take_consumable` struck out:

    takes them    3.367  (sd 1.080)   uses a run: heal_one 1.35, heal_all 1.12,
                                      reserve_humans 1.12, reserve_ally 0.90,
                                      cleaner 0.59, resurrection 0.42, anti_hunger 0.36
    ignores them  2.646  (sd 0.704)

    paired +0.721 [+0.597, +0.844], better on 116 of 240, worse on 8

Most of that is healing: with wounds carried between fights, a free heal in
every boss room is the only routine way to get health back.

### The long-run reward (2026-10-30)

`C_Levels.WinLevel` checks `M_Levels.currentLevel == 4` and the mode, and in
Default it sets `M_PersistentData._longRunReward`, a saved flag, to true.
`C_Rooms.Generate` reads it back when it fills `GenerationParams`: in Default,
on level 1 (`params.level == 1`), with any chip but `crazy` (an inlined string
compare), a set flag sets `params.longRunReward` and is written back to false.
`ChooseStartRoom` then ors `ConsumableShop` (0x4000) into the start room, and
`C_Room..ctor` builds the shop with `2 + (~type & 1)` = 2 slots, since `Start`
is bit 1, open from construction. So a run that beats level 4 opens the next
one standing in a two-slot consumable shop, drawn from level 1's list, and the
reward is spent.

In the sim, `RunState.long_run_reward` is the flag as the run found it,
`win_level` on level 4 sets `long_run_reward_earned`, and the boss room's shop
code now asks `consumable_shelf(room)`, which answers for either shop. Carrying
the flag between runs is the environment's: `DespotRunEnv(long_run_reward=...)`
is False by default (a fresh save, and every seed's run independent of the
episodes before it), True for every run, or "carry" for the save's behaviour.

`tools/ablate.py long_run_reward --seeds 2400 --start 40000 --fast --jobs 8`:

    with the reward     3.363  (sd 1.117)
    without             3.216  (sd 1.157)
    paired +0.147 [+0.090, +0.205], better on 915 of 2400, worse on 748

The heuristic beats level 4 in 16% of runs (384 of 2400), so under "carry" a
heuristic player would hold the reward about one run in six and gain about
+0.02 levels from it on average.

## The level-entry dialogs, implemented (2026-10-30)

`sim/dialogs.py` runs the 46 dialogs of `Game.Dialogs` from
`EncryptedMainGroup/dialogs.json`. What was read for it, beyond the schema
section earlier in this file:

- **The draw.** `C_Levels.StartDialog` loops over random picks from the pool,
  asks `C_Dialogs.StartDialog` to start each, and removes only the one that
  starts. A dialog whose gates fail stays in the pool for a later level. It
  runs on every level change, the first included, since `C_Session.Begin`
  calls `ChangeLevel`.
- **The gates.** `C_Dialogs.PrepareEvents(M_Dialog)` walks each choice's
  outcomes and prepares their events with the choice index as `num`, folding
  `C_Event.GetEnabledState` into `enableds` and `hiddens`. So a choice is gated
  by what it leads to: `MinusGold` is a `CheckGold`, which is why "buy for 5"
  greys out on a short purse. The body's own gates decide whether the dialog
  starts (`Stores` needs 5 gold, `Mushrooms` 20 food). Events are prepared in
  order and `DefineVariables` defines while preparing, so a node can define a
  variable and test it (`OneHandBandit`'s `robotsGold`).
- **Links** name a path in the localization-key scheme; a path that ends on a
  choice with several outcomes means taking that choice again, which is how
  `RedStringsBar` and `OneHandBandit` loop back to a coin flip. `#` is the body.
- **The events.** `GetNames` picks random units into the dialog's `units`,
  which `RemoveUnit`, `CloneUnit` and `RemoveHealth` act on by 1-based `id`;
  `RemoveHealth` multiplies health by `1 - percent / 100`, every unit when it
  names none; `RemoveItem` is `C_Player.DownGradeUnit` and leaves the item's
  cost in `itemCost`; `HasSlot` counts the team's cells against 49; `Ambush`
  resets the current room's `fightResult` and closes its doors, so the start
  room's pack attacks (and `CalculatePower` gives a start room `ItemsMult` of
  Power, though no gold). A `MinusFood` with no amount spends the dialog's own
  `CheckFood` amount. `GiveUnit` gives `numberOfUnitsToGive` units when the
  dialog defines it (`Reproductor`: half the team).
- **Consumable 13**, `Event`, opens a pool dialog (`C_EventConsumable.Use`
  calls `C_Levels.StartDialog`). `DejaVu` (10) is a rewind to a save after a
  wipe and is still not modelled.

In the run, a dialog is modal: while one is open the only legal actions are
`("choose", i)`. Nodes with a single choice are taken without spending a step.
The env has four `choose` actions and the observation a flag plus a one-hot over
the 69 decision nodes; `obs_dim` 281 to 356, actions 39 to 43. The heuristic
takes the choice with the best expected immediate value, one node deep, in
guessed gold equivalents (`rl/heuristic.py`, `_EVENT_GOLD`).

A random walk of every dialog from varied states runs each to its end with no
error; 44 of the 46 change gold, food, the squad, the mutations or the items on
some path. `tools/dialog_value.py --seeds 240 --fast`:

    no dialogs         3.367  (sd 1.080)
    heuristic chooses  3.562  (sd 1.146)   5.03 dialog choices a run
    random choices     3.408  (sd 1.162)

    dialogs, heuristic against none     +0.196 [+0.021, +0.370]
    choosing, heuristic against random  +0.154 [+0.012, +0.296]

The no-dialog arm reproduces `tools/consumable_value.py`'s 3.367 to the last
digit, which is the check that turning the dialogs off leaves the rest alone.
The choice matters: about five decisions a run, worth a sixth of a level
between a rough heuristic and a coin.

## The pack chooses the room (2026-10-30)

`M_EnemyPack` carries `layouts`, and `ChooseLayout` takes one of them (at random
among those whose player cells match, logging "Pack id=... does not have any
associated layouts" when there are none). `LayoutsByPack.json` gives every
shipped pack exactly one, so **the pack fixes the battlefield**. Each
`EnemyPacks` row also names a `Zone`, `e1` to `e3`, and every zone a Default
pack's rows name exists in that pack's layout. The 11 packs with no layout are
ids 1001 to 1011, which no Default level draws.

The sim used to fight every room in any of the 77 layouts at random, 35 of
which no pack uses at all, with every enemy in `e1`. Now a fight is fought in
its pack's layout with each enemy in its row's zone; `RunState.pack_layouts`
keeps the old draw for measuring. `SpecialRoomLayouts.csv` (`sci-quest` and
the like) belongs to the quest rooms and waits on them.

`tools/ablate.py pack_layouts --seeds 240 --fast`, the heuristic on seeds
30,000 to 30,239:

    pack layouts   3.300  (sd 1.137)
    random layout  3.562  (sd 1.146)

    paired -0.263 [-0.439, -0.086], better on 63 of 240, worse on 94

The packs' own rooms are harder for this squad than a random room was; why has
not been measured. `tools/ablate.py` is the general form of `tools/hp_cost.py`, for any of the
`RunState` switches that keep an old behaviour for measuring (`carry_hp`,
`pack_layouts`, `dialogs_on`).

## DejaVu, the fourteenth consumable (2026-10-30)

`C_DejaVuConsumable` is never used by hand. `Take` enables it, and `Enable`
saves the run (`PrepareData`), subscribes to `C_Session.OnLoss`, and saves again
whenever a level starts while it is carried. `OnLoss` catches the loss and opens
the `DejaVu` dialog ("Now let's backstep a bit and imagine you NOT losing all
your puny humans"), whose one choice fires the `DejaVu` event, and `Use` loads
the save with `Loader.LoadGameFromData`. So it is a second life: a wipe while
carrying one goes back to the last save.

The sim keeps the save in `RunState.dejavu_save` and rewinds in
`dejavu_rewind` on a wipe (not on its own stranded rule, which the game does
not have). Two choices, both in `sim/assumptions.py`: the DejaVu is spent by the
rewind, and the random stream keeps running rather than being rewound with the
rest. The second matters: with the stream rewound a deterministic policy replays
the level move for move and dies in the same place, which a reloaded game does
not do (`notes/rust-core.md`, a 1e-4 nudge flips one fight in twelve). On the
heuristic over 240 seeds, with the stream rewound the DejaVu fired in 91 runs
and the mean moved only from 3.300 to 3.317 (unpaired, against the run before
DejaVu was modelled); with it kept, 96 rewinds and

    DejaVu on against off, paired  +0.071 [+0.034, +0.107]

The heuristic takes it before anything else on a shelf. All fourteen consumables
but `DamageAllEnemies`, which no Default level lists, now do what they do in
the game. With them all, the shop is worth +0.692 [+0.569, +0.814] to the
heuristic (`tools/consumable_value.py`, dialogs and pack layouts on).

## Quests, all eleven implemented (2026-10-30)

### Where the dialogs were

The quest dialogs are in neither `dialogs.json` nor any table under the
encrypted groups, and only four of their localization keys appear as string
literals in the code. They are NodeCanvas `DialogueTree` graphs serialized into
the quest prefabs, each a `DialogueTreeController` whose `_serializedGraph` is
a JSON string inside a MonoBehaviour of `sharedassets2.assets` or
`sharedassets3.assets`. The MonoBehaviours have no type trees (IL2CPP strips
them), so `tools/dump_dialogue_trees.py` reads the string by hand after the
fixed header and names each graph `<prefab root>.<GameObject>`. 34 come out;
32 belong to the eleven quests (the Spider quest's keys say `Monster`), two to
the despot's own dialogues. The same `CheckQuestStatus : DialogConditionTask`
class in `dump.cs` is what pointed at NodeCanvas.

A graph is walked as NodeCanvas walks it: an action node runs its action list
and goes to its child, a condition node to its first child when the condition
holds and its second when not, a statement to its child, and a
multiple-choice node waits for the player. Every graph has node 0 as its only
root, every condition node exactly two children, and no node more than three
choices, so the existing `choose_0..3` actions cover them. Of the 31 action
types only `SetStatus`, `ApplyOutcome`, `CallFunction` (and its
`CallFunctionAndWaitForEvent` and generic forms) and `CheckEndGame` touch the
game; the rest are camera, sound, animation and input. `ApplyOutcome(i)`
applies `outcomes[i - 1]` through `C_Dialogs.ApplyEvents`, the event engine
the level dialogs already use. `CheckQuestStatus` is an equality test whose
unset parameter is 0 (Uninitialized), and `DeselectNovices` starts a UI
coroutine and returns true.

### Which quest, and when its dialog runs

`DataLoaders.LevelData.Load` splits each `Levels.Quest` shortlist on commas into
a `DynamicWeightedList<string>` (factor 2), keeps it in a static dictionary
keyed by the shortlist's text, and draws one name per level into
`M_LevelData.randomizedQuestNames`; `C_Levels.CreateQuestModel` writes that
quest's row into the level data. The sim draws uniformly. The list's bias works
across the runs of one launch, which independent runs cannot carry; within one
run each shortlist is drawn from once, so the bias never acts inside a run.

`V_Rooms.MoveCamera` calls `V_Quest.Launch` on every arrival in a room that has
a `V_Quest`, and `Launch` runs the dialog `GetDialogIndex(room)` names, none at
-1. Only the quest room gets the prefab: `TryGetPrefabName` answers for
`model.room` alone. An extra room's dialog is started by the controller after
its fight.

### The map

`C_Rooms.Generate` copies the quest's row into `GenerationParams`
(`questCount` 1, `extraQuestRoomCount = ExtraRooms`, `secretRoomCount` = the
row's flag plus `SecretRooms`, the allowed and guaranteed doors, and the
`Quest` enum), and `PositionRooms` places the quest between the start and the
shops:

  * `ChooseQuestRoom`: an untyped room whose doors all lie in `Doors` and which
    has every one of `GuaranteedDoors`, drawn uniformly, except that Flight's
    list is sorted by `pos.x` and its leftmost room is taken. The room gets
    `Quest` (512).
  * `ChooseQuestExtraRoom`, once per extra room: untyped, not an articulation
    point, a dead end or two neighbours, more than one room from the quest
    room; uniform, except Flight takes the rightmost candidate and only when it
    lies left of the quest room and at most three rows off. `QuestExtra`
    (1024).
  * `CountValidPaths(start, quest, QuestRoomCondition)` must be positive: some
    simple path from the start reaches the quest room without stepping on the
    boss or an extra room (`test type, 0x402`).

Any of the three failing fails the generation, which is retried as before. All
eleven quests place on every one of 40 seeds; Flight needs 5.7 attempts on
average, the rest about one. `Direction` maps to the sim's (row, col) with Up a
row less, since `RoomNode.GetName` prints `topBorder - pos.y`.

### The rooms

`C_GameMode.GenerateRoom` gives a quest room its `RoomParams` layout from
`SpecialRoomLayouts.csv` and, only when the block has `Packs`, exactly that
pack: the quest room never fights; the extra rooms of Sci (five level-3
Zombies), Cube (six Daleks), Rat (four Mancracks) and SecretRoom (four
FireHeads) do; Flight's and Bot's do not. `C_Rooms.CalculatePower` leaves both
quest kinds out of its weight total, gives them an `expectedPower` of 0, pays a
quest room nothing and an extra room the plain room's gold share (nothing for
Flight and Bot).

The fog had the rule half done: the walk-past reveal already skipped
`QuestExtra`. The other half is `RoomTransition.CheckDirection`, which refuses a
move into a room still at `Unknown`, so an extra room cannot be entered until
the quest puts it on the map (`OnStatus(Accepted)` sets it to `Unexplored`).
The sim had let a move go through any door, and the baseline walked into the
Sci lab before meeting the scientist in 20 of 120 runs. The environment's
neighbour block now shows a door into an unrevealed room as a door and nothing
more.

### The four of level 2

  * **Pit** (`GetDialogIndex` 0 while Uninitialized or Accepted). Five Novices
    (`classValue == 1`, a human holding nothing) jump for mutation 306; with
    nobody else in the team there is no choice, all five die and
    `CheckEndGame` ends the run. With company the player may let them jump or
    stop them; "throw a couple of tokens" pays outcome 2, 30 gold, on every
    branch but the jump.
  * **Cube**: accepting reveals the extra room; winning it, or arriving in it
    already won, while Accepted plays the extra dialog, which sets Acquired and
    adds `cube-part`. Back in the quest room: 25 gold or mutation 328.
  * **Sci**: the beginning offers two lines that both accept. In the lab, a win
    while Accepted runs `Quest-two-units` (`ReplaceUnit`: `FindWeakestUnit`,
    Novices before the armed, then by level and health or item quality and
    cost, becomes a level-1 Zombie through `C_Player.DownGradeUnit`) or, with a
    team of one, `Quest-one-unit` (`CreateZombie`). Back with the Zombie alive:
    mutation 218 or 25 gold, and the Zombie leaves; dead, nothing. Unlike
    Cube's, Sci's controller has no branch for a lab won before acceptance;
    with `CheckDirection` that cannot happen by walking.
  * **Rat**: accepting adds `rat-flute`; winning the extra room adds the Rat
    (class 79, level 1) to the team and sets Acquired. Back with it: mutation
    233 or 25 gold; without it, nothing.

Nothing removes a companion at the level change: the Zombie and the Rat stay in
the team until returned or killed.

Nine of the eleven quest reward mutations are not modelled by the mutation
layer (230 and 668 are, both level-6 rewards), all four of level 2 among them,
so for now a level-2 mutation reward is a mutation that does nothing, and the
baseline takes the gold.

### Levels 6 and 10, later the same day

Six more controllers, read the same way; only SecretRoom is left, because it
needs the secret room itself (below).

  * **Reaper.** The beginning spawns a hater (a level-1 Novice) in the
    Reaper's room and `Run` sends him through a door at once. `ChooseNextRoom`
    draws uniformly among the room's neighbours, never the room the squad came
    from (`OnRoomChange` stores it as `prevRoom` on every move) and never the
    Reaper's room. Each arrival in his room makes him run again while
    `movesMade < maxMoves` (5, the first escape included) and a room
    qualifies; then he stays and offers 50 gold to be let go. Refused,
    `PrepareToFight` turns the room's fight on him (`OnEnemyTeamCreation`),
    the quest is Acquired, and the Reaper pays mutation 230.
  * **Spider.** The monster grabs a unit and throws it back (a knockback, no
    damage). Accepting hands over three leaflets, and every room the squad
    then enters that is not the quest room and has none yet gets one; the third
    sets Acquired. 50 gold or mutation 346.
  * **Bot.** The bot waits in the extra room, which accepting puts on the map.
    Met there it asks for 5 gold: the option shows only with that much in hand
    (`IsOptionEnabled("Quest.Bot.Meet.3.2")`, the one override of the base
    method), and paid it joins the team. Threatened, it runs like the hater
    (`maxMoves` 3); cornered, it fights (a level-1 `Bot`, 1,101 health), and
    beaten it changes sides (`OnBotDeath` recreates it in the player's team).
    Brought back alive: 50 gold or mutation 22.
  * **Nurgle.** While Accepted every enemy that dies adds a `plant-leaf`
    (`OnDeadUnit` on each new enemy team, no condition on the unit); five buy
    35 gold or mutation 302. `AdditionalLevels` 1 keeps the model into the next
    level, whose map places the room again from `Overrides` (`nurgle-quest-2`)
    with its own not-finished, ending and finished dialogs.
  * **Flight.** On foot, accepting reveals the extra room and its dialog plays
    on arrival. By cannon the status is left alone, the squad lands in the
    extra room and `WaitForArrival` sets each unit's health to
    `health * (100 - hpLossPercent) / 100`, 10% off. Either way the helm, then
    35 gold or mutation 237.
  * **Sword.** The sword's "extra" room is the boss room. Taken, a level-1
    `TalkingSword` (4,000 health) joins the team, and arriving in the boss
    room adds a level-1 `DeathSword` to the boss's pack. After the boss falls,
    35 gold or mutation 358, from the sword or its ghost, and Finished takes
    the sword away. Met after the boss is dead, `CheckBossRoomStatus` sets
    Declined and the dialog ends unpaid.

Three generic hooks came with them: kills reach the quest, a quest can add
units to a room's enemy team, and a quest dialog can be followed by another
(the Bot's after-fight dialog) or by an action (the cannon).

### The secret room, and the SecretRoom quest

`LevelGenerator.Generate` makes `secretRoomCount` secret rooms after the shape
and before `PositionRooms`: it puts every position beside a room back on the
open list, draws by `WeighPositions`' weight, and `MaybeMakeSecretRoom` takes
the first cell one step past the draw, in `RoomsDirections` order (Left, Up,
Right, Down: `C_DefaultMode`'s static array, read from its metadata
initialiser), whose four neighbours and four diagonals hold no room. The room
is `Secret | Portal` from birth, plus `MutationShop | Treasure` unless the
level's quest is SecretRoom, so it has no door and is reached by teleport.
`ChoosePortals` counts it among the portals and skips it as a candidate, and
with one on the level (not the quest's) `PositionRooms` asks for at least two
more portals, retrying at shrinking distances, and fails the level without
them. `FromGeneratedData` flags two of the other portals, drawn without
replacement, `activatesSecret`; `C_Rooms.MaybeActivateSecretRoom` counts the
ones the squad stands in and at `roomsToActivateSecret` (2) switches on every
secret room that is not a quest's, which puts it on the map. `CalculatePower`
gives it no Power and no gold, so `GenerateRoom` gives it its layout
(`regular-secret-room`) and no fight. The `directions` order now drives every
neighbour walk in the generator.

What the level-7 room holds is not settled. Its mutation shop shows four and
takes one with no rerolls, from a pool named `secret`, with the
`goldinsecretroom` treasure in the first slot; no shipped ruleset gives any
mutation that pool or any level a `Treasures` block, so the sim leaves it
empty (`sim/assumptions.py`).

The SecretRoom quest uses its own secret room. The quest room ("a mysterious
room") sets Initialized. A unit sacrificed there (`OnUnitRemoved`) sends the
squad to the secret room (`PlayAnimationAndTeleport`), where the Doctor gives
the quest; `FinishSecretRoomDialog` brings it back. The extra room's fight
(four FireHeads) yields the book, and a second sacrifice takes it to the
Doctor for 35 gold or mutation 668. So all eleven controllers are ported.

### What it is worth

On the heuristic, paired by seed, with the fast core (`tools/ablate.py
quests_on`, and a third arm in which the baseline is told to follow the
quests), first over 240 seeds from 30000 and then, with every quest in, over
2400 seeds from 40000:

                                          240 from 30000           2400 from 40000
    quests on, passed by, against off     -0.121 [-0.286, +0.044]  -0.072 [-0.124, -0.020]
    quests on, followed, against passed   -0.113 [-0.199, -0.026]  -0.028 [-0.049, -0.007]

The first is the map and the economy; on 240 seeds it did not clear zero, on
2400 it does, at about half the size. Its sign has
a plain source in `CalculatePower`: a quest room takes a plain room out of the
weight total while the level's Power stays `(num - 1) * PowerPerRoom`, so every
remaining fight on a quest level is a little bigger. Deaths on level 2 went
from 66 to 81 of 240. The second is the baseline walking to the lab and back
for 25 or 30 gold and a mutation the sim does not model, and it loses, so the
baseline's default is to answer a quest dialog when it walks into one and to go
no further (`heuristic_action(quests="pass")`). Whether finishing a quest pays
is left to the agent; once the four level-2 mutations are modelled it is worth
measuring again.

With the six controllers of levels 6 and 10 in, the same measurement reads the
same, -0.121 [-0.286, +0.044], and it has to: with quests on, none of the 240
heuristic runs reaches level 6. Those quests are held to the checks in
`tools/validate_sim.py`, not to this number.

**240 seeds is too few at this size.** With the secret room and the
generator's direction order in, seeds 30000 to 30239 read -0.358
[-0.515, -0.202], a jump that sent this looking for a bug. There was none: the
2400 seeds from 40000 read -0.072 [-0.124, -0.020], their ten 240-seed windows
spread from 0.000 to -0.154, and the old direction order on the same 2400
reads -0.056 [-0.109, -0.003], so the order changes nothing measurable and the
30000 window simply sits low on this effect (every quest measurement taken on
it has). Playing the two arms alternately rather than one after the other
gives the same levels, so no state leaks between episodes.
`tools/ablate.py --jobs 8` runs the 2400 in about a minute.

## The generator's last two steps, read (2026-10-30)

`LevelGenerator.Generate` grows the map once, until it holds `num` rooms, then
calls `Adjust`, `CloseLoops`, `CreateRooms` and `InitRooms` once each, makes the
secret rooms, and runs `PositionRooms`. The port had repeated grow, close and
cut until the count came out right, on a reading of the two steps that was
wrong in both directions.

  * **`Adjust`** never shrinks the map. While there are more dead ends than
    `maxDeadEnds`, which really is 0, it marks the farthest one `Never`
    (`GetDeadends` sorts by `RoomNode.distance`, largest first), drops every
    grid position left touching no room, and puts a replacement room on an
    open position drawn uniformly (`RND.Element`, where growth draws by
    weight), retrying through `MaybeMakeRoom` until one is accepted. When none
    is, it undoes the last cut and stops. That last clause is how a 7-room
    level, which cannot be all loops, comes through a target of zero.
  * **`CloseLoops`** never adds a room either. For each grid position it looks
    at the ring of eight cells around the cell diagonally below and right of
    it; when that centre is empty and exactly seven of the eight are rooms, the
    farthest dead end becomes `No` and the eighth cell becomes a room, written
    directly with no shape check. It repeats while a pass moves something, ten
    passes at most.
  * **`GetDeadends`**, called by both, also turns every `No` position back to
    `Maybe` and puts it on the open list, so a refusal by `MaybeMakeRoom` holds
    only until the next call.
  * **`CheckNeighborCount` has no caller**, direct or through a delegate (there
    is no `Method$` entry for it), and `MaybeMakeRoom` checks only the two
    2x2 rations. The port had applied a ceiling of three room-neighbours.
    Without it most maps have a crossroads room (44 of 60 level-1 maps, 59 of
    60 at level 12), which fits the Pit quest's room allowing doors on all
    four sides.

The count is now `num` on every map. Dead ends per level-1 map went from 2.25
to 2.17, and about 2% of level-1 maps are now compact enough that
`ChoosePortals` lands fewer than two portals and the step is undone. The
heuristic reaches 3.237 on the new maps against 3.183 on the old, over the same
240 seeds but unpaired (the maps differ), so nothing beyond noise.

## The anti-repeat weighting, read (2026-10-30)

`DynamicWeightedList<T>` is the only weighted list in the game with a memory,
and it has two users: `M_ItemData.weightedTemplatesByQuality`, one list per
item quality, and `LevelData`'s static `questLists`, one per quest shortlist.

  * **Its weights.** `WeightedList.PopulateEntity` gives each entry
    `GetWeight(element)`, or 1 when no weight function is passed, and
    `ItemData.Load` passes none, so a quality's items start equal.
    `DynamicWeightedList.GetElement(index)` (the virtual override) adds one to
    the entry's `pickCount` and calls `AdjustWeights`, which rewrites every
    weight as `1 / powf(factor, pickCount - minPickCount)` and rebuilds the
    cumulative sums. `factor` is the constructor's 2. The weight function's
    values are gone after the first pick, which matters only for a list built
    with one; neither user is.
  * **The draw.** `GetRandomIndex` takes `rnd.NextDouble() * totalSum` and
    binary-searches the cumulative sums. `C_ItemShop.Roll` draws the quality
    from `weightedQualities`, a plain `WeightedList<int>` (its weights stay the
    shop level's probabilities), then the index from the quality's list, then
    calls the list's own `GetElement(index)`, so every item the shop shows is
    a pick, bought or not. Both draws use the current room's `rnd`.
  * **Its lifetime.** `ItemData.Load` builds new lists each time
    `RootLoader.LoadData` runs, and `Loader._NewGame` calls that, so the item
    history is the run's. The quest lists are static and outlive the run.

So the shop cycles through a quality: an item shown k more times than the
least-shown one in its quality is drawn at `2^-k` of that one's weight. The sim
keeps `RunState.item_picks` and draws with those weights (`item_weights`).
Against a uniform draw inside the quality, on the heuristic over 2400 seeds
from 40000, it is worth -0.005 [-0.035, +0.025]: fidelity with nothing
measurable behind it, as expected of a rule that only reorders which of ten
equally priced items of a quality turns up.

## The model defaults, read (2026-10-30)

A skill or mutation row fills a model, and a field the row leaves out keeps
the value its property was built with. Four of `sim/assumptions.py`'s entries
were guesses at such values, argued from what a shipped row would do under
each reading, because the dump prints `[DefaultValueAttribute]` without its
argument. The argument is in code: each attribute line in `dump.cs` carries
the RVA of the generator that builds it, and the generator passes the value
to `DefaultValueAttribute..ctor` as an immediate (a `movss` constant, a `dl`
for a bool, a boxed enum built from `mov dword [rsp+0x30], n`). The models'
static constructors build the properties with the same constants
(`M_VampirismSkill..cctor`: `new ReactiveProperty<DamageType>(1)`), and
`Model.CreateSettings` sets `DefaultValueHandling.Ignore`, so the JSON never
populates anything and the constructor's value is the one a row gets.

All four guesses stand: evasion's `healthThreshold` is 100, a damage
reaction's `chance` 100, Craggy's `debuff` Stun (1), vampirism's `percentage`
true. They are facts now and live in `sim/model_defaults.py`.

The read found what the guesses had missed: `damageType`. It gates a passive
the same way in every handler read (`C_VampirismSkill.OnDamageCreated`,
`C_BuffAttackSkill.OnDamageCreated`, `C_DamageReactionSkill.OnDamageInternal`):
the passive fires only when `(damage.type & damageType) == damageType` and the
damage is not `Secondary`. A model without the attribute starts at `Empty`,
which passes everything, and that is what the port gave every row that left
the field out. The defaults are not empty:

    Physical   Vampirism, BuffAttack, PassiveStun, PassiveBurn, PassiveKnockback,
               and the damage reactions (Craggy, Untouchable, LoveOfPain)
    Magical    AggressiveDodge, ReinforcedDamage, PassiveBlock, Blurp,
               M_DamageOverTimeStatus

Shipped rows that leave it out and are live in the sim: every Vampirism row
(two skills, four mutations), six BuffAttack rows (one skill, five
mutations), the Untouchable mutation, and the one Blurp skill. So vampirism
now heals off physical hits only (a mage with a vampirism mutation heals
nothing), and never off `Secondary` damage, which the port had not gated
either; BuffAttack and Untouchable fire on physical damage only; Blurp hits as
magical damage, through resistance rather than armour. `with_model_defaults`
writes the default into a row's parameters when it is parsed, so the oracle
and the core read the same thing.

It changes no heuristic run. Over 2400 seeds from 40000, with the defaults and
with an empty table, every seed ends on the same level, although 79 of 300
runs hold a BuffAttack mutation, 18 Untouchable and 13 Vampirism: the squads
the heuristic builds hit physically, the Vampirism mutation does not attach
to Mage units at all, and the reactions are rarely hit by magic on the levels
these runs reach. `tools/diff_core.py` prints the same table before and
after. The gates matter to a policy that fields mages or meets magic users,
which is where an agent would find the difference.

## HoboFury and HungerFury, implemented (2026-10-30)

Two of the 44 mutation names the sim did nothing with, offered once a level
each, and both a stat bonus that follows the run rather than the fight.

  * **HoboFury** (239: Damage +30, flat, `goldAmount` 10).
    `C_HoboFuryMutation.OnGold` floors the team's gold (`roundss` mode 9) and,
    whenever `goldAmount >= floor(gold)` flips, adds or removes a "HoboFury"
    `StatBonus` status on every unit that is not `Dead` or `DeSpawning`
    (traits `0x401`). So the squad hits 30 harder while it holds under 11
    gold.
  * **HungerFury** (227: AttackSpeed, `lowValue` 40, `highValue` 60,
    percentage). The mutation hands its units `C_HungerFurySkill`, whose
    `Food_HungerLevelChanged` sets the status to nothing at hunger level 0,
    `lowValue` at 1 and `highValue` at 2 and up.

`apply_to_specs` takes the run's gold and hunger level and applies both when
the squad's specs are built for a fight, and the spec cache keys on whether
HoboFury is on. Gold and hunger change between fights here, never inside one,
so reading them once per fight loses nothing the sim could show.

On the heuristic over 2400 seeds from 40000, implemented against
unimplemented: -0.006 [-0.012, +0.001], with 293 runs ending holding one of
them. The heuristic takes a shelf's implemented mutation that covers most of
the squad, so these displace other picks about as often as they help.

**Intelligence** (289: +50% for every class; 270: +100% for a random one),
filed under "mana economy" until now, composes `M_Unit._experience` (static
+0x138): `C_IntelligenceMutation.Modify(comingExp, currentExp)` turns a rise
of `g` into `g * (1 + value / 100)` (`percentage`, true by default) or
`g + value`, never below zero, for units of the mutation's class. Bought
experience goes through the same property, so it grows too.
`RunState.experience_gain` applies it per human. The random class is the one
the shelf description draws off the mutation's id, since the sim keeps no
offered class (`mutation_pool_by_id_all_unlocked`). Implemented against not:
-0.003 [-0.007, +0.000] over 2400 seeds from 40000, 102 runs ending with it.

**UnderFeed** ("Living on Scraps", 269: 20% less food, 30% slower in a fight;
the job-offer variant 286: 10% more food). `C_UnderFeedMutation` composes
`M_Food._needed` (static +0x80), the food a move eats, with `Modify(int)`:
`needed * (1 - value / 100)` (or `needed - value` without `percentage`),
through `Math.Round`, which rounds to even, then at least 1, and when that
leaves a number above 1 unchanged it steps once the way `value` points. So
20% less is 1, 1, 2, 3, 4, 8 for 1, 2, 3, 4, 5, 10 humans, and 10% more is
3 for 2. Every unit also gets an "UnderFeeding" `StatBonus` of
`-slowValue` percent on Speed when `slowValue` is set, which is the "slower in
a fight" half of the description. `RunState.feed_cost` runs the compositor and
`apply_to_specs` the slow. Implemented against not: -0.003 [-0.009, +0.003]
over 2400 seeds from 40000, 283 runs ending with it.

## A mutation is offered for one class (2026-10-30)

`Class` is not a flags enum, and `M_Mutation` carries one `_classValue`. What
the rows' `Class` strings mean is `C_Mutations.ExtractClasses`: "all" adds
`Class.Empty`, which every unit matches; "random" adds every class in
`Const.UpgradedClassValues` (Tank to Scientist, ten, built in `Const..cctor`);
a comma list adds its classes; a name adds itself. `OnLevelChange` keeps that
list per mutation the level offers (filtered by the save's unlocks), and
`TryGetTreasureParameters` draws an (id, class) pair from what is not
reserved, through `WeightedList.GetElementUsingHistory` with factor 2 against
`M_Mutations.pickCountByIdAndClass`, and writes the class into the offer.
`C_MutationShop.CreateMutations` excludes the shelf's own pairs, so one
mutation can sit on a shelf twice for two classes. Held and shown pairs are
reserved, the mutation itself is not.

So a row listing seven classes is not a buff to seven classes: it is seven
offers, each for one of them, and seven times as likely to come up as a row
for every unit. A "random" row is ten such offers. The port had drawn whole
rows uniformly by id and applied a listed row to every class in it, and
re-drew a "random" row's class at every fight.

`RunState.mutation_pool` now lists pairs, `draw_mutation` draws one with the
history weights and counts it, shelves and shrines both draw that way, and an
offer is its row with its one class, so everything downstream (the specs, the
agents, the shelf description) reads a single class as it already could. A
dialog's `GiveMutation` takes the same draw over the mutation's own pairs.

At level 5 the 98 mutations on offer are 316 pairs, and a shelf comes out 96%
single-class. On the heuristic over 2400 seeds from 40000, against the id-level
draw: -0.018 [-0.065, +0.028], mutations held 2.61 against 2.66 a run.

**ChanceIncrease** (215: +15%, 284: +5%, every class).
`C_ChanceIncreaseMutation` decorates the `chance` of every held simple
mutation (and of combined mutations' descendants) and of every one inserted
later, and hands its units `C_ChanceIncreaseSkill`, which decorates the
`chance` of every action and passive skill (`IProbable`) the unit has or gains.
`Modify` is `chance * (1 + value / 100)` with `percentage`, `chance + value`
without, held to 0..100. `boost_agent_chances` runs it over everything a
squad unit carries once the fight's agents are built, so both engines read
the raised numbers: crit, evasions, knockbacks, explosions, resurrection and
the hooks' rolls. A chance left at its default 100 stays 100. Whether a
mutation's own skill takes the bonus twice is open
(`chance_increase_applies_once`). Implemented against not: -0.000
[-0.004, +0.003] over 2400 seeds from 40000, 190 runs ending with one.

**Underdog** (259: +10 armour for each enemy beyond the squad's count).
`C_UnderdogMutation.OnFightBegin` takes the enemy team's unit count less the
squad's and, when that `diff` is positive, gives every unit an "Underdog"
`StatBonus` of `amount * diff * coefficient` (the model's `coefficient`
defaults to 1), flat. `underdog` does the same once the fight's agents are
built, on their specs, which both engines read. No heuristic run over the
2400 seeds holds it (it is offered from level 5), so the measurement against
not, +0.000, says nothing about its worth; `tools/validate_sim.py` holds it to
the arithmetic.

**Revenge** (316: radius 100, amount 80, a "random" class). The registry had
it as "stat not in the data". `C_RevengeSkill.OnDeath` collects the dead
unit's living allies within `radius` and gives each a "Revenge"
`StatBonusStatus` set up with `amount`, duration -1 (the fight's length); the
description names the stat ("increase the damage of allies") and says the
bonus does not stack, which an ally that already holds one keeps to. Both
engines now carry it as an on-death passive (`P_REVENGE` in the core), with a
per-unit flag for the no-stacking. `tools/diff_core.py` has a Revenge row and
agrees as the other on-death rows do (16/16 at 1v1 and 2v2, 12/16 at 4v6
against BuffOnDeath's 12/16). On the heuristic, against not: -0.001
[-0.006, +0.004] over 2400 seeds from 40000, 241 runs ending with it.

**Sustain** (242: slowMult 6.5, Warrior, Tank, Dodger and Monk; "can't be
knocked down"). The registry had it as "conditional healing", which it is not.
`C_SustainSkill.OnBeforeKnockback` leaves a `Dodge` knockback (`type & 2`) and
one with `disableGrid` set alone; otherwise it multiplies a negative
acceleration `a` by `slowMult`, divides a positive one, and when `a` is about
zero divides `speed` and `originalSpeed` instead. Every shipped knockback
decelerates (EventualKnockback 236 and 338 both carry -300), so in both engines
a knockback addon's push on a unit holding it lasts `1 / slowMult` as long
(`P_SUSTAIN` in the core), and an evasion's jump back keeps its length.
`tools/validate_sim.py` checks the lengths, that the core reproduces it
exactly at 1v1, and that it changes the fight (10 of 10). No `diff_core.py`
row, since that tool gives mutations to the squad only; the 1v1 check puts
Sustain on the side being pushed instead. On the heuristic, against not:
-0.000 [-0.003, +0.002] over 2400 seeds from 40000, 113 runs ending with it.


## Batch 2 begins: the four level-2 quest rewards, read (2026-11-06)

All four are `C_CSBaseMutation` subclasses: each changes a class-skill group
(`M_CSGroup`) of its class, not a unit.

**CSTauntTime** (328: value 1, percentage false; the Cube quest). Implemented.
`C_CSTauntTimeMutation.Handle(M_TankCSGroup)` remembers the group and, once its
level is not negative (three Tanks in Default), sets `duration` to
`duration + value`, or `duration + value * duration * 0.01` with `percentage`
(the 0.01 is the float at 0x1828f5fe8). The sim's Tank class skill is its timed
armour and speed buff, so it lasts 4 s on level 1 where it lasted 3. Both
engines read the action's own `duration`, so the core needed nothing; each Tank
gets a copy of the params, which the squad's Tanks otherwise share.
`tools/validate_sim.py` checks 3 to 4 s, 4.5 s at +50%, the shared params left
alone, and that it changes the fight (5 of 5). The heuristic never holds it,
since it passes quests, so it measures nothing on the baseline.

**CastSpeed** (218: groupCast, percentage, value 300; the Sci quest). In both
engines since 2026-12-22. `SetupCsGroup` adds `Modify` as a composite on
`M_BaseCSGroup.castSpeed`: `max(0, speed * (1 + value / 100))`, or
`max(0, speed + value)` without `percentage`, so 300% makes it four times the
default 1. The live data has 500, so six times. Exactly two places read
`castSpeed`: `C_ScientistCSGroup.ResumeSummoning` and the
`C_SummonCSGroup.Summon` coroutine. Both play the summoned unit's `spawn` clip
at that speed, so the mutation makes the Scientist's tower appear sooner and
does nothing else. See "A summoned unit takes time to appear" below.

**CSRange** (233: range 80, or 100 in the live data; the Rat quest, Medic,
"RemoteHeal"). In both engines since 2026-12-22. `C_CSRangeMutation.
SetupCsGroup` stores the group's old range and **sets** it to `range`, so it
does not add. `C_HealCSkill.Init` gives the Medic's group a range of 24 when it
is 0 (the float at 0x1828f67cc). See "The Medic walks to whom it heals" below.

**The heal's target, implemented on the way.** Since 2026-12-22 this rule only
says who gets what is left over of a heal; the heal itself goes to the nearest
hurt ally ("The Medic walks to whom it heals"). `C_HealCSkill.
GetMostDamagedTarget` starts from float.MaxValue and keeps the unit with
strictly lower `health` among the `targets` that `CanBeTargeted` (vtable slot
72) accepts: no `CantBeAffected` trait (Dead, Hidden, DeSpawning, Unrendered,
0x2409), health above 0, and health below `totalMaxHealth` unless the skill can
overheal. That is the lowest health, first of equals, where both engines took
the most health missing; a unit at 60 of 100 is now healed before one at 500
of 1000. Ported to `effect_heal` and to the core's `SCOPE_TEAM` heal (the unit
skills' radius heals keep their rule, which has not been read). Checked in
`tools/validate_sim.py`; `tools/diff_core.py` is unchanged at 145/156 outright,
5 draw-edge, 6 opposite, 13.82% tick and 10.92% damage error. On the
heuristic: -0.002 [-0.008, +0.004] over 2400 seeds from 40000, 34 runs
different.

**ClassSkill** (306: `Novicator` in the `AbsorbingSummon` group; the Pit).
`ClassSkills.json` has Novicator at level 1 for one Novice: manacost 0,
cooldown 100, summons a level-1 `MegaNovice`. Read and implemented on
2026-11-22: see "Novicator, read and implemented" below.

## `C_Fight`'s escalation, implemented (2026-11-06)

The game has no fight timeout. `C_Fight._Fight` runs `SimulationStep` and then
compares the fight's time with three numbers it sets from the room's type:
`_MIDDLE_FIGHT_TIME` 120 s, `_LONG_FIGHT_TIME` 180 s and
`_LONG_TIME_WITHOUT_DAMAGE` 8 s, or 1200, 1320 and 12 in the final boss room.

* **From 120 s**, `TeamExtensions.SubscribeUnits` runs `EnhanceUnit` on every
  unit of both sides and on every unit that joins later. It applies
  "BattleFury", an `M_DamageBonusOverTimeStatus` with tickTimer 2, percentage
  and value 10 that never ends. `C_DamageBonusOverTimeStatus.Tick` sets
  `damageMult` to `damageMult * (1 + value / 100)`, so 1.1 at 122 s, 1.21 at
  124 s and 1.1^30 (17.4) at 180 s. `damageMult` is read by
  `C_DefaultAttack.CreateDamage` (`(damage + bonusDamage) * damageMult`, then
  `critMult`) and by Devour, Punisher and Toss, so class skills such as the
  Mage's are not multiplied.
* **From 180 s**, `ExhaustUnit` applies an `M_DyingDotStatus` with tickTimer 3,
  percentage and damage 10: each tick deals `totalMaxHealth * 10 / 100` as the
  status's default damageType, 2 (Magical, the `[DefaultValue]` generator of
  `M_DamageOverTimeStatus.damageType`), with no source.
* A status's first tick comes one tickTimer after it is applied:
  `ApplyStatus` sets timeRemaining to tickTimer, and `OnTimer` ticks and adds
  tickTimer whenever it runs out.
* **8 s without damage** (`time - M_Damage.lastDamageTime`): the first time,
  the game logs an error ("C_Fight::_Fight" with the location and the
  mutations) and moves the clock back by half, 4 s; the next time, it calls
  `C_Team.CheckDeath(force: true)` on both sides. `CheckDeath` counts each
  side's units by trait (Corpse, Dead or DeSpawning, Temporary, Unrendered),
  and `force` acts only when every unit of the side is Unrendered (bit 13):
  it sets their health to 0 and adds Hidden. The sim has no Unrendered
  state, so a stalemate runs on into DyingDot in the game as it does here,
  and the rule needs nothing.

In the sim, `Battle.escalate` runs at the end of each step and the statuses
tick in `Battle.step` beside the other timed effects, on tick counts
(`escalation_ticks`: 5975, 8975, every 100 and every 150 at 50 Hz, since the
fight's clock is half a second ahead of the units), so both engines fire on the
same tick. `max_fight_seconds` went from 120 to 600 and
is a guard now; the run passes `final_boss` for a boss room on the last level.
DyingDot's damage is Direct, so it skips the resistance, dodges, evasions and the spirit
link (`dying_dot_skips_avoidance`). Checked in `tools/validate_sim.py`: the
schedule, the multiplier and the first DyingDot to the tick, and a 1v1 where
neither side can deal damage, which ends at 209.5 s on DyingDot alone, in both
engines, on the same tick.

What it is worth: fights that drew at 120 s now end. In `tools/diff_core.py`
the five Samurai fights that sat on the draw edge are decided and agree
(145/156 to 150/156 outright, 0 draw-edge, 6 opposite, unchanged; every other
row as before). On the heuristic, +0.003 [+0.000, +0.005] over 2400 seeds from
40000, 8 runs different: its fights rarely last two minutes.

## The audit of the implemented mutations, first pass (2026-11-06)

`tools/audit_mutations.py` runs each of the 95 implemented rows (PASSIVE or
ACTIVE) of the Default ruleset down a fight's whole path with its parameters in
a dict that records every key looked up, and prints the parameters nothing
read. The first run flagged 82 rows; most were lookups of other spellings. What
it found:

* **The eight active mutations did nothing.** Stun (208), ManaBurn (220),
  Animate (230), Venom (257), Juggernaut (304), ShiftingEffect (307),
  StatBonusCast (323) and Panic (5) counted as implemented
  (`out["implemented"]` takes ACTIVE), but `apply_to_specs` and
  `apply_to_agents` both skipped anything not PASSIVE, so no unit ever got the
  skill. `apply_to_agents` now gives each covered unit the skill as an action
  with the row's own numbers, through `unit_skills.active_action`, the same
  path a unit's Skills.json entry takes (the rows spell the mana cost
  `manaCost`). Stun, ManaBurn, Venom, StatBonusCast and ShiftingEffect are
  cast and agree with the core exactly at 1v1 (`tools/validate_sim.py`).
  Juggernaut is `M_ContinuousAttackSkill`, repeated attacks with no damage of
  its own, which the generic direct effect cannot express, so it is left out
  instead of cast as a no-op that spends mana. (Corrected on 2026-12-25: it has its
  unit's damage, and it is in the sim now, see "Juggernaut".) Animate's summon level is
  spelled `summonLevel`, now read in both engines.
* **CooldownReduction (214) cut the default attack too.** The row's
  `skillType` is `Skill`, which in the `SkillType` flags is ClassSkill |
  ActiveSkill | PassiveSkill (14) and leaves out Attack (1);
  `C_CooldownReductionSkill.Modify` is max(0, cooldown * (1 - value/100)), or
  cooldown - value without `percentage`. The handler applied it to every
  action, which gave every unit 11% more attack speed.
* **A mutation's `kind` was ignored.** `C_Mutation.IsApplicable` requires
  `(mutation.kind & unit.kind) == mutation.kind` on top of the class (`Kinds`:
  Melee 1, Range 2, Summon 4, Human 8, TeamMember 64). StatBonus 294 (+10%
  damage) is Melee-only and reached ranged units; 283 and 298 (+20% speed) are
  TeamMember, every unit the squad fields. `kind_applies`.

Read and needing nothing: `VisibleSkill` (UI); StatBonus `mechanic`
(`M_StatBonusMutation.get_mechanic` has no caller, and the status copy's is
read only by `Qualify`, for purges); Venom's `duration` and `tickDelay`
(`DotStatusExtensions.Setup` splits `damage` over round(duration / tickDelay)
ticks, so 350 is the total, which the sim deals at once); ManaBurn's
`percentage` false (the amount is flat, as read); ClassDiversity 365 counts
Novices, which no item makes.

Still open, each a mechanic the sim does not have: EventualKnockback's `knockbackType` `Fly` (338; the sim
pushes), Animate's corpse rules (`animateRadius`, `pushAway`).
StatusEvasion's `clearNegative` (324) was read on 2026-11-23: see
"StatusEvasion and the summon bonus, read"; so was `stackBehaviour`: see "The
stack rule, read".

On the heuristic, paired over 2400 seeds from 40000: the actives -0.003
[-0.007, +0.002], CooldownReduction -0.001 [-0.002, +0.001], `kind` +0.000
(no run differs). It holds few of these. `tools/diff_core.py` unchanged.

## The unit skills, audited the same way (2026-11-06)

`tools/audit_skills.py` does for the Skills.json rows that units carry what
`tools/audit_mutations.py` does for the mutations: each carrier fights a small
squad in the oracle with every skill's parameters recording their reads (rows
with identical parameters, such as 45 and 124, share the reads). 37 rows are
left to look at, most of them UI or animation fields (`visible`,
`showOnEvent`, `animationName`, `InteractionPoint`). Two were ported:

* **TankWithBlock's Block** (DeathKnight, in 6 packs). `C_TankWithBlockSkill.
  Interact` runs the Tank buff and then gives the caster a "Block" status with
  `blockLeft` = `blockAmount` (15) charges against `blockDamageType`
  (Physical), with no time limit (`GetInfiniteProgress`). `C_BlockStatus.
  OnDamage` takes a damage that is not cancelled, is above 0, and whose every
  type bit is in the block's type (`(type & block) == type`, so splash, which
  is Physical | Secondary, and magic go through), uses a charge, and sets the
  damage's type to Empty; at 0 charges the status removes itself. Both
  engines now void such hits (`Battle.hit`, after the dodges and evasions;
  the core gets the charges and mask in the action row's unused `count` and
  `status`). A recast sets the charges again; how the game stacks a second
  Block status is not read. No heuristic run meets a DeathKnight (0 of 2400
  differ).
* **AoeBurn** (AoeRanger, WheelMan) is a passive, where the sim cast it as an
  active instead of attacking. `C_AoeBurnSkill.Init` subscribes
  `OnDamageCreated`, which adds an addon to every damage the unit creates; on
  impact the addon spawns a flame burst whose `BurnAround` checks the mana
  (`mana - [0x8c] >= manaCost`; the subtracted field is the reserved mana, the
  cost of a cast still in its first animation), gives every enemy within `Radius` of the hit an
  `M_BurningStatus` (tickTimer `Duration / Ticks`, damage per tick
  `Damage / Ticks`, so `Damage` in all, Magical by the status default), then
  spends `ManaCost` once. Both engines now burst on each of the unit's own
  Physical, non-Secondary hits (`P_AOE_BURN` in the core) and deal the total
  at once, as Venom's is dealt (over its duration since 2026-12-11, below). `tools/diff_core.py`: AoeRanger still 12/12,
  its tick error 18.21% to 5.93% and damage error 14.01% to 10.65%; the
  headline 13.98% to 13.04% and 10.71% to 10.45%. On the heuristic: **-0.040
  [-0.053, -0.026]** over 2400 seeds from 40000, 187 runs different: an
  AoeRanger now attacks and burns.

* **SciCast** (the SciTower's skill) was a self buff with no stat, a cast that
  did nothing. `C_SciCastSkill.ReadyToAct` draws the cast type from the
  global generator, Buff (0) when the draw is under 0.5 and Debuff (1)
  otherwise, and a stat with `RND.Element` from the array `..cctor` builds,
  {Armor, Damage, AttackSpeed} in that order; `ConstructStatus` makes a
  "SciCast" `M_StatBonusStatus` of the row's `<Stat>Buff`, or minus its
  `<Stat>Debuff`, with `percentage` set true for every stat; and
  `AddStatusesToUnits` puts it on every unit of the caster's side (Buff) or
  the enemy side (Debuff) for `Duration`. Row 10: Damage 10%, Armor 20%,
  AttackSpeed 10% either way, 10 s, every 25 s for 10 mana. Both engines now
  do this (`make_sci_cast`, `K_SCI_CAST` = 12 in the core, the six values in
  the action row's damage, amount, armor_pct, armor_flat, as_pct and
  speed_flat), drawing from the fight's generator at the cast: the game draws
  each time the skill is checked, which changes nothing about the odds.
  Three Scientists against one Mancrack agree in both engines to the damage
  (8 of 8, towers included); against six they drift apart the way every
  4v6 fight in `tools/diff_core.py` does (7 of 8 winners with the old no-op,
  6 of 8 now), so the port is checked on the effect itself and on the
  packed row. No heuristic run fields a tower (0 of 2400 differ). Three
  Scientists share one tower since 2026-12-22 ("Three casters share one summon").

Read and left open: ClusterBombing (done 2026-12-11, below); LeechSummon's DoT (done 2026-12-22, below); HealChannel's channel;
Panic's `speedBonus` and radii (done 2026-12-22, below); Swoop's `speedMult` (done 2026-12-22, below);
SkeletonHandToss's targets (done 2026-12-22, below). Each is a mechanic of its own, for Batch 2's skill
coverage item.

## Novicator, read and implemented (2026-11-22)

Mutation 306 (the Pit's reward) is `ClassSkill` with `classSkillName`
Novicator and `csGroupName` AbsorbingSummon, for the Novice class (a human
holding nothing). `C_AbsorbingSummonCSGroup`, read method by method:

* `Init` builds `AbsorbingCircleStrategy<AbsorbingSubgroup>(unitCount: 1)`:
  one Novice opens the pool (the `Effects/Prefabs/MegaNovicePool` effect) and
  the others come to it. `InProgress` takes any Novice of the side with health
  above 0, none of the traits `0x83459` (Dead, Hidden, Disabled, Spawning,
  DeSpawning, Stunned, Unrendered, TurnedOff) or `0x84c300` (Fearful,
  Catatonic, Taunted, Silent, Resurrecting, Hexed), mana less reserved mana at
  least the group's cost, and `IsReadyToCast`; there is no range term. It walks
  in, and `OnUnitAbsorbed` adds it to `absorbedUnits`, sets Unrendered and
  plays its corpse clip.
* `OnSummoned` throws the MegaNovice's table numbers away (Health 50, Damage
  30, Armor 0, Mana 50): health becomes `healthBonus * healthMult`, maximum
  health 0, mana `manaBonus * manaMult`, maximum mana 0, damage
  `bonusDamage * damageMult`, armour `bonusArmor * armorMult`. Then for each
  absorbed unit: maximum health += its `totalMaxHealth`, health += its health
  times the MegaNovice's `healthMult`, maximum mana += `totalMaxMana`, mana +=
  mana times `manaMult`, damage += damage, armour += armor. Experience is 0
  out of +infinity (the float at `0x1828f6990`). Attack speed 0.5, Range 1,
  Speed 80, Size 2 and skill 142 (StatusEvasion) stay its own.
* `OnSummonDying` sets every absorbed unit's health to 0 (the static `_health`
  property, `M_Unit` +0x68) and plays `death` on it: the Novices die with it.
* `EnemyTeamDying` (the other side dying while this one is not) runs
  `BreakApart`, then `Unsummon`: `afterFightHealth = max(1, (health /
  healthMult - healthBonus) / count)` (the 1.0 at `0x1828f61a4`).
  `OnSummonDeclined` clears Unrendered, Invulnerable and Unpushable
  (`& 0xffefd7ff`) and sets each unit's health to `min(afterFightHealth,
  totalMaxHealth)`. A won fight hands every Novice an even share of what the
  MegaNovice had left.

Both engines (`Battle.absorb`, `Battle.break_apart`; `Sim::absorb`,
`Sim::break_apart`, kind `K_ABSORB` = 13): every Novice starts the cast on the
first tick, and the first whose cast lands takes the side's Novices that are
alive and not stunned, silenced or panicked, mid-cast or not. The merge is
instant: no walk to the pool and no spawn clip, as with every summon here. An
absorbed unit is out of the fight (`alive` is false in the oracle; the core
stashes its health, so every `hp > 0` test passes it over). The MegaNovice is
built at its Meta Size, 2; other summons stay at Size 1 (`_Templates.get`'s
`meta_size`). A fight that ends any other way with a MegaNovice standing
splits it the same way, and a MegaNovice's death kills its Novices in the same
death pass. `apply_class_skills` takes the held mutations and adds the
granted skill as one more action (`granted_class_skills`,
`build_granted_action`; see the SummonSimple section for why it is added, not
swapped). On a split or a death the Novices come out on a ring of the
MegaNovice's radius around it (`Battle._around`, `Sim::around`): the game puts
each view at a random offset around the summon with Unity's own generator,
which no fight number depends on.

306 is one of nine `ClassSkill` rows. The other eight stay unimplemented, and
`handler_for_row` keeps them out of coverage, the audit and the policy's
`implemented` bit (marking the name implemented counted all nine and put 7
false rows into `tools/audit_mutations.py`): 300 SciTowerManaAura (a quest
reward), and the shop's 320 SummonDalek and 357 ShooterBombing (Shooter), 360
Samurai (Warrior), 361 DeathKnight (Tank), 362 BladeMailer (Dodger), 363
CatBot (Monk) and 364 Fish (Thrower), all `SummonSimple` but 357
(`MassiveAttack`). `MutationsByLevel` offers 363 and 364 from level 1, 320,
357 and 360 from level 5, and 361 and 362 from level 9, so 363 and 364 are the
next ClassSkill work: every run can be offered them. (2026-12-25: all are in
now but 300. See "A group that casts where it stands" and "The Shooters'
bombing".)

Five level-1 Novices (70 health, 20 damage, 1 armour each) make a MegaNovice
of 350, 100 and 5. Over 40 seeds, against 5 enemy Novices: 18 wins without
306, 40 with it; against 7: 0 and 39; against 3 Mancrack: 0 and 18; against 2
CatBot: 0 and 40. On the heuristic nothing measurable moves: its default
passes the Pit, and with `quests="follow"` the change is within noise too
(below). How often a run reaches the Pit with bare Novices to give was not
counted. Checked in `tools/validate_sim.py` (seven checks) and
`tools/diff_core.py` ("Novicator (306)": 16/16 winners in three setups, 13/16
on the close 5 against 3 Mancrack).

### Short reaches landed nothing

Before the MegaNovice could do anything, its reach had to be fixed. The sim
calls any unit with Range above 0 ranged and tests `range^2 > distance^2`
centre to centre, and 12 unit classes have `Range x 6` exactly equal to their
own radius: MegaNovice, Samurai, Samurai2, SamuraiSummon, DeathSword,
MagicResistant, Streamer, Orb, ElectroScorpion (Range 1, Size 2) and Slower,
Despot2, Despot2Hard (Range 1.5, Size 3). Against a Size 1 target the two
bodies cannot come closer than radius + 3, so none of them ever landed a
default attack, octopus-claws included (the case `tools/validate_sim.py` had
pinned since the radius change). All of them carry `DefaultAttack ''` in
`Meta.Classes`, the melee swing Novice, Mancrack and Zombie have, where the
ranged classes name an attack (`Ranged`, `Burn`, `MultiShot`, ...). `DefaultAttack` cannot
decide melee on its own: 40 classes with Range above 0 have it empty,
including the Range 9 casters and the Dodger weapons (reach 9, which works).

(Replaced on 2026-12-11 by the game's own test, "Scale" at the end.) So
`Battle.effective_range` and the core's gate now give a ranged unit
`max(range, attacker radius + target radius + melee_margin)`: a short reach
reaches at contact. A reach at or past contact plus the margin is unchanged;
anything shorter now reaches that far (a Dodger weapon, reach 9, against a
Size 2 target, separation 9, could not hit it before). The reach
check in `tools/validate_sim.py` now covers every item and every unit class
against a same-size target and finds none unreachable. `tools/diff_core.py`:
150/156 outright, 0 draw-edge, 6 opposite as before; mean tick error 13.04%
to 12.51%, damage error 10.45% to 10.70%; the Samurai and Slower rows agree
12/12.

On the heuristic, both changes together against `8e1baa7`, paired over 2400
seeds from 40000: default **-0.010 [-0.031, +0.012]** (3.308 to 3.298, 422 runs
different), `quests="follow"` -0.013 [-0.035, +0.009] (3.269 to 3.257). (First
recorded as 3.297 and 3.255 from a run made while every ClassSkill row still
counted as implemented, which let the heuristic buy the unimplemented ones;
re-measured on `47a2c7b`.) The heuristic's runs end by level 6, so the Despot2
forms, which now hit, are never reached.

## SummonSimple: 363 and 364, read and implemented (2026-11-22)

(How the sim ran them was replaced on 2026-12-25: "A group that casts where it stands", at the end.
320, 360, 361 and 362 are in since then too.)

363 (Monk) and 364 (Thrower) are `ClassSkill` rows in the `SummonSimple`
group, offered from level 1 (`MutationsByLevel`). Their ClassSkills rows:
CatBot, manacost 10, cooldown 22, unit level 1, summonClass CatBotSummon,
summonersCount 2; Fish, 40, 20, 1, Fish, 2.

* `C_ClassSkillMutation.Init` creates a new `M_<csGroupName>CSGroup` through
  `Activator.CreateInstance`, names it after the class skill and sets its
  class, kind, team and level from the group's `humansRequired`.
  `OnInserted` gives each unit of the class an `M_<csGroupName>CSkill` action
  with that group (`SetSkillParameters`, `AddSkillToUnit`, `C_Unit.AddAction`)
  and `OnDeleted` takes it away. So the class keeps its own skill (the Monk its
  SpiritLink, the Thrower its Bomb) and gains one more. 306 is added the same
  way now; the Novice has no skill of its own, so nothing changes for it.
* `C_SummonSimpleCSGroup<T>` derives from `C_ScientistCSGroup<T>`. `Activate`
  takes `summonClass` and `summonersCount` from the level's lists;
  `ProvideStrategy` builds `SimpleStrategy<SummonSubgroup>(summonersCount)`.
  `SimpleStrategy.IsUnitInPlace` always says yes (no gathering), and
  `CreateSubgroups` chunks the units that are ready, in list order, into groups
  of `summonersCount`, full groups only. One summon per subgroup.

Both engines (`Action.group`, `Battle.summon_partners`, the gate in
`bt_leaves` and `StartExecution`; kind `K_SUMMON_GROUP` = 14 with the group
size in `amount`, `Sim::summon_partners`, `Sim::start`): a unit casts only when
`group - 1` other units of its side holding the skill are ready (off cooldown,
mana for it, not stunned, silenced or panicked). When the cast starts, the
first such units in list order pay their mana and start their cooldown with
it, and the cast lands one summon. Units tick in list order, so the subgroups
come out as `CreateSubgroups` makes them: 2 Monks make one CatBotSummon, 3 make
one, 4 make two, a lone Monk none. With all its mana at the start, a pair of
Monks can summon at once, and a pair of Throwers as long as both still hold 40
after their Bombs (the added action is tried after the class's own, at the same
priority). Not modelled: the channel. The spawn clip is in since
2026-12-22. The summons are CatBotSummon (500 health, 38 damage, armour 9, speed
100, HipThrow) and Fish (300 health, no damage, armour 10, DamageOnDeath 100
within 50). 320 (Dalek), 360 (Samurai), 361 (DeathKnight) and 362
(BladeMailer) are the same group with other numbers and stay off
(`GRANTED_CLASS_SKILLS`).

Checked in `tools/validate_sim.py` (both actions added beside the class's own
skill; 1, 2, 3 and 4 Monks make 0, 1, 1 and 2 summons; the pair starts
together on one cast, both paying; two Throwers summon one Fish after their
Bombs) and `tools/diff_core.py` ("SummonSimple (363, 364), in contact"): the
oracle's counts are exact, winners agree 19 to 24 of 24, and three Monks
tick-match 14 of 24. The rest drift by a few ticks because the summon spawns at
a random offset and walks, as the transforms do; the same fights drift as much
with the group forced to one unit, and without the mutation the walking fights
already drift 7 to 45%.

On the heuristic, paired against `47a2c7b` over 2400 seeds from 40000:
-0.001 [-0.004, +0.000], 3.298 to 3.297, 4 runs different. Its mutation shops
now see the two rows as implemented and take them when they cover the most of
the squad; why so few runs change was not looked into.

`tools/render_run.py` now draws what the game draws: no unit inside a
MegaNovice (Unrendered) and no MegaNovice that split back (unsummoned, not a
corpse); the Novices on the ring around it; summons as units; and two letters
per unit, since Monk, MegaNovice and Mancrack, or Cultist and CatBotSummon,
shared one. `docs/run.mp4` and `docs/run.gif` are re-rendered on this state:
seed 30185 still takes `Squad2` to level 5 (124 decisions and 19 fights, where
the batch-1 render had 123 and 20), so the README's caption holds. The GIF is
the 14 s from 60 s of the MP4, as before (steps 68 to 92, the level-3 fight
against 13 Mancracks): `ffmpeg -ss 60 -t 14 -i docs/run.mp4 -vf
"fps=12.5,scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
docs/run.gif`, 821 KB.

Later the same day the renderer was laid out after the game's own screen, from
a 90-minute recording of a Sprint run in the game: the gold, humans and food
counters along the top left with the leading zeros dimmed and the moves bar
under the food, a strip of the squad's classes beside them; the minimap under
them, headed "LEVEL: n", a cyan-bracketed tile for the current room and an
icon per room; the room as a stone wall over a purple floor with a door arch
and striped thresholds; each room's offer drawn on the floor where the game
draws it ("SHOP LVL n" with a price under each item and REROLL and UPGRADE
buttons, "FOOD SHOP" with its packs, the mutation shelf, a red skull where a
fight's enemies stand); the squad standing in the room between fights; pink
humans with green bars and their level, teal enemies with red bars, dark
bodies on the floor; and a unit panel along the bottom with the decision in an
orange tab, and pause, fast-forward and FIGHT on the right, lit while a fight
plays. Shapes stand in for the sprites, since the repository ships no game art.
The demo is re-rendered with it (same run, same 14 s window); the GIF is
1.07 MB.

## Checked against a recorded run (2026-11-22)

A 90-minute recording of the game, on the Sprint chip (`Chips.shortpvp`, Default
mode) with the Cosplay squad: eight runs, the last reaching level 8. Read by eye
on frames, and the top bar (gold, humans, food) by a digit reader once a second:
5,431 frames, 469 states held for 2 s or more.

What matches:

* The start: 10 gold, 40 food and six moves before hunger (`Game.Gold`,
  `Game.Food` under shortpvp), and Squad5 "Cosplay" is plague-mask and
  chainsaw, the two humans every run in the recording starts with.
* A move costs one food per human (the game's tooltip says the same): 92 food
  drops equal the squad size, and most of the 35 others are two or more moves
  inside the reader's 2 s window.
* The Fitness dialog, text and three options, as `tools/show_dialog.py Fitness`
  prints them.
* Mana Regeneration in the mutation grid, "Restores 1 mana every 0.5s" for 20,
  as `MutationGrid.json` [2, 1] has it.
* The item shop: upgrade 3 at level 1, and 7 items plus a human for 2 at level
  5 (`ItemShopData`, `HumanCost`); food packs at 2, 3 and 9 gold.
* `M_Room.goldReward` and the team's gold are floats in the game as here.
* UnderFeed's `Modify` is the sim's formula (`needed * (1 - value / 100)`,
  `Math.Round`, at least 1, one step), and its `slowValue` is the fight slow
  ("Living on Scraps ... move {slowValue}% slower in a fight"), which the sim
  applies.

The differences in the footage come from the mutation grid
(`MutationGrid.json`), which this note first took for the account's
meta-progression, bought between runs. It is not: the grid is bought with the
run's own gold, in any room, and every run starts it empty (read 2026-11-23,
"The mutation grid, read" below). In the last run, at 72:34, the grid held 37
levels, about 1,090 gold: SALE, CheapReroll (the game's REROLL 1 against the
sim's 2 at shop level 1), RoomCount 2, AdditionalRerolls 1, Deposit, Mana 3,
MagicBonus 3, ManaRegen 4, CooldownReduction 2, Vampirism 1, AttackSpeed 3,
Resistance 2, the flat Damage 1 (the "+ 90" on the unit panel), ChanceIncrease
1, Health Multiplier 4, Armor 2 (the "+ 30"), flat Health 1, StatusEvasion 1,
HealAfterFight 1, DamageSummon 1 and HealthSummon 1. The sim had no grid at all.

Not settled:

* In two runs food drops by less than the squad (9, then 13, with 18 humans; 23
  with 33), more than UnderFeed's 20% alone accounts for. The held mutations
  and the team's make-up at those moves were not read. He says (2026-11-23) it
  was a mutation he took at an altar. The drops fit a 30% cut exactly (`round(0.7
  * n)` for every squad size seen), and the only food cut in the tables is
  UnderFeed at 20% (269), so either that row comes to 30% in the game or another
  row does it. Settled the same day: the game plays the server's data, where
  269 cuts 30% ("The live data, found" below).
* The mutation shop shows "REROLLS: 3" in one run and "REROLLS: 5" in another,
  where the sim gave 2 per shop (`C_Room..ctor`). Settled 2026-11-23: every
  run has the grid table's always-on AdditionalRerolls 1, so an altar gives 3,
  and the grid node's first level adds 2 more. See below.
* GetItemBack (`C_GetItemBackMutation`, 75%, in that always-on list) hooks a
  unit's death and, on a pseudo-random roll, gives its item back. The game keeps
  items in a stash; the sim hands a bought item straight to a human and loses a
  dead human's item. Settled 2026-12-10: the sim has the stash and the roll
  ("A Default run on video, and the item stash" below).

## The mutation grid, read (2026-11-23)

The grid behind the MUTATIONS button is a shop of the run, not the account's.
`C_Mutation.Upgrade(free, onCreate)` checks `M_Mutation.available`, that the
level is below `costs.Count`, and `M_Team.gold >= cost`; then it raises the
level, takes `cost` off the team's gold, adds it to the run's spending
statistic and calls `C_Mutations.OnMutationUpgrade` and the node's
`UpgradeInternal`. The grid is `M_Team.mutations`, next to `M_Team.gold`, so a
new run's team starts it empty. `V_Mutation.Upgrade` (a click) calls it with no
other condition, so it sells in any room. `sim/grid.py` has it; a run gets it
with `RunState.new(grid=True)` and the environment with `DespotRunEnv(grid=True)`.
It is off by default, so every number measured before stays comparable.

What can be bought:

* `C_Mutations.CreateModels` indexes the cells `y * width + x` and calls
  `SetupNeighbor` once per flag: `Up` links the cell `index - width + 1` (up and
  to the right), `Right` the cell `index + 1`, `Down` the cell
  `index + width + 1` (down and to the right). Links always point right. The
  linked node takes the linking one as a parent and starts unavailable
  (`set_available(false)`); a node nothing links to starts available, which is
  the first column.
* `OnMutationUpgrade` adds one to `totalLevels` and makes a node available when
  `totalLevels >= Progress[x]` (0, 4, 8, 12, 16 by column) and every parent has
  a level (the loop ands `level >= 1` over `parents`). Nothing closes a node
  again. Resistance (2, 2) needs both MagicBonus (1, 1) and Armor (1, 3); Armor
  needs both AttackSpeed (0, 2) and the Health Multiplier (0, 3).
* A level's numbers: `C_Mutation.UpgradeInternal(level)` sets `cost` to
  `costs[level]`, the next level's price, and each property with a per-level
  list to its entry `level - 1` (`MutationReflectionUtils.GetAtIndexOrDefault`).
  `C_Mutation.Reflect` pairs the two by the plural: `bonus` and `Bonuses`,
  `rooms` and `roomses`, `rerollShrines` and `rerollShrineses`.

What the run-side nodes do, each from its controller:

* SALE (`C_ItemDiscountMutation.OnRoll`): after a shop roll, when no item on
  the shelf is on discount, one random item gets `max(1, cost * percent / 100)`
  off, through `Math.Round` (to even) and not below 0. A sale left unbought stays
  the one sale through a refill; a full reroll draws another. The game draws
  with the room's random source, the sim with the run's.
* CheapReroll (`OnCost` and its delayed lambda): the item shop's reroll costs
  `max(cost - discount, 0)`.
* RoomCount (`OnBeforeGeneration`): adds `rooms` to `GenerationParams.num` and
  `rerollShrines` to `rerollShrinesCount` (and `itemShops`, `foodShops`,
  `shrines`, which this node leaves at 0). `C_Rooms.Generate` raises the event
  before the room count goes into the square limits and the finish distance.
* AdditionalRerolls (`C_MutationShopAdditionalsMutation`, a level compositor on
  each altar): `get` adds `value`, `set` takes it back off, so an altar's
  rerolls are its own 2 plus every AdditionalRerolls value less what was used,
  and buying a level adds to the altars already stocked. Every run also has the
  grid table's always-on AdditionalRerolls 1 (`SimpleMutations`, built by
  `C_Mutations.CreateSimpleMutations`), so an altar gives 3, which is the
  "REROLLS: 3" in the recording; level 1 of the node adds 2, the "REROLLS: 5".
  The sim gave 2, and now gives 3 in every run, grid or not.
* Deposit (`OnLevel` -> `Profit`): on each new level, `min(gold * percent / 100,
  threshold)` is added to the purse.
* HealAfterFight (`OnFightEnd`): every unit of the team heals `percent`% of its
  health (`UnitExtensions.Heal`, percentage).

The fight-side nodes are mutation rows the battle pipeline already handled
(StatBonus, ModifyDamage, CooldownReduction, Vampirism, ChanceIncrease,
StatusEvasion), so both engines take them unchanged, plus Regeneration, which
now lands on `Agent.regen` (no `Mutations.json` row is one, and only the enemy
Samurai carry a regeneration of their own). StatusEvasion and the three
`kind: Summon` nodes needed more, done the same day: see "StatusEvasion and
the summon bonus, read".

Reading the Magic Defense node turned up a rule the sim had wrong for every
percentage resistance bonus: `C_StatBonusStatus.ApplyStatus` is the one caller
of `CS_Units.AddStatMult`, and `RecalculateStatMult` multiplies the percentages
of every stat but Resistance, which it hands to `RecalculateResistance`:
`res + (1 - res) * pct / 100` per entry. A human starts at 0, so
+20% is 0.2; the sim scaled the 0 and left it at 0, which also emptied the
in-run mutation 190 (+10% resistance for the team).

Measured on the heuristic, paired over 2400 seeds from 40000 (frontline
placement, the Rust core). With the grid off the tree reads 3.297, as before,
and not one of the 2400 runs changes: in 300 of them the heuristic used 8 altar
rerolls and never a third, and none held 190. With the grid on, and the
heuristic's `grid="stats"` rule (`rl/heuristic.py`), it reads **3.689, +0.393
[+0.337, +0.448]**; the rule was chosen on seeds 40000 to 40299, and on the
2,100 seeds after them the gain is +0.401 [+0.340, +0.460]. Buying the cheapest
node first instead lost levels: the cheap nodes (SALE, mana, altars) take the
first rooms' gold and no fight feels them. 5 runs stop at `max_steps` with the
grid and 4 without. `DespotRunEnv(grid=True)` has 69 actions and a 556-wide
observation, against 44 and 455.

## StatusEvasion and the summon bonus, read (2026-11-23)

StatusEvasion is not an evasion of attacks. `C_StatusEvasionSkill` is an active
skill with no behaviour tree (`BTName` returns null). `Init` builds a
`StatusType` mask from its row, Negative (2) for `clearNegative` and Positive
(1) for `clearPositive`, and subscribes `OnStatusConfirm` to the unit's status
confirmation. As a status is about to land, the hook leaves it alone when it is
already rejected, when it carries Mechanics (4), or when its type misses the
mask; otherwise `PseudoRandom.Get(chance)` rejects it. What a status is comes
from its controller's `Qualify`: stun, silence, fear, taunt, hex, anti-heal,
the watcher's disable and explode-after-death are Negative; a damage over time
is Negative (Neutral when its source is a DeferredDamage skill); a stat bonus is
Positive above 0 and Negative below, plus Mechanics when its row says
`mechanic`; DyingDot always carries Mechanics; the rest default to Neutral.

The sim had folded StatusEvasion into `Agent.evasions`, a dodge the game never
rolls, for the units that carry it: Despot2Hard (skill 122, 50%), the
MegaNovice (142, 20%), Scientists and Cultists holding mutation 324 (35%) and
the grid's node. It is `Agent.status_evasions` now, read in both engines by
`Battle.resists` (`resists` in the core) at every stun, silence and panic
(`afflict`) and every stat buff (`add_stat_buff`, `add_buff`, SciCast): one
roll per source whose mask matches, in the order the sources were attached,
and none for a buff it cannot touch, so the random stream only moves where the
game would roll. ChanceIncrease raises its chance as it raises every other.
Without the dodge the MegaNovice loses to three Mancracks in all 16 of
`tools/diff_core.py`'s fights (it won 11 before), and the engines now agree on
all 16. `tools/validate_sim.py` has both engines exact on a 100% and a 50%
status evasion against PassiveStun at 1v1.

The grid's three summon nodes (Fhtagn, Mglw'nafh, Wgah'nagl) are StatBonus rows
of `kind: Summon`. Every summon skill and summon class-skill group creates its
unit with `SummonKind` 4 (`C_SummonSkill` and `C_SummonCSGroup` return it;
Animate and BlackSwan override it), and `C_StatBonusMutation.OnTeamInserted`
gives a Summon-kind unit the status as it joins the team. So a team's summons
get the percentages, which multiply as every percentage but resistance does.
Both engines carry the team's rows on each unit that can summon
(`Agent.summon_bonus`, a `P_SUMMON_BONUS` passive row for the core) and apply
them as the summon appears (`battle.summon_bonus`): health and damage
multiply, and attack speed divides the attack's cooldown, which is where the
spec's rate lands in both. A summon passes the bonus on to what it summons. The
MegaNovice gets it on top of its summed numbers; whether the game's status
lands before or after `OnSummoned` replaces them was not read.
`tools/diff_core.py` runs SummonSimple with the bonus: winners agree on 24, 24,
24 and 20 of 24 fights (23, 24, 24 and 19 without it).

Measured on the heuristic, paired over 2400 seeds from 40000 against
`31ff15d`: with the grid off it reads 3.297 and no run changes. With the grid
on it reads 3.680, -0.010 [-0.017, -0.002], 81 runs different: the grid's
StatusEvasion node no longer gives a dodge, and the summon nodes now act;
which of the two moved it was not split. The grid against no grid is now
+0.383 [+0.328, +0.438].

## The live data, found (2026-11-23)

The game does not play the tables it ships. `C_ClientData` (a persistent
model, `Filename` clientData) keeps a copy of the client data that the server
hands out, in `clientData.bin` under the player's `LocalLow/Konfa Games/Despot's
Game`. `C_PersistentModel<object>.Load` reads it with `FS.LoadBytes`, then
`StringCipher.Decrypt` with a 32-character literal of its own (a different one
from the asset passphrase; it sits in that function as a string literal), then
`FS.Unzip` (gzip). Inside is JSON: `version`, `data`, `hash` and `date`. `data`
is base64 of the same scheme the shipped TextAssets use (`StringCipher` with
the asset passphrase, then gzip), and the plain payload has their
`path\n<body>\n` layout.

The copy on this machine was written on 2026-11-22, when the recording began,
and says version 1.12.2, dated 2026-11-05. Against the tables extracted on
2026-08-26 from the install's TextAssets, 27 of its 99 files differ. In the
Default tables:

* UnderFeed (269) cuts food by 30%, not 20%. That is the 30% the recording
  showed, and the mutation he took at the altar.
* The Novice's damage doubled at every level (20, 30, 40 became 40, 60, 80),
  and MiniTurret went from 65 to 100.
* 50 of the 56 items cost less (broadsword 4 to 3, casket 43 to 36).
* 10 of the 20 class skills changed; the summoning ones cost half the mana
  (CatBot 10 to 5, Fish 40 to 20, BladeMailer 40 to 20, DeathKnight 50 to 25).
* 46 of the 155 mutation rows changed (200 ExplodeProjectile 100 to 400; 208
  and 212 halve a value and add 1 to another; 11 drops the Dodger), and the
  mutation offers per level moved.
* Skills 10, 11 and 12 rose by 5 in six of their values.

So the sim has been playing a ruleset the game no longer runs. The extraction
should read this file (when it is newer than the install) rather than the
TextAssets alone. The tables here stay as they are until the batch-2
boundary, where the switch is made together with turning the grid on (his
call, 2026-11-23), since it moves every number measured so far.

`tools/decrypt_client_data.py` extracts it to `data/extracted/live/`, and
`load_ruleset(source="live")` plays it (the server copy holds the main group
only; anything it lacks comes from the install). A preview of the boundary, on
the heuristic, paired over 2400 seeds from 40000:

| data | grid off | grid on |
|---|---|---|
| install (now) | 3.297 | 3.680 |
| live | 3.607 | 4.010 |

The live data alone is +0.310 [+0.265, +0.353] with the grid off and +0.331
[+0.285, +0.375] with it on; the grid on the live data is +0.404 [+0.344,
+0.460]; the boundary as decided, install with no grid to live with the grid,
is +0.714 [+0.657, +0.769]. `dialogs.py` still reads the install's
`dialogs.json` directly, which the switch has to move too.

## The stack rule, read (2026-11-23)

A stat status from a passive does not always add another copy.
`StatusExtensions.ApplyBehaviour<TStatus>` (called from
`C_BuffOnCastedSkill.OnSkillCasted`, `C_BuffOnDeathSkill.OnDeath` and
`C_BuffOnForeignDeathSkill.OnParticipantDeath`; BuffAttack carries the same
`StackBehaviour` on its damage add-on) looks for a status on the target with the
same `reference`, the mutation or the skill that made it. If there is one and it is still
active, `StatusStackBehaviour` decides: None (0) returns and adds nothing,
ProlongDuration (1) sets the running status up again and activates it with the
new duration, CreateNew (2) builds another. A status found but no longer active
is set up and activated again, which comes to a new one. Activating a running
status goes through `C_Status.ProlongTime`, which keeps the time left when it is
longer than the new duration (less a small constant) and otherwise sets it to
the new one.

The default is ProlongDuration: the `[DefaultValue]` on `stackBehaviour` boxes
1 in `M_BuffAttackSkill`, `M_BuffOnCastedSkill`, `M_BuffOnDeathSkill`,
`M_BuffOnForeignDeathSkill` and the BuffAttack, BuffOnCasted and BuffOnDeath
mutations. The sim had stacked a copy on every trigger. The rows that differ:
mutations 226 (-30% attack speed on the target), 234, 299, 321 (-50 armour on
the target), 322 (-50% resistance), 350 (+75 armour on a cast) and skill 84
(the Scorpotaur); the rows that say CreateNew (85, 110, 112, 318, 319, 331, 351,
353, 376) behave as before. Both engines now give a buff its source
(`Battle.source_key`: the unit, which passive list, the passive's place, built
alike in the core) and apply the rule in `add_stat_buff`. (Two things here were
wrong and were corrected on 2026-12-22, in "A cast on a bonus that still runs": a
mutation is one source for its whole side, and a refresh does roll status
evasion. And 234 and 331 go with a heal, which set off nothing until 2026-12-25: see
"PlagueAntiHeal, and the bonuses that go with a heal".) `tools/validate_sim.py` has the rule
directly and the engines exact at 1v1 on 321, 350 and 318.

On the heuristic, paired over 2400 seeds from 40000: grid off 3.294, -0.003
[-0.007, +0.001] (18 runs different); grid on 3.673, -0.007 [-0.011, -0.003]
(22). Which rows moved it was not split.

## A Default run on video, and the item stash (2026-12-10)

A 77-minute recording of one run on the Default chip with the Classic squad
(recorded 2026-12-04), food on, lost on level 9. Read by eye on frames, with a
digit reader on the top bar.

What matches:

* The unit panels are the live data's, not the install's: Novice 70 health and
  40 damage, crossbow 110 and 90 at level 1, shield 320, 60 and 21 armour.
* Attack speed is a rate. A crossbow and a stone-sword, both 0.5 on the panel,
  attack 2 s apart (`attack_speed_is_rate`, settled).
* Food: 82 drops, 81 of them the squad's size and the other one with an 11-pack
  bought in the same second. Packs of 11, 37 and 120 for 3, 9 and 27 gold, and
  a sacrifice gives 4.
* Hunger: moves 5 to 3 at 30%, 2 to 0 at 60%, and bought food does not refill
  the moves until the next one.

Two things did not match, and both are in the sim now.

**Hunger cuts the flat bonuses too.** The panels read (243 + 30) * 0.7 damage
and (15 + 10) * 0.7 armour. `RunState.specs` applied the penalty first and the
mutations and the grid after it, which left the +30 whole. It now cuts the
total. On its own this moves the heuristic by +0.001 [-0.002, +0.004] with the
grid off.

**The stash.** 19 humans died holding an item between 11:28 and 63:48, and 15 of
the items came back to the column on the left of the screen. In the binary that
is GetItemBack, the 75% row every run has:

* `C_GetItemBackMutation.OnDeadTraits` runs when a unit of the team turns Dead,
  rolls `percent`, and on a success calls `C_Items.AddItem(name, addToStash:
  true, cost)` and writes the unit's ID in the item's `previousOwnerId`.
* A sacrifice (`C_Player.Sacrifice`) and a dialog's `RemoveUnit` both set the
  unit's health to 0, so they roll the same way.
* `OnUnitInserted` runs when a unit holding an item joins the team. If that unit
  had left its item, the item goes: the one with its ID, or another of the same
  name, or else half the item's cost, rounded up, comes off the gold. This is what stops a
  Resurrection from doubling an item.
* `C_Items.GiveItem` gives an item only to a Novice holding nothing. With
  anyone else it returns false.

In the sim: `RunState.stash`, `return_item` (the roll), `revive` (the item taken
back) and `hand_out_stash`, which gives what is in the stash to bare humans, the
largest Power gain first, after every action. Handing out costs nothing in the
game and can be done at any time outside a fight, so it is not an action, and
the action space and the observation are unchanged. The roll is uniform where
the game's is `PseudoRandom` (`pseudo_random_is_uniform`), and the gold is kept
at 0 or more when a revival charges for an item.

On the heuristic, both changes together, paired over 2400 seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 3.294 | 3.320 | +0.027 [-0.004, +0.057] |
| install, on | 3.673 | 3.660 | -0.013 [-0.042, +0.017] |
| live, on | 4.005 | 4.010 | +0.005 [-0.022, +0.033] |

None of the three is clear of zero. The heuristic never buys a human, so most of
what comes back finds nobody to hold it.

Found on the way and not changed (the item swapping and the recruiting that were
first on this list are the next section):

* `C_Items.SellItem` sells an item from the stash. The sim had no such action until
  2026-12-23 ("Selling from the stash").
* The observation did not show the stash, which the player sees. It does since the
  same day.

## No item swapping, and the heuristic recruits (2026-12-10)

The sim let a bought item replace the one a human held. The game does not:
`C_Items.GiveItem` returns false for a unit with an item or a class. The shop
has two ways in, and both are read:

* `V_ShopItem.BuyAndGive` (the item dropped on a unit) checks the unit before
  `C_ItemShop.Buy`. An armed unit or a companion sets a trigger and nothing is
  bought.
* `V_ShopItem.GiveToNovice` offers the item to the Novice with the least health
  and, when `GiveItem` refuses, puts it in the team's items with `AddItem`.

So in the sim `best_item_target` looks only at humans holding nothing, a
purchase or a dialog's `GiveItem` with nobody free goes to the stash, and a
purchase aimed at an armed human is refused and costs nothing.

The heuristic now buys humans (`recruit=True`). With everybody armed, at an item
shop, it buys one when the stash holds an item or when the purse covers a human
(2 gold) and the cheapest item on the shelf. `recruit=False` is the old one.

Paired over 2400 seeds from 40000, frontline placement, the Rust core:

| data, grid | before | game's rule, no recruiting | both | both against before |
|---|---|---|---|---|
| install, off | 3.320 | 2.900 | 4.107 | +0.787 [+0.725, +0.849] |
| install, on | 3.660 | not run | 4.468 | +0.808 [+0.746, +0.870] |
| live, on | 4.010 | 3.995 | 5.065 | +1.055 [+0.981, +1.129] |

Runs are longer and squads larger: on 800 seeds of live data with the grid on
the largest squad of a run has a median of 24 and a maximum of 49, and 56 runs
stop at the 400 steps of `DespotRunEnv`. With the cap at 4000 that setting reads
5.090 (+0.025 [+0.016, +0.034]). On install data the cap moves 2 runs with the
grid on and none with it off.

Agents trained before this learned to buy over an armed human, so their numbers
do not carry over, and heuristic numbers from before it are not comparable.

## AntiHeal, HealBot, ClusterBombing and burns over time (2026-12-11)

Four unit skills the heuristic meets often and the sim had wrong or missing.
Counted over 2400 heuristic runs from seed 40000 on live data with the grid on:
HealBot is in 3337 fights, CannedDude in 1503, AntiHealer in 1328 (296 of them
lost, more than to any other enemy of this list) and Firestarter in 406.

* **AntiHeal** (AntiHealer; Cooldown 2, ManaCost 80, Duration 6). Every enemy
  on the field gets the status, at any distance. While it lasts
  `C_AntiHealStatus.OnDamage` turns a heal into Magical damage: the whole
  amount, not what was missing, less the target's resistance. Regeneration
  writes the health itself and is no heal, so it goes on. `AntiAntiHeal` (row
  67) sits only on the Rat, which no run meets, and is left out.
* **HealBot** (Cooldown 2, ManaCost 20, amount 50, radius 100; 80 and 130 in
  row 132). The target is the nearest damaged ally, the bot included, and stays
  the same one while it is damaged. The cast heals the target, then every ally
  within the radius of the target and the bot itself. The second pass does not
  skip the target, so the target is healed twice. The bot is then empty and
  cannot heal until **HealBotDrain** (Cooldown 4, ManaCost 20, 30 Magical
  damage, range 25, radius 40) hits somebody. The drain heals nobody.
* **ClusterBombing** (CannedDude; Cooldown 1, ManaCost 60). It needs an enemy
  farther than 60, its minimal range, and picks one of those at random. Then 15
  bombs of 10 Magical damage and radius 15 fall one every 0.2 s at random
  points within 50 of where the target stood, with the circle moved inside the
  room near a wall. The sim dropped one bomb. (2026-12-25: they stop when the
  CannedDude has become a corpse, and each hurts 0.64 s after it falls. See "The
  Shooters' bombing".)
* **Burns** (AoeBurn of AoeRanger and WheelMan, PassiveBurn of Firestarter) are
  a Negative status. The first tick comes one period after the hit, and a burst
  on a target that already burns from the same source only makes the burn last
  longer. The sim dealt the whole burn at every hit, so a fast attacker stacked
  it without limit.

The swings of one unit also exclude each other now in the core: its trees share
the `AttackGuard` token, which the oracle had and the core did not.

`tools/diff_core.py` has the three new enemies, 12/12 winners each, and
`tools/validate_sim.py` checks each skill on its own and against the core. On
the heuristic, 2400 paired seeds from 40000, before and after:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.107 | 4.044 | -0.063 [-0.105, -0.021] |
| install, on | 4.468 | 4.445 | -0.022 [-0.067, +0.022] |
| live, on | 5.065 | 5.000 | -0.066 [-0.117, -0.015] |

## Choosing targets, walking, interrupts and knockbacks (2026-12-11)

Both engines gave every unit the nearest enemy as its target on every tick,
found its path again every 0.25 s and let nothing but a death stop a swing.
Read in `GameAssembly.dll`, the game does this instead, and both engines now
follow it.

**Targets.** Each action has its own target (`C_Action._target`).
`C_Action.ReadyToAct` keeps it while it can be targeted and is in range.
Otherwise the nearest valid enemy becomes the target, if that one is in range.
So a unit in a melee keeps hitting the same enemy when another comes closer.

**Walking.** When no enemy is in range, `FollowPath` asks for a path to every
valid enemy (`SearchUnitTargets`, `PathFound`) and the unit goes for the
cheapest. It asks again after 0.4 s plus a random part of 0.2 s, and in between
it walks the path it has. `AstarPath` in the game's `level2` uses the Euclidean
heuristic at scale 1, a straight step costs 6000 and a diagonal one 8485, and
the unit prefab has no path modifier, so a unit follows the raw nodes.

**A swing under way.** `IsStillApplicable` runs only during the first
animation. While the target can be targeted the swing goes on, wherever the
target has moved to. If it died, the swing turns to another enemy in range, or
stops.

**Interrupts.** A stun, a knockback and panic stop a swing. The first two are
higher branches of NC-BaseUnit's dynamic Selector, and `Selector.OnExecute`
resets the branches after the one that takes over. That panic does the same is
assumed. The oracle also read the wrong branch of the tree's Switch on the
knockback type (Fly 0, Push 1, Dodge 2), so a pushed unit kept swinging in
Python and not in Rust.

**Paying for a cast** (`C_Action.MaybeCommitCast`). Default attacks pay mana
and cooldown as the first animation starts. An ordinary skill reserves its mana
then and pays at the end of that animation, with a cooldown that counts from
the start. One stopped before that costs neither.

**Swinging on arrival.** `StopIfRunning` tests `M_Unit.isRunning`, which only
`FollowPath` sets. The sim tested the velocity, so a standing unit that its
neighbours pushed along swung before its cooldown ended: 438 of 6984 swings.

**Knockbacks** (`C_Unit.ApplyPushKnockback`). The speed falls by the
acceleration each step until it reaches 0 or the unit meets a wall, so a push
covers about v^2 / 2a. The sim held the full speed for v / a seconds, twice as
far.

**Left out.** Taunts (`priorityTargets`) and what standing units do to a path.
Both came later the same day, in "The Tank's taunt" and "Units in the way".

**The two engines.** Equal paths were picked in a different order by each, and
a timer that should end at 0 could end a tick later in one of them. Path costs
are whole numbers now, ties go to the node farther along and then to the one
found first, and a timer with under 1 ms left has ended. `tools/diff_core.py`
agrees on 191 of 192 winners (186 before), with a mean tick error of 1.83%
(12.36%) and a damage error of 1.25% (9.68%).

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.044 | 4.211 | +0.167 [+0.119, +0.215] |
| install, on | 4.445 | 4.571 | +0.125 [+0.072, +0.179] |
| live, on | 5.000 | 5.063 | +0.064 [+0.002, +0.125] |

## Dash, the Samurai's charge (2026-12-11)

Samurais turned up in 3915 fights of 2400 heuristic runs and never used their
skill, because Dash was not built. It has its own tree, NC-ChargeSkill, and was
read there and in `GameAssembly.dll`
(`C_ChargeSkill<M_DashSkill>`, `C_DashSkill`). Rows 55, 99, 128 and 136: no
damage, 1 s cooldown, 50 mana (25 for row 136).

- **When** (`ReadyToAct`). The farthest living enemy, if its centre is 16 or
  more away. That enemy becomes the target, so a Samurai goes past the front
  line to the units behind it.
- **The run** (`OnChanneling`). The unit moves straight at the target from the
  first tick, at 50 a second, gaining 350 a second up to 200. The position is
  set directly, so it passes through other units.
- **The pushes** (`ChargeAtUnit`). Each tick, every living enemy within 16 that
  is not behind the Samurai is pushed straight away from it, once in a charge:
  speed 150, losing 400 a second, about 30 units. Sustain lowers it as it does
  other pushes.
- **The end.** The charge is over once the target was pushed and the first
  animation has ended. After a near target the Samurai runs on behind it for
  the rest of that time. There is no second animation to wait for, so it can
  swing on the next tick.
- **Paying.** Mana and cooldown go at the start, as for a default attack, so a
  charge that a stun stops is still paid for.

This needed a correction to `sim/bt.py`. `Parallel.OnExecute` remembers which
children have finished, also when it is dynamic and keeps running them, and it
succeeds once each has finished. The sim's version wanted all of them to
succeed on the same tick. It also runs every child before it returns a failure.

The "dash" animation lasts 0.59 s (`sim/attacks.py`).

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.211 | 4.214 | +0.003 [-0.019, +0.025] |
| install, on | 4.571 | 4.572 | +0.001 [-0.026, +0.028] |
| live, on | 5.063 | 5.039 | -0.024 [-0.054, +0.005] |

The levels do not move measurably: the dash deals no damage of its own.

## Scale (2026-12-11)

Until now the sim's rooms were a quarter of the real size. It took a layout cell
and a point of Range for 6 world units each, because the walking graph says
`"nodeSize": 6`, while speeds were already world units per second. Units met
four times too early and shot less than half as far. Read in
`GameAssembly.dll`, the prefabs and the graph files:

| | world units | before |
|---|---|---|
| layout cell | 24 | 6 |
| one point of Range | 16 | 6 |
| Range 0 | 8 | contact plus 1 |
| node of the walking grid | 6 | one node per cell |
| body, for reach and areas, per point of Size | 8 | not counted |
| radius for keeping apart (RVO), per point of Size | 6 | 3 |
| `pickNextWaypointDist`, per point of Size | 12 | 3 |

**The room.** Every room prefab has a `WalkableArea` of 480 by 209. A unit on a
cell stands at (cell + Size / 2) x 24 from its top left corner, and the blank
rows above a layout count. The walking grid has 33 by 78 nodes, from 6 to 474
across and from 5.5 to 203.5 down, with nothing in the way in a standard room. A
Size 3 unit has a grid one node smaller on every side.

**Reach** (`C_Action.InRange`). The distance between the centres may be the range
plus both bodies: 24 for two Size 1 units with Range 0. The same goes for the
skills that have a range. The ranges and radii in the skill and mutation tables
are world units already.

**Areas** (`DistanceUtils.InRadius`). The distance may be the radius, plus the
whole body of the unit passed as the source, plus half the body of the other
one. Which is which differs by effect:

- The unit at the centre is the source: Splash, SplashAround, Silence (around
  its target), ReduceStatAround, ContinuousAttack, Animate, Panic.
- The unit being tested is the source: Stilts, DamageOnDeath, Revenge, auras,
  ManaBurn (around its target), SpiritLink's shared damage.
- The attacker is the source, wherever the area is: ExplodeProjectile, the
  Thrower's Bomb, ExplodeAfterDeath, FirestarterDeath, StickyBlood, BlinkAway,
  AggressiveDodge. (2026-12-24: for ExplodeAfterDeath the source is the unit that
  died, see "Mines and the Tentacle's fright".)
- Another test, radius plus the whole body of the unit being tested: the
  knockback on hit, MassiveAttack, Blurp, OgriMagi, Toss and
  `MakeAoeDamage`. ClusterBombing's bombs are MassiveAttack's: its class has
  nothing of its own but the constructors.
- AoeBurn uses the plain distance.

**Where a pack stands** (`M_EnemyPack.Create`, `CreateZones`). A zone is cut into
blocks of the unit's size in reading order. `e1.3` is sub-zone 3 of `e1`. Each
unit takes a random free block of the first sub-zone that still has one, and the
cells without a number come last.

**The two engines.** The walking grid is the same open rectangle in every room,
so a path depends only on how far apart its ends are, and both engines keep each
one after the first search. The core's avoidance runs in double precision now:
where units overlap, its constraints are nearly parallel, and single precision
once gave a unit of speed 50 a velocity of 130.
`tools/diff_core.py` agrees on all 192 winners, with a mean tick error of 0.58%
and a damage error of 0.44%.

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.214 | 4.347 | +0.133 [+0.081, +0.184] |
| install, on | 4.572 | 4.605 | +0.033 [-0.022, +0.087] |
| live, on | 5.039 | 5.068 | +0.029 [-0.036, +0.093] |

## How a room is filled (2026-12-11)

The sim pooled the packs of every style a level allows, took the room's exact
Power as both the band and the budget, and ignored how many units a zone holds.
Read in `C_Levels`, `C_GameMode.GenerateRoom` and `M_EnemyPack.Create`:

**One style per level** (`DetermineLevelStyles`). A run gives each level one
enemy style from its `MinStyleID..MaxStyleID`, and no style comes twice. Each
style starts with the list of levels that allow it. A style is drawn among those
with few levels left, then one of its levels, and that level leaves the other
lists. About one draw in nine leaves a level with no style, and the game draws
again. Level 1 gets style 1 or 2 equally often; levels 2 and 3 get styles 1, 2
and 3 with chances 25%, 25% and 50%; levels 5 to 7 and 9 to 11 get each of
their three styles one time in three.

The game also refuses a combination already played since it was opened. The sim
does not, since each of its runs stands alone.

**A Power range** (`GenerateRoom`). The room's `expectedPower` becomes the range
from 0.85 to 1.15 of it. Every pack of the level's style and the room's type
whose own band touches the range is as likely as the next. A pack's band is its
units' Power times `Min` and times `Max`. When no band touches the range, the
nearest pack comes. Quest rooms and rooms with no Power get no pack.

**The fill** (`Create`). A budget is drawn inside the range. Each row's `Min` and
`Max` are cut to the number of places its zone has for a unit of that size;
before, 8% of the enemy groups had more units than places. The rows start at
`Min` and are raised in file order, each as far as it goes before the next. The
unit that would pass the budget comes in only if that lands closer to it.

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.347 | 4.317 | -0.030 [-0.104, +0.045] |
| install, on | 4.605 | 4.604 | -0.001 [-0.085, +0.083] |
| live, on | 5.068 | 4.992 | -0.075 [-0.181, +0.030] |

The average does not move measurably, but what a run meets does: the enemies of
a level now share one style, so they change less from room to room and more from
run to run.

## How attacks work (2026-12-11)

`tools/extract_attacks.py` collects every weapon's and class's prefab, clips and
projectile from the ripped project into `data/extracted/attacks.json`, and
`sim/attacks.py` reads it.

**The controller decides what an attack does.** It is `DefaultAttack` in
`Meta.Items[weapon]` for a human and in `Meta.Classes[cls]` for an enemy. An
empty one hits at once, whatever the Range. The sim used to fire a projectile for
any unit with Range above 0, which was wrong for five Dodger weapons, the octopus
claws and enemies such as DocOctopus, Ostrich, HealBot and the Samurai.

| controller | who | what it does |
|---|---|---|
| none | melee units and the ones above | hits at once |
| `Ranged` | most guns, throwers, mages, cultists | launches a projectile |
| `RangedWithFallback` | Medic weapons | hits at once within 16 plus bodies, else launches |
| `MultiShot` | punisher (2 shots), turret (3), MiniTurret (3) | fires on events inside the clip, and only the last shot carries the damage |
| `Channeling` | plasma-cannon, Bot | a ray, held for its own duration, hits as it ends |
| `Burn` | AoeRanger | a channelled ray with its own choice of target |
| `Knockback` | BigGuy | hits and pushes the target and every other enemy within 24 of it |
| `Alternating` | BaraStunner | the attack clip, then "attack-parts" twice over, with the damage on its last event |
| `Burst` | Fish | the unit dies as it starts the attack, and its death does the damage |
| `ParticleSystem` | Firestarter | flames, built as a plain hit |

BigGuy's reach is centre to centre, without the bodies. Each unit gets the full
damage with its own evasion roll, and one that evades is not pushed. The push
starts at 200 a second and loses 150 a second.

**Swings are squeezed into the attack period.** `V_UnitAnimator.Play` adds up the
attack and recovery clips, and a ray's duration between them. If the sum is
longer than the action's cooldown, both play faster by that ratio
(`Battle.animation`). A cycle is therefore the attack period. The sim's was never
shorter than 1.167 s, which held fast attackers back. The same goes for the class
skills; a unit's own skill plays at its own speed (corrected 2026-12-22, "The Plant's
Devour").

**The clips** are under `Assets/Sprites` in the ripped project, in the folder
named by `Avatar`: `<avatar>-attack-R-0.anim` and `<avatar>-recovery-R-0.anim`.
The length is `m_StopTime` and the MultiShot shots are in `m_Events`. With several
variants, the attack draws one at random and the recovery uses the same one.
Attack plus recovery runs from 0.4 s (lightsaber) to 2.4 s (Watcher). Skills have
their own pairs, mostly `cast` and `cast-recovery`; `SKILL_CLIPS` has the others,
from each controller's `animationName`. A unit without a skill's clip plays
`cast`, and one without `cast` plays `attack`.

**Projectile speeds** come from the prefab in `V_Unit.projectileReference`, in
world units a second:

| speed | prefabs |
|---|---|
| 140, 180, 260 | TunaMan, Footballer, Grenadier |
| 200 | Mage, BurningMage, Illusionist, OgreMage, the Medic weapons, Necromancer, RangeBlinker, Mower |
| 220 | the Cultist weapons, Ninja, PretzelMan |
| 250, 280 | Schoolgirl, Watcher |
| 300, 350 | CrossbowMan, Specter, SpiderSummoner; SuckerGun, ArmorReducer |
| 500 | Gunman, CrossGunner, Engineer, CannedDude, SmallDemon, MiniTurret, the Daleks, BaraStunner |

Scientist, ToxicMan, GravityGunner and Plant start at 250 and ease down to 100
over 0.3 s. Rays last 1 s (Plasman, AoeRanger) or 0.64 s (Bot) whatever the
distance.

**Not built.**

- The AoeRanger's own choice of target (`FindValidTarget`).
- The shorter clip pair some Warriors and Tomatoes play on a critical hit.
- Panic, the one skill without a cooldown. Its two animations keep their lengths
  instead of taking no time, so it is no faster than before.

A run without the game's data, as in CI, falls back to the old constants
(0.417 s, 0.750 s and 300 a second) and to Range above 0 for what flies.

**Checked against the recording of 2026-12-04**, on frames. The room's 480
units are 1440 pixels wide, so a unit is 3 pixels.

| | recording | sim |
|---|---|---|
| crossbow, from stopping to the bolt leaving | 0.25 s, to a frame or two | 0.25 s |
| crossbow bolt | 311 a second over 0.23 s of flight | 300 |
| BigGuy, between two punches | 2.0 s | 2.0 s |

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.317 | 4.262 | -0.055 [-0.097, -0.013] |
| install, on | 4.604 | 4.637 | +0.033 [-0.009, +0.075] |
| live, on | 4.992 | 5.010 | +0.018 [-0.038, +0.074] |

## Units in the way (2026-12-11)

Units walked straight through the crowd in front of their target, pushed aside
whoever stood there and took a straight line for the last node. Read in
`GameAssembly.dll` and the unit prefab, and now in both engines:

**A standing unit holds nodes** (`V_Unit.OccupyCurrentPosition`). They are the
nodes of a square around it, 24, 32 or 48 wide for Size 1, 2 and 3. A unit that
walks or charges holds none.

**They cost more to cross** (`CustomTraversalProvider.GetTraversalCost`). Every
other unit that holds a node adds 15,000 to entering it, the target's own node
included. A straight step costs 6,000, so a path goes round two nodes or so of
open floor before it crosses one that is held. The enemy with the cheapest path
is tried first, then the others from the nearest on.

**A path ends at the crowd** (`CS_Paths.Modify`). Nodes are dropped from the end
of the path while the one before is held, down to two nodes. The path will do if
the attack reaches the target from the middle of the last one. If it does not,
the next enemy is tried.

**When no path will do.** The unit asks again about two frames later, and a held
node costs it 5,000 more each time, up to 30,000. One that was walking goes on
along its old path until then. `V_Unit.Stop` sets the cost back to 15,000.
Every action that starts calls it, and so do a stun, a knockback and panic.

**Walking along the path** (`UnitMovement`, `PathInterpolator`). A unit heads for
the point of its path that is `pickNextWaypointDist` away from it, 12 for Size 1.
If it has moved less than a tenth of its speed over the last half second it is
stuck: it then aims at a fifth of that distance, and after another half second
its node cost goes up.

**Standing units are not pushed** (`RVOController.lockWhenNotMoving`, on in the
unit prefab). A unit that walks past one that stands takes the whole correction
of the avoidance step, where two that walk take half each.

**Assumed.** The answer to a failed search takes the game one or two frames, since
paths are computed on other threads. Both engines ask again after 2 ticks.

**The recording of 2026-12-04** shows both rules at 31:07. Three units with
ranged weapons stay on the same pixel for 4 s while others squeeze past them. A
melee unit that comes up behind a standing group is held there for about a
second, then goes round it.

**The two engines.** `tools/diff_core.py` agrees on all 192 winners, with a mean tick error of 0.22% and a
mean damage error of 0.22% (1.16% and 0.69% before).

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.262 | 4.332 | +0.070 [+0.026, +0.113] |
| install, on | 4.637 | 4.713 | +0.076 [+0.029, +0.123] |
| live, on | 5.010 | 5.140 | +0.130 [+0.069, +0.191] |

## The Tank's taunt (2026-12-11)

The sim had the Tank's class skill as an armour buff that each Tank cast alone.
Read in `GameAssembly.dll`, and now in both engines:

**Three Tanks cast together** (`C_TankCSGroup`). A Tank is ready when it has the
mana, its cooldown is over and an enemy is within 70. The ready ones are asked in
turn, from the last of the side to the first. The others join from the nearest on
if they stand within 32 of one that has joined, and three make a group.
`NC-TankCSkill` has no guard, so the three break off their attacks to cast.

**Only one of them does anything** (`Interacted`). The first to finish ends the
group. The other two pay their mana and their cooldown for nothing.

**What the cast does** (`C_TankSkill.Interact`). The caster gets the armour and
loses speed, as before. Every enemy within 90 drops its target and is taunted for
as long as the buff lasts: 3, 4 and 6 s at the three levels.

**A taunted unit** attacks nobody but the units that taunted it, and looks for a
path to no one else (`M_Action.priorityTargets`). A swing at somebody else breaks
off. It casts no skill: `C_Action.IsEnoughMana` refuses one to a unit that is
taunted, silenced or panicked, and the default attack has no such test. A unit
that was walking keeps its old path until its next search, up to 0.6 s later. The
taunt ends with its time or with the unit that cast it.

**It is a Negative status**, so a StatusEvasion can turn it away. The target is
dropped all the same.

**TankWithBlock** (the DeathKnights) is the same skill with a block on top. It
needs no group.

The mutations 329, 349 and 666, which add to the taunt, came on 2026-12-21
("What the Tank's mutations add").

**The two engines.** `tools/diff_core.py` agrees on all 192 winners, with a mean
tick error of 0.22% and a mean damage error of 0.22%, as before.

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.332 | 4.312 | -0.020 [-0.035, -0.004] |
| install, on | 4.713 | 4.668 | -0.045 [-0.065, -0.025] |
| live, on | 5.140 | 5.075 | -0.065 [-0.094, -0.036] |

The probable reason is the group: a squad with one or two Tanks no longer gets
the armour, nor do three that stand apart. This was not measured on its own.

## No experience for sale during a run (2026-12-18)

The sim sold `ExperienceAmount` (400) for `ExperienceCost` (1 gold) in every item
shop, and the heuristic bought it whenever a human was under level 5. The game
does not sell it during a run. `V_ShopExperienceItem.get_EnableCondition`
(0x180606d80) is `session.mode == "Default" && session.result == "Win"`: the item
shows only after a won run, in the preparation for King of the Hill.

`buy_exp` is gone from `legal_actions`, `apply` and the heuristic. The
environment keeps its index, never legal, so the action space does not move
before the batch boundary. Experience now comes only from the enemies a fight
kills.

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.312 | 4.041 | -0.271 [-0.336, -0.205] |
| install, on | 4.668 | 4.446 | -0.222 [-0.294, -0.150] |
| live, on | 5.075 | 4.901 | -0.175 [-0.271, -0.078] |

Runs that hit the environment's 400-step cap fell from 7, 18 and 117 to 0, 1 and
16. A purchase was one step for one gold, so a full purse took many steps to
spend; most of the capped runs were the heuristic buying experience.

## Health follows its maximum (2026-12-18)

The game keeps a unit's share of its health when its maximum changes.
`CS_Units.AddStat` and `RemoveStat` (a flat bonus, 0x180529d80 and 0x18052a190)
and `RecalculateStatMult` (a percentage, after `AddStatMult` or
`RemoveStatMult`, 0x18052b120) read health / totalMaxHealth first, change the
bonus, then set health to totalMaxHealth times that share. Mana goes the same
way. Their only callers are `C_StatBonusStatus.ApplyStatus` and `RemoveStatus`,
and the Health and Mana bonus and aura statuses all derive from
`C_StatBonusStatus`. A change of value (`OnValueChanged`) is a RemoveStatus and
then an ApplyStatus. At the end of a fight `C_Status.AfterFight` disposes every
status whose `StatusScope` is not Permanent, and `Dispose` reaches RemoveStatus
through `Deactivate`, so a bonus still running leaves the same way.
`CS_Units.LevelUp` keeps the share too, as `Human.hp` already assumed.

The sim raised the maximum only. A unit given +200 Health gained room to be
healed into, and the run layer measured what a survivor walked out with against
its own health, so one healed into a running bonus walked out at full.

Both engines now keep the share (`Agent.follow_max`, the same name in the core)
when a Health buff lands (`add_stat_buff`), when it runs out, when Compensation
replaces its value, and when the fight ends (`Battle.end_buffs`,
`Sim::end_buffs`, after a MegaNovice splits). The health the core hands back is
against the unit's own maximum, and `_after_fight` stores `hp / max_hp`. A
MegaNovice's split takes its running Health buffs back out, as
`afterFightHealth` does: max(1, (health / healthMult - healthBonus) / count).

**The three mutations.** 353 (BuffOnDeath: when a unit dies, every living
teammate gets +200 Health for 200 s) and 326 (CSLinkStatBonus: the Cultists in a
Monk's spirit link get +200% Health for as long as the link lasts) both go
through `add_stat_buff`. 677 (BuffOnDeath, +500 Health) is in
`DB/Mutations.json`, but the Default chip replaces that list with
`MutationsDefaultSpecial.json`, which does not have it, so a Default run never
meets it; the Hard chip's list has it. It would take the same path. No status
the sim models changes maximum mana.

**Left out.** The grid's summon bonus is built into a MegaNovice's maximum and
stays in at the split (`break_apart_keeps_summon_bonus` in `sim/assumptions.py`).
How several bonuses on the maximum combine was corrected on 2026-12-21 ("How
bonuses on one stat combine").

**The two engines.** `tools/diff_core.py` agrees on all 192 winners, with a mean
tick error of 0.22% and a mean damage error of 0.22%, as before; no row moved.
`tools/validate_sim.py` now runs 353 and 326 in both engines with the buff
landing. Winners and ticks agree on every seed, and each unit's health to within
2e-5.

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.041 | 4.065 | +0.023 [+0.013, +0.033] |
| install, on | 4.446 | 4.455 | +0.009 [+0.002, +0.016] |
| live, on | 4.901 | 4.914 | +0.013 [+0.003, +0.023] |

The probable reason is 353: a unit at full health given its +200 now gains the
200 hit points. This was not measured on its own.

## What the Tank's mutations add (2026-12-21)

Three mutations of the Default shops (levels 5 to 12, 349 from level 9) were
offered and did nothing. Read in `GameAssembly.dll`, and now in both engines. The
Arcade tables use the IDs 329 and 349 for other mutations, so the sim goes by the
Name.

| ID | Name | in the game | install | live |
|---|---|---|---|---|
| 329 | CSTankTauntedStat | Right in the Heart | -2% Health | same |
| 349 | ManaBurnTaunt | Despiritualization | 40 mana an attack | 20 |
| 666 | MasterTaunt | Mass Taunt | +70 s cooldown a use | +100 s |

**329 and 349** (`C_CSTankMutation.OnTaunt`) act on every enemy the cast reached,
for as long as the taunt. That includes one whose StatusEvasion turned the taunt
away. A unit holds one status per mutation: another taunt, from any Tank, only
raises its time left. The status does not end with the Tank that caused it.

- **329** takes 2% of the maximum health, and health keeps its share of it. The
  status is Negative. `C_Status.Activate` asks for the confirmation before it
  looks for a status to prolong, so StatusEvasion rolls every time.
- **349** puts a price on the default attack, paid as the swing starts
  (`ApplyManaCost`, never below 0). `NC-DefaultAttack` has no mana test, so a unit
  with no mana still attacks. What it loses is mana for its skills. The status
  qualifies as nothing, so StatusEvasion does not meet it.

**666** (`C_MasterTauntMutation`) changes the class skill itself:

- **The room.** An enemy within 1000 is enough for the cast, and the taunt reaches
  1020, against 70 and 90.
- **The group.** All the Tanks that are ready cast together, from three up,
  wherever they stand. Still only the first to finish does anything.
- **The cooldown.** Each use in a fight adds 70 s to it (30, 100, 170), for every
  Tank of the side. All of them, also one that took no part, go on from the time
  the caster has counted. CooldownReduction (214) scales the step as well.
- **The duration.** One second more for each 13 Tanks in the squad. It is worked
  out from the table again, so CSTauntTime (328) adds nothing beside it.
- **MultiCast** does not roll for it (`ignoreMulticast`).

The row's `durationMult` and `cooldownMult` are read by no code.

**Left out.** A Tank stopped after the caster's skill landed and before its own
did gets its cooldown back, as with any cast that is stopped. The game's group may
keep it.

**The two engines.** `tools/validate_sim.py` runs each of the three in short
fights: both engines agree on the winner, the tick and every unit's health.
`tools/diff_core.py` has a row for each and agrees on all 192 winners, with a mean
tick error of 0.22% and a mean damage error of 0.22%, as before. Its small squads
seldom get three Tanks to cast, so the short fights are the sharper test.

On the heuristic, 2400 paired seeds from 40000:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.065 | 4.065 | +0.000 [+0.000, +0.000] |
| install, on | 4.455 | 4.453 | -0.002 [-0.006, +0.001] |
| live, on | 4.914 | 4.913 | -0.001 [-0.002, +0.000] |

The levels do not move measurably, because the heuristic hardly meets them: 3, 10
and 8 of the 2400 runs held one. `tools/paired_levels.py` is the script behind
these tables, kept in the repository from here on.

## How bonuses on one stat combine (2026-12-21)

The sim added the percentages on a stat together and put the flat bonuses in
after them. The game does neither. Read in `GameAssembly.dll`, and now in both
engines:

    total = (base + every flat bonus) * (1 + a/100) * (1 + b/100) * ...

`CS_Units.AddStat` (0x180529d80) keeps one sum of the flat bonuses for each stat.
`AddStatMult` (0x18052a5b0) keeps a list of the percentages, and
`RecalculateStatMult` (0x18052b120) multiplies the whole list each time one
lands or leaves. A permanent mutation, a class aura and a five-second buff are
all entries of the same list, so the order they came in does not matter, and a
flat bonus is scaled by every percentage. Hunger is a factor over the flat
bonuses too, as the panels of the recorded run showed.

| stat | total |
|---|---|
| Damage | (damage + flat) * mult, then the critical hit |
| Armor | (armor + flat) * mult |
| Health | the same, never below 1 |
| Mana, Speed | the same |
| AttackSpeed | attack speed * mult; a flat bonus does nothing |
| Resistance | each percentage takes its share of what is left, up to 1; a flat bonus does nothing |

No shipped row has a flat bonus on AttackSpeed or Resistance.

Four more things came out of the same reading.

- **Armour and resistance have no floor.** The sim stopped both at 0. In the game,
  armour below 0 adds to a physical hit and resistance below 0 multiplies a
  magical one. Mutation 321 (-50 armour on each hit, for 5 s) adds 49 damage to
  every physical hit on a unit with 1 armour, and it did almost nothing here.
  Mutation 322 (-50% resistance) makes a unit with none take half as much magic
  damage again.
- **FurySwipe is damage.** `C_FurySwipeSkill.Addon.OnApply` (0x18099be30) adds the
  row's `amount` to the attacker's flat damage bonus, until the fight ends. The
  sim added it to attack speed, as a percentage. It counts the unit's physical
  hits that are not Secondary, and the hit that adds it is not raised by it. The
  Monk's mutation (267, 12 a hit), the FurySwiper (20), the Claw (5) and FireHead2
  (15) have it. A unit with two sources adds both.
- **BattleFury can start again.** The escalation multiplies `damageMult` in
  place, 1.1 every 2 s from 120 s on. `RecalculateStatMult` writes that number
  anew from the list, so a percentage on Damage that lands, ends or changes puts
  the escalation back to 1. The tower's cast does it, and Compensation (374).
- **A percentage of a permanent kind reaches later flat bonuses.** A
  unit's spec now carries the product of its permanent percentages
  (`UnitSpec.mults`; four more columns in the core's spec row), so a flat buff in
  the fight is scaled by them.

**Left out.** `C_AbsorbingSummonCSGroup.OnSummoned` sums the absorbed Novices' raw
damage and armour, without their bonuses, and the MegaNovice then has whatever
bonuses apply to it. The sim sums the Novices' totals and gives the
MegaNovice only the grid's summon bonus. The two agree for a percentage that reaches
both, and part for one that only Novices get.

**The two engines.** `tools/diff_core.py` agrees on all 192 winners (mean tick
error 0.11%, mean damage error 0.22%) and on 16 of 16 in every row of the
mechanics tables. `tests/test_stats.py` has the arithmetic, and
`tools/validate_sim.py` has the hits, FurySwipe, the restart of BattleFury and
the engines exact on each. One fight still parts them, as it did before this
change: three Scientists and a Swordsman on a foe that does not die, 198 s long.
Winner and length agree on the four seeds tried, and the damage is up to 1.4%
apart (up to 3.5% on the old code). The escalation has multiplied each swing by
15 or more by then, so one swing at a slightly different moment shows.

## A cast on a bonus that still runs (2026-12-22)

Multiplying the percentages made the enemy Samurai far stronger: it casts +150%
attack speed whenever it has the mana, the sim added a copy each time, and two
copies are x6.25 where the old sum gave x4. In the game there is never a second
copy. Every skill that puts a status on a unit asks `IC_Status.GetStatus(unit,
reference)` first, and the reference is the skill or the mutation that caused it.

| skill | with its status still running |
|---|---|
| StatBonusCast (the Samurai) | not ready to cast, so the mana is kept (`ReadyToAct` 0x1808cc9c0) |
| Tank, TankWithBlock | the same status, prolonged (`C_TankSkill.Interact` 0x180bc4810) |
| ReduceStatAround (ArmorReducer, Slower) | one status per target and caster, prolonged (0x180a5b610) |
| SciCast (the SciTower) | the target keeps the stat it has, only the time goes up (0x1808c4210) |
| Untouchable, StickyBlood, CSLinkStatBonus | prolonged |
| BuffAttack, BuffOnCasted, BuffOnDeath | the row's `stackBehaviour`, as before |

The ArmorReducer changes most: -75 armour for 30 s, cast every 4 s, went on
growing until the target died. Now it is -75 for each ArmorReducer.

**One mutation is one source.** The passives pass `sourceMutation`, or the skill
itself when there is none (`M_PassiveSkill.get_sourceMutation`). A mutation is one
object for the whole side, so every unit that carries it shares the status on a
target: two Warriors with mutation 226 slow an enemy by 30% once. The sim had one
status for each unit. A skill of the unit's own still counts for each unit
(`Battle.passive_key`, `cast_key`, and the same keys in the core).

**A refresh can be turned away.** `C_Status.Activate` (0x180bb9a80) asks for the
confirmation before it looks at the time, so StatusEvasion rolls for a status that
is prolonged too, and a running one that is turned away stays as it was. A Tank
whose own status is turned away taunts nobody.

**Three casts need no target.** `ReadyToAct` of StatBonusCast, SciCast and
ReduceStatAround does not look for an enemy, so they are cast as soon as the mana
is there, also while the unit is still walking. The sim waited for an enemy in
range.

`tools/validate_sim.py` ("a cast on a bonus that still runs") counts the statuses
each unit holds and runs eight of these fights in both engines, tick for tick.

On the heuristic, 2400 paired seeds from 40000, for the two sections together:

| data, grid | before | after | difference |
|---|---|---|---|
| install, off | 4.065 | 3.975 | -0.090 [-0.133, -0.046] |
| install, on | 4.453 | 4.431 | -0.022 [-0.068, +0.024] |
| live, on | 4.913 | 4.898 | -0.015 [-0.072, +0.042] |

The arithmetic alone read 3.817, 4.302 and 4.889. The stacking rule gives back
+0.158 [+0.123, +0.192], +0.129 [+0.088, +0.171] and +0.009 [-0.039, +0.058] of
that. With the arithmetic alone, putting FurySwipe back on attack speed read
3.917 with the grid off, so 0.100 of that loss was FurySwipe's.

**Left out.** Mutation 323 (StatBonusCast, +9999 armour for 3 s) spends its mana
and does nothing in either engine, because `make_buff_self` only knows
AttackSpeed.

## A summoned unit takes time to appear (2026-12-22)

A summon acted from its first tick. In the game it has the Spawning trait while
its `spawn` clip plays, and its tree does nothing until the clip ends
(`V_UnitAnimator.PlaySpawn`, `M_Unit.animEndTime`). The clip is "resurrection"
for a Zombie and "attack" for a unit without a spawn clip. The lengths are in
`data/extracted/attacks.json` (`sim.attacks.spawn_time`):

| unit | seconds |
|---|---|
| SciTower | 3.17 |
| Claw | 1.82 |
| MiniTurret | 1.66 |
| SpiderSummon | 1.17 |
| Zombie | 0.92 |
| Fish | 0.68 |
| Leech | 0.42 |
| CatBot | 0.39 |
| MegaNovice, a summoned Novice | 0.36 |
| Tentacle | 0.25 |
| Rat | 0, it has no clip |

* While it appears a unit can be hit and can take statuses. It does not act or
  move. A push does not move it and is dropped when the clip ends.
* `EndSpawn` sets `M_Unit.tick`, so the unit acts on the tick its spawn ends.
* CastSpeed (218) divides the time: a SciTower takes 159 ticks, 40 with it. Only
  the summons of a class skill read `castSpeed`.
* What a unit turns into when it dies (TransformAfterDeath) is there at once, where the dead one
  fell ("The push of a unit that comes out", below).

The core also waited one tick too many after a skill without a recovery clip.
That is fixed, and the summoning fights now match tick for tick.

`tools/validate_sim.py` has the checks ("a summoned unit takes time to appear").

**Left out.** The Novices do not walk to the pool of the Novicator. The MegaNovice
has three attack clips and the game draws one (0.29, 0.36 or 0.40 s); the sim takes
0.36.

## The Medic walks to whom it heals (2026-12-22)

The heal was gated on an enemy in the Medic's attack range and then went to the
lowest health anywhere. The game gives it a tree of its own, `NC-HealCSkill`,
which stands above the attack:

* **Whom.** An ally that is alive and below its maximum, and never the Medic
  itself. The heal keeps its target while that one is hurt and in range.
  Otherwise it takes the nearest hurt ally, if in range. The range is 24 between
  the bodies, and 80 with CSRange (233).
* **Walking.** With the mana and nobody in range, the Medic walks to the hurt ally
  with the cheapest path, as a unit walks to an enemy, with a new search every 0.4
  to 0.6 s. Each action has its own time for the next search and `OnStop` clears
  it, so a Medic that turns from the heal to the attack or back searches at once.
* **Waiting.** In range it stops and waits out the cooldown there without
  attacking. If it was still running it casts at once, whatever the cooldown.
* **The attack.** It attacks when nobody is hurt or the mana is short. Walking to
  an ally and waiting for the cooldown both break off a swing.
* **No way.** The answer to a search comes a frame later, and the leaf runs until
  then. So a Medic with no way to the hurt ally asks on every second tick, starts
  its attack on the ticks between, and breaks it off with the next question. It
  neither heals nor lands an attack. This did not come up in about 110 ordinary
  fights; the check builds it with a wall of 24 guns.
* **The cast** goes on if the ally walks off or is whole by then
  (`IsStillApplicable`). If the ally dies the cast stops, and costs neither mana
  nor cooldown.
* **What is left over** (`Interact`) goes to the hurt ally with the lowest health,
  at any distance, and on to the next while at least 1 is left. It stops if
  AntiHeal turned the heal into damage.

Both engines have it. `tools/validate_sim.py` ("the Medic walks to whom it heals")
checks each rule, and that the core matches tick for tick with one to four Medics
in small squads. In a crowd some fights still part between the engines, as often
as they do in the same squads without a Medic (5 of 27 with three Medics and five
shields, 8 of 40 without the Medics). That is the rounding in the walking.

Overheal (359) came on 2026-12-25 ("The Medic's three"). **Left out.** After a failed
search the game clears `isRunning`; the sim keeps it, as it does for the attack.

On the heuristic, 2400 paired seeds from 40000. "Spawn" is the section above, and
the last column is the two together:

| data, grid | before | spawn | heal | difference |
|---|---|---|---|---|
| install, off | 3.975 | 3.984 | 4.001 | +0.026 [+0.003, +0.049] |
| install, on | 4.431 | 4.412 | 4.420 | -0.011 [-0.041, +0.020] |
| live, on | 4.898 | 4.910 | 4.939 | +0.041 [-0.006, +0.087] |

Each step alone is within the noise. No run held 218 or 233, which are quest
rewards the heuristic passes by, so these numbers say nothing about them.

## Three casters share one summon (2026-12-22)

Every Cultist had a Tentacle of its own and every Scientist a tower, and both were
free again after their cast. In the game three of them make one, and it keeps them
busy. `C_CultistCSGroup` and `C_ScientistCSGroup` both use a
`CircleStrategy<SummonSubgroup>` with `unitsRequired` 3, and the two classes have
trees of their own, `NC-CultistCSkill` and `NC-ScientistCSkill`, above the attack.

* **Groups.** Every tick, those of a side that could cast (alive, not stunned or
  silenced, off cooldown, with the mana) are split into threes, near ones together.
  One or two do nothing, five make one group and six make two.
* **The circle.** Its middle is the mean of the three. If that is within 24 of a
  wall or 48 of another circle's middle, it moves to the nearest free cell of 12.
  The places are 24 from the middle and 120 degrees apart. The first of twelve
  rotations with all three places free is taken, then a smaller circle, down to 12.
  Each member gets the place that makes the longest walk of the three shortest.
* **Walking.** They walk to their places, which breaks off an attack, and wait there.
  A unit walks through the others on the last 12, and when it takes more than 2.5
  times as long as the way should (at least 1 s).
* **The cast** starts once all three can act and are within 7 of their places. All
  three pay the mana and start their cooldown at that moment. Until then a circle
  whose member dies or loses the mana is called off, and nobody has paid.
* **Scientists.** The tower starts to appear as the cast starts, and they cast until
  it is there (3.17 s). While one of them is stunned or out of its place the tower
  stops appearing. If one dies before it is there, the tower is lost. A finished
  tower stays, and the three are free.
* **Cultists.** The Tentacle comes after their first clip (0.83 s) and they cast for
  as long as it lives, so they do not attack. When one of them dies the Tentacle
  dies too, and the others need 1.42 s (`cast-end`) before they do anything else.
* **After a stun or a push** a member walks back to its place and goes on casting. It
  does not pay again.
* A Tentacle is `Intangible`: nobody steers round it. It still holds the nodes it
  stands on, so paths go round it.

Both engines have it, and `tools/validate_sim.py` checks each rule ("three Cultists
or three Scientists share one summon"). Over 120 fights of 12 units against 8
the winners agree in all, and 106 are the same to the tick. Swordsmen alone are the
same to the tick in 32 of 40.

What the sim chooses for itself (how more than three are split, the nearest free
cell) is in `sim/assumptions.py`, `circles_are_the_tightest_threes`.

**Found on the way.** For SummonSimple (363 and 364) the game also fires the cast event
of every partner as the cast starts, and the whole group casts. The sim does so since
2026-12-25 ("A group that casts where it stands", at the end).

**What it does to the heuristic.** 2400 paired seeds from 40000, the mean level
reached, before and after:

| data, grid | before | after | difference |
| --- | --- | --- | --- |
| install, off | 4.001 | 3.874 | -0.128 [-0.146, -0.109] |
| install, on | 4.420 | 4.300 | -0.120 [-0.141, -0.098] |
| live, on | 4.932 | 4.719 | -0.212 [-0.248, -0.177] |

The heuristic buys without looking at the threes. In 800 of these runs it had a
Cultist in 10,801 fights with the grid off, and only one or two of them in 8,526 of
those, where they summon nothing now. For the Scientists it was 7,604 of 8,333. The runs
that never field either class are unchanged: 122 of 1,600, over the grid off and live
data.

## The Plant's Devour (2026-12-22)

`C_DevourSkill` with a tree of its own, `NC-DevourSkill`. The Plant (Skills.json row 3:
100 mana, 1 s cooldown) takes a unit in its mouth and bites it until it is dead. Until
now the sim had the row as unmodelled and the Plant only attacked.

* **Whom it takes.** The nearest enemy that is not Big and not swallowed already
  (`IsInvalidTarget`, 0x5ea200), within 12 of its body, measured from body to body. The 12
  is written into the code (`get_SkillRange`, 0x5e9e80); the Plant's own range has no part
  in it. Big is the trait of the class or of the item: the Tentacle, the SciTower, the
  MegaNovice, most large enemies, the Plant itself, and of the items only `octopus-claws`.
* **The cast.** `grab-start` (0.75 s), and as it ends the Plant pays the mana and the unit
  is in its mouth (`CommitCast`, 0x5ea510). Then `grab-end` (0.58 s), the first bite a
  second after that, and one bite a second. Each deals 8% of the unit's maximum health as
  Magical damage, so resistance counts. Once the unit is dead comes `cast-recovery`
  (0.25 s).
* **The swallowed unit** is Hidden and Disabled. It does nothing, nobody goes for it and no
  area reaches it. Its statuses, burns and cooldowns go on, and it counts for its side, so
  the fight is not over while it lives.
* **Letting go** (`OnAbort`, 0x5ea730). A stun, a push, a panic or its death stops the Plant.
  A Plant that lives puts the unit on the nearest free node, where the middle of the node is
  farther from every unit than the two bodies together. A Plant that dies leaves it where
  the Plant stood. The end of the fight frees it too.
* **The nearest free node** (`C_Grid.GetClosestCell`, 0x725800) goes by steps across and up
  and down added together, tries the diagonal ones first and the right before the left, and
  never tries the nodes straight above and below.

**A unit's own skill plays at its own speed.** `V_UnitAnimator.Play` (0x6d7120) squeezes a
pair of clips into the cooldown only when the action hands it the pair, as an
`IAnimationSequenceProvider`. The attacks and the class skills do, and of the units' active
skills only the healing channel. The others hand it one clip at a time (`C_ActiveSkill`). The sim squeezed those too. Besides Devour it changes these, whose clips are longer
than their cooldown:

| unit | skill | first clip and recovery | cooldown |
| --- | --- | --- | --- |
| Samurai, Samurai2 | StatBonusCast | 2.14 + 0.47 s | 0.1 s |
| Silencer | Silence | 2.0 + 0.65 s | 0.1 s |
| Necromancer | Animate | 0.83 + 0.83 s | 1 s |
| Specter, Specter2 | ManaBurn | 0.5 + 0.67 s | 1 s |
| CannedDude, CannedDude2 | ClusterBombing | 0.73 + 0.58 s | 1 s |
| Despot, DespotHard | DespotClap | 5.002 s in all | 5 s |

Both engines have both parts, and `tools/validate_sim.py` checks each rule ("the Plant's
Devour"). In 48 fights against Plants, and 5 with each of 55 items, the engines agree on
every winner and to the tick.

What the sim chooses for itself (a shot on its way to a swallowed unit, effects on a whole
side, the circles of three) is in `sim/assumptions.py`, `swallowed_unit_is_out_of_reach`.

**Found on the way, not changed.** The circles of three look for a free cell with the same
`GetClosestCell`, on cells of 12. The sim takes the nearest by the longer of the two
distances, ties by row and column, so a circle that has to move can end up on another cell.
And a Samurai against two or three broadswords ends at another tick in the two engines in 5
of 12 fights, as it did before this change.

**What it does to the heuristic.** 2400 paired seeds from 40000, the mean level reached:

| data, grid | before | after | difference |
| --- | --- | --- | --- |
| install, off | 3.874 | 3.894 | +0.020 [-0.002, +0.043] |
| install, on | 4.300 | 4.374 | +0.074 [+0.046, +0.102] |
| live, on | 4.719 | 4.815 | +0.096 [+0.062, +0.131] |

All of it comes from the skills that play at their own speed. With Devour alone the levels
are the same, and 4 of the 2400 runs on live data differ and none on the install's: the
heuristic seldom gets as far as a Plant.

## The LeechSummoner's leeches (2026-12-22)

Two skills that work together, `C_LeechSummonSkill` (Skills.json row 23) and
`C_CollectLeechesSkill` (row 26). Until now the first was an ordinary summon of one Leech,
which then fought, and the second was unmodelled.

* **The shot** (`Interact`, 0x477660). For 210 mana, with a cooldown of 5 s and the whole
  room in range, five leeches fly at five different enemies drawn at random. A unit that
  carries a leech already is passed over, and gets a second one only when nobody else is
  left. Fewer than five enemies means fewer leeches. They land after 0.4 s
  (`OnProjectileLanded`, 0x477b40).
* **The bite** (`M_LeechStatus`). 120 Magical damage in six parts over 3 s, credited to no
  unit. A leech that lands on a unit already bitten starts the 3 s over and adds one Leech.
  It is a Negative status, so Status Evasion can turn it away, and then nothing hatches.
* **Hatching.** When the bite ends, or its carrier dies, the Leeches come out where the
  carrier is, also when the LeechSummoner is dead by then.
* **A Leech** is Invulnerable, Temporary, CantMove and CantAttack: a body in the way.
* **Eating.** With more than 2000 health missing (half of what a Leech gives), the
  LeechSummoner walks to the nearest Leech in a straight line, through everybody, and eats
  it from 8 away for 4000 health. It costs no mana. The search repeats every 5 s. Silence
  and a taunt do not stop it, because only `IsEnoughMana` refuses those and this tree never
  asks it. Under AntiHeal the 4000 turn into Magical damage.

**A side with only Temporary units left has lost** (`C_Team.CheckDeath`, 0x876e10). The sim
kept a fight going for as long as anything lived. Temporary are the Leeches, what the class
skills summon (the Tentacle, the SciTower, the CatBot and the Fish), and what a unit's own
skill summons on the player's side only (`C_SummonSkill`, 0xbbf300), so an enemy
Necromancer's Zombies fight on without it. The MegaNovice is not, and neither is what a unit
turns into as it dies.

Both engines have both parts, and `tools/validate_sim.py` checks each rule ("the
LeechSummoner's leeches"). What the sim chooses for itself is in `sim/assumptions.py`,
`leeches_only_stand_and_wait`.

**The two engines.** In 25 fights of the checks and 27 more against the packs with a
LeechSummoner they end on the same tick. In mixed packs with a Necromancer or a
SpiderSummoner a few fights do not (3 of 17, always with the same winner), and the old code
does the same (3 of 11). Those three were followed: the engines agree for 426, 981 and 1139
ticks with leeches landing and hatching, and then one hit of 45 to 200, which is no bite,
lands in one of them and not in the other. A pack of
SpiderSummoners alone differs most, 6 fights of 8, and the four that were run on the old
code differ there by the same ticks. Not looked into further.

**What it does to the heuristic.** 2400 paired seeds from 40000, the mean level reached:

| data, grid | before | after | runs that differ |
| --- | --- | --- | --- |
| install, off | 3.894 | 3.894 | 0 |
| install, on | 4.374 | 4.375 | 1 |
| live, on | 4.815 | 4.815 | 7, all on the same level |

The heuristic meets a LeechSummoner only from level 9 on. With the Temporary rule alone no
run changes at all.

## Swoop, the SwoopBird's dive (2026-12-22)

`C_SwoopSkill` (Skills.json row 64: 20 mana, 5 s cooldown, 301 Magical damage, `speedMult`
2), with a tree of its own, `NC-SwoopSkill`. Until now it was unmodelled and the bird only
pecked. Its clips are `swoop-in` (0.64 s), `swoop` (a loop of 0.27 s) and `swoop-out`
(0.84 s, with one event at 0.42 s).

* **The target** (`ReadyToAct`, 0x58c8a0). Any living enemy at any distance, drawn at random
  (`TakeRandomTarget`). When it dies on the way the bird draws another, until it has been
  near one. After that a dead target ends the cast.
* **Paying.** Mana and cooldown go at the start (`CastCommitPoint` 2, 0x58cc00).
* **The flight** (`OnChanneling`, 0x58cd20). Straight at the target from the first tick,
  through everybody, at twice the unit's speed (200 a second), and at twice that once the
  first clip has 0.25 s left or less.
* **Near** is 60 or less between the centres. The last clip starts there and strikes at its
  event, 0.42 s later.
* **The landing** (`OnFinishing`, 0x58d320) starts when the first clip has ended and the
  bird is near. It covers what is left between the two bodies at the speed that ends it
  on the tick of the strike.
* **A target closer than about 150 at the start** is near before the first clip is over. The
  bird strikes from where it is after 0.42 s, and at 0.84 s the last clip plays again with
  the landing and a second strike, if the target lives and is still within 60. So a unit
  with more than 301 health takes two.
* **In the air** the bird is Invulnerable (from the start until the cast ends, also when a
  stun, a push or its death ends it). `CS_Damage.InflictDamage` (0x523cc0) sets the damage to
  0, nothing can go for it, and a shot that reaches it does nothing
  (`V_Projectile.DamageTarget`, 0x78da90). What does not ask for that trait still reaches it:
  the Medic's heal, SpiritLink (without its share of the damage), the Tank's taunt, a push
  from KnockbackDamage, StickyBlood, BuffOnDeath, Revenge and the AoeRanger's burn, which
  stays on it and hurts once it is down.

In the code `Agent.aloft` is that trait. `alive` leaves such a unit out and `present` keeps it.
Both engines have the skill and `tools/validate_sim.py` checks each rule. What the sim
chooses for itself is in `sim/assumptions.py`, `swoop_picks_among_everybody`.

**The two engines.** In 278 fights with SwoopBirds (mixed packs, mutations, birds on either
side) they agree on every winner and 12 end on another tick. On the 184 of them that were
also run on the old code it was 7, and is 11 now. Nine of the 12 were followed: seven
part while units walk in a crowd, and two where one engine has 0.00002 health left on a
unit and the other has none.

**What it changes.** Against a squad of broadswords, crossbows and shields without
mutations, 200 fights each:

| level 1 birds, squad | squad wins before | after | units left before | after |
| --- | --- | --- | --- | --- |
| 1, 12 | 100% | 96% | 8.4 | 5.7 |
| 2, 18 | 100% | 92% | 12.3 | 8.7 |
| 3, 24 | 100% | 78% | 14.1 | 8.0 |

The heuristic meets a SwoopBird only from level 9 on, so its level stays. 2400 paired seeds
from 40000:

| data, grid | before | after | runs that differ |
| --- | --- | --- | --- |
| install, off | 3.894 | 3.894 | 0 |
| install, on | 4.375 | 4.374 | 1 |
| live, on | 4.815 | 4.815 | 4 |

## Panic and NC-Fear (2026-12-22)

`C_PanicSkill` (Skills.json rows 68, the Rat, and 116, PoringSmall2; mutation 5 for the
Novice) frightens **its own unit**. The sim had it the other way round and froze the unit's
target for the rest of the fight. And a frightened unit runs, which the sim left out for
every fear, the one from hits (mutations 14 and 315) included.

| | cooldown | mana | duration | `triggerRadius` | `tauntRadius` | `speedBonus` | `mechanic` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rat | 0 | 0 | 99999 s | | | 50% | |
| PoringSmall2 | 0 | 0 | 99999 s | 45 | 80 | 50% | true |
| Novice (5) | 12 s | 20 (10 live) | 7 s | 45 | 80 | 40% | true |

**The cast.**

* `ReadyToAct` (0x6682c0): an enemy within `triggerRadius`, or at once when there is none.
* The tree, `NC-PanicSkill`, plays both clips and never asks whether the cast still applies.
* `Interact` (0x6684e0) puts one status on the caster, a fear and the speed together
  (`ConstructStatus`, 0x668980). Its type is that of both, Negative and Positive (`Qualify`,
  0x90a6a0), and with `mechanic` Mechanics too, so status evasion has one say over the two.
* With a `triggerRadius` it also taunts the enemies within `tauntRadius` for as long
  (0x668670). This is the Tank's status (`C_TauntedStatus`, 0x870940) without what the
  Tank's own cast does. A unit it lands on drops its target only if nobody else had it
  taunted and it was not after the caster already (`C_Action.AddPriorityTarget`, 0xa87400).

**The run** (`C_FearAction`, tree `NC-Fear`, priority 400: above every action, below a
stun and a push).

* Every 0.5 s it looks where to go (`SetTarget`, 0x70d890): along the line from the nearest
  enemy through the unit to the wall, and to the nearest node there that the unit's body
  fits on.
* If that place is within a body of the unit, across or down, it takes a corner: the one
  with the smallest angle to that line (`GetCorners`, 0x726170). Where others of its side
  cower, it takes the nearest node that is a body away from them (`GetFreePosition`,
  0x724c10).
* A new place is a new search at once. Otherwise it searches again every 0.4 to 0.6 s
  (`PanicFollowPath`, 0x75b380), and it stops within 3 of the place.
* Within a body of the place or the corner it is Catatonic: it stays there for the rest of
  the fear, whoever comes.
* The end of the fear (`FearRemove`, 0x70eae0) stops the walk, and the unit fights again.

So a Rat runs into a corner as the fight starts and waits there to be killed. It never
bites. A PoringSmall2 does the same once somebody is within 45, with everybody within 80
after it.

In the code it is `Battle.flee` and `Battle.refuge`, and `Sim::flee` and `Sim::refuge` in the
core. What the sim chooses for itself is in `sim/assumptions.py`,
`fear_runs_to_the_room_edge`. A frightened Cultist or Scientist in its place no longer keeps
its circle from casting: `IsSubgroupReady` asks for `CantAct`, which a fear does not set.

**The two engines** agree tick for tick with Rats, with one slime, with Novices that have
mutation 5 and with mutation 14. With a crowd after two slimes 7 fights of 48 end on another
tick. That is rounding: a nudge of 1e-7 to the units' first places changes the reference's
own result in 32 of the 48.

**What it changes.** 200 fights each, against a squad of broadswords, crossbows and shields:

| fight | squad wins before | after | units left before | after | seconds before | after |
| --- | --- | --- | --- | --- | --- | --- |
| 9 against 4 Rats | 100% | 100% | 9.0 | 9.0 | 3.8 | 5.6 |
| 12 against 4 Rats, 8 Mancracks | 100% | 100% | 11.7 | 12.0 | 7.6 | 9.3 |
| 15 against 2 PoringSmall2, 8 Mancracks | 100% | 100% | 14.1 | 14.8 | 15.5 | 19.6 |
| 6 with mutation 14 against 8 Mancracks | 99% | 99% | 4.5 | 4.6 | 12.7 | 12.8 |

2400 paired seeds from 40000. Of the runs that differ, 129, 170 and 191 end with mutation 5,
14 or 315 in hand. The others were not followed; the Rat quest gives the team a Rat.

| data, grid | before | after | | runs that differ |
| --- | --- | --- | --- | --- |
| install, off | 3.894 | 3.896 | +0.002 [-0.005, +0.009] | 166 |
| install, on | 4.374 | 4.376 | +0.003 [-0.008, +0.013] | 208 |
| live, on | 4.815 | 4.820 | +0.005 [-0.008, +0.017] | 236 |

## The toss (2026-12-22)

`C_TossSkill` lets a unit pick up another and throw it. Three rows use it: mutation 237, which
gives it to the Thrower, and Skills.json rows 35 (the Claw) and 58 (the SkeletonHand,
`C_SkeletonHandTossSkill`). None of them did anything in the sim until now.

| | cooldown | mana | range | picks up | throws it | damage |
| --- | --- | --- | --- | --- | --- | --- |
| Thrower (237) | 23 s | 50 (25 live) | 18 | an ally | at an enemy, `radius` 30 | the thrown unit's own |
| Claw | 6 s | 20 | 18 | an enemy | at a random place, `radius` 300 | none |
| SkeletonHand | 4 s | 30 | 24 | an enemy | through a portal | 446 |

**Whom it picks up** (`ReadyToAct`, 0x87faf0).

* A unit with the `Throwable` attribute that nothing keeps from being touched and that is
  not being pushed (0x87fc90). A thrower never takes itself.
* It keeps the target it has while that one is in range and not Disabled (0x87fe50).
  Otherwise it takes the nearest, if that one is in range: 18 plus both bodies, so 34 for
  two units of size 1. It does not walk to anybody.
* The mana is held at the start and paid as the unit leaves the hand, and the cooldown runs
  from the start. A throw that is broken off before that costs neither.

**The throw.**

* The unit is Disabled from the start of the cast. It stands there and can still be hit until
  the event of the thrower's `toss` clip (`OnTargetCaught`, 0x87cc70), 0.08 s in for the
  human avatars and 0.6 s for the Claw. From then on it is Hidden, Invulnerable and
  Intangible.
* Who it is thrown at is drawn at that event too, with the same chance for every enemy.
  Another is drawn if that one has died by the time the clip ends. The Claw draws a cell of
  the room's layout and a point in it (`GetRandomPosition`, 0x6e96f0), no farther than
  `radius` from itself.
* At the end of the clip (0.83 s, or 0.59 s with a pretzel or a tuna) the unit leaves the hand, 10 across and 8 up from the
  thrower (`V_TossPoint`; 34 and 24 for the Claw), for where the enemy is at that moment.
* The flight is a knockback of the type Fly (`Interact`, 0x87e020). It starts at 400 and loses
  80000 / d a second over a distance d, so it stops there after d / 200 s. A wall stops it at
  once. A unit with a `fly-in` clip plays that first.
* Below 240 the unit comes down with its `fly-out` clip (0.82 s for a human) and touches the
  ground at the clip's event, 0.18 s in. From there it can be hit again. It gets up when the
  clip is over and it has stopped, in the nearest free place.

**The landing** (`AddonOnApply`, 0xa18a20). Only a throw at an enemy hurts anybody. 0.12 s after
the unit touches the ground, every enemy within `radius` plus its own whole body takes the
thrown unit's attack damage, as Magical damage and without a crit. BattleFury raises it.

**The SkeletonHand's portal.** The unit is gone for 0.2 s and comes out at the other end of the
room, 45% of its width from the middle and at a random height. It takes 446 Magical damage
there and lies on the ground for its `fly-out` clip, or for 0.5 s if that is longer.

In the code `Agent.toss` is the throw a unit is making and `Agent.thrown` the one it is the
unit of. `Battle.catch`, `launch`, `fly_on`, `land` and `drop` are its steps. What the sim
chooses for itself is in `sim/assumptions.py`, `thrown_unit_is_in_nobodys_way`.

**The two engines.** In 1320 fights with and without a toss (mixed packs, other mutations, both
Skills.json rows) they agree on every winner. 29 end on another tick: 12 of the 600 with
mutation 237 and 17 of the 720 without it.

**What it changes.** 200 fights each, against level 1 units. The squads without Throwers are
broadswords, crossbows and shields.

| fight | squad wins before | after | units left before | after |
| --- | --- | --- | --- | --- |
| 6, 2 of them Throwers with 237, against 8 Mancracks | 100% | 100% | 4.4 | 4.7 |
| 8, 4 of them Throwers with 237, against 12 Mancracks | 100% | 100% | 7.7 | 7.7 |
| 12, 6 of them Throwers with 237, against 6 FurySwipers and 8 Mancracks | 100% | 99.5% | 11.0 | 10.3 |
| 12 against a Claw | 100% | 100% | 10.3 | 11.4 |
| 18 against a Claw | 100% | 100% | 17.2 | 17.7 |
| 12 against a SkeletonHand | 14% | 6% | 0.4 | 0.2 |
| 18 against a SkeletonHand | 100% | 100% | 15.1 | 15.0 |

A thrown unit lands in the middle of the enemies, which costs a squad units against
FurySwipers. A Claw that throws is not hitting anybody in the meantime.

The heuristic's levels stay at 3.896, 4.376 and 4.820: none of 7200 paired runs (2400 seeds
from 40000 in each condition) differs. Mutation 237 is not sold in the mutation shop. It is a
reward of the Flight quest, which comes from level 10 on, and no run ended with it. The Claw
stands beside the Despot in the last boss's pack, and no pack of the Default rules has a
SkeletonHand.

## Selling from the stash (2026-12-23)

The items panel has a bin (`V_ItemBin.OnLeftDrop`), and an item dropped on it goes to
`C_Items.SellItem`.

* It pays `Ceil(cost * 0.5)`. The function at 0x1802d31d0 rounds up. The sim read it
  as rounding to the nearest until now, and so charged too little when a revival takes
  back an item that is gone (`C_GetItemBackMutation.OnUnitInserted`), which uses the same
  function. That is fixed too.
* `cost` is what was paid. An item bought on SALE sells for half its SALE price, and it
  keeps that cost in a human's hands and back in the stash. An item nobody bought, from
  a dialog or a quest, has the cost in its row.
* It refuses an item that cost less than 1 and one marked `neverGiven`, which are the
  quest props.
* It asks nothing about the room, so an item can be sold anywhere. Only an item in the
  stash can be sold. What a human holds stays with it.

In the sim this is `RunState.sale_price` and the action `("sell_item", k)`. A run is
stranded only when the gold from selling everything would not buy a food pack or a human
where the squad stands, or a pack in a food shop it can teleport to. The tests are in
`tests/test_selling.py`. The other place that rounds this way, `C_ItemLuckMutation`, is
not in the sim.

## SuperPunch, and what a cast gives back (2026-12-23)

**212 SuperPunch** is offered from level 1 to six classes (`forClasses`). Live: cooldown 5,
10 mana, times 3. Install: cooldown 5, 20 mana, times 2.

* It is an active skill without a tree. `C_SuperPunchSkill.Update` (0x1805892b0) casts it as
  soon as it can, whatever else the unit is doing. It needs the time, the mana and none of
  the traits in `CantCast` (silence, panic, a taunt). A stun is not one of them, and
  `C_Unit.Update` goes on updating the actions of a stunned unit.
* The cast is a status that multiplies the unit's `damageMult` (`ApplyStatus` 0x180589ac0,
  `RemoveStatus` 0x180589be0, which divides). The time counts from the payment, and nothing
  is paid while the status is on.
* `OnDamageCreated` (0x180589740) removes it with the first damage the unit creates that is
  Physical and not Secondary. For these six classes that is the default attack: the class
  skills, the toss and Venom are Magical, and splash is Secondary. A shot carries its
  triple damage from the moment it leaves, and one that is evaded has used the charge up.
* It is a cast like any other, so BuffOnCasted and MultiCast answer to it, and
  CooldownReduction (214) shortens it.

In the sim it is `Punch` on the agent, `Battle._load_punch` and the start of `land_attack`.

**Three faults found on the way**, in both engines, all fixed:

* **MultiCast (301) repeated the effect as well as giving the cast back.**
  `C_MultiCastSkill.MakeFreeCast` (0x180656b60) returns the mana and rewrites the time
  counted, and does nothing else. The second cast is the unit's own, when its tree next
  gets there.
* **The Thrower's Bomb was Physical.** `C_BombCSkill.ExplodeAddon.GetDamage` (0x1805af620)
  asks for Magical damage, so resistance meets it and armour does not.
* **CooldownReduction (214) missed skills that a later mutation brought.** `Init`
  (0x1805da340) decorates the actions the unit has, and `DecorateSkill` (0x1805daf80) each
  one it gains afterwards, so the order the mutations were bought in does not matter.

**What it changes.** 2,400 paired runs from seed 40000 on the live data with the grid:

| runs | before | after | difference |
|---|---|---|---|
| all 2,400 | 6.537 | 6.560 | +0.023 [-0.026, +0.072] |
| 372 that ended with 212 | 6.728 | 6.898 | +0.169 [+0.028, +0.311] |
| 137 that ended with 301 | 7.080 | 7.182 | +0.102 [-0.165, +0.370] |
| 168 that ended with 214 | 7.065 | 6.988 | -0.077 [-0.296, +0.142] |

Of the runs 1,919 differ, because the Bomb is Magical in every fight a Thrower is in. Random
play scores 1.250 and the heuristic wins 31 runs of 2,400 (30 before).

## SwapAttack (2026-12-23)

Four rows give a class another attack. `C_SwapAttackSkill.UpdateUnitMeta` (0x18058aed0)
writes them into the unit's base numbers, and again at each level up, so every bonus comes
on top.

| ID | who | attack | range | offered |
|---|---|---|---|---|
| 229 | Tentacle | shoots a `dark-ball` | 130 (install 100) | from level 1 |
| 292 | Monk | the one it has | 25 | from level 3 |
| 276 | SciTower | a ray, `sci-tower-bolt`: 299 damage, 0.5 a second | 1000 | from level 5 |
| 288 | Shooter | a blow | 10 | never (a quest's) |

* The range is always written, in world units and not in points of Range. The damage and the
  attack speed only change if the row gives them, so the Tentacle keeps its own.
* `isRanged` moves nothing but the point the view shoots from. The unit's kind stays, so a
  Monk with 292 is still a melee unit for 294.
* `ReplaceDefaultAttack` changes the controller, and `InitAttackController` (0x18058b9e0)
  adds the time a ray is held (0.25 s) to the first clip. The unit plays the clips it has.
  The Tentacle has no other pair.
* 229 and 276 are of kind Summon. The squad holds no such unit, so they wait for the one that
  a Cultist or a Scientist brings, as the grid's summon bonuses do.
* A SciTower attacks nobody otherwise: `CantAttack`, which 276 takes away. In the sim its
  attack speed of 0 does that.

The projectiles by name are a new part of `data/extracted/attacks.json` (`shots`), so
`tools/extract_attacks.py` has to run once more on an older copy. In the sim it is
`mutations.swap_attack`: in `apply_to_specs` for the squad's own units, before any bonus, and
through `Agent.summon_swaps` for what they summon.

An offer for a Tentacle or a SciTower now counts the Cultists or the Scientists of the squad
as the units it touches. It read as touching nobody. SuperPunch and SwapAttack also set the
policy's bit for "attaches a passive", which SuperPunch had missed.

**What it changes.** 2,400 paired runs from seed 40000 on the live data with the grid:

| runs | before | after | difference |
|---|---|---|---|
| all 2,400 | 6.560 | 6.556 | -0.004 [-0.024, +0.016] |
| 69 that ended with 229 | 6.768 | 6.565 | -0.203 [-0.528, +0.122] |
| 29 that ended with 292 | 6.586 | 7.621 | +1.034 [+0.515, +1.554] |
| 9 that ended with 276 | 7.111 | 7.000 | -0.111 [-0.329, +0.107] |

Only 258 runs differ. The figure for 292 flatters it: it is on offer from level 3 on, so a run
has to last to hold it, and these are picked by what they held at the end.

## RubberProjectile and ChainLightning (2026-12-23)

Both use the game's `RubberBulletAddon`: a shot that has hit goes on to another unit with a
share of its damage.

| ID | who | bounces | share kept | returns to a unit it hit |
|---|---|---|---|---|
| 248 RubberProjectile | Shooter | 4 (install 3) | 0.4 | yes |
| 235 ChainLightning | Mage | 4 | 0.5 | no |

**The bounce** (`OnApply` 0x1807d4f40, `Reflect` 0x1807d5280):

* It goes to the nearest unit of the side it hit, centre to centre and at any distance. The
  unit it comes from is left out, and so is one in the air.
* The share is taken from the damage before armour and resistance, so each unit takes off its
  own. A crit is already in it. Under 1 damage the shot stops.
* A shot that is evaded or blocked does not go on. One whose target has died or left the
  ground does: `DamageTarget` (0x18078da90) skips the damage and the addon still runs, so the
  shot bounces from where the unit was.
* The copy is Reflected (`M_Damage.Clone`, 0x18041be30), and `OnDamageCreated` fires again for
  it. ModifyDamage (0x180654b30), PercentageDamage, HungerDamageBonus and LightningChance skip
  Reflected damage. Every other passive on the attack skips only Secondary damage, so a bounce
  can burn, stun or knock back like the shot.
* What ModifyDamage adds goes in once, before the first hit, and is scaled down with the rest.

**The plasma cannon** shoots a ray (`V_ProjectilePlasmaRay`), which hits after a set time
whatever the distance: 1 second, shorter when the attack plays faster. A copy starts at 0.75 of
that time, so every bounce takes a quarter of it.

**The Mage's lightning** (`ChainLightningDamage.ApplyDamage` 0x180975890, `SpawnProjectile`
0x180975900) no longer hits by itself. It makes such a ray on the spot where the target stands,
with its time already run, and that ray does the first hit and the bounces. So the first hit is
Magical and Reflected, and a new unit is hit about every quarter of a second. The row's class is
All, but only the Mage's class skill makes this lightning, so the offer counts Mages.

In the sim: `Agent.rebounds` and `Agent.chain`, `Battle._bounce`, and a ray's length in
`attacks.json` (`ray`, 1 second without the file).

Not modelled: `StatusDamageAddon` has a field that says whether a copy of the damage takes the
status along (`cloneable`), which may give a status by chance a second roll on the chain's first
hit. BlindingLightning sets it. The other mutations were not looked up.

Seen on the way, and changed on 2026-12-24 ("Dodge, Reflection and DyingDot"): what a Reflection
gives back and what a Dodge avoids.

**What it changes.** 2,400 paired runs from seed 40000 on the live data with the grid:

| runs | before | after | difference |
|---|---|---|---|
| all 2,400 | 6.556 | 6.567 | +0.011 [-0.001, +0.024] |
| 72 that ended with 248 | 6.681 | 6.819 | +0.139 [-0.162, +0.440] |
| 71 that ended with 235 | 7.014 | 7.268 | +0.254 [-0.032, +0.539] |

Only 118 runs differ, since few hold one of the two. Before, 14 and 10 did: the heuristic passes
over a mutation that does nothing when there is another. It wins 34 runs of 2,400 (32 before), and
random play still scores 1.250.

## Purification (2026-12-23)

**241 Purification** is offered from level 1 to the ten human classes. Live: 40 mana, cooldown 3.
Install: 45 mana, cooldown 3. With `clearNegative` true and `clearPositive` false, it ends every
Negative status on the unit and leaves the rest.

* It is an active skill without a tree, like SuperPunch. `Update` (0x1806a2830) casts it as soon as
  the unit has a status it can clear (`CheckStatus` 0x1806a2970), the time and the mana.
* Its own `IsEnoughMana` (0x180538b10) asks for the mana alone and not for the traits in `CantCast`,
  so a stun, a silence, a panic or a taunt does not stop it.
* `Purify` (0x1806a29d0) pays first and clears after. It is a cast like any other: BuffOnCasted and
  MultiCast answer to it, and CooldownReduction (214) shortens it.
* `C_Unit.Update` (0x1808896a0) goes through the actions, then the statuses, then the tree. A stun
  that lands between two turns of the unit is gone before its tree sees it, and a swing goes on.

What each status qualifies as:

| cleared (Negative) | stays |
|---|---|
| stun, silence, panic, hex, taunt, AntiHeal, damage over time with the leech bite, WatcherDisable, ExplodeAfterDeath, a StatBonus that lowers a stat | DyingDot and HealBotEmpty (Mechanics), the toll of a ManaBurnTaunt and the Cultists' link (Neutral), a StatBonus that only raises stats |

A cleared status ends the way it does when its time runs out (`Deactivate`). So a leech bite leaves
its Leeches, and a taunt takes the target with it (`C_TauntedStatus.RemoveStatus` 0x180870d90).

In the sim it is `Cleanse` and `Battle._purify`. `Agent.treeless` holds the skills without a tree in
the order the mutations came, which is the order they are paid for in.

**Mana that comes to a cost exactly.** A unit with 45 mana after several gains had
44.99999999999999 in the oracle and 45.0 in the core, so one cast and the other waited. Mana within
0.001 of the cost pays it, in both engines. "Two ties" below has the rest of it.

**What it changes.** 2,400 paired runs from seed 40000 on the live data with the grid:

| runs | before | after | difference |
|---|---|---|---|
| all 2,400 | 6.567 | 6.575 | +0.008 [-0.012, +0.027] |
| 519 that ended with 241 | 6.721 | 6.759 | +0.039 [-0.052, +0.129] |

Of the runs 360 differ. Random play scores 1.250 and the heuristic wins 35 runs of 2,400 (34
before).

## Revival (2026-12-23)

**246 Revival** goes to one class drawn at random (`Class` Random) and is offered from level 1.
Live: 60 mana, `healthValue` 20 with `percentage` true, cooldown 9999. The install asks for 120
mana, twice what a unit can hold, so there it never happens. With the live row a unit needs all of
its mana when it dies. In order:

1. **Death.** `NC-BaseUnit` runs ShouldDie, Die, WaitForAnimation and BecomeCorpse. `OnDead`
   (0x1806b4c00) keeps the mana and the maximum health of that moment. If the mana covers the cost,
   and the unit is not Resurrecting already, the revival is on and `reservedUnits` of the team goes
   up by one. This is a real death: what answers to one fires.
2. **Corpse.** `OnCorpse` (0x1806b4da0) comes when the death clip has ended. If the cooldown allows
   it, `RollbackDeath` (0x1806b4fa0) runs on the next frame: the unit is Resurrecting, the `revive`
   effect starts, and the cast is committed there. If not, the reserve is given back.
3. **Return.** The effect applies 1.8 s into its clip of 2.2 s. `Addon.OnApply` (0x180a5f0b0) gives
   the reserve back and calls `C_Team.Resurrect` (0x180a16a30), unless the team is gone by then.
   Health is `healthValue` percent of the maximum, or that many points, up to the maximum. Mana is
   what was kept less the cost. All other traits are cleared and the behaviour trees are loaded
   again. The unit then plays `fly-out` with a knockback of speed 30, acceleration -60 and no
   direction, which holds it for half a second.

**The death clip.** `AnimationSet.GetClipName` falls back to a `universal-` clip when a unit has no
clip of its own. Most humans have no `death`, and all ten variants of `universal-death` last 0.5 s.
The units that have one take its length: 1.86 s for the bot, 1.61 for the claw, 0.92 for the
canned-dude, 0.52 for the catbot (`death_time` in `sim/battle.py`). A human is back 2.3 s after it
fell.

**The end of a fight.** `C_Fight.SimulationStep` (0x180710b90) calls `CheckDeath(false)`, which reads
`reservedUnits`, so a side is not beaten while one of its units may come back. A unit that dies with
the mana and without the cooldown holds its side until its death clip ends. `CheckDeath(true)`, which
leaves the reserve out, is only called past a time limit (`_Fight` 0x1809960a0). When one side is
beaten, `_Fight` waits for the effects (`AreEffectsFinished` 0x180710ee0) and for the dead to be
corpses (`IsFightFinished` 0x180877860), so a unit of the winner that is coming back is there after
the fight.

Since the mana is written at the return, the mana MultiCast gives back is lost and the cooldown it
gives back is not.

**What the sim assumes** (`revived_unit_keeps_its_timers`, with its tests). `C_Unit.Die` removes no
status and the status loop has no test for the dead, so the timers run on while the unit is down.
Its cooldowns stand still, which is read and not assumed ("The start of a fight").
Bonuses, burns and an anti-heal with time left are still there at the return; a stun, a silence, a
panic and a taunt are over. BattleFury and DyingDot keep the beat they had. ResurrectionChance (245)
is tried first. `C_ResurrectionChanceSkill.TryResurrect` (0x1808c1600, `RollbackDeath` 0x1808c1990)
plays the same effect, and the sim still brings that unit back on the tick it dies. Two things are
left out: `C_Team.Resurrect` puts the unit at the front of its team's list, and one frame passes
between the corpse and the effect.

**Found on the way.** A burn kills a unit before its behaviour tree runs in the same tick, and the
tree then marked it as a corpse. In the oracle a unit that ResurrectionChance brought back after such
a death had health and was out of the fight. The core did not have the fault, and it plays the runs,
so no level measured before is affected.

**Checks.** 18 in `tools/validate_sim.py` and three assumption tests. In `tools/diff_core.py` the cost
is set to 30 mana, so that units do come back: 48 of 48 winners agree with no difference in length.
Against every enemy pack, 336 fights with 258 returns: the same winner in all, the same length in
327. Another fight that parts by one tick, eight Mancracks against a squad with Revival and 353, was
traced: moving its units by a millionth of a unit changes its length by up to 100 ticks in the oracle
alone, so it is rounding.

**Levels.** The heuristic over the same 2,400 seeds goes from 6.575 to 6.611 (+0.036 [+0.014,
+0.057]), with 39 runs won where there were 35. Over the 487 runs that ended with Revival on either
side it is +0.187 [+0.083, +0.291]. Random stays at 1.250.

## BeforeFightSummon (2026-12-23)

**249, 250 and 251** put one more unit on the squad's side as a fight starts: a MancrackConsumable
(offered at levels 1 to 4), a Zombie (5 to 8) and a TomatoConsumable (9 to 12), each at level 1. The
live rows and the install's are the same: `summonCount` 1, `summonTarget` RandomLayoutPlace,
`pushAway` true.

1. **When.** `C_BeforeFightSummonMutation` (`UpgradeInternal` 0x1805450f0) listens to `_beforeFight`.
   `OnFightBegin` (0x180545530) needs a team with units, and `OnFightBeginInternal` (0x1805456d0)
   casts an `M_SummonSkill` from the first unit of the team, with infinite range, once per
   `summonCount`. There is no mana cost, and a silence does not matter. Underdog listens to
   `_earlyBeforeFight`, which comes first, so it does not count the new unit. In the last boss's room
   the cast waits for the dialog to end (`WaitForDespotDialogToEnd` 0x1805ad2b0: half a second, then
   until `M_Fight.paused` is false).
2. **Where.** `DetermineTargetPlace` (0x180bc0c10) compares the room with a reference layout built in
   code (`CreateReferenceLayout` 0x18076e830), a square of 7 by 7 player cells. A room with that
   square and `type` 0 gives a random cell of the column nearest the enemy (`TryGetForwardPosition`
   0x1806e9fe0) and a random point in it. Any other room gives any player cell
   (`TryGetRandomPosition` 0x1806ea280). Whether a unit already stands there is not tested. The point
   is brought inside the walkable bounds, and one that had to move gets a random offset of up to 16
   on each axis. Of the 155 layouts that packs name, 154 are the standard square; the other is 666.
3. **Arrival.** The unit appears as any summon does. It can be hit from the start but does not
   act until its clip ends: 0.34 s for the two consumables, 0.92 s for the Zombie.
4. **Push.** `TeamExtensions.PushBack` (0x18062f3e0) goes over both teams and pushes every unit whose
   body the new one touches, at speed 70 with acceleration -150, about 17 units of distance. It
   overrides the attributes that keep a unit from being pushed. Sustain still shortens the push.
5. **After.** `DespawnTemporaryUnits` (0x1808775e0) removes it, and a side with nothing but temporary
   units left has lost.

**What the sim assumes** (`last_boss_speech_outlasts_the_summon`, with its test). The dialog is not in
the sim, so at the last boss the summon comes as the fight starts, like anywhere else.

**Where it is in the code.** `before_fight_summons` in `sim/mutations.py`, called by `RunState.fight`
after Underdog. The new unit is in the team list before the battle is built, already spawning, with
the pushed units already in their knockback. The core takes both states as two new passive rows.

**Found on the way.** `tools/audit_mutations.py` had flagged nothing since the change to how bonuses
combine: `apply_to_agents` copied each row's parameters, and a copy counts every key as read. It
works again, and none of the 10 rows it lists is new. Three unit skills also have `pushAway` true and
did not push in the sim: SpiderSummon (21) and LeechSummon (23), done on 2026-12-25 ("The push of a unit
that comes out", below), and Summon (106 and 141), which no unit has.

**Checks.** 23 in `tools/validate_sim.py` and one assumption test. In `tools/diff_core.py` 144 of
144 winners agree: 1v1 and 2v2 with no difference in length, 4v6 with up to 1.4%.
Against every enemy pack, 336 fights: the same winner in all, the same length in 321.

**Levels.** The heuristic over the same 2,400 seeds goes from 6.611 to 6.610 (-0.001 [-0.017,
+0.015]), with 37 runs won where there were 39. Of the runs 116 differ. Over the 121 that ended with
one of the three on either side it is -0.025 [-0.346, +0.296]. Random stays at 1.250.

## RandomDamage (2026-12-23)

Mutation 252, for every class: each time a unit casts a skill, one enemy anywhere in the room takes 50
Magical damage. The live row and the install's are the same.

1. **What counts as a cast.** `C_OnSkillCastedSkill` (`Init` 0x1808b5fa0, `OnSkillInserted`
   0x1808b6960) listens to every action the unit has or gains, except the default attack, the walk to
   an ally and the flight of a frightened unit. So a Medic's heal counts, and so do the skills
   that mutations add (SuperPunch, Purification, Revival). MultiCast and BuffOnCasted use the same event.
2. **Whom.** `C_RandomDamageSkill.OnSkillCasted` (0x1806a4520) takes the enemy team without the units
   that are dead, hidden, leaving, invulnerable or not drawn, and picks one, each as likely as the
   others. Distance does not matter, and a unit that is still appearing can be picked. There is no roll
   for a chance and no cost.
3. **When.** The damage comes with the event of the clip `random-damage`, at 0.04 s in all five of its
   variants, which is two ticks (`STRIKE_TIME`).
4. **The damage.** `Addon.OnApply` (0x18097d190) makes it Magical, from the caster, without a crit. It is
   not Secondary, so resistance, the caster's bonus to Magical damage and its on-attack passives all
   apply. It lands even if the caster has died in between. A target that has died takes nothing.

The prefab has a `minTimeBetween` of 0.1 s and a `maxSimultaneous` of 100. The code that creates the
effect reads neither (0x18075ff20, 0x180760810, 0x180760d60), so two casts at once are two strikes.

As with the other mutations of this kind, a unit summoned during a fight does not carry it in the sim.

**Where it is in the code.** `Battle.strike_random`, called by `fire_on_cast` in `sim/mutations.py`, and
the list `strikes`, which runs at the top of a tick after the landings. The core has the same two
under the same names.

**Checks.** 15 in `tools/validate_sim.py`. In `tools/diff_core.py` 48 of 48 winners agree with no
difference in length. Against every enemy pack, 336 fights: the same winner in all, the same length
in 329. With 20 enemies the engines drift apart in some fights, as often without the mutation as with it.

**Levels.** The heuristic over the same 2,400 seeds goes from 6.610 to 6.617 (+0.008 [-0.005,
+0.021]), with 39 runs won where there were 37. Of the runs 126 differ. Over the 136 that ended with it
on either side it is +0.140 [-0.093, +0.372]. Random stays at 1.250.

## MedicRetreat (2026-12-23)

Mutation 258, for Warrior, Tank, Shooter, Monk, Scientist, Thrower or Dodger. A unit that falls under
20% of its health leaves the fight and goes to the nearest Medic that can heal it. While it does, it
has a 35% chance to evade any damage. It goes back to the fight at 80%. The live row and the install's
are the same, and their `improveHealValue` is 0, so the class's ImprovedHeal status is never used.

1. **When it starts and ends.** `C_MedicRetreatMutation.CheckThreshold` (0x1808C2B10) runs at every
   change of the unit's health or its maximum, and before the fight (`BeforeFight` 0x1808C28F0). Under
   `statThreshold` (20%) the retreat is on. It stays on until the unit has `statLimit` (80%).
   Between the two it also ends when no Medic can heal. A unit whose retreat ended for that reason
   starts again at the next change of its health under 20%. Nothing tests for death, so a unit
   that comes back with Revival or ResurrectionChance is still retreating.
2. **To whom.** `IsInvalidTarget` (0x18064FE70) leaves the Medics of its own side whose class skill is
   the heal. `CanBeTargeted` (0x18064FF50) also wants the Medic alive, in the room, and with the mana
   for one heal. The unit keeps its Medic while that one can heal, and otherwise takes the nearest
   (`FindValidTarget` 0x180a84ce0).
3. **What it stops.** The skill is a branch of the unit's tree above the attack and the class skill, so
   it breaks off a swing. It has no mana cost or cooldown, and silence and taunts do not touch it.
   Stun, a push, fear and being thrown stand above it.
4. **The walk.** `FollowPath` (0x180554EC0) looks for a path every 0.4 to 0.6 s. The unit arrives when
   the two middles are less than 18 apart (`ReachedTarget` 0x180765BA0), and then stands there. The
   search itself counts the two bodies as well: a Medic that is within 18 plus both of them becomes the
   target and the unit gets no new path.
5. **The evasion.** `TryToEvadeDamage` (0x180650740) comes after every other evasion of the unit. It
   needs the retreat on and any living Medic on its side, with or without mana. It takes every damage
   that lacks the bits Heal, Mana and CantBeEvaded, so splash, burns, DyingDot, the share of
   a spirit link and what a Reflection gives back are all in.

**Where the sim differs.** A unit that has no path stands still. The game gives the actions below one
frame between two searches and breaks them off with the next, so none of them lands.

**Where it is in the code.** `Retreat`, `check_retreat`, `may_retreat`, `walk_to_medic` and `slips` in
`sim/battle.py`, with the conditions in `sim/bt_leaves.py`. The sim looks at the threshold when
something asks whether the unit retreats, if its health has changed since the last time. The core has the
same functions under the same names.

**Found on the way.** `C_DyingDotStatus.get_DamageType` (0x180323850) returns Direct, and both engines
treated the damage of DyingDot as Magical, so a unit with resistance lost too little to it after 180 s.
Changed on 2026-12-24 ("Dodge, Reflection and DyingDot").

**Checks.** 26 in `tools/validate_sim.py`, among them the share evaded for each kind of damage (34.8%)
and every class in both engines over about 26,000 ticks of retreating. In `tools/diff_core.py` 48 of 48
winners agree with no difference in length. Against every enemy pack, 336 fights: the same winner in
all, the same length in 329. Few of those get a unit under 20%, so 336 harder ones were added,
where 335 have the same winner and 284 the same length. Without the mutation it is 336 and 286. Four of
the recorded runs in `tests/golden/` changed, each at a shop that offers 258, and all of them play as
recorded when the row is switched off.

**Levels.** The heuristic over the same 2,400 seeds goes from 6.617 to 6.615 (-0.002 [-0.015,
+0.010]), with 41 runs won where there were 39. Of the runs 226 differ. Over the 333 that ended with it
on either side it is -0.015 [-0.105, +0.075]. Random stays at 1.250.

## Shield (2026-12-23)

Mutation 262, for one class drawn at random. Its units can cast a shield on themselves that takes 400
damage in their place. The cast costs 20 mana in the live data and 40 in the install's, with 10
seconds between two casts.

1. **The cast.** `C_ShieldSkill` runs on the tree of an ordinary active skill (`NC-Skill`) and needs
   no target. `ReadyToAct` (0x1805796B0) lets it start when the unit has no shield, or has one with
   less than 400 left. `Interact` (0x1805797C0) uses the one status the unit has from this skill and
   sets it to 400, so a second cast fills the shield and never adds to it. The status has no time
   limit.
2. **What it takes.** `C_ShieldStatus.OnDamage` (0x1808C5470) hangs on `C_Unit.OnModifiedDamage`. It
   takes every damage but Heal and Mana. A damage larger than what is left goes on with the rest, and
   the shield ends. One of exactly what is left leaves the shield on with 0, and the next damage ends
   it.
3. **What comes before it.** `CS_Damage.Apply` (0x1805234D0) counts the armour or the resistance
   first, then the spirit link takes its share, then life steal and the other additions of that stage
   read the damage. Reflection hangs on the same event as the shield and was there first. So all of
   these see the damage as if there were no shield, and only the health lost is smaller. The shares of
   a link, a reflected damage, burns, DyingDot and a heal turned by AntiHeal are damages of their own,
   and the shield of whoever gets them takes them too.

**Where it is in the code.** `make_shield` and `shield_ready` in `sim/unit_skills.py`, and
`Battle.lose` in `sim/battle.py`, the one place where a damage lowers health. The core has `lose` and
`K_SHIELD`.

**Checks.** 17 in `tools/validate_sim.py`: the cast, eight kinds of damage, the edge of the 400, and
both engines with the same health at the end in 30 fights. In `tools/diff_core.py` 48 of 48 winners
agree with no difference in length. In 336 hard fights the two engines have the same winner in all,
and the same length in 279 (286 without the mutation). Five of the recorded runs in `tests/golden/`
changed, and all of them play as recorded when the skill is switched off.

**Levels.** The heuristic over the same 2,400 seeds goes from 6.615 to 6.663 (+0.048 [+0.022, +0.074]),
with 41 runs won on both sides. Of the runs 420 differ. Over the 465 that ended with it on either side
it is +0.260 [+0.128, +0.392]. Random stays at 1.250.

## The start of a fight (2026-12-24)

How a unit stands as a fight begins. The sim used to start every unit with no mana and to give it half
a point for each point of health it took or cost. That was a guess and wrong. What follows was read in
the game's code and is in both engines.

1. **Mana.** Every unit starts with all of it, and damage brings none (see "Mana"). A unit that appears
   in the middle of a fight, summons included, is full as well (`PopulateUnitModel`, 0x18052CD91). One
   that comes back with Revival has what it had, less the cost.
2. **Cooldowns.** `C_Action.BeforeFight` (0x180A86A90) asks `ResetCooldownBeforeFight` (0x180A82300).
   If it says yes the action is ready, and otherwise its whole cooldown is still to come. It says yes
   for the player's team and for every default attack (`C_DefaultAttack`, 0x1803B0A50). For the enemy
   it does so only in King of the Hill, in an Arcade boss room, or with
   `Options.resetEnemyCooldownsBeforeFight`, which `Options.Awake` (0x180759690) leaves off. So in a
   Default run the enemy's skills and its Dodge come one cooldown late.
   `C_Team.CreateUnit` (0x180A75290) runs the same method on a unit that appears during the fight, so
   an enemy's summon waits too.
3. **Half a second.** `C_Fight.Start` (0x180710150) holds both sides still for 0.5 s (3.5 s in King of
   the Hill). `C_Unit.Update` (0x1808896A0, the test at 0x18088985D) does not update the actions
   meanwhile, but `SimulationStep` (0x180710B90) already adds to `C_Fight.time`. The sim starts as the
   units do, so what goes by the fight's clock comes half a second early: BattleFury at 119.5 s and
   DyingDot at 179.5 s. The wait is in real time and the clock is not, so at a faster game speed the
   lead would be longer.
4. **Regeneration.** `_Periodical` (0x180A5BA30) fires at whole multiples of the period of that clock,
   and a unit that comes later follows the same multiples. A dead unit skips its turn, a stunned one
   does not. It ends when the last enemy is dying (`OnEnemyDying`, 0x1806AACF0).
5. **A unit that is down.** `C_Unit.Update` skips the actions of a unit without health (0x180889875),
   so its cooldowns stand still until Revival brings it back. The sim ran them on.

**Who can cast twice.** Without regeneration the mana at the start is all there is. A human has 60 and
a Medic 210, which pays for one cast of the Cultist's class skill (35), two of the Monk's (30) and the
Scientist's (25), three of the Mage's and the Tank's (20), six of the Thrower's (10) and seven of the
Medic's (30). Of the units with a skill of their own, these can pay once: Silencer (150 of 250),
AntiHealer (80 of 150), SpiderSummoner (260 of 500), Specter and Specter2 (100 of 190), CannedDude and
CannedDude2 (60 of 100), and Samurai (100 of 160), which gets 150 back every 10 s. The other 58 unit
skills can be paid for at least twice, and none is out of reach. The install's data gives the same.

**Where it is in the code.** `_init_agent`, `_not_ready`, `regen_from`, `escalation_ticks` and `_lie` in
`sim/battle.py`, with `FIGHT_DELAY`. The core has `enters`, `regen_due` and the same constant.

**Checks.** 13 in `tools/validate_sim.py`, and 8 in `tests/test_fight_start.py`, which need no game
data. Many older checks counted on the old start, by waiting for an enemy's first cast or by filling
the mana by hand, and their set-up was changed to match.
In `tools/diff_core.py` 192 of 192 winners agree, with a mean tick error of 0.05%. In 336 hard fights
the two engines have the same winner in all, and the same length in 285. All the recorded runs in
`tests/golden/` changed. In each the first difference comes right after a fight.

**Levels.** The heuristic over the same 2,400 seeds goes from 6.663 to 7.487 (+0.824 [+0.730, +0.918]),
with 227 runs won where there were 41. Of the runs 2,356 differ. The mana, with the clock and the
cooldowns of a unit that is down, is worth +0.570 [+0.481, +0.659] on its own. The enemy's wait for its
first skills adds +0.254 [+0.162, +0.345] to that. Random goes from 1.250 to 1.251. The PPO agents
(4.791) were trained and measured before this change, so pair neither them nor any older heuristic
level with a run from here on.

## CasualitiesEating (2026-12-24)

Mutation 305, for every class: once half of the squad has fallen in a fight, the rest eat, and have 30%
more armour and 30% more damage until the fight ends. The live row and the install's are the same.

1. **Who is counted.** `C_CasualitiesMutation.BeforeFight` (0x180907940) counts the team as the fight
   starts. `CountMatchingUnits` (0x1809077C0) takes everyone alive but the Summons (`IsUnitMatch`,
   0x180907790), so the reserve's allies and the Novices a MegaNovice holds count too. It listens to
   `_earlyBeforeFight`, which comes before the event that BeforeFightSummon uses.
2. **When.** `OnUnitRemoved` (0x180907980) compares the units lost, as a whole percentage of the
   first count, with `lost` (50). It runs when a unit leaves the team, which is when it becomes a
   corpse (`BecomeCorpse`, 0x18088AE20) and not when its health runs out. A unit that Revival is
   bringing back is lost in the meantime. The fight waits for the last corpses
   (`IsFightFinished`, 0x180877860), so a meal can still come, and cost food, after the last enemy is down.
3. **The meal.** `C_CasualitiesEatingMutation.Trigger` (0x180515940) sets the food needed to what the
   units left would eat (`C_Food.SetUnitCount`, 0x180718450). Without enough food nothing happens, and
   the next loss tries again. With enough, `C_Food.Feed` (0x1807190D0) takes the food, the hunger goes
   back to 0 with its penalties and with the bonus of HungerFury, and each of them gets the two
   bonuses. It happens once in a fight.

**Where it is in the code.** `Meal` and `Battle.check_meal` in `sim/battle.py`, with `Agent.eat`, which
takes the hunger off. The run layer says before the fight whether there is food (`set_table` in
`sim/run.py`) and takes it afterwards. The core has the same `Meal`, `check_meal` and `eat`.

**Checks.** 21 in `tools/validate_sim.py`. In `tools/diff_core.py` 48 of 48 winners agree with no
difference in length. In 336 hard fights the two engines have the same winner in 335, and the same
length in 282 (285 without the mutation). The other one, against twenty Mancrack, parts 30 ticks before the
meal, and it parts at the same tick without the mutation. None of the recorded runs changed.

**Levels.** The heuristic over the same 2,400 seeds goes from 7.487 to 7.479 (-0.009 [-0.023, +0.006]),
with 228 runs won (227 before). Of the runs 108 differ. Over the 136 that ended with it on either side
it is -0.110 [-0.356, +0.136], so it makes no difference the seeds can show. Those runs had 4,526
fights with it. A meal came in 214 and cost 6 food on average, and 136 of the 214 were lost anyway.
Random stays at 1.251.

## Blinks (2026-12-24)

Mutation 308 (HumanBlinkAway) gives the Throwers the skill of the RangeBlinkers: a blow sends them out
of reach and stuns those who stood around. `C_HumanBlinkAwaySkill` changes only how it looks. The sim
had the enemies' skill wrong too. A RangeBlinker went 25 straight away from its target whenever the
cooldown allowed, without a blow and without a stun, and so did a Mushroom, whose skill goes the other
way and pushes. All three follow the game's code now, in both engines.

1. **What sets it off.** `C_BlinkAwaySkill.OnPhysicalDamage` (0x1804FFC10) hears of every Physical
   damage on the unit that nothing evaded or blocked, before armour. Secondary damage (a splash, what a
   Reflection gives back) and what a spirit link shares do not count. `TryBlink` (0x1804FFC40) then asks
   for health, for a unit that can act and cast, for the cooldown and for the mana. A blow that comes
   too early is not remembered.
2. **When it goes.** NC-BlinkAway asks only whether a blink is due (`ReadyToAct`, 0x1804FFD60), and it
   breaks into whatever the unit is doing below it. The unit is Invulnerable from there until it is
   where it goes, and the mana and the cooldown are paid at that end. Then comes the recovery.
3. **Where.** `GetSafePosition` (0x18054F660) takes the nearest cell that touches nobody of its own side
   and is farther from every enemy than the unit's own range. If the unit stands on it already, a
   random place in the room (`GetRandomPosition`, 0x18054FB60).
4. **The stun.** Every enemy within the radius of the place it left, those in the air too, for the
   duration. It comes 0.12 s after the place is chosen. A RangeBlinker chooses at the event of its
   clip, 0.17 s in, and lands at 0.25 s. The human clip has no event, so a Thrower chooses as it lands.
5. **The Mushroom** (`C_MushroomBlinkSkill`) needs no blow. Whenever it can, it goes onto the farthest
   enemy, and 0.12 s after landing its effect (0x180977340) pushes the units of its own side that touch
   it and then the enemies within 25, at a speed of 70 that slows down by 150 a second. The enemies
   first take its attack's damage as Magical. Two units on one place part in a random direction.

The row is a radius of 25, a cooldown of 10 s, 10 mana and a stun of 7 s in the live data, and 20 mana
and 3 s in the install's.

**Not modelled.** In the game an area's Physical blow is heard by a unit that is Invulnerable, so one
that lands in the first clip can make a second blink due. Areas in the sim skip a unit in the air.

**Where it is in the code.** `Blink` and the functions after it in `sim/unit_skills.py`, and
`try_blink`, `blink_place` and `_pulse` in `sim/battle.py`. The core has the same names.

**Checks.** 15 in `tools/validate_sim.py`, in place of one that measured the old rule. In
`tools/diff_core.py` 48 of 48 winners agree for the mutation, with no difference in length, and the four
enemies with a blink agree tick for tick in contact (the RangeBlinkers never did before). In 336 hard
fights the two engines have the same winner in all, and the same length in 277 (285 without the
mutation). With eight units around a Mushroom the two farthest can be 0.01 apart, and then the engines
may choose differently. Eight of the nine recorded runs on the game's tables that use the core changed.
Seven of them first differ after a fight with one of these enemies, and the other once 308 counts as
working in the mutation shop.

**Levels.** The heuristic over the same 2,400 seeds goes from 7.479 to 7.460 (-0.018 [-0.060, +0.023]),
with 202 runs won (228 before). Of the runs 836 differ, nearly all of them because of the enemies'
blinks. Over the 72 that ended with the mutation on either side it is +0.250 [-0.186, +0.686]. The mean
level shows no difference, but the last level is harder to reach: 41 runs get there that did not before,
and 71 no longer do (sign test, p = 0.006). Random goes from 1.251 to 1.250.

## Mines and the Tentacle's fright (2026-12-24)

**343 MineSweeper** (every class). An enemy that the unit has hit explodes when it dies, and hurts its own
side.

1. **Marking.** `C_MineSweeperSkill.OnDamageCreated` (0x180653F40) hears of every Physical damage the unit
   makes that is not Secondary, before armour or a dodge. It puts `M_ExplodeAfterDeathStatus` on a target
   that is still alive. The status has no end, and a second one changes nothing, so the first unit to hit
   an enemy is the one its mine belongs to.
2. **The blast.** When the marked unit dies (`OnTraits`, 0x18070C330), `SetMine` (0x18070C4E0) plays the
   effect `nanobomb`, whose clip applies the damage at 0.08 s. The version for units larger than one cell
   has it at the same time.
3. **Who it hits.** `Addon.OnApply` (0x180994CB0) goes over the dead unit's own team, the last one first.
   Every unit that can be attacked takes the damage if the distance is no more than the radius, plus the
   whole body of the dead unit, plus half its own. The damage is Magical, never critical, and comes from
   the unit that laid the mine. If one of those units is marked and dies, it explodes too.

The row is a radius of 25 and 100 damage, in the live data and in the install's.

**371 FearTentacle** (Tentacle). `C_FearTentacleSkill.BeforeFight` (0x18070ED10) runs as a Tentacle is
created, before the clip in which it comes out of the ground. One random enemy that can be attacked gets
`M_FearStatus` for 2 s, which is the Panic status that both engines already have. The unit that owns the
mutation is the Cultist whose Tentacle it is.

**Not modelled.** A unit that dies inside a Plant leaves no mine in the game. Only the player's humans are
swallowed, and a mine is on an enemy, so it cannot come up.

**Where it is in the code.** `Mine`, `lay_mine`, `blow_up` and `frighten` in `sim/battle.py`, and the
handlers in `sim/mutations.py`. The core has the same names.

**Checks.** 17 in `tools/validate_sim.py`. In `tools/diff_core.py` 48 of 48 winners agree for each of the two,
with no difference in length or damage. In 336 hard fights with 343 the two engines have the same winner
in all, and the same length in 289 (285 without the mutation). The squad wins 59 of those fights with it
and 44 without. The recorded runs did not change.

**Levels.** The heuristic over the same 2,400 seeds goes from 7.460 to 7.465 (+0.005 [-0.014, +0.024]), with
204 runs won (202 before). 176 runs differ. Over the 144 that ended with MineSweeper on either side it is
+0.125 [-0.165, +0.415], and over the 50 with FearTentacle -0.260 [-0.686, +0.166], so neither shows an
effect the seeds can tell from noise. Random stays at 1.250.

## The Monks' link and CSLinkDamage (2026-12-24)

Until now a Monk linked itself with the nearest allies, alone and at once. In the game three Monks make
one link, and `C_SpiritLinkCSGroup` decides who is in it.

**The group** (`Update`, 0x18057ee80).

1. A Monk is ready when its skill could be cast: enough mana, no cooldown, no stun or silence, its last cast
   over and in no other group (`IsReadyToCast`, 0x180580240). Three ready Monks make a group. The one with
   the smallest x + y leads, and the two nearest to it go with it, however far that is.
2. The class skill's row has the number of units that join them: 6, 9 or 12 with three, four or five Monks.
   They are taken one by one, each time the one with the smallest distance to any unit that is in already.
3. Until the side's first link, the Monks that can not cast yet go before the others. One or two ready Monks
   that are left over wait with them. Later those join only while the row's number leaves room.
4. The units that one of them is still linked to come on top of that number (`UpdateRelatedUnits`,
   0x180580420). The game looks at them again every 0.1 s, the sim at every tick.

A unit is in one group at a time. The number of links therefore follows the number of ready Monks divided
by three, and one or two Monks never cast.

**The cast** (`Cast`, 0x180581050). All three play the clip and pay for it. The first to finish links
everybody, and the other two add nothing. A Monk that dies or is stopped before that leaves the group
without paying (`OnAbort`, 0x180582ed0), and the rest go on. With no Monk left the group is over. The units
that came along from an earlier link then stay taken, so no Monk links them again in that fight. That is
the game's own slip, and both engines keep it. The Monk's tree is the Tank's, so the cast breaks into an
attack.

**The link** (`C_SpiritLinkStatus.OnDamage`, 0x1808c8670). Each unit has the status for the row's whole
duration (5, 7 or 9 s). Of the damage a unit takes, the share (30, 50 or 85%) goes to the others in equal
parts, as Direct damage. Nobody goes below 20% of its health for it. What one can not take is split among
the rest, and what nobody can take stays with the unit that was hit. A rest of 0.1 or less is not split.

Before this, all the units of a link counted its time down together, so a link of seven lasted a seventh of
its duration.

**327 CSLinkDamage** (Monk). `C_CSLinkDamageSkill.OnCasted` (0x180512d20) runs in the first Monk's cast, just
before the link. It needs two units or more. Every enemy near one of them takes the damage once: the
distance is at most the radius, plus the body of the linked unit, plus half the enemy's. The damage is
Magical, never critical, and comes from the Monk that cast. A linked unit that has died since still counts.
The row is 400 damage in the live data, 200 in the install's, and a radius of 25 in both. A fight's first
link comes in its first second, far from the enemy, so it is the second one, 15 s later, that hurts.

347 SeparateSpiritLinker, from level 5, has a section of its own below.

**Where it is in the code.** `group_links`, `cast_link`, `share_out` and the functions between them in
`sim/battle.py`. The core has the same names.

**Checks.** 28 in `tools/validate_sim.py`. In `tools/diff_core.py` 192 of 192 winners agree on the live data,
and 48 of 48 for 327, with no difference in length or damage. Over 1,152 small fights with three to nine
Monks the engines have the same winner and length in 1,125, against 1,132 with the skill taken out, which
is what rounding does. In 36 long fights with 327 they have the same winner in all. Four of the nine
recorded runs changed, each of them right after a fight with a Monk that has the skill.

**Levels.** The heuristic over the same 2,400 seeds goes from 7.465 to 7.646 (+0.180 [+0.116, +0.245]), with
282 runs won (204 before). 1,406 runs differ. 158 runs reach the last level that did not before, and 82 no
longer do (sign test, p = 1e-6). The gain is the link's: over the 2,350 runs without the mutation it is
+0.177. Over the 50 that ended with it on either side it is +0.340 [-0.260, +0.940], too few to tell.
Random is at 1.250 (1.250 before).


## Impostor (2026-12-24)

Mutation 369 (Dodger). As a fight starts, the healthiest Dodger appears behind the enemy, disguised as one
of them, and his first attack does more damage.

1. **When.** `C_ImpostorMutation` (0x1804591a0) listens to `_earlyBeforeFight`, which `C_Fight.Start`
   (0x180710150) raises before anything else, half a second before the units move.
2. **Who.** `TryFindNewUnit` (0x180459600) takes the living unit of the row's class with the most health at
   that moment, as a number and with the wounds of the last fight. Of equals it is the first. Without such
   a unit, or without an enemy, nothing happens.
3. **Where.** It goes to the enemy farthest from it and stands on that enemy's far side, one body of each
   away. Nothing checks whether somebody is there already, and nobody is pushed. In every room layout the
   place is inside the room.
4. **The disguise** (`SetUpUnit`, 0x18045a2c0, and `GetStatus`, 0x18045b280). The unit is Invulnerable and
   Silent. No enemy goes for it, nothing hurts it and it casts nothing, SuperPunch included, but statuses
   still land. It has the row's percentage more damage.
5. **The end.** `TryResetUnit` (0x18045aeb0) takes the disguise and the bonus off at the first damage the
   unit makes that is Physical and not Secondary. That damage still has the bonus, and one that is evaded
   has used it up. Without an attack `ResetAfterTime` (0x18099f240) does it when the fight's clock reaches
   the row's timer, which is 4.5 s after the units start.

The row is 85% more damage in the live data, 70% in the install's, and 5 s in both.

**Not modelled.** The unit is Disabled for its first half second, in which nobody acts anyway. How the
disguise looks (`GetOtherClass`, 0x18045b320) changes nothing in the fight.

**Where it is in the code.** `send_impostor` in `sim/mutations.py`, called by `RunState.fight` once the
wounds are set, and `reveal` in `sim/battle.py`. The core has `reveal` and gets the rest as a row
(`P_DISGUISE`).

**Checks.** 18 in `tools/validate_sim.py`. In `tools/diff_core.py` 48 of 48 winners agree for Dodgers alone
and 48 of 48 for a squad with Warriors, with no difference in length or damage. In 336 hard fights the two
engines have the same winner in all, and the same length in 307 (285 without the mutation). The squad wins
45 of those fights with it and 44 without. One of the ten recorded runs on the game's tables changed: it
passes a mutation shop, where 369 now counts as working.

**Levels.** The heuristic over the same 2,400 seeds goes from 7.646 to 7.634 (-0.012 [-0.026, +0.002]), with
280 runs won (282 before). Only 56 runs differ. Over the 59 that ended with the mutation on either side it is
-0.492 [-1.039, +0.056]. 51 of those have it only now that it does something, and 49 of the 51 lack another
mutation they had before. So this mostly compares two choices, and 59 runs are too few to say which is
better. Random is at 1.250 (1.250 before).

## Dodge, Reflection and DyingDot (2026-12-25)

Three rules that asked for the wrong kind of damage. Until now both engines let a Dodge avoid the first
damage of any kind, gave every kind back, and lowered DyingDot by the resistance.

1. **What sets a Dodge off.** `C_DodgeSkill.OnTryToEvade` (0x180912d30) wants a Physical damage that is
   neither Secondary nor CantBeEvaded, and a unit that is alive and can act, with the skill off its
   cooldown and the mana there. A unit that is being pushed is Disabled, so it dodges nothing.
2. **What it does.** The blow does nothing, and the skill is only marked as due. The cooldown starts in the
   tree (NC-DodgeCSkill) with the jump, so every further blow until then is avoided too.
3. **The jump.** Away from the nearest enemy, whoever struck, at speed 150 and acceleration -280, which is
   about 40 units. Sustain does not shorten it. It counts as a cast, so 351 fires on it.
4. **Its place in the tree.** Priority 300, where the attack has 0. A retreat to a Medic has 350, and 250 for
   a Dodger, who goes on dodging on the way.
5. **Who has it.** The class skill (15, 11, 8 and 4 s for 2, 3, 4 and 5 Dodgers, no mana), and Ostrich and
   Ostrich2 as a skill of their own (4 s).
6. **A Reflection.** `C_ReflectionSkill.OnDamage` (0x1806aa410) gives back a share of a Physical damage that
   is not Secondary, as the armour and the spirit link of its unit left it. What goes back is Secondary: no
   armour lowers it and nothing dodges it, but a spirit link and a shield take their part. BladeMailer and
   BladeMailerSummon have the skill.
7. **DyingDot.** `C_DyingDotStatus.get_DamageType` (0x180323850) says Direct. `CS_Damage.Apply`
   (0x1805234D0) takes armour from Physical damage and resistance from Magical, and tells a spirit link only
   after one of the two. So nothing lowers it or shares it. The evasion of MedicRetreat and a shield take
   every type, and this one too.

**Not read.** Which groups set `ignoreMulticast`. In the sim a Dodge answers MultiCast.

**Where it is in the code.** `dodge_action` in `sim/actions.py`, `can_answer`, `jump_back`, `give_back` and
`_dying_dot` in `sim/battle.py`. The core has the same functions, and `K_DODGE` for the action.

**Checks.** 13 in `tools/validate_sim.py`, and `tests/test_dodge.py`. All 57 sections pass. In
`tools/diff_core.py` 192 of 192 winners agree on the live data, and every row of its table for the
mutations. In 16 fights of Dodgers and Shooters against units that dodge the two engines have the same
winner, length and damage. In crowded fights of Dodgers they part more often than elsewhere: five Dodgers
against ten Mancracks differ on 5 seeds of 24. That is rounding. The core works in 32 bits, and the oracle
with its positions rounded to 32 bits parts from itself on the same five seeds. A squad with the Impostor
parts on one seed of 24 for the same reason. The recorded runs were written again. Each one that moved
moves first at a fight with a unit that has a Dodge or a Reflection.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.435 to 8.367 (-0.068 [-0.145, +0.008]), with
426 runs won (451 before). DyingDot changes no run, Reflection reads 8.413 (-0.022 [-0.069, +0.026]) and
Dodge the rest (-0.047 [-0.122, +0.029]). 2,330 runs differ, 210 reach the last level that did not before,
and 222 no longer do (sign test, p = 0.6). So the game is about as hard as before. Random is at 1.250
(1.250 before).

## The push of a unit that comes out (2026-12-25)

A unit that appears in the middle of a fight pushes away those it lands on. Until now only the summons of
249, 250 and 251 did. The SpiderSummoner's egg came with it, because the sim had it as an ordinary summon.

1. **The push.** `TeamExtensions.PushBack` (0x18062f3e0) goes over the new unit's own side, then the other,
   and pushes every living unit whose body touches the new one. The speed is 70 and the acceleration -150,
   which is about 17 units, and Sustain shortens it. One that stands on the very same point goes in a random
   direction (`UnitExtensions.PushBack`, 0x18063e2c0). The new unit is not pushed.
2. **Who does it.** The SpiderSummoner's spider, the LeechSummoner's leeches, and what a PoringMedium leaves
   as it dies. Rows 106 (MiniTurret) and 141 (Novice) have the flag too, but no unit has them.
3. **The egg** (`C_SpiderSummonSkill`, Skills.json row 21: 260 mana, cooldown 3 s, range 1000). It goes for the
   farthest enemy: `get_TargetsSortDirection` is -1 for this skill, where most have 1. It flies at 300 a
   second to where that enemy stood, and the next egg picks its target anew. The clip `Spider_wave` raises
   its event 0.12 s after the landing. Then every enemy within 30 of the place, its body added, takes 100
   Magical damage, and the spider comes out within 8 of it on each axis. It needs 1.17 s to appear and pushes
   from the start. An egg in the air keeps its side in the fight.
4. **The leeches.** Each one that comes out pushes its carrier and the leeches before it, so they end up apart.
   A Leech does not act, but it can be pushed.
5. **What a unit leaves as it dies** (`C_TransformAfterDeathSkill`). A single new unit stands exactly where the
   dead one fell and pushes nobody. That is Ostrich, Ostrich2, OstrichRider2 and Despot. The sim gave it a
   random offset. With more than one, each stands up to 12 away on each axis (for a PoringMedium: its body less
   half of a small one's) and pushes.

**Left open.** The Novicator's pool (306) pushes while its units walk in (`C_AbsorbingSummonCSGroup.InProgress`).
In the sim they merge at once, so there is nobody to push. The Silencer's Silence also goes for the farthest
enemy, and the sim takes the nearest. No enemy pack has a Silencer.

**Where it is in the code.** `push_away`, `throw_egg`, `_egg_breaks` and `turn_into` in `sim/battle.py`. The core
has the same names, and `K_EGG` for the action.

**Checks.** 19 in `tools/validate_sim.py`, and `tests/test_push_away.py`. All 58 sections pass. In
`tools/diff_core.py` 192 of 192 winners agree, and every row of its table for the mutations. Six
SpiderSummoners against a mixed squad used to end at another tick in 6 fights of 8. Now 22 of 24 end on the
same tick, all 24 with the same winner. Ostriches still part in about half of their fights, with the same
winner, as they did before. Four of the recorded runs were written again. Each moves first at a fight with a
unit that turns into another as it dies.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.367 to 8.377 (+0.010 [-0.041, +0.061]).
Of the runs 1,722 differ, and 426 are won on both sides. Random stays at 1.250.

## Two ties (2026-12-25)

The oracle counts in 64 bits and the core in 32. Two sums that should come out even can miss in the last
digit in one of them, and then the engines part for the rest of the fight.

* **A cost.** Mana that is at most 0.001 short of a cost pays for it (`Agent.can_pay`, `MANA_TIE`). It holds
  for every cast: the trees, the skills without one, AoeBurn, the groups of Tanks, Monks, Cultists and
  Scientists. What is left never goes below 0.
* **A death.** Health under 0.001 after a hit counts as 0 (`HP_TIE`, in `lose`). A burn could end at exactly
  0 in one engine and at 4e-14 in the other.

The game counts in 32 bits as the core does, and has no such tolerance. The two values are ours.

**Checks.** 2 in `tools/validate_sim.py`, on the edge and to each side of it, in both engines.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.377 to 8.380 (+0.004 [-0.001, +0.009]),
with 428 runs won where there were 426. Of the runs 25 differ. Random stays at 1.250.

## SeparateSpiritLinker (2026-12-25)

**347 SeparateSpiritLinker** (Tank, from level 5) gives the shared damage of a link to its Tanks. Its row
has a `separateShare` of 1, in both tables.

* `Init` (0x180573f20) puts `C_SeparateSpiritLinkCSGroup` in the place of the Monks' group. Who is linked,
  when and for how long stay as they are ("The Monks' link and CSLinkDamage").
* `C_SeparatedSpiritLinkStatus.OnDamage` (0x1805748b0). When a unit is hit and a Tank other than it is in
  the link, the Tanks split `separateShare` of what is shared and the other units split the rest. At 1 the
  others take nothing.
* Neither the floor of 20% health nor the minimum of 0.1 is asked for here, so a Tank can die of its part.
* The list of the linked units keeps those that have died. The part of a dead Tank is lost, and the unit
  that was hit is spared it all the same.
* With no other Tank in the link it is the ordinary one, floor included.

A second copy adds nothing. The game writes to its log that it does not support two.

**Where it is in the code.** `Agent.takes_for_link` and `share_apart` in `sim/battle.py`, with the same names
in the core.

**Checks.** 9 in `tools/validate_sim.py`, two of them fights in both engines. In 72 fights of three squads
all the winners agree, with 347 and without it. The lengths differ about as often in both cases, so that is
rounding and not the mutation.

**Levels.** The heuristic over the same 2,400 seeds stays at 8.380 (+0.000 [-0.004, +0.004]), with 428
runs won on both sides. Of the runs 13 differ. Only 15 ended with 347 on either side, too few to say what
it is worth.

## The Medic's three (2026-12-25)

**325 CSHealMana, 352 CSHealPurify and 359 Overheal** (Medic, from level 5) add to its heal. For where it goes
see "The Medic walks to whom it heals".

* **When.** `C_Action.EndAttackAnimation` (0x180A85FD0) counts the cast as made and only then lets the heal land.
  325 and 352 hang on the cast, so both come before the heal, and only for the ally that the Medic went to.
  Who gets the rest of a heal gets neither.
* **325** (`C_CSHealManaSkill.OnCasted`, 0x180512180) gives that ally 30 mana, up to its maximum. With
  `percentage` it would be a part of the maximum.
* **352** (`C_CSHealPurifySkill.OnCasted`, 0x180512610) ends every Negative status on it, by the test that
  Purification (241) uses. An AntiHeal is gone before the heal, which then heals.
* **359, the rest.** `C_HealCSkill.Interact` (0x1807290b0) first gives what is left to all who are hurt, as
  before. If 1 or more still remains and no AntiHeal turned the heal, it goes on a `C_OverhealStatus` of the
  ally that the Medic went to. That is a shield like the one of 262 and stands beside it. It has no limit in
  size or time, each heal adds to it, and it ends with the fight. The shield that came first takes the
  damage first.
* **359, whom.** `C_HealCSkill.ReadyToAct` (0x180728de0) asks each time whether an ally is hurt. If one is, only
  the hurt will do. If none is, any ally will (`CanBeTargeted` 0x180728d50, `get_CanOverheal` 0x180728b60). So
  with its mana full a Medic starts to heal as the fight starts, walks to an ally if none is near, and does
  not attack until it lacks the mana.

**Where it is in the code.** `Battle.before_heal`, `cleanse`, `overheal`, `foes_of` and `lose` in `sim/battle.py`,
and `effect_heal` in `sim/actions.py`. The core has the same names.

**Checks.** 28 in `tools/validate_sim.py`, four of them fights in both engines. In 240 fights with the three and
Shield (262), five squads against four enemies, the engines end on the same tick in 237.

One fight was followed to where the engines part, with 262 alone. Up to tick 73 all the places agree to 0.001.
Then a Mancrack beside another goes round it by a different way, and a kill falls 30 ticks later. It is the
rounding in the walking.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.380 to 8.381 (+0.001 [-0.006, +0.008]), with
429 runs won where there were 428. Of the runs 34 differ. The runs that ended with one of the three are 12 to
20 for each, too few to say what it is worth. Random stays at 1.250. In `tools/diff_core.py` 192 of 192
winners agree, and every row of its table for the mutations.

## PassiveBlock and DeferredDamage (2026-12-25)

**340 PassiveBlock** (one class, from level 5) makes a Magical damage do nothing, for 5 mana and once in 4 s.
The install's row asks for 10 mana.

* **Which damage.** `C_PassiveBlockSkill.BeforeDamage` (0x1806696d0) wants every type bit of the damage among
  its own, which is Magical alone. A plain spell and a burn are taken. A lightning that has bounced is Magical
  and Reflected and goes through, and so does a heal that AntiHeal turned, which is still a Heal.
* **What is left of it.** `Block` (0x1806698a0) sets the type to Empty before anything else is counted. So there
  is no loss, no life steal and nothing for the effects that follow a hit, and a lightning goes no further.
* **It is a cast.** `Block` commits it as any other (`MaybeCommitCast`). BuffOnCasted, MultiCast and
  RandomDamage answer to it, and CooldownReduction shortens it. `IsEnoughMana` (0x180538b10) asks for the mana
  alone, so neither a stun nor a silence stops it.

**247 DeferredDamage** (Dodger, from level 5) spreads a loss of health over the next 3 s.

* **What is put off.** `C_DeferredDamageSkill.OnDamage` (0x1805e2f90) runs after armour and the Monks' link and
  before the shields. It takes the whole of the damage, unless its type has Direct, Heal or Mana in it. A link's
  share and DyingDot are Direct and land at once. Life steal has already read the blow.
* **The parts.** A part comes every 0.5 s, six in all. What a new hit brings is added to what is left, and the sum
  is spread over six beats again (`Recalculate` 0x1805506e0). The beat does not move, and nothing is lost on the
  way (`ProlongTime` 0x180bba870, `OnTimer` 0x1808b6d50).
* **A part when it lands** is Direct. No armour lowers it, a shield takes it, and the unit can die of it.
* The status is Neutral (`Qualify` 0x18090f380), so Purification and CSHealPurify leave it.

**Where it is in the code.** `Ward` and `Deferred` in `sim/battle.py`, with `Battle._wards_off`, `_defer`,
`_tick_deferred` and `lose`. The core has the same names.

**What the sim simplifies.** A unit that ResurrectionChance (245) brings back has nothing left to lose, as with
its burns. In the game no status is taken from it, but its return takes about 1.8 s. The beats of a unit that
is down with Revival (246) run on and hurt nobody.

**Checks.** 34 in `tools/validate_sim.py`, eight of them fights in both engines. The counted beats of 247
give the same parts as the game's own clock, worked out in exact fractions, over 300 random runs of hits.
In `tools/diff_core.py` 192 of 192 winners agree, and every row of its table for the mutations. One recorded run
was written again. It moves at a mutation shop, where the policy now sees that one of the two does something.

Two small fights without any mutation were followed to where the engines part. They end 32 and 20 ticks apart.
In the first the oracle ends as the core does once its positions are rounded to 32 bits. In the second two units
meet head on, and a gap of 0.00005 grows fourfold a tick. Noise of one part in a million on the oracle's
velocities can end that fight as the core does. Both are rounding in the walking.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.381 to 8.373 (-0.008 [-0.024, +0.007]), with
431 runs won where there were 429. Of the runs 190 differ. The 208 that ended with 340 read 9.726 where they
read 9.827 (-0.101 [-0.263, +0.061]), and the 34 with 247 read 9.206 where they read 9.000 (+0.206 [-0.253,
+0.665]). Neither is more than noise. Random stays at 1.250.

## BlindingLightning and ImprovedSciCast (2026-12-25)

**342 BlindingLightning** (all classes, from level 5) makes the lightning of the Mage's class skill blind what it
hits for 3 s.

* **Which hits.** `OnLightning` (0x1804fef30) hangs the status on the damage of the lightning, for a target of
  another team. The copies ChainLightning (235) makes of that damage carry it too, so each unit of the chain is
  blinded as it is hit. A damage that is evaded or blocked never gets to it, and it comes after the loss of
  health, so a unit that dies is not blinded (`CS_Damage.Apply` 0x1805234d0).
* **What a blind unit does.** Its attack becomes a plain blow with a range of 10 (`C_BlindSkillStatus.SetupSkill`
  0x1804febe0). Damage and attack speed stay. A shooter walks up to its enemy, a splash or a bounce is gone, and
  a Fish does not blow itself up. A skill without a range of its own asks its unit for one each time
  (`C_Action.InRange` 0x180a84780), so it shortens to 10 as well.
* **The change of attack.** The unit's tree stops and starts again (`C_Unit.ReinitDefaultAttack` 0x180890a70), once
  as it goes blind and once as it sees again. What it was doing is broken off, it looks for a target anew, and
  its attack is ready at once (`IC_Action.BeforeFight` 0x180a86a90). A second lightning on a blind unit only puts
  the 3 s up again.
* The status is Neutral (`Qualify` 0x1802e1e30). Purification and CSHealPurify leave it, and StatusEvasion does
  not turn it away.

**348 ImprovedSciCast** (SciTower, from level 5) changes one of the six casts of the Scientists' tower. The bonus
of 10% on Damage goes on every Magical damage of the side in place of its attacks (`C_MagicDamageBonusStatus`
for `M_DamageBonusStatus`, `Init` 0x18045bcf0).

* It multiplies the damage as it is made (0x1802eaac0), after what ModifyDamage adds. The bonuses of two towers
  multiply each other. Spells, burns and the class skill's lightning get it. A Reflected damage does not,
  since it is a copy of one that has it.
* The other two bonuses and the three penalties are as they were. A squad that lives by its weapons loses a
  little by this row, and one of Mages gains.

**Where it is in the code.** `Battle.blind` and `Battle.new_attack` in `sim/battle.py`, with `Agent.reach` and
`Agent.attack_kind` for what a unit has now, and `make_sci_cast` in `sim/unit_skills.py`. The core has the same
names. The row of an attack in `sim/fast.py` also carries what a blind would leave of it.

**What the sim simplifies.** ResurrectionChance (245) ends a blind as it ends the other statuses, and in the game
it does not.

**Checks.** 26 in `tools/validate_sim.py`, six of them sets of fights in both engines. Three Mages and a swordsman
also fought four of each of the 110 enemy classes in both engines, and 438 of 440 fights ended with the same
winner, tick and health of every unit (437 without the mutation). With 235 as well it is 217 of 220 (218
without), and three Scientists with three Mages and 348 give 213 of 220, the same as without it. In
`tools/diff_core.py` 192 of 192 winners agree, and every row of its table for the mutations.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.373 to 8.370 (-0.003 [-0.012, +0.005]), with
431 runs won as before. Of the runs 47 differ: 26 of the 31 that ended with 342 and 21 of the 24 with 348. The
31 read 8.935 where they read 8.839 (+0.097 [-0.342, +0.536]), and the 24 read 9.625 where they read 9.542
(+0.083 [-0.604, +0.770]). That is too few runs to say what either is worth. Random stays at 1.250.

## Fireball, and the order of a unit's skills (2026-12-25)

**279 Fireball** (Mage, from level 5) gives each Mage a second skill: a ball of fire at its target, for 10 mana
and every 9 s. It does 170 Magical damage to everyone within 30 (the install's row says 20 mana and 120).

* **The ball.** `C_AttackSkill.Interact` (0x180a8e570) launches it and forgets the target, so the next cast looks
  for one anew. It flies at 250 and follows its target (`ProjectileDefaultStrategy.GetNextPosition`
  0x180e941d0). When the target dies, or is in the air or disguised, it goes to where that one was at the time.
* **The blast.** The ball hurts nobody. When it is down the clip `fireball-blast` starts, and its event comes
  0.08 s later. The clip hangs on the target (`AttachEffectToUnit`), so the centre is where the target is by then,
  alive or dead (`C_AttackSkill.MakeAoeDamage` 0x180a8ef30). Each unit of the target's side whose body is within
  the radius takes the damage, without a crit (0x180a8f070). The Mage may be dead by then.

**The order of a unit's skills.** A unit tries its actions by priority, and equal ones in the order it got them
(`C_Unit.AddAction` 0x18088f840). A skill with a class group stands at 300, any other at 200, and the attack at 0
(`C_ActiveSkill.priority` 0x180a8bdf0, `C_Action.priority` 0x180a82410). The Medic's retreat stands at 350, or at
250 for a Dodger. So a skill that a mutation adds comes after the class skill.

The sim had those two the other way round until today. That touches 5 Panic, 208 Stun, 220 ManaBurn, 222
OraStatBonus, 230 Animate, 237 Toss, 257 Venom, 262 Shield, 307 ShiftingEffect, 308 HumanBlinkAway and 323
StatBonusCast, on the classes with a skill of their own. An enemy's skills were right: they all stand at 200, and
the unit gets them from the last to the first (`C_Unit.Init`).

**Where it is in the code.** The priorities are constants in `sim/actions.py`. The ball is `Battle.throw_fireball`,
`_step_fireballs` and `_fire_blast` in `sim/battle.py`, and the core has the same names (`K_FIREBALL`). The core
takes the actions already in order.

**Checks.** 14 in `tools/validate_sim.py`, four of them sets of fights in both engines, and one that looks at the
order for every mutation that adds a skill. Three Mages and a swordsman fought four of each of 42 enemy classes,
four times each, and all 168 fights end with the same winner on the same tick in both engines (165 without the
mutation). In `tools/diff_core.py` 192 of 192 winners agree, and every row of its table for the mutations. Three
recorded runs were written again. With the old order put back and Fireball off, all of them replay as they were.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.370 to 8.364 (-0.005 [-0.037, +0.026]), with 430
runs won where there were 431. The order of the skills does nearly all of that: alone it reads 8.360
(-0.010 [-0.041, +0.021]) and changes 604 runs. Fireball adds +0.005 [+0.000, +0.009] and changes 25 of the 29 runs
that ended with it. Those 29 read 9.414 where they read 9.034 (+0.379 [+0.023, +0.736]), with whatever they took in
its place. Random stays at 1.250.

## A group that casts where it stands (2026-12-25)

Six mutations give a class a skill that a group of its units casts together, for one summon (`SummonSimple`).
363 and 364 were in the sim, but there one unit cast and the others only paid. Now the whole group casts, in both
engines, and the other four are in.

| mutation | class | group | summon | mana | cooldown | offered from |
| --- | --- | --- | --- | --- | --- | --- |
| 320 | Shooter | 3 | DalekConsumable | 5 | 18 s | level 5 |
| 360 | Warrior | 5 | SamuraiSummon | 15 | 30 s | level 5 |
| 361 | Tank | 10 | DeathKnightSummon | 25 | 50 s | level 9 |
| 362 | Dodger | 7 | BladeMailerSummon | 20 | 40 s | level 9 |
| 363 | Monk | 2 | CatBotSummon | 5 | 22 s | level 1 |
| 364 | Thrower | 2 | Fish | 20 | 20 s | level 1 |

The install's tables ask for twice the mana.

* **The groups.** `SimpleStrategy.CreateSubgroups` (0x180f8eb20) takes the units that are ready in the order of
  the list and makes full groups only. Nobody walks: each one's place is where it stands
  (`FindSubgroupPositions` 0x180f8f270, `C_SummonCSGroup.SetTarget` 0x180bbc3c0).
* **The start.** When the first of a group starts, all of them pay, their cooldowns begin and each fires its cast
  event (`C_SummonCSGroup.Start` 0x180bbb540). The summon begins to appear in that moment, two `pixelSize` to the
  right of the first unit in the group.
* **The wait.** Each unit plays its two cast clips and then stands still until the summon's spawn clip is over
  (`NC-SummonSimpleCSkill`, `IsStillChanneling` 0x180bbd260). That is 0.33 s for a Dalek and 1.08 s for a DeathKnight.
* **When something goes wrong.** A unit that cannot act, because it is stunned or pushed, holds the summon back for
  as long. It then casts again, for free. If one of them dies before the summon is there, the summon dies too
  (`DestroySubgroup` 0x1808c5120). Later it does not matter.

These are the Scientists' rules without the walk to a circle, and the sim runs them through the same code.

**Where it is in the code.** `Battle.group_circles` and `_group_in_order` in `sim/battle.py`, `GROUP_SUMMONS` in
`sim/actions.py`. In the core they are circles without places (`K_CIRCLE`, `Sim::group_in_order`), and
`K_SUMMON_GROUP` is gone.

**What the sim chooses.** The place of the summon is kept inside the room. What the game does with one outside it was
not read.

**Checks.** 42 more in `tools/validate_sim.py`, 13 of them sets of fights in both engines. In `tools/diff_core.py`
every squad with one of the six agrees in the winner, the tick and the damage in 24 of 24 fights, with the
grid's summon bonus too. Until now three Monks matched in 14 of 24. A full group and a swordsman also fought
four of each of 42 enemy classes, four times each:

| squad | same winner | same tick | same tick without the mutation |
| --- | --- | --- | --- |
| 3 Monks | 168 of 168 | 167 | 168 |
| 3 Throwers | 168 of 168 | 167 | 168 |
| 3 Shooters | 168 of 168 | 166 | 168 |
| 5 Warriors | 168 of 168 | 165 | 167 |
| 7 Dodgers | 166 of 168 | 157 | 157 |
| 10 Tanks | 168 of 168 | 153 | 148 |

The gaps that were followed (Warriors against Despot, Tanks against Mushrooms and Mancracks, Dodgers against
BruhKnights and Ostriches) all begin with a small difference in one position, which grows. For the
Tanks against Mancracks and the Dodgers against BruhKnights the oracle ends on the core's tick once its positions
are rounded to 32 bits. The recorded runs were written again. Only one of ten changed with the new cast, from its first fight with a
CatBot, and with the four new skills only what one shop shows.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.364 to 8.369 with the new cast (+0.005
[-0.013, +0.022], 105 runs differ), and to 8.372 with the four new skills (+0.003 [-0.004, +0.010], 35 differ).
The four are rare: 42 runs ended with one of them on either side, and those read 10.405 where they read 10.214
(+0.190 [-0.212, +0.593]). 436 runs are won where there were 430. Random is at 1.250.

## The Shooters' bombing (2026-12-25)

**357 ShooterBombing** (Shooter, from level 5) gives the Shooters a skill they share: 40 bombs of 450 Magical damage
and radius 5, one every 0.1 s, at random points within 70 of an enemy. It costs 10 mana (20 in the install's tables)
and has 40 s of cooldown. The game runs it with the code of the CannedDude's ClusterBombing, so reading it corrected
that skill too.

* **The start.** A Shooter goes for the nearest enemy, however far (`C_MassiveAttackSkill.ReadyToAct` 0x18064d9c0).
  The circle is moved inside the room when that enemy stands near a wall. The cast goes on if the target dies
  (`IsStillApplicable` 0x180579770), and the bombs fall where it was.
* **One at a time.** A side has one bombing. A Shooter that casts while it runs makes it 0.5 s longer and one bomb a
  second faster (`Interact` 0x18064dd60), and the bombs the new pace had due by then fall at once. So one to four
  Shooters drop 40, 49, 60 and 71 bombs. To join, a Shooter needs an enemy inside the circle, and it looks every
  0.15 s.
* **When its owner dies.** The bombing passes to the first living Shooter with the skill when the owner becomes a
  corpse, half a second after its death, and one bomb falls in that moment (`OnDispose` 0x18064e4f0). It does not
  matter if the new owner has cast. With no Shooter left it stops. A Shooter that Revival brings back keeps it.
* **The landing.** A bomb hurts when its clip says so, 0.14 s after it is dropped (`bullet-shower`), and it hurts
  whoever is there by then.

For the **CannedDude** this means two changes. Its bombs hurt 0.64 s after they are dropped (`cluster-bomblet`), where
the sim hurt at once. They also stop when it becomes a corpse, 0.92 s after its death, where the sim let all 15 fall.

A Shooter can hold 320 and 357 together, and until now `granted_class_skills` gave each class one skill. It now gives
one for each mutation held.

**Where it is in the code.** `Battle.add_barrage`, `join_shower`, `_bombard` and `_bomb_lands` in `sim/battle.py`, and
`shower_ready` and `effect_shower` in `sim/actions.py`. In the core they are `Sim::add_barrage`, `bombard`,
`bomb_lands`, `shower_ready` and `shower`, and the Shooters' skill is a kind of its own (`K_SHOWER`).

**Checks.** 20 more in `tools/validate_sim.py`, five of them sets of fights in both engines. A few Shooters and a
swordsman also fought four of each of 42 enemy classes, four times each:

| squad | same winner | same tick | same tick without the mutation |
| --- | --- | --- | --- |
| 3 Shooters, 357 | 168 of 168 | 168 | 168 |
| 6 Shooters, 320 and 357 | 168 of 168 | 165 | 167 |

The three gaps begin with a small difference in one position in a crowd, and no bomb is involved. In
`tools/diff_core.py` one, three and six Shooters agree in the winner, the tick and the damage in 24 of 24 fights each.
All ten recorded runs changed and were written again. The nine that the core plays change first in a fight with a
CannedDude, and the tenth is the start of one of them in Python.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.372 to 8.369 with the CannedDude's bombs (-0.003
[-0.056, +0.051], 1,141 runs differ), and to 8.384 with 357 (+0.015 [+0.006, +0.024], 38 differ). 39 runs ended
with 357 on either side, and those read 10.000 where they read 9.077 (+0.923 [+0.443, +1.403]). 431 runs are won
where there were 436. Random is at 1.250.


## The Shooters' aura on summons, BlindDefense and DodgeAura (2026-12-25)

**The Shooters' aura** (ASAura) gives attack speed to every unit of the side: 10, 20, 40 and 70% with 2, 3, 4 and 5
Shooters. The game keeps it on each unit that joins the side (`C_StatBonusCSGroup.OnInserted` 0x1808cc0c0), so what the
squad summons has it too, and the sim now gives it to them. The two mutations about it reach summons alone:

* **330 CSDoubleAura** doubles it on them (`C_CSAuraModifyMutation.SetupCsGroup` 0x1808fda80, 0x180511b70).
* **339 CSBoostAura** adds 10 to it (0x180510a60). Flat additions come before percentages
  (`SortSubscribers` 0x1808cadf0), so with both a summon has twice the aura and 20.

**667 BlindDefense** (Tank). A Tank that taunts gets 210 armour (120 in the install's tables), stands still and does not
attack for as long as the taunt lasts (`C_BlindDefenseMutation.OnTaunt` 0x1804fdee0, `ConstructStatus` 0x1804fe200).
The name has nothing to do with the blind status.

**341 DodgeAura** (Dodger). The units that are no Dodgers evade 4, 8, 12 or 16% of the blows, with 2, 3, 4 and 5
Dodgers (`SetupStatus` 0x1805ef5a0, `C_DodgeSkillStatus.SetupSkill` 0x1805f2590). Summons have it too.

**The wait between two attacks.** The game counts the seconds since the last swing began and asks if they reach the
attack period of that moment (`C_Action.Update` 0x180a86cd0, `C_DefaultAttack.OnAttackPeriodChanged` 0x1809105f0). The
sim counted the wait down at the new speed from the moment it changed. So a bonus on attack speed now shortens the whole
wait, the part that is over included. BlindDefense is what showed it: with an attack speed of 0 the wait never ends,
and the seconds still go on.

**Where it is in the code.** `aura_values`, `brace_stats` and `dodge_aura` in `sim/mutations.py`, and `attack_wait` and
`cool_attack` in `sim/battle.py`. In the core `P_BRACE` is BlindDefense, and the wait is `ActionState::cool_attack`.

**Checks.** 25 more in `tools/validate_sim.py`. Against four of each of 42 enemy classes, four times each, both engines
have the same winner in all 168 fights with the Shooters' two, with 667 and with 341. The tick is the same in 168, 162
and 167. All ten recorded runs were written again for the new wait.

**Levels.** The heuristic over the same 2,400 seeds goes from 8.384 to 8.358 (-0.026 [-0.092, +0.041]). The wait changes
2,250 of the runs. 18 runs ended with one of the four mutations on either side, and those read 11.722 where they read
10.556 (+1.167 [+0.419, +1.914]).

## LightningChance (2026-12-25)

**333 LightningChance** (Dodger, from level 9). When a Dodger hurts an enemy with a Physical blow, lightning strikes the
same enemy 40% of the time (`C_LightningChanceSkill.OnDamageCreated` 0x180644cf0). It does 23% of three times what a
Mage's own lightning does (`Cast` 0x180644e10), so it needs a group of Mages: 82.8, 138 and 276 Magical damage with 3, 4
and 5 of them, in the install's tables. The roll comes before the blow can be evaded, and the blow of a Reflection or
a splash does not count. It hurts 0.08 s after it is called, when its clip says so (0x180976010). 235 ChainLightning and
342 BlindingLightning work on these too (`C_BaseLightningMutation.PrefabEffectCreated` 0x1808fa0b0).

**Still different.** A Mage's own lightning also lands 0.08 s after the cast in the game, and in the sim it lands at once.

**Where it is in the code.** `Battle.call_lightning`, `lightning` and `chain_lightning`, `storm_of` in
`sim/mutations.py`, and `P_STORM` in the core.

**Checks.** 10 more. A squad of Dodgers and Mages has the same winner in both engines in 168 of 168 fights.

**Levels.** 8.358 to 8.359 (+0.000 [-0.000, +0.001]), 3 runs differ.

## The Tentacle's Tank skill (2026-12-25)

**273 Tank** (Tentacle, from level 9) gives the Cultists' Tentacles the skill of the Tanks: 15 mana, 18 s of cooldown, 50%
armour and 10 less speed for 5 s, and a taunt on the enemies within 90 of it. It needs one within 70. It has the code
of the TankWithBlock's (`C_TankMutation` 0x180870090, `C_TankSkill.Interact` 0x180bc4810). Two things set it apart from
the class skill. It belongs to no group (`M_Action.set_csGroup` 0x18068a070 is called for class skills alone), so one Tentacle casts it by
itself, and its numbers are the row's.

**Where it is in the code.** `granted_actions` in `sim/battle.py` gives a summoned unit what a mutation adds. In the core
it is a `K_BUFF_SELF` with a range, as for TankWithBlock.

**Checks.** 9 more. Three Cultists and a swordsman have the same winner in both engines in 168 of 168 fights.

**Levels.** It stays at 8.359. 5 runs ended with it, and it changes 6.

## PlagueAntiHeal, and the bonuses that go with a heal (2026-12-25)

**234 and 331** give a bonus to whom the Medic heals: 50% attack speed for 3 s, and 40 damage for 7 s (30 in the install's
tables). Both counted as done and did nothing. They ask for damage of the type HealClassSkill, and in the sim a heal set
off no such bonus. In the game a heal is a damage of its own type (`C_HealCSkill.CreateDamage` 0x180729770, type 0x208),
and a BuffAttack hears of each damage as it is made (`C_BuffAttackSkill.OnDamageCreated` 0x180508880). What is left of a
heal and passed on is a new one, so each unit healed gets the bonus. 234 is on offer from level 1.

**238 PlagueAntiHeal** (Medic, from level 9) puts another skill in the place of the heal
(`C_PlagueAntiHealSkill.Init` 0x180699790, `C_PlagueHealCSkill`). The Medic walks to the nearest enemy and does it twice
the heal as Magical damage (the same as the heal in the install's tables). Range, cooldown and mana stay those of the
heal, nothing is passed on, and no ally is healed any more. The other mutations about the heal turn round with it:

* 234 and 331 slow the enemy's attacks and lower its damage, by as much as they would have given an ally.
* 325 CSHealMana takes its mana from the enemy (0x180512180), and 352 CSHealPurify cleanses the Medic itself
  (0x180512610).
* 359 Overheal lowers the enemy's maximum health by the damage of each cast, for good
  (`C_MaxHealthCompositeStatus.ApplyStatus` 0x18064f390). The maximum never goes under 1, the health itself
  stays, and Purification ends it.
* 233 gives it its longer range too, and a unit with 258 MedicRetreat still goes to such a Medic.

**Where it is in the code.** `effect_plague` and the end of `effect_heal` in `sim/actions.py`, `Battle.before_plague` and
`wither`, and `K_PLAGUE` in the core.

**Checks.** 19 more. Three Medics and a swordsman have the same winner and tick in 168 of 168 fights with 238, 325, 352
and 359. With 234 and 331 the winner is the same in 168 and the tick in 166, as without them.

**Levels.** 8.359 to 8.360 (+0.001 [-0.007, +0.010]), 50 runs differ, 47 of them among the 53 that ended with 234.

## Juggernaut (2026-12-25)

**304 Juggernaut** (Warrior, on offer from level 1) was left out of the sim since 6 November, with the note that it has no
damage of its own. That was wrong. An attack skill without a number takes its unit's damage and follows it
(`C_AttackSkill` 0x180a8df40, `OnUnitDamageChanged` 0x180a8e4d0). `tools/audit_mutations.py` and the count of rows that do
nothing both missed it, since the row has a handler. A sweep that runs the same fights with and without each row found
it.

* **The cast.** 15 mana (30 in the install's tables) and 8 s of cooldown, both paid as it starts
  (`CastCommitPoint` 0x18032e6e0). It needs an enemy within 20.
* **The blows.** One a second for 7 s, seven in all, each with the Warrior's damage of that moment as Magical damage
  (`Update` 0x18090ddd0, and the last from `Interact` 0x18090d7e0). The multiplier of an attack is not in it
  (`CreateDamage` 0x180a8f240), so the damage that the escalation adds does not count.
* **The target.** One enemy, wherever it has gone. When it dies the skill turns to the nearest enemy at any distance
  (`IsStillApplicable` 0x18090d990).
* **The walk.** The Warrior goes after its target meanwhile, as one that attacks does, and stands once their middles are
  within 20 (`BT.DefaultAttack.Move` 0x18074ce30, tree `NC-SkillWalking`).
* **The end.** A stun or a push ends the cast, and nothing is given back. A silence does not end it.

What hangs on a cast hears of it at the start, when it is paid for.

**Where it is in the code.** `make_juggernaut`, `juggernaut_start` and `juggernaut_still` in `sim/unit_skills.py`,
`Battle.advance` and `strike_on`, and `K_JUGGERNAUT` in the core.

**Checks.** 13 more. Three Warriors and a swordsman have the same winner in both engines in 168 of 168 fights and the same
tick in 167 (166 without the mutation). In `tools/diff_core.py` it agrees in 16 of 16 fights at each of the three sizes.

**Levels.** 8.360 to 8.355 (-0.005 [-0.018, +0.008]), 123 runs differ. 49 runs ended with it on either side, and those
read 8.755 where they read 8.898 (-0.143 [-0.769, +0.483]), too few to tell. With all five changes of this day's last part
the heuristic goes from 8.384 to 8.355, 410 runs are won where there were 431, and random is at 1.250.
