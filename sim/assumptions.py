"""Every unverified number in the battle sim, in one place.

Anything here is a guess that has not been read out of the game binary or its
data. They are collected so calibration has a single surface to attack, and so
nothing silently hardens into a "fact". Each entry says what it is, why it is
uncertain, and how to settle it.

Facts that HAVE been verified live in the code that uses them, with a comment
pointing at the source (the decompiled method, or the data file).

`tests/test_assumptions.py` has a test for each entry, written for the value it
has here. Changing a value, or adding an entry, fails there until its test follows.
"""
from dataclasses import dataclass


@dataclass
class Assumptions:
    # Unity's default fixed timestep. The game may override it in
    # ProjectSettings/TimeManager, which the bundle export did not include.
    # Settle by: reading TimeManager.asset from a full-game AssetRipper export.
    tick_hz: float = 50.0

    # Units.json AttackSpeed is 0.3-2.0, clustered hard at 0.5. Read here as
    # attacks per second, so 0.5 means one swing every 2 s. It could instead be
    # a cooldown in seconds (0.5 s per swing), which is 4x faster.
    # Settled 2026-12-10 on a recording: a crossbow and a stone-sword, both 0.5
    # on the unit panel, attack 2 s apart.
    attack_speed_is_rate: bool = True

    # Target selection. Nearest living enemy, re-evaluated when the current
    # target dies. The real rule comes from the behaviour trees and may weight
    # threat, class, or current attacker.
    # Settle by: reading BT.DefaultAttack.ReadyToAct's target resolution.
    targeting: str = "nearest"

    # The default-attack tree plays the attack animation, lands the attack as
    # it ends, then plays the recovery. Both are clips of the unit's own
    # (`sim.attacks`). This pair is only for a unit or a skill without known
    # clips, which is every one of them when the game's data is not there.
    attack_anim_s: float = 0.417
    recovery_anim_s: float = 0.750
    spawn_anim_s: float = 0.5

    # When the cooldown starts. `M_Action` carries both `cooldown` and
    # `elapsedCooldown` -- elapsed time since the cast, not a countdown begun
    # after recovery -- so the sim starts it at StartExecution and lets it run
    # through both animations, which are never longer than it
    # (`Battle.animation`). The cycle is then the attack period, which for the
    # common AttackSpeed 0.5 is a clean 2 s.
    #
    # The alternative reading, starting it at AfterRecoveryAnimation, would
    # make the cycle their sum (3.17 s) and would mean AttackSpeed does not
    # correspond to the observed swing rate at all. That is why this reading
    # was chosen, but it has not been confirmed in the binary:
    # BT.DefaultAttack.AfterRecoveryAnimation.OnUpdate only chains to the base
    # BTAction, so whatever sets the cooldown lives in the action controller.
    # Settle by: finding what writes M_Action.cooldown for a default attack,
    # and whether elapsedCooldown advances during a cast.
    cooldown_starts_at_swing: bool = True

    # Projectile flight speed, world units/s, for a unit whose own projectile
    # is not known (`sim.attacks`).
    projectile_speed: float = 300.0

    # Mana. The mechanism is verified: CS_Damage.InflictDamage tests
    # DamageType.Mana (0x20) and routes that branch to get_mana/set_mana, so
    # mana is delivered through the damage pipeline rather than regenerating.
    # What is NOT known is who creates that Mana-type damage and how much, so
    # these two rates are guesses. Units.json `Mana` is read as the maximum.
    #
    # Impact is limited for most class skills because their cooldowns (11-30 s)
    # bind well before mana does; it matters most for the cheap, short-cooldown
    # skills.
    # Settle by: finding what creates a DamageType.Mana M_Damage and with what
    # amount (M_ManaAttackStatus.Setup is the likely place).
    mana_per_damage_dealt: float = 0.5
    mana_per_damage_taken: float = 0.5

    # The order of positions in `openPositions` and on the grid. `Adjust` and
    # `CloseLoops` draw from and walk them, and the sim keeps one dictionary
    # in insertion order where the game keeps a list that positions leave and
    # rejoin at the end; and `RoomNode.distance`, which orders the dead ends, is
    # read here as the walk from the seed (or any room once the seed is cut).
    # Settle by: reading `AddOpenPosition` and the writers of `distance`.
    map_adjust_order_approximate: bool = True

    # How a shelf is drawn, beyond what `MUTATION_SHOP` settles (the shelf of 3,
    # one take, two rerolls are read out of `C_Room..ctor`). The game's pool is
    # per mutation *and per class*, and that part is ported: an offer is one
    # (id, class) pair (`RunState.draw_mutation`). What stays assumed: every
    # mutation is unlocked (`Stats.MutationUnlocker.GetMutationState` filters
    # the pool by the player's save), the treasure kind drawn first
    # (`GetElementUsingHistory<string>` over the level's treasures) is always
    # the shop's own, a dialog's `GiveMutation` picks its class the way a shelf
    # does, and a shelf is drawn when the shop is first entered rather than
    # when the level is built. In Default the last changes nothing, since no
    # level has two mutation sources, unless the grid adds altars to one.
    # Settle by: reading `MutationUnlocker.GetMutationState` against a save,
    # the treasure-kind draw in `TryGetTreasureParameters` and
    # `C_GiveMutationEvent.Apply`.
    mutation_pool_by_id_all_unlocked: bool = True

    # ChanceIncrease raises each chance a unit carries once. The game decorates
    # the `chance` of every held mutation (`C_ChanceIncreaseMutation`) and,
    # through `C_ChanceIncreaseSkill`, of every action and passive skill on its
    # units; a mutation that hands its unit a skill of its own (Evasion, say)
    # may pass through both, if the skill reads the mutation's decorated value.
    # Settle by: reading how `C_PassiveSkillMutation` builds the unit's skill
    # model from the mutation's.
    chance_increase_applies_once: bool = True

    # The order among equal keys in `LevelGenerator`'s sorts. `ChoosePortals`
    # sorts the room list by average distance twice and its candidates by
    # spread once, and `List.Sort` is an introsort, which does not keep equal
    # elements in order; which of two equally spread dead ends gets the portal
    # is therefore not recoverable. `sim/mapgen.py` uses a stable sort.
    # Settle by: nothing short of running the game's sort on the same list.
    map_sort_ties_stable: bool = True

    # The order of `LevelGenerator.rooms` when `ChoosePortals` walks it unsorted,
    # which it does to top its candidates up whenever there were already enough
    # dead ends. The game's list is in the order `CreateRooms` made the rooms;
    # the port walks `Generator.rooms()`, the order positions were first
    # touched, which is close to that but not shown to be the same.
    # Settle by: reading `LevelGenerator.CreateRooms` (off 0x673f50).
    map_room_list_order_by_touch: bool = True

    # Consumables, where the port has to choose. (1) A RoomCleaner is used in
    # the room it clears, during the placement stage, after the pack is on
    # screen; the sim has no stage between entering and fighting, so it is used
    # beforehand and spent on the next room entered, which decides it without
    # seeing the pack. (2) A resurrected unit comes back whole; `ResurrectData`
    # carries a `health` field whose writer was not read. (3) AntiHunger lasts
    # one fight (`WaitExpire` was not read in full). (4) The shelf draw is
    # weighted by how often the level lists a consumable, without the
    # `WeightedList` history that discourages repeats. (5) A Teleport with no
    # hidden room left goes to any other room. (6) The run layer picks the
    # target of a one-unit heal: the most wounded.
    # Settle by: modelling the placement stage as its own decision, and reading
    # `C_Room.CreateCorpse` and `C_AntiHungerConsumable.WaitExpire`.
    consumables_used_before_entering: bool = True

    # Dialogs, where the port chooses. (1) A node with a single choice is taken
    # without spending a policy step; no information is lost, the game only
    # waits for a click. (2) A dialog closes after 40 choices, since
    # `GuidingStone` can loop back to its start for ever. (3) A dialog's
    # `RemoveUnit` never removes the last human. (4) `GiveItem` goes to the
    # bare human who gains most, or to the stash, as a bought item does; the
    # game hands it to the player to place. An item adds the same Power at every
    # level, so it is always the first of them. (5) The pool draw is uniform over
    # the dialogs that can start; `M_Dialog.weight` is unset in the shipped
    # file. (6) Text interpolation is ignored, except where a variable also counts
    # something (`numberOfUnitsToGive`, `itemCost`, `foodToRemove`). (7) A `DejaVu`
    # rewind spends the DejaVu (whether `PrepareData`'s save still carries it
    # was not read) and keeps the random stream running, since a reloaded
    # game does not replay its fights bit for bit.
    # Settle by: reading `C_Dialogs.Choose`, `GiveItem.Apply` and `RemoveUnit.Apply`
    # in full.
    dialogs_single_choice_auto: bool = True

    # Quests, where the port chooses (`sim/quests.py`). (1) The quest of a level
    # is drawn uniformly from its shortlist; the game's `DynamicWeightedList`
    # is static across the runs of one launch and biases against a quest drawn
    # in an earlier run, which independent runs cannot carry. (2) The five
    # Novices the Pit kills are the first five in squad order; the game kills
    # whoever stands on the room's first five `guaranteedPositions`, which the
    # dungeon placement decides and the sim does not model. (3) A quest
    # companion (the Sci Zombie, the Rat) takes no experience and no items,
    # and counts as a unit for food; `C_Team.GetExperience`'s eligibility and
    # the trait `InitZombie` sets were not read. (4) A quest prop
    # (`cube-part`, `rat-flute`) is a flag on the quest, since the sim has no
    # inventory. (5) A human `ReplaceUnit` turns into the Zombie loses the item
    # it held; `C_Player.DownGradeUnit` was not read for where it goes. (6) A
    # secret room's mutation shop (level 7) is left empty: its pool is named
    # `secret` and its first slot is the `goldinsecretroom` treasure, and no
    # shipped ruleset defines either (no `Pool` column value, no `Treasures`),
    # so what the game shows there was not settled. (7) The room
    # the Reaper's hater or the runaway Bot is in shows on the map once that
    # room is revealed; how the game shows a runaway was not read. (8) A fight
    # a quest starts (the hater, the Bot) puts its unit in e1 of a random
    # layout, since the room's own layout is the pack's and these have none;
    # the Sword's twin joins the boss in e1. (9) The Flight quest's cannon
    # costs no food, the way a teleport does not; the flight's path was read
    # for its health loss and not for `C_Food.Move`.
    # Settle by: reading `C_UnitLayout`'s use of `guaranteedPositions`,
    # `C_Team.GetExperience`, `C_Player.DownGradeUnit`, the minimap's quest
    # markers and `C_FlightQuest.ShootUnit`, and `C_MutationShop.CreateMutations`
    # with an empty pool.
    quests_partly_ported: bool = True

    # A fight is called a draw if neither side dies within this long. The game
    # has no timeout: `C_Fight._Fight` escalates instead (BattleFury from
    # 120 s, DyingDot from 180 s; see `sim.battle.MIDDLE_FIGHT_TIME`), which
    # ends a fight in which anyone can still be hurt, so this is only a guard.
    # 120 s, the old value, was the escalation's start read as an end.
    # `_LONG_TIME_WITHOUT_DAMAGE` needs nothing here: after 8 s (12 against
    # the final boss) with no damage dealt, the game logs an error, allows 4 s
    # more, then calls `C_Team.CheckDeath(force: true)` on both sides, and
    # `force` only kills a side whose every unit is Unrendered (trait bit
    # 13), a state the sim does not have. So a stalemate runs on into
    # DyingDot in the game as it does here. 600 s is never reached by a fight
    # in which DyingDot can hurt someone.
    max_fight_seconds: float = 600.0

    # DyingDot's tick is a source-less Magical damage: the sim applies the
    # resistance and the mana for damage taken, and skips the dodges, the
    # evasions and the spirit link. The evasion of a unit in MedicRetreat is the
    # one that counts here, since it takes every type of damage.
    # Settle by: `C_DyingDotStatus.get_DamageType` (0x180323850) says Direct, which
    # no resistance lowers, and the damage does go through `CS_Damage.Apply`. What
    # is left to read is which dodges and links take a Direct damage.
    dying_dot_skips_avoidance: bool = True

    # `ClassDiversity` is applied once, before the fight. The game subscribes to
    # fight start and re-picks its target when that unit dies, so a squad that
    # loses the buffed unit gets the bonus back on someone else; here it is lost
    # with them. Cheap to change if it turns out to matter -- it is one call to
    # `diversity_target` per death.
    # Settle by: nothing to settle; this is a modelling choice, not a guess at a
    # number.
    class_diversity_repicks_on_death: bool = False

    # A Health stat bonus keeps the unit's share of health, when it lands and
    # when it ends. Settled 2026-12-18 in the binary: `CS_Units.AddStat` and
    # `RemoveStat` (a flat bonus, 0x180529d80 and 0x18052a190) and
    # `RecalculateStatMult` (a percentage, after `AddStatMult` or
    # `RemoveStatMult`, 0x18052b120) read health / totalMaxHealth before the
    # change and set health to totalMaxHealth times that share after it, and
    # mana the same way. Their only callers are `C_StatBonusStatus.ApplyStatus`
    # and `RemoveStatus`. A change of value (`OnValueChanged`) is a
    # RemoveStatus and then an ApplyStatus, and at the end of a fight
    # `C_Status.AfterFight` disposes every status whose `StatusScope` is not
    # Permanent, which reaches RemoveStatus through `Deactivate`. So a unit at
    # half health given +200 Health gains 100 hp, and one at full health whose
    # bonus ends is at full of the lower maximum. `Agent.follow_max` in the
    # oracle, `Agent::follow_max` in the core.
    health_bonus_heals: bool = True

    # A MegaNovice that splits at the end of a fight takes its running Health
    # buffs back out (`afterFightHealth = max(1, (health / healthMult -
    # healthBonus) / count)`, `Battle.break_apart`), and keeps the grid's
    # summon bonus, which both engines build into its maximum. In the game
    # that bonus is a StatBonus status (`C_StatBonusMutation.OnTeamInserted`),
    # so if it is still on the MegaNovice when `BreakApart` runs it sits in
    # `healthMult` and comes back out with the buffs; then each Novice walks
    # out with less than it does here. Only Novicator (306) with a grid
    # summon node reaches it.
    # Settle by: reading where the summon bonus status sits against
    # `C_AbsorbingSummonCSGroup.OnSummoned`, which replaces the MegaNovice's
    # numbers, and whether it is still there at `BreakApart`.
    break_apart_keeps_summon_bonus: bool = True

    # A frightened unit runs for the wall straight away from the nearest enemy,
    # which the game finds with a ray against its colliders. Here the walls are
    # the edges of the room's `ROOM_SIZE`. The colliders were not measured, and
    # little hangs on them: the unit goes to the nearest node its body fits on,
    # one or more from the edge, not to the wall. That a fear breaks off the
    # swing under way is this sim's choice as well.
    # Settle by: the wall colliders of a room's prefab.
    fear_runs_to_the_room_edge: bool = True

    # `C_VampirismSkill.Addon.OnApply` divides the heal by one plus the length
    # of a list carried on the damage and heals each of its members as well as
    # the attacker -- the Healers vampirism variant. Nothing in this sim fills
    # that list, so the attacker keeps the whole heal.
    # Settle by: finding what fills `M_Damage`'s list at 0x28.
    vampirism_shares_with_healers: bool = False

    # `KnockbackDamageAddon` carries a `KnockbackType`, Push or Fly, and the
    # sim gives both the same arc: away from the attacker, decelerating. Fly
    # probably crosses units and terrain where Push shoves along the ground.
    # Settle by: reading C_Unit.ApplyKnockBack's use of the type.
    knockback_type_is_uniform: bool = True

    # A knockback with a Radius knocks the victim's whole team back, and this
    # pushes each of them away from the attacker. The game may instead push
    # them away from the impact point, which differs for a unit standing
    # between the two.
    # Settle by: reading the direction M_Knockback.Get is given per unit.
    knockback_radius_pushes_from_attacker: bool = True

    # `ExplodeAddon.OnApply` centres its radius check on a position taken from
    # the damage; this sim uses the victim's, which is the same point unless a
    # projectile is resolved somewhere other than where its target stands.
    # Settle by: identifying the field the addon reads for the centre.
    explosion_centred_on_the_victim: bool = True

    # Every chance in the game is `PseudoRandom.Get`, a shuffle bag that spaces
    # successes out; this sim rolls uniformly. Over a fight the rates match, but
    # a bag cannot miss five times in a row where a uniform draw can.
    # Settle by: porting PseudoRandom, which needs its internal state layout.
    pseudo_random_is_uniform: bool = True

    # Cultists and Scientists summon in threes, each three round a circle
    # (`Battle.group_circles`). Two things about it are choices of this sim:
    # who goes with whom when there are more than three (the game looks for the
    # threes with a random swarm, `GroupSplit`; here a fixed search takes the
    # tightest); and which free cell a circle moves to when its own place is
    # taken (the nearest, ties by row and column).
    # Settle by: a recording of six or more Cultists casting.
    circles_are_the_tightest_threes: bool = True

    # A unit in the Plant's mouth (`Agent.swallowed`) keeps its statuses and
    # counts for its side, and nobody can go for it: that much was read. What
    # else it is still part of is this sim's choice. A shot already on its way
    # to it is dropped; the nodes it held are free; an effect on a whole side
    # passes it by, while its own reactions, burns on it and the count of the
    # living go on; it does not break up a circle of three; and one that dies in
    # there and comes back stands where it was swallowed. A unit is also taken
    # to be Big when its class or its item says so.
    # Settle by: a recording of a Plant against a shooter's target and a Tank.
    swallowed_unit_is_out_of_reach: bool = True

    # The Leeches a LeechSummoner hatches (`Agent.inert`) stand in the way and
    # wait to be eaten: that nothing can go for them or hurt them was read. The
    # sim takes them out of everything else as well: an effect on a whole side
    # passes them by, and so do the escalation of a long fight and burns. The
    # game also stops hatching when a side has 240 units, which is left out.
    # Leeches that hatch on one tick come out in the order of their carriers.
    # Settle by: a recording of a long fight against a LeechSummoner.
    leeches_only_stand_and_wait: bool = True

    # A SwoopBird whose target dies on the way picks another at random. The game
    # looks at the units that taunted it first, and a bird can only be taunted
    # that way while it is in the air; the sim gives a taunt to the default
    # attack alone, so the bird picks among all of them. And a bird within 0.01
    # of its target's body has landed (`SWOOP_TOUCH`), where the game leaves it
    # to rounding whether one more step of about a pixel is due.
    # Settle by: a recording of SwoopBirds against a Tank.
    swoop_picks_among_everybody: bool = True

    # How a unit is picked up, how it flies and what its landing does were read
    # (`Agent.thrown`). The rest is this sim's choice. The thrower faces the
    # place it throws at, which side of it the flight starts from. A unit whose
    # landing clip has no event touches the ground as the flight ends, where the
    # game waits for the next event of whatever it plays. A push does nothing to
    # a unit in flight, and it is in nobody's way until it is up again. A member
    # of a circle of three that is thrown does not break the circle up. And the
    # Claw throws inside the layout of the one pack it is met in (`TOSS_ROOM`).
    # Settle by: a recording of Throwers with mutation 237.
    thrown_unit_is_in_nobodys_way: bool = True

    # When a unit with Revival dies and comes back, and with what, was read
    # (`Battle._fall`). The game clears "all other traits" at the return, and
    # nothing was found that ends a status at the death, so here the timers run on
    # while the unit is down: a bonus, a burn or an anti-heal is still there if it
    # has time left, and a stun, a silence, a panic or a taunt is over. BattleFury
    # and DyingDot keep the beat they had. A unit that also has ResurrectionChance
    # tries that first, and it stands up on the tick it died, where the game plays
    # the same 1.8 s. The unit keeps its place in the order of its side.
    # Settle by: a recording of a unit that comes back with a long bonus on it.
    revived_unit_keeps_its_timers: bool = True

    # In the last boss's room the game makes the unit of BeforeFightSummon half a
    # second later than elsewhere, or once the fight is no longer paused for
    # Despot's speech if that takes longer (`WaitForDespotDialogToEnd`). The speech
    # is taken to be the longer of the two, so the unit is there from the start.
    # Settle by: a recording of the last boss with mutation 249, 250 or 251.
    last_boss_speech_outlasts_the_summon: bool = True


DEFAULT = Assumptions()

# Verified constants, kept here only because several modules need them. All in
# world units; where each was read is in notes/reference-sim.md, "Scale".
CELL = 24.0             # a cell of a room layout, where units are placed
NODE = 6.0              # a node of the grid they walk on ("nodeSize")
ROOM_SIZE = 480.0, 209.0        # `WalkableArea`, the same in every room
RANGE_UNIT = 16.0       # one point of the Range stat
MELEE_RANGE = 8.0       # the range of a unit whose Range stat is 0
BODY = 8.0              # `pixelSize` per point of Size: reach and areas
AVOID = 6.0             # RVO radius per point of Size: keeping apart
PICK_NEXT = 12.0        # `pickNextWaypointDist` per point of Size
HOLD = {1: 12.0, 2: 16.0, 3: 24.0}      # half the square a standing unit holds, by Size
