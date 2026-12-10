"""Every unverified number in the battle sim, in one place.

Anything here is a guess that has not been read out of the game binary or its
data. They are collected so calibration has a single surface to attack, and so
nothing silently hardens into a "fact". Each entry says what it is, why it is
uncertain, and how to settle it.

Facts that HAVE been verified live in the code that uses them, with a comment
pointing at the source (the decompiled method, or the data file).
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

    # Agent radius, as a fraction of a tile per point of Meta.Size (1, 2 or 3).
    # Size 1 -> 6 world units across -> radius 3.
    #
    # This CONTRADICTS the shipped prefab, where Swordsman (a Size 1 class)
    # has RVOController.radius 6. It is set from Size anyway because radius 6
    # is empirically impossible: two such agents can never be closer than 12
    # apart, and the in-range test is centre-to-centre, so every one of the
    # five shipped Dodger weapons (reach 9), octopus-claws (reach 6) and 29
    # unit rows including both Despot boss forms could never land a single
    # hit. Those classes plainly work in the real game.
    # Settle by: checking whether RVOController.radius is scaled at runtime, or
    # whether the attack range test uses surface distance for these units.
    agent_radius_per_size: float = 3.0

    # Extra reach beyond touching, for a unit whose Range stat is 0, and the
    # floor of a ranged unit's reach: `Battle.effective_range` gives a ranged
    # attack max(range, both radii + this). Since 2026-11-22: 12 classes
    # (MegaNovice, Samurai, DeathSword, both Despot2 forms, ...) have Range x 6
    # equal to their own radius and could never land a hit centre-to-centre.
    # Settle by: the same composed-range question as below.
    melee_margin: float = 1.0

    # 88 of 168 unit rows have Range 0, and melee weapons add none, yet
    # BT.DefaultAttack.ReachedTarget tests `SkillRange^2 > sqrDistance` on plain
    # centre-to-centre distance, which range 0 can never satisfy. So melee gets
    # its reach from somewhere this sim has not found yet.
    #
    # Two RVO agents of radius 6 cannot come closer than 12 apart, so any melee
    # reach below 12 means melee units never land a hit at all. The value here
    # is therefore contact distance plus a small margin -- physically the right
    # shape, but it is a guess, not a read value. Skills.json's melee row
    # carries Range 0.5 (3 world units), which cannot be the whole story for
    # exactly this reason.
    # Narrowed, not closed. What is now known:
    #   * M_Unit has BOTH get_baseRange and get_range, so range is a composed
    #     reactive property, not the raw stat.
    #   * M_Unit has `pixelSize`, a settable per-unit body radius, and
    #     `GetFreePosition(float pixelSize, ...)` uses it for placement.
    #   * DistanceUtils has two checks: SqrDistance (centre-to-centre, what
    #     BT.DefaultAttack.ReachedTarget uses) and InRadius, which DOES call
    #     get_pixelSize. So the game has a radius-aware path.
    #   * Meta.Size (1/2/3) tracks the "Big" attribute exactly.
    # So the pieces for a radius-aware reach all exist; what has not been found
    # is the composition that feeds `range`, because it is assembled at runtime
    # from registered contributions rather than written in one place.
    # Settle by: finding what registers a contribution into the unit's range
    # property, or what seeds pixelSize, or by timing an in-game fight.

    # Target selection. Nearest living enemy, re-evaluated when the current
    # target dies. The real rule comes from the behaviour trees and may weight
    # threat, class, or current attacker.
    # Settle by: reading BT.DefaultAttack.ReadyToAct's target resolution.
    targeting: str = "nearest"

    # The default-attack tree is a three-phase cycle: StartExecution plays the
    # attack animation, AfterAttackAnimation lands the damage, then a recovery
    # animation plays and AfterRecoveryAnimation starts the cooldown. Both
    # phases are WaitForAnimation nodes, so the true durations are per-unit
    # animation clip lengths, not constants.
    #
    # The clip lengths ARE extractable -- 312 of them came out of the export
    # with real m_StopTime values -- but they are effect and status clips. The
    # unit attack clips live in a bundle that has not been ripped yet, so these
    # stay constants for now. The 0.417 / 0.750 pairing mirrors the cast/
    # cast-recovery clips that did come out, which is suggestive, not evidence.
    # Settle by: ripping the bundle holding the unit animation clips and
    # resolving each unit's animator overrides to its attack/recovery pair.
    attack_anim_s: float = 0.417
    recovery_anim_s: float = 0.750
    spawn_anim_s: float = 0.5

    # When the cooldown starts. `M_Action` carries both `cooldown` and
    # `elapsedCooldown` -- elapsed time since the cast, not a countdown begun
    # after recovery -- so the sim starts it at StartExecution and lets it run
    # through both animations. The cycle is then
    # max(attack_period, attack_anim + recovery_anim), which for the common
    # AttackSpeed 0.5 is a clean 2 s.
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

    # Projectile flight speed for ranged attacks, world units/s. Real values
    # live on the V_Projectile prefabs.
    # Settle by: reading the projectile prefabs' speed fields.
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

    # `M_Room.expectedPower`. `C_Rooms.CalculatePower` gives every room a share
    # of `(num - 1) * PowerPerRoom` by the same weights it splits the gold with,
    # including the shops -- but what reads that field was not found, and using
    # it as the enemy budget makes level 1 unplayable (the first food shop would
    # hold 1,389 Power against a starting squad of 750). So the enemy budget
    # stays `PowerPerRoom * DefaultMult|BossMult` and shops hold no enemies,
    # which is also what `EnemyPacks.RoomType` supports: it has `Default` and
    # `Boss` rows and no shop row.
    # Settle by: finding the read of `M_Room.expectedPower`.
    shops_hold_no_enemies: bool = True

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
    # level has two mutation sources.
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
    # game hands it to the player to place. (5) The pool draw is uniform over
    # the dialogs that can start; `M_Dialog.weight` is unset in the shipped
    # file. (6) Text interpolation is ignored, except where a variable also counts something
    # (`numberOfUnitsToGive`, `itemCost`, `foodToRemove`). (7) A `DejaVu`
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
    # evasions and the spirit link, which `CS_Damage.Apply` may or may not
    # run for a status's damage.
    # Settle by: reading `CS_Damage.Apply` for a damage with no source.
    dying_dot_skips_avoidance: bool = True

    # `ClassDiversity` is applied once, before the fight. The game subscribes to
    # fight start and re-picks its target when that unit dies, so a squad that
    # loses the buffed unit gets the bonus back on someone else; here it is lost
    # with them. Cheap to change if it turns out to matter -- it is one call to
    # `diversity_target` per death.
    # Settle by: nothing to settle; this is a modelling choice, not a guess at a
    # number.
    class_diversity_repicks_on_death: bool = False

    # A Health stat bonus raises the ceiling without granting the hit points.
    # `M_StatBonusStatus` is a stat contribution and nothing found says the
    # current value follows the maximum up, so a unit given +200 Health gains
    # room to be healed into rather than 200 hp.
    # Settle by: finding what M_Unit.health does when totalMaxHealth changes.
    health_bonus_heals: bool = False

    # A panicked unit stops acting and stays where it is. NC-Fear is a tree of
    # its own that the runtime overlays, and it is not inside NC-BaseUnit, so
    # building the base tree never reaches `PanicInPlace` or `PanicFollowPath`;
    # panic is enforced in `Battle.step` instead, with the fleeing left out.
    #
    # The fleeing is probably the point. Both shipped `Panic` rows carry
    # `speedBonus 50` -- a number only a fleeing unit would use -- and both
    # carry `Duration 99999`, which under this model removes the target from the
    # fight permanently rather than sending it running and letting it come back.
    # So Rat and PoringSmall2 are stronger here than they are in the game.
    # Settle by: modelling NC-Fear's panic target, or timing a Rat in game.
    panic_flees: bool = False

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


DEFAULT = Assumptions()

# Verified constants, kept here only because several modules need them.
# Source: the A* graph caches, "nodeSize": 6, and Int3's 1000-unit fixed point.
TILE = 6.0
