# The road to a complete sim

The goal is every mode and every feature of *Despot's Game*, not a subset chosen
for what an RL agent happens to need. This file is the plan for getting there
and the standard for calling it done.

## Phase 0 — the scope, measured rather than guessed

`tools/coverage.py` enumerates every shipped table against what `sim/` and `rl/`
actually read. Run 2026-09-02:

    91 tables, 1,749 distinct column names, 648 never mentioned (37%)
    28 tables this sim never names at all
    606 C_ and 584 M_ classes in the dump, 26 and 30 mentioned here

**A correction, because the first run of this tool was wrong and the wrong
number was briefly planned against.** It did a plain substring scan and reported
850 misses and `Skills.json` as 23 columns of which the sim reads one. Both were
artifacts: `Param1Name` is reached through `row.get(f"Param{i}Name")`, `Q7Prob`
through `f"Q{q}Prob"`, `DamagePerLevel` through `f"{key}PerLevel"`. The tool now
walks the AST for f-strings, and `Skills.json` reads **21 of 23**.

The remaining numbers want reading carefully too:

- `Meta.json` alone is 553 of the 1,749 columns and 308 of the 648 misses,
  because its keys are class *names*. Excluding it, column coverage is about
  **72%** and the miss list is 340 rather than 648.
- The C_/M_ class counts flatter the gap in the other direction: much of the
  dump is view, tooltip and audio code a headless sim should never have.

**So the shape of the work is structural, not column-level.** The sim reads most
of the columns of the tables it knows about. What is missing is whole
subsystems: quests (13 of 31 columns, table never named), dialogs (table now
located and decoded, nothing implemented), consumables, and the entire
`Arcade/` and `Chips/Hard/` trees.
The batches below are organised around that.

## How much to land at once

The instinct to implement everything together is right about implementation and
wrong about measurement, and the two need separating.

**Implementation batches as large as it can be verified.** The constraint is not
one feature at a time; it is that each feature ships with a check that fails when
that feature is removed. With per-feature checks, batch size does not affect
correctness, and a small batch costs another full re-baseline for nothing. So:
land whole subsystems.

**Measurement cannot batch, because one number cannot attribute a regression.**
The proof is from this project, today. Room fights alone dropped the heuristic
from 3.946 to 1.000, and the cause was found in an hour only because room fights
were the sole change in flight. With five subsystems in flight that search is
combinatorial. Two runs differing in exactly one thing is also how the
`shrine2m`/`shelf2m` divergence was traced to a code change rather than to
nondeterminism.

So: implement in large batches with a check per feature, and take RL numbers
only at batch boundaries, never inside one.

## What "done" can mean

**Not bit-exact behaviour.** This repository measured why: nudging every start
position by `1e-4` and re-running *the same engine* flips the winner in about
one splash fight in twelve, and the cross-engine error is the same order (see
`notes/rust-core.md`, "The residual error is chaos, not logic"). float32 against
float64 over a 120-second fight is a far larger perturbation than that.
Identical inputs will not give identical outcomes in anything that is not the
original binary.

**Done means: every mechanism present and correct, with outcome distributions
matching, and every constant either read from the shipped data or recorded in
`sim/assumptions.py` as a choice.** That is checkable, and `tools/diff_core.py`
already works to exactly this standard for the battle loop.

Some constants will never be recovered. (`maxDeadEnds`, `minFinishDistance`,
whether a room may cover several squares and the anti-repeat weighting inside
a quality, once on this list, were all recovered.) `sim/assumptions.py` is the honest boundary of the work, not a list
that eventually empties.

## The rule that makes completeness real

**Every feature lands with a check that it changes something, not that it
parses.** `vampirism` sat registered as implemented for weeks while reading
`percent` where every shipped row says `value`, healing exactly zero, and it was
counted in the coverage number the whole time. Forty features implemented and
none of them tested is not a complete sim, it is a larger untested surface.

## Measurement policy

1. **Freeze the interface inside a batch.** Land it all, then re-baseline once.
   Never train against an interface that is about to move.
2. **The heuristic is the reference**, not a previous agent: it is the only
   thing that survives an interface change, because it is re-measured rather
   than loaded.
3. **A baseline is random + heuristic over 240 seeds** with the squads cycled,
   recorded in `notes/rl.md` with the date and the batch.
4. **Agents are disposable.** `runs/` holds 675 checkpoints and 332 MB, of which
   only the 96 at 203x33 load at all. They are worth keeping only for forensics
   (comparing two runs' weights is how the `shrine2m`/`shelf2m` divergence was
   traced to a code change), and 332 MB is not a constraint. The durable record
   is `notes/`, never `runs/`.

---

# Batch 1 — the run layer, complete

Everything about what a run *is*. All of it touches `RunState`, `RoomMap` or the
observation, so each item alone would break the interface; landing them together
costs one break instead of a dozen.

**Ordered first because it is the interface-breaking batch.** Doing it before
Batch 2 means Batch 2's measurements survive; the other way round they would be
thrown away.

- ~~**Fog of war.**~~ **Done, 2026-09-02.** `RoomState`, the reveal in
  `C_Rooms.SetCurrent`, `known_to_boss`, an observation built on the revealed
  subgraph, `BossVision`, and a fog-aware `render_run`. It held that fog changes
  *information* and not legality: `legal_actions` is untouched, because a door
  neighbour is always revealed by standing next to it. `obs_dim` went 203 to
  210. Details and the second leak the check caught are in
  `notes/reference-sim.md`.
- **The `to_boss` replacement was picked, not measured, and that is a deviation
  worth naming.** The plan called for three arms. What shipped is the middle
  candidate: distances over the revealed subgraph, empty until the boss is
  found, with a `boss_found` flag and a frontier fraction beside it. The reason
  for not measuring now is the measurement rule itself. Portals, the remaining
  room types, quests, dialogs and consumables are all still to land in Batch 1
  and every one of them moves the observation, so a three-arm sweep taken today
  would be scored against an interface that is about to move, which is the
  single thing this project has wasted the most time on. **The fork moves to the
  Batch 1 boundary**, where it costs one sweep against a stable interface.
  `--lights-on` is the control it needs and it exists now: it reveals the whole
  level at an unchanged `obs_dim`, so the pre-fog observation is an arm rather
  than a code change. The other two candidates are a few lines from here, one
  dropping the two boss features and one dropping the frontier. **Measured at
  the boundary, 2026-10-30**: twelve seeds at 2M per arm, and the boss
  distance bought nothing (`noboss` +0.153 [-0.012, +0.318] against the
  shipped arm, +0.102 [+0.016, +0.189] at 1M), so `noboss` ships now.
- ~~**Portals.**~~ **Done, 2026-10-29**, and with them the rest of
  `PositionRooms`. `portalsCount = num / 7 + 1`, `minPortalDistance = 3` and
  `minFinishDistance = num / 6 + 2` are all written by `C_Rooms.Generate`, so
  three "unrecoverable" parameters were recoverable. Generated levels carry two
  to four portals; a teleport is its own free action (four slots, in reveal
  order); the finish and start are uniform draws; shops spread only against
  their own type; every level after the first opens in an item shop. Portals
  are worth +0.237 [+0.115, +0.360] levels to the heuristic, paired. `obs_dim`
  210 to 258, actions 33 to 36. Details in `notes/reference-sim.md`, "Portals,
  and `PositionRooms` read end to end".
- ~~**The remaining room types.**~~ **Done, 2026-10-30.** `Secret`: made by
  `MaybeMakeSecretRoom` off the door graph, a portal, switched on by two
  `activatesSecret` portals; its level-7 shop's pool has no data in any
  ruleset, so it is empty (`sim/assumptions.py`). `ConsumableShop` and
  `QuestExtra` landed earlier. `TalentShop` (`StatShops`) is 0 on every Default
  level, `FinalBoss`'s item shop is past the end of the run, and
  `PermanentShop` is not made by the Default generator.
- ~~**The shrine split.**~~ **Done, 2026-10-29.** The placement was right
  (`ChooseTreasureRooms` gives `RerollShrines` the `MutationShop` bit), and the
  shop's own parameters were not: `C_Room..ctor` builds a generated mutation
  shop as 3 shown, 1 taken, 2 free rerolls, where the sim used `m1`'s 10 and 2
  and no reroll. Draws exclude what the run holds. The shelf is now worth +0.04
  [-0.02, +0.10] to the heuristic, against +0.13 on the old shelf.
- ~~**Wounds between fights.**~~ **Done, 2026-10-29**, found on the way: in
  Default nothing heals a unit between fights, and the sim healed every unit to
  full before each one. `Human.hp` carries the share. Worth **-1.000 [-1.105,
  -0.895]** levels to the heuristic, the largest single change this project has
  measured. `FoodPackHeal` implemented with it.
- ~~**The boss room and the pipe.**~~ **Done, 2026-10-29.** `C_Levels.WinLevel`
  does not move the squad; `V_Pipes` is the only gameplay caller of
  `ChangeLevel`. The run stays on the level after the boss until it takes the
  pipe (`descend`), and every boss room but the last has a free three-slot
  consumable shop.
- ~~**Quests.**~~ **Done, 2026-10-30**, all eleven. Every quest's rooms are placed
  (`ChooseQuestRoom`, `ChooseQuestExtraRoom`, `CountValidPaths`), typed, paid
  and fought as the game does; the dialogs are the NodeCanvas trees
  `tools/dump_dialogue_trees.py` pulls out of `sharedassets2/3.assets`, run by
  `sim/quests.py`; Pit, Sci, Cube, Rat, Reaper, Spider, Bot, Nurgle (into its
  second level), Flight, Sword and SecretRoom are ported, with their
  companions (Zombie, Rat, Bot, TalkingSword). `RoomTransition.CheckDirection` turned out to
  refuse moves into `Unknown` rooms, which the sim had allowed. Worth -0.072
  [-0.124, -0.020] to the heuristic over 2400 seeds, which passes quests by
  (following them costs it -0.028 [-0.049, -0.007] more; the first 240-seed
  reading, -0.121 and -0.113, sat low). Details in `notes/reference-sim.md`. The
  level-2 reward mutations (218 CastSpeed, 233 CSRange, 306 ClassSkill, 328
  CSTauntTime) moved to Batch 2 with the other mutations that have no handler,
  and which Novices the Pit takes (the room's `guaranteedPositions`) stays an
  assumption (`quests_partly_ported`) for Batch 4's audit.
- ~~**Dialogs.**~~ **Done, 2026-10-30**, the 46 of the Default pool with all 26
  of their event types, plus consumable 13 (`DejaVu` followed, see Consumables). Worth +0.196
  [+0.021, +0.370] levels to the heuristic, and choosing well +0.154 over
  random. Details in `notes/reference-sim.md`. The original plan follows.
  `C_Levels.StartDialog` fires one on every level change, drawn
  without replacement, with `M_Dialog`'s `choices`, branching `outcomes` and
  `M_Event[]`. **The agent currently makes zero choices per level transition
  where a player makes one.** The table is **found**: it is
  `EncryptedMainGroup/dialogs.json`, beside `DB/` rather than inside it, with a
  46-entry Default pool and a 26-event vocabulary. `notes/reference-sim.md` has
  the decoded schema and `tools/show_dialog.py` renders one. What remains is
  implementation: the draw without replacement, the weighted outcomes, the 26
  events, the gates that fill `enableds` and `hiddens`, and the choice itself as
  an action in the observation. `unlocks` is unused in the shipped file, so skip
  it. Note the second entry point: consumable ID 10 fires `Dialog.DejaVu`.
- ~~**Consumables.**~~ **Done, 2026-10-29**; Event and DejaVu followed on
  2026-10-30, so thirteen of the fourteen (DamageAllEnemies is on no Default
  list). The first pass, eleven of the fourteen: they are
  live in every Default run, from the boss rooms. Two carried, free to take,
  5 gold to sell; heals, the cleaner, reserves, resurrection, teleport,
  AntiHunger and reroll modelled. DejaVu and Event wait on dialogs;
  DamageAllEnemies is on no Default list. Worth +0.721 [+0.597, +0.844] levels
  to the heuristic. Open: the placement stage, where the game lets a cleaner be
  used after the pack is on screen (`sim/assumptions.py`). The long-run reward
  (a won level 4 makes the next run's start a two-slot consumable shop) is in
  since 2026-10-30: +0.147 [+0.090, +0.205] on a run that has it, off by
  default in the env, "carry" for the save's behaviour.
- ~~**Layouts.**~~ **Done, 2026-10-30**, for the packs: each fights in its one
  `LayoutsByPack` layout with every enemy in its row's zone, where the sim drew
  any of 77 layouts with everyone in `e1`. Worth -0.263 [-0.439, -0.086] to the
  heuristic. `SpecialRoomLayouts.csv` landed with the quests.
- ~~**`InstantTransitions`**~~ **closed, 2026-10-30**: `M_GameData.instantTransitions`
  is false in every shipped ruleset, and the path it would switch on,
  `C_Rooms.InstantMove`, spends food through `C_Food.Move` exactly as a walk
  does. Nothing to model.
- ~~**`maxDeadEnds`**~~ **Done, 2026-10-30.** It really is 0; what the port had
  wrong was `Adjust`, which trades each cut dead end for a room on a uniformly
  drawn open position, keeping the count, and stops when none is accepted
  (undoing the last cut). `CloseLoops` moves dead ends into the gap of a ring
  of seven rooms. Growth, `Adjust`, `CloseLoops` run once each. Multi-square
  rooms do not exist: `RoomNode` and `M_Room` hold one grid position each.

**Boundary:** re-baseline random + heuristic over 240 seeds, squads cycled, then
one sweep for the `to_boss` question, which is a genuine fork rather than a
feature. **Done, 2026-10-30**: random 1.235, heuristic 3.350 over 2400 seeds
from 40000 (240 proved too few for effects under a fifth of a level), and the
fork sweep above. Both are in `notes/rl.md`.

# Batch 2 — the battle layer, complete

Nothing here moves `obs_dim`; all of it changes how fights resolve. Measured
against Batch 1's baseline.

- ~~**The `C_Fight` escalation schedule.**~~ **Done, 2026-11-06**, in both
  engines (`notes/reference-sim.md`, "`C_Fight`'s escalation"): BattleFury
  from 120 s, DyingDot from 180 s, 1200 and 1320 against the final boss;
  `max_fight_seconds` is a 600 s guard. `diff_core` 145/156 to 150/156, the
  heuristic +0.003 [+0.000, +0.005]. The 8 s no-damage rule ends in
  `C_Team.CheckDeath(force: true)`, which kills only a side whose every unit
  is Unrendered, so it needs nothing in the sim. Not ported: `DELAY_SINGLE`
  (0.5 s before a fight starts). The plan as it was: `_MIDDLE_FIGHT_TIME = 120` starting a
  `M_DamageBonusOverTimeStatus`, `_LONG_FIGHT_TIME = 180` starting a
  `M_DyingDotStatus`, `_LONG_TIME_WITHOUT_DAMAGE = 8`, the final-boss variants
  (1200 / 1320 / 12), and `DELAY_SINGLE` / `DELAY_KOH`. Our
  `max_fight_seconds = 120` is that number wearing the wrong meaning: 120s is
  where the game starts pushing a stalemate, not where it gives up. Port to both
  `sim/battle.py` and the Rust core.
- **The 28 mutation names with no handler**, of 101 shipped. 259 of 1,094 offers
  are implemented, which is what caps the shelf at +0.13 and therefore caps
  every mutation result in `notes/rl.md`. Start with the four level-2 quest
  rewards (218, 233, 306, 328): while they do nothing, the heuristic takes the
  gold those quests offer instead. **Started 2026-11-06** (`notes/reference-sim.md`,
  "Batch 2 begins"): 328 CSTauntTime is done (+1 s on the Tank class skill's
  duration). 218 CastSpeed and 233 CSRange are **done, 2026-12-22**, with the
  spawn times and the heal's walk below. 306 ClassSkill
  (Novicator) is **done, 2026-11-22**, in both engines (`notes/reference-sim.md`,
  "Novicator, read and implemented"): the Novices merge into one MegaNovice
  carrying their summed numbers, die with it, and split back evenly on a win.
  363 (Monk, CatBot) and 364 (Thrower, Fish), the two `SummonSimple` rows
  offered from level 1, are **done, 2026-11-22** in both engines
  (`notes/reference-sim.md`, "SummonSimple: 363 and 364"): an added class
  skill that summons once per two ready units. 320 (Dalek), 360 (Samurai), 361
  (DeathKnight) and 362 (BladeMailer) are **done, 2026-12-25**, with the whole group
  casting ("A group that casts where it stands"), and so is 357 ("The Shooters'
  bombing"). Still open: 300 SciTowerManaAura (a quest reward).
- ~~**Short reaches.**~~ **Done, 2026-11-22**, found on the way to 306: 12
  classes (MegaNovice, Samurai, DeathSword, both Despot2 forms, ...) have Range
  x 6 equal to their own radius and never landed a hit; a ranged reach now
  reaches at least contact plus `melee_margin`, in both engines. Replaced on
  2026-12-11 by the game's own range test (`notes/reference-sim.md`, "Scale").
- ~~**Summon spawn times.**~~ **Done, 2026-12-22**, in both engines, with CastSpeed
  (218), which shortens them (`notes/reference-sim.md`, "A summoned unit takes time
  to appear").
- ~~**The heal walks to its ally.**~~ **Done, 2026-12-22**, in both engines, with
  CSRange (233), which takes the heal's range from 24 to 80 (`notes/reference-sim.md`,
  "The Medic walks to whom it heals"). Overheal came on 2026-12-25.
- **An audit of the 79 that do have handlers.** Three read the wrong key and did
  nothing while counting as implemented (`vampirism` reading `percent` where the
  rows say `value`, then `ExplodeProjectile`, then `EventualKnockback`). There
  is no reason to think the other 76 were ever checked. **First pass done
  2026-11-06** with `tools/audit_mutations.py` (`notes/reference-sim.md`, "The
  audit"): the eight active mutations were never applied, CooldownReduction
  cut the default attack, and a row's `kind` was ignored; all three fixed.
  Open: the Fly knockback (338), Animate's corpse rules (230).
  `stackBehaviour` (350 and the other ProlongDuration rows) and StatusEvasion's
  `clearNegative` (324) were done on 2026-11-23, in both engines.
- **Class and unit skill coverage**, the same way: how much of `Meta.Classes`
  the sim can actually field, and which `ClassSkills` and `Skills` rows resolve
  to a real effect rather than a no-op. **Started 2026-11-06** with
  `tools/audit_skills.py`: TankWithBlock's Block, AoeBurn (a passive, not a
  cast; heuristic -0.040) and SciCast (a no-op until then) ported to both
  engines. **2026-12-11:** AntiHeal, HealBot with its drain, ClusterBombing's
  15 bombs, burns dealt over time, and the Samurai's Dash. Open: HealChannel.
  **2026-12-22:** Devour, LeechSummon, CollectLeeches, Swoop, Panic and the toss;
  three Scientists share one tower and three Cultists one Tentacle, and both cast
  for as long as the game has them do it.

**Boundary:** re-baseline, and re-run `tools/diff_core.py` to confirm the two
engines still agree 60/60 with the escalation in.

**Taken on 2026-12-23**, with the interface changes that were waiting for it: the grid
on, the live data, the stash in the observation and its items for sale, `buy_exp` gone,
and a step cap of 1000 (`notes/rl.md`, "The batch-2 boundary"). Random 1.255, the
heuristic 6.537. `diff_core.py` on the live data: 192 of 192 winners agree, with a mean
tick error of 0.25%, nearly all of it from the Samurai.

**Still open in Batch 2.** None of it touches the interface, and the policy sees a bit
that says whether an offered mutation does anything, so it did not hold the boundary
back. Each change to a fight needs the heuristic measured again, paired, before
the next sweep.

- Mana, done on 2026-12-24. A unit starts a fight with all its mana and damage brings none,
  the enemy's skills start with their cooldown still to come, and the fight's clock is half
  a second ahead of the units ("The start of a fight" in `notes/reference-sim.md`).
- Every mutation a shop or a shrine offers does something in the sim since 2026-12-25. Of
  the 155 rows 6 do nothing, and no level offers them: 4, 22, 300 (a quest reward), 302, 346
  and 358. Done on 2026-12-23: 212 SuperPunch, SwapAttack (229, 276, 288 and
  292), 235 ChainLightning, 248 RubberProjectile, 241 Purification, 246 Revival,
  BeforeFightSummon (249, 250 and 251), 252 RandomDamage, 258 MedicRetreat and 262
  Shield, and on 2026-12-24 305 CasualitiesEating, 308 HumanBlinkAway, 343 MineSweeper,
  371 FearTentacle, 327 CSLinkDamage and 369 Impostor. Done on 2026-12-25: 347
  SeparateSpiritLinker, 325 CSHealMana, 352 CSHealPurify, 359 Overheal, 340 PassiveBlock,
  247 DeferredDamage, 342 BlindingLightning, 348 ImprovedSciCast, 279 Fireball, 320, 357,
  360, 361 and 362 ClassSkill, 238 PlagueAntiHeal, 273 Tank (the Tentacle's), 330 CSDoubleAura,
  333 LightningChance, 339 CSBoostAura, 341 DodgeAura and 667 BlindDefense. The same day 234,
  331 (BuffAttack on a heal) and 304 Juggernaut, which had counted as done and did nothing.
- The 100 s that Mass Taunt (666) adds to a cooldown end one tick late in the core on long fights,
  since its timers are `f32`. Timers in `f64` would put that right.
- A Mage's own lightning hurts 0.08 s after the cast in the game, and at once in the sim.
- Mutation 323 (StatBonusCast), 338's Fly knockback and 230's corpse rules.
- The push of the Novicator's pool (306) while its units walk in: the sim merges them at once
  ("The push of a unit that comes out" in `notes/reference-sim.md`).
- The Silencer's Silence should go for the farthest enemy, and the sim takes the nearest. No
  enemy pack has a Silencer.
- The smaller items under "Next in the sim" below.

# Batch 3 — modes and chips

`load_ruleset(mode, chip)` already layers `Common`, then the mode, then the
chip, so the plumbing exists; the mechanics each turns on do not.

- **Modes:** `Default`, `KingOfTheHill`, `Arcade`, `Tasks`.
- **Default's chips:** `default`, `easy`, `hard`, `hunger`, `mutagens`, `crazy`,
  `shortpvp`, `arcade`.

Some are already only data: `hunger` shrinks the room counts, `shortpvp` is
seven levels of 5-6 rooms, `crazy` is **two** levels, one of 3 rooms and one of
100. Others need mechanics: `KingOfTheHill` has its own directory and its own
fight delay, `shortpvp` implies a PvP resolution path, and `Arcade` ships eight
of its own tables that nothing here reads.

**Boundary:** each mode loads under `strict=True`, has its own check suite, and
gets its own baseline. A mode that loads but has no mechanics is not
implemented, and the coverage report should say so rather than counting it.

# Batch 4 — closing it out

- **`tools/coverage.py` becomes a gate**, not a report: it fails when a table is
  named nowhere, and its numbers go into `notes/` with a date.
- **An `assumptions.py` audit**: every entry either resolved against the binary
  or restated with why it cannot be.
- **A check per feature**, enforced. A feature registered without one is not
  implemented, which is the whole `vampirism` lesson.

## Ordering summary

| batch | what | breaks | boundary |
|---|---|---|---|
| 1 | fog, portals, all room types, quests, dialogs, consumables, layouts | obs + actions | re-baseline, plus a sweep for the `to_boss` fork |
| 2 | fight escalation, 28 mutations, audit the 79, skill coverage | fight outcomes | re-baseline, `diff_core` 60/60 |
| 3 | 4 modes, 8 chips | new rulesets | per-mode suite and baseline |
| 4 | coverage as a gate, assumptions audit, check enforcement | nothing | none |

RL results are worth taking only at a boundary. Training against an interface
that is about to move is the single thing this project has wasted the most time
on.

---

## Where the next session picks up

State at the close of 2026-10-30: Batch 1 is done and merged into `main`.
Baselines are **random 1.235, heuristic 3.350** over 2400 seeds from 40000.
PPO at 2M loses to the heuristic by 0.6 to 0.8 levels and was still improving
from 1M to 2M, so the next agent sweep should run to 4M at least. **Start Batch
2** with the mutations that have no handler, the four level-2 quest rewards
first, then the `C_Fight` escalation schedule.

2026-11-06, branch `batch2` (not committed): CSTauntTime done, the heal's
target rule ported to both engines, CastSpeed and CSRange read and parked on
spawn times and the heal's walk, and the `C_Fight` escalation done in both
engines (see the Batch 2 list). The heuristic reads 3.350 over 2400 seeds
from 40000, as at the boundary (+0.001 [-0.005, +0.007] paired). Next: 306's
`C_AbsorbingSummonCSGroup`, then the audit's open items (see the Batch 2
list). Also done that day: the active mutations applied, CooldownReduction's
`skillType` and the mutation `kind` filter (`tools/audit_mutations.py`), and
from `tools/audit_skills.py` the Block and AoeBurn. The heuristic reads 3.308
over 2400 seeds from 40000 after them (-0.042 [-0.057, -0.027] against the
boundary's 3.350, nearly all of it AoeBurn).

2026-11-22, branch `batch2` (`47a2c7b`): 306 Novicator done in both engines,
and with it the short-reach fix (12 classes that never landed a hit now reach
at contact). The heuristic reads 3.298 (-0.010 [-0.031, +0.012] paired against
`8e1baa7`); `tools/diff_core.py` 150/156 as before. Later the same day: 363 and
364 (SummonSimple) done in both engines, and `tools/render_run.py` shows what
the game shows of them (units inside a MegaNovice hidden, the split Novices
around it); the heuristic reads 3.297 (-0.001 [-0.004, +0.000] against
`47a2c7b`, 4 runs different). 172 tests and `tools/validate_sim.py` pass.
Next: the audit's open items in the Batch 2 list (ClusterBombing, LeechSummon,
HealChannel, Panic, Swoop, SkeletonHandToss, and whether `C_ScientistCSGroup`
pools its towers: `C_SummonSimpleCSGroup` derives from it, so its
`ProvideStrategy` is the place to look), then spawn times and the heal's walk,
which unpark 218 and 233.

Also 2026-11-22: the renderer was laid out after the game's own screen, and the
sim was checked against a 90-minute recording of the game (`notes/reference-sim.md`,
"Checked against a recorded run"). Everything compared matched; the differences
in the footage come from the mutation grid, first taken for the account's
meta-progression. Two run-layer questions came out of it, for the batch they
belong to: the item stash with GetItemBack's chance to return a dead unit's
item (done 2026-12-10, see below), and food drops smaller than UnderFeed's 20% in two runs (a mutation
he took at an altar: the live data has it at 30%, see below).

Also 2026-11-23: the game plays the balance data its server hands out, saved
in `clientData.bin`, not the tables in its install (`notes/reference-sim.md`,
"The live data, found"). The live copy (1.12.2, dated 2026-11-05) differs from
the sim's tables in 27 files: Novice damage doubled, most items cheaper, the
summon class skills at half mana, 46 mutation rows. Decided 2026-11-23: the
sim switches to the live data at the batch-2 boundary, together with turning
the grid on, so everything is re-measured once; the extraction will read
`clientData.bin` from then on, so later patches come in with it. The tool and
`load_ruleset(source="live")` are in already; the preview puts the heuristic at
4.010 after the switch against 3.297 now (+0.714 [+0.657, +0.769]).

2026-11-23: the grid is the run's, bought with its gold (`notes/reference-sim.md`,
"The mutation grid, read"), and the sim has it now, in `sim/grid.py`, off by
default: `RunState.new(grid=True)`, `DespotRunEnv(grid=True)`, and a heuristic
rule for it. Off, the heuristic reads 3.297 as before (no run changes); on, 3.689
(+0.393 [+0.337, +0.448]). Every run also gets the altar's always-on extra
reroll now, which was the "REROLLS: 3" in the recording, and percentage
resistance bonuses compound as the game's do. Later the same day the grid's
last two gaps were closed in both engines: StatusEvasion turns away statuses
instead of attacks, and the summon nodes reach what a team summons
(`notes/reference-sim.md`, "StatusEvasion and the summon bonus, read").
Decided 2026-11-23: the batch-2 boundary re-baseline turns the grid on, since
the game always has it; until then batch-2 measurements stay grid-off, with a
grid-on check for anything that touches stats or gold.

2026-12-10: the sim was checked against a 77-minute recording of a Default run
(`notes/reference-sim.md`, "A Default run on video, and the item stash"). The
item stash is in, with GetItemBack's 75% return, and hunger now cuts the flat
bonuses too. The heuristic reads 3.320 with the grid off (+0.027 [-0.004,
+0.057]) and 3.660 with it on (-0.013 [-0.042, +0.017]).

Later the same day, two more from it (`notes/reference-sim.md`, "No item
swapping, and the heuristic recruits"): an item only goes to a human holding
nothing, as in the game, and the heuristic buys humans. It reads 4.107 with the
grid off (+0.787 [+0.725, +0.849]), 4.468 with it on, and 5.065 on live data
with it on. These are the numbers to pair against from here. Open: selling from
the stash; the stash in the observation, which waits for the boundary because
Batch 2 does not move `obs_dim`; and the 400-step cap, which about 7% of the
heuristic's runs now reach on live data with the grid on, to raise at the
boundary.

2026-12-11: four unit skills the heuristic meets often were wrong or missing and
are now in both engines: AntiHeal, HealBot with its drain, ClusterBombing's 15
bombs, and burns dealt over time (`notes/reference-sim.md`, "AntiHeal, HealBot,
ClusterBombing and burns over time"). The heuristic reads 4.044 with the grid
off, 4.445 with it on and 5.000 on live data with it on.

2026-12-11, later: the way a unit picks its target, walks, is interrupted and is
knocked back follows the game in both engines (`notes/reference-sim.md`,
"Choosing targets"), and they agree on 191 of the 192 `diff_core.py` winners.
The heuristic reads 4.211 with the grid off, 4.571 with it on and 5.063 on live
data with it on.

2026-12-11, later still: the Samurai's Dash, in both engines
(`notes/reference-sim.md`, "Dash"). The heuristic reads 4.214 with the grid off,
4.572 with it on and 5.039 on live data with it on.

2026-12-11, the scale: a layout cell is 24 world units and not 6, a point of
Range is 16, and the bodies count in every reach (`notes/reference-sim.md`,
"Scale"). The heuristic reads 4.347 with the grid off, 4.605 with it on and 5.068
on live data with it on.

2026-12-11, the enemies: each level has one enemy style and a room is filled to
a Power range (`notes/reference-sim.md`, "How a room is filled"). The heuristic
reads 4.317 with the grid off, 4.604 with it on and 4.992 on live data with it
on.

2026-12-11, the attacks: what an attack does, how long its animations take and
how fast its projectile flies come from the game's files, in both engines
(`notes/reference-sim.md`, "How attacks work"). The heuristic reads 4.262 with
the grid off, 4.637 with it on and 5.010 on live data with it on.

2026-12-11, units in the way: a unit that stands makes the nodes around it
dearer to cross and is not pushed, and a path ends where the crowd begins, in
both engines (`notes/reference-sim.md`, "Units in the way"). The heuristic reads
4.332 with the grid off, 4.713 with it on and 5.140 on live data with it on.

2026-12-11, the Tank's taunt: three Tanks near one another cast together, and the
enemies around have to attack the one that finishes first, in both engines
(`notes/reference-sim.md`, "The Tank's taunt"). The heuristic reads 4.312 with the
grid off, 4.668 with it on and 5.075 on live data with it on.

2026-12-18, no experience for sale during a run: `V_ShopExperienceItem` shows the
item only after a won Default run, so `buy_exp` is out of the legal actions and
the heuristic (`notes/reference-sim.md`, "No experience for sale during a run").
The environment keeps the index. The heuristic reads 4.041 with the grid off
(-0.271 [-0.336, -0.205]), 4.446 with it on and 4.901 on live data with it on.
The 400-step cap is now reached by 16 runs in 2400 on live data with the grid on
(was 117), so raising it at the boundary matters much less.

2026-12-18, health follows its maximum: a Health bonus keeps the share of health
a unit has when it lands, when it ends and when the fight takes it off, in both
engines, and the run layer stores that share (`notes/reference-sim.md`, "Health
follows its maximum"). The heuristic reads 4.065 with the grid off (+0.023
[+0.013, +0.033]), 4.455 with it on and 4.914 on live data with it on. The
400-step cap is reached by 18 runs in 2400 on live data with the grid on.

2026-12-21, the mutations on the taunt: 329, 349 and 666 do what they do in the
game, in both engines (`notes/reference-sim.md`, "What the Tank's mutations add").
The heuristic reads 4.065 with the grid off, 4.453 with it on and 4.913 on live
data with it on.

2026-12-22, how bonuses on one stat combine: the percentages multiply and the flat
bonuses go in before them, armour and resistance have no floor, FurySwipe raises
damage, and a cast on a bonus that still runs never adds a second copy. Both
engines have it (`notes/reference-sim.md`, "How bonuses on one stat combine" and
"A cast on a bonus that still runs"). The heuristic reads 3.975 with the grid off
(-0.090 [-0.133, -0.046]), 4.431 with it on and 4.898 on live data with it on.

2026-12-22, spawn times and the heal's walk: a summoned unit takes the time of its
spawn clip to appear, and a Medic walks to the hurt ally it heals. With them CastSpeed
(218) and CSRange (233) work, in both engines (`notes/reference-sim.md`, "A summoned
unit takes time to appear" and "The Medic walks to whom it heals"). The heuristic
reads 4.001 with the grid off (+0.026 [+0.003, +0.049]), 4.420 with it on and 4.939
on live data with it on.

2026-12-22, three casters share one summon: three Scientists make one tower and three
Cultists one Tentacle, standing in a circle and busy for as long as the game keeps
them, and one or two make nothing. Both engines have it (`notes/reference-sim.md`,
"Three casters share one summon"). The heuristic, which mostly fields one or two of
them, reads 3.874 with the grid off (-0.128 [-0.146, -0.109]), 4.300 with it on and
4.719 on live data with it on, by `tools/paired_levels.py`. (Live data read 4.932 before
this, on the committed code, where the paragraph above has 4.939; the difference was not
looked into.)

Later on 2026-12-22, the Plant's Devour, and the units' own skills play at their own speed
(the Samurai, the Silencer, the Necromancer, the Specter and the CannedDude cast more
slowly for it), in both engines (`notes/reference-sim.md`, "The Plant's Devour"). The
heuristic reads 3.894 with the grid off (+0.020 [-0.002, +0.043]), 4.374 with it on
(+0.074 [+0.046, +0.102]) and 4.815 on live data with it on (+0.096 [+0.062, +0.131]),
all of it from the second part.

Then the LeechSummoner's leeches, and a side with only Temporary units left has lost
(`notes/reference-sim.md`, "The LeechSummoner's leeches"). The levels are the same, 3.894,
4.375 and 4.815: 8 runs of 7200 differ.

Then Swoop, the SwoopBird's dive at a random unit (`notes/reference-sim.md`, "Swoop, the
SwoopBird's dive"). A squad of 24 that beat three birds in every fight now wins 78%
of them. The levels are the same, 3.894, 4.374 and 4.815: 5 runs of 7200 differ.

Then Panic, which frightens its own unit and not its target, and the running of a
frightened unit (`notes/reference-sim.md`, "Panic and NC-Fear"). The heuristic reads 3.896
with the grid off (+0.002 [-0.005, +0.009]), 4.376 with it on (+0.003 [-0.008, +0.013]) and
4.820 on live data with it on (+0.005 [-0.008, +0.017]). Pair against these from here.

Then the toss, which gives the Thrower mutation 237 and the Claw and the SkeletonHand their
skill (`notes/reference-sim.md`, "The toss"). The levels are the same: no run of 7200 differs,
since 237 is a reward of the Flight quest, which comes from level 10 on. With it every unit
skill that the Default rules can meet is in both engines.

2026-12-23, the batch-2 boundary: `notes/rl.md`, "The batch-2 boundary", has the
interface, the baselines (random 1.255, heuristic 6.537 on live data with the grid) and
the sweep, twelve seeds at 4M steps: 3.897 levels against the heuristic's 6.640 on the
same 600 seeds. Pair against these from here, with `tools/paired_levels.py`, which plays
only live data with the grid on now. 42% of the agents' runs ended in a loop of free
teleports, which the mask no longer allows. The same sweep under the new mask reads 4.791
(+0.893 [+0.700, +1.086], 12 of 12 seeds), so 4.791 is the PPO level to pair against, with
`runs/hops_once_s*.pt`. From 3M to 4M it gained +0.142 [-0.064, +0.347], so more steps are
not the next thing to try.
Next: the mutations that still do nothing, from level 1 up.

Mutations since the boundary, heuristic on the same 2,400 seeds: 212 SuperPunch with three
fixes, 6.560 (random 1.250), then SwapAttack, 6.556 (random 1.250), then
RubberProjectile and ChainLightning, 6.567 (random 1.250), then Purification, 6.575
(random 1.250), then Revival, 6.611 (random 1.250), the first of them with a gain the seeds
can tell from noise: +0.036 [+0.014, +0.057], then BeforeFightSummon, 6.610 (random 1.250).
After that came RandomDamage, MedicRetreat and Shield, 6.663 (random 1.250), and on
2026-12-24 the start of a fight, 7.487 (random 1.251, 227 of 2,400 runs won). That is
+0.824 [+0.730, +0.918] and changes nearly every run. The PPO level above, 4.791, is from
before it. Then came CasualitiesEating, 7.479 (random 1.251, 228 won), which changes 108 runs
and no level the seeds can show. The blinks came next, 7.460 (random 1.250, 202 won): the mean
stays within the noise, and fewer runs reach the last level (41 new ones, 71 lost). MineSweeper
and FearTentacle read 7.465 (random 1.250, 204 won) and change 176 runs. The Monks' link with
CSLinkDamage reads 7.646 (282 won) and Impostor 7.634 (280 won), both with random at 1.250.
Then the heuristic stopped going round portals (`notes/rl.md`, "Two loops"): 8.435, 451 won.
On 2026-12-25 Dodge, Reflection and DyingDot got the damage types of the game: 8.367, 426 won,
random at 1.250. The same day the push of a unit that comes out read 8.377 (426 won), the two
ties 8.380 (428 won), SeparateSpiritLinker 8.380 (428 won), the Medic's three 8.381 (429 won),
PassiveBlock with DeferredDamage 8.373 (431 won), BlindingLightning with ImprovedSciCast 8.370
(431 won), and the order of a unit's skills with Fireball 8.364 (430 won), with random still at 1.250
after the last of them. The group cast reads 8.369, and with 320, 360, 361 and 362 it is 8.372
(436 won, random 1.250). With the CannedDude's bombs landing late it reads 8.369, and with the
Shooters' bombing (357) 8.384 (431 won, random 1.250). The Shooters' aura on summons (330 and 339),
DodgeAura, BlindDefense and the wait between two attacks read 8.358, LightningChance 8.359, the
Tentacle's Tank 8.359, PlagueAntiHeal with 234 and 331 8.360, and Juggernaut 8.355 (410 won,
random 1.250). Pair the next change against 8.355.

2026-12-24, the sweep for v0.3.0 (`notes/rl.md`, "The sweep for v0.3.0"): twelve seeds at 4M
steps read 5.058 against the heuristic's 8.503 on the same 600 seeds, with the first runs an
agent has won (1 of 7,200 at 4M). `runs/v030_long_s*.pt` are the agents to pair against.

2026-12-25, where the agents fall behind (`notes/rl.md`, the section of that name): on today's game
they read 5.045 against the heuristic's 8.378 on the same 600 seeds. With the heuristic choosing
only where to walk they reach 7.3, over 200 seeds. `--way-on` shows them which moves lead nearer a
room still to clear, and eight agents at 1M steps read +0.441 [-0.067, +0.948] with it. The sweep
for v0.4.0 trains twelve agents with it and twelve without. Nothing in sim/, rl/ or core/ may
change until it is scored.

Next in the sim:

- **HealChannel**, the Bucket's skill, is the last open unit skill. No enemy pack of the
  Default rules has a Bucket, only the Hard chip and Arcade, so it can wait for Batch 3.
  It is the one unit skill whose clips the game squeezes into the cooldown.
- **The cell a circle of three moves to.** The sim takes the nearest free cell of 12 by
  the longer of the two distances; the game uses `C_Grid.GetClosestCell`, which goes by
  steps and is in `sim.nav.closest_cell` for the nodes since Devour. The grid for cells
  of 12 starts at (9, 8.5) and has 39 by 17 cells; the caller is
  `CircleStrategy.CreateSubgroups` (0x1405f70), whose inset was not read.
- **The Samurai in the two engines.** Against two or three broadswords 5 fights of 12
  end at another tick, always with the same winner. Not looked into.
- **The heuristic and the threes.** It buys Cultists and Scientists one at a time, and
  one or two of them summon nothing now. A rule that aims for three is worth a paired
  run.
- **Mutation 323** (StatBonusCast, +9999 armour for 3 s) spends its mana and does
  nothing in either engine: `make_buff_self` only knows AttackSpeed (found
  2026-12-22).

The `reward3m` sweep (flat against a rising level bonus, 24 runs at 3M) was
**stopped part-way and its checkpoints deleted** on 2026-09-02. Re-run it if
the question still matters; it has to be trained against the new interface.

How Batch 1 started, for the record:

1. ~~Locate the dialog table.~~ **Done, 2026-09-02.** It is
   `EncryptedMainGroup/dialogs.json`, beside `DB/` rather than inside it, which
   is why the `EncryptedMainGroup/DB` sweep missed it. Nothing about the
   level-transition decision is blocked: the schema, the pool and the 26-event
   vocabulary are all decoded in `notes/reference-sim.md`, and
   `tools/show_dialog.py` renders any of them. The dialog work is now ordinary
   implementation, so it can be sequenced with the rest of Batch 1 rather than
   ahead of it.
2. ~~Fog.~~ **Done, 2026-09-02**, along with `BossVision` and a fog-aware
   `render_run`. The `to_boss` fork was **picked rather than measured**, and the
   three-arm sweep it was meant to get moves to the Batch 1 boundary for the
   reason given above; `--lights-on` is the control arm and is in place.

   So Batch 1 now picks up at the rest of the run layer: the remaining room
   types, the 11 quests, the dialog system now that the table is decoded,
   consumables, layouts, and `InstantTransitions`.
3. ~~Portals.~~ **Done, 2026-10-29**, with the rest of `PositionRooms` (see the
   Batch 1 list). The cheapest next step is reading `C_Rooms.FromGeneratedData`,
   because it decides whether the consumables item is a Default feature at all.

Tools that did not exist before this session and are worth knowing about:
`tools/coverage.py` (what the game ships against what the sim reads),
`tools/data_xrefs.py` (rip-relative references to a string literal, which is how
`FightInFirst` was found), `tools/determinism_probe.py`, and
`tools/profile_train.py --deep`.

## Tests and CI

Done 2026-10-04 (commits `2423de8`, `0a51096`). `tests/` holds the tests that need no
game data (172 tests in all on 2026-10-30, the two validate suites included), and GitHub Actions builds the Rust core and runs them on every push:
pathfinding against a reference Dijkstra, ORCA's no-collision guarantee, the
behaviour-tree node semantics, the ruleset layering on a synthetic metadata tree,
level-generation invariants, Rijndael at Nb=4 against the FIPS-197 vectors, and the
core's RNG against CPython's bit for bit. With `data/` present, `pytest` also runs
`tools/validate_sim.py` and `tools/validate_rl.py`. The round-trip test found a real
bug on the way in: `tools/rijndael256.py` could not expand 128- or 192-bit keys at
Nb=8.

Done 2026-12-22, the first two points of the plan agreed on 2026-09-04:

1. **The shipped tables** (`tests/test_shipped_tables.py`, 48 tests, most of which need `data/`).
   `tests/fingerprints.json` holds a short hash of every row the simulator reads, 1,720 for
   the install's data and 131 for the live rows that differ, so a change names the rows it
   touched. The other tests state facts the code leans on, such as that no row has a
   parameter the code does not read and that every pack a level can draw has one layout.
   After a change that is meant, `python tools/fingerprint_data.py` prints the differences
   and `--write` accepts them.
2. **The assumptions** (`tests/test_assumptions.py`, 71 tests, 49 of them without `data/`).
   Every entry of `sim/assumptions.py` has at least one test of what the simulation does
   because of it, and the test names the value it was written for. To see that they notice,
   86 changes were made to the code one at a time, each breaking one assumed behaviour. Two
   got past the first version, both through a setup in which nothing could differ, and all
   86 fail a test now.

Writing them corrected six comments and no code. A member of a circle of three stops
within 3 of its place, as in the game; the assumption said it walked on to the exact spot.
An item adds the same Power at every level, so "the bare human who gains most" is always
the first one. The grid can put a second altar on a level. The other three were out of date
on which rows set a `kind`, a duration, a `percentage` or a `damageType`.

Done 2026-12-23, the other three:

3. **Seeded golden runs** (`tests/test_golden_runs.py`, 41 tests, runs in `tests/golden/`).
   A run is stored as one line per decision: the action, a hash of the legal actions, and a
   number computed from the observation and the squad's gold, food, health and experience.
   Replaying the stored actions shows a change in the environment, and asking the heuristic at
   every step shows a change in the policy, so the two are reported apart. Ten runs use the
   game's data (all eight squads, over the install's data with the grid off and on and the live
   data with it on). Eight use a small made-up game (`tests/toy_game.py`: three levels, five
   classes, four enemies), so they run in CI too. They cover both engines and every kind of
   action except `buy_exp`. After a change that is meant, `python tools/golden_runs.py` says
   what moved and `--write` accepts it.
4. **A CPU-only training smoke** (`tests/test_training.py`, 3 tests, 11 s). `rl/train.py` and
   `rl/train_placement.py` each train for a few updates on the made-up game. The tests check
   that the checkpoint loads and plays, that the weights moved and are finite, and that two
   runs with one seed end with the same weights.
5. **ruff in CI**, a job of its own, with the default rules of ruff 0.17.8. `pyproject.toml`
   lists the rules left out and why. Its 302 findings held no bug.

They found two bugs. Beating the last boss was recorded as a loss: `RunState.stranded` took a
finished run for one with no move left, so the reward of 50 for winning was never paid. The
level a run reaches is the same either way, so no published level changes. And
`rl/train_placement.py` never seeded torch, so its `--seed` did not repeat a run.
