"""Differential test: the Rust core against the Python oracle.

Only fights inside the core's ported envelope are used, so any difference is a
porting bug rather than a missing feature.

Two things the raw numbers hide, so they are reported separately:

  * a **draw boundary**. Long fights end on the 120 s timeout, and a few percent
    of tick difference decides whether one engine finishes just inside it and
    the other just outside. That shows up as win-vs-draw, which is not the same
    kind of disagreement as win-vs-loss.
  * **relative damage error on a near-zero denominator**. A side that deals 41
    damage in one engine and 0 in the other is not 3725% wrong, it is a side
    that did nothing in both. Damage error is therefore scaled by the larger
    side's damage, not by one of them.

Every row is its own set of fights, so the rows are shared between worker
processes (`--jobs`, 12 by default); the numbers do not depend on how many. The
speed section runs last, on its own.
"""
import argparse
import multiprocessing
import random
import statistics
import sys
import time

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sim.battle import Battle, apply_class_skills, deploy
from sim.data import load_ruleset, parse_room_layouts, units_by_class
from sim.fast import available, fast_batch, fast_battle, supported
from sim.nav import Grid
from sim.spec import build_player_squad, build_unit

if not available():
    print("core not built; run `cargo build --release` in core/")
    sys.exit(1)

t = load_ruleset(strict=True)
layouts = parse_room_layouts(t["RoomLayouts"])
ubc = units_by_class(t)
META = t["Meta"]["Classes"]

ENEMIES = ["Dalek", "Shielder", "Mancrack", "FurySwiper", "Tomato",
           "AoeRanger", "CatBot", "HealBot", "Specter",
           "Necromancer", "Samurai", "Slower", "SpiderSummoner",
           "AntiHealer", "CannedDude", "Firestarter"]


def make(seed, n_player=6, n_enemy=6, enemy="Dalek", item="broadsword"):
    layout = layouts[seed % len(layouts)]
    grid = Grid.from_layout(layout)
    rng = random.Random(seed)
    specs = build_player_squad(t, [(item, 1)] * n_player)
    size = int((META.get(enemy) or {}).get("Size") or 1)
    especs = [build_unit(ubc, enemy, 1, name=enemy, size=size) for _ in range(n_enemy)]
    agents = deploy(grid, layout, specs, 0, "p", rng) + \
        deploy(grid, layout, especs, 1, "e1", rng)
    return grid, agents


def enemy_row(enemy):
    n = 12
    agree = draw_edge = 0
    tr, dr = [], []
    for s in range(n):
        g, ag = make(s, enemy=enemy)
        py = Battle(g, [a for a in ag], seed=s, tables=t).run()
        g2, ag2 = make(s, enemy=enemy)
        b2 = Battle(g2, ag2, seed=s, tables=t)
        rs = fast_battle(g2, b2.agents, seed=s, tables=t)
        if py.winner == rs["winner"]:
            agree += 1
        elif py.winner is None or rs["winner"] is None:
            draw_edge += 1          # timeout boundary, not a contradiction
        tr.append(abs(py.ticks - rs["ticks"]) / max(1, py.ticks))
        a_, b_ = py.total_damage[0], rs["damage"][0]
        dr.append(abs(a_ - b_) / max(1.0, a_, b_))
    return agree, n, draw_edge, statistics.mean(tr), statistics.mean(dr)


def enemies(pool):
    print("== envelope check ==")
    g, ag = make(0)
    ok, why = supported(Battle(g, ag, seed=0, tables=t).agents, tables=t)
    print(f"  fight is inside the ported envelope: {ok} {why}")

    print("\n== differential: Python oracle vs Rust core ==")
    print(f"  {'enemy':15s} {'decisive':9s} {'draw-edge':9s} {'tick err':9s} damage err")
    rows = []
    for enemy, row in zip(ENEMIES, pool.imap(enemy_row, ENEMIES)):
        agree, n, draw_edge, tick, dmg = row
        rows.append(row)
        print(f"  {enemy:15s} {f'{agree}/{n}':9s} {draw_edge:^9d} "
              f"{tick*100:7.2f}%  {dmg*100:7.2f}%")
    tot_agree, tot_n, tot_draw = (sum(r[i] for r in rows) for i in range(3))
    print(f"\n  winners agreeing outright : {tot_agree}/{tot_n}")
    print(f"  differing only by draw-vs-win: {tot_draw}")
    print(f"  genuinely opposite results   : {tot_n - tot_agree - tot_draw}")
    print(f"  mean tick error {statistics.mean(r[3] for r in rows)*100:.2f}%, "
          f"mean damage error {statistics.mean(r[4] for r in rows)*100:.2f}%")


# --------------------------------------------------------------------------
# The agent-level passives, which are the newest thing in the core and the ones
# whose hooks consume randomness. Small fights are the sharp test: while the
# fight is short enough that float32 and float64 have not separated the two
# engines, a damage error of exactly zero means every roll landed on the same
# swing in both. Anything above zero at 1v1 is a porting bug, not chaos.
from sim import mutations as M
from sim.data import items_by_name

MUT_BY_ID = {m["ID"]: m for m in t["SimpleMutations"]}
# The installed Revival costs 120 mana, twice what a unit can hold.
MUT_BY_ID[246] = {**MUT_BY_ID[246], "Param1Value": 30}
_ITEM_CLASS = {n: r.get("Class") for n, r in items_by_name(t).items()}


def item_for(cls):
    return next(n for n, c in _ITEM_CLASS.items() if c == cls)


# One row per mechanic: the shipped mutation that carries it, and a class the
# `Class` selector actually covers.
PASSIVE_CASES = [
    ("BuffAttack (target)", [226], "broadsword"),
    ("BuffAttack (source)", [318], "broadsword"),
    ("PassiveStun", [224], "broadsword"),
    ("FearsomeAttack", [14], "broadsword"),
    ("Craggy", [317], "broadsword"),
    ("Untouchable", [240], item_for("Shooter")),
    ("ManaBreak", [19], "broadsword"),
    ("BuffOnCasted", [351], item_for("Mage")),
    ("MultiCast", [301], item_for("Mage")),
    ("ModifyDamage", [355], item_for("Mage")),
    ("StickyBlood", [303], "broadsword"),
    ("BuffOnDeath", [353], "broadsword"),
    ("Revenge", [316], "broadsword"),
    ("ResurrectionChance", [245], "broadsword"),
    ("Compensation", [374], item_for("Monk")),
    ("CSLinkStatBonus", [379], item_for("Monk")),
    ("CSLinkDamage", [327], item_for("Monk")),
    ("SeparateSpiritLinker", [347], (item_for("Monk"),) * 3 + (item_for("Tank"),)),
    ("ClassDiversity", [365], "broadsword"),
    ("Vampirism", [23], "broadsword"),
    ("Vampirism (fixed)", [263], item_for("Dodger")),
    ("Evasion", [29], "broadsword"),
    ("Evasion (threshold)", [221], "broadsword"),
    ("ExplodeProjectile", [200], "broadsword"),
    ("ExplodeProjectile (chance)", [668], _ITEM_MAGE := item_for("Mage")),
    ("EventualKnockback", [236], item_for("Thrower")),
    ("EventualKnockback (chance)", [338], _ITEM_MAGE),
    ("CSTankTauntedStat", [329], item_for("Tank")),
    ("ManaBurnTaunt", [349], item_for("Tank")),
    ("MasterTaunt", [666], item_for("Tank")),
    ("SuperPunch", [212], item_for("Tank")),
    ("SuperPunch (Mage, splash)", [212], _ITEM_MAGE),
    ("Purification", [241], "broadsword"),
    ("Revival", [246], "broadsword"),
    ("BeforeFightSummon (249)", [249], "broadsword"),
    ("BeforeFightSummon (250)", [250], "broadsword"),
    ("BeforeFightSummon (251)", [251], "broadsword"),
    ("SwapAttack (Tentacle)", [229], item_for("Cultist")),
    ("SwapAttack (SciTower)", [276], item_for("Scientist")),
    ("SwapAttack (Monk)", [292], item_for("Monk")),
    ("RubberProjectile", [248], item_for("Shooter")),
    ("RandomDamage", [252], _ITEM_MAGE),
    ("MedicRetreat", [258], ("broadsword", item_for("Medic"))),
    ("DeferredDamage", [247], item_for("Dodger")),
    ("PassiveBlock", [340], (_ITEM_MAGE, "broadsword"), "Firestarter"),
    ("CSHealMana", [325], (_ITEM_MAGE, item_for("Medic"))),
    ("CSHealPurify", [352], ("broadsword", item_for("Medic"))),
    ("Overheal", [359], ("broadsword", item_for("Medic"))),
    ("BuffAttack on a heal", [234, 331], ("broadsword", item_for("Medic"))),
    ("PlagueAntiHeal", [238], ("broadsword", item_for("Medic"))),
    ("PlagueAntiHeal, the others", [238, 234, 331, 325, 352, 359], ("broadsword", item_for("Medic"))),
    ("Juggernaut", [304], "broadsword"),
    ("Shield", [262], "broadsword"),
    ("CasualitiesEating", [305], "broadsword"),
    ("HumanBlinkAway", [308], item_for("Thrower")),
    ("MineSweeper", [343], "broadsword"),
    ("FearTentacle", [371], item_for("Cultist")),
    ("Tank (Tentacle)", [273], item_for("Cultist")),
    ("Impostor", [369], item_for("Dodger")),
    ("Impostor (beside others)", [369], (item_for("Dodger"), "broadsword")),
    ("ChainLightning", [235], _ITEM_MAGE),
    ("BlindingLightning", [342], (_ITEM_MAGE,) * 3),
    ("Fireball", [279], (_ITEM_MAGE,) * 3),
    ("ImprovedSciCast", [348], (item_for("Scientist"),) * 3 + (_ITEM_MAGE,)),
    ("the Shooters' aura", [330, 339], (item_for("Shooter"),) * 2 + (item_for("Cultist"),) * 3),
    ("BlindDefense", [667], (item_for("Tank"),) * 3),
    ("DodgeAura", [341], (item_for("Dodger"),) * 2 + ("broadsword",)),
    ("LightningChance", [333], (item_for("Dodger"),) * 3 + (_ITEM_MAGE,) * 3),
    ("LightningChance (chain, blind)", [333, 235, 342], (item_for("Dodger"),) * 3 + (_ITEM_MAGE,) * 3),
    ("-- no mutations --", [], "broadsword"),
    ("-- no mutations (Mage)", [], item_for("Mage")),
]


def make_mut(seed, mut_ids, item, n_player, n_enemy, enemy="Mancrack"):
    """The same fight as `make`, with a squad carrying some mutations. `item` is one
    for every unit, or several that take turns."""
    layout = layouts[seed % len(layouts)]
    grid = Grid.from_layout(layout)
    rng = random.Random(seed)
    items = (item,) if isinstance(item, str) else item
    specs = build_player_squad(t, [(items[k % len(items)], 1) for k in range(n_player)])
    muts = [MUT_BY_ID[i] for i in mut_ids]
    if muts:
        specs = M.apply_to_specs(specs, muts, random.Random(seed))
    size = int((META.get(enemy) or {}).get("Size") or 1)
    especs = [build_unit(ubc, enemy, 1, name=enemy, size=size) for _ in range(n_enemy)]
    t0 = deploy(grid, layout, specs, 0, "p", rng)
    t1 = deploy(grid, layout, especs, 1, "e1", rng)
    apply_class_skills(t, t0, [m for m in muts if m["Name"] in ("CSBoostAura", "CSDoubleAura")])
    if muts:
        M.apply_to_agents(t0, muts, random.Random(seed))
        M.send_impostor(t0, t1, muts)
        M.before_fight_summons(t, grid, layout, t0, t1, muts, random.Random(seed))
    # Battle.__init__ is what attaches the per-unit skills, and `run.py` packs
    # the agents it produced, so both engines have to start from one.
    return grid, Battle(grid, t0 + t1, seed=seed, tables=t)


SIZES = (("1v1", 1, 1), ("2v2", 2, 2), ("4v6", 4, 6))


def passive_row(job):
    npl, nen, label, ids, item, *enemy = job      # a Mancrack where the row names none
    n = 16
    agree = 0
    tr, dr = [], []
    for s in range(n):
        _, b1 = make_mut(s, ids, item, npl, nen, *enemy)
        g2, b2 = make_mut(s, ids, item, npl, nen, *enemy)
        py = b1.run()
        rs = fast_battle(g2, b2.agents, seed=s, tables=t)
        agree += int(py.winner == rs["winner"])
        tr.append(abs(py.ticks - rs["ticks"]) / max(1, py.ticks))
        a_, b_ = py.total_damage[0], rs["damage"][0]
        dr.append(abs(a_ - b_) / max(1.0, a_, b_))
    return (f"    {label:24s} {f'{agree}/{n}':9s} "
            f"{statistics.mean(tr)*100:7.2f}%  {statistics.mean(dr)*100:7.2f}%")


def passives(pool):
    print("\n== differential: the agent-level passives ==")
    lines = pool.imap(passive_row, [(npl, nen, *case) for _, npl, nen in SIZES
                                    for case in PASSIVE_CASES])
    for size_label, _, _ in SIZES:
        print(f"\n  {size_label}")
        print(f"    {'mechanic':24s} {'winners':9s} {'tick err':9s} damage err")
        for _ in PASSIVE_CASES:
            print(next(lines))


# --------------------------------------------------------------------------
# The per-unit on-death skills. Measured with both sides already in contact and
# the carrier on 1 hp, because an approach is hundreds of ORCA steps and the two
# float widths disagree about those long before they disagree about anything
# else -- put the walk back in and the death effect is buried under it.
from sim.battle import place_at
from sim.spec import build_player_squad as _bps

DEATH_UNITS = ["FireHead", "Firestarter", "Fish", "Ostrich", "PoringMedium",
               "OstrichRider2"]
CELLS = layouts[0].zone("p") or [(0, 0)]
DGRID = Grid.from_layout(layouts[0])


def touching(seed, enemy, players=3, enemy_hp=1.0):
    specs = _bps(t, [("broadsword", 1)] * players)
    size = int((META.get(enemy) or {}).get("Size") or 1)
    foe = [build_unit(ubc, enemy, 1, name=enemy, size=size)]
    t0 = place_at(DGRID, specs, CELLS[:players], team=0)
    t1 = place_at(DGRID, foe, CELLS[:1], team=1)
    if enemy_hp is not None:
        t1[0].hp = enemy_hp
    return Battle(DGRID, t0 + t1, seed=seed, tables=t)


SKILL_OF = {"FireHead": "FireheadDeath", "Firestarter": "FirestarterDeath",
            "Fish": "DamageOnDeath", "Ostrich": "TransformAfterDeath",
            "PoringMedium": "TransformAfterDeath x3",
            "OstrichRider2": "TransformAfterDeath"}


def death_row(unit):
    # a transform is measured 1v1: the fewer bodies in the room, the less the
    # summon has to walk, and walking is the only thing left that separates them
    players = 1 if SKILL_OF[unit].startswith("Transform") else 3
    exact = matched = 0
    for s in range(24):
        py = touching(s, unit, players).run()
        rs = fast_battle(DGRID, touching(s, unit, players).agents, seed=s, tables=t)
        if py.ticks != rs["ticks"]:
            continue
        matched += 1
        exact += int(abs(py.total_damage[0] - rs["damage"][0]) < 0.5
                     and abs(py.total_damage[1] - rs["damage"][1]) < 0.5)
    return f"  {unit:16s} {SKILL_OF[unit]:22s} {f'{matched}/24':13s} {exact}/{matched}"


def deaths(pool):
    print("\n== differential: the per-unit on-death skills ==")
    print(f"  {'unit':16s} {'skill':22s} {'tick-matched':13s} exact")
    for line in pool.imap(death_row, DEATH_UNITS):
        print(line)
    print("  (a transform spawns at an offset drawn from two `uniform` calls, and the")
    print("   two widths place it ~1e-7 apart -- enough to move a swing by a tick once")
    print("   the summon has to walk, which is why those seeds do not tick-match. The")
    print("   Porings spawn in contact and stay exact.)")


# --------------------------------------------------------------------------
# The status casts and the blinks, the last two effect kinds. Same setup as the
# on-death block: both sides in contact, so the measurement is the effect rather
# than the walk.
STATUS_CASTERS = [("Silencer", "Silence"), ("Orb", "Stun"),
                  ("Watcher", "WatcherDisable"), ("Rat", "Panic"),
                  ("PoringSmall2", "Panic"), ("Mushroom", "MushroomBlink"),
                  ("Mushroom2", "MushroomBlink"), ("RangeBlinker", "BlinkAway"),
                  ("RangeBlinker2", "BlinkAway")]


def status_row(job):
    unit, skill = job
    exact = matched = 0
    derr = []
    for s in range(24):
        py = touching(s, unit, 1, enemy_hp=None).run()
        rs = fast_battle(DGRID, touching(s, unit, 1, enemy_hp=None).agents,
                         seed=s, tables=t)
        a_, b_ = py.total_damage[0], rs["damage"][0]
        derr.append(abs(a_ - b_) / max(1.0, a_, b_))
        if py.ticks != rs["ticks"]:
            continue
        matched += 1
        exact += int(abs(a_ - b_) < 0.5
                     and abs(py.total_damage[1] - rs["damage"][1]) < 0.5)
    return (f"  {unit:16s} {skill:16s} {f'{matched}/24':13s} "
            f"{f'{exact}/{matched}':8s} {statistics.mean(derr)*100:7.2f}%")


def statuses(pool):
    print("\n== differential: status casts and blinks ==")
    print(f"  {'unit':16s} {'skill':16s} {'tick-matched':13s} {'exact':8s} damage err")
    for line in pool.imap(status_row, STATUS_CASTERS):
        print(line)
    print("  (a blinker leaves at the first blow and walks back, so the two widths may")
    print("   end the fight a few ticks apart. The damage is what says the blink agrees)")


# --------------------------------------------------------------------------
# Novicator (306): item-less Novices merge into a MegaNovice, which splits back
# on a win or kills them when it dies. Measured on whole fights: the winner, the
# length, and the Novices' health at the end (the split's share).
from sim.mutations import for_class as _for_class
_M306 = _for_class(MUT_BY_ID[306], "Novice")


def make_novices(seed, n_nov, enemy, n_en):
    layout = layouts[seed % len(layouts)]
    grid = Grid.from_layout(layout)
    rng = random.Random(seed)
    specs = [build_unit(ubc, "Novice", 1, name="Novice") for _ in range(n_nov)]
    size = int((META.get(enemy) or {}).get("Size") or 1)
    especs = [build_unit(ubc, enemy, 1, name=enemy, size=size) for _ in range(n_en)]
    t0 = deploy(grid, layout, specs, 0, "p", rng)
    t1 = deploy(grid, layout, especs, 1, "e1", rng)
    apply_class_skills(t, t0, [_M306])
    return grid, Battle(grid, t0 + t1, seed=seed, tables=t), len(t0)


NOVICE_FIGHTS = (("Novice", 5, 3), ("Novice", 5, 5), ("CatBot", 5, 1), ("Mancrack", 5, 3))


def novice_row(job):
    enemy, n_nov, n_en = job
    n = 16
    agree, wins, tr, herr = 0, 0, [], []
    for s in range(n):
        _, b1, k = make_novices(s, n_nov, enemy, n_en)
        g2, b2, _ = make_novices(s, n_nov, enemy, n_en)
        py = b1.run()
        rs = fast_battle(g2, b2.agents, seed=s, tables=t)
        agree += int(py.winner == rs["winner"])
        wins += int(py.winner == 0)
        tr.append(abs(py.ticks - rs["ticks"]) / max(1, py.ticks))
        herr.append(max(abs((b1.agents[i].hp if b1.agents[i].alive else 0.0)
                            - max(0.0, float(rs["hp"][i]))) for i in range(k)))
    label = f"{n_nov} Novices vs {n_en} {enemy}"
    return (f"    {label:26s} {f'{agree}/{n}':9s} {statistics.mean(tr)*100:7.2f}%  "
            f"{statistics.mean(herr):9.2f}     {wins}/{n}")


def novices(pool):
    print("\n== differential: Novicator (306) ==")
    print(f"    {'fight':26s} {'winners':9s} {'tick err':9s} {'Novice hp err':13s} oracle wins")
    for line in pool.imap(novice_row, NOVICE_FIGHTS):
        print(line)


# --------------------------------------------------------------------------
# SummonSimple: a group of ready units casts as one and makes one summon. In
# contact, with the mana already in hand, so the measurement is the grouping and
# the summon.
_SS = {363: ("Monk", "CatBotSummon", 10.0), 364: ("Thrower", "Fish", 50.0),
       320: ("Shooter", "DalekConsumable", 50.0), 360: ("Warrior", "SamuraiSummon", 30.0),
       361: ("Tank", "DeathKnightSummon", 100.0), 362: ("Dodger", "BladeMailerSummon", 40.0),
       357: ("Shooter", "their bombing, which summons nobody", 10.0)}
_ITEM_OF = {}
for _it in t["Items"]:
    _ITEM_OF.setdefault(_it["Class"], _it["Name"])


def grouped(seed, mid, n):
    cls, _, mana = _SS[mid]
    t0 = place_at(DGRID, _bps(t, [(_ITEM_OF[cls], 1)] * n), CELLS[:n], team=0)
    apply_class_skills(t, t0, [_for_class(MUT_BY_ID[mid], cls)])
    for a in t0:
        a.mana = mana
    t1 = place_at(DGRID, [build_unit(ubc, "Mancrack", 1, name="Mancrack")], CELLS[:1], team=1)
    t1[0].hp = 2000.0
    return Battle(DGRID, t0 + t1, seed=seed, tables=t)


GROUPS = ((363, 2), (363, 3), (363, 4), (364, 2), (364, 4),
          (320, 3), (320, 6), (360, 5), (361, 10), (362, 7), (357, 1), (357, 3), (357, 6))


def group_row(job):
    mid, n = job
    agree = exact = matched = 0
    made = set()
    for s in range(24):
        b1 = grouped(s, mid, n)
        py = b1.run()
        made.add(sum(1 for a in b1.agents if a.spec.cls == _SS[mid][1]))
        rs = fast_battle(DGRID, grouped(s, mid, n).agents, seed=s, tables=t)
        agree += int(py.winner == rs["winner"])
        if py.ticks != rs["ticks"]:
            continue
        matched += 1
        exact += int(abs(py.total_damage[0] - rs["damage"][0]) < 0.5
                     and abs(py.total_damage[1] - rs["damage"][1]) < 0.5)
    label = f"{n} {_SS[mid][0]}s" + " bombing" * (mid == 357)
    return (f"  {label:18s} {sorted(made)!s:13s} {f'{agree}/24':9s} {f'{matched}/24':13s} "
            f"{exact}/{matched}")


# Fhtagn 3, Mglw'nafh 2, Wgah'nagl 1 on the summoners: +120% damage, +250%
# health, +100% attack speed for what they summon (`battle.summon_bonus`).
_BONUS = [("damage", 120.0), ("health", 250.0), ("attack_speed", 100.0)]


def boosted(seed, mid, n):
    b = grouped(seed, mid, n)
    for a in b.agents:
        if a.team == 0:
            a.summon_bonus = list(_BONUS)
    return b


BOOSTED = ((363, 2), (363, 4), (364, 2), (364, 4), (320, 3), (360, 5), (361, 10), (362, 7))


def boosted_row(job):
    mid, n = job
    agree = exact = matched = 0
    for s in range(24):
        py = boosted(s, mid, n).run()
        rs = fast_battle(DGRID, boosted(s, mid, n).agents, seed=s, tables=t)
        agree += int(py.winner == rs["winner"])
        if py.ticks != rs["ticks"]:
            continue
        matched += 1
        exact += int(abs(py.total_damage[0] - rs["damage"][0]) < 0.5
                     and abs(py.total_damage[1] - rs["damage"][1]) < 0.5)
    label = f"{n} {_SS[mid][0]}s"
    return f"  {label:16s} {f'{agree}/24':9s} {f'{matched}/24':13s} {exact}/{matched}"


def summons(pool):
    print("\n== differential: SummonSimple (320, 360 to 364) and ShooterBombing (357), in contact ==")
    print(f"  {'squad':18s} {'oracle summons':13s} {'winners':9s} {'tick-matched':13s} exact")
    for line in pool.imap(group_row, GROUPS):
        print(line)
    print("\n== differential: SummonSimple with the grid's summon bonus ==")
    print(f"  {'squad':16s} {'winners':9s} {'tick-matched':13s} exact")
    for line in pool.imap(boosted_row, BOOSTED):
        print(line)


def speed():
    print("\n== speed ==")
    N = 40
    py_t0 = time.perf_counter()
    for s in range(N):
        g2, ag2 = make(s)
        Battle(g2, ag2, seed=s, tables=t).run()
    py_el = time.perf_counter() - py_t0

    rs_t0 = time.perf_counter()
    for s in range(N):
        g2, ag2 = make(s)
        fast_battle(g2, Battle(g2, ag2, seed=s, tables=t).agents, seed=s, tables=t)
    rs_el = time.perf_counter() - rs_t0

    batches = []
    for s in range(N):
        g2, ag2 = make(s)
        batches.append(Battle(g2, ag2, seed=s, tables=t).agents)
    g, _ = make(0)
    bt0 = time.perf_counter()
    fast_batch(g, batches, tables=t)
    b_el = time.perf_counter() - bt0

    print(f"  python oracle : {py_el/N*1000:8.2f} ms/battle")
    print(f"  rust (1 call) : {rs_el/N*1000:8.2f} ms/battle   {py_el/rs_el:6.1f}x")
    print(f"  rust (batched): {b_el/N*1000:8.2f} ms/battle   {py_el/b_el:6.1f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    with multiprocessing.Pool(args.jobs) as pool:
        for section in (enemies, passives, deaths, statuses, novices, summons):
            section(pool)
    speed()


if __name__ == "__main__":
    main()
