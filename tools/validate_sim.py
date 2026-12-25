"""Sanity checks on the reference battle sim.

These are internal-consistency checks, not fidelity checks: they prove the sim
does what this code says it does. Fidelity against the real game still needs
in-game fights to compare against.
"""
import dataclasses
import itertools
import random
import statistics
import sys
import time

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import collections

from sim.assumptions import ROOM_SIZE
from sim.attacks import BURST, FLY, HIT, NEAR, SHOVE
from sim.battle import Battle, Revival, apply_class_skills, apply_damage, death_time, deploy
from sim.data import items_by_name, load_ruleset, parse_room_layouts, units_by_class
from sim.nav import Grid, astar
from sim.spec import build_enemy_pack, build_player_squad, build_unit

# The checks below quote the numbers of the install's tables.
TABLES = load_ruleset(strict=False, source="install")
LAYOUTS = parse_room_layouts(TABLES["RoomLayouts"])
LAYOUT = LAYOUTS[0]
GRID = Grid.from_layout(LAYOUT)

failures = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        failures.append(name)


def fight(loadout, pack_class, n_enemies, seed):
    squad = build_player_squad(TABLES, loadout)
    pack = next(p for p in TABLES["EnemyPacks"] if p["Class"] == pack_class)
    enemies = build_enemy_pack(TABLES, pack)[:n_enemies]
    rng = random.Random(seed)
    agents = deploy(GRID, LAYOUT, squad, 0, "p", rng) + deploy(GRID, LAYOUT, enemies, 1, "e1", rng)
    return Battle(GRID, agents, seed=seed).run()


print("== damage formula (verified against CS_Damage.Apply) ==")
check("flat armor subtraction", apply_damage(60, 5, 0) == 55.0)
check("floors at 1 damage", apply_damage(3, 5, 0) == 1.0)
check("never raises damage below 1", apply_damage(0.5, 5, 0) == 0.5)
check("resistance is multiplicative", apply_damage(60, 0, 0.25, magical=True) == 45.0)
check("zero armor is a no-op", apply_damage(60, 0, 0) == 60.0)

print("\n== stat composition (verified against the Swordsman prefab) ==")
ubc, items = units_by_class(TABLES), items_by_name(TABLES)
sw = build_unit(ubc, "Novice", 1, items["broadsword"])
check("speed 80 + 20 = 100 (UnitMovement.speed)", sw.speed == 100.0, f"got {sw.speed}")
check("health 70 + 160 = 230", sw.health == 230.0, f"got {sw.health}")
check("damage 20 + 60 = 80", sw.damage == 80.0, f"got {sw.damage}")
check("armor 1 + 5 = 6", sw.armor == 6.0, f"got {sw.armor}")
check("melee flagged", sw.melee)

gun = build_unit(ubc, "Novice", 1, items["gun"])
check("gun is ranged", gun.attack_kind == FLY)
check("gun reach is 10 x 16 = 160", gun.range_world == 160.0, f"got {gun.range_world}")

print("\n== level scaling ==")
# One level, applied to both halves. The class row is re-read at the new level
# (`CS_Units.LevelUp`) and the item's bonus is recomputed there
# (`CS_Item.ApplyBonus`), so a level-3 human is a level-3 Novice carrying a
# level-3 broadsword. The per-level term compounds as a percentage rather than
# adding: `CS_Item.GetBonus` is `value * powf(1 + perLevel/100, level - 1)`.
l1 = build_unit(ubc, "Novice", 1, items["broadsword"])
l3 = build_unit(ubc, "Novice", 3, items["broadsword"])
_bs = items["broadsword"]
check("the class row is re-read at the new level",
      l3.damage - l1.damage
      == (ubc["Novice"][3]["Damage"] - ubc["Novice"][1]["Damage"])
      + _bs["Damage"] * ((1 + _bs["DamagePerLevel"] / 100) ** 2 - 1),
      f"got {l3.damage - l1.damage:.3f}")
check("DamagePerLevel compounds, it does not add",
      abs((l3.damage - ubc["Novice"][3]["Damage"]) - 60 * 1.1 ** 2) < 1e-9,
      f"item part {l3.damage - ubc['Novice'][3]['Damage']:.3f}, "
      f"additive would be {60 + 2 * 10}")
check("Speed has no per-level term", l3.speed == l1.speed, f"{l1.speed} -> {l3.speed}")

print("\n== pathfinding ==")
p = astar(GRID, (0, 0), (GRID.rows - 1, GRID.cols - 1))
check("finds a path across the room", len(p) > 0, f"{len(p)} cells")
check("path starts and ends right", p[0] == (0, 0) and p[-1] == (GRID.rows - 1, GRID.cols - 1))
check("path is 8-connected", all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1
                                 for a, b in itertools.pairwise(p)))

print("\n== determinism ==")
r1 = fight([("broadsword", 1)] * 6, "Mancrack", 6, seed=7)
r2 = fight([("broadsword", 1)] * 6, "Mancrack", 6, seed=7)
check("same seed gives same result",
      (r1.winner, r1.ticks, r1.total_damage) == (r2.winner, r2.ticks, r2.total_damage))
r3 = fight([("broadsword", 1)] * 6, "Mancrack", 6, seed=8)
check("different seed changes something", (r1.ticks, r1.total_damage) != (r3.ticks, r3.total_damage))

print("\n== fights terminate and scale sensibly ==")
res = [fight([("broadsword", 1)] * 6, "Mancrack", 6, s) for s in range(12)]
decisive = sum(1 for r in res if r.winner is not None)
check("all fights reach a decision", decisive == len(res), f"{decisive}/{len(res)}")
wins = sum(1 for r in res if r.winner == 0)
print(f"      6 broadswords vs 6 Mancrack: player wins {wins}/{len(res)}, "
      f"median {statistics.median(r.seconds for r in res):.1f}s")

big = [fight([("broadsword", 1)] * 6, "Mancrack", 16, s) for s in range(6)]
big_wins = sum(1 for r in big if r.winner == 0)
check("being outnumbered 16v6 hurts", big_wins < wins, f"player wins {big_wins}/{len(big)}")

print("\n== ranged behaviour ==")
rr = [fight([("gun", 1)] * 6, "Mancrack", 6, s) for s in range(6)]
rwins = sum(1 for r in rr if r.winner == 0)
print(f"      6 guns vs 6 Mancrack: player wins {rwins}/{len(rr)}, "
      f"median {statistics.median(r.seconds for r in rr):.1f}s")
check("ranged squad also resolves", all(r.winner is not None for r in rr))

print("\n== behaviour trees ==")
import json
import pathlib

from sim.bt import build_tree
from sim.bt_leaves import NOT_MODELLED, BTContext, UnknownLeaf, _PREFIX_NOT_MODELLED

BT_FILES = sorted(pathlib.Path("data/extracted/bt").glob("*.json"))
built, build_fail = 0, []
for f in BT_FILES:
    try:
        build_tree(json.loads(f.read_text(encoding="utf-8")))
        built += 1
    except Exception as e:
        build_fail.append(f"{f.stem}: {e}")
check("every shipped tree builds", built == len(BT_FILES), f"{built}/{len(BT_FILES)}")
if build_fail:
    for m in build_fail:
        print("        " + m)

# Every leaf must be either implemented or explicitly declared unmodelled.
leaves = collections.Counter()
for f in BT_FILES:
    for n in json.loads(f.read_text(encoding="utf-8"))["nodes"]:
        for key in ("_action", "_condition"):
            v = n.get(key)
            if isinstance(v, dict):
                leaves[(key, v.get("$type", "?"))] += 1
                for sub in v.get("conditions", []) or []:
                    if isinstance(sub, dict):
                        leaves[("_condition", sub.get("$type", "?"))] += 1

_rng = random.Random(0)
_squad = build_player_squad(TABLES, [("broadsword", 1)] * 2)
_pack = next(p for p in TABLES["EnemyPacks"] if p["Class"] == "Mancrack")
_ags = (deploy(GRID, LAYOUT, _squad, 0, "p", _rng)
        + deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:2], 1, "e1", _rng))
_b = Battle(GRID, _ags, seed=0)
_ags[0].target = _ags[2]
_ctx = BTContext(_ags[0], _b)
# Leaves act on the action bound by the enclosing ActionScope, so the probe has
# to bind one the way the tree would.
_ctx.action = _ags[0].actions[0]

unknown = []
for (kind, name) in leaves:
    if name in NOT_MODELLED or name.startswith(_PREFIX_NOT_MODELLED):
        continue
    if name == "NodeCanvas.Framework.ConditionList":
        continue
    try:
        _ctx._condition(name, None) if kind == "_condition" else _ctx._action(name, None)
    except UnknownLeaf:
        unknown.append(name)
check("no undeclared leaf types", not unknown, f"{len(leaves)} types, unknown: {unknown}")

print("\n== attack cadence follows NC-DefaultAttack ==")
from sim.assumptions import DEFAULT as A

_sq = build_player_squad(TABLES, [("broadsword", 1)])
_en = build_enemy_pack(TABLES, _pack)[:1]
_rng2 = random.Random(5)
_a = deploy(GRID, LAYOUT, _sq, 0, "p", _rng2) + deploy(GRID, LAYOUT, _en, 1, "e1", _rng2)
# dataclasses.replace, not mutation: A is the shared DEFAULT instance and
# mutating it would leak into every later check in this run.
_bt = Battle(GRID, _a, assumptions=dataclasses.replace(A, max_fight_seconds=20.0), seed=5)
hits = []
_orig = _bt.hit
# team 0 only: both sides engage simultaneously, so pooling teams would show
# spurious zero-length gaps between two different units swinging on one tick.
_bt.hit = lambda team, tgt, raw, **kw: (
    hits.append(_bt.tick_count) if team == 0 else None,
    _orig(team, tgt, raw, **kw))
_bt.run()
gaps = [(b_ - a_) / A.tick_hz for a_, b_ in itertools.pairwise(hits)]
expected = _sq[0].attack_period
check("swing interval matches the cycle",
      bool(gaps) and all(abs(g - expected) < 0.06 for g in gaps),
      f"expected {expected:.2f}s, got {[round(g,2) for g in gaps]}")

print("\n== interruptor aborts a swing when the target dies ==")
# The tree on its own, with scripted leaves.
from sim.bt import Status as _S
from sim.bt import build_tree as _bt_build

_tree = _bt_build(json.loads(pathlib.Path("data/extracted/bt/NC-DefaultAttack.json")
                             .read_text(encoding="utf-8")))


class _FakeCtx:
    """Drives the real tree with scripted leaf results."""

    def __init__(self):
        self.guards = {}
        self.applicable = True
        self.interrupts = 0
        self.damage = 0
        self.anim = 0

    def eval_condition(self, spec, node):
        name = (spec or {}).get("$type", "")
        val = {"BT.DefaultAttack.ReadyToAct": True,
               "BT.DefaultAttack.IsStillApplicable": self.applicable}.get(name, True)
        return (not val) if (spec or {}).get("_invert") else val

    def run_action(self, spec, node):
        name = (spec or {}).get("$type", "")
        if name == "WaitForAnimation":
            self.anim -= 1
            return _S.RUNNING if self.anim > 0 else _S.SUCCESS
        if name == "BT.DefaultAttack.StartExecution":
            self.anim = 3
            return _S.SUCCESS
        if name == "BT.DefaultAttack.AfterAttackAnimation":
            self.damage += 1
            self.anim = 3
            return _S.SUCCESS
        if name == "BT.DefaultAttack.StopIfRunning":
            return _S.FAILURE
        return _S.SUCCESS

    def switch_index(self, raw):
        return 0

    def on_interrupt(self, node):
        self.interrupts += 1


_ctx = _FakeCtx()
_tree.tick(_ctx)                       # StartExecution, animation running
_tree.tick(_ctx)
check("no damage while the attack animation runs", _ctx.damage == 0, f"damage={_ctx.damage}")
_ctx.applicable = False                # target stops being valid mid-swing
_tree.tick(_ctx)
check("interruptor fired", _ctx.interrupts == 1, f"interrupts={_ctx.interrupts}")
check("no damage landed after the interrupt", _ctx.damage == 0, f"damage={_ctx.damage}")

_ctx2 = _FakeCtx()                     # uninterrupted swing does land damage
for _ in range(12):
    _tree2 = _tree
    _tree2.tick(_ctx2)
check("an uninterrupted swing lands damage", _ctx2.damage >= 1, f"damage={_ctx2.damage}")

print("\n== item stat composition ==")
_lance = build_unit(ubc, "Novice", 1, items["lance"], 1)
_grenade = build_unit(ubc, "Novice", 1, items["throwing-grenade"], 1)
_opm = build_unit(ubc, "Novice", 1, items["opm-costume"], 1)
# Item AttackSpeed is a percentage: Novice 0.5 with lance +40% -> 0.7/s.
check("attack speed composes as a percentage",
      abs(_lance.attack_period - 1 / 0.7) < 1e-6, f"got {_lance.attack_period:.3f}s")
check("negative attack speed slows rather than zeroing",
      abs(_grenade.attack_period - 2.5) < 1e-6, f"got {_grenade.attack_period:.3f}s")
check("heavy weapons swing slower", _opm.attack_period > _lance.attack_period,
      f"opm {_opm.attack_period:.2f}s vs lance {_lance.attack_period:.2f}s")
check("dps stays in a sane range",
      all(1 < build_unit(ubc, "Novice", 1, i, 1).damage /
          build_unit(ubc, "Novice", 1, i, 1).attack_period < 500
          for i in TABLES["Items"] if i["Damage"]),
      "every item between 1 and 500 dps")

print("\n== reach vs body size ==")
# Steering keeps two units the sum of their radii apart, so a reach under that
# never lands a hit. `C_Action.InRange` counts both bodies on top of the range,
# which keeps every weapon and class able to hit a target it stands against.
from sim.battle import Agent as _ReachAgent
_reach_b = Battle(GRID, [], build_trees=False)


def _reaches_own_size(spec) -> bool:
    a = _ReachAgent(spec=spec, team=0, x=0.0, y=0.0, hp=1.0)
    t = _ReachAgent(spec=spec, team=1, x=2 * spec.radius, y=0.0, hp=1.0)
    return _reach_b.in_range(a, None, t)


_unreachable = set()
for i in TABLES["Items"]:
    if not i["Damage"]:
        continue
    if not _reaches_own_size(build_player_squad(TABLES, [(i["Name"], 1)])[0]):
        _unreachable.add(i["Name"])
for _cls, _levels in units_by_class(TABLES).items():
    _size = int((TABLES["Meta"]["Classes"].get(_cls) or {}).get("Size") or 1)
    if not _reaches_own_size(build_unit(units_by_class(TABLES), _cls, min(_levels),
                                        name=_cls, size=_size)):
        _unreachable.add(_cls)
check("every item and unit class can reach a same-size target", not _unreachable,
      f"unreachable: {sorted(_unreachable)}")

# The scale (notes/reference-sim.md, "Scale").
print("\n== scale ==")
from sim.nav import ROOM, inset_of

_top = {lay.top for lay in LAYOUTS}
check("every layout's cells stand inside the room's 480 by 209",
      all(Grid.from_layout(lay).to_world(r, c)[0] < ROOM_SIZE[0]
          and Grid.from_layout(lay).to_world(r, c)[1] < ROOM_SIZE[1]
          for lay in LAYOUTS for z in ("p", "e1", "e2") for r, c in lay.zone(z)),
      f"{len(LAYOUTS)} layouts, blank rows above {sorted(_top)}")
_n1 = build_unit(ubc, "Novice", 1, size=1)
_n3 = build_unit(ubc, "Novice", 1, size=3)
_one = _ReachAgent(spec=_n1, team=0, x=0.0, y=0.0, hp=1.0)
_edge = []
for _spec in (_n1, _n3):
    _reach = 8.0 + 8.0 + 8.0 * _spec.size          # Range 0 is 8, plus both bodies
    _edge.append([_reach_b.in_range(_one, None, _ReachAgent(
        spec=_spec, team=1, x=_reach + d, y=0.0, hp=1.0)) for d in (-0.1, 0.1)])
check("a unit with Range 0 reaches 8 past the two bodies, 8 wide for each point of Size",
      _edge == [[True, False]] * 2, f"{_edge}")
check("the walking grid is 33 by 78 nodes of 6, one node smaller all round for Size 3",
      ROOM.clamp_world(-50.0, -50.0, 0)[0] < ROOM.clamp_world(-50.0, -50.0, inset_of(3))[0]
      and (ROOM.rows, ROOM.cols, ROOM.tile) == (33, 78, 6.0))

print("\n== class skills ==")
from sim.actions import (PASSIVE_SKILLS, resolve_class_skills,
                         skill_for_class)

_classes = sorted({i["Class"] for i in TABLES["Items"]})
check("every player class is in Meta.Classes",
      all(c in TABLES["Meta"]["Classes"] for c in _classes), f"{len(_classes)} classes")

# level selection follows HumansRequired
_lv = {n: resolve_class_skills(TABLES, {"Warrior": n}).get("Warrior", {}).get("level")
       for n in range(1, 6)}
check("class skill level follows HumansRequired",
      _lv == {1: None, 2: 1, 3: 2, 4: 3, 5: 4}, f"{_lv}")

_rep = {}
for i in TABLES["Items"]:
    _rep.setdefault(i["Class"], i["Name"])

_no_skill = [c for c in _classes if not skill_for_class(TABLES, c)]
check("only Plant has no class skill", _no_skill == ["Plant"], f"{_no_skill}")

_fired, _missing = [], []
for cls in _classes:
    name = skill_for_class(TABLES, cls)
    if not name:
        continue
    squad = build_player_squad(TABLES, [(_rep[cls], 1)] * 5)
    rng = random.Random(3)
    team0 = deploy(GRID, LAYOUT, squad, 0, "p", rng)
    resolved = apply_class_skills(TABLES, team0)
    agents = team0 + deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:6], 1, "e1", rng)
    b = Battle(GRID, agents, seed=3, tables=TABLES)
    r = b.run()
    if name in PASSIVE_SKILLS:
        got = team0[0].crit_chance > 0 or team0[0].attack_speed_pct > 0
    else:
        got = sum(v for k, v in r.casts.items() if k != "attack") > 0
    (_fired if got else _missing).append(f"{cls}:{name}")
check("every class skill takes effect", not _missing,
      f"{len(_fired)} fired, missing: {_missing}")

# summons actually appear
_sq = build_player_squad(TABLES, [(_rep["Cultist"], 1)] * 5)
_rng4 = random.Random(2)
_t0 = deploy(GRID, LAYOUT, _sq, 0, "p", _rng4)
apply_class_skills(TABLES, _t0)
_b4 = Battle(GRID, _t0 + deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:6], 1, "e1", _rng4),
             seed=2, tables=TABLES)
_b4.run()
check("Cultist summons a real unit",
      any(a.summoned for a in _b4.agents),
      f"{sum(1 for a in _b4.agents if a.summoned)} summoned")

print("\n== per-unit skills ==")
from sim.unit_skills import coverage

_cov = coverage(TABLES)
check("every CSClass in use is registered", not _cov["unregistered"],
      f"unregistered: {_cov['unregistered']}")
_tot = sum(_cov["by_kind"].values())
_handled = _cov["by_kind"].get("noop", 0) + _cov["by_kind"].get(
    "passive", 0) + _cov["by_kind"].get("active", 0)
print(f"      {_tot} skill uses: " + ", ".join(
    f"{k} {v}" for k, v in sorted(_cov['by_kind'].items(), key=lambda x: -x[1])))
check("most skill uses are handled", _handled / _tot > 0.75,
      f"{_handled}/{_tot} = {_handled/_tot*100:.0f}%")

# Resistance is a percentage in the table and a fraction in the formula.
_mr = build_unit(ubc, "MagicResistant", 1)
check("resistance is scaled to a fraction", 0.0 < _mr.resistance <= 1.0,
      f"got {_mr.resistance}")
check("magical damage is reduced, not inverted",
      0 < apply_damage(100, 0, _mr.resistance, magical=True) < 100,
      f"got {apply_damage(100, 0, _mr.resistance, magical=True):.1f}")

# Melee must be able to touch a larger body: reach is built from BOTH radii.
_small = build_player_squad(TABLES, [("broadsword", 1)])[0]
_bigcls = next(c for c in units_by_class(TABLES)
               if int((TABLES["Meta"]["Classes"].get(c) or {}).get("Size") or 1) >= 2)
_big = build_unit(ubc, _bigcls, 1,
                  size=int(TABLES["Meta"]["Classes"][_bigcls]["Size"]))
_rngX = random.Random(1)
_t0 = deploy(GRID, LAYOUT, [_small] * 3, 0, "p", _rngX)
apply_class_skills(TABLES, _t0)
_bX = Battle(GRID, _t0 + deploy(GRID, LAYOUT, [_big], 1, "e1", _rngX),
             assumptions=dataclasses.replace(A, max_fight_seconds=30.0),
             seed=1, tables=TABLES)
_rX = _bX.run()
check(f"melee can damage a Size-{_big.size} target ({_bigcls})",
      _rX.total_damage[0] > 0, f"dealt {_rX.total_damage[0]:.0f}")

# SplashAround: Mancrack's skill 18 should spread damage across the squad.
_rngS = random.Random(4)
_t0s = deploy(GRID, LAYOUT, build_player_squad(TABLES, [("broadsword", 1)] * 6), 0, "p", _rngS)
apply_class_skills(TABLES, _t0s)
_bs = Battle(GRID, _t0s + deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:4], 1, "e1", _rngS),
             seed=4, tables=TABLES)
_man = _bs.agents[6]
_percent, _radius = _man.splash
_rim = _radius + 1.5 * _t0s[0].spec.body       # the target's body and half of theirs
for _o, _dx in zip(_t0s, (0.0, 10.0, _rim - 0.1, _rim + 0.1, 200.0, 250.0)):
    _o.x, _o.y = 100.0 + _dx, 100.0
_bs._splash(_man, _t0s[0], 100.0, _man.splash)
_hurt = [round(a.spec.health - a.hp, 3) for a in _t0s]
check("SplashAround hits the others around its target, as far as its radius and their bodies",
      _hurt[0] == 0.0 and _hurt[1] == _hurt[2] == _percent - _t0s[1].armor
      and _hurt[3:] == [0.0] * 3, f"{_hurt}")

print("\n== control effects ==")


def _duel(seed=3, secs=12.0):
    rng = random.Random(seed)
    t0 = deploy(GRID, LAYOUT, build_player_squad(TABLES, [("broadsword", 1)]), 0, "p", rng)
    e = deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:1], 1, "e1", rng)
    b = Battle(GRID, t0 + e, assumptions=dataclasses.replace(A, max_fight_seconds=secs),
               seed=seed, tables=TABLES)
    return b, t0[0], e[0]


# a stunned unit deals no damage
_b1, _p1, _e1 = _duel()
for _ in range(int(12 * A.tick_hz)):
    _p1.apply_status("stun", 1.0)
    _b1.step()
check("a permanently stunned unit deals no damage", _b1.damage_done[0] == 0.0,
      f"dealt {_b1.damage_done[0]:.0f}")

# an unstunned one does
_b2, _p2, _e2 = _duel()
_b2.run()
check("the same duel without stun does damage", _b2.damage_done[0] > 0,
      f"dealt {_b2.damage_done[0]:.0f}")

# silence blocks skills but not the plain attack
_rngZ = random.Random(6)
_sq = build_player_squad(TABLES, [("ring-green", 1)] * 5)   # Mage -> Mage class skill
_t0z = deploy(GRID, LAYOUT, _sq, 0, "p", _rngZ)
apply_class_skills(TABLES, _t0z)
_bz = Battle(GRID, _t0z + deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:4], 1, "e1", _rngZ),
             assumptions=dataclasses.replace(A, max_fight_seconds=25.0), seed=6, tables=TABLES)
for _ in range(int(25 * A.tick_hz)):
    if not any(x.alive for x in _t0z):
        break
    for x in _t0z:
        x.apply_status("silence", 1.0)
    _bz.step()
_silenced_casts = sum(v for k, v in _bz.casts.items() if k != "attack")
check("silence blocks skills", _silenced_casts == 0, f"{_silenced_casts} casts while silenced")
check("silence leaves the plain attack alone", _bz.casts.get("attack", 0) > 0,
      f"{_bz.casts.get('attack', 0)} attacks")

# knockback displaces
_b3, _p3, _e3 = _duel(seed=8)
_b3.step()
_x0, _y0 = _e3.x, _e3.y
import math as _math
_e3.apply_status("stun", 1e6)          # no walking back
_b3.push(_e3, _p3.x, _p3.y, speed=200.0, accel=-1000.0)
_steps = 0
while _e3.knockback is not None:
    _b3.step()
    _steps += 1
# It slows down to a stop: v^2 / 2a = 20 units and v / a = 0.2 s, plus what the
# first step of a fixed 0.02 s adds.
_pushed = _math.hypot(_e3.x - _x0, _e3.y - _y0)
check("a knockback slows down to a stop over v^2 / 2a",
      _steps == 10 and abs(_pushed - 22.0) < 0.5, f"moved {_pushed:.1f} in {_steps} steps")

# Targets, walking and interrupts (notes/reference-sim.md, "Choosing targets").
_bt, _pt, _et = _duel(seed=8)
_pt.apply_status("stun", 1e6)          # out of the way
_sw = _et.actions[0]
_touch = _pt.spec.radius + _et.spec.radius
_pt.x, _pt.y, _et.x, _et.y = 60.0, 20.0, 60.0 + _touch, 20.0
_bt.step()
_swung, _cool = _sw.swinging, _sw.cooldown_left
_et.apply_status("stun", 0.1)
_hp = _pt.hp
for _ in range(5):
    _bt.step()
check("a stun cancels a swing, which keeps its cooldown",
      _swung and not _sw.swinging and _pt.hp == _hp and 0.0 < _sw.cooldown_left < _cool,
      f"{_swung} {_sw.swinging} {_sw.cooldown_left:.2f}")
_et.vx = 5.0                           # left over, it does not walk
_bt.step()
check("a unit that stands waits for its cooldown, and is not moved by what it was doing",
      not _sw.swinging and not _et.running and _et.vx == 0.0)
_pt.x = 10.0                           # gone: the unit walks after it
for _ in range(400):
    _bt.step()
    if _sw.swinging:
        break
_left = _sw.cooldown_left
check("a unit that walked to its target swings on arrival",
      _sw.swinging and abs(_left - _sw.cooldown) < 1e-9, f"{_left:.2f}")

_rngT = random.Random(4)
_bt = Battle(GRID, deploy(GRID, LAYOUT, build_player_squad(TABLES, [("broadsword", 1)]), 0, "p", _rngT)
             + deploy(GRID, LAYOUT, build_enemy_pack(TABLES, _pack)[:2], 1, "e1", _rngT),
             assumptions=A, seed=4, tables=TABLES)
_pt, _near, _far = _bt.agents
for _o in (_near, _far):
    _o.apply_status("stun", 1e6)
_bt.add_buff(_pt, 1e6, speed_flat=10.0 - _pt.speed)
_pt.x, _pt.y, _near.x, _near.y, _far.x, _far.y = 20.0, 20.0, 70.0, 20.0, 100.0, 20.0
_bt.step()
_first = _pt.target is _near and _pt.running
_wait = _pt.actions[0].search_at - _bt.tick_count
_near.x, _far.x = 100.0, 70.0          # now the other one is nearer
for _ in range(_wait - 1):
    _bt.step()
_kept = _pt.target is _near
_bt.step()
check("a walking unit looks for the nearest enemy again after 0.4 to 0.6 s, not before",
      _first and 0.4 * A.tick_hz <= _wait <= 0.6 * A.tick_hz and _kept and _pt.target is _far,
      f"{_first} {_wait} {_kept} {_pt.target is _far}")
_touch = _pt.spec.radius + _near.spec.radius
_near.x, _near.y, _far.x, _far.y = _pt.x + _touch, _pt.y, _pt.x - _touch, _pt.y
_pt.target = _near
_bt.step()
_stays = _pt.target is _near and _pt.actions[0].swinging
_near.x += 60.0                        # out of range, alive: the swing goes on
_bt.step()
_goes_on = _pt.actions[0].swinging and _pt.target is _near
_near.hp = 0.0
_bt.step()
check("a swing keeps its target while that one lives, then turns to another in range",
      _stays and _goes_on and _pt.actions[0].swinging and _pt.target is _far,
      f"{_stays} {_goes_on} {_pt.target is _far}")

# Units that stand are in the way of those that walk (notes/reference-sim.md,
# "Units in the way").
from sim.nav import NODE_COST, NODE_COST_MOST


def _crowd(players, places, seed=4, item="broadsword"):
    """Players at `players`, then one stunned enemy at each of `places`."""
    rng = random.Random(seed)
    pack = (build_enemy_pack(TABLES, _pack)[:1] * len(places))
    b = Battle(GRID, deploy(GRID, LAYOUT,
                            build_player_squad(TABLES, [(item, 1)] * len(players)), 0, "p", rng)
               + deploy(GRID, LAYOUT, pack, 1, "e1", rng), assumptions=A, seed=seed, tables=TABLES)
    for a, (x, y) in zip(b.agents, players + places):
        a.x, a.y = x, y
        if a.team == 1:
            a.apply_status("stun", 1e6)
    return b, b.agents[:len(players)], b.agents[len(players):]


# A friend stands on the straight line to the only enemy.
_bt, (_pt, _mate), (_far,) = _crowd([(60.0, 60.0), (110.0, 60.0)], [(200.0, 60.0)])
_mate.apply_status("stun", 1e6)
_gap, _was, _off = 1e9, (_mate.x, _mate.y), 0.0
for _ in range(300):
    _bt.step()
    _gap = min(_gap, _math.hypot(_pt.x - _mate.x, _pt.y - _mate.y))
    _off = max(_off, abs(_pt.y - 60.0))
    if _pt.actions[0].swinging:
        break
check("a walking unit goes round one that stands, without touching or moving it",
      _pt.actions[0].swinging and _gap > _pt.spec.radius + _mate.spec.radius - 0.5
      and _off > 12.0 and (_mate.x, _mate.y) == _was,
      f"gap {_gap:.1f}, {_off:.1f} off the line, {(_mate.x, _mate.y)}")

# A sword does not reach an enemy inside a ring of others: the unit goes for one
# of the ring.
_ring = [(200.0 + 17.0 * _math.cos(_k * _math.pi / 4), 100.0 + 17.0 * _math.sin(_k * _math.pi / 4))
         for _k in range(8)]
_bt, (_pt,), _foes = _crowd([(100.0, 100.0)], [(200.0, 100.0)] + _ring)
_bt.step()
check("a path that ends at the crowd picks an enemy that the attack reaches from there",
      _pt.running and _pt.target in _foes[1:], f"target {_foes.index(_pt.target)}")

# The same ring, but of friends: there is nobody else to go for, so the unit
# waits while its node cost rises to the most it can be.
_bt, _ours, _foes = _crowd([(100.0, 100.0)] + _ring, [(200.0, 100.0)])
for _o in _ours[1:]:
    _o.apply_status("stun", 1e6)
_pt, _costs = _ours[0], []
for _ in range(12):
    _bt.step()
    _costs.append(_pt.node_cost)
_waits = not _pt.running and _pt.x == 100.0
for _o in _ours[1:]:
    _o.hp = 0.0                        # the way is free
for _ in range(3):
    _bt.step()
_goes = _pt.running and _pt.target is _foes[0]
_pt.apply_status("stun", 0.1)
_bt.step()
check("a unit with no way to an enemy waits, and its node cost rises until it can walk and stops",
      _waits and _costs[0] > NODE_COST and _costs[-1] == NODE_COST_MOST and _goes
      and _pt.node_cost == NODE_COST, f"{_costs} {_waits} {_goes} {_pt.node_cost}")

print("\n== merge strategies ==")
from sim.data import _merge_grid, load_ruleset

_strict_ok, _strict_fail = [], []
for _chip in ("default", "easy", "hard"):
    for _wf in (False, True):
        try:
            load_ruleset("Default", _chip, without_food=_wf, strict=True, source="install")
            _strict_ok.append((_chip, _wf))
        except Exception as e:
            _strict_fail.append(f"{_chip}/wf={_wf}: {type(e).__name__}: {e}")
check("every chip loads strictly", not _strict_fail, f"{len(_strict_ok)} ok, {_strict_fail}")

_STRICT = load_ruleset("Default", "default", strict=True, source="install")

# __remove really removes: Default/WithoutFood ships exactly 41 __remove rows.
_wf_tables = load_ruleset("Default", "default", without_food=True, strict=True,
                          source="install")
_removed = len(_STRICT["MutationsByLevel"]) - len(_wf_tables["MutationsByLevel"])
check("__remove drops rows from MutationsByLevel", _removed == 41,
      f"1296 -> {len(_wf_tables['MutationsByLevel'])}, dropped {_removed}")

# mergeGrid keeps base keys the override does not mention, and merges
# CombinedMutations by ID rather than replacing the list.
_base = {"Width": 5, "Mutations": {"a": 1},
         "CombinedMutations": [{"ID": 1, "x": 1}, {"ID": 2, "x": 2}]}
_over = {"CombinedMutations": [{"ID": 2, "x": 99}, {"ID": 3, "x": 3}]}
_m = _merge_grid(_base, _over)
check("mergeGrid keeps untouched keys", _m["Width"] == 5 and _m["Mutations"] == {"a": 1})
_ids = {r["ID"]: r["x"] for r in _m["CombinedMutations"]}
check("mergeGrid merges CombinedMutations by ID", _ids == {1: 1, 2: 99, 3: 3}, f"{_ids}")

print("\n== mutations ==")
from sim.mutations import (apply_to_agents, apply_to_specs, before_fight_summons,
                           coverage as mut_coverage, is_timed, mutation_params, offered_at_level)

_mc = mut_coverage(_STRICT)
check("every mutation Name is registered", not _mc["unregistered"],
      f"unregistered: {_mc['unregistered']}")
_mt = sum(_mc["by_kind"].values())
_mh = _mt - _mc["by_kind"].get("unimplemented", 0)
print(f"      {_mt} definitions: " + ", ".join(
    f"{k} {v}" for k, v in sorted(_mc['by_kind'].items(), key=lambda x: -x[1])))
print(f"      handled {_mh}/{_mt} = {_mh/_mt*100:.0f}%  (mutations are mostly bespoke)")

# An offer is one (id, class) pair (`C_Mutations.ExtractClasses`,
# `TryGetTreasureParameters`): "All" is the one pair that covers every unit,
# "Random" any of the ten upgraded classes, a list any one of its classes.
from sim.mutations import UPGRADED_CLASSES as _UPG
from sim.mutations import offer_classes as _offer_classes
check("a mutation is offered per class: All once, Random ten ways, a list per entry",
      _offer_classes({"Class": "All"}) == ["All"]
      and _offer_classes({"Class": "Random"}) == list(_UPG) and len(_UPG) == 10
      and _offer_classes({"Class": "Warrior,Tank"}) == ["Warrior", "Tank"])
from sim.run import RunState as _RS
_rp = _RS.new(_STRICT, seed=8)
_rp.level = 5
_pool5 = _rp.mutation_pool()
_multi = next(r for r, c in _pool5 if len(_offer_classes(r)) > 1)
_two = _offer_classes(_multi)[:2]
_rp.mutations = [dict(_multi, Class=_two[0])]
_after = {(r["ID"], c) for r, c in _rp.mutation_pool()}
check("a held pair is not offered again, the same mutation for another class is",
      (_multi["ID"], _two[0]) not in _after and (_multi["ID"], _two[1]) in _after)
_shelf = _rp.draw_mutations(next(iter(_rp.rooms.rooms.values())))
check("a shelf shows single-class offers, no pair twice",
      all("," not in m["Class"] and m["Class"] != "Random" for m in _shelf)
      and len({(m["ID"], m["Class"]) for m in _shelf}) == len(_shelf), f"{len(_shelf)}")
# the history: two pairs, drawn in turn far more than by chance
_ra = _RS.new(_STRICT, seed=9)
_duo = [(_multi, _two[0]), (_multi, _two[1])]
_seq = [_ra.draw_mutation(_duo)["Class"] for _ in range(200)]
_gap, _widest = 0, 0
for _c in _seq:
    _gap += 1 if _c == _two[0] else -1
    _widest = max(_widest, abs(_gap))
check("the pair draw weighs history: two pairs never drift far apart "
      "(a fair coin's widest gap over 200 draws is about 17)",
      _widest <= 6, f"widest gap {_widest}")

check("mutations are offered per level", len(offered_at_level(_STRICT, 1)) > 0
      and len(offered_at_level(_STRICT, 12)) > len(offered_at_level(_STRICT, 1)),
      f"L1 {len(offered_at_level(_STRICT, 1))}, L12 {len(offered_at_level(_STRICT, 12))}")

# a permanent StatBonus changes the spec; a timed one does not
_dmg = next(m for m in _STRICT["SimpleMutations"]
            if m["Name"] == "StatBonus" and m.get("Class") == "All"
            and mutation_params(m).get("stat") == "Damage")
_specs = build_player_squad(_STRICT, [("broadsword", 1)] * 3)
_after = apply_to_specs(_specs, [_dmg], random.Random(0))
check("a permanent StatBonus changes the stat", _after[0].damage > _specs[0].damage,
      f"{_specs[0].damage} -> {_after[0].damage}")

_timed = [m for m in _STRICT["SimpleMutations"]
          if m["Name"] in ("StatBonus", "OraStatBonus") and is_timed(mutation_params(m))]
_after2 = apply_to_specs(_specs, _timed, random.Random(0))
check("a timed StatBonus does not change the spec",
      all(a.damage == b.damage and a.attack_speed == b.attack_speed
          for a, b in zip(_specs, _after2)),
      f"{len(_timed)} timed definitions")

# The two that follow the run. HoboFury (239): Damage +30 while
# `goldAmount >= floor(gold)`; HungerFury (227): AttackSpeed +40% at hunger
# level 1 and +60% above, nothing when fed.
_hobo = next(m for m in _STRICT["SimpleMutations"] if m["ID"] == 239)
_hf = next(m for m in _STRICT["SimpleMutations"] if m["ID"] == 227)
_d0 = _specs[0].damage
_hob = [apply_to_specs(_specs, [_hobo], random.Random(0), gold=g)[0].damage
        for g in (10.99, 11.0)]
check("HoboFury adds 30 Damage at 10.99 gold and nothing at 11",
      _hob == [_d0 + 30.0, _d0], f"{_d0} -> {_hob}")
_as0 = _specs[0].attack_speed
_hfs = [apply_to_specs(_specs, [_hf], random.Random(0), hunger=h)[0].attack_speed
        for h in (0, 1, 2)]
check("HungerFury is nothing fed, +40% attack speed at hunger 1 and +60% beyond",
      abs(_hfs[0] - _as0) < 1e-9 and abs(_hfs[1] - _as0 * 1.4) < 1e-9
      and abs(_hfs[2] - _as0 * 1.6) < 1e-9, f"{_as0} -> {_hfs}")
from sim.run import RunState as _RS
_rs = _RS.new(_STRICT, seed=5)
_rs.squad = [_rs.squad[0]]
_rs.mutations = [_hobo]
_rs.gold = 3.0
_poor = _rs.specs_cached()[0].damage
_rs.gold = 50.0
_rich = _rs.specs_cached()[0].damage
check("a run's own purse switches HoboFury, cache and all", _poor == _rich + 30.0,
      f"{_poor} at 3 gold, {_rich} at 50")

# Intelligence (289: +50%, every class) composes the unit's experience: a
# gain of g lands as 1.5 g, bought or earned.
_ri = _RS.new(_STRICT, seed=6)
_ri.squad = [_ri.squad[0]]
_ri.squad[0].experience, _ri.squad[0].level = 0.0, 1
_ri.gain_experience(4.0)
_plain_exp = _ri.squad[0].experience
_ri.squad[0].experience, _ri.squad[0].level = 0.0, 1
_ri.mutations = [next(m for m in _STRICT["SimpleMutations"] if m["ID"] == 289)]
_ri.gain_experience(4.0)
check("Intelligence turns 4 experience into 6", _plain_exp == 4.0
      and abs(_ri.squad[0].experience - 6.0) < 1e-9, f"{_ri.squad[0].experience}")

# UnderFeed: 269 eats 20% less and slows 30% in a fight; 286 eats 10% more.
# The compositor on `M_Food.needed` rounds to even, keeps at least 1, and
# steps once when rounding would leave a number above 1 unchanged.
from sim.mutations import under_feed as _uf
check("UnderFeed's food: 20% less is 1,1,2,3,4,8 for 1,2,3,4,5,10 humans",
      [_uf(n, {"value": 20}) for n in (1, 2, 3, 4, 5, 10)] == [1, 1, 2, 3, 4, 8])
check("and 10% more is 1,3,5,6,11 for 1,2,4,5,10 (5.5 rounds to 6, to even)",
      [_uf(n, {"value": -10}) for n in (1, 2, 4, 5, 10)] == [1, 3, 5, 6, 11])
_ru = _RS.new(_STRICT, seed=7)
_ru.squad = _ru.squad[:1] * 5
_ru.mutations = [next(m for m in _STRICT["SimpleMutations"] if m["ID"] == 269)]
_slow = apply_to_specs(_specs, _ru.mutations, random.Random(0))
check("the run feeds 4 for 5 humans, and the squad fights 30% slower",
      _ru.feed_cost == 4.0 and abs(_slow[0].speed - _specs[0].speed * 0.7) < 1e-9,
      f"{_ru.feed_cost}, speed {_specs[0].speed} -> {_slow[0].speed}")

# and it becomes a castable action instead
_rngM = random.Random(2)
_monks = build_player_squad(_STRICT, [("gloves", 1)] * 3)      # Monk class
_tm = deploy(GRID, LAYOUT, _monks, 0, "p", _rngM)
apply_class_skills(_STRICT, _tm)
_before_actions = len(_tm[0].actions)
apply_to_agents(_tm, _timed, random.Random(2))
check("a timed StatBonus becomes an action",
      len(_tm[0].actions) > _before_actions,
      f"{_before_actions} -> {len(_tm[0].actions)} actions")


print("\n== agent-level mutation passives ==")
from sim.data import items_by_name as _ibn

_MBY = {m["ID"]: m for m in _STRICT["SimpleMutations"]}
_ITEM_CLASS = {n: r.get("Class") for n, r in _ibn(_STRICT).items()}


def _item_for(cls):
    return next(n for n, c in _ITEM_CLASS.items() if c == cls)


def _mut_fight(mut_ids, item="broadsword", n=4, seed=1, enemy="Mancrack", foes=6,
               loadout=None):
    """A squad carrying some mutations, against a pack, ready to step."""
    specs = build_player_squad(_STRICT, loadout or [(item, 1)] * n)
    muts = [_MBY[i] for i in mut_ids]
    if muts:
        specs = apply_to_specs(specs, muts, random.Random(seed))
    pack = next(p for p in _STRICT["EnemyPacks"] if p["Class"] == enemy)
    enemies = build_enemy_pack(_STRICT, pack)[:foes]
    rng = random.Random(seed)
    t0 = deploy(GRID, LAYOUT, specs, 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, enemies, 1, "e1", rng)
    apply_class_skills(_STRICT, t0)
    if muts:
        apply_to_agents(t0, muts, random.Random(seed))
        before_fight_summons(_STRICT, GRID, LAYOUT, t0, t1, muts, random.Random(seed))
    return t0, t1, Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


def _readied(battle):
    """The same fight with every skill ready. An enemy's start it with their whole
    cooldown to come, and most checks are about the skill, not about that wait."""
    for a in battle.agents:
        for skill in [*a.actions, *a.treeless]:
            skill.cooldown_left = 0.0
    return battle


def _no_dodge(*units):
    """Their own Dodge never comes off its cooldown."""
    for a in units:
        for skill in a.actions:
            if skill.name == "Dodge":
                skill.cooldown_left = 1e9


def _give_dodge(unit, cooldown):
    """The unit does nothing but dodge."""
    from sim.actions import UNIT_SKILL, dodge_action
    from sim.battle import build_unit_tree
    unit.actions = [dodge_action({"Cooldown": cooldown}, priority=UNIT_SKILL)]
    unit.tree = build_unit_tree(unit.actions)


def _until(battle, pred, ticks=4000):
    """Step until `pred` holds, and say whether it ever did."""
    for _ in range(ticks):
        battle.step()
        if pred():
            return True
    return False


def _status_ticks(mut_ids, status, item="broadsword", seed=0, ticks=2500):
    t0, t1, b = _mut_fight(mut_ids, item=item, seed=seed)
    seen = 0
    for _ in range(ticks):
        if not any(a.alive for a in t0) or not any(a.alive for a in t1):
            break
        b.step()
        seen += sum(1 for a in b.agents if a.has(status))
    return seen


# Every hook the game hangs a C_PassiveSkillMutation off has to actually fire,
# or the mutation shop is scenery again.

# On-attack: C_PassiveSkill.OnDamageCreated
# Both roll: PassiveStun 15% for 1.5 s, FearsomeAttack 10% for 3 s. One fight
# can easily see neither, so this is summed over seeds.
_stun = sum(_status_ticks([224], "stun", seed=s) for s in range(8))
_panic = sum(_status_ticks([14], "panic", seed=s) for s in range(8))
_none = sum(_status_ticks([], "stun", seed=s) + _status_ticks([], "panic", seed=s)
            for s in range(8))
check("on-attack passives apply their status", _stun > 0 and _panic > 0 and _none == 0,
      f"stun {_stun}, panic {_panic}, baseline {_none}")

# Fear runs in the loop (`Battle.flee`) and not in a leaf, because NC-Fear is a
# tree of its own outside NC-BaseUnit. That it does anything at all is pinned here,
# and what it does under "fear and Panic" below.
_t0, _t1, _b = _mut_fight([])
for _ in range(400):
    _b.step()
    for _a in _t1:
        _a.apply_status("panic", 99.0)
check("a panicked unit stops fighting", _b.damage_done[1] == 0.0,
      f"team1 dealt {_b.damage_done[1]:.0f}")

# BuffAttack's two-stat debuff lands on the victim (castTarget: Target)
_t0, _t1, _b = _mut_fight([226])
check("BuffAttack debuffs the target it hits",
      _until(_b, lambda: any(a.buffs for a in _t1)),
      f"{[s for a in _t1 if a.buffs for s in a.buffs[0].stats]}")

# and on the attacker when the row says castTarget: Source
_t0, _t1, _b = _mut_fight([318])
check("BuffAttack buffs the attacker when castTarget is Source",
      _until(_b, lambda: any(a.buffs for a in _t0)))

# On-damaged: C_DamageReactionSkill, which reacts onto the attacker
_craggy = _status_ticks([317], "stun")
check("Craggy stuns whoever hit it", _craggy > 0, f"{_craggy} stunned ticks")

_t0, _t1, _b = _mut_fight([240], item=_item_for("Shooter"))
check("Untouchable slows whoever hit it",
      _until(_b, lambda: any(a.buffs for a in _t1)))

# On-cast: C_OnSkillCastedSkill
_t0, _t1, _b = _mut_fight([351], item=_item_for("Mage"))
check("BuffOnCasted buffs the caster on every cast",
      _until(_b, lambda: any(a.buffs for a in _t0)))

# On-death: C_BaseOnDeathSkill. Three against six, so that somebody falls.
_t0, _t1, _b = _mut_fight([303], n=3, seed=2)  # StickyBlood: enemies in radius
check("StickyBlood slows enemies around the corpse",
      _until(_b, lambda: any(a.buffs for a in _t1)) and not all(a.alive for a in _t0))
_t0, _t1, _b = _mut_fight([353], n=3, seed=2)  # BuffOnDeath: the whole team
check("BuffOnDeath buffs the surviving team",
      _until(_b, lambda: any(a.buffs and a.alive for a in _t0)) and not all(a.alive for a in _t0))

# Health follows its maximum. `CS_Units.AddStat`, `RemoveStat` and
# `RecalculateStatMult` keep health / totalMaxHealth across the change, so a
# Health bonus keeps the unit's share when it lands, when it ends and when the
# fight takes it off (`Agent.follow_max`, `Battle.end_buffs`).
_t0h, _t1h, _bh = _mut_fight([], n=2, foes=1)
_ha, _hb = _t0h
_ha.hp = _ha.max_hp / 2
_bh.add_stat_buff(_ha, 5.0, [("health", 200.0, True)])
check("a unit at half health given +200% health is at half of three times its maximum",
      abs(_ha.max_hp - 3 * _ha.spec.health) < 1e-9
      and abs(_ha.hp - 1.5 * _ha.spec.health) < 1e-9,
      f"{_ha.hp:.1f} of {_ha.max_hp:.1f}, health {_ha.spec.health:.0f}")
_hb.hp = _hb.max_hp
_bh.add_stat_buff(_hb, 0.1, [("health", 200.0, False)])
_full_in = _hb.hp
_hb_ends = _until(_bh, lambda: not _hb.buffs, ticks=50)
check("a unit at full health whose +200 health ends is at full of the lower maximum, never above",
      _full_in == _hb.spec.health + 200.0 and _hb_ends
      and abs(_hb.hp - _hb.spec.health) < 1e-9 and _hb.max_hp == _hb.spec.health,
      f"{_full_in:.0f} -> {_hb.hp:.1f} of {_hb.max_hp:.0f}")
_hb.hp = _hb.max_hp / 2
_bh.add_stat_buff(_hb, 0.1, [("health", 200.0, False)])
_half_in = _hb.hp
_until(_bh, lambda: not _hb.buffs, ticks=50)
check("one at half health gains half the +200 and gives the same half back when it ends",
      abs(_half_in - (_hb.spec.health + 200.0) / 2) < 1e-9
      and abs(_hb.hp - _hb.spec.health / 2) < 1e-9,
      f"{_hb.spec.health / 2:.0f} -> {_half_in:.1f} -> {_hb.hp:.1f}")
_t0e, _t1e, _be = _mut_fight([], n=4, foes=2, seed=3)
for _a in _t0e:
    _be.add_stat_buff(_a, 600.0, [("health", 200.0, True)])
_until(_be, lambda: not any(o.alive for o in _t1e))
_alive_e = [_a for _a in _t0e if _a.alive]
_end_share = [_a.hp / _a.max_hp for _a in _alive_e]
_re = _be.run()
check("a fight won with +200% health still running hands back each unit's share of its own maximum",
      _re.winner == 0 and _alive_e and min(_end_share) < 1.0
      and all(not _a.buffs for _a in _t0e)
      and all(_a.max_hp == _a.spec.health and abs(_a.hp / _a.max_hp - _s) < 1e-9
              for _a, _s in zip(_alive_e, _end_share)),
      f"shares {[round(_s, 3) for _s in _end_share]}")

# ResurrectionChance brings a unit back rather than letting it die
_res = 0
for _s in range(6):
    _t0, _t1, _b = _mut_fight([245], seed=_s)
    _b.run()
    _res += sum(1 for a in _t0 if a.resurrected and a.alive)
check("ResurrectionChance revives some of the fallen", _res > 0, f"{_res} revived")

# Compensation is recomputed every tick from how hurt the squad is
_t0, _t1, _b = _mut_fight([374], item=_item_for("Monk"))
check("Compensation scales a stat with the allies below its threshold",
      _until(_b, lambda: any(a.standing_buff is not None for a in _t0)))

# ModifyDamage reaches only the damage type it names
_dm = [_mut_fight([355], item=_item_for("Mage"), seed=s)[2].run().total_damage[0]
       for s in range(6)]
_d0 = [_mut_fight([], item=_item_for("Mage"), seed=s)[2].run().total_damage[0]
       for s in range(6)]
check("ModifyDamage raises the damage type it names",
      sum(_dm) > sum(_d0), f"{sum(_d0)/6:.0f} -> {sum(_dm)/6:.0f}")

# ClassDiversity: one unit, bonus x count(otherClass)
_ubc = units_by_class(_STRICT)
_mixed = (build_player_squad(_STRICT, [("broadsword", 1)] * 2)
          + [build_unit(_ubc, "Novice", 1, name="Novice") for _ in range(3)])
_cd = apply_to_specs(_mixed, [_MBY[365]], random.Random(0))   # Warrior <- Novice, +300
_moved = [a.damage - b.damage for a, b in zip(_cd, _mixed)]
check("ClassDiversity pays bonus x count(otherClass), to one unit",
      max(_moved) == 900.0 and sum(1 for d in _moved if d) == 1,
      f"{_moved}")
check("ClassDiversity pays nothing without the other class",
      not any(a.damage != b.damage for a, b in
              zip(apply_to_specs(_mixed[:2], [_MBY[365]], random.Random(0)), _mixed[:2])))

# CSLinkStatBonus rides on the Monk's class-skill cast
_mix = build_player_squad(_STRICT, [(_item_for("Monk"), 1)] * 3
                          + [(_item_for("Shooter"), 1)] * 2)
_pack = next(p for p in _STRICT["EnemyPacks"] if p["Class"] == "Mancrack")
_rngC = random.Random(0)
_t0 = deploy(GRID, LAYOUT, _mix, 0, "p", _rngC)
_t1 = deploy(GRID, LAYOUT, build_enemy_pack(_STRICT, _pack)[:6], 1, "e1", _rngC)
apply_class_skills(_STRICT, _t0)
apply_to_agents(_t0, [_MBY[379]], random.Random(0))     # Monk -> Shooter, +30% Damage
_b = Battle(GRID, _t0 + _t1, seed=0, tables=_STRICT)
check("CSLinkStatBonus buffs targetClass on the class-skill cast",
      _until(_b, lambda: any(a.spec.cls == "Shooter" and a.buffs for a in _t0)))

# Splash must not trigger any of it: DamageType.Secondary is gated out
from sim.battle import DT_PHYSICAL, DT_SECONDARY, Projectile
from sim.mutations import _gate as _pgate
check("Secondary damage triggers no passive",
      not _pgate(_b, {"chance": 100}, DT_PHYSICAL | DT_SECONDARY)
      and _pgate(_b, {"chance": 100}, DT_PHYSICAL))
check("a damageType gate is a subset test",
      _pgate(_b, {"damageType": "Physical"}, DT_PHYSICAL)
      and not _pgate(_b, {"damageType": "Magical"}, DT_PHYSICAL))

# The hooks are ported, so a fight carrying them stays in the fast envelope --
# and the Rust core has to agree with the oracle about what they did. At 1v1
# neither engine's float width has had time to separate them, so the damage
# error is the proof that every roll landed on the same swing.
from sim.fast import UnsupportedFight as _Unsupported
from sim.fast import available as _core_available
from sim.fast import fast_battle as _fast_battle
from sim.fast import choice_probe as _choice_probe
from sim.fast import pack_all as _pack_all
from sim.fast import pack_passives as _pack_passives
from sim.fast import supported as _fast_supported

_t0, _t1, _b = _mut_fight([226])
check("a fight carrying an agent-level passive stays in the fast envelope",
      _fast_supported(_t0 + _t1, _STRICT)[0],
      _fast_supported(_t0 + _t1, _STRICT)[1])
check("every wired passive has a core kind", len(_pack_passives(_t0)) == len(_t0),
      f"{len(_pack_passives(_t0))} rows for {len(_t0)} agents")


def _core_vs_oracle(mut_ids, item="broadsword", n=1, foes=1, seeds=10):
    """Run the same fight in both engines. Returns (winners agreeing, damage error)."""
    agree, err, runs = 0, [], 0
    for seed in range(seeds):
        # two independent builds of the same fight: `_mut_fight` returns a
        # Battle whose __init__ has already attached the per-unit skills, so
        # re-wrapping its agents would attach them twice.
        oracle = _mut_fight(mut_ids, item=item, n=n, seed=seed, foes=foes)[2]
        core = _mut_fight(mut_ids, item=item, n=n, seed=seed, foes=foes)[2]
        res = oracle.run()
        try:
            fr = _fast_battle(GRID, core.agents, seed=seed, tables=_STRICT)
        except _Unsupported as exc:
            return -1, str(exc)
        runs += 1
        agree += int(res.winner == fr["winner"])
        if res.total_damage[0]:
            err.append(abs(fr["damage"][0] - res.total_damage[0]) / res.total_damage[0])
    return agree == runs, (sum(err) / len(err) * 100.0 if err else 0.0)


if _core_available():
    _EXACT = [("BuffAttack", [226]), ("PassiveStun", [224]),
              ("FearsomeAttack", [14]), ("Craggy", [317]), ("ManaBreak", [19]),
              ("StickyBlood", [303]), ("BuffOnDeath", [353]),
              ("ResurrectionChance", [245]), ("ClassDiversity", [365]),
              ("Vampirism", [23]), ("Evasion", [29]),
              ("ExplodeProjectile", [200])]
    for _name, _ids in _EXACT:
        _ok, _err = _core_vs_oracle(_ids)
        check(f"the core reproduces {_name} exactly at 1v1",
              _ok is True and _err < 0.01, f"damage error {_err:.2f}%")
    # These three need a caster, so they run on a Mage or a Monk instead.
    for _name, _ids, _item in (("BuffOnCasted", [351], _item_for("Mage")),
                               ("MultiCast", [301], _item_for("Mage")),
                               ("ModifyDamage", [355], _item_for("Mage")),
                               ("CSLinkStatBonus", [379], _item_for("Monk")),
                               ("Compensation", [374], _item_for("Monk"))):
        _ok, _err = _core_vs_oracle(_ids, item=_item)
        check(f"the core reproduces {_name} exactly at 1v1",
              _ok is True and _err < 0.01, f"damage error {_err:.2f}%")
else:
    print("      (rust core not built; skipping the differential checks)")


def _hp_vs_core(mut_ids, loadout, foes, seeds=8):
    """The same fight in both engines, health and all. Returns how many Health
    buffs landed in the oracle, whether winners and ticks agree on every seed,
    and the largest gap in the health each unit ends on."""
    landed, same, gap = 0, True, 0.0
    for seed in range(seeds):
        oracle = _mut_fight(mut_ids, seed=seed, foes=foes, loadout=loadout)[2]
        core = _mut_fight(mut_ids, seed=seed, foes=foes, loadout=loadout)[2]
        _add = oracle.add_stat_buff

        def _counted(ag, duration, stats, *args, _add=_add, **kw):
            nonlocal landed
            stats, before = tuple(stats), len(ag.buffs)
            _add(ag, duration, stats, *args, **kw)
            landed += int(len(ag.buffs) > before and any(s[0] == "health" for s in stats))
        oracle.add_stat_buff = _counted
        res = oracle.run()
        fr = _fast_battle(GRID, core.agents, seed=seed, tables=_STRICT)
        same &= res.winner == fr["winner"] and res.ticks == fr["ticks"]
        gap = max([gap] + [abs(a.hp - float(h)) for a, h in zip(oracle.agents, fr["hp"])])
    return landed, same, gap


if _core_available():
    # A Health buff that lands keeps the share in both engines, ends the same
    # way, and comes off at the end of the fight before the core hands health
    # back. BuffOnDeath (353) gives the survivors +200 for 200 s when one of
    # two broadswords falls to four Mancracks; CSLinkStatBonus (326) gives a
    # Cultist in three Monks' spirit link +200% for the link's 5 s.
    for _name, _ids, _lo, _foes in (
            ("BuffOnDeath (353)", [353], [("broadsword", 1)] * 2, 4),
            ("CSLinkStatBonus (326)", [326],
             [(_item_for("Monk"), 1)] * 3 + [(_item_for("Cultist"), 1)], 3)):
        _landed, _same, _gap = _hp_vs_core(_ids, _lo, _foes)
        check(f"the core follows the maximum as the oracle does under {_name}, health and all",
              _landed > 0 and _same and _gap < 1e-3,
              f"{_landed} Health buffs landed, health gap {_gap:.1e}")

# The active mutations (`C_ActiveSkillMutation`) give their units the skill as an
# action with the row's own numbers. They counted as implemented while nothing
# applied them, until `tools/audit_mutations.py` showed none of their parameters
# was ever read (2026-11-06). Juggernaut (304) has a section of its own.
_ACTIVE_ROWS = [("Stun", 208, "Warrior"), ("ManaBurn", 220, "Warrior"), ("Venom", 257, "Warrior"),
                ("StatBonusCast", 323, "Warrior"), ("ShiftingEffect", 307, "Mage")]
for _name, _id, _cls in _ACTIVE_ROWS:
    _t0a, _t1a, _ba = _mut_fight([_id], item=_item_for(_cls), n=1, foes=1, seed=0)
    _cast = _ba.run().casts.get(_name, 0)
    check(f"the {_name} mutation ({_id}) gives a {_cls} the skill, and it is cast",
          any(act.name == _name for act in _t0a[0].actions) and _cast > 0, f"{_cast} casts")
    if _core_available():
        _ok, _err = _core_vs_oracle([_id], item=_item_for(_cls))
        check(f"the core reproduces the {_name} mutation exactly at 1v1",
              _ok is True and _err < 0.01, f"damage error {_err:.2f}%")
# CooldownReduction (214: 10%, skillType Skill): `C_CooldownReductionSkill`
# decorates the actions whose SkillType is in `skillType`, and `Skill` is
# ClassSkill | ActiveSkill | PassiveSkill, so the default attack keeps its period.
_t0r = _mut_fight([214], item=_item_for("Medic"), n=1, foes=1)[0]
_t0p = _mut_fight([], item=_item_for("Medic"), n=1, foes=1)[0]
_cd = {act.name: act.cooldown for act in _t0r[0].actions}
_cd0 = {act.name: act.cooldown for act in _t0p[0].actions}
check("CooldownReduction (214) cuts the Heal's cooldown by 10% and leaves the default attack's",
      abs(_cd["Heal"] - 0.9 * _cd0["Heal"]) < 1e-9 and _cd["attack"] == _cd0["attack"],
      f"{_cd0} -> {_cd}")
# A mutation's `kind` filters its units (`C_Mutation.IsApplicable`:
# `(mutation.kind & unit.kind) == mutation.kind`). 294 is +10% damage for Melee
# units only; 298 is +20% speed for every TeamMember.
_sq = build_player_squad(_STRICT, [("broadsword", 1), (_item_for("Shooter"), 1)])
_k294 = apply_to_specs(_sq, [_MBY[294]], random.Random(0))
_k298 = apply_to_specs(_sq, [_MBY[298]], random.Random(0))
check("the Melee-only damage bonus (294) skips a ranged unit; the TeamMember speed bonus "
      "(298) reaches both",
      abs(_k294[0].damage - 1.1 * _sq[0].damage) < 1e-9 and _k294[1].damage == _sq[1].damage
      and all(abs(k.speed - 1.2 * s.speed) < 1e-9 for k, s in zip(_k298, _sq)),
      f"{[s.damage for s in _sq]} -> {[s.damage for s in _k294]}")
# TankWithBlock's Block (`C_BlockStatus.OnDamage`, DeathKnight: 15 charges,
# Physical): a hit whose every type bit is in the mask is voided and uses a
# charge; magic and splash (Physical | Secondary) land.
_tb, _vb, _bb = _mut_fight([], n=1, foes=1)
_v = _vb[0]
_v.block_left, _v.block_mask, _h0 = 2, 1, _v.hp
_bb.hit(0, _v, 50.0, attacker=_tb[0])                          # physical: blocked
_h1, _l1 = _v.hp, _v.block_left
_bb.hit(0, _v, 50.0, magical=True, attacker=_tb[0])           # magic: lands
_h2 = _v.hp
_bb.hit(0, _v, 50.0, attacker=_tb[0], dtype=DT_PHYSICAL | DT_SECONDARY)   # splash: lands
_h3 = _v.hp
_bb.hit(0, _v, 50.0, attacker=_tb[0])                          # last charge
_h4, _l4 = _v.hp, _v.block_left
_bb.hit(0, _v, 50.0, attacker=_tb[0])                          # none left: lands
check("Block voids pure physical hits, one charge each, and lets magic and splash through",
      _h1 == _h0 and _l1 == 1 and _h2 < _h1 and _h3 < _h2 and _h4 == _h3 and _l4 == 0
      and _v.hp < _h4, f"{_h0} {_h1} {_h2} {_h3} {_h4} {_v.hp}")
from sim.data import units_by_class as _ubc
from sim.fast import action_rows as _action_rows
_dk = Battle(GRID, deploy(GRID, LAYOUT, [build_unit(_ubc(_STRICT), "DeathKnight", 1)], 1, "e1",
                          random.Random(0)), seed=0, tables=_STRICT).agents[0]
_row = next(r for r in _action_rows(_dk, 0, None) if r[17] > 0)
check("the core gets DeathKnight's 15 Block charges and the Physical mask", _row[17] == 15
      and _row[18] == 1, f"count {_row[17]}, mask {_row[18]}")
# AoeBurn (AoeRanger: Damage 16, Radius 40, ManaCost 5, Duration 3, Ticks 6) is a
# passive in the game (`C_AoeBurnSkill.OnDamageCreated` -> `BurnAround`): each of
# the unit's own Physical hits sets every enemy within Radius of the target on
# fire for ManaCost a burst, while the mana lasts; splash carries nothing. The
# burn deals its Damage (Magical) in Ticks parts over Duration, and a target
# already burning from the same unit keeps that one burn, prolonged.
def _pen(*classes, foes=1):
    """One of each enemy class against `foes` broadswords, every unit stunned so
    that only what a check does happens."""
    b = Battle(GRID, deploy(GRID, LAYOUT, [build_unit(_ubc(_STRICT), c, 1) for c in classes],
                            1, "e1", random.Random(0)) + _mut_fight([], n=foes, foes=1)[0],
               seed=0, tables=_STRICT, assumptions=A)
    for ag in _readied(b).agents:
        ag.apply_status("stun", 1e6)
    return b, b.agents[:len(classes)], b.agents[len(classes):]


_ar, (_ag,), (_p1, _p2) = _pen("AoeRanger", foes=2)
_p2.x, _p2.y = _p1.x + 10.0, _p1.y
_ag.mana, _h1, _h2 = 7.0, _p1.hp, _p2.hp
_ar.hit(1, _p1, 1.0, attacker=_ag)                 # physical, mana 7: a burst
_m1, _d1, _b2 = _ag.mana, (len(_p1.dots), len(_p2.dots)), _p2.hp
_ar.hit(1, _p1, 1.0, attacker=_ag)                 # mana 2 now: no burst
_m2 = _ag.mana
_ag.mana = 7.0
_ar.hit(1, _p1, 1.0, attacker=_ag, dtype=DT_PHYSICAL | DT_SECONDARY)   # splash: none
_m3, _curve = _ag.mana, []
for _ in range(200):
    _ar.step()
    _curve.append(_p2.hp)
_part = 16.0 / 6.0 * (1.0 - _p2.resistance)
check("AoeBurn: a hit with the mana sets both foes near the target on fire, costs 5, and "
      "none follows without mana or from splash",
      not any(a.name == "AoeBurn" for a in _ag.actions) and _m1 == 2.0 and _d1 == (1, 1)
      and _b2 == _h2 and _m2 == 2.0 and _m3 == 7.0, f"mana {_m1} {_m2} {_m3}, burns {_d1}")
check("the burn is 6 parts over 3 s, the first after half a second, 16 Magical in all",
      _curve[23] == _h2 and abs(_h2 - _curve[25] - _part) < 1e-6
      and abs(_h2 - _curve[-1] - 6 * _part) < 1e-6 and _curve[151] == _curve[-1]
      and _curve[148] > _curve[-1] and not _p2.dots,
      f"{_h2 - _curve[25]:.3f} {_h2 - _curve[-1]:.3f} of {_part:.3f}, {6 * _part:.3f}")
_ag.mana, _h2 = 100.0, _p2.hp
for _ in range(100):                               # a burst every tick for 2 s
    _ar.hit(1, _p1, 0.0, attacker=_ag)
    _ag.mana = 100.0
    _ar.step()
_stacked = len(_p2.dots)
for _ in range(200):
    _ar.step()
check("repeated bursts prolong the one burn instead of adding to it: 5 s of 6 parts in 3 s",
      _stacked == 1 and abs(_h2 - _p2.hp - 10 * _part) < _part + 1e-6,
      f"{_stacked} burn(s), {(_h2 - _p2.hp) / _part:.2f} parts")
# PassiveBurn (Firestarter: Damage 50, Duration 3, Ticks 6) is the same status
# on the unit it hits, without mana, and the burn counts as the unit's damage.
_fb, (_fs,), (_p1, _p2) = _pen("Firestarter", foes=2)
_p2.x, _p2.y = _p1.x + 10.0, _p1.y
_h1, _h2 = _p1.hp, _p2.hp
_fb.hit(1, _p1, 0.0, attacker=_fs, dtype=DT_PHYSICAL | DT_SECONDARY)
_splash = len(_p1.dots)
_fb.hit(1, _p1, 0.0, attacker=_fs)
for _ in range(200):
    _fb.step()
check("PassiveBurn: a Firestarter's hit burns its target alone for 50 Magical over 3 s",
      _splash == 0 and abs(_h1 - _p1.hp - 50.0 * (1.0 - _p1.resistance)) < 1e-6
      and _p2.hp == _h2, f"{_splash} {_h1 - _p1.hp:.2f} {_h2 - _p2.hp:.2f}")
# AntiHeal (AntiHealer, row 9: no range, Duration 6): every heal its enemies get
# is Magical damage instead, all of it; regeneration is not a heal.
_hb, (_ah,), (_p1, _p2) = _pen("AntiHealer", foes=2)
_act = next(a for a in _ah.actions if a.name == "AntiHeal")
_act.aim = _p1
_act.effect(_act, _ah, _hb)
_h1 = _p1.hp
_got = _hb.heal(_p1, 10.0, 0)
_h2 = _ah.hp = _ah.max_hp - 50.0
_hb.heal(_ah, 10.0, 1)
check("AntiHeal reaches every enemy, and a heal then hurts for its whole amount",
      _p1.has("anti_heal") and _p2.has("anti_heal") and not _ah.has("anti_heal") and _got == 0.0
      and abs(_h1 - _p1.hp - 10.0 * (1.0 - _p1.resistance)) < 1e-6 and _ah.hp == _h2 + 10.0,
      f"{_h1 - _p1.hp:.2f}")
# HealBot (row 45: 50 to every ally within 100 of the target, 20 mana) and its
# HealBotDrain (row 46: 30 Magical to every enemy within 40 of the target). The
# heal empties the bot, only the drain refills it, and the drain heals nobody.
_hb, (_bot, _dal), (_p1, _p2) = _pen("HealBot", "Dalek", foes=2)
_heal = next(a for a in _bot.actions if a.name == "HealBot")
_drain = next(a for a in _bot.actions if a.name == "HealBotDrain")
_dal.x, _dal.y = _bot.x + 20.0, _bot.y
_p1.x, _p1.y, _p2.x, _p2.y = _bot.x - 10.0, _bot.y, _bot.x - 30.0, _bot.y
_bot.target = _p1
_idle = _heal.ready(_heal, _bot, _hb)
_dal.hp, _bot.hp = _dal.max_hp - 400.0, _bot.max_hp - 400.0
_dal.hp += 1.0
_first = _heal.ready(_heal, _bot, _hb)
_self = _heal.aim is _bot                          # the nearest damaged ally
_bot.hp = _bot.max_hp
_heal.ready(_heal, _bot, _hb)
_other = _heal.aim is _dal
_no_drain = _drain.ready(_drain, _bot, _hb)
_heal.effect(_heal, _bot, _hb)
_twice = _dal.hp - (_dal.max_hp - 399.0)
_empty = not _heal.ready(_heal, _bot, _hb) and _drain.ready(_drain, _bot, _hb)
_h1, _h2, _before = _p1.hp, _p2.hp, _dal.hp
_drain.effect(_drain, _bot, _hb)
check("HealBot heals its nearest damaged ally twice, then is empty until it drains",
      not _idle and _first and _self and _other and not _no_drain and _twice == 100.0 and _empty
      and _heal.ready(_heal, _bot, _hb), f"healed {_twice}")
check("HealBotDrain hits every enemy near the target for 30 Magical and heals nobody",
      abs(_h1 - _p1.hp - 30.0 * (1.0 - _p1.resistance)) < 1e-6
      and abs(_h2 - _p2.hp - 30.0 * (1.0 - _p2.resistance)) < 1e-6 and _dal.hp == _before,
      f"{_h1 - _p1.hp:.2f} {_h2 - _p2.hp:.2f}")
# A skill is paid for when its first animation ends: a stun before that costs
# neither mana nor cooldown.
_hb, (_bot, _dal), _ = _pen("HealBot", "Dalek")
_heal = next(a for a in _bot.actions if a.name == "HealBot")
_dal.hp = _dal.max_hp / 2
_bot.statuses.clear()
_m0 = _bot.mana = _bot.spec.mana
_hb.step()
_cast, _held = _heal.swinging, _m0 - _bot.free_mana
_bot.apply_status("stun", 0.1)
_hb.step()
_kept = not _heal.swinging and _bot.mana == _bot.free_mana == _m0 and _heal.cooldown_left == 0.0
_until(_hb, lambda: _bot.has("empty"), ticks=100)
check("a skill stopped in its first animation costs neither mana nor cooldown",
      _cast and _held == _heal.mana_cost and _kept and _bot.mana == _m0 - _heal.mana_cost
      and _heal.cooldown_left > 0.0, f"{_cast} {_held} {_kept} {_m0} {_bot.mana}")
# ClusterBombing (CannedDude, row 74): 15 bombs of 10 Magical, one each 0.2 s,
# radius 15, within 50 of where a random enemy farther than 60 stood.
_cb, (_can,), (_p1, _p2) = _pen("CannedDude", foes=2)
_clu = next(a for a in _can.actions if a.name == "ClusterBombing")
_w, _hh = ROOM_SIZE
_can.x, _can.y, _p1.x, _p1.y = _w - 10.0, _hh / 2, _w - 30.0, _hh / 2
_p2.x, _p2.y = _w - 40.0, _hh / 2
_near = _clu.ready(_clu, _can, _cb)
_p2.x = 5.0
_far = _clu.ready(_clu, _can, _cb)
_clu.on_start(_clu, _can, _cb)
_clu.effect(_clu, _can, _cb)
_bar = _cb.barrages[0]
_shift, _fell, _bomb = (_bar.x, _bar.spread), [_bar.done], _cb.bombs[0]
_p1.x, _p1.y, _p2.x = _bomb.x, _bomb.y, 5.0
_hurt = [_p1.hp, _p2.hp]
for _ in range(160):
    _cb.step()
    _fell.append(_bar.done)
    if _cb.tick_count == 31:                            # and out of the way just in time
        _hurt += [_p1.hp, _p2.hp]
        _p1.x, _p2.x, _p2.y = 5.0, _bomb.x, _bomb.y
    if _cb.tick_count == 32:
        _hurt += [_p1.hp, _p2.hp]
        _p2.x = 5.0
check("ClusterBombing needs an enemy past 60, aims at it and stays inside the room",
      not _near and _far and _clu.aim is _p2 and _shift == (50.0, 50.0),
      f"{_near} {_far} {_shift}, room {_w:.0f} by {_hh:.0f}")
check("its 15 bombs fall one every 0.2 s",
      _fell[0] == 1 and _fell[12] == 2 and _fell.index(15) == 140 and _fell[-1] == 15
      and not _cb.barrages, f"{_fell[0]} {_fell[12]} {_fell.index(15)} {_fell[-1]}")
check("each hurts 0.64 s after it falls, and those who stand there by then",
      _hurt[2:4] == _hurt[:2] and _hurt[4] == _hurt[0]
      and abs(_hurt[1] - _hurt[5] - 10.0 * (1.0 - _p2.resistance)) < 1e-6, f"{_hurt}")
_cb, (_can,), (_p1, _p2) = _pen("CannedDude", foes=2)
_clu = next(a for a in _can.actions if a.name == "ClusterBombing")
_can.x, _can.y, _p1.x, _p2.x = _w - 10.0, _hh / 2, 5.0, 25.0
_clu.ready(_clu, _can, _cb)
_clu.on_start(_clu, _can, _cb)
_clu.effect(_clu, _can, _cb)
_bar, _clip = _cb.barrages[0], _cb.in_ticks(death_time(_can.spec))
_can.hp, _fell = 0.0, [_bar.done]
for _ in range(100):
    _cb.step()
    _fell.append(_bar.done)
check("the bombs stop when the CannedDude's death clip ends and it is a corpse, 0.92 s on",
      _clip == 46 and not _cb.barrages and _fell[-1] == 5 and _fell.index(5) == 40,
      f"{_clip} ticks, {_fell[-1]} bombs")


# Dash (Samurai, row 55): a charge at the farthest enemy, if it is 16 away or
# more. It is paid at its start, pushes each enemy it meets once, and lasts as
# long as its first animation at least.
_db, (_sam,), (_p1, _p2) = _pen("Samurai", foes=2)
_dash = next(a for a in _sam.actions if a.name == "Dash")
_sam.x, _sam.y, _p1.x, _p1.y, _p2.x, _p2.y = 15.0, _hh / 2, 27.0, _hh / 2, 30.0, _hh / 2
_near = _dash.ready(_dash, _sam, _db)
_p2.x = _w - 20.0
_far = _dash.ready(_dash, _sam, _db) and _dash.aim is _p2
_sam.statuses.clear()
_sam.mana, _h1, _h2 = _dash.mana_cost, _p1.hp, _p2.hp
_xs, _pushed, _paid = [_sam.x], [0, 0], None
while _paid is None or (_dash.swinging and len(_xs) < 200):
    _was = [_p.knockback is not None for _p in (_p1, _p2)]
    _db.step()
    _xs.append(_sam.x)
    _pushed = [n + int(_p.knockback is not None and not w)
               for n, _p, w in zip(_pushed, (_p1, _p2), _was)]
    _paid = _paid or (_sam.mana, _dash.cooldown_left)
_steps = [b - a for a, b in itertools.pairwise(_xs)]
check("Dash needs an enemy 16 away and goes for the farthest", not _near and _far)
check("it is paid for at its start and deals no damage",
      _paid[0] < 1.0 and _paid[1] > 0.0 and (_p1.hp, _p2.hp) == (_h1, _h2), f"{_paid}")
check("it starts at 50 a second, gains 350 a second and stops at 200",
      abs(_steps[0] - 57.0 * 0.02) < 1e-6 and abs(_steps[1] - 64.0 * 0.02) < 1e-6
      and abs(max(_steps) - 4.0) < 1e-6,
      f"{[round(s, 3) for s in _steps[:4]]} {max(_steps):.3f}")
check("it reaches a target across the room, past the enemy in between",
      _xs[-1] > _p1.x and _pushed == [1, 1],
      f"{_xs[0]:.0f} to {_xs[-1]:.0f} in {len(_steps)} ticks, pushes {_pushed}")
_sam.mana, _sam.x, _dash.cooldown_left = _dash.mana_cost, 15.0, 0.0
_p1.x, _p2.x, _p1.knockback, _p2.knockback = _w - 40.0, _w - 20.0, None, None
_db.step()
_ran = _dash.swinging and _sam.x > 15.0
_sam.apply_status("stun", 0.5)
_db.step()
_held = _sam.x
_db.step()
check("a stun stops it, and what it cost is gone",
      _ran and not _dash.swinging and _sam.x == _held and _sam.mana < 1.0, f"{_sam.mana}")


# Swoop (SwoopBird, row 64): a flight at a random enemy, during which nothing can
# go for the bird or hurt it. It flies at twice its speed, at four times that once
# its first clip has 0.25 s left, is there 60 from its target's centre, and
# strikes for 301 Magical 0.42 s into the last clip, landing where the bodies touch.
def _bird(*xs, foes=None):
    """A SwoopBird ready to cast 40 from the left wall, and stunned broadswords at `xs`."""
    b, (bird,), foes = _pen("SwoopBird", foes=foes or len(xs))
    bird.statuses.clear()
    bird.mana, bird.x, bird.y = 200.0, 40.0, _hh / 2
    for p, x in zip(foes, xs):
        p.x, p.y = x, _hh / 2
    return b, bird, foes, next(a for a in bird.actions if a.name == "Swoop")


_sb, _bd, (_p1,), _sw = _bird(400.0)
_xs, _air, _hits, _h1 = [_bd.x], [], [], _p1.hp
_p1.hp = _h1 = 1000.0
while not _air or _bd.aloft:
    _sb.step()
    _xs.append(_bd.x)
    _air.append(_bd.aloft)
    if _p1.hp != _h1:
        _hits.append((_sb.tick_count, round(_h1 - _p1.hp, 3)))
        _h1 = _p1.hp
    if len(_xs) == 2:
        _paid = _bd.mana, _sw.cooldown_left
_steps = [round(b - a, 3) for a, b in itertools.pairwise(_xs)]
_there = next(i for i, x in enumerate(_xs) if 400.0 - x <= 60.0)
check("Swoop is paid for at its start", _paid[0] == 180.0 and _paid[1] > 4.9, f"{_paid}")
check("it flies at 200 a second and at 400 from 0.25 s before its first clip ends",
      set(_steps[:20]) == {4.0} and set(_steps[20:_there]) == {8.0}, f"{_steps[18:22]}")
check("it strikes once for 301, 0.42 s after it is 60 away",
      _hits == [(_there + 1 + 21, 301.0)], f"there on tick {_there}, hits {_hits}")
check("it lands where the bodies touch, on the tick of the strike",
      abs(400.0 - _bd.x - _bd.spec.body - _p1.spec.body) < 0.02
      and _steps[_there + 21] == 0.0 and _steps[_there + 19] > 0.0, f"{400.0 - _bd.x:.3f}")
check("it is out of reach until its last clip of 0.84 s is over",
      len(_air) == _there + 1 + 42, f"{len(_air)} ticks")

_picks = set()
for _seed in range(30):
    _sb, _bd, _ps, _sw = _bird(100.0, 200.0, 300.0)
    _sb.rng = random.Random(_seed)
    _ps[2].hp = 0.0
    _sb.step()
    _picks.add(_ps.index(_sw.aim))
check("it goes for any living enemy, the nearest or not", _picks == {0, 1}, f"{_picks}")

_sb, _bd, _ps, _sw = _bird(280.0, 360.0, 440.0)
_p1 = _ps[0]
_sb.step()
_hp = _bd.hp
_landed = _sb.hit(0, _bd, 500.0, attacker=_p1)
_sb.projectiles.append(Projectile(_bd.x - 1.0, _bd.y, _bd, 500.0, 400.0, 0, attacker=_p1))
_sb.step()
check("a blow and a shot do nothing to it in the air, and the shot is gone",
      _bd.aloft and not _landed and _bd.hp == _hp and not _sb.projectiles)
check("nobody can go for it in the air", _sb.pick_target(_p1, None) is None and not _bd.alive
      and _bd.living)
_bd.hp = _hp - 50.0
_sb.heal(_bd, 20.0)
check("a heal still reaches it", _bd.hp == _hp - 30.0, f"{_bd.hp - _hp}")
_was = _sw.aim
_was.hp = 0.0
_sb.step()
check("a new target when its own dies on the way", _bd.aloft and _sw.aim is not _was and _sw.aim.alive)
_sw.aim.x = _bd.x + 50.0
_sb.step()
_sw.aim.hp = 0.0
_sb.step()
check("none once it has got to one, and the cast is over",
      not _bd.aloft and not _sw.flying and sum(p.alive for p in _ps) == 1
      and not _until(_sb, lambda: _bd.aloft, 60))

_sb, _bd, (_p1,), _sw = _bird(95.0)
_p1.hp, _hits, _h1 = 1000.0, [], 1000.0
while not _hits or _bd.aloft:
    _sb.step()
    if _p1.hp != _h1:
        _hits.append((_sb.tick_count, round(_h1 - _p1.hp, 3)))
        _h1 = _p1.hp
check("a target too near for the first clip is struck twice, 0.84 s apart",
      len(_hits) == 2 and _hits[1][0] - _hits[0][0] in (42, 43)
      and {d for _, d in _hits} == {301.0}, f"{_hits}")

_sb, _bd, (_p1,), _sw = _bird(400.0)
for _ in range(5):
    _sb.step()
_up = _bd.aloft
_bd.apply_status("stun", 0.5)
_sb.step()
check("a stun brings it down at once", _up and not _bd.aloft and not _sw.flying)


def _unit_vs_oracle(cls, items, seeds=10):
    """A squad of `items` against one `cls`, in both engines: winners agreeing, and
    how often the skill in question was cast by the oracle."""
    agree, casts = 0, {}
    for seed in range(seeds):
        bs = []
        for _ in range(2):
            rng = random.Random(seed)
            bs.append(Battle(GRID, deploy(GRID, LAYOUT, build_player_squad(
                _STRICT, [(i, 1) for i in items]), 0, "p", rng) + deploy(
                GRID, LAYOUT, [build_unit(_ubc(_STRICT), cls, 1)], 1, "e1", rng),
                seed=seed, tables=_STRICT))
        res = bs[0].run()
        fr = _fast_battle(GRID, bs[1].agents, seed=seed, tables=_STRICT)
        agree += int(res.winner == fr["winner"])
        for k, v in bs[0].casts.items():
            casts[k] = casts.get(k, 0) + v
    return agree, casts


if _core_available():
    for _cls, _items, _skill in (
            ("HealBot", ["broadsword"], "HealBotDrain"),
            ("CannedDude", ["broadsword"], "ClusterBombing"),
            ("Samurai", ["broadsword"], "Dash"),
            ("SwoopBird", ["broadsword", "crossbow", "shield"], "Swoop"),
            ("Claw", ["broadsword", "broadsword", "crossbow", "shield"], "Toss"),
            ("SkeletonHand", ["broadsword", "broadsword", "crossbow", "shield"], "SkeletonHandToss"),
            ("AntiHealer", ["medbag", "broadsword", "broadsword", "shield"], "AntiHeal"),
            ("Firestarter", ["broadsword", "gun"], None)):
        _ok, _cs = _unit_vs_oracle(_cls, _items)
        check(f"the core picks the oracle's winner against {_cls}, 10 fights in 10",
              _ok == 10 and (_skill is None or _cs.get(_skill, 0) > 0), f"{_ok}, casts {_cs}")
# SciCast (the SciTower's skill, row 10): Buff when the draw is under 0.5, else
# Debuff; the stat is one of (Armor, Damage, AttackSpeed); the status is the
# row's <Stat>Buff, or minus its <Stat>Debuff, as a percentage, on every unit of
# the caster's side or the other, for Duration (10 s).
from sim.unit_skills import make_sci_cast as _make_sci
from sim.fast import K_SCI_CAST as _K_SCI
_sci_row = next(r for r in _STRICT["Skills"] if r.get("CSClass") == "SciCast")
_sci_p = {_sci_row[f"Param{i}Name"]: _sci_row.get(f"Param{i}Value") for i in range(1, 11)
          if _sci_row.get(f"Param{i}Name")}
_t0s2, _t1s2, _bs2 = _mut_fight([], n=2, foes=2)
_sci_eff, _seen_sci = _make_sci(_sci_p), set()
for _k in range(60):
    for _a in _bs2.agents:
        _a.buffs = []
    _sci_eff(None, _t0s2[0], _bs2)
    _mine = [s for a in _t0s2 for b in a.buffs for s in b.stats]
    _theirs = [s for a in _t1s2 for b in a.buffs for s in b.stats]
    _side = "buff" if _mine else "debuff"
    _stats = _mine or _theirs
    _seen_sci.add((_side, _stats[0][0], _stats[0][1], _stats[0][2], len(_stats),
                   bool(_mine) and bool(_theirs)))
_want = {("buff", "armor", 20.0, True, 2, False), ("buff", "damage", 10.0, True, 2, False),
         ("buff", "attack_speed", 10.0, True, 2, False), ("debuff", "armor", -20.0, True, 2, False),
         ("debuff", "damage", -10.0, True, 2, False), ("debuff", "attack_speed", -10.0, True, 2, False)}
check("SciCast buffs one side or debuffs the other, on one of three stats, as a percentage",
      _seen_sci == _want, f"{sorted(_seen_sci)}")
_tower = Battle(GRID, deploy(GRID, LAYOUT, [build_unit(_ubc(_STRICT), "SciTower", 1)], 0, "p",
                             random.Random(0)), seed=0, tables=_STRICT).agents[0]
_srow = next(r for r in _action_rows(_tower, 0, None) if r[1] == _K_SCI)
check("the core gets SciCast's kind, duration and six values",
      (_srow[11], _srow[6], _srow[9], _srow[12], _srow[13], _srow[15], _srow[14])
      == (10.0, 10.0, 10.0, 20.0, 20.0, 10.0, 10.0), f"{_srow}")


print("\n== vampirism and evasion ==")
from sim.battle import DT_CANT_BE_EVADED as _DT_NOEVADE
from sim.battle import DT_MAGICAL as _DT_MAG
from sim.battle import DT_PHYSICAL as _DT_PHY
from sim.battle import DT_SECONDARY as _DT_SEC
from sim.battle import JUMP_BACK_SPEED as _JB_SPEED
from sim.unit_skills import evasion_entry as _evasion_entry
from sim.unit_skills import vampirism_entry as _vampirism_entry

# Every shipped row names the number `value`, never `percent`. Reading it as
# `percent` is why vampirism healed exactly nothing, in the oracle and in the
# core, from the day it was "ported" until this check existed.
check("a Vampirism row reads its value, not a percent, and feeds on physical damage",
      _vampirism_entry({"value": 5}) == (5.0, True, _DT_PHY),
      f"{_vampirism_entry({'value': 5})}")
check("FixedVampirism is a flat heal",
      _vampirism_entry({"value": 15, "percentage": "false"})[:2] == (15.0, False))
check("a row that names its damage type keeps it",
      _vampirism_entry({"value": 5, "damageType": "Magical"})[2] == _DT_MAG)
check("an Evasion row carries chance, threshold and jumpBack",
      _evasion_entry({"chance": 35, "healthThreshold": 30}) == (35.0, 30.0, False)
      and _evasion_entry({"chance": 40, "jumpBack": "true"})[2] is True,
      f"{_evasion_entry({'chance': 35, 'healthThreshold': 30})}")
check("an absent healthThreshold leaves the skill always on",
      _evasion_entry({"chance": 20})[1] >= 100.0)

_t0, _t1, _b = _mut_fight([23])          # Vampirism, a 5% share of the damage
check("a Vampirism mutation reaches the agents",
      all(a.vampirisms == [(5.0, True, _DT_PHY)] for a in _t0), f"{_t0[0].vampirisms}")
_b.run()
check("vampirism heals the squad that carries it", _b.healing_done[0] > 0.0,
      f"{_b.healing_done[0]:.1f} healed")
check("vampirism never heals past the ceiling",
      all(a.hp <= a.max_hp + 1e-3 for a in _t0))
_t0n, _t1n, _bn = _mut_fight([])
_bn.run()
check("the same fight without it heals nothing", _bn.healing_done[0] == 0.0)

# ChanceIncrease (215: +15%, every class) raises every chance a unit carries,
# clamped at 100: LastSecondChance's 35% evasion (221) becomes 40.25%.
from sim.mutations import boost_agent_chances as _boost, chance_bonuses as _bonuses
_ci = [m for m in _STRICT["SimpleMutations"] if m["ID"] == 215]
_t0c, _t1c, _bc = _mut_fight([221])
_before = [e[0] for e in _t0c[0].evasions]
_boost(_t0c[0], _bonuses(_ci, _t0c[0].spec.cls))
# Revenge (316: radius 100, +80 damage): a death hands every living ally in
# the radius the bonus for the rest of the fight, and a second death adds
# nothing to an ally that has it.
from sim.mutations import run_death_passives as _rdp
_t0r, _t1r, _br = _mut_fight([], n=3, foes=2)
_dead, _near, _far = _t0r
_near.x, _near.y = _dead.x + 50.0, _dead.y
_far.x, _far.y = _dead.x + 150.0, _dead.y
_dead.on_death_passives = [("Revenge", {"radius": 100, "amount": 80})]
_dmg0 = (_near.damage, _far.damage)
_rdp(_dead, _br)
_dmg1 = (_near.damage, _far.damage)
_rdp(_dead, _br)
check("Revenge: +80 damage to an ally 50 away, none 150 away, and no second helping",
      _dmg1 == (_dmg0[0] + 80.0, _dmg0[1]) and _near.damage == _dmg1[0],
      f"{_dmg0} -> {_dmg1} -> {(_near.damage, _far.damage)}")

# Underdog (259: +10 armour per enemy beyond the squad's count) at fight start.
from sim.mutations import underdog as _underdog
_ud = [m for m in _STRICT["SimpleMutations"] if m["ID"] == 259]
_t0u, _t1u, _bu = _mut_fight([], n=4, foes=6)
_a0 = _t0u[0].armor
_underdog(_t0u, len(_t1u), _ud)
_a1 = _t0u[0].armor
_t0e, _t1e, _be = _mut_fight([], n=4, foes=4)
_underdog(_t0e, len(_t1e), _ud)
check("Underdog: 4 against 6 is +20 armour each, 4 against 4 nothing",
      abs(_a1 - _a0 - 20.0) < 1e-9 and abs(_t0e[0].armor - _a0) < 1e-9,
      f"{_a0} -> {_a1}, even {_t0e[0].armor}")

check("ChanceIncrease turns a 35% evasion into 40.25%",
      _before == [35.0] and abs(_t0c[0].evasions[0][0] - 40.25) < 1e-9,
      f"{_before} -> {[e[0] for e in _t0c[0].evasions]}")

# `C_VampirismSkill.OnDamageCreated` attaches the heal only to damage of the
# model's type, Physical unless the row says otherwise, and never to
# `Secondary` damage: a magical hit or a splash feeds nobody.
_t0, _t1, _b = _mut_fight([23])
_va, _vt = _t0[0], _t1[0]
_va.hp = _va.max_hp * 0.5
_hp0 = _va.hp
_b.hit(0, _vt, 50.0, magical=True, attacker=_va)
_mag = _va.hp - _hp0
_b.hit(0, _vt, 50.0, magical=False, attacker=_va, dtype=_DT_PHY | _DT_SEC)
_sec = _va.hp - _hp0
_b.hit(0, _vt, 50.0, magical=False, attacker=_va)
check("vampirism feeds on a physical hit and not on a magical one or a splash",
      _mag == 0.0 and _sec == 0.0 and _va.hp > _hp0, f"{_mag} {_sec} {_va.hp - _hp0}")

# The other model defaults on `damageType` (`sim/model_defaults.py`), where
# shipped rows leave it out: BuffAttack and Untouchable on Physical, Blurp's
# damage Magical.
from sim.model_defaults import with_model_defaults as _wmd
from sim.mutations import _mask as _dmask
from sim.unit_skills import _magical as _is_magical
check("a BuffAttack or Untouchable row without a damage type gates on Physical",
      _dmask(_wmd("BuffAttack", {})) == _DT_PHY
      and _dmask(_wmd("Untouchable", {"stat": "Armor"})) == _DT_PHY
      and _dmask(_wmd("BuffAttack", {"DamageType": "Magical"})) == _DT_MAG)
check("Blurp hits as magical damage", _is_magical(_wmd("Blurp", {"damage": 10})))
check("a model without a default stays ungated",
      _dmask(_wmd("ExplodeProjectile", {"damage": 5})) == 0)
_rows = [m for m in _STRICT["SimpleMutations"] if m["Name"] in ("BuffAttack", "Untouchable")]
from sim.mutations import mutation_params as _mparams
check("every shipped BuffAttack and Untouchable mutation carries a damage type now",
      all(_dmask(_mparams(m)) != 0 for m in _rows), f"{len(_rows)} rows")

# `Battle._evaded` is the whole gate in one call, so it can be asked directly
# rather than inferred from a win rate.
_t0, _t1, _b = _mut_fight([29])
_ev, _foe = _t0[0], _t1[0]
_ev.evasions = [(100.0, 100.0, False)]
check("a certain evasion evades physical damage", _b._evaded(_ev, _foe, _DT_PHY))
check("splash cannot be evaded",
      not _b._evaded(_ev, _foe, _DT_PHY | _DT_SEC)
      and not _b._evaded(_ev, _foe, _DT_PHY | _DT_NOEVADE))
check("magical damage cannot be evaded", not _b._evaded(_ev, _foe, _DT_MAG))

_ev.evasions = [(100.0, 30.0, False)]
check("a threshold row is off at full health", not _b._evaded(_ev, _foe, _DT_PHY))
_ev.hp = 0.2 * _ev.max_hp
check("and on once the unit is hurt", _b._evaded(_ev, _foe, _DT_PHY))

_ev.hp, _ev.knockback = _ev.max_hp, None
_ev.evasions = [(100.0, 100.0, True)]
_b._evaded(_ev, _foe, _DT_PHY)
_kb = _ev.knockback
check("jumpBack pushes the dodger away from the attacker",
      _kb is not None
      and abs(_kb[0] ** 2 + _kb[1] ** 2 - 1.0) < 1e-9 and _kb[2] == _JB_SPEED
      and (_kb[0] * (_ev.x - _foe.x) + _kb[1] * (_ev.y - _foe.y)) > 0.0,
      f"{_kb}")


print("\n== explode and knockback ==")
from sim.unit_skills import explode_entry as _explode_entry
from sim.unit_skills import knockback_entry as _knockback_entry

# Both rows name their numbers the way their model class does, and both readers
# used to look up names no row has, so every row silently took the default.
check("an ExplodeProjectile row reads damage, radius and chance",
      _explode_entry({"damage": 15, "radius": 16}) == (15.0, 16.0, 100.0, 0)
      and _explode_entry({"damage": 80, "radius": 20, "Chance": 30})[2] == 30.0,
      f"{_explode_entry({'damage': 15, 'radius': 16})}")
check("a knockback row reads speed and acceleration, either spelling",
      _knockback_entry({"chance": 20, "speed": 240, "acceleration": -300})
      == (20.0, 0.0, 240.0, -300.0, 0)
      and _knockback_entry({"knockbackSpeed": 180, "knockbackAcceleration": -350})
      == (100.0, 0.0, 180.0, -350.0, 0),
      f"{_knockback_entry({'chance': 20, 'speed': 240, 'acceleration': -300})}")

# ID 200 is ExplodeProjectile at 100 damage in a 16 radius, on the melee classes.
_t0, _t1, _b = _mut_fight([200])
check("an ExplodeProjectile mutation reaches the agents",
      all(a.explodes == [(100.0, 16.0, 100.0, 0)] for a in _t0), f"{_t0[0].explodes}")
_boom, _none = 0.0, 0.0
for _s in range(8):
    for _m in ([200], []):
        _squad, _, _b = _mut_fight(_m, seed=_s)
        _b.run()
        _left = sum(max(0.0, a.hp) for a in _squad)
        if _m:
            _boom += _left
        else:
            _none += _left
check("the explosion leaves the squad healthier after the same fights",
      _boom > _none, f"{_boom:.0f} against {_none:.0f}")

# The explosion is Magical, so it neither chains into itself nor is evadable.
_t0, _t1, _b = _mut_fight([200])
_ex, _foe = _t0[0], _t1[0]
_foe.evasions = [(100.0, 100.0, False)]
_hp = _foe.hp
_b.hit(0, _foe, 10.0, magical=True, attacker=_ex)
check("magical damage still lands on a certain evader", _foe.hp < _hp,
      f"{_hp} -> {_foe.hp}")

# The knockback gate: physical, not splash, and the chance is honoured.
_t0, _t1, _b = _mut_fight([])
_att, _vic = _t0[0], _t1[0]
_att.knockbacks = [(100.0, 0.0, 200.0, -300.0, 0)]
_vic.knockback = None
_b.hit(0, _vic, 1.0, attacker=_att)
check("a knockback fires on a physical hit", _vic.knockback is not None)
_vic.knockback = None
_b.hit(0, _vic, 1.0, attacker=_att, dtype=_DT_PHY | _DT_SEC)
check("splash does not knock anybody back", _vic.knockback is None)
_vic.knockback = None
_b.hit(0, _vic, 1.0, magical=True, attacker=_att)
check("magical damage does not knock anybody back", _vic.knockback is None)

_att.knockbacks = [(0.0, 0.0, 200.0, -300.0, 0)]
_vic.knockback = None
_b.hit(0, _vic, 1.0, attacker=_att)
check("a zero chance never knocks back", _vic.knockback is None)

# Radius sends the victim's whole team, not just the victim.
_t0, _t1, _b = _mut_fight([], foes=6)
_att = _t0[0]
_att.knockbacks = [(100.0, 400.0, 200.0, -300.0, 0)]
for _o in _t1:
    _o.knockback = None
_b.hit(0, _t1[0], 1.0, attacker=_att)
check("a knockback with a radius moves the victim's whole team",
      sum(1 for o in _t1 if o.knockback is not None) == len(_t1),
      f"{sum(1 for o in _t1 if o.knockback is not None)}/{len(_t1)}")

# Sustain (242: slowMult 6.5, "can't be knocked down"). `C_SustainSkill.
# OnBeforeKnockback` multiplies a decelerating knockback's acceleration by
# slowMult, so the push stops 6.5 times sooner, and it leaves a Dodge alone, so
# an evasion's jump back keeps its length.
from sim.battle import JUMP_BACK_ACCEL as _JB_ACCEL
_t0s = _mut_fight([242], item=_item_for("Warrior"))[0]
check("a Sustain mutation reaches the agents", all(a.sustain == 6.5 for a in _t0s),
      f"{[a.sustain for a in _t0s]}")
_t0, _t1, _b = _mut_fight([])
_att, _vic = _t0[0], _t1[0]
_att.knockbacks = [(100.0, 0.0, 200.0, -300.0, 0)]
_lengths = []
for _sus, _ev in ((1.0, []), (6.5, []), (6.5, [(100.0, 100.0, True)])):
    _vic.sustain, _vic.evasions, _vic.knockback = _sus, _ev, None
    _b.hit(0, _vic, 1.0, attacker=_att)
    _lengths.append(_vic.knockback[2] / -_vic.knockback[3] if _vic.knockback else None)
check("Sustain: a knockback lasts 1/6.5 as long, an evasion's jump back keeps its length",
      None not in _lengths and abs(_lengths[0] - 200.0 / 300.0) < 1e-9
      and abs(_lengths[1] - _lengths[0] / 6.5) < 1e-9
      and abs(_lengths[2] - _JB_SPEED / abs(_JB_ACCEL)) < 1e-9, f"{_lengths}")
if _core_available():
    def _sustain_fight(seed, sustain):
        """1v1, melee, every hit a knockback, the foe holding Sustain or not."""
        _a, _e, _bt = _mut_fight([], n=1, foes=1, seed=seed)
        _a[0].knockbacks = [(100.0, 0.0, 200.0, -300.0, 0)]
        _e[0].sustain = sustain
        return _bt
    _agree, _err, _moved = 0, [], 0
    for _seed in range(10):
        _whole = _sustain_fight(_seed, 1.0).run()
        _fr = _fast_battle(GRID, _sustain_fight(_seed, 1.0).agents, seed=_seed,
                           tables=_STRICT)
        _agree += int((_whole.winner, _whole.ticks) == (_fr["winner"], _fr["ticks"]))
    check("the core ends a fight of knockbacks on the same tick", _agree == 10, f"{_agree}/10")
    _agree = 0
    for _seed in range(10):
        _res = _sustain_fight(_seed, 6.5).run()
        _fr = _fast_battle(GRID, _sustain_fight(_seed, 6.5).agents, seed=_seed,
                           tables=_STRICT)
        _agree += int((_res.winner, _res.ticks) == (_fr["winner"], _fr["ticks"]))
        if _res.total_damage[0]:
            _err.append(abs(_fr["damage"][0] - _res.total_damage[0])
                        / _res.total_damage[0])
        _plain = _sustain_fight(_seed, 1.0).run()
        _moved += int((_plain.ticks, _plain.total_damage) != (_res.ticks, _res.total_damage))
    _err_pct = sum(_err) / len(_err) * 100.0 if _err else 0.0
    check("the core reproduces Sustain exactly at 1v1",
          _agree == 10 and _err_pct < 0.01,
          f"winners {_agree}/10, damage error {_err_pct:.2f}%")
    check("Sustain changes the fight", _moved > 0, f"{_moved}/10 fights differ")

# CSTauntTime (328: value 1, percentage false; the Cube quest's level-2 reward).
# `C_CSTauntTimeMutation.Handle(M_TankCSGroup)` sets the Tank group's duration to
# duration + value, or duration + value * duration * 0.01 with `percentage`, so
# three Tanks' class skill (level 1, 3 s) lasts 4 s. The core packs the action's
# own `duration`, so it reads the same number.
def _tank_durations(muts):
    _t = _mut_fight([], item=_item_for("Tank"), n=3)[0]
    apply_to_agents(_t, muts, random.Random(0))
    return [act.params.get("duration") for a in _t for act in a.actions if act.name == "Tank"]


_pct = dict(_MBY[328], Param1Value=50, Param2Value="true")
check("CSTauntTime: three Tanks' 3 s class skill lasts 4 s (+1), or 4.5 s at +50%",
      _tank_durations([]) == [3, 3, 3] and _tank_durations([_MBY[328]]) == [4.0] * 3
      and _tank_durations([_pct]) == [4.5] * 3,
      f"{_tank_durations([])} {_tank_durations([_MBY[328]])} {_tank_durations([_pct])}")
_t0c = _mut_fight([], item=_item_for("Tank"), n=3)[0]
_shared = next(act.params for act in _t0c[0].actions if act.name == "Tank")
apply_to_agents(_t0c, [_MBY[328]], random.Random(0))
check("CSTauntTime adds once per Tank, on a copy, leaving the squad's shared params at 3 s",
      _shared.get("duration") == 3
      and [act.params.get("duration") for a in _t0c for act in a.actions
           if act.name == "Tank"] == [4.0] * 3,
      f"shared {_shared.get('duration')}")


def _three_tanks(muts, seed):
    """Three Tanks side by side, since they only cast as a group, against the pack."""
    _t, _, b = _mut_fight(muts, item=_item_for("Tank"), n=3, seed=seed)
    for k, a in enumerate(_t):
        a.x, a.y = 60.0, 60.0 + 30.0 * k
    return b.run()


_moved = 0
for _s in range(5):
    _r0, _r1 = _three_tanks([], _s), _three_tanks([328], _s)
    _moved += (_r0.ticks, _r0.total_damage) != (_r1.ticks, _r1.total_damage)
check("CSTauntTime changes the fight", _moved == 5, f"{_moved}/5 fights differ")

# The Tank's class skill and its taunt (notes/reference-sim.md, "The Tank's taunt").
def _tanks(places, foes, stunned=True, enemy="Mancrack", muts=(), seed=1):
    """Tanks at `places`, ready to cast, and one enemy at each of `foes`."""
    _t, _e, b = _mut_fight(list(muts), item=_item_for("Tank"), n=len(places),
                           foes=len(foes), enemy=enemy, seed=seed)
    for a, (x, y) in zip(_t + _e, places + foes):
        a.x, a.y = x, y
    if stunned:
        for a in _e:
            a.apply_status("stun", 1e6)
    return _t, _e, b


_row3 = [(60.0, 60.0), (60.0, 90.0), (60.0, 120.0)]
_formed = []
for _places, _foe in ((_row3, (110.0, 90.0)), (_row3[:2], (110.0, 75.0)),
                      ([(60.0, 20.0), (60.0, 90.0), (60.0, 160.0)], (110.0, 90.0)),
                      (_row3, (240.0, 90.0))):
    _t, _e, _b = _tanks(_places, [_foe])
    _b.group_tanks()
    _formed.append([a.tank_group for a in _t])
check("three Tanks cast together when they stand close and have an enemy near, two never do",
      _formed == [[1, 1, 1], [0, 0], [0, 0, 0], [0, 0, 0]], f"{_formed}")

_t, _e, _b = _tanks(_row3, [(110.0, 90.0), (240.0, 90.0)])
_armour = [a.armor for a in _t]
_until(_b, lambda: _e[0].taunts, 200)
_up = [a for a, was in zip(_t, _armour) if a.armor > was]
_until(_b, lambda: not any(act.swinging for a in _t for act in a.actions if act.name == "Tank"), 200)
check("the first of the three to finish gets the armour and taunts who is near; the others "
      "pay for nothing",
      len(_up) == 1 and [o for o, _ in _e[0].taunts] == _up and not _e[1].taunts
      and [a for a, was in zip(_t, _armour) if a.armor > was] == _up
      and all(act.cooldown_left > 0.0 for a in _t for act in a.actions if act.name == "Tank")
      and not any(a.tank_group for a in _t),
      f"{len(_up)} with armour, {len(_e[0].taunts)} and {len(_e[1].taunts)} taunts")

# One enemy between a near and a far Tank, the far one taunting.
_t, _e, _b = _tanks([(100.0, 100.0), (190.0, 100.0)], [(115.0, 100.0)], stunned=False)
_near, _far, _foe = _t[0], _t[1], _e[0]
for _a in _t:
    _a.apply_status("stun", 1e6)
_b.add_buff(_foe, 1e6, speed_flat=10.0 - _foe.speed)   # it stays nearer the first
_foe.target = _near
_b.taunt(_far, 0.2)
_open = _foe.target is None and _foe.cant_cast
_b.step()
_goes = _foe.target is _far
_until(_b, lambda: not _foe.taunts, 200)
_ticks = _b.tick_count
_free = _foe.target is not _far and not _foe.cant_cast
_until(_b, lambda: _foe.target is not None, 200)
check("a taunted unit leaves a near enemy for the one that taunted it, until the time is up",
      _open and _goes and abs(_ticks - 0.2 * A.tick_hz) <= 1 and _free
      and _foe.target is _near, f"{_open} {_goes} {_ticks} ticks {_free}")
_until(_b, lambda: _foe.actions[-1].swinging, 200)
_at = _foe.target
_b.taunt(_far, 5.0)
_b.step()
_off = not _foe.actions[-1].swinging
_b.step()
_goes = _foe.target is _far
_far.hp = 0.0
_b.step()
_b.step()
check("a taunt breaks off a swing at somebody else, and ends with the one that taunted",
      _at is _near and _off and _goes and not _foe.taunts and _foe.target is not _far,
      f"{_at is _near} {_off} {_goes} {len(_foe.taunts)}")

_t, _e, _b = _tanks([(100.0, 100.0)], [(130.0, 100.0)], stunned=False, enemy="BruhKnight")
_readied(_b)
_t[0].apply_status("stun", 1e6)
_own = [act for act in _e[0].actions if act.name != "attack"]
_casts = []
for _held in (True, False):
    if _held:
        _b.taunt(_t[0], 4.0)
    for _ in range(150):
        _t[0].hp, _e[0].mana = _t[0].max_hp, _e[0].spec.mana
        _b.step()
    _casts.append(sum(_b.casts.get(act.name, 0) for act in _own))
    _e[0].taunts = []
check("a taunted unit attacks but casts no skill", _own and _casts[0] == 0 and _casts[1] > 0,
      f"{_casts} casts of {[act.name for act in _own]}")

# The Tank's tree has no guard against its own attack.
_t, _e, _b = _tanks(_row3, [(72.0, 90.0)])
for _a in _t:
    _a.mana = 0.0
_until(_b, lambda: _t[1].actions[-1].swinging, 200)
_swung = _t[1].actions[-1].swinging
for _a in _t:
    _a.mana = _a.spec.mana
_b.step()
check("three Tanks break off their attacks to cast", _swung and _t[1].actions[0].swinging
      and not _t[1].actions[-1].swinging and _t[1].actions[0].name == "Tank",
      f"{_swung} {[act.swinging for act in _t[1].actions]}")

_dk = Battle(GRID, deploy(GRID, LAYOUT, [build_unit(_ubc(_STRICT), "DeathKnight", 1)], 1, "e1",
                          random.Random(0)) + _mut_fight([], n=2, foes=1)[0],
             seed=0, tables=_STRICT)
_boss = _readied(_dk).agents[0]
_until(_dk, lambda: _boss.block_left > 0, 1500)
check("DeathKnight taunts as it raises its block",
      _boss.block_left > 0 and any(o is _boss for a in _dk.agents[1:] for o, _ in a.taunts),
      f"block {_boss.block_left}, taunted {sum(bool(a.taunts) for a in _dk.agents[1:])}")
if _core_available():
    _same, _casts = 0, 0
    for _seed in range(6):
        _res = _mut_fight([], item=_item_for("Tank"), n=5, seed=_seed)[2].run()
        _fast = _mut_fight([], item=_item_for("Tank"), n=5, seed=_seed)[2]
        _fr = _fast_battle(GRID, _fast.agents, seed=_seed, tables=_STRICT)
        _casts += _res.casts.get("Tank", 0)
        _same += _fr["winner"] == _res.winner and abs(_fr["ticks"] - _res.ticks) <= 2
    check("the core taunts as the reference does", _same == 6 and _casts >= 18,
          f"{_same}/6 fights, {_casts} casts")

# The three mutations that add to the taunt (notes/reference-sim.md, "What the
# Tank's mutations add"): 329 a stat of the taunted, 349 a price on their attacks,
# 666 the whole room.
def _taunted(muts, evades=False):
    """One Tank among three and one enemy at half health and 100 mana in reach."""
    _t, _e, b = _tanks(_row3, [(110.0, 90.0)], muts=muts)
    _e[0].hp = 0.5 * _e[0].max_hp
    _e[0].spec = _e[0].spec.__class__(**{**_e[0].spec.__dict__, "mana": 100.0})
    _e[0].mana = 100.0
    if evades:
        _e[0].status_evasions = [(100.0, 2)]      # every Negative status
    return _t, _e[0], b


_t, _foe, _b = _taunted([329])
_full = _foe.max_hp
_b.taunt(_t[0], 1.0)
_once = (_foe.max_hp / _full, _foe.hp / _foe.max_hp)
_b.taunt(_t[1], 2.0)                              # another Tank: prolongs, no stack
_twice = (_foe.max_hp / _full, len(_foe.buffs))
for _a in _t:
    _a.hp = 0.0                                   # and it outlives them
_until(_b, lambda: not _foe.taunts, 5)
_after = _foe.max_hp / _full
_until(_b, lambda: _foe.max_hp >= _full, 400)
_ends = (_b.tick_count / A.tick_hz, _foe.hp / _foe.max_hp)
check("Right in the Heart (329): a taunted unit has 2% less health, at the share it had, once",
      abs(_once[0] - 0.98) < 1e-9 and abs(_once[1] - 0.5) < 1e-9
      and abs(_twice[0] - 0.98) < 1e-9 and _twice[1] == 1 and abs(_after - 0.98) < 1e-9
      and abs(_ends[0] - 2.0) < 0.05 and abs(_ends[1] - 0.5) < 1e-9,
      f"{_once} {_twice} {_after:.3f}, over at {_ends[0]:.2f} s")
_t, _foe, _b = _taunted([329], evades=True)
_full = _foe.max_hp
_b.taunt(_t[0], 1.0)
_kept = _foe.max_hp == _full and not _foe.taunts
_foe.status_evasions = []
_b.taunt(_t[0], 1.0)
_foe.status_evasions = [(100.0, 2)]
_b.taunt(_t[0], 9.0)
check("status evasion turns 329 away, and a later taunt it turns away does not prolong it",
      _kept and [b.remaining for b in _foe.buffs] == [1.0], f"{_foe.buffs}")

_t, _foe, _b = _taunted([349], evades=True)
_b.taunt(_t[0], 1.0)
_b.taunt(_t[1], 6.0)
_foe.statuses.clear()                             # let it swing
_foe.x, _foe.y = _t[1].x + 12.0, _t[1].y
for _a in _t:
    _a.apply_status("stun", 1e6)
_manas = []
for _ in range(3):
    _was = _b.casts.get("attack", 0)
    _until(_b, lambda: _b.casts.get("attack", 0) > _was, 400)
    _manas.append(_foe.mana)
_until(_b, lambda: not _foe.attack_tolls, 600)
_over = _b.tick_count / A.tick_hz
check("Despiritualization (349): each attack costs 40 mana, none is held back at 0, and "
      "status evasion does not meet it",
      _manas[0] == 60.0 and 20.0 <= _manas[1] < 60.0 and 0.0 <= _manas[2] < _manas[1]
      and abs(_over - 6.0) < 0.05, f"mana {_manas}, over at {_over:.2f} s")

_apart = [(20.0, 20.0), (60.0, 120.0), (20.0, 220.0), (100.0, 20.0)]
_t, _e, _b = _tanks(_apart, [(225.0, 225.0), (225.0, 20.0)], muts=[666])
_b.group_tanks()
_in = [a.tank_group for a in _t]
_b.step()
_until(_b, lambda: _e[0].taunts, 200)
_far = [len(o.taunts) for o in _e]
_cds = [(act.cooldown, round(act.cooldown_left, 3)) for a in _t for act in a.actions
        if act.name == "Tank"]
_t2, _e2, _b2 = _tanks(_apart[:2], [(225.0, 225.0)], muts=[666])
_b2.group_tanks()
_t3, _e3, _b3 = _tanks(_apart, [(225.0, 225.0)])
_b3.group_tanks()
check("Mass Taunt (666): all the ready Tanks cast as one, from anywhere, and reach the room; "
      "two do not",
      _in == [1] * 4 and _far == [1, 1] and not any(a.tank_group for a in _t2 + _t3),
      f"{_in} {_far} {[a.tank_group for a in _t2]} {[a.tank_group for a in _t3]}")


def _mass_use(muts, n=4):
    """The Tanks' cooldowns after each of two uses, the last Tank out of both."""
    _t, _e, b = _tanks([(20.0, 20.0 + 30.0 * k) for k in range(n)], [(225.0, 225.0)],
                       muts=muts)
    acts = [next(act for act in a.actions if act.name == "Tank") for a in _t]
    out = []
    for _ in range(2):
        for a, act in zip(_t, acts):
            a.mana, act.cooldown_left = a.spec.mana, 0.0
        _t[-1].mana = 0.0
        _e[0].taunts = []
        _until(b, lambda: _e[0].taunts, 200)
        out.append([act.cooldown for act in acts])
        # All count from the same moment, give or take the tick it happened in.
        since = [act.cooldown - act.cooldown_left for act in acts]
        out.append(0.0 < min(since) and max(since) < min(1.0, min(since) + 1.5 * b.dt))
        _until(b, lambda: not any(act.swinging for act in acts), 200)
    return out


_uses, _less = _mass_use([666]), _mass_use([214, 666])
check("each use of Mass Taunt adds 70 s to the cooldown of every Tank, also one that sat out",
      _uses == [[100.0] * 4, True, [170.0] * 4, True], f"{_uses}")
_cut = _less[0][0] / 100.0
check("CooldownReduction (214) scales the step with the cooldown",
      _cut < 1.0 and all(abs(c - 100.0 * _cut) < 1e-6 for c in _less[0])
      and all(abs(c - 170.0 * _cut) < 1e-6 for c in _less[2]), f"{_less}")


def _tank_time(muts, n):
    _t = _mut_fight([], item=_item_for("Tank"), n=n)[0]
    apply_to_agents(_t, [_MBY[i] for i in muts], random.Random(0))
    return {act.params["duration"] for a in _t for act in a.actions if act.name == "Tank"}


_times = [_tank_time(*c) for c in (((), 5), ((666,), 5), ((328, 666), 5), ((666, 328), 5),
                                  ((), 13), ((666,), 13))]
check("Mass Taunt lasts a second longer from 13 Tanks on, and CSTauntTime adds nothing to it",
      _times[1] == _times[2] == _times[3] == _times[0]
      and _times[5] == {_times[4].copy().pop() + 1.0}, f"{_times}")

_rolls = []
for _m in ([301], [301, 666]):
    _t, _e, _b = _tanks(_row3, [(110.0, 90.0)], muts=[666] if 666 in _m else [])
    for _a in _t:
        _a.on_cast = [("MultiCast", {"chance": 100, "saveManaPercent": 0,
                                     "saveCooldownPercent": 0})]
    _seen = []
    _roll = _b.rng.random
    _b.rng.random = lambda: _seen.append(1) or _roll()
    _until(_b, lambda: any(_e[0].taunts), 200)
    _rolls.append(len(_seen))
check("MultiCast rolls for the Tank's cast, and never for a Mass Taunt",
      _rolls[0] >= 1 and _rolls[1] == 0, f"{_rolls} rolls")


def _taunt_fight(muts, seed, core=False):
    """Three Tanks, ready to cast, against three BaraStunners with a status
    evasion. How it ends: who won, when, and each unit's health."""
    _t, _e, b = _tanks(_row3, [(110.0, 60.0 + 20.0 * k) for k in range(3)], stunned=False,
                       enemy="BaraStunner", muts=muts, seed=seed)
    for a in _e:
        a.status_evasions.append((40.0, 2))
    if core:
        r = _fast_battle(GRID, b.agents, seed=seed, tables=_STRICT)
        return r["winner"], r["ticks"], [max(0.0, float(h)) for h in r["hp"]]
    r = b.run()
    return r.winner, r.ticks, [max(0.0, a.hp) for a in b.agents]


_plain = [_taunt_fight([], _s) for _s in range(5)]
for _id, _what in ((329, "Right in the Heart"), (349, "Despiritualization"), (666, "Mass Taunt")):
    _with = [_taunt_fight([_id], _s) for _s in range(5)]
    _moved = sum(r0 != r1 for r0, r1 in zip(_plain, _with))
    check(f"{_what} ({_id}) changes the fight", _moved >= 2, f"{_moved}/5 fights differ")
    if _core_available():
        _core = [_taunt_fight([_id], _s, core=True) for _s in range(5)]
        _same = sum(c[:2] == r[:2] and max(abs(x - y) for x, y in zip(c[2], r[2])) < 0.05
                    for c, r in zip(_core, _with))
        check(f"the core does {_what} as the reference does, to the tick and the health",
              _same == 5, f"{_same}/5 fights")

# ClassSkill (306, the Pit's reward): the Novice gets Novicator, in the
# AbsorbingSummon group (`C_AbsorbingSummonCSGroup`). Every Novice that can act
# merges into one MegaNovice whose health, maximum, mana, damage and armour are
# the sums of theirs (`OnSummoned`); its death kills them (`OnSummonDying`);
# a won fight splits it back, each Novice on max(1, health / count) capped at
# its own maximum (`Unsummon`, `OnSummonDeclined`).
from sim.mutations import for_class as _for_class

_M306 = _for_class(_MBY[306], "Novice")
_UBC_S = units_by_class(_STRICT)


def _novice_fight(n, enemy, ne, seed=1, muts=(_M306,)):
    layout = LAYOUTS[seed % len(LAYOUTS)]
    grid = Grid.from_layout(layout)
    rng = random.Random(seed)
    t0 = deploy(grid, layout, [build_unit(_UBC_S, "Novice", 1, name="Novice")
                               for _ in range(n)], 0, "p", rng)
    apply_class_skills(_STRICT, t0, list(muts))
    size = int((_STRICT["Meta"]["Classes"].get(enemy) or {}).get("Size") or 1)
    t1 = deploy(grid, layout, [build_unit(_UBC_S, enemy, 1, name=enemy, size=size)
                               for _ in range(ne)], 1, "e1", rng)
    return t0, t1, Battle(grid, t0 + t1, seed=seed, tables=_STRICT)


_t0n = _novice_fight(5, "Novice", 3)[0]
_t0plain = _novice_fight(5, "Novice", 3, muts=())[0]
check("306 gives every Novice the Novicator class skill (cooldown 100, no mana)",
      all(any(act.name == "Novicator" and act.cooldown == 100 and act.mana_cost == 0
              for act in a.actions) for a in _t0n)
      and not any(act.name == "Novicator" for a in _t0plain for act in a.actions))

_t0n, _t1n, _bn = _novice_fight(5, "Novice", 3)
_hp_in = sum(a.hp for a in _t0n)
while not any(a.spec.cls == "MegaNovice" for a in _bn.agents) and _bn.tick_count < 200:
    _bn.step()
_mega = next((a for a in _bn.agents if a.spec.cls == "MegaNovice"), None)
check("Novicator merges all five Novices into one MegaNovice of Size 2",
      _mega is not None and len(_mega.absorbing) == 5 and _mega.spec.size == 2
      and all(a.absorbed and not a.alive for a in _t0n),
      f"{len(_mega.absorbing) if _mega else 0} absorbed")
check("the MegaNovice's numbers are the sums of the Novices'",
      _mega is not None and _mega.spec.health == 5 * 70 and _mega.spec.damage == 5 * 20
      and _mega.spec.armor == 5 * 1 and abs(_mega.hp - _hp_in) < 1e-6,
      f"health {_mega.spec.health if _mega else None}, damage "
      f"{_mega.spec.damage if _mega else None}, armour {_mega.spec.armor if _mega else None}")
_rn = _bn.run()
_share = max(1.0, _mega.hp / 5) if _mega else 0.0
check("a won fight splits it back: each Novice on max(1, health / 5), capped at its maximum",
      _rn.winner == 0 and all(a.alive and abs(a.hp - min(_share, a.max_hp)) < 1e-6
                              for a in _t0n),
      f"winner {_rn.winner}, Novices {[round(a.hp, 1) for a in _t0n]}, share {_share:.1f}")

_t0d, _t1d, _bd = _novice_fight(5, "Novice", 3, seed=2)
while not any(a.spec.cls == "MegaNovice" for a in _bd.agents) and _bd.tick_count < 200:
    _bd.step()
_megad = next(a for a in _bd.agents if a.spec.cls == "MegaNovice")
_megad.hp = 0.0
_bd._process_deaths()
check("a MegaNovice's death kills every Novice inside it, in the same pass",
      all(a.hp == 0.0 and not a.alive and not a.absorbed and a.death_handled for a in _t0d)
      and _megad.absorbing == [])
_lost = _novice_fight(5, "Zombie", 2)[2].run()
check("a lost fight leaves no Novice alive", _lost.winner == 1 and _lost.survivors[0] == 0,
      f"winner {_lost.winner}, survivors {_lost.survivors}")

# A Health buff on the MegaNovice is `healthBonus` at the split: it raised the
# health with the share when it landed, and `afterFightHealth` takes it back out.
_t0g, _t1g, _bg = _novice_fight(5, "Novice", 3)
while not any(a.spec.cls == "MegaNovice" for a in _bg.agents) and _bg.tick_count < 200:
    _bg.step()
_megag = next(a for a in _bg.agents if a.spec.cls == "MegaNovice")
_g_in = _megag.hp
_bg.add_stat_buff(_megag, 600.0, [("health", 200.0, False)])
_g_up = _megag.hp - _g_in
_until(_bg, lambda: not any(o.alive for o in _t1g))
_g_share = max(1.0, (_megag.hp - 200.0) / 5)
_rg = _bg.run()
check("a MegaNovice given +200 health gains its share of it and hands the Novices "
      "max(1, (health - 200) / 5) each",
      _rg.winner == 0 and _g_up > 0.0
      and abs(_g_up - 200.0 * _g_in / _megag.spec.health) < 1e-6
      and all(a.alive and abs(a.hp - min(_g_share, a.max_hp)) < 1e-6 for a in _t0g),
      f"+{_g_up:.1f} on landing, Novices {[round(a.hp, 1) for a in _t0g]}, share {_g_share:.1f}")

# ClassSkill 363 (Monk, CatBot) and 364 (Thrower, Fish), both SummonSimple:
# `C_ClassSkillMutation.OnInserted` adds the action, so the class keeps its
# own skill; `SimpleStrategy(summonersCount)` makes one summon per two units
# that are ready together. How they cast has a section of its own further down.
from sim.battle import place_at as _place_at
_M363, _M364 = _for_class(_MBY[363], "Monk"), _for_class(_MBY[364], "Thrower")
_CELLS = LAYOUT.zone("p")


def _group_fight(mut, cls, n, mana, seed=0, seconds=1):
    specs = build_player_squad(_STRICT, [(_item_for(cls), 1)] * n)
    t0 = _place_at(GRID, specs, _CELLS[:n], team=0)
    apply_class_skills(_STRICT, t0, [mut])
    for a in t0:
        a.mana = mana
    t1 = _place_at(GRID, [build_unit(_UBC_S, "Mancrack", 1, name="Mancrack")], _CELLS[:1], team=1)
    t1[0].hp = 5000.0
    b = Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)
    for _ in range(int(A.tick_hz * seconds)):     # every first cast lands in a second
        b.step()
    return t0, b


def _acts(t0, name):
    return [(act.cooldown, act.mana_cost, act.group) for a in t0 for act in a.actions
            if act.name == name]


_t0m, _ = _group_fight(_M363, "Monk", 3, 0.0)
_t0t, _ = _group_fight(_M364, "Thrower", 2, 0.0)
check("363 adds CatBot to every Monk (22 s, 10 mana, two summoners) beside SpiritLink",
      _acts(_t0m, "CatBot") == [(22, 10, 2)] * 3
      and all(any(act.name == "SpiritLink" for act in a.actions) for a in _t0m),
      f"{_acts(_t0m, 'CatBot')}")
check("364 adds Fish to every Thrower (20 s, 40 mana, two summoners) beside Bomb",
      _acts(_t0t, "Fish") == [(20, 40, 2)] * 2
      and all(any(act.name == "Bomb" for act in a.actions) for a in _t0t),
      f"{_acts(_t0t, 'Fish')}")
_pairs = {n: sum(1 for a in _group_fight(_M363, "Monk", n, 10.0)[1].agents
                 if a.spec.cls == "CatBotSummon") for n in (1, 2, 3, 4)}
check("SummonSimple: one CatBotSummon per two ready Monks (1 -> 0, 2 -> 1, 3 -> 1, 4 -> 2)",
      _pairs == {1: 0, 2: 1, 3: 1, 4: 2}, f"{_pairs}")
_specs_p = build_player_squad(_STRICT, [(_item_for("Monk"), 1)] * 2)
_t0p = _place_at(GRID, _specs_p, _CELLS[:2], team=0)
apply_class_skills(_STRICT, _t0p, [_M363])
for _a in _t0p:
    _a.mana = 10.0
_bp = Battle(GRID, _t0p + _place_at(GRID, [build_unit(_UBC_S, "Mancrack", 1, name="Mancrack")],
                                     _CELLS[:1], team=1), seed=0, tables=_STRICT)
_bp.step()                                   # the cast starts on the first tick
check("the pair starts together: both Monks cast, pay 10 mana and start the 22 s cooldown",
      _bp.casts.get("CatBot") == 2 and all(a.mana == 0.0 for a in _t0p)
      and all(next(act.cooldown_left for act in a.actions if act.name == "CatBot") > 21.9
              for a in _t0p),
      f"casts {_bp.casts.get('CatBot')}, mana {[a.mana for a in _t0p]}")
# The added action sits after the class's own skill: with 50 mana each
# Thrower throws its 10-mana Bomb first, and the pair summons with the 40 left
# once the Bomb's animations are over.
_fish = sum(1 for a in _group_fight(_M364, "Thrower", 2, 50.0, seconds=3)[1].agents
            if a.spec.cls == "Fish")
check("two Throwers summon one Fish after their Bombs, from the 40 mana left", _fish == 1,
      f"{_fish}")

# `C_Fight`'s escalation: BattleFury applied at 120 s ticks damageMult x1.1
# every 2 s from 122 s, DyingDot applied at 180 s deals 10% of maximum health
# as Direct damage every 3 s from 183 s; 1200 and 1320 s in the final boss
# room. The units have been fighting for half a second less than that, since the
# clock starts before they do (`FIGHT_DELAY`). A 1v1 in which neither side can
# deal damage is then ended by DyingDot alone, so both engines must agree on it to
# the tick. No resistance helps, so the two fall together.
from sim.battle import escalation_ticks as _esc_ticks


def _stalled(seed, final_boss=False):
    _s = [dataclasses.replace(s, damage=0.0, resistance=0.0)
          for s in build_player_squad(_STRICT, [("broadsword", 1)])]
    _p = next(p for p in _STRICT["EnemyPacks"] if p["Class"] == "Mancrack")
    _e = [dataclasses.replace(s, damage=0.0, resistance=0.2)
          for s in build_enemy_pack(_STRICT, _p)[:1]]
    _r = random.Random(seed)
    _t0 = deploy(GRID, LAYOUT, _s, 0, "p", _r)
    _t1 = deploy(GRID, LAYOUT, _e, 1, "e1", _r)
    apply_class_skills(_STRICT, _t0)
    return Battle(GRID, _t0 + _t1, seed=seed, tables=_STRICT, final_boss=final_boss)


check("the escalation runs from 119.5 and 179.5 s, or 1199.5 and 1319.5 s against the final boss",
      _esc_ticks(50.0) == (5975, 8975, 100, 150)
      and _esc_ticks(50.0, final_boss=True) == (59975, 65975, 100, 150), f"{_esc_ticks(50.0)}")
_bs, _marks = _stalled(0), {}
while _bs.tick_count < 9150:
    _bs.step()
    if _bs.tick_count in (6074, 6075, 6175, 8975, 9124, 9125):
        _marks[_bs.tick_count] = (_bs.agents[0].fury_mult, _bs.agents[0].hp)
_mh = _bs.agents[0].max_hp
check("BattleFury: x1.1 at 121.5 s, x1.21 at 123.5 s, 1.1^30 at 179.5 s; DyingDot: 10% at 182.5 s",
      _marks[6074][0] == 1.0 and abs(_marks[6075][0] - 1.1) < 1e-12
      and abs(_marks[6175][0] - 1.21) < 1e-12 and abs(_marks[8975][0] - 1.1 ** 30) < 1e-9
      and _marks[9124][1] == _mh and abs(_marks[9125][1] - 0.9 * _mh) < 1e-9, f"{_marks}")
_res_s = _stalled(0).run()
check("a fight with no damage on either side ends on DyingDot, at 209.5 s, with nobody left",
      _res_s.winner is None and _res_s.ticks == 10475,
      f"winner {_res_s.winner} at {_res_s.seconds:.2f} s")
if _core_available():
    _agree_s = 0
    for _seed in range(3):
        _o = _stalled(_seed).run()
        _f = _fast_battle(GRID, _stalled(_seed).agents, seed=_seed, tables=_STRICT)
        _agree_s += int(_o.winner == _f["winner"] and _o.ticks == _f["ticks"])
    check("the core escalates on the same ticks (a no-damage 1v1, three seeds)", _agree_s == 3,
          f"{_agree_s}/3")


print("\n== the per-unit on-death skills, in both engines ==")
from sim.battle import place_at as _place_at

_DEATH_UNITS = ["FireHead", "Firestarter", "Fish", "Ostrich", "PoringMedium",
                "OstrichRider2"]
_CELLS = LAYOUT.zone("p") or [(0, 0)]


def _touching(seed, enemy, players=3, enemy_hp=None, ready=False):
    """Both sides placed already in contact, so nothing has to walk.

    Walking is what separates the two engines: an approach is hundreds of ORCA
    steps and f32 and f64 disagree about them long before they disagree about
    anything else. Removing it is what makes a death effect measurable on its
    own. `ready` puts the unit on the player's side, whose skills start ready in
    both engines: a two-body fight is often over before an enemy may cast.
    """
    specs = build_player_squad(_STRICT, [("broadsword", 1)] * players)
    size = int((_STRICT["Meta"]["Classes"].get(enemy) or {}).get("Size") or 1)
    foe = [build_unit(units_by_class(_STRICT), enemy, 1, name=enemy, size=size)]
    t0 = _place_at(GRID, specs, _CELLS[:players], team=int(ready))
    t1 = _place_at(GRID, foe, _CELLS[:1], team=1 - int(ready))
    if enemy_hp is not None:
        t1[0].hp = enemy_hp
    return Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


# every on-death carrier has to reach the core at all
for _u in _DEATH_UNITS:
    _b = _touching(0, _u)
    _ok, _why = _fast_supported(_b.agents, _STRICT)
    check(f"{_u}'s on-death skill is inside the fast envelope", _ok, _why)

if _core_available():
    def _death_agreement(enemy, players=3, seeds=24, enemy_hp=1.0,
                         ready=False):
        """Compare the two engines on seeds where neither has drifted.

        A tick-count match means no swing has moved, so any damage difference
        after it is the death effect itself and nothing else.
        """
        exact = matched = 0
        for seed in range(seeds):
            py = _touching(seed, enemy, players, enemy_hp, ready).run()
            core = _touching(seed, enemy, players, enemy_hp, ready)
            rs = _fast_battle(GRID, core.agents, seed=seed, tables=_STRICT)
            if py.ticks != rs["ticks"]:
                continue
            matched += 1
            exact += int(abs(py.total_damage[0] - rs["damage"][0]) < 0.5
                         and abs(py.total_damage[1] - rs["damage"][1]) < 0.5)
        return exact, matched

    # The three damage-on-death skills. FireheadDeath has no radius, so it picks
    # its victim with `random.choice` -- getrandbits and a rejection loop, not a
    # float -- which is the one place the core needs CPython's `_randbelow`.
    for _u in ("FireHead", "Firestarter", "Fish"):
        _e, _m = _death_agreement(_u)
        check(f"the core reproduces {_u}'s death damage exactly",
              _m >= 20 and _e == _m, f"{_e}/{_m} tick-matched seeds")

    # A transform is a summon, and a summon's spawn offset is two `uniform`
    # draws, so the two engines place it a float-width apart -- enough to shift
    # an approach by a tick. PoringMedium spawns its three in contact, so it is
    # the one that stays exact.
    _e, _m = _death_agreement("PoringMedium", players=1, seeds=40)
    check("the core reproduces TransformAfterDeath exactly when nothing walks",
          _m >= 30 and _e == _m, f"{_e}/{_m} tick-matched seeds")

    # and the summon is a real unit, not a stat block: it carries its class's
    # own skills, which is how a transform chain keeps going
    _b = _touching(0, "Ostrich2", players=1, enemy_hp=1.0)
    _packed = _pack_all(_b.agents, _STRICT)
    check("a summon template carries its own actions and passives",
          len(_packed.tmpl_specs) >= 2 and len(_packed.tmpl_passives) > 0,
          f"{len(_packed.tmpl_specs)} templates, "
          f"{len(_packed.tmpl_actions)} action rows, "
          f"{len(_packed.tmpl_passives)} passive rows")

    # `random.choice` is `_randbelow`, which is getrandbits with a rejection
    # loop; how many words it eats depends on what it draws, so a near-miss
    # implementation desynchronises the stream rather than picking wrong.
    _lens = [1, 2, 3, 5, 7, 10, 3, 2, 1, 64, 63, 100, 1, 1, 9]
    _all_match = True
    for _seed in (0, 1, 42, 12345, 987654321987):
        _r = random.Random(_seed)
        if [_r.choice(list(range(n))) for n in _lens] != _choice_probe(_seed, _lens):
            _all_match = False
    check("the core's random.choice matches CPython's", _all_match,
          f"{len(_lens)} draws over 5 seeds")


print("\n== status casts and blinks ==")
from sim.unit_skills import STATUS_OF as _STATUS_OF

# `EmptyAction` is NodeCanvas's no-op and its OnUpdate sets the node's status to
# Success. It used to sit in NOT_MODELLED, which returns FAILURE, and NC-Skill's
# cycle ends on it -- so every skill used to yield its tick to the default
# attack the moment it finished.
from sim.bt_leaves import NOT_MODELLED as _NOT_MODELLED
check("EmptyAction is not treated as unmodelled", "EmptyAction" not in _NOT_MODELLED)

_sil = _touching(0, "Silencer", players=1, enemy_hp=None, ready=True)
check("a status cast reaches the core", _fast_supported(_sil.agents, _STRICT)[0],
      _fast_supported(_sil.agents, _STRICT)[1])

# Fear is a panic and WatcherDisable is a silence: the skill's name is not the
# status's name, and the packer has to use the same table the oracle does.
check("the status a cast applies comes from STATUS_OF",
      _STATUS_OF["Fear"] == "panic" and _STATUS_OF["WatcherDisable"] == "silence")

# each one actually lands
_CAST_CASES = [("Silencer", "silence"), ("Orb", "stun"), ("Watcher", "silence"),
               ("Rat", "panic")]
for _u, _st in _CAST_CASES:
    _b = _touching(0, _u, players=1, enemy_hp=None, ready=True)
    _seen = False
    for _ in range(1200):
        _b.step()
        if any(a.has(_st) for a in _b.agents):
            _seen = True
            break
    check(f"{_u} applies {_st}", _seen)

if _core_available():
    # Both engines, both sides in contact. A tick match means no swing has
    # moved, so any damage difference after it is the cast itself.
    for _u in ("Silencer", "Orb", "Watcher", "Rat", "PoringSmall2", "Mushroom"):
        _e, _m = _death_agreement(_u, players=1, enemy_hp=None, ready=True)
        check(f"the core reproduces {_u}'s cast exactly",
              _m >= 20 and _e == _m, f"{_e}/{_m} tick-matched seeds")

    # A blinker leaves at the first blow and walks back, so the two float widths may
    # end the fight a few ticks apart. The damage is what says the blink agrees.
    for _u in ("RangeBlinker", "RangeBlinker2"):
        _err = []
        for _s in range(16):
            _py = _touching(_s, _u, players=1, enemy_hp=None, ready=True).run()
            _rs = _fast_battle(GRID, _touching(_s, _u, players=1, enemy_hp=None,
                                               ready=True).agents,
                               seed=_s, tables=_STRICT)
            _a, _c = _py.total_damage[0], _rs["damage"][0]
            _err.append(abs(_a - _c) / max(1.0, _a, _c))
        check(f"the core deals the same damage as the oracle for {_u}",
              max(_err) < 0.005, f"worst {max(_err)*100:.2f}%")

    # and with those two kinds in, nothing in the roster is outside any more
    _out = []
    for _cls in sorted(units_by_class(_STRICT)):
        _lv = min(units_by_class(_STRICT)[_cls])
        _size = int((_STRICT["Meta"]["Classes"].get(_cls) or {}).get("Size") or 1)
        _foes = [build_unit(units_by_class(_STRICT), _cls, _lv, name=_cls, size=_size)
                 for _ in range(2)]
        _rng = random.Random(0)
        _sq = build_player_squad(_STRICT, [("broadsword", 1)] * 2)
        _bb = Battle(GRID, deploy(GRID, LAYOUT, _sq, 0, "p", _rng)
                     + deploy(GRID, LAYOUT, _foes, 1, "e1", _rng), seed=0, tables=_STRICT)
        _ok, _why = _fast_supported(_bb.agents, _STRICT)
        if not _ok:
            _out.append(f"{_cls}: {_why}")
    check("every enemy class is inside the fast envelope", not _out,
          f"{len(_out)} outside" + (f": {_out[:3]}" if _out else ""))

print("\n== run layer ==")
from sim.run import Food, RoomMap, RunState

# The checks below test the map, the shops, the fights and the rest of the run
# layer, each by acting on a fresh run. A fresh run now opens on a modal
# level-entry dialog, so they build their runs with the dialogs off unless they
# ask; the dialogs have their own section.
_RunState_new = RunState.new.__func__
RunState.new = classmethod(
    lambda cls, *a, **kw: _RunState_new(cls, *a, **{"dialogs": False, **kw}))

_rm = RoomMap.from_table(_STRICT["Rooms"])
check("room map parses", len(_rm.rooms) > 10, f"{len(_rm.rooms)} rooms")
check("start and boss exist", _rm.start in _rm.rooms and _rm.boss in _rm.rooms,
      f"start={_rm.start} boss={_rm.boss}")

# the boss must be reachable from the start, or a run can never finish
_seen, _stack = {_rm.start}, [_rm.start]
while _stack:
    _cur = _stack.pop()
    for _n in _rm.neighbours(_cur):
        if _n not in _seen:
            _seen.add(_n); _stack.append(_n)
check("boss is reachable from the start", _rm.boss in _seen,
      f"{len(_seen)}/{len(_rm.rooms)} rooms reachable")
check("adjacency is symmetric",
      all(a in _rm.neighbours(b) for a in _rm.rooms for b in _rm.neighbours(a)))

# generated maps: one per level, sized by that level's own row. The sim used to
# reuse the fixed map above for all twelve levels, which is 22 rooms and six food
# shops against a row asking for 7 and one.
_bad_count, _bad_shops, _broken, _same = [], [], [], 0
for _seed in range(40):
    _rng = random.Random(_seed)
    for _row in _STRICT["Levels"]:
        _m = RoomMap.generate(_row, _rng)
        # `num`: the secret rooms are made on top of it
        _num = len(_m.rooms) - len(_m.secret_rooms)
        if not (_row["MinRooms"] <= _num <= _row["MaxRooms"]):
            _bad_count.append((_row["ID"], _num))
        _kinds = collections.Counter(r.kind for r in _m.rooms.values())
        for _col, _kind in (("ItemShops", "item_shop"), ("FoodShops", "food_shop"),
                            ("Shrines", "mutation")):
            if _kinds[_kind] != int(_row.get(_col) or 0):
                _bad_shops.append((_row["ID"], _kind, _kinds[_kind], _row.get(_col)))
        if len(_m.to_boss) != len(_m.rooms):
            _broken.append((_row["ID"], len(_m.to_boss), len(_m.rooms)))
        _same += _m.start == _m.boss
check("a generated level holds the rooms its row asks for", not _bad_count,
      f"{_bad_count[:4]}")
check("a generated level holds the shops its row asks for", not _bad_shops,
      f"{_bad_shops[:4]}")

# the three treasure rooms `ChooseTreasureRooms` places, and what they are:
# a shrine on level 1, a mutation shop on every level after it, and a talent
# shop never -- `StatShops` is 0 on all twelve rows, which is why a Default run
# never sees a consumable (`C_Room.InitShop` builds the consumable shop only in
# a TalentShop room, and `C_ConsumableShop.Buy` is the only caller of
# `C_Consumables.Add`).
_treasure = []
for _seed in range(30):
    _rng = random.Random(700 + _seed)
    for _row in _STRICT["Levels"]:
        _m = RoomMap.generate(_row, _rng)
        _k = collections.Counter(r.kind for r in _m.rooms.values())
        for _col, _kind in (("Shrines", "mutation"),
                            ("RerollShrines", "mutation_shop"),
                            ("StatShops", "talent_shop")):
            if _k[_kind] != int(_row.get(_col) or 0):
                _treasure.append((_row["ID"], _kind, _k[_kind], _row.get(_col)))
check("a level holds the treasure rooms its row asks for", not _treasure,
      f"{_treasure[:4]}")
check("no Default level asks for a talent shop",
      all(int(r.get("StatShops") or 0) == 0 for r in _STRICT["Levels"]))

# the mutation shop, as `C_Room..ctor` builds it on a generated level: a shelf
# of 3, one take, two free rerolls
from sim.run import MUTATION_SHOP as _MS

check("a generated mutation shop is the constructor's defaults",
      (_MS["ShowCount"], _MS["BuyCount"], _MS["RollCount"], _MS["RollCost"])
      == (3, 1, 2, 0.0), f"{_MS}")

_stm = RunState.new(_STRICT, seed=21)
_stm.level = 3
_stm.rooms = RoomMap.generate(_stm.level_row, _stm.rng)
_shop = next((r for r in _stm.rooms.rooms.values() if r.kind == "mutation_shop"), None)
check("a level past the first has a mutation shop", _shop is not None)
if _shop is not None:
    _stm.room = _shop.id
    _shop.cleared = True          # `AfterFight` is what opens a shop
    _stm.ensure_stock(_shop)
    check("the shop shows ShowCount mutations",
          len(_shop.offer_mutations) == _MS["ShowCount"], f"{len(_shop.offer_mutations)}")
    check("the shelf holds no duplicates",
          len({id(m) for m in _shop.offer_mutations}) == len(_shop.offer_mutations))
    # a reroll is a whole new shelf, free, and there are RollCount of them,
    # plus the grid table's always-on AdditionalRerolls (1 in Default): the
    # "REROLLS: 3" on the altar in the recorded run
    check("Default's always-on AdditionalRerolls adds one altar reroll",
          _stm.extra_altar_rerolls == 1, f"{_stm.extra_altar_rerolls}")
    _rolled, _shelves = 0, [[m["ID"] for m in _shop.offer_mutations]]
    _gold_before = _stm.gold
    while ("reroll_mutations", None) in _stm.legal_actions() and _rolled < 10:
        _stm.apply(("reroll_mutations", None))
        _rolled += 1
        _shelves.append([m["ID"] for m in _shop.offer_mutations])
    check("the shelf rerolls RollCount + 1 times, for nothing",
          _rolled == _MS["RollCount"] + 1 and _stm.gold == _gold_before
          and len(_shelves[-1]) == _MS["ShowCount"],
          f"{_rolled} rerolls, shelves {_shelves}")
    check("and a reroll draws the shelf again",
          any(a != b for a, b in itertools.pairwise(_shelves)), f"{_shelves}")
    _gold_before, _taken = _stm.gold, 0
    while any(a[0] == "buy_mutation" for a in _stm.legal_actions()) and _taken < 20:
        _stm.apply(next(a for a in _stm.legal_actions() if a[0] == "buy_mutation"))
        _taken += 1
    check("the shop allows exactly BuyCount takes", _taken == _MS["BuyCount"],
          f"{_taken} takes")
    check("a mutation costs nothing", _stm.gold == _gold_before, f"{_stm.gold}")
    check("the takes land in the run's mutations", len(_stm.mutations) == _taken)
    # `OnLevelChange` reserves what the run holds, so it is never offered
    # again: the (id, class) pair, `ReserveMutation(int id, Class class)`, so
    # a row offered per class can still come back for another class
    _held = {(m["ID"], m.get("Class")) for m in _stm.mutations}
    _again = 0
    for _ in range(30):
        _shop.offer_mutations = None
        _stm.ensure_stock(_shop)
        _again += sum(1 for m in _shop.offer_mutations
                      if (m["ID"], m.get("Class")) in _held)
    check("a mutation the run holds is never on a shelf", _held and _again == 0,
          f"held {sorted(_held)}, offered again {_again} times in 30 shelves")

# what a mutation on the shelf would do to this squad
from sim.mutations import EFFECT_STATS as _EFFECT_STATS
from sim.mutations import effect_on as _effect_on
from sim.mutations import offered_at_level as _offered

_stmm = RunState.new(_STRICT, seed=41)
_specs_now = _stmm.specs_cached()
from sim.run import Human as _HumanRow

check("the specs cache tracks the squad it was built for",
      _stmm.specs_cached() is _specs_now
      and (_stmm.squad.append(_HumanRow(item=None)) or
           _stmm.specs_cached() is not _specs_now))
_stmm.squad.pop()

# a stat bonus moves the stat it names and leaves Power alone, which is the
# whole reason this is not a Power delta: `UnitSpec.power` is a stored number
# level 5 is the first that offers one. Its `Class` list names the classes it
# touches, so the squad has to field one for the effect to be visible at all --
# which is itself the point of the `fraction` this reports.
_bonus = next(m for m in _offered(_STRICT, 5)
              if m["Name"] == "StatBonus" and m.get("Class") == "Random")
_e = _effect_on(_stmm.specs_cached(), _bonus, random.Random(0))
check("a stat bonus reports as modelled stats", _e["stats"] and _e["implemented"],
      f"{_bonus['Param1Value']} {_e['kind']}")
check("a stat bonus moves the stat it names",
      any(abs(_e[s]) > 0 for s in _EFFECT_STATS) and _e["fraction"] > 0,
      f"{ {s: round(_e[s], 3) for s in _EFFECT_STATS if _e[s]} }")
# and moves no Power, which is why the shelf is described by stats rather than
# by a Power delta: `UnitSpec.power` is `Units.Power` plus the item's, stored.
from sim.mutations import apply_to_specs as _apply_specs

_after = _apply_specs(_stmm.specs_cached(), [_bonus], random.Random(0))
check("a stat bonus moves no Power at all",
      sum(s.power for s in _after) == sum(s.power for s in _stmm.specs_cached()),
      f"{sum(s.power for s in _after):.0f}")
# a mutation aimed at classes the squad does not field touches nobody
# `Class` is a comma-separated list and the starting squad now fields seven of
# them off `ChipChoice/Squads.json`, where five bare Novices fielded almost
# none, so no shelf mutation misses the whole squad any more. The claim under
# test is unchanged: a mutation aimed at classes nobody in the room belongs to
# touches nobody. So pick the mutation first and test it against the units it
# does not name.
_narrow = next(m for m in _offered(_STRICT, 5)
               if m["Name"] == "StatBonus" and m.get("Class") not in ("Random", None))
_named = set(str(_narrow["Class"]).split(","))
_outsiders = [s for s in _stmm.specs_cached() if s.cls not in _named]
check("a mutation for a class the squad lacks touches nobody",
      not _outsiders
      or _effect_on(_outsiders, _narrow, random.Random(0))["fraction"] == 0.0,
      f"{len(_outsiders)} units outside {_narrow.get('Class')}")

# an unimplemented mutation reports as such rather than as a zero effect (no level offers
# one any more, so it comes from the whole table)
_unimpl = next(m for m in _MBY.values()
               if _effect_on(_stmm.specs_cached(), m, random.Random(0))["kind"]
               == "unimplemented")
_eu = _effect_on(_stmm.specs_cached(), _unimpl, random.Random(0))
check("an unimplemented mutation says so", not _eu["implemented"] and not _eu["stats"],
      f"{_unimpl['Name']}")

# How much of what the shops show this sim actually does. It was a quarter
# before the agent-level passives went in and is over half now, which is the
# number the mutation paired test has to be read against: a shelf that mostly
# does nothing cannot be worth shopping at.
_pool = [m for _lv in range(1, 13) for m in _offered(_STRICT, _lv)]
_impl = sum(1 for m in _pool
            if _effect_on(_stmm.specs_cached(), m, random.Random(0))["implemented"])
check("over half the mutation pool is implemented", _impl / len(_pool) > 0.5,
      f"{_impl} of {len(_pool)} implemented")

# gold is a level total split by room type, not a flat payment per room
_stg = RunState.new(_STRICT, seed=31)
_row1 = _stg.level_row
_want = float(_row1["GoldPerRoom"]) * (len(_stg.rooms.rooms) - 1)
_have = sum(_stg.room_gold(r.kind) for r in _stg.rooms.rooms.values())
check("a level pays (rooms - 1) x GoldPerRoom in total", abs(_have - _want) < 1e-3,
      f"{_have:.1f} against {_want:.1f}")
check("a shop pays more than a corridor and the start pays nothing",
      _stg.room_gold("item_shop") > _stg.room_gold("fight") > 0
      and _stg.room_gold("mutation") > _stg.room_gold("fight")
      and _stg.room_gold("start") == 0.0,
      f'shop {_stg.room_gold("item_shop"):.1f}, room {_stg.room_gold("fight"):.1f}')
check("every room on a generated map is reachable", not _broken, f"{_broken[:4]}")
check("the start is not the boss room", _same == 0, f"{_same}")

# the shape rules `LevelGenerator` bounds a map with, over the same 40 seeds
_deg4, _loose, _big, _cut = [], [], [], []
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
for _seed in range(40):
    _rng = random.Random(1000 + _seed)
    for _row in _STRICT["Levels"]:
        _m = RoomMap.generate(_row, _rng)
        _cells = {(r.row, r.col) for r in _m.rooms.values()}
        _deg = {p: sum(((p[0] + d[0], p[1] + d[1]) in _cells) for d in _DIRS)
                for p in _cells}
        # Rooms with four room-neighbours do occur: `CheckNeighborCount` is in
        # the binary with no caller, and the Pit quest's room allows all four doors.
        if max(_deg.values()) > 3:
            _deg4.append((_row["ID"], max(_deg.values())))
        # `CalculateSquares` / `CheckMultiSquares`: 2x2 blocks are rationed while
        # rooms are made; `CloseLoops` writes rooms directly and can add one.
        _num = len(_cells)
        _sq = sum(1 for (r, c) in _cells
                  if {(r + 1, c), (r, c + 1), (r + 1, c + 1)} <= _cells)
        if _sq > _num // 10 + 2:
            _big.append((_row["ID"], _sq, _num // 10 + 1))
        # and the map is one piece
        if len(_m.to_boss) != len(_m.rooms):
            _cut.append(_row["ID"])
check("rooms with four neighbours occur, nothing forbidding them", len(_deg4) > 0,
      f"{len(_deg4)} maps")
check("2x2 blocks stay inside maxSquares, but for what CloseLoops adds", not _big, f"{_big[:4]}")
check("a generated map is one connected piece", not _cut, f"{_cut[:4]}")

# the boss room is what `CouldBeFinishRoom` allows: never an articulation point,
# and either a dead end or a room with exactly two neighbours
_arts, _shape = [], []
for _seed in range(30):
    _rng = random.Random(2000 + _seed)
    for _row in _STRICT["Levels"][:6]:
        _m = RoomMap.generate(_row, _rng)
        _cells = {(r.row, r.col) for r in _m.rooms.values()}
        _boss = _m.rooms[_m.boss]
        _n = sum(((_boss.row + d[0], _boss.col + d[1]) in _cells) for d in _DIRS)
        if _n > 2:
            _shape.append((_row["ID"], _n))
        # cutting the boss room must not split the map, which is what
        # "not an articulation point" means
        _rest = _cells - {(_boss.row, _boss.col)}
        if _rest:
            _seen = {next(iter(_rest))}
            _q = collections.deque(_seen)
            while _q:
                _cur = _q.popleft()
                for _d in _DIRS:
                    _nb = (_cur[0] + _d[0], _cur[1] + _d[1])
                    if _nb in _rest and _nb not in _seen:
                        _seen.add(_nb)
                        _q.append(_nb)
            if len(_seen) != len(_rest):
                _arts.append(_row["ID"])
check("the boss room is a dead end or has two neighbours", not _shape, f"{_shape[:4]}")
check("the boss room is not an articulation point", not _arts, f"{_arts[:4]}")

# `PositionRooms` draws the finish and the start uniformly from the rooms that
# qualify. This used to check that the start was the furthest room from the
# boss, which is what the port did until `ChooseStartRoom` was read: it takes
# `RND.Element` of the rooms at least `d` from the finish, `d` counting down
# from `minFinishDistance = num / 6 + 2` until one qualifies.
from sim.mapgen import (MIN_PORTAL_DISTANCE, Generator, min_finish_distance,
                        portals_count, start_is_portal)


def _graph(m):
    """Door distances between every pair of rooms, and the articulation points.
    Secret rooms have no door and are left out."""
    _adj = {rid: list(m.doors(rid)) for rid in m.rooms if rid not in m.secret_rooms}
    _d = {}
    for _src in _adj:
        _out, _q = {_src: 0}, collections.deque([_src])
        while _q:
            _c = _q.popleft()
            for _n in _adj[_c]:
                if _n not in _out:
                    _out[_n] = _out[_c] + 1
                    _q.append(_n)
        _d[_src] = _out
    return _d, Generator(7, random.Random(0)).articulation_points(_adj)


_short, _start_far, _start_short, _below, _levels = [], [], 0, [], 0
for _seed in range(40):
    _rng = random.Random(3000 + _seed)
    for _row in _STRICT["Levels"]:
        _m = RoomMap.generate(_row, _rng)
        _d, _arts = _graph(_m)
        _need = min_finish_distance(len(_m.rooms) - len(_m.secret_rooms))
        # `ChooseFinishRoom`: the boss can see at least `minFinishDistance`
        if max(_d[_m.boss].values()) < _need:
            _short.append((_row["ID"], max(_d[_m.boss].values()), _need))
        # `ChooseStartRoom`: the start is at least the largest `d <= need` that
        # some eligible room clears, and is not always the furthest of them
        _eligible = [r for r in _d if r not in (_m.boss,) and r not in _arts]
        _best = max(_d[r][_m.boss] for r in _eligible)
        if _d[_m.start][_m.boss] < min(_need, _best):
            _below.append((_row["ID"], _d[_m.start][_m.boss], min(_need, _best)))
        _start_short += _d[_m.start][_m.boss] < _best
        _levels += 1
check("the boss room clears minFinishDistance = num / 6 + 2", not _short,
      f"{_short[:4]}")
check("the start clears the highest distance threshold any room can",
      not _below, f"{_below[:4]}")
check("the start is a draw, not the far end of the map",
      0.2 < _start_short / _levels < 1.0,
      f"short of the furthest eligible room on {_start_short} of {_levels} levels")

# `or eax, 5` in `ChooseStartRoom`: every level after the first opens in an item
# shop. The second half gives it teeth: the shop actually sells there.
_lv = [RoomMap.generate(_row, random.Random(17)) for _row in _STRICT["Levels"][:3]]
check("the start room is an item shop on every level but the first",
      [m.rooms[m.start].has("item_shop") for m in _lv] == [False, True, True]
      and all(m.rooms[m.start].kind == "start" for m in _lv))
_sh = RunState.new(_STRICT, seed=5)
_sh.next_level()
_acts = {a[0] for a in _sh.legal_actions()}
check("and the shop is open the moment the level starts",
      _sh.level == 2 and _sh.rooms.rooms[_sh.room].has("item_shop")
      and "reroll" in _acts and _sh.room_gold("start") == 0.0,
      f"level {_sh.level}, actions {sorted(_acts)}")

# -- portals ----------------------------------------------------------------
# `C_Rooms.Generate` sets `portalsCount = num / 7 + 1` and `minPortalDistance =
# 3`; `ChoosePortals` places them on spread-out dead ends, adds one central
# room, undoes the lot if fewer than two land, and makes the start a portal on
# levels 5 and 9.
_counts, _close, _bad_room, _forced, _unforced = collections.Counter(), [], [], [], []
for _seed in range(40):
    _rng = random.Random(4000 + _seed)
    for _row in _STRICT["Levels"]:
        _m = RoomMap.generate(_row, _rng)
        _d, _ = _graph(_m)
        _p = [p for p in _m.portals if p not in _m.secret_rooms]
        _counts[len(_p)] += 1
        _num = len(_m.rooms) - len(_m.secret_rooms)
        _most = (max(portals_count(_num), 2) if _m.secret_rooms else portals_count(_num)) + 1
        if _p and not (2 <= len(_p) <= _most):
            _bad_room.append((_row["ID"], "count", len(_p)))
        if _m.boss in _p:
            _bad_room.append((_row["ID"], "boss"))
        for _i, _a in enumerate(_p):
            for _b in _p[_i + 1:]:
                if _d[_a][_b] < MIN_PORTAL_DISTANCE:
                    _close.append((_row["ID"], _a, _b, _d[_a][_b]))
        if _p and start_is_portal(_row["ID"]) != (_m.start in _p):
            (_forced if start_is_portal(_row["ID"]) else _unforced).append(_row["ID"])
check("every generated level has none (the step undone) or between 2 and "
      "portalsCount + 1 portals, none on the boss", not _bad_room,
      f"{dict(sorted(_counts.items()))} over 480 levels, {_bad_room[:4]}")
check("portals are at least minPortalDistance apart", not _close, f"{_close[:4]}")
check("the start is a portal on levels 5 and 9 and on no other",
      not _forced and not _unforced, f"missing {_forced[:4]}, extra {_unforced[:4]}")

# A teleport: free, legal only from a portal, only to a portal on the map, and
# arriving is the same as walking in.
from sim.run import UNEXPLORED as _UNEXPLORED, UNKNOWN

def _on_portal(seed):
    """Seed `seed`'s first level, standing on a cleared portal that is not the
    start, with another portal still unrevealed. Deterministic in `seed`."""
    _s = RunState.new(_STRICT, seed=seed)
    _m = _s.rooms
    _src = next((p for p in _m.portals if p != _m.start), None)
    if _src is None:
        return None
    _s.room = _src
    _m.set_current(_src)
    _m.rooms[_src].cleared = True
    _dst = next(p for p in _m.portals if p != _src)
    if _m.rooms[_dst].state != UNKNOWN or _dst in _m.doors(_src):
        return None
    return _s, _src, _dst


# the first seed whose teleport fight is won, so the checks after it run on a
# squad that is still standing
for _seed in range(200):
    _tp = _on_portal(_seed)
    if _tp is None:
        continue
    _tp[0].rooms.rooms[_tp[2]].state = _UNEXPLORED
    _tp[0].rooms._refresh_known()
    if _tp[0].apply(("teleport", _tp[2])).get("won"):
        break
_s, _src, _dst = _on_portal(_seed)
check("an unrevealed portal is not a teleport target",
      ("teleport", _dst) not in _s.legal_actions())
_s.rooms.rooms[_dst].state = _UNEXPLORED
_s.rooms._refresh_known()
check("a revealed one is, without having been visited",
      ("teleport", _dst) in _s.legal_actions() and not _s.rooms.rooms[_dst].cleared)
_plain = next(r for r in _s.rooms.rooms if r not in _s.rooms.portals)
check("a room that is not a portal teleports nowhere",
      _s.rooms.teleports(_plain) == [])
_food, _left = _s.food.amount, _s.food.moves_left
_res = _s.apply(("teleport", _dst))
check("a teleport spends no food and no move",
      _s.food.amount == _food and _s.food.moves_left == _left and "food" not in _res,
      f"food {_food} -> {_s.food.amount}, moves {_left} -> {_s.food.moves_left}")
check("teleporting into a room nobody has entered fights it",
      "won" in _res and _s.room == _dst, f"{_res}")
check("and reveals its doors the way walking in does",
      all(_s.rooms.rooms[n].state != UNKNOWN for n in _s.rooms.doors(_dst)))
_s.food.amount, _s.food.moves_left = 0.0, 0
_acts = _s.legal_actions()
check("a starving squad on a portal can still teleport",
      not any(a[0] == "move" for a in _acts)
      and any(a[0] == "teleport" for a in _acts), f"{_acts}")
# with every room cleared and nothing to buy, a teleport leads nowhere
for _r in _s.rooms.rooms.values():
    _r.cleared = True
_s.squad = _s.squad[:1]
_s.gold = 0.0
check("only teleports into cleared rooms is stranded", _s.stranded(),
      f"{_s.legal_actions()}")
_s.rooms.rooms[_src].cleared = False
check("one into a room nobody has cleared is not", not _s.stranded())

# adjacency is symmetric on a generated map too
check("generated adjacency is symmetric",
      all(a in _m.neighbours(b) for a in _m.rooms for b in _m.neighbours(a)))

# -- fog of war ------------------------------------------------------------
# `C_Rooms.SetCurrent` sets the room being left to `EXPLORED`, the room being
# entered to `CURRENT`, and every door neighbour still at `UNKNOWN` to
# `UNEXPLORED`. These check that it does, and that the observation is built on
# it rather than on the whole map.
from sim.run import CURRENT, EXPLORED, UNEXPLORED, UNKNOWN

_fs = RunState.new(_STRICT, seed=7)
_fm = _fs.rooms
check("a level starts mostly hidden",
      len(_fm.known()) < len(_fm.rooms),
      f"{len(_fm.known())} of {len(_fm.rooms)} rooms on the map")
check("the start room is the only CURRENT room",
      [r for r in _fm.rooms.values() if r.state == CURRENT]
      == [_fm.rooms[_fm.start]])
check("the reveal is exactly the start room's door neighbours",
      {rid for rid in _fm.known() if rid != _fm.start}
      == set(_fm._ortho[_fm.start]),
      f"revealed {sorted(set(_fm.known()) - {_fm.start})}, "
      f"doors {sorted(_fm._ortho[_fm.start])}")

# walking uncovers more of the level, and never uncovers less
_seen_counts, _regressed = [len(_fm.known())], []
_before = {rid: r.state for rid, r in _fm.rooms.items()}
for _ in range(40):
    _moves = [a for a in _fs.legal_actions() if a[0] == "move"]
    if not _moves or _fs.finished:
        break
    _lvl = _fs.level
    _fs.apply(min(_moves, key=lambda a: not _fs.rooms.rooms[a[1]].cleared))
    if _fs.level != _lvl:            # a new level starts its own fog
        break
    for _rid, _st in _before.items():
        if _fs.rooms.rooms[_rid].state == UNKNOWN and _st != UNKNOWN:
            _regressed.append(_rid)
    _before = {rid: r.state for rid, r in _fs.rooms.rooms.items()}
    _seen_counts.append(len(_fs.rooms.known()))
check("walking uncovers more of the level",
      _seen_counts[-1] > _seen_counts[0],
      f"{_seen_counts[0]} -> {_seen_counts[-1]} rooms")
check("a revealed room is never hidden again", not _regressed, f"{_regressed[:4]}")

# the reveal follows doors, not portals. The shipped fixed map is the only map
# with portals in it, so it is the only place this can be checked at all.
_pm = RoomMap.from_table(_STRICT["Rooms"])
_p0 = _pm.portals[0]
_pm.set_current(_p0)
check("standing on a portal does not reveal the portals it links to",
      all(_pm.rooms[_p].state == UNKNOWN
          for _p in _pm.portals if _p != _p0 and _p not in _pm._ortho[_p0]),
      f"portals {_pm.portals}, "
      f"states {[_pm.rooms[_p].state for _p in _pm.portals]}")
check("but the portals it links to stay one step away in the distance graph",
      set(_pm.portals) - {_p0} <= set(_pm.neighbours(_p0)))
check("and they are not teleport targets until they are on the map",
      _pm.teleports(_p0) == [p for p in _pm.portals
                             if p != _p0 and _pm.rooms[p].state != UNKNOWN])

# `known_to_boss` is the fair distance, and it is empty until the boss is found
_fb = RunState.new(_STRICT, seed=3).rooms
check("the distance to the boss is unavailable until the boss is found",
      not _fb.boss_found() and _fb.known_to_boss == {},
      f"boss_found={_fb.boss_found()}, {len(_fb.known_to_boss)} distances")
for _r in _fb.rooms.values():         # reveal the whole level by hand
    _r.state = EXPLORED
_fb._refresh_known()
check("with the whole level revealed it agrees with the true distance",
      _fb.known_to_boss == _fb.to_boss,
      f"{len(_fb.known_to_boss)} of {len(_fb.to_boss)}")

# `C_BossVisionMutation.OnNewLevel`, mutation 188
_bv = RunState.new(_STRICT, seed=5).rooms
check("BossVision puts the boss on the map", _bv.reveal_boss() and _bv.boss_found())
check("BossVision is worth nothing once the boss is already found",
      not _bv.reveal_boss())

# and the observation is built on what has been revealed. Rewriting every room
# the squad cannot see must not move a single number in the encoding: that is
# the whole claim, and it is what the old `to_boss` and `len(rooms)` features
# failed. The second half gives the check teeth by showing a *visible* room
# still moves it.
from rl.env import DespotRunEnv

_leaks, _blind, _rewritten, _tested = [], [], 0, 0
for _seed in range(12):
    _env = DespotRunEnv(tables=_STRICT, seed=_seed)
    _env.reset(seed=_seed)
    # a few points along a run, not only the first room of the first level
    for _hop in range(6):
        _hidden = [r for r in _env.state.rooms.rooms.values() if r.state == UNKNOWN]
        if _hidden:
            _tested += 1
            _rewritten += len(_hidden)
            _o1 = _env._encode(_env.state).copy()
            _was = [(r.kind, r.cleared) for r in _hidden]
            for _r in _hidden:
                _r.kind = "boss" if _r.kind != "boss" else "fight"
                _r.cleared = not _r.cleared
            # and every hidden room swaps whether it is a portal, which a slot
            # order over all of the level's portals would give away
            _rm = _env.state.rooms
            _portals_were = list(_rm.portals)
            _rm.portals = sorted(set(_rm.portals) ^ {r.id for r in _hidden})
            _rm._portal_set = frozenset(_rm.portals)
            if (_o1 != _env._encode(_env.state)).any():
                _leaks.append((_seed, _hop))
            _rm.portals = _portals_were
            _rm._portal_set = frozenset(_portals_were)
            for _r, (_k, _c) in zip(_hidden, _was):
                _r.kind, _r.cleared = _k, _c
        _moves = [a for a in _env.state.legal_actions() if a[0] == "move"]
        if not _moves or _env.state.finished:
            break
        _env.state.apply(_moves[0])
check("the observation ignores rooms the squad has not seen", not _leaks,
      f"{_tested} states, {_rewritten} hidden rooms rewritten, leaked at {_leaks[:4]}")

# and the same rewrite on a room the squad *can* see does move it, which is what
# gives the check above its teeth
_env = DespotRunEnv(tables=_STRICT, seed=0)
_env.reset(seed=0)
_o2 = _env._encode(_env.state).copy()
_visible = [r for r in _env.state.rooms.rooms.values()
            if r.state == UNEXPLORED and r.id in _env.state.rooms._ortho[_env.state.room]]
for _r in _visible:
    _r.kind = "food_shop" if _r.kind != "food_shop" else "item_shop"
_o3 = _env._encode(_env.state)
check("the observation does follow a room the squad can see",
      bool(_visible) and (_o2 != _o3).any(),
      f"{len(_visible)} visible neighbours rewritten, "
      f"{int((_o2 != _o3).sum())} features moved")
# and the portal half of the rewrite has teeth of its own: making a visible
# door neighbour a portal moves it, through the neighbour's portal bit and the
# teleport slot it now fills
_rm = _env.state.rooms
_was = list(_rm.portals)
_rm.portals = sorted(set(_rm.portals) ^ {r.id for r in _visible})
_rm._portal_set = frozenset(_rm.portals)
_rm._refresh_known()
_o4 = _env._encode(_env.state)
check("and whether a room it can see is a portal",
      bool(_visible) and (_o3 != _o4).any(), f"{int((_o3 != _o4).sum())} features moved")
_rm.portals, _rm._portal_set = _was, frozenset(_was)

# and the level's food supply is now the row's own expression, because the map
# really does hold `FoodShops` food shops
_stf = RunState.new(_STRICT, seed=11)
_row1 = _stf.level_row
check("a food shop's budget is TotalFood / FoodShops",
      _stf.food_shop_budget == _row1["TotalFood"] / _row1["FoodShops"],
      f"{_stf.food_shop_budget}")

# -- wounds carry from fight to fight ----------------------------------------
# In Default nothing heals a unit between fights (`C_Unit.BeforeFight` restores
# health only in KingOfTheHill and an Arcade boss room), and a level or an item
# rescales health as `totalMaxHealth * ratio`. These check the share is carried,
# kept, and actually handed to the next fight.
import sim.run as _sim_run
from sim.run import Human as _Hum

_starts = []


class _ProbeBattle(_sim_run.Battle):
    """Record what each player unit starts a fight with."""

    def __init__(self, grid, agents, *a, **kw):
        _starts.append([(ag.hp, ag.max_hp) for ag in agents if ag.team == 0])
        super().__init__(grid, agents, *a, **kw)


_real_battle = _sim_run.Battle
_sim_run.Battle = _ProbeBattle
try:
    _sw = RunState.new(_STRICT, seed=13)
    _hurt_seen = None
    for _ in range(30):
        _moves = [a for a in _sw.legal_actions() if a[0] == "move"
                  and not _sw.rooms.rooms[a[1]].cleared]
        if not _moves or _sw.finished:
            break
        _sw.apply(_moves[0])
        if any(h.hp < 1.0 for h in _sw.squad):
            _hurt_seen = [h.hp for h in _sw.squad]
            break
    check("a fight leaves its wounds on the squad",
          _hurt_seen is not None and all(0.0 < x <= 1.0 for x in _hurt_seen),
          f"{_hurt_seen}")
    _carried = [h.hp for h in _sw.squad]
    _starts.clear()
    _next = [a for a in _sw.legal_actions() if a[0] == "move"
             and not _sw.rooms.rooms[a[1]].cleared]
    if _next:
        _sw.apply(_next[0])
    _first = _starts[0] if _starts else []
    check("and the next fight starts with them",
          bool(_first) and all(abs(hp - mx * c) < 1e-3
                               for (hp, mx), c in zip(_first, _carried)),
          f"carried {[round(c, 3) for c in _carried]}, "
          f"started {[round(hp / mx, 3) for hp, mx in _first]}")
finally:
    _sim_run.Battle = _real_battle

# a level and an item both keep the share; a bought human is whole
_sk = RunState.new(_STRICT, seed=2)
_sk.squad[0].hp = 0.5
_sk.gain_experience(10_000.0, targets=[_sk.squad[0]])
check("a level-up keeps the share of health", _sk.squad[0].level > 1
      and _sk.squad[0].hp == 0.5, f"level {_sk.squad[0].level}, hp {_sk.squad[0].hp}")
check("a new human arrives at full health", _Hum(item=None).hp == 1.0)
# the pit takes the most wounded
_sk.squad[1].hp = 0.1
_before_ids = [id(h) for h in _sk.squad]
_wounded = id(_sk.squad[1])
_sk.apply(("sacrifice", None))
check("the pit takes the most wounded human",
      _wounded not in {id(h) for h in _sk.squad} and len(_sk.squad) == len(_before_ids) - 1)
# carry_hp off is the old sim: everyone whole after every fight
_so = RunState.new(_STRICT, seed=13)
_so.carry_hp = False
for _ in range(30):
    _moves = [a for a in _so.legal_actions() if a[0] == "move"
              and not _so.rooms.rooms[a[1]].cleared]
    if not _moves or _so.finished:
        break
    _so.apply(_moves[0])
check("with carry_hp off every unit stays whole", all(h.hp == 1.0 for h in _so.squad))

# Mutation 356, `FoodPackHeal`: buying food heals `cost * koefficient` percent
_sf = RunState.new(_STRICT, seed=11)
_fp = next(m for m in _STRICT["SimpleMutations"] if m["Name"] == "FoodPackHeal")
_sf.mutations.append(_fp)
_shopf = next(r for r in _sf.rooms.rooms.values() if r.kind == "food_shop")
_sf.room = _shopf.id
_shopf.cleared = True
_sf.ensure_stock(_shopf)
_sf.gold = 100.0
for _h in _sf.squad:
    _h.hp = 0.5
_sf.apply(("buy_food", 1))
_cost1 = _sf.food_packs[1][1]
check("FoodPackHeal heals the squad by what the pack cost",
      all(abs(h.hp - (0.5 + _cost1 / 100.0)) < 1e-9 for h in _sf.squad),
      f"pack cost {_cost1}, hp {[h.hp for h in _sf.squad]}")

# -- the boss room, the pipe, and consumables ---------------------------------
from sim.run import (CONSUMABLE_SHELF as _SHELF, CONSUMABLE_SLOTS as _SLOTS,
                     Consumable as _Cons, consumable_family as _fam)

_cons_rows = {c["ID"]: c for c in _STRICT["Consumables"]}


def _won_boss(seed, level=1):
    """A run standing in a boss room it has just won."""
    s = RunState.new(_STRICT, seed=seed)
    if level > 1:
        s.level = level
        s.rooms = RoomMap.generate(s.level_row, s.rng)
    s.room = s.rooms.boss
    s.rooms.set_current(s.room)
    s.rooms.rooms[s.room].cleared = True
    s.win_level()
    return s


_bw = _won_boss(31)
check("beating the boss does not change the level", _bw.level == 1 and _bw.level_won
      and ("descend", None) in _bw.legal_actions())
_bw.apply(("descend", None))
check("the pipe does", _bw.level == 2 and not _bw.level_won)
_bl = _won_boss(32, level=len(_STRICT["Levels"]))
check("the last boss ends the run, won", _bl.finished and _bl.won and not _bl.level_won)

_bs = _won_boss(33)
_bs.ensure_stock(_bs.rooms.rooms[_bs.room])
_shelf_c = _bs.rooms.rooms[_bs.room].consumable_offer
_lvl1 = {r["Consumable"] for r in _STRICT["ConsumablesByLevel"] if r["Level"] == 1}
check("a boss room shows three consumables from its level's list, none twice",
      len(_shelf_c) == _SHELF and {c["ID"] for c in _shelf_c} <= _lvl1
      and len({c["ID"] for c in _shelf_c}) == _SHELF, f"{[c['Name'] for c in _shelf_c]}")
_g0 = _bs.gold
while any(a[0] == "take_consumable" for a in _bs.legal_actions()):
    _bs.apply(next(a for a in _bs.legal_actions() if a[0] == "take_consumable"))
check("they are free, and the run carries two", len(_bs.consumables) == _SLOTS
      and _bs.gold == _g0, f"{len(_bs.consumables)} carried, gold {_g0} -> {_bs.gold}")
_bs.apply(("sell_consumable", 0))
check("selling one pays SellCost", _bs.gold == _g0 + _bs.consumable_sell_price
      and _bs.consumable_sell_price == 5.0 and len(_bs.consumables) == _SLOTS - 1)
# what the run carries is never on the next shelf
_bs.rooms.rooms[_bs.room].consumable_offer = None
_carried_ids = {c.row["ID"] for c in _bs.consumables}
_again = 0
for _ in range(30):
    _bs.rooms.rooms[_bs.room].consumable_offer = None
    _bs.ensure_stock(_bs.rooms.rooms[_bs.room])
    _again += sum(1 for c in _bs.rooms.rooms[_bs.room].consumable_offer if c["ID"] in _carried_ids)
check("nothing the run carries is on a shelf", _again == 0)

# The long-run reward: `C_Levels.WinLevel` on level 4 sets a persistent flag,
# and the next run's level-1 `C_Rooms.Generate` takes it and makes the start
# room `Start | ConsumableShop`, two slots wide.
_lr = RunState.new(_STRICT, seed=34, long_run_reward=True)
_lr_start = _lr.rooms.rooms[_lr.rooms.start]
_lr_takes = [a for a in _lr.legal_actions() if a[0] == "take_consumable"]
check("the long-run reward opens level 1 in a two-slot consumable shop",
      _lr_start.has("consumable_shop") and _lr.room == _lr.rooms.start
      and _lr_takes == [("take_consumable", 0), ("take_consumable", 1)]
      and {c["ID"] for c in _lr_start.consumable_offer} <= _lvl1, f"{_lr_takes}")
_lr.apply(("take_consumable", 1))
check("and what it shows is free to take", len(_lr.consumables) == 1
      and _lr_start.consumable_offer[1] is None)
_plain = RunState.new(_STRICT, seed=34)
check("a run without it opens with no shop and the same map",
      not any(a[0] == "take_consumable" for a in _plain.legal_actions())
      and not _plain.rooms.rooms[_plain.rooms.start].has("consumable_shop")
      and set(_plain.rooms.rooms) == set(_lr.rooms.rooms))
_crazy = RunState.new(_STRICT, seed=34, chip="crazy", long_run_reward=True)
check("the crazy chip leaves the flag for a later run",
      not _crazy.long_run_reward_used
      and not _crazy.rooms.rooms[_crazy.rooms.start].has("consumable_shop"))
_lr.level = 2
_lr.generate_level()
check("only level 1 gets it", not _lr.rooms.rooms[_lr.rooms.start].has("consumable_shop"))
_w3, _w4 = _won_boss(35, level=3), _won_boss(35, level=4)
check("winning level 4 sets the flag for the next run, level 3 does not",
      _w4.long_run_reward_earned and not _w3.long_run_reward_earned)
from rl.env import DespotRunEnv as _Env
_ce = _Env(tables=_STRICT, long_run_reward="carry", quests=False, dialogs=False)
_ce.reset(seed=36)
_c0 = _ce.state.long_run_reward
_ce.state.long_run_reward_earned = True
_ce.reset(seed=37)
_c1 = _ce.state.long_run_reward
_ce.reset(seed=38)
check("the env carries it to the next episode only, the way the save does",
      not _c0 and _c1 and not _ce.state.long_run_reward)


def _give(s, cid):
    s.consumables = [_Cons(row=_cons_rows[cid], charges=int(_cons_rows[cid]["Count"]))]


# heals: the potion makes the most wounded whole, the scroll gives 30% to all
_hs = RunState.new(_STRICT, seed=5)
for _h, _v in zip(_hs.squad, (0.2, 0.6, 0.9, 1.0)):
    _h.hp = _v
_give(_hs, 1)
_hs.apply(("use_consumable", 0))
check("a Heal potion makes the most wounded unit whole",
      [h.hp for h in _hs.squad][:4] == [1.0, 0.6, 0.9, 1.0]
      and _hs.consumables[0].charges == _cons_rows[1]["Count"] - 1)
_give(_hs, 2)
_hs.apply(("use_consumable", 0))
check("a Heal scroll gives every unit 30%",
      all(abs(a - b) < 1e-9 for a, b in zip([h.hp for h in _hs.squad][:4], [1.0, 0.9, 1.0, 1.0])),
      f"{[h.hp for h in _hs.squad]}")

# a cleaner wins the next room it is carried into, with no fight and its experience
_built = []


class _CountBattle(_sim_run.Battle):
    def __init__(self, *a, **kw):
        _built.append(1)
        super().__init__(*a, **kw)


_sim_run.Battle = _CountBattle
try:
    _cs = RunState.new(_STRICT, seed=6)
    _give(_cs, 3)
    _cs.apply(("use_consumable", 0))
    _tgt = next(a for a in _cs.legal_actions() if a[0] == "move"
                and not _cs.rooms.rooms[a[1]].cleared
                and _cs.rooms.rooms[a[1]].kind != "boss")
    _exp0 = sum(h.experience + 1000 * h.level for h in _cs.squad)
    _built.clear()
    _r = _cs.apply(_tgt)
    check("a RoomCleaner wins the next room without a fight",
          _r.get("cleaned") and _cs.rooms.rooms[_tgt[1]].cleared and not _built
          and sum(h.experience + 1000 * h.level for h in _cs.squad) > _exp0, f"{_r}")
finally:
    _sim_run.Battle = _real_battle

# reserves: three Novices join for good; an ally fights the next fight and goes
_rs = RunState.new(_STRICT, seed=7)
_n0 = len(_rs.squad)
_give(_rs, 4)
_rs.apply(("use_consumable", 0))
check("a Reserve of Novices adds three humans", len(_rs.squad) == _n0 + 3
      and all(h.item is None for h in _rs.squad[_n0:]))
_starts.clear()
_sim_run.Battle = _ProbeBattle
try:
    _ra = RunState.new(_STRICT, seed=7)
    _give(_ra, 5)
    _ra.apply(("use_consumable", 0))
    _n1 = len(_ra.squad)
    _mv = next(a for a in _ra.legal_actions() if a[0] == "move"
               and not _ra.rooms.rooms[a[1]].cleared)
    _ra.apply(_mv)
finally:
    _sim_run.Battle = _real_battle
check("a summoned ally fights the next fight and does not join the squad",
      _starts and len(_starts[0]) == _n1 + 1 and len(_ra.squad) <= _n1
      and not _ra.armed.get("allies"), f"{len(_starts[0]) if _starts else 0} fielded")

# resurrection brings back the dead lying in this room
_rz = RunState.new(_STRICT, seed=8)
_dead = _rz.squad.pop()
_here = _rz.rooms.rooms[_rz.room]
_here.corpses.append(_dead)
_give(_rz, 8)
check("Resurrection is usable where corpses lie",
      ("use_consumable", 0) in _rz.legal_actions())
_rz.apply(("use_consumable", 0))
check("and brings them back", _dead in _rz.squad and not _here.corpses and _dead.hp == 1.0)

# teleport: a random room nobody has seen, no food spent
_tz = RunState.new(_STRICT, seed=9)
_hidden_before = {rid for rid, r in _tz.rooms.rooms.items() if r.state == UNKNOWN}
_give(_tz, 9)
_food0 = (_tz.food.amount, _tz.food.moves_left)
_tz.apply(("use_consumable", 0))
check("a Teleport lands in a room that was hidden, for no food",
      _tz.room in _hidden_before and (_tz.food.amount, _tz.food.moves_left) == _food0)

# AntiHunger lifts the hunger penalties for one fight
_az = RunState.new(_STRICT, seed=10)
_az.food.amount, _az.food.moves_left = 0.0, 0
_az.food.spend_move(_az.feed_cost)
check("a starving squad fights with its penalties", _az.food.damage_penalty > 0
      and _az.specs()[0].damage < _az.specs(no_hunger=True)[0].damage)
_give(_az, 11)
_az.apply(("use_consumable", 0))
check("AntiHunger waits for the next fight", _az.armed.get("anti_hunger"))

# The penalty cuts the total, flat bonuses included: the game's unit panel
# reads (243 + 30) * 0.7 at 30% hunger, not 243 * 0.7 + 30. HoboFury is +30.
_ho = RunState.new(_STRICT, seed=10)
_ho.gold, _ho.mutations = 0.0, [_hobo]
_ho.food.amount, _ho.food.moves_left = 0.0, 0
_ho.food.spend_move(_ho.feed_cost)
_whole, _cut = _ho.specs(no_hunger=True), _ho.specs()
_dm = 1.0 - _ho.food.damage_penalty / 100.0
check("hunger cuts a flat damage bonus with the rest", 0.0 < _dm < 1.0
      and all(abs(c.damage - w.damage * _dm) < 1e-9 for c, w in zip(_cut, _whole)),
      f"{_whole[0].damage} -> {_cut[0].damage} at -{_ho.food.damage_penalty}%")

# GetItemBack, 75% and on in every run: the item of a dead human goes to the
# stash, and from there to the next bare one.
from sim.run import Human as _HumanS
_gb = RunState.new(_STRICT, seed=11)
_back = sum(_gb.return_item(_HumanS(item="broadsword")) for _ in range(4000)) / 4000
check("GetItemBack returns a dead human's item 75% of the time",
      abs(_back - 0.75) < 0.03 and len(_gb.stash) == round(_back * 4000), f"{_back:.3f}")
check("a bare human and a companion leave nothing",
      not any(_gb.return_item(h) for _ in range(50)
              for h in (_HumanS(item=None), _HumanS(item=None, cls="Rat"))))


def _always_back(seed, items):
    """A run whose squad holds `items` and whose dead always leave theirs."""
    st = RunState.new(_STRICT, seed=seed)
    st.always_on = [{"Name": "GetItemBack", "Param1Name": "percent", "Param1Value": 100}]
    st.squad = [_HumanS(item=i) for i in items]
    return st


_sb = _always_back(12, ["broadsword", "broadsword", "guts-sword"])
_sb.squad[2].hp = 0.5                                    # the one to be sacrificed
_sb.apply(("sacrifice", None))
check("a sacrificed human's item waits in the stash while nobody is bare",
      [s.name for s in _sb.stash] == ["guts-sword"]
      and [h.item for h in _sb.squad] == ["broadsword"] * 2, f"{_sb.stash}")
_sb.squad.append(_HumanS(item=None))
_sb.hand_out_stash()
check("and goes to the next bare human", not _sb.stash and _sb.squad[-1].item == "guts-sword")

_sh = _always_back(13, [None, "broadsword"])
for _n in ("broadsword", "guts-sword"):
    _sh.return_item(_HumanS(item=_n))
_sh.hand_out_stash()
_best = max(("broadsword", "guts-sword"), key=lambda n: _sh.item_power(n, 1))
check("the larger Power gain is handed out first, and an armed human keeps its item",
      _sh.squad[0].item == _best and _sh.squad[1].item == "broadsword" and len(_sh.stash) == 1)

# A revived human has its item, so the copy in the stash goes; handed on
# already, it costs half the item's price.
_rv = _always_back(14, ["broadsword"])
_d1, _d2 = _HumanS(item="guts-sword"), _HumanS(item="guts-sword")
_rv.return_item(_d1)
_rv.revive(_d1)
check("a revival takes the returned item back out of the stash",
      not _rv.stash and _d1 in _rv.squad and _d1.item == "guts-sword" and not _d1.item_returned)
_rv.return_item(_d2)
_rv.squad.append(_HumanS(item=None))
_rv.hand_out_stash()
_rv.gold = 100.0
_rv.revive(_d2)
check("or half its cost once somebody else holds it",
      _rv.gold == 100.0 - round(0.5 * _rv.item_cost("guts-sword")), f"{_rv.gold}")

# An item only goes to a human holding nothing (`C_Items.GiveItem`). Bought or
# given while everybody is armed, it waits in the stash.
def _armed_shop(seed, items, gold, offer):
    st = _always_back(seed, items)
    room = next(r for r in st.rooms.rooms.values() if r.has("item_shop"))
    st.room, room.cleared = room.id, True
    st.ensure_stock(room)
    st.gold, st.offer = gold, list(offer)
    return st


_ns = _armed_shop(16, ["broadsword", "broadsword"], 500.0, ["guts-sword", "stone-sword"])
_price = _ns.slot_cost(0)
check("nobody with an item can take another", _ns.best_item_target("guts-sword") is None)
_ns.apply(("buy_item", (1, 0)))
check("a purchase for an armed human is refused",
      _ns.gold == 500.0 and _ns.offer[1] == "stone-sword" and _ns.squad[0].item == "broadsword")
_ns.apply(("buy_item", (0, None)))
check("with everybody armed a bought item goes to the stash",
      [s.name for s in _ns.stash] == ["guts-sword"] and _ns.gold == 500.0 - _price
      and [h.item for h in _ns.squad] == ["broadsword", "broadsword"])
_ns.give_item("stone-sword")
check("and so does one a dialog gives", [s.name for s in _ns.stash] == ["guts-sword", "stone-sword"])
_ns.apply(("buy_human", None))
check("a bought human is handed one of them",
      len(_ns.squad) == 3 and _ns.squad[2].item == "guts-sword" and len(_ns.stash) == 1)

# The baseline buys the human an item is waiting for, or one it can also arm.
from rl.heuristic import heuristic_action as _ha

_hr = _armed_shop(17, ["broadsword", "broadsword"], 0.0, ["broadsword"])
_hr.gold = _hr.human_cost + _hr.slot_cost(0)
check("the heuristic buys a human it can arm as well",
      _ha(_hr) == ("buy_human", None) and _ha(_hr, recruit=False) != ("buy_human", None))
_hr.apply(("buy_human", None))
check("and then the item for it", _ha(_hr) == ("buy_item", (0, None)))
_hr = _armed_shop(17, ["broadsword", "broadsword"], 0.0, ["broadsword"])
_hr.gold = _hr.human_cost + _hr.slot_cost(0) - 1
check("but no human it cannot arm", _ha(_hr) != ("buy_human", None))
_hr.give_item("broadsword")
check("unless an item waits in the stash", _ha(_hr) == ("buy_human", None))

# In a fight: four of the five walk in wounded, and whoever falls leaves the
# item it held.
_fb = _always_back(15, ["broadsword"] * 5)
for _h in _fb.squad[1:]:
    _h.hp = 0.02
while not _fb.stash and not _fb.finished:
    _fb.apply(next((a for a in _fb.legal_actions() if a[0] == "move"
                    and not _fb.rooms.rooms[a[1]].cleared), _fb.legal_actions()[0]))
check("the dead of a fight leave their items to the stash",
      0 < len(_fb.squad) < 5 and len(_fb.stash) == 5 - len(_fb.squad),
      f"{len(_fb.stash)} in the stash, {len(_fb.squad)} alive")

# Reroll: a free new shelf in the shop the squad stands in
_rr = RunState.new(_STRICT, seed=2)
_rr.next_level()                      # level 2 opens in an item shop
_rr.ensure_stock(_rr.rooms.rooms[_rr.room])
_before_offer, _g1 = list(_rr.offer), _rr.gold
_give(_rr, 14)
_rr.apply(("use_consumable", 0))
check("a Reroll rolls the item shop for free",
      _rr.gold == _g1 and len(_rr.offer) == len(_before_offer), f"{_before_offer} -> {_rr.offer}")
check("every consumable but DamageAllEnemies has an effect",
      {c["Name"] for c in _STRICT["Consumables"] if _fam(c) == "unmodelled"}
      == {"DamageAllEnemies"})

# DejaVu: taken, it saves; a wipe while it is carried rewinds to the save
_dj = _won_boss(40)
_dj.ensure_stock(_dj.rooms.rooms[_dj.room])
_dj.rooms.rooms[_dj.room].consumable_offer = [_cons_rows[10]]
_dj.apply(("take_consumable", 0))
_dj_n, _dj_gold = len(_dj.squad), _dj.gold
_dj.squad = []
_rw = _dj.apply(("buy_human", None))
check("a wipe with a DejaVu carried rewinds to its save",
      _rw.get("dejavu") and not _dj.finished and len(_dj.squad) == _dj_n
      and _dj.gold == _dj_gold and not _dj.holds_dejavu(), f"{_rw}")
_dj.squad = []
_dj.apply(("buy_human", None))
check("and a second wipe ends the run", _dj.finished and not _dj.won)

# -- layouts: the pack chooses the room ------------------------------------------
from sim.data import parse_room_layouts as _prl

_lay_by_id = {lay.id: lay for lay in _prl(_STRICT["RoomLayouts"])}
_lay_of = {r["Pack"]: r["Layout"] for r in _STRICT["LayoutsByPack"]}
_lay_bad = []
for _row in _STRICT["EnemyPacks"]:
    if _row["ID"] >= 1001:              # 1001 to 1011 are no Default level's
        continue
    _lid = _lay_of.get(_row["ID"])
    if _lid is None or not _lay_by_id[_lid].cells(_row.get("Zone") or "e1"):
        _lay_bad.append((_row["ID"], _row.get("Zone"), _lid))
check("every pack has a layout holding every zone its rows name", not _lay_bad,
      f"{_lay_bad[:4]}")
_lf = RunState.new(_STRICT, seed=3)
_lay_seen = []
for _ in range(8):
    _mv = [a for a in _lf.legal_actions() if a[0] == "move"
           and not _lf.rooms.rooms[a[1]].cleared]
    if not _mv or _lf.finished:
        break
    _lf.apply(_mv[0])
    _lay_seen.append((_lf._last_pack[0], _lf._last_layout))
check("a fight is fought in its pack's own layout",
      _lay_seen and all(_lay_of.get(p) == l for p, l in _lay_seen), f"{_lay_seen}")

# -- how a room is filled --------------------------------------------------------

_sty = {}
for _r in _STRICT["PacksByStyle"]:
    _sty.setdefault(_r["Style"], set()).add(_r["Pack"])
_sty_bad, _rooms_bad, _over, _fills, _styles_seen = [], [], [], [], set()
for _s in range(120):
    _rf = RunState.new(_STRICT, seed=_s, dialogs=False)
    _ls12 = _rf.level_styles
    _styles_seen.add(tuple(_ls12[l["ID"]] for l in _STRICT["Levels"]))
    if len(set(_ls12.values())) != len(_STRICT["Levels"]) or any(
            not l["MinStyleID"] <= _ls12[l["ID"]] <= l["MaxStyleID"]
            for l in _STRICT["Levels"]):
        _sty_bad.append((_s, _ls12))
    for _lv in (2, 6, 10):
        _rf.level = _lv
        for _kind in ("fight", "item_shop", "food_shop", "mutation", "boss"):
            _en = _rf.enemy_specs(_kind)
            _pid, _zn = _rf._last_pack
            if _pid not in _sty[_ls12[_lv]]:
                _rooms_bad.append((_s, _lv, _kind, _pid))
            _ly = _lay_by_id[_lay_of[_pid]]
            _over += [(_pid, z) for z in set(_zn)
                      if _zn.count(z) > len(_ly.places(z, _en[_zn.index(z)].size))]
            _fills.append(sum(u.power for u in _en) / _rf.room_power(_kind))
check("every level has one enemy style, from its own range, and no style comes twice",
      not _sty_bad and len(_styles_seen) > 20, f"{_sty_bad[:2]} {len(_styles_seen)} draws")
check("every room's pack is of the level's style", not _rooms_bad, f"{_rooms_bad[:4]}")
check("no zone gets more units than it has places", not _over, f"{_over[:4]}")
_fills.sort()
check("a room comes out near its own Power",
      0.9 < _fills[len(_fills) // 2] < 1.1
      and sum(0.7 < f < 1.4 for f in _fills) > 0.9 * len(_fills),
      f"median {_fills[len(_fills) // 2]:.2f}, "
      f"{sum(0.7 < f < 1.4 for f in _fills) / len(_fills):.0%} within 0.7 to 1.4")

# -- the level-entry dialogs ----------------------------------------------------
from sim.dialogs import Engine as _Engine, pool as _dpool, table as _dtable

_names = _dpool(_STRICT)
check("the Default pool is Game.Dialogs, all 46 in the table",
      len(_names) == 46 and all(n in _dtable() for n in _names), f"{len(_names)}")

# every pool dialog walks to its end under random choices
_bad_walk = []
for _n in _names:
    for _seed in range(6):
        _wd = RunState.new(_STRICT, seed=_seed)
        _wd.dialog = None
        _wd.gold = 40.0
        _eng = _Engine(_wd)
        if not _eng.can_start(_n):
            continue
        try:
            _wd.dialog = _eng.start(_n)
            _wd._settle_dialog()
            _wr = random.Random(_seed)
            for _ in range(60):
                if _wd.dialog is None:
                    break
                _wd.apply(_wr.choice(_wd.legal_actions()))
            if _wd.dialog is not None:
                _bad_walk.append((_n, "open"))
        except Exception as _ex:
            _bad_walk.append((_n, repr(_ex)[:60]))
check("every pool dialog runs to its end", not _bad_walk, f"{_bad_walk[:4]}")

# a run opens with one and every level change brings another, never twice
_dr = RunState.new(_STRICT, seed=4, dialogs=True)
_seen = [n for n in _names if n not in _dr.dialog_pool]
_dr.dialog = None
_dr.next_level()
_seen2 = [n for n in _names if n not in _dr.dialog_pool]
check("the run opens with a dialog and the next level brings another",
      len(_seen) == 1 and len(_seen2) == 2 and _seen[0] in _seen2, f"{_seen} -> {_seen2}")

# gates: `Stores` needs 5 gold to start, and its 5-gold purchase needs 5 gold
_dg = RunState.new(_STRICT, seed=1)
_dg.dialog = None
_dg.gold = 0.0
_eg = _Engine(_dg)
_closed_poor = _eg.can_start("Stores")
_dg.gold = 5.0
check("a dialog whose own gates fail does not start", not _closed_poor
      and _eg.can_start("Stores"))
_dg.dialog = _eg.start("Stores")
_dg._settle_dialog()
_dg.apply(("choose", 0))                       # the "Steam" door
_rich = list(_eg.legal(_dg.dialog))
_dg.gold = 4.0
_poor = list(_eg.legal(_dg.dialog))
check("a choice that costs more than the purse holds is not offered",
      0 in _rich and 0 not in _poor and 1 in _poor, f"5 gold: {_rich}, 4 gold: {_poor}")

# `OneHandBandit` defines `robotsGold` and tests it in the same node
check("a node's variables hold for its own gates", _eg.can_start("OneHandBandit"))

# `WheelOfFortune`'s first prize is mutation 4
_dw = RunState.new(_STRICT, seed=0)
_dw.dialog = None
_ew = _Engine(_dw)
_got = set()
for _seed in range(20):
    _dw.rng = random.Random(_seed)
    _dw.mutations = []
    _dw.dialog = _ew.start("WheelOfFortune")
    _dw._settle_dialog()
    _dw.apply(("choose", 1))                   # spin the wheel
    while _dw.dialog is not None:
        _dw.apply(("choose", _ew.legal(_dw.dialog)[0]))
    _got |= {m["ID"] for m in _dw.mutations}
check("GiveMutation hands over the mutation it names", _got == {4, 5}, f"{sorted(_got)}")

# an Ambush makes the room the squad stands in fight after all
_built.clear()
_sim_run.Battle = _CountBattle
try:
    _da = RunState.new(_STRICT, seed=2)
    _da.dialog = None
    _da.gold = 0.0
    _da.squad[0].item = "stone-sword"
    _ea = _Engine(_da)
    _da.dialog = _ea.start("GuidingStone")
    _da._settle_dialog()
    _da.apply(("choose", 1))                   # "Go left"
    while _da.dialog is not None:
        _da.apply(("choose", _ea.legal(_da.dialog)[0]))
finally:
    _sim_run.Battle = _real_battle
check("an Ambush makes the start room fight", _built and _da.gold >= 10.0,
      f"{len(_built)} battles, gold {_da.gold}")

# hunger model. `moves` is a list of thresholds on a `maxMoves` reserve, not an
# allowance per stage, and moving feeds the team rather than costing a move.
_f = Food.from_game(_STRICT["Game"])
check("maxMoves is moves[0]", _f.max_moves == _f.moves[0] == _f.moves_left,
      f"max {_f.max_moves}, moves {_f.moves}, left {_f.moves_left}")
check("food starts unhungry", _f.hunger_level == 0 and _f.damage_penalty == 0)

# with food in the larder, a move eats and spends no reserve
_before = _f.amount
check("a move with food in hand feeds instead of moving",
      _f.spend_move(5.0) == "fed" and _f.amount == _before - 5.0
      and _f.moves_left == _f.max_moves, f"amount {_f.amount}, left {_f.moves_left}")

# broke: the reserve drains and hunger is read off the thresholds [6, 3]
_f.amount = 0.0
_want = []
for _ in range(_f.max_moves):
    _f.spend_move(5.0)
    _want.append((_f.moves_left, _f.hunger_level))
check("hunger is derived from the reserve, not incremented",
      _want == [(5, 1), (4, 1), (3, 1), (2, 2), (1, 2), (0, 2)], f"{_want}")
check("hunger applies a damage penalty", _f.damage_penalty == 60, f"{_f.damage_penalty}%")
check("an empty reserve and an empty larder blocks moving",
      not _f.can_move(5.0) and _f.can_move(0.0), f"left {_f.moves_left}")

_f.amount = 20.0
check("food in the larder unblocks moving even at zero reserve", _f.can_move(5.0))
_f.spend_move(5.0)
check("eating restores the reserve and clears hunger in one step",
      _f.hunger_level == 0 and _f.moves_left == _f.max_moves)

# a soft-locked run is over, not merely stuck: the environment only charges its
# terminal penalty on `finished`, so a run that ends any other way is free.
_st9 = RunState.new(_STRICT, seed=17)
_st9.squad = _st9.squad[:1]
_st9.food.amount, _st9.food.moves_left = 0.0, 0
_st9.gold = 0.0
check("a soft-locked run has no legal action", not _st9.legal_actions())
# The invariant, over real play rather than a hand-built state: a run with no
# legal action must already be over. Only `finished` is charged the terminal
# penalty, so a run that stops any other way is cheaper than losing, and an
# agent trained long enough learns to aim for exactly that.
_stuck = []
for _s in range(12):
    _r = RunState.new(_STRICT, seed=500 + _s)
    for _ in range(200):
        _acts = _r.legal_actions()
        if not _acts:
            if not _r.finished:
                _stuck.append((_s, _r.level, len(_r.squad)))
            break
        _r.apply(_r.rng.choice(_acts))
        if _r.finished:
            break
check("a run with no legal action is already finished", not _stuck, f"{_stuck}")

# enemy budget grows with level
_st = RunState.new(_STRICT, seed=1)
_p1 = sum(s.power for s in _st.enemy_specs("fight"))
_st.level = 6
_p6 = sum(s.power for s in _st.enemy_specs("fight"))
check("enemy power scales with level", _p6 > _p1, f"L1 {_p1:.0f} -> L6 {_p6:.0f}")

# shops run out of stock
_st2 = RunState.new(_STRICT, seed=3)
_shop = next((r for r in _st2.rooms.rooms.values() if r.kind == "item_shop"), None)
if _shop is not None:
    _st2.room = _shop.id
    _shop.cleared = True          # `AfterFight` is what opens a shop
    _st2.gold = 9999
    _bought = 0
    while any(a[0] == "buy_item" for a in _st2.legal_actions()) and _bought < 50:
        _st2.apply(next(a for a in _st2.legal_actions() if a[0] == "buy_item"))
        _bought += 1
    check("item shops run out of stock", _bought == _st2.shop_quantity(),
          f"bought {_bought}, shop holds {_st2.shop_quantity()}")

# the food shop: packs, the stocking loop, and what a purchase costs
from sim.run import determine_quantities as _dq
from sim.run import food_packs as _packs

_sizes, _costs = _packs(_STRICT)
check("the food shop sells five packs", len(_sizes) == len(_costs) == 5,
      f"sizes {_sizes}, costs {_costs}")
# [food, gold], not [gold, food]: `C_FoodShop.Buy` spends index 1 and calls
# `AddFood` with index 0. Reading them the other way round would price a 7-food
# pack at 7 gold and hand over 2 food.
check("packs are [food, gold]", all(s > c for s, c in zip(_sizes, _costs))
      and _sizes == [7.0, 11.0, 37.0, 120.0, 250.0]
      and _costs == [2.0, 3.0, 9.0, 27.0, 55.0], f"{list(zip(_sizes, _costs))}")
check("the big packs are the better rate",
      [round(s / c, 2) for s, c in zip(_sizes, _costs)]
      == sorted(round(s / c, 2) for s, c in zip(_sizes, _costs)),
      f"{[round(s / c, 2) for s, c in zip(_sizes, _costs)]}")

# `DetermineQuantities` spends the budget on `costs`, so a shelf costs exactly
# the budget it was stocked to whenever the budget is reachable by the prices.
_q50 = _dq(_sizes, _costs, 50.0)
check("a 50-gold budget stocks the level-5 shelf", _q50 == [4, 2, 1, 1, 0],
      f"{_q50}")
check("the shelf is priced at its budget",
      sum(c * n for c, n in zip(_costs, _q50)) == 50.0
      and sum(s * n for s, n in zip(_sizes, _q50)) == 207.0, f"{_q50}")
# pack 0 is bought whether or not the budget covers it: it is what terminates
# the loop, and it is why a food shop is never empty.
check("pack 0 is stocked even below its price", _dq(_sizes, _costs, 1.0)
      == [1, 0, 0, 0, 0], f"{_dq(_sizes, _costs, 1.0)}")
check("a zero budget still stocks one pack", _dq(_sizes, _costs, 0.0) == [0] * 5
      and _dq(_sizes, _costs, 0.01) == [1, 0, 0, 0, 0])

_st10 = RunState.new(_STRICT, seed=5)
_st10.level = 5
_fs = next(r for r in _st10.rooms.rooms.values() if r.kind == "food_shop")
_st10.room, _st10.gold = _fs.id, 9999.0
_fs.cleared = True                # `AfterFight` is what opens a shop
_st10.food.amount = 0.0
_st10.ensure_stock(_fs)
_stocked = list(_fs.food_stock)
_g0, _f0 = _st10.gold, _st10.food.amount
_st10.apply(("buy_food", 2))
check("buying a pack charges its gold and adds its food",
      _st10.gold == _g0 - _costs[2] and _st10.food.amount == _f0 + _sizes[2]
      and _fs.food_stock[2] == _stocked[2] - 1,
      f"gold {_g0} -> {_st10.gold}, food {_f0} -> {_st10.food.amount}")

# a shop runs dry and stays dry: `C_FoodShop..ctor` is the only caller of
# `DetermineQuantities` in play, so leaving and coming back is not a restock.
_spent = 0
while any(a[0] == "buy_food" for a in _st10.legal_actions()) and _spent < 200:
    _st10.apply(next(a for a in _st10.legal_actions() if a[0] == "buy_food"))
    _spent += 1
check("a food shop runs out of stock", sum(_fs.food_stock) == 0
      and _spent == sum(_stocked) - 1, f"{_spent} buys, stock {_fs.food_stock}")
_st10.room = next(iter(_st10.rooms.neighbours(_fs.id)))
_st10.room = _fs.id
_st10.ensure_stock(_fs)
check("a sold-out food shop does not restock on re-entry",
      not any(a[0] == "buy_food" for a in _st10.legal_actions()),
      f"{_fs.food_stock}")

# a level hands out no food. `TotalFood` is the shops' gold budget, and
# `C_Levels.WinLevel` touches the larder nowhere.
_st11 = RunState.new(_STRICT, seed=6)
_st11.food.amount = 3.0
_st11.next_level()
check("a new level grants no free food",
      _st11.food.amount == 3.0 and _st11.level == 2, f"{_st11.food.amount}")

# -- quests ------------------------------------------------------------------
print("\n== quests ==")
import sim.quests as _Q
from sim.mapgen import DIRECTION_STEP as _STEP
from sim.run import UNKNOWN as _UNKNOWN
from sim.run import Human as _QH


def _quest_level(name, seed=0, squad=None):
    """A run put on level 2 with the quest `name`, standing in the start room."""
    st = RunState.new(_STRICT, seed=seed)
    st.level = {"Sci": 2, "Pit": 2, "Cube": 2, "Rat": 2, "Reaper": 6, "SecretRoom": 6,
                "Spider": 6, "Bot": 6, "Nurgle": 10, "Flight": 10, "Sword": 10}[name]
    draw = _Q.draw_quest
    _Q.draw_quest = lambda row, rng: name
    try:
        st.generate_level()
    finally:
        _Q.draw_quest = draw
    st.room = st.rooms.start
    st.rooms.set_current(st.room)
    st.rooms.rooms[st.room].cleared = True
    if squad is not None:
        st.squad = squad
    return st


def _walk_in(st, rid, talk=True):
    """Arrive in `rid` the way a move does, without the food or the adjacency.
    A dialog that opens is answered with its first choice each time, unless
    `talk` is off, which leaves it on screen."""
    res = {}
    st._arrive(rid, res)
    if talk:
        while st.quest_dialog is not None and st.legal_actions():
            st.apply(st.legal_actions()[0])
    return res


def _sides(rooms, rid):
    r = rooms[rid]
    taken = {(x.row, x.col) for x in rooms.values()}
    return {d for d, (dr, dc) in _STEP.items() if (r.row + dr, r.col + dc) in taken}


# The level's quest is drawn from its shortlist, and every name on it comes up.
_drawn = collections.Counter(RunState.new(_STRICT, seed=s).tables and
                             _Q.draw_quest(next(r for r in _STRICT["Levels"] if r["ID"] == 2),
                                           random.Random(s)) for s in range(400))
check("level 2 draws each of its four quests",
      set(_drawn) == {"Sci", "Pit", "Cube", "Rat"} and min(_drawn.values()) > 70, f"{dict(_drawn)}")
check("levels without a shortlist have no quest",
      all(_Q.draw_quest(r, random.Random(0)) is None for r in _STRICT["Levels"]
          if r["ID"] not in (2, 6, 10)))

# Placement: the quest room's doors, the extra rooms' shape, the path from the
# start, and no portal on any of them.
_bad = []
for _name in ("Sci", "Pit", "Cube", "Rat", "Reaper", "SecretRoom", "Spider", "Bot",
              "Nurgle", "Flight", "Sword"):
    _spec = _Q.quest_spec(_STRICT, _name)
    for _s in range(12):
        _st = _quest_level(_name, seed=_s)
        _rm = _st.rooms
        _qr = _rm.quest_room
        _sides_q = _sides(_rm.rooms, _qr)
        if not (_sides_q <= set(_spec.get("Doors") or [])
                and set(_spec.get("GuaranteedDoors") or []) <= _sides_q):
            _bad.append((_name, _s, "doors", _sides_q))
        if len(_rm.quest_extras) != int(_spec.get("ExtraRooms") or 0):
            _bad.append((_name, _s, "extras"))
        _dq = _rm._distances(_qr)
        for _x in _rm.quest_extras:
            if _dq[_x] <= 1 or len(_rm.doors(_x)) not in (1, 2):
                _bad.append((_name, _s, "extra shape", _x))
            if _name == "Flight":
                _xr, _qq = _rm.rooms[_x], _rm.rooms[_qr]
                if not (_xr.col < _qq.col and abs(_xr.row - _qq.row) <= 3):
                    _bad.append((_name, _s, "flight extra", _x))
        if any(_rm.is_portal(r) for r in [_qr] + _rm.quest_extras):
            _bad.append((_name, _s, "portal"))
        # a way in from the start past neither the boss nor an extra room
        _block = {_rm.boss, *_rm.quest_extras}
        _seen_q, _todo = {_rm.start}, [_rm.start]
        _reach = False
        while _todo:
            _p = _todo.pop()
            for _n in _rm.doors(_p):
                if _n == _qr:
                    _reach = True
                elif _n not in _seen_q and _n not in _block:
                    _seen_q.add(_n)
                    _todo.append(_n)
        if not _reach:
            _bad.append((_name, _s, "path"))
check("every quest's rooms sit where ChooseQuestRoom and ChooseQuestExtraRoom put them",
      not _bad, f"{_bad[:4]}")

# The economy: quest rooms carry no weight, a quest room pays nothing, an extra
# room pays the plain share (nothing on Flight and Bot) and fights its own pack.
_qc = _quest_level("Cube", seed=3)
_plain = sum(1 for r in _qc.rooms.rooms.values()
             if r.kind not in ("start", "quest", "quest_extra"))
check("quest rooms are left out of CalculatePower's weights",
      _qc.room_mult("quest") == 0.0 and _qc.room_mult("quest_extra") == 0.0)
_gold_x = _qc.room_gold("quest_extra")
_want_x = (float(_qc.level_row["GoldPerRoom"]) * (len(_qc.rooms.rooms) - 1)
           * float(_qc.level_row["DefaultMult"]) / _qc.level_weight)
check("a quest room pays nothing and an extra room the plain share",
      _qc.room_gold("quest") == 0.0 and abs(_gold_x - _want_x) < 1e-6, f"{_gold_x:.2f}")
check("Flight's and Bot's extra rooms pay nothing",
      _quest_level("Flight", seed=1).room_gold("quest_extra") == 0.0
      and _quest_level("Bot", seed=1).room_gold("quest_extra") == 0.0)
_cx = _qc.rooms.rooms[_qc.rooms.quest_extras[0]]
_ens, _lay = _qc.quest_enemies(_cx)
check("the extra room fights its own pack in its own layout",
      len(_ens) == 6 and all(e.name == "Dalek" for e in _ens) and _lay is not None
      and _lay.id == "cube-quest-extra", f"{len(_ens)} {_lay.id if _lay else None}")
check("the quest room has nothing to fight",
      _qc.quest_enemies(_qc.rooms.rooms[_qc.rooms.quest_room]) == ([], None))

# The fog: walking past an extra room does not reveal it; accepting does.
_qr_room = _qc.rooms.rooms[_qc.rooms.quest_room]
for _n in _qc.rooms.doors(_cx.id):
    _qc.rooms.set_current(_n)
check("walking next to an extra room leaves it off the map", _cx.state == _UNKNOWN)
_qc.room = _qc.rooms.doors(_cx.id)[0]
_qc.rooms.rooms[_qc.room].cleared = True
check("and its door does not let the squad in (CheckDirection wants it off Unknown)",
      ("move", _cx.id) not in _qc.legal_actions())
_qc.rooms.set_current(_qc.rooms.start)
_qc.room = _qc.rooms.start
_walk_in(_qc, _qc.rooms.quest_room)
check("the Cube quest is accepted in its room and reveals the extra room",
      _qc.quest.status == _Q.ACCEPTED and _cx.state != _UNKNOWN and _qc.quest_dialog is None,
      f"status {_qc.quest.status}")

# Cube, through: the part on a won extra room, then the choice.
_strong = [_QH(item="broadsword", level=5) for _ in range(6)]
_qc.squad = [dataclasses.replace(h) for h in _strong]
_walk_in(_qc, _cx.id)
check("winning the extra room hands over the cube part",
      _cx.cleared and _qc.quest.status == _Q.ACQUIRED and "cube-part" in _qc.quest.items,
      f"status {_qc.quest.status}")
_g0 = _qc.gold
_walk_in(_qc, _qc.rooms.quest_room, talk=False)
_opts = _qc.legal_actions()
check("back with the part, the quest room asks: tokens or the secret",
      _opts == [("choose", 0), ("choose", 1)], f"{_opts}")
_qc.apply(("choose", 0))
check("tokens pay outcome 1, 25 gold, and finish the quest",
      _qc.gold == _g0 + 25 and _qc.quest.status == _Q.FINISHED
      and "cube-part" not in _qc.quest.items, f"{_qc.gold - _g0}")
_walk_in(_qc, _qc.rooms.quest_room)
check("a finished Cube quest says nothing more", _qc.quest_dialog is None)

# Pit: five Novices and nobody else jump and the run ends; with someone else
# they jump and the Pit pays mutation 306; tokens are 30 gold.
_qp = _quest_level("Pit", seed=2, squad=[_QH(item=None) for _ in range(5)])
_walk_in(_qp, _qp.rooms.quest_room)
check("five Novices alone jump into the Pit and the run is lost",
      _qp.finished and not _qp.won and not _qp.squad)
_qp = _quest_level("Pit", seed=2,
                   squad=[_QH(item=None) for _ in range(5)] + [_QH(item="broadsword")])
_walk_in(_qp, _qp.rooms.quest_room, talk=False)
_opts = _qp.legal_actions()
_qp.apply(("choose", 0))
check("five Novices with company: letting them go buys mutation 306",
      _opts == [("choose", 0), ("choose", 1)] and len(_qp.squad) == 1
      and any(m.get("ID") == 306 for m in _qp.mutations)
      and _qp.quest.status == _Q.FINISHED, f"{len(_qp.squad)} left")
_qp = _quest_level("Pit", seed=2, squad=[_QH(item="broadsword") for _ in range(3)])
_g0 = _qp.gold
_walk_in(_qp, _qp.rooms.quest_room, talk=False)
_qp.apply(("choose", 1))
check("without five Novices, tokens thrown come back as 30 gold",
      _qp.gold == _g0 + 30 and _qp.quest.status == _Q.FINISHED, f"{_qp.gold - _g0}")
_qp = _quest_level("Pit", seed=2, squad=[_QH(item="broadsword") for _ in range(3)])
_walk_in(_qp, _qp.rooms.quest_room, talk=False)
_qp.apply(("choose", 0))
_walk_in(_qp, _qp.rooms.quest_room, talk=False)
check("going to look for Novices leaves the Pit waiting",
      _qp.quest.status == _Q.ACCEPTED and _qp.legal_actions() == [("choose", 0), ("choose", 1)])

# Sci: the lab's fight turns the weakest human into a level-1 Zombie, and the
# scientist pays for it alive.
_qs = _quest_level("Sci", seed=4, squad=[dataclasses.replace(h) for h in _strong]
                   + [_QH(item=None, level=1)])
_walk_in(_qs, _qs.rooms.quest_room)
_qs_ok = _qs.quest.status == _Q.ACCEPTED
_weak = _qs.squad[-1]
_walk_in(_qs, _qs.quest.extras[0])
_z = [h for h in _qs.squad if h.cls == "Zombie"]
check("the Sci lab turns the weakest human into a level-1 Zombie",
      _qs_ok and _qs.quest.status == _Q.ACQUIRED and len(_z) == 1 and _z[0].level == 1
      and all(h is not _weak for h in _qs.squad) and len(_qs.squad) == 7,
      f"{[(h.item, h.cls) for h in _qs.squad]}")
_g0 = _qs.gold
_walk_in(_qs, _qs.rooms.quest_room, talk=False)
_qs.apply(("choose", 1))
check("the scientist takes the Zombie and pays 25 gold",
      _qs.gold == _g0 + 25 and not any(h.cls for h in _qs.squad)
      and _qs.quest.status == _Q.FINISHED)
_qs = _quest_level("Sci", seed=4, squad=[dataclasses.replace(h) for h in _strong])
_walk_in(_qs, _qs.quest.extras[0])
_walk_in(_qs, _qs.rooms.quest_room)
_walk_in(_qs, _qs.quest.extras[0])
check("a lab won before the quest was accepted never gives a Zombie",
      _qs.quest.status == _Q.ACCEPTED and not any(h.cls for h in _qs.squad))
_qs = _quest_level("Sci", seed=4, squad=[_QH(item="broadsword", level=5)])
_walk_in(_qs, _qs.rooms.quest_room)
_walk_in(_qs, _qs.quest.extras[0])
check("alone, the squad gets a new Zombie instead",
      len(_qs.squad) == 2 and _qs.squad[1].cls == "Zombie" and _qs.quest.status == _Q.ACQUIRED)
_qs.squad = [h for h in _qs.squad if not h.cls]
_g0 = _qs.gold
_walk_in(_qs, _qs.rooms.quest_room)
check("with the Zombie dead, the scientist pays nothing",
      _qs.gold == _g0 and _qs.quest.status == _Q.FINISHED and _qs.quest_dialog is None)

# Rat: the flute on accepting, the Rat on the lab's win, the reward for it alive.
_qr = _quest_level("Rat", seed=5, squad=[dataclasses.replace(h) for h in _strong])
_walk_in(_qr, _qr.rooms.quest_room)
check("accepting the Rat quest hands over the flute",
      _qr.quest.status == _Q.ACCEPTED and "rat-flute" in _qr.quest.items)
_walk_in(_qr, _qr.quest.extras[0])
check("winning the Rat's room adds the Rat to the team",
      _qr.quest.status == _Q.ACQUIRED and sum(1 for h in _qr.squad if h.cls == "Rat") == 1)
_g0 = _qr.gold
_walk_in(_qr, _qr.rooms.quest_room, talk=False)
_opts = _qr.legal_actions()
_qr.apply(("choose", 1))
check("the trumpeter takes the Rat back and pays 25 gold",
      _opts == [("choose", 0), ("choose", 1)] and _qr.gold == _g0 + 25
      and not any(h.cls for h in _qr.squad) and _qr.quest.status == _Q.FINISHED
      and "rat-flute" not in _qr.quest.items)

# Level 6. The walks below are over rooms marked won, so what is checked is the
# quest and not whether a squad survives level-6 fights on the way.
def _calm(st):
    for _r in st.rooms.rooms.values():
        _r.cleared = True
    return st


# Reaper: the hater runs from the Reaper's room and from every arrival until
# his five moves are spent, then talks.
_qa = _calm(_quest_level("Reaper", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qa, _qa.rooms.quest_room)
_first = (_qa.quest.status, _qa.quest.moves, _qa.quest.hater_room)
_ran_ok = (_first[0] == _Q.ACCEPTED and _first[1] == 1 and _first[2] is not None
           and _first[2] in _qa.rooms.doors(_qa.rooms.quest_room))
for _ in range(10):
    if _qa.quest_dialog is not None or _qa.quest.hater_room is None:
        break
    _was = _qa.quest.hater_room
    _walk_in(_qa, _was, talk=False)
    if _qa.quest.hater_room not in (_was, None):
        _ran_ok = _ran_ok and _qa.quest.hater_room in _qa.rooms.doors(_was) \
            and _qa.quest.hater_room != _qa.prev_room and _qa.quest.hater_room != _qa.rooms.quest_room
check("the hater runs from the Reaper and from the squad, never back to either",
      _ran_ok, f"{_first}")
check("after five moves he stays and offers to pay",
      _qa.quest_dialog is not None and _qa.quest.moves <= 5
      and _qa.legal_actions() == [("choose", 0), ("choose", 1)], f"moves {_qa.quest.moves}")
_qa.apply(("choose", 1))
check("refusing his money is a fight the squad wins, and the quest is Acquired",
      _qa.quest.status == _Q.ACQUIRED and len(_qa.squad) == len(_strong))
_walk_in(_qa, _qa.rooms.quest_room)
check("the Reaper pays mutation 230 for him",
      _qa.quest.status == _Q.FINISHED and any(m.get("ID") == 230 for m in _qa.mutations))

# Spider: three leaflets, one per new room, then the monster pays.
_qd = _calm(_quest_level("Spider", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qd, _qd.rooms.quest_room)
_three = [r for r in _qd.rooms.rooms if r not in (_qd.rooms.quest_room, _qd.rooms.start)][:3]
_walk_in(_qd, _three[0])
_walk_in(_qd, _three[0])
_one = (_qd.quest.status, list(_qd.quest.posted))
for _r in _three[1:]:
    _walk_in(_qd, _r)
check("a leaflet goes up in each new room, the third finishing the round",
      _one == (_Q.ACCEPTED, [_three[0]]) and _qd.quest.status == _Q.ACQUIRED, f"{_one}")
_g0 = _qd.gold
_walk_in(_qd, _qd.rooms.quest_room, talk=False)
_qd.apply(("choose", 1))
check("the monster pays 50 gold for the leaflets",
      _qd.gold == _g0 + 50 and _qd.quest.status == _Q.FINISHED)

# Bot: the pay option needs the money; paid, the bot joins; beaten, it joins too.
_qb = _calm(_quest_level("Bot", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_qb.gold = 20.0
_walk_in(_qb, _qb.rooms.quest_room)
_walk_in(_qb, _qb.quest.bot_room, talk=False)
_rich = _qb.legal_actions()
_qb.apply(("choose", 1))
check("with 5 gold the bot can be paid, and it joins the team",
      _rich == [("choose", 0), ("choose", 1), ("choose", 2)] and _qb.gold == 15.0
      and [h.cls for h in _qb.squad if h.cls] == ["Bot"] and _qb.quest.status == _Q.ACQUIRED)
_g0 = _qb.gold
_walk_in(_qb, _qb.rooms.quest_room, talk=False)
_qb.apply(("choose", 1))
check("the gamer takes the bot back and pays 50 gold",
      _qb.gold == _g0 + 50 and not any(h.cls for h in _qb.squad) and _qb.quest.status == _Q.FINISHED)
_qb = _calm(_quest_level("Bot", seed=2, squad=[dataclasses.replace(h) for h in _strong]))
_qb.gold = 0.0
_walk_in(_qb, _qb.rooms.quest_room)
_walk_in(_qb, _qb.quest.bot_room, talk=False)
_poor = _qb.legal_actions()
_qb.apply(("choose", 0))
for _ in range(8):
    if _qb.quest.bot_room is None or _qb.quest.status == _Q.ACQUIRED:
        break
    _walk_in(_qb, _qb.quest.bot_room, talk=False)
check("broke, the bot is threatened, runs, is caught, fought and joins",
      _poor == [("choose", 0), ("choose", 2)] and _qb.quest.status == _Q.ACQUIRED
      and [h.cls for h in _qb.squad if h.cls] == ["Bot"] and _qb.quest.moves <= 3,
      f"{_poor} status {_qb.quest.status} moves {_qb.quest.moves}")

# Level 10. Nurgle: a leaf per enemy killed while Accepted, five for the reward,
# and an unfinished quest goes on into the next level from its Overrides.
_qn = _calm(_quest_level("Nurgle", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qn, _qn.rooms.quest_room)
_qn.quest.killed(_qn, 4)
_walk_in(_qn, _qn.rooms.quest_room, talk=False)
_short4 = _qn.quest_dialog is None and _qn.quest.status == _Q.ACCEPTED
_qn.quest.killed(_qn, 1)
_g0 = _qn.gold
_walk_in(_qn, _qn.rooms.quest_room, talk=False)
_qn.apply(("choose", 0))
check("Nurgle wants five dead enemies' leaves, and pays 35 gold for them",
      _short4 and _qn.gold == _g0 + 35 and _qn.quest.status == _Q.FINISHED
      and _qn.quest.leaves == 0)
_qn = _calm(_quest_level("Nurgle", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qn, _qn.rooms.quest_room)
_qn_q = _qn.quest
_qn.next_level()
_calm(_qn)
check("an unfinished Nurgle quest carries into the next level, in its second room",
      _qn.level == 11 and _qn.quest is _qn_q and _qn.quest.room is not None
      and _qn.quest.spec["RoomParams"]["room"]["Layout"] == "nurgle-quest-2")
_qn.quest.killed(_qn, 5)
_walk_in(_qn, _qn.quest.room, talk=False)
_qn.apply(("choose", 0))
_qn.next_level()
check("and is paid there, and goes no further", _qn_q.status == _Q.FINISHED and _qn.quest is None)

# Flight: on foot, the extra room is revealed and its dialog plays there; by
# cannon the squad lands in it with 10% of its health gone.
_qf = _calm(_quest_level("Flight", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qf, _qf.rooms.quest_room, talk=False)
_qf.apply(("choose", 1))
check("the cannon lands the squad in the extra room, 10% lighter, holding the helm",
      _qf.room == _qf.quest.extras[0] and _qf.quest.status == _Q.ACQUIRED
      and all(abs(h.hp - 0.9) < 1e-9 for h in _qf.squad) and "mik-helmet" in _qf.quest.items)
_g0 = _qf.gold
_walk_in(_qf, _qf.rooms.quest_room, talk=False)
_qf.apply(("choose", 0))
check("Mike's friend pays 35 gold for the helm", _qf.gold == _g0 + 35 and _qf.quest.status == _Q.FINISHED)
_qf = _calm(_quest_level("Flight", seed=2, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qf, _qf.rooms.quest_room, talk=False)
_qf.apply(("choose", 0))
_xs = _qf.rooms.rooms[_qf.quest.extras[0]].state
_walk_in(_qf, _qf.quest.extras[0])
check("on foot, the extra room is marked, and reaching it finds the helm unhurt",
      _xs != _UNKNOWN and _qf.quest.status == _Q.ACQUIRED and all(h.hp == 1.0 for h in _qf.squad))

# Sword: taken, it joins; the twin joins the boss; after the boss, the reward;
# too late, nothing.
_qw = _calm(_quest_level("Sword", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_qw.rooms.rooms[_qw.rooms.boss].cleared = False
_walk_in(_qw, _qw.rooms.quest_room, talk=False)
_qw.apply(("choose", 1))
_boss = _qw.rooms.rooms[_qw.rooms.boss]
check("the sword joins the team, and its twin will stand with the boss",
      [h.cls for h in _qw.squad if h.cls] == ["TalkingSword"]
      and _qw.quest.extra_enemies(_qw, _boss) == [("DeathSword", 1)])
_qw.room = _qw.rooms.boss
_stem = _qw.quest.arrive(_qw, _qw.rooms.boss, True, True)
_qw.open_quest_dialog(_stem)
_g0 = _qw.gold
_qw.apply(("choose", 0))
check("after the boss falls the sword pays 35 gold and leaves",
      _qw.gold == _g0 + 35 and _qw.quest.status == _Q.FINISHED and not any(h.cls for h in _qw.squad))
_qw = _calm(_quest_level("Sword", seed=1, squad=[dataclasses.replace(h) for h in _strong]))
_walk_in(_qw, _qw.rooms.quest_room, talk=False)
check("met after the boss is dead, the sword has nothing to give",
      _qw.quest.status == _Q.FINISHED and _qw.quest_dialog is None and not any(h.cls for h in _qw.squad))

# The secret room. On level 7 it touches no room, is a portal, and two other
# portals switch it on; on the SecretRoom quest's level a sacrifice opens it.
_ls = RunState.new(_STRICT, seed=3)
_ls.level = 7
_ls.generate_level()
_ls.room = _ls.rooms.start
_ls.rooms.set_current(_ls.room)
_calm(_ls)
_sid = _ls.rooms.secret_rooms[0] if _ls.rooms.secret_rooms else None
check("a level-7 map has one secret room, a portal with no door",
      _sid is not None and _ls.rooms.doors(_sid) == [] and _ls.rooms.is_portal(_sid)
      and _ls.rooms.rooms[_sid].kind == "secret" and len(_ls.rooms.activators) == 2,
      f"{_sid} {_ls.rooms.activators}")
_a1, _a2 = _ls.rooms.activators
_walk_in(_ls, _a1)
_half = _ls.rooms.rooms[_sid].state
_walk_in(_ls, _a2)
check("standing in both activators puts it on the map, where a teleport reaches it",
      _half == _UNKNOWN and _ls.rooms.rooms[_sid].state != _UNKNOWN
      and _sid in _ls.rooms.teleports(_a2))
_g0 = _ls.gold
_walk_in(_ls, _sid)
check("the secret room fights nothing and pays nothing",
      _ls.gold == _g0 and _ls.rooms.rooms[_sid].cleared and not _ls.finished)
check("secret rooms are left out of the level's room count",
      _ls.num_rooms == len(_ls.rooms.rooms) - 1)

_qx = _calm(_quest_level("SecretRoom", seed=4,
                         squad=[_QH(item="broadsword", level=5) for _ in range(10)]))
_walk_in(_qx, _qx.rooms.quest_room)
_init = _qx.quest.status
_qx.apply(("sacrifice", None))
check("a sacrifice in the mysterious room is a trip to the Moon and back, quest in hand",
      _init == _Q.INITIALIZED and _qx.quest.status == _Q.ACCEPTED
      and _qx.room == _qx.rooms.quest_room
      and _qx.rooms.rooms[_qx.quest.extras[0]].state != _UNKNOWN,
      f"status {_qx.quest.status}")
_qx.rooms.rooms[_qx.quest.extras[0]].cleared = False
_walk_in(_qx, _qx.quest.extras[0])
check("the maze's fight hands over the book",
      _qx.quest.status == _Q.ACQUIRED and "comic-book" in _qx.quest.items,
      f"status {_qx.quest.status}, squad {len(_qx.squad)}")
_walk_in(_qx, _qx.rooms.quest_room)
_g0 = _qx.gold
_qx.apply(("sacrifice", None))
_opts = _qx.legal_actions()
_qx.apply(("choose", 0))
check("a second sacrifice takes the book to the Doctor, who pays 35 gold",
      _opts == [("choose", 0), ("choose", 1)] and _qx.gold == _g0 + 35
      and _qx.quest.status == _Q.FINISHED and _qx.room == _qx.rooms.quest_room,
      f"{_opts}")

# A companion is no human: no item goes to it, and it fights as its own row.
_qz = _quest_level("Sci", seed=4, squad=[_QH(item=None, cls="Zombie")])
check("a companion takes no item", _qz.best_item_target("broadsword") is None)
check("a companion fights as its class row",
      _qz.specs()[0].name == "Zombie" and _qz.specs()[0].health > 0)

# The quests switch: off generates the same levels with no quest at all.
_qo = RunState.new(_STRICT, seed=7, quests=False)
_qo.next_level()
check("quests off leaves level 2 without a quest or its rooms",
      _qo.quest is None and not any(r.kind in ("quest", "quest_extra")
                                    for r in _qo.rooms.rooms.values()))

print("\n== progression ==")
from sim.data import items_by_quality as _by_quality
from sim.run import MAX_UNIT_LEVEL as _MAX_LV
from sim.run import Human as _Human
from sim.spec import _num

_ITEMS = items_by_name(_STRICT)
_NOVICE = units_by_class(_STRICT)["Novice"]

# The item price is the item's own Cost, not the shop row's Price. The two used
# to be swapped, which made every item cost the same and made quality free.
_st4 = RunState.new(_STRICT, seed=11)
_costs = {n: _st4.item_cost(n) for n in ("broadsword", "stone-sword", "guts-sword")}
check("an item costs its own Cost", _costs == {"broadsword": 4.0, "stone-sword": 12.0,
                                               "guts-sword": 38.0}, f"{_costs}")
check("the shop upgrade charges the next level's Price",
      _st4.upgrade_cost == 3.0 and _st4.shop_level == 1, f"{_st4.upgrade_cost}")

# quality weights come from the row for the shop's level, and a zero weight
# cannot be drawn: at level 1 only quality 1 and 2 exist.
check("shop level 1 offers only quality 1-2", set(_st4.quality_weights()) == {1, 2},
      f"{_st4.quality_weights()}")
check("shop level 5 offers every quality",
      set(_st4.quality_weights(5)) == {1, 2, 3, 4, 5}, f"{_st4.quality_weights(5)}")
_st4.shop_level = 5
_drawn = collections.Counter(_ITEMS[_st4.roll_item()]["Quality"] for _ in range(400))
check("a level-5 shop draws every quality", set(_drawn) == {1, 2, 3, 4, 5}, f"{dict(_drawn)}")
_st4.shop_level = 1
_drawn1 = {_ITEMS[_st4.roll_item()]["Quality"] for _ in range(200)}
check("a level-1 shop never draws above quality 2", _drawn1 <= {1, 2}, f"{sorted(_drawn1)}")

# Inside a quality the draw is `DynamicWeightedList` with factor 2: every item
# starts at weight 1, and each pick halves an item's weight against the
# least-picked one, so over a run the shop cycles through a quality's items.
_st6 = RunState.new(_STRICT, seed=13)
_q1 = _by_quality(_STRICT)[1]
_st6.item_picks = {1: {_q1[0]: 2, _q1[1]: 1}}
_w = _st6.item_weights(1, _q1)
check("an item picked k times more than the least-picked weighs 1 / 2^k",
      _w[0] == 0.25 and _w[1] == 0.5 and all(x == 1.0 for x in _w[2:]), f"{_w[:3]}")
_st6.item_picks, _st6.shop_level = {}, 1
for _ in range(300):
    _st6.roll_item()
_spread = {q: max(c.get(n, 0) for n in _by_quality(_STRICT)[q])
           - min(c.get(n, 0) for n in _by_quality(_STRICT)[q])
           for q, c in _st6.item_picks.items()}
check("every roll is a pick, and 300 of them leave a quality's counts within 6 "
      "(a uniform draw spreads them about 15 apart)",
      sum(sum(c.values()) for c in _st6.item_picks.values()) == 300
      and max(_spread.values()) <= 6, f"{_spread}")

# never-given items are quest props with no stats; the shop must not sell them
check("the shop never offers a NeverGiven item",
      not ({"plant-leaf", "leaflet", "cube-part", "comic-book", "rat-flute",
            "mik-helmet"} & {n for names in _by_quality(_STRICT).values()
                             for n in names}))

# levelling: thresholds, the split, and the cap
_st5 = RunState.new(_STRICT, seed=12)
_st5.squad = [_Human(item="broadsword") for _ in range(4)]
check("a human starts at level 1", all(h.level == 1 for h in _st5.squad))
_st5.gain_experience(4 * 50.0)            # exactly one level each
check("experience is split evenly and levels the squad",
      [h.level for h in _st5.squad] == [2, 2, 2, 2], f"{[h.level for h in _st5.squad]}")
check("the threshold is subtracted, not zeroed",
      all(abs(h.experience) < 1e-9 for h in _st5.squad))
_st5.gain_experience(4 * 10_000.0)
check("levelling stops at 5", [h.level for h in _st5.squad] == [_MAX_LV] * 4)

# the item scales with the level, and it compounds rather than adding
_l1 = build_player_squad(_STRICT, [("opm-costume", 1)])[0]
_l5 = build_player_squad(_STRICT, [("opm-costume", 5)])[0]
_costume = _ITEMS["opm-costume"]
_want = (_num(_NOVICE[5], "Damage")
         + _costume["Damage"] * (1 + _costume["DamagePerLevel"] / 100) ** 4)
check("an item's damage compounds with the unit level",
      abs(_l5.damage - _want) < 1e-3,
      f"L1 {_l1.damage:.1f} -> L5 {_l5.damage:.1f}, want {_want:.1f}")
check("a level-5 human is worth more Power than a level-1 one",
      _l5.power > _l1.power, f"{_l1.power:.0f} -> {_l5.power:.0f}")

# a room pays its gold once. Paid per move, this was an unbounded fountain: an
# agent paced two cleared rooms for 400 steps and ended holding 1,115 gold.
_st8 = RunState.new(_STRICT, seed=15)
_a, _b = _st8.room, _st8.rooms.neighbours(_st8.room)[0]
_st8.apply(("move", _b))
_st8.apply(("move", _a))          # the start room is only cleared once entered
_st8.squad = _st8.squad or [_Human(item="guts-sword")]     # survive the first fight
_gold8 = _st8.gold
for _ in range(6):
    _st8.apply(("move", _a))
    _st8.apply(("move", _b))
check("pacing cleared rooms earns nothing", _st8.gold == _gold8,
      f"{_gold8} -> {_st8.gold} over 12 moves")

# no experience for sale during a run: `V_ShopExperienceItem` shows it only
# after a won Default run, in the preparation for King of the Hill
_st7 = RunState.new(_STRICT, seed=14)
_shop7 = next(r for r in _st7.rooms.rooms.values() if r.kind == "item_shop")
_st7.room, _st7.gold = _shop7.id, 50.0
_st7.squad = [_Human(item="broadsword") for _ in range(5)]
_shop7.cleared = True             # `AfterFight` is what opens a shop
_acts7 = _st7.legal_actions()
check("an open item shop sells no experience during a run",
      ("upgrade_shop", None) in _acts7
      and not any(a[0] == "buy_exp" for a in _acts7),
      f"{sorted({a[0] for a in _acts7})}")


# a fight pays out the experience of the enemies it killed, and nothing else
def _total_exp(st, h):
    """Experience earned, undoing the thresholds that levelling subtracted."""
    return h.experience + sum(st.exp_thresholds[:h.level - 1])


# A squad strong enough to take a level-1 room without losses, so the payout can
# be compared against what the survivors actually banked.
_st6 = _res6 = _before6 = None
for _seed6 in range(20):
    _cand = RunState.new(_STRICT, seed=_seed6)
    _cand.squad = [_Human(item="guts-sword") for _ in range(6)]
    _snap = {id(h): _total_exp(_cand, h) for h in _cand.squad}
    _r = _cand.fight(next(r for r in _cand.rooms.rooms.values() if r.kind == "fight"))
    if _r.get("won") and len(_cand.squad) == 6:
        _st6, _res6, _before6 = _cand, _r, _snap
        break
check("a fight to compare against was found", _st6 is not None)
if _st6 is not None:
    _delta = sum(_total_exp(_st6, h) - _before6[id(h)] for h in _st6.squad)
    check("a fight pays out exactly the dead enemies' ExpReward",
          abs(_delta - _res6["exp"]) < 1e-6,
          f"paid {_res6['exp']:.1f}, squad banked {_delta:.1f}")
    check("clearing a room pays some experience", _res6["exp"] > 0, f"{_res6['exp']:.1f}")

# a full run terminates, and playing better gets further. On the Rust core when it
# is built: the engines are compared elsewhere, and these runs go deep.
from sim.fast import available as _core_built


def _play(policy, seed, max_steps=400):
    st = RunState.new(_STRICT, seed=seed)
    st.use_fast_core = _core_built()
    steps = 0
    while not st.finished and steps < max_steps:
        acts = st.legal_actions()
        if not acts:
            break
        st.apply(policy(st))
        steps += 1
    return st, steps


def _random_policy(st):
    return st.rng.choice(st.legal_actions())


def _greedy_policy(st):
    """The shared run-level baseline; see `rl.heuristic`."""
    from rl.heuristic import heuristic_action
    return heuristic_action(st)


_st3, _steps3 = _play(_random_policy, 0)
check("a run terminates", _st3.finished or _steps3 < 400, f"{_steps3} steps, level {_st3.level}")

_rand_levels = [_play(_random_policy, s)[0].level for s in range(8)]
_greedy_levels = [_play(_greedy_policy, s)[0].level for s in range(8)]
_ra = sum(_rand_levels) / len(_rand_levels)
_ga = sum(_greedy_levels) / len(_greedy_levels)
check("playing better reaches deeper levels", _ga > _ra,
      f"random mean {_ra:.2f}, greedy mean {_ga:.2f}")

print("\n== the mutation grid ==")
# `sim/grid.py`: the 5 x 5 grid a run buys with gold, off unless asked for.
import types as _types

from sim.grid import Grid as _MutationGrid
from sim.mutations import apply_stat_bonus as _asb
from sim.run import RoomMap as _RoomMap

_g = _MutationGrid.from_tables(_STRICT)
_cell = {(n.x, n.y): k for k, n in _g.nodes.items()}
check("the grid is 22 nodes on 5 x 5, columns opening at 0, 4, 8, 12, 16",
      len(_g.nodes) == 22 and (_g.width, _g.height) == (5, 5)
      and _g.progress == [0, 4, 8, 12, 16], f"{len(_g.nodes)} {_g.progress}")
check("only the first column is open at the start",
      sorted(_g.nodes[k].x for k in _g.buyable(1e9)) == [0, 0, 0, 0],
      f"{[(_g.nodes[k].x, _g.nodes[k].y) for k in _g.buyable(1e9)]}")
_par = {xy: sorted((_g.nodes[p].x, _g.nodes[p].y) for p in _g.nodes[k].parents)
        for xy, k in _cell.items()}
check("links point right: Up is up-right, Down is down-right",
      _par[(2, 2)] == [(1, 1), (1, 3)] and _par[(4, 1)] == [(3, 0), (3, 1)]
      and _par[(1, 3)] == [(0, 2), (0, 3)] and _par[(3, 4)] == [(2, 3), (2, 4)],
      f"{_par[(2, 2)]} {_par[(4, 1)]} {_par[(1, 3)]} {_par[(3, 4)]}")
_g.buy(_cell[(0, 0)])
check("a bought parent is not enough below the column's progress",
      not _g.nodes[_cell[(1, 0)]].available, f"total {_g.total_levels}")
for _ in range(3):
    _g.buy(_cell[(0, 1)])
check("four levels open column 1 under bought parents",
      _g.nodes[_cell[(1, 0)]].available and _g.nodes[_cell[(1, 1)]].available
      and not _g.nodes[_cell[(1, 3)]].available, f"total {_g.total_levels}")
_mana = _g.nodes[_cell[(0, 1)]]
check("a level's numbers are entry level - 1 of its lists, cost the next one",
      _mana.params()["bonus"] == 150 and _mana.cost == 70.0
      and _mana.params()["stat"] == "Mana", f"{_mana.params()} {_mana.cost}")
_rc = _g.nodes[_cell[(2, 0)]]
check("RoomCount's roomses and rerollShrineses read as rooms and rerollShrines",
      _rc.params(2)["rooms"] == 2 and _rc.params(2)["rerollShrines"] == 2,
      f"{_rc.params(2)}")
check("the summon nodes are the three Summon-kind StatBonus cells",
      sorted((n.x, n.y) for n in _g.nodes.values() if n.scalars.get("kind") == "Summon")
      == [(1, 4), (2, 4), (3, 4)])
check("run-side nodes are not fight rows",
      all(r["Name"] == "StatBonus" for r in _g.rows()), f"{[r['Name'] for r in _g.rows()]}")

# Resistance compounds into what is left (`CS_Units.RecalculateResistance`).
_hs = build_player_squad(_STRICT, [("broadsword", 1)])[0]
_r1 = _asb(_hs, {"stat": "Resistance", "bonus": 20, "percentage": "true"})
_r2 = _asb(_r1, {"stat": "Resistance", "bonus": 20, "percentage": "true"})
check("a percentage resistance bonus compounds: 0 -> 0.2 -> 0.36",
      abs(_r1.resistance - 0.2) < 1e-9 and abs(_r2.resistance - 0.36) < 1e-9,
      f"{_hs.resistance} {_r1.resistance} {_r2.resistance}")

# In a run: buying, the fight rows, and the run-side nodes.
_gs = RunState.new(_STRICT, seed=31, grid=True)
_gs.gold = 1000.0
check("the grid is off unless asked for",
      RunState.new(_STRICT, seed=31).grid is None
      and not any(a[0] == "buy_grid" for a in RunState.new(_STRICT, seed=31).legal_actions()))
_hk = _cell[(0, 3)]
_hp0 = _gs.specs()[0].health
_gs.apply(("buy_grid", _hk))
check("buy_grid takes the price and raises the level",
      _gs.gold == 990.0 and _gs.grid.nodes[_hk].level == 1, f"{_gs.gold}")
check("Health Multiplier 1 is +50% health on a human",
      abs(_gs.specs()[0].health - _hp0 * 1.5) < 1e-6, f"{_hp0} -> {_gs.specs()[0].health}")
_rc0 = _gs.roll_cost
for _xy in ((0, 0), (0, 1), (0, 1), (0, 1), (1, 0)):
    _gs.apply(("buy_grid", _cell[_xy]))
check("CheapReroll takes 1 off the item shop's reroll",
      _gs.roll_cost == max(0.0, _rc0 - 1), f"{_rc0} -> {_gs.roll_cost}")
_gs.apply(("reroll", None))
_sale = _gs.sale
_ok = False
if _sale is not None:
    _c = _gs.item_cost(_gs.offer[_sale[0]])
    _ok = _sale[1] == max(0.0, float(round(_c - max(1.0, _c * 0.5))))
check("SALE puts one random item of a new stock at half price, rounded to even",
      _ok, f"{_sale} {_gs.offer}")
_gs.level = 3
_gs.rooms = _RoomMap.generate(_gs.level_row, _gs.rng)
_altar = next((r for r in _gs.rooms.rooms.values() if r.kind == "mutation_shop"), None)
check("a level-3 map has an altar to test on", _altar is not None)
if _altar is not None:
    _gs.ensure_stock(_altar)
    _before = _altar.rolls_left
    for _xy in ((1, 1), (1, 1), (1, 1), (2, 0), (2, 1), (2, 1), (3, 0)):
        _gs.apply(("buy_grid", _cell[_xy]))
    check("AdditionalRerolls 1 makes an altar 2 + 1 + 2 rerolls, at once",
          _before == 3 and _altar.rolls_left == 5 and _gs.extra_altar_rerolls == 3,
          f"{_before} -> {_altar.rolls_left}")
_gs.gold = 100.0
_gs.grid.nodes[_cell[(4, 0)]].level = 1
_gs.next_level()
check("Deposit adds 20% of the purse at a new level", _gs.gold == 120.0, f"{_gs.gold}")
_gs.gold = 1000.0
_gs.next_level()
check("Deposit stops at 40", _gs.gold == 1040.0, f"{_gs.gold}")
_gs.grid.nodes[_cell[(4, 3)]].level = 1
_gs.squad[0].hp = 0.4
_ns = _types.SimpleNamespace
_t0 = [_ns(alive=True, hp=40.0, max_hp=100.0, spec=_ns(health=100.0)) for _ in _gs.squad]
_gs._after_fight(_t0, [], _ns(winner=0, seconds=1.0))
check("HealAfterFight 1 heals 15% after a fight", abs(_gs.squad[0].hp - 0.55) < 1e-9,
      f"{_gs.squad[0].hp}")
# The run layer stores the share of its maximum each survivor ends on. A unit
# on 1.5 times its own health under +200% health is at half, which the unit's
# own health alone read as full.
from sim.battle import Agent as _HAgent, Buff as _HBuff
_hrs = RunState.new(_STRICT, seed=5)
_hra = [_HAgent(spec=_s, team=0, x=0.0, y=0.0, hp=_s.health) for _s in _hrs.specs()]
_hra[0].buffs.append(_HBuff(remaining=600.0, stats=(("health", 200.0, True),)))
_hra[0].hp = 1.5 * _hra[0].spec.health
_hrs._after_fight(_hra, [], _ns(winner=0, seconds=1.0))
check("the run layer stores the share of the maximum a survivor ends on",
      abs(_hrs.squad[0].hp - 0.5) < 1e-9 and all(h.hp == 1.0 for h in _hrs.squad[1:]),
      f"{[round(h.hp, 3) for h in _hrs.squad]}")
_mr = _gs.grid.nodes[_cell[(2, 1)]]
_mr.level = 4
from sim.battle import Agent as _GAgent
from sim.mutations import apply_to_agents as _ata
_ga = _GAgent(spec=_gs.specs()[0], team=0, x=0.0, y=0.0, hp=100.0)
_ata([_ga], _gs.fight_mutations, random.Random(0))
check("Mana regeneration 4 lands as 10 mana every 0.5 s",
      _ga.regen == ("Mana", 0.5, 10.0), f"{_ga.regen}")

# RoomCount: rooms and altars added before the generator runs.
_row = _STRICT["Levels"][2]
_plain = [_RoomMap.generate(_row, random.Random(s)) for s in range(6)]
_more = [_RoomMap.generate(_row, random.Random(s), extra_rooms=2, extra_altars=2)
         for s in range(6)]
_alt = lambda m: sum(1 for r in m.rooms.values() if r.kind == "mutation_shop")
check("RoomCount 2 builds two rooms and two altars more",
      all(len(b.rooms) == len(a.rooms) + 2 and _alt(b) == _alt(a) + 2
          for a, b in zip(_plain, _more)),
      f"{[(len(a.rooms), len(b.rooms), _alt(a), _alt(b)) for a, b in zip(_plain, _more)]}")

# The environment: the grid's actions and observation only when on.
from rl.env import DespotRunEnv as _Env
_e0, _e1 = _Env(tables=_STRICT, grid=False), _Env(tables=_STRICT, grid=True)
check("the env adds 25 grid actions and 101 grid features only when on",
      _e1.n_actions == _e0.n_actions + 25 and _e1.obs_dim == _e0.obs_dim + 101,
      f"{_e0.n_actions} {_e1.n_actions} {_e0.obs_dim} {_e1.obs_dim}")
_e1.reset(seed=5)
_e1.state.dialog = None
_e1.state.gold = 50.0
_e1._mask_cache = None
_m = _e1.action_mask()
_gi = sorted(_e1._decode(i)[1] for i in _m.nonzero()[0] if _e1._decode(i)[0] == "buy_grid")
check("the grid's open cells are in the env's mask",
      bool(_gi) and _gi == _e1.state.grid.buyable(50.0), f"{_gi}")

print("\n== attacks ==")


def _duel(attacker, apart, foes=(0.0,), seconds=8.0, seed=0, cls=None, hold=True):
    """One attacker `apart` units from some Mancracks that do not fight back
    and, with `hold`, nobody moving. Returns the units, the battle, the hits
    (tick, target), the projectiles in the air on each tick and the swings."""
    spec = (build_unit(_UBC_S, cls, 1, name=cls) if cls
            else build_player_squad(_STRICT, [(attacker, 1)])[0])
    ags = _place_at(GRID, [spec], _CELLS[:1], team=0) + _place_at(
        GRID, [build_unit(_UBC_S, "Mancrack", 1, name="Mancrack")] * len(foes), _CELLS[:1], team=1)
    b = Battle(GRID, ags, seed=seed, tables=_STRICT)
    for a in ags:
        a.actions = [x for x in a.actions if x.name == "attack"] if a.team == 0 else []
        a.crit_chance = 0.0
    ags[0].x, ags[0].y = 100.0, 190.0
    for o, more in zip(ags[1:], foes):
        o.x, o.y, o.hp = 100.0 + apart + more, 190.0, 1e6
    spots = [(a.x, a.y) for a in ags]
    landed, flying, swings = [], [], []
    hit = b.hit

    def spy(team, tgt, *args, **kw):
        if team == 0:
            landed.append((b.tick_count, tgt))
        return hit(team, tgt, *args, **kw)
    b.hit = spy
    act = ags[0].actions[0]
    for _ in range(int(seconds * A.tick_hz)):
        before = act.cooldown_left
        b.step()
        if act.cooldown_left > before:
            swings.append(b.tick_count)
        flying.append(len(b.projectiles))
        if hold:
            for a, (x, y) in zip(ags, spots):
                a.x, a.y = x, y
    return ags, b, landed, flying, swings


_known = {i: build_player_squad(_STRICT, [(i, 1)])[0] for i in _ITEM_CLASS}
_foes = [build_unit(_UBC_S, c, 1, name=c) for c in _UBC_S]
_unread = [s.name for s in [*_known.values(), *_foes] if s.attack.kind is None]
check("every weapon's and every class's own attack is known", not _unread, f"{_unread}")
_gaps = {}
for _wp in ("gun", "punisher", "stilts", "broadsword", "lightsaber-red", "turret", "tuna"):
    _du = _duel(_wp, 14.0)
    _gaps[_wp] = ({round((y - x) / A.tick_hz, 2) for x, y in zip(_du[4], _du[4][1:])},
                 _du[0][0].spec.attack_period)
check("a swing follows the last after the attack period, however long its clips are",
      all(v and all(abs(x - p) < 0.05 for x in v) for v, p in _gaps.values()), f"{_gaps}")
_du = _duel(None, 14.0, cls="AoeRanger")
_per = _du[0][0].spec.attack_period
check("the AoeRanger's 1.67 s of animation is squeezed into its 1.11 s period",
      sum(_du[0][0].spec.attack.clips[0]) > 1.6
      and all(abs((y - x) / A.tick_hz - _per) < 0.05 for x, y in zip(_du[4], _du[4][1:])),
      f"{_per:.2f} s, swings at {_du[4]}")
_du = _duel("stilts", 14.0)
check("an attack lands as its own first animation ends",
      abs((_du[2][0][0] - _du[4][0]) / A.tick_hz - 0.70) < 0.05, f"{_du[2][0][0] - _du[4][0]} ticks")
_far = {w: (_known[w].range_world, max(_duel(w, _known[w].range_world - 5)[3])) for w in ("lance", "gun")}
check("the Dodger weapons have range and launch nothing",
      _known["lance"].attack_kind == HIT and _far["lance"] == (24.0, 0)
      and _far["gun"][1] == 1, f"{_far}")
_medic = [max(_duel("medbag", d)[3]) for d in (14.0, 60.0)]
check("a Medic hits what is close and throws at what is not",
      _known["medbag"].attack_kind == NEAR and _medic == [0, 1], f"{_medic}")


def _flight(w, apart):
    """Seconds from the launch to the hit."""
    g = _duel(w, apart)
    return (g[2][0][0] - 1 - next(t for t, n in enumerate(g[3]) if n)) / A.tick_hz


_fl = _flight("gun", 100.0), _flight("ring-green", 100.0), _flight("science-thing", 100.0)
check("projectiles fly at their own speeds, and a Scientist's slows down on the way",
      abs(_fl[0] - 100 / 500) < 0.05 and abs(_fl[1] - 100 / 200) < 0.05 and _fl[2] > 100 / 200,
      f"{_fl}")
_du = _duel(None, 14.0, foes=(0.0, 14.0, 60.0), cls="BigGuy", seconds=0.4, hold=False)
_hit = [a for a in _du[0][1:] if any(t is a for _, t in _du[2])]
check("BigGuy hits and pushes its target and whoever is within 24 of it, and no one else",
      _du[0][0].spec.attack_kind == SHOVE and _hit == _du[0][1:3]
      and all(a.knockback and a.x > 125.0 for a in _hit) and _du[0][3].knockback is None,
      f"{[round(a.x, 1) for a in _du[0][1:]]}")
_du = _duel(None, 14.0, cls="Fish", seconds=2.0)
check("a Fish dies as it attacks", _du[0][0].spec.attack_kind == BURST and not _du[0][0].alive,
      f"{_du[0][0].hp}")
if _core_available():
    for _wp, _cl in (("medbag", None), ("turret", None), ("science-thing", None), ("plasma-cannon", None),
                   ("lightsaber-red", None), (None, "BigGuy"), (None, "BaraStunner"), (None, "Fish")):
        def _pair():
            spec = (build_unit(_UBC_S, _cl, 1, name=_cl) if _cl
                    else build_player_squad(_STRICT, [(_wp, 1)])[0])
            ags = _place_at(GRID, [spec], _CELLS[:1], team=0) + _place_at(
                GRID, [build_unit(_UBC_S, "Mancrack", 1, name="Mancrack")] * 2,
                LAYOUT.zone("e1")[:2] or _CELLS[-2:], team=1)
            return Battle(GRID, ags, seed=3, tables=_STRICT)
        _ow, _fw = _pair().run(), _fast_battle(GRID, _pair().agents, seed=3, tables=_STRICT)
        _err = max(abs(x - y) / max(x, 1.0) for x, y in zip(_ow.total_damage.values(), _fw["damage"].values()))
        check(f"the core reproduces {_wp or _cl}'s attack", _ow.winner == _fw["winner"] and _err < 0.01,
              f"damage {[round(x, 1) for x in _ow.total_damage.values()]} {[round(float(x), 1) for x in _fw['damage'].values()]}")

print("\n== status evasion and the summon bonus ==")
from sim.battle import Q_NEGATIVE as _QN

# StatusEvasion (`C_StatusEvasionSkill.OnStatusConfirm`): a roll against an
# incoming status of the types its mask names, not a dodge of attacks.
_mn = _place_at(GRID, [build_unit(_UBC_S, "MegaNovice", 1, name="MegaNovice")], _CELLS[:1], team=1)
_bm = Battle(GRID, _mn + _place_at(GRID, build_player_squad(_STRICT, [("broadsword", 1)]),
                                   _CELLS[1:2], team=0), seed=0, tables=_STRICT)
check("the MegaNovice's skill 142 is a 20% evasion of Negative statuses, not a dodge",
      _mn[0].evasions == [] and _mn[0].status_evasions == [(20.0, _QN)],
      f"{_mn[0].evasions} {_mn[0].status_evasions}")
_sb = Battle(GRID, _place_at(GRID, build_player_squad(_STRICT, [("broadsword", 1)] * 2),
                             _CELLS[:2], team=0), seed=0, tables=_STRICT)
_x, _y = _sb.agents[0], _sb.agents[1]
_x.status_evasions = [(100.0, _QN)]
_sb.afflict(_x, "stun", 2.0)
_sb.add_stat_buff(_x, 2.0, (("speed", -20.0, True),))
_sb.add_stat_buff(_x, 2.0, (("damage", 10.0, True),))
_sb.add_stat_buff(_x, 2.0, (("speed", -20.0, True),), mechanic=True)
check("a sure status evasion turns away a stun and a debuff, never a buff or Mechanics",
      not _x.has("stun") and [b.stats for b in _x.buffs]
      == [(("damage", 10.0, True),), (("speed", -20.0, True),)], f"{[b.stats for b in _x.buffs]}")
_y.status_evasions = [(0.0, _QN)]
_sb.afflict(_y, "stun", 2.0)
check("at 0% it turns nothing away", _y.has("stun"))
_se = _g.nodes[_cell[(3, 3)]]
_se.level = 2
_sa = _GAgent(spec=_gs.specs()[0], team=0, x=0.0, y=0.0, hp=100.0)
_ata([_sa], [_se.row()], random.Random(0))
check("the grid's StatusEvasion 2 is a 35% evasion of Negative statuses",
      _sa.status_evasions == [(35.0, _QN)] and _sa.evasions == [],
      f"{_sa.status_evasions} {_sa.evasions}")

# The summon bonus: `C_StatBonusMutation.OnTeamInserted` on a unit of
# `SummonKind` Summon, percentages multiplying the summon's own numbers.
_cb = Battle(GRID, _place_at(GRID, build_player_squad(_STRICT, [("broadsword", 1)]),
                             _CELLS[:1], team=0), seed=0, tables=_STRICT)
_c = _cb.agents[0]
_cb.summon(_c, "CatBotSummon", 1)
_plain = _cb.agents[-1]
_c.summon_bonus = [("health", 100.0), ("damage", 20.0), ("attack_speed", 100.0)]
_cb.summon(_c, "CatBotSummon", 1)
_boost = _cb.agents[-1]
_cd = lambda ag: next(a.cooldown for a in ag.actions if a.name == "attack")
check("a team's summon bonus: health x2 (full), damage x1.2, the swing twice as often",
      abs(_boost.spec.health - 2.0 * _plain.spec.health) < 1e-6
      and abs(_boost.hp - _boost.spec.health) < 1e-6
      and abs(_boost.spec.damage - 1.2 * _plain.spec.damage) < 1e-6
      and abs(2.0 * _cd(_boost) - _cd(_plain)) < 1e-9 and _boost.summon_bonus == _c.summon_bonus,
      f"{_plain.spec.health}->{_boost.spec.health} {_plain.spec.damage}->{_boost.spec.damage} "
      f"{_cd(_plain)}->{_cd(_boost)}")
_gs3 = RunState.new(_STRICT, seed=33, grid=True)
_gs3.grid.nodes[_cell[(1, 4)]].level = 1
_gs3.grid.nodes[_cell[(2, 4)]].level = 2
_sg = _GAgent(spec=_gs3.specs()[0], team=0, x=0.0, y=0.0, hp=100.0)
_ata([_sg], _gs3.fight_mutations, random.Random(0))
check("the grid's Fhtagn 1 and Mglw'nafh 2 reach the squad as its summons' bonus",
      _sg.summon_bonus == [("damage", 20.0), ("health", 250.0)]
      and _gs3.specs()[0].health == RunState.new(_STRICT, seed=33).specs()[0].health,
      f"{_sg.summon_bonus}")

# Both engines: a stun that a sure status evasion turns away, at 1v1, exact.
if _core_available():
    def _se_fight(seed, chance):
        _, t1, b = _mut_fight([224], n=1, seed=seed, foes=1)
        for a in t1:
            a.status_evasions = [(chance, _QN)]
        return b

    for _ch in (100.0, 50.0):
        _agree, _err = 0, []
        for _s in range(10):
            _py = _se_fight(_s, _ch).run()
            _rs = _fast_battle(GRID, _se_fight(_s, _ch).agents, seed=_s, tables=_STRICT)
            _agree += int(_py.winner == _rs["winner"])
            if _py.total_damage[0]:
                _err.append(abs(_rs["damage"][0] - _py.total_damage[0]) / _py.total_damage[0])
        check(f"the core reproduces a {_ch:.0f}% status evasion against PassiveStun at 1v1",
              _agree == 10 and (sum(_err) / max(1, len(_err))) < 1e-4,
              f"winners {_agree}/10, damage error {100 * sum(_err) / max(1, len(_err)):.3f}%")

print("\n== the stack rule ==")
# `StatusExtensions.ApplyBehaviour`: a source's running status is left alone
# (None), refreshed (ProlongDuration, the default) or joined by another
# (CreateNew).
from sim.battle import (STACK_CREATE_NEW as _SCN, STACK_NONE as _SNO,
                        STACK_PROLONG as _SPR, stack_behaviour as _stackb)

_kb = Battle(GRID, _place_at(GRID, build_player_squad(_STRICT, [("broadsword", 1)] * 2),
                             _CELLS[:2], team=0), seed=0, tables=_STRICT)
_kt = _kb.agents[0]
_slow = (("attack_speed", -30.0, True),)
for _ in range(3):
    _kb.add_stat_buff(_kt, 5.0, _slow, source=7, stack=_SPR)
_one = len(_kt.buffs)
_kt.buffs[0].remaining = 1.0
_kb.add_stat_buff(_kt, 5.0, _slow, source=7, stack=_SPR)
_refreshed = _kt.buffs[0].remaining
_kb.add_stat_buff(_kt, 5.0, _slow, source=8, stack=_SNO)
_kt.buffs[-1].remaining = 1.0
_kb.add_stat_buff(_kt, 5.0, _slow, source=8, stack=_SNO)
_kept = _kt.buffs[-1].remaining
for _ in range(3):
    _kb.add_stat_buff(_kt, 5.0, _slow, source=9, stack=_SCN)
check("ProlongDuration keeps one status and refreshes it; None leaves it; CreateNew stacks",
      _one == 1 and _refreshed == 5.0 and _kept == 1.0 and len(_kt.buffs) == 5,
      f"{_one} {_refreshed} {_kept} {len(_kt.buffs)}")
check("a row without stackBehaviour is ProlongDuration, as the models' [DefaultValue] says",
      _stackb(mutation_params(_MBY[226])) == _SPR and _stackb(mutation_params(_MBY[318])) == _SCN
      and _stackb(mutation_params(_MBY[350])) == _SPR,
      f"{_stackb(mutation_params(_MBY[226]))} {_stackb(mutation_params(_MBY[318]))}")
if _core_available():
    for _label, _ids, _item in (("BuffAttack 321 (armour shred, ProlongDuration)", [321], "broadsword"),
                                ("BuffOnCasted 350 (ProlongDuration)", [350], _item_for("Mage")),
                                ("BuffAttack 318 (CreateNew on the attacker)", [318], "broadsword")):
        _ok, _err = _core_vs_oracle(_ids, item=_item)
        check(f"the core reproduces {_label} exactly at 1v1",
              _ok is True and _err < 0.01, f"damage error {_err:.2f}%")

print("\n== how bonuses on one stat combine ==")
# `CS_Units.RecalculateStatMult` multiplies the percentages and `AddStat` sums
# the flat bonuses, which go in first. tests/test_stats.py holds the arithmetic;
# here are the hits and the two engines.
from sim.battle import DT_PHYSICAL as _DTP, DT_SECONDARY as _DTS

_t0c, _t1c, _bc = _mut_fight([], n=1, foes=1)
_sw, _fo = _t0c[0], _t1c[0]
_fo.evasions, _fo.block_left = [], 0
_fo.spec = dataclasses.replace(_fo.spec, armor=1.0, resistance=0.0, health=9000.0)


def _loss(raw, **kw):
    _fo.hp = 9000.0
    _bc.hit(0, _fo, raw, attacker=_sw, **kw)
    return 9000.0 - _fo.hp


_was = _loss(20.0), _loss(20.0, magical=True)
_bc.add_stat_buff(_fo, 5.0, [("armor", -50.0, False), ("resistance", -50.0, True)])
_now = _loss(20.0), _loss(20.0, magical=True)
check("armour 1 less 50 adds 49 to a physical hit, and resistance -50% makes magic do half as much again",
      _was == (19.0, 20.0) and _now == (69.0, 30.0), f"{_was} -> {_now}")
_sw.fury_per_stack = 12.0
_before = _sw.damage
_loss(20.0)
_one_hit = _sw.damage
_loss(20.0, magical=True)
_bc.hit(0, _fo, 20.0, attacker=_sw, dtype=_DTP | _DTS)
check("FurySwipe raises damage by its amount for a physical hit, not for a magical or a secondary one",
      _one_hit == _before + 12.0 and _sw.damage == _one_hit, f"{_before} {_one_hit} {_sw.damage}")

if _core_available():
    def _both(build, seeds=10, apart=0, first=0):
        """The same fight in both engines: winners and ticks agreeing, worst damage error (%).
        `apart` seeds may end on another tick: where bodies push each other for long, two
        enemies can stand equally far to the last digit, and the engines round differently."""
        same, worst = 0, 0.0
        for seed in range(first, first + seeds):
            py = build(seed).run()
            rs = _fast_battle(GRID, build(seed).agents, seed=seed, tables=_STRICT)
            if py.winner != rs["winner"] or py.ticks != rs["ticks"]:
                continue
            same += 1
            for side in (0, 1):
                worst = max(worst, 100.0 * abs(rs["damage"][side] - py.total_damage[side])
                            / max(1.0, py.total_damage[side]))
        return same >= seeds - apart, worst

    def _ends_alike(res, agents, fast, slack=1e-2):
        """Whether the two engines ended one fight alike: the winner, the tick, every health."""
        return res.winner == fast["winner"] and res.ticks == fast["ticks"] and all(
            abs(max(a.hp, 0.0) - max(float(h), 0.0)) < slack for a, h in zip(agents, fast["hp"]))

    _perm = [293, 294, 295]
    _shooter, _mage = _item_for("Shooter"), _item_for("Mage")
    for _label, _kw in (
            ("armour below 0 (321)", dict(mut_ids=[321], n=1, foes=1)),
            ("resistance below 0 (322 on a Shooter, with a Mage)",
             dict(mut_ids=[322], loadout=[(_shooter, 1), (_mage, 1)], foes=1)),
            ("FurySwipe (267 on a Monk)", dict(mut_ids=[267], item=_item_for("Monk"), n=1, foes=1)),
            ("a FurySwiper", dict(mut_ids=[], n=1, foes=1, enemy="FurySwiper")),
            ("permanent and timed bonuses together (293, 294, 295, 318, 321, 226)",
             dict(mut_ids=_perm + [318, 321, 226], n=1, foes=1))):
        _ok, _err = _both(lambda seed, kw=_kw: _mut_fight(seed=seed, **kw)[2])
        check(f"the core reproduces {_label} tick for tick",
              _ok and _err < 0.01, f"damage error {_err:.4f}%")

    def _long_sci(seed):
        """A Swordsman on three SciTowers, which do not hit back, long enough for
        their Damage casts to land during the escalation."""
        rng = random.Random(seed)
        t0 = deploy(GRID, LAYOUT, build_player_squad(_STRICT, [("broadsword", 1)]), 0, "p", rng)
        t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, "SciTower", 1)] * 3, 1, "e1", rng)
        for a in t1:
            a.spec = dataclasses.replace(a.spec, health=200000.0, damage=0.0)
            a.hp = 200000.0
        return Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)

    _bl, _back, _top = _long_sci(0), 0, 1.0
    while _bl.tick_count < 9500:
        _bl.step()
        _m = _bl.agents[0].fury_mult
        _back += int(_m < _top)
        _top = _m
    check("a Damage cast that lands or ends in the escalation puts BattleFury back to x1",
          _back > 0 and _bl.agents[0].alive, f"{_back} times, x{_top:.2f} at the end")
    _ok, _err = _both(_long_sci, seeds=4)
    check("the core restarts BattleFury on the same ticks", _ok and _err < 0.01,
          f"damage error {_err:.4f}%")

print("\n== a cast on a bonus that still runs ==")
# `IC_Status.GetStatus(unit, reference)` comes before a new status in every one of
# these skills, so a cast repeated on a running bonus never piles up.
from sim.mutations import fire_on_attack as _foa


def _cast_fight(seed, squad, foes, muts=(), hp=4000.0):
    """A squad against some enemies, everyone on `hp` health."""
    rng, ms = random.Random(seed), [_MBY[i] for i in muts]
    specs = build_player_squad(_STRICT, [(i, 1) for i in squad])
    if ms:
        specs = apply_to_specs(specs, ms, random.Random(seed))
    t0 = deploy(GRID, LAYOUT, specs, 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, c, 1, name=c) for c in foes], 1, "e1", rng)
    apply_class_skills(_STRICT, t0)
    if ms:
        apply_to_agents(t0, ms, random.Random(seed))
    for a in t0 + t1:
        a.spec = dataclasses.replace(a.spec, health=hp)
        a.hp = hp
    return Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


def _held(battle, stat):
    """The most statuses on `stat` that one unit holds from one source, and in all."""
    per = [collections.Counter(b.source for b in a.buffs if any(s[0] == stat for s in b.stats))
           for a in battle.agents]
    return max([0] + [n for c in per for n in c.values()]), max(sum(c.values()) for c in per)


def _most_held(battle, stat, ticks=2500):
    one = tot = 0
    for _ in range(ticks):
        battle.step()
        o, t = _held(battle, stat)
        one, tot = max(one, o), max(tot, t)
    return one, tot


# The Samurai: no target asked for, and no second cast while the first one runs.
_b1 = _readied(_cast_fight(0, ["broadsword"], ["Samurai"]))
_s1, _starts, _apart, _was_on = _b1.agents[1], [], None, False
_c1 = next(x for x in _s1.actions if x.name == "StatBonusCast")
for _ in range(2500):
    _b1.step()
    if _apart is None and _c1.swinging:
        _apart = _math.dist(_s1.pos, _b1.agents[0].pos)     # as the cast starts
    _on = any(b.stats[0][0] == "attack_speed" for b in _s1.buffs)
    if _on and not _was_on:
        _starts.append(_b1.tick_count)
    _was_on = _on
check("a Samurai casts its attack speed out of reach of any enemy, and once per bonus",
      _apart > 100.0 and len(_starts) >= 2
      and _b1.casts["StatBonusCast"] - _c1.swinging == len(_starts), f"{_apart:.0f} away, {_starts}, {dict(_b1.casts)}")
for _label, _squad, _foes, _stat, _want in (
        ("a Samurai's attack speed", ["broadsword"], ["Samurai"], "attack_speed", (1, 1)),
        ("one ArmorReducer's armour cut", ["broadsword"], ["ArmorReducer"], "armor", (1, 1)),
        ("two ArmorReducers' cuts", ["broadsword"], ["ArmorReducer"] * 2, "armor", (1, 2)),
        ("a DeathKnight's armour", ["broadsword"], ["DeathKnight"], "armor", (1, 1))):
    _got = _most_held(_cast_fight(0, _squad, _foes), _stat)
    check(f"{_label}: one status per caster, however often it casts", _got == _want, f"{_got}")

# A mutation is one model for its side; a skill of the unit's own is its own.
for _ids, _stat in (([226], "attack_speed"), ([321], "armor")):
    _b2 = _cast_fight(0, ["broadsword"] * 2, ["Mancrack"], _ids)
    for _a in _b2.agents[:2] * 2:
        _foa(_b2, _a, _b2.agents[2], _DTP)
    check(f"two units with mutation {_ids[0]} share one status on their target",
          len(_b2.agents[2].buffs) == 1 and _held(_b2, _stat) == (1, 1),
          f"{[b.stats for b in _b2.agents[2].buffs]}")
_keys = [_b2.passive_key(a, h, k, {}) for a in _b2.agents for h in range(6) for k in range(16)]
check("no two of the units' own skills share a source, and none meets a mutation's",
      len(set(_keys)) == len(_keys) and max(_keys) < _b2.passive_key(_b2.agents[0], 1, 0,
                                                                      _b2.agents[0].on_attack[0][1]))

# `C_Status.Activate` asks for the confirmation before it prolongs.
_tg = _b2.agents[2]
_tg.buffs[0].remaining, _tg.status_evasions = 1.0, [(100.0, _QN)]
_foa(_b2, _b2.agents[0], _tg, _DTP)
_turned = [round(b.remaining, 6) for b in _tg.buffs]
_tg.status_evasions = []
_foa(_b2, _b2.agents[0], _tg, _DTP)
check("status evasion turns a refresh away and leaves the running status as it was",
      _turned == [1.0] and [b.remaining for b in _tg.buffs] == [5.0], f"{_turned}")

if _core_available():
    _tk = _item_for("Tank")
    for _label, _squad, _foes, _ids in (
            ("a Samurai", ["broadsword"], ["Samurai"], []),
            ("two ArmorReducers", ["broadsword"], ["ArmorReducer"] * 2, []),
            ("a Slower", ["broadsword"], ["Slower"], []),
            ("a SciTower", ["broadsword"], ["SciTower"], []),
            ("a DeathKnight", ["broadsword"], ["DeathKnight"], []),
            ("BuffAttack on two units (226 and 321)", ["broadsword"] * 2, ["Mancrack"], [226, 321]),
            ("StickyBlood on three (303)", ["broadsword"] * 3, ["Mancrack"], [303]),
            ("Untouchable on two Tanks (240)", [_tk] * 2, ["Mancrack"], [240])):
        _ok, _err = _both(lambda seed, a=_squad, b=_foes, c=_ids:
                          _cast_fight(seed, a, b, c, hp=1500.0), seeds=5)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== a summoned unit takes time to appear ==")
# `UnitTrait.Spawning` and NC-BaseUnit's second branch. The time is the clip
# "spawn" of the unit, over the cast speed of the class skill that made it.
from sim.attacks import ATTACKS as _attacks_file, spawn_time as _spawn_time
_sci, _cul = _item_for("Scientist"), _item_for("Cultist")
if _attacks_file.exists():
    check("spawn clips: a SciTower 3.17 s, a Tentacle 0.25, a Zombie its resurrection, a Rat none",
          (_spawn_time("SciTower"), _spawn_time("Tentacle"), _spawn_time("Zombie"),
           _spawn_time("Rat")) == (3.1667, 0.25, 0.9167, 0.0))


def _spawned(battle, cls, ticks=4000):
    """Step until one of `cls` is there, then until it is no longer appearing:
    the unit and how many ticks that took."""
    seen = lambda: [a for a in battle.agents if a.summoned and a.spec.cls == cls]
    if not _until(battle, seen, ticks):
        return None, -1
    new, t0 = seen()[0], battle.tick_count
    _until(battle, lambda: not new.spawning, 1000)
    return new, battle.tick_count - t0


for _ids, _speed in (([], 1.0), ([218], 4.0)):
    _b = _cast_fight(0, [_sci] * 3, ["Mancrack"], _ids)
    _tw, _n = _spawned(_b, "SciTower")
    _want = _math.ceil(_spawn_time("SciTower") / _speed / _b.dt - 1e-3)
    check(f"a SciTower appears in {_want} ticks {'with FastTowers (218)' if _ids else 'by itself'}",
          _n == _want, f"{_n}")

_b = _cast_fight(0, [_sci] * 3, ["Mancrack"])
_until(_b, lambda: any(a.spawning for a in _b.agents))
_tw = next(a for a in _b.agents if a.spawning)
_at, _hp0, _foe = _tw.pos, _tw.hp, _b.agents[3]
_b.hit(_foe.team, _tw, 5.0)
_tw.knockback = (1.0, 0.0, 200.0, -150.0)
_cast0 = [act.cooldown_left for act in _tw.actions]
for _ in range(5):
    _b.step()
check("a unit still appearing can be hit, is not pushed and does nothing",
      _tw.spawning and _tw.hp < _hp0 and _tw.pos == _at and _tw.knockback is not None
      and [act.cooldown_left for act in _tw.actions] == _cast0
      and not any(act.swinging for act in _tw.actions))
_until(_b, lambda: not _tw.spawning)
check("the end of its spawn drops the push, and it acts on that tick",
      _tw.knockback is None and _tw.pos == _at
      and (_tw.running or any(act.swinging for act in _tw.actions)),
      f"{_tw.intent}, {_tw.knockback}")

_b = _touching(0, "PoringMedium", players=1, enemy_hp=1.0)
_until(_b, lambda: any(a.summoned for a in _b.agents))
_tr = [a for a in _b.agents if a.summoned]
check("what a unit turns into as it dies does not have to appear",
      bool(_tr) and not any(a.spawning for a in _tr), f"{[a.spec.cls for a in _tr]}")

print("\n== three Cultists or three Scientists share one summon ==")
# `C_CSGroup.Update` with a `CircleStrategy`: `Battle.group_circles`.


def _casters(item, n, foes=("Mancrack",), seed=0, hp=4000.0):
    """A fight of `n` casters."""
    return _cast_fight(seed, [item] * n, list(foes), hp=hp)


def _made(battle):
    return [a for a in battle.agents if a.summoned]


_n_made = {}
for _cls, _it in (("Scientist", _sci), ("Cultist", _cul)):
    for _n in (1, 2, 3, 5, 6):
        _b = _casters(_it, _n)
        for _ in range(250):
            _b.step()
        _n_made[_cls, _n] = len(_made(_b)), _b.casts.get(_cls, 0)
check("1, 2, 3, 5 and 6 of them make 0, 0, 1, 1 and 2, and only those who cast pay",
      all([_n_made[c, n] for n in (1, 2, 3, 5, 6)] == [(0, 0), (0, 0), (1, 3), (1, 3), (2, 6)]
          for c in ("Scientist", "Cultist")), f"{_n_made}")

_b = _casters(_sci, 6)
_until(_b, lambda: len(_made(_b)) == 2)
_away = [_math.dist(c.places[0], c.places[1]) for c in _b.circles]
check("their places are 24 from the middle, 120 degrees apart, and two circles 48 apart",
      all(abs(_math.dist(p, (c.x, c.y)) - 24.0) < 1e-6 for c in _b.circles for p in c.places)
      and all(abs(d - 24.0 * _math.sqrt(3.0)) < 1e-6 for d in _away)
      and _math.dist(*((c.x, c.y) for c in _b.circles)) >= 48.0 - 1e-6
      and all(_math.dist(p, q) >= 12.0 - 1e-3 for p in _b.circles[0].places
              for q in _b.circles[1].places), f"{[(c.x, c.y) for c in _b.circles]}")

for _cls, _it in (("Scientist", _sci), ("Cultist", _cul)):
    _b = _casters(_it, 3)
    _three, _acts = _b.agents[:3], [a.actions[0] for a in _b.agents[:3]]
    _full = [a.mana for a in _three]
    _until(_b, lambda: _b.circles and _b.circles[0].started)
    _c = _b.circles[0]
    _paid = [f - a.mana for f, a in zip(_full, _three)]
    _since = [x.cooldown - x.cooldown_left for x in _acts]
    _at, _off = _b.tick_count, max(_math.dist(m.pos, p) for m, p in zip(_c.members, _c.places))
    if not _made(_b):
        _until(_b, lambda: _made(_b))
    _wait = 0 if _cls == "Scientist" else _math.ceil(_acts[0].clips[0][0] / _b.dt - 1e-3)
    _new = _made(_b)[0]
    check(f"three {_cls}s start once each is within 7 of its place, and all three pay",
          _off <= 7.0 and _paid == [x.mana_cost for x in _acts]
          and max(_since) < 0.05, f"{_off:.1f}, {_paid}")
    check(f"their summon comes {'at once' if not _wait else f'{_wait} ticks later'}, in the middle",
          _b.tick_count - _at == _wait and _math.dist(_new.pos, (_c.x, _c.y)) < 1e-6,
          f"{_b.tick_count - _at}, {_new.pos}")

_b = _casters(_sci, 3)
_until(_b, lambda: _made(_b))
_tw, _t0 = _made(_b)[0], _b.tick_count
_mana = [a.mana for a in _b.agents[:3]]
_b.agents[1].statuses["stun"] = 1.0
_until(_b, lambda: not _tw.spawning)
_took = _b.tick_count - _t0
check("a stunned Scientist holds the tower up for as long, and nobody pays again",
      abs(_took - _math.ceil(_spawn_time("SciTower") / _b.dt) - 50) <= 2
      and _b.casts["Scientist"] == 3 and all(a.mana >= m for a, m in zip(_b.agents, _mana)),
      f"{_took} ticks")
_b.agents[1].hp = 0.0
for _ in range(5):
    _b.step()
check("a tower that has appeared outlives them, and they fight on",
      _tw.alive and _b.circles[0].broken and _b.agents[0].circle is None
      and any(a.running or a.actions[-1].swinging for a in (_b.agents[0], _b.agents[2])))
_b = _casters(_sci, 3)
_until(_b, lambda: _made(_b))
_b.agents[1].hp = 0.0
for _ in range(3):
    _b.step()
check("one that has not is lost with the first of them", not _made(_b)[0].alive)

_b = _casters(_cul, 3)
_until(_b, lambda: _made(_b))
_tn = _made(_b)[0]
for _ in range(400):
    _b.step()
_on = [a.actions[0].channelling for a in _b.agents[:3]]
_b.agents[2].hp = 0.0
_t0 = _b.tick_count
_until(_b, lambda: not _tn.alive, 5)
_late = _b.tick_count - _t0
_until(_b, lambda: not _b.agents[0].actions[0].casting)
_round = _b.tick_count - _t0
check("Cultists cast for as long as their Tentacle lives, and it dies with the first of them",
      _on == [True] * 3 and _late <= 2 and not any(a.actions[0].channelling for a in _b.agents[:2]),
      f"{_on}, {_late}")
check("then they take the clip `cast-end`, 1.42 s, to come round",
      abs(_round - 1.4167 * 50) <= 3, f"{_round} ticks")



def _strays(intangible):
    """How far a walking enemy leaves its line when a Tentacle that was not there
    when it chose its path stands on it."""
    b = _casters(_cul, 3, hp=100000.0)
    _until(b, lambda: _made(b))
    tn, foe = _made(b)[0], b.agents[3]
    tn.intangible = tn.intangible and intangible
    tn.x, tn.y, foe.x, foe.y = 60.0, 30.0, 330.0, 105.0
    for k, a in enumerate(b.agents[:3]):
        a.x, a.y = 90.0, 95.0 + 10.0 * k
    foe.actions[-1].followed_at = -2
    b.step()
    tn.x, tn.y, y0 = foe.x - 30.0, foe.y + 1.0, foe.y
    foe.actions[-1].search_at = b.tick_count + 100
    most = 0.0
    for _ in range(60):
        b.step()
        most = max(most, abs(foe.y - y0))
    return most


_line = _strays(True), _strays(False)
check("nobody goes round a Tentacle that stands on its path",
      _line[0] < 1.0 and _line[1] > 2.0, f"{_line[0]:.1f} against {_line[1]:.1f}")

_b = _casters(_cul, 3)
_until(_b, lambda: _b.circles)
_was = [a.mana for a in _b.agents[:3]]
_b.agents[0].hp = 0.0
for _ in range(400):
    _b.step()
check("a circle that loses one before it starts is called off, for free",
      _b.circles[0].broken and not _made(_b) and not _b.casts.get("Cultist")
      and all(a.mana >= m for a, m in zip(_b.agents[1:3], _was[1:])))

if _core_available():
    for _label, _squad, _foes, _ids in (
            ("six Scientists against two BigGuys, who push them about", [_sci] * 6,
             ["BigGuy"] * 2, []),
            ("six Cultists against two BigGuys", [_cul] * 6, ["BigGuy"] * 2, []),
            ("four Scientists and five Cultists", [_sci] * 4 + [_cul] * 5, ["Mancrack"] * 2, []),
            ("three Scientists and their tower", [_sci] * 3, ["Mancrack"], []),
            ("three Scientists with FastTowers (218)", [_sci] * 3, ["Mancrack"], [218]),
            ("three Cultists and their tentacle", [_cul] * 3, ["Mancrack"], []),
            ("a Necromancer's Zombies", ["broadsword"], ["Necromancer"], []),
            ("a SpiderSummoner", ["broadsword"], ["SpiderSummoner"], [])):
        _ok, _err = _both(lambda seed, a=_squad, b=_foes, c=_ids:
                          _cast_fight(seed, a, b, c, hp=1500.0), seeds=5, apart=int(_foes == ["BigGuy"] * 2))
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== a group that casts where it stands ==")
# `C_SummonSimpleCSGroup`, which derives from the Scientists' group, with a
# `SimpleStrategy`: groups in the order of the list, no places to walk to, and the
# summon two `pixelSize` to the right of the first of them. NC-SummonSimpleCSkill
# plays the clips of the cast before it waits for the summon.
_GROUPS = {"Monk": (363, "CatBot", "CatBotSummon"), "Thrower": (364, "Fish", "Fish"),
           "Shooter": (320, "SummonDalek", "DalekConsumable"), "Warrior": (360, "Samurai", "SamuraiSummon"),
           "Tank": (361, "DeathKnight", "DeathKnightSummon"), "Dodger": (362, "BladeMailer", "BladeMailerSummon")}


def _group(cls, n, foes=("Mancrack",), seed=0, hp=4000.0, mana=None, muts=()):
    """`n` units of a class whose mutation lets them summon, with the mana for it
    and none for their own skill."""
    mid, skill, _ = _GROUPS[cls]
    b = _cast_fight(seed, [_item_for(cls)] * n, list(foes), muts, hp=hp)
    side = [a for a in b.agents if a.team == 0]
    apply_class_skills(_STRICT, side, [_for_class(_MBY[mid], cls)])
    for a in side:
        a.actions = [x for x in a.actions if mana is not None or x.name in ("attack", skill)]
        a.mana = mana or next(x.mana_cost for x in a.actions if x.name == skill)
    return Battle(GRID, b.agents, seed=seed, tables=_STRICT)


def _act_of(ag, name):
    return next(x for x in ag.actions if x.name == name)


_rows = {c: _act_of(_group(c, 1).agents[0], s) for c, (_, s, _) in _GROUPS.items()}
_rows = {c: (x.mana_cost, x.cooldown, x.group) for c, x in _rows.items()}
check("mana, cooldown and size of a group on the strict tables are the install's",
      _rows == {"Monk": (10, 22, 2), "Thrower": (40, 20, 2), "Shooter": (10, 18, 3), "Warrior": (30, 30, 5),
                "Tank": (50, 50, 10), "Dodger": (40, 40, 7)}, f"{_rows}")

for _cls, (_, _skill, _what) in _GROUPS.items():
    _of = _rows[_cls][2]                    # two groups, or one of the large ones, and one unit more
    _n = _of * (2 if _of < 4 else 1)
    _b = _group(_cls, _n + 1, hp=40000.0)
    _side = _b.agents[:_n + 1]
    _b.step()
    _new, _clips = _made(_b), _act_of(_side[0], _skill).clips[0]
    check(f"{_n + 1} {_cls}s make {_n // _of} {_what}: the first {_n} of the list cast and pay, on one tick",
          [a.spec.cls for a in _new] == [_what] * (_n // _of) and _b.casts.get(_skill) == _n
          and [a.mana for a in _side[:_n]] == [0.0] * _n and _side[_n].mana > 0.0
          and [_act_of(a, _skill).cooldown_left > 0.0 for a in _side] == [True] * _n + [False],
          f"{_b.casts}, {[a.mana for a in _side]}")
    check("each appears two `pixelSize` to the right of the first of its group, as the cast begins",
          len(_new) == _n // _of
          and all(s.spawning and abs(s.x - (m.x + 2.0 * m.spec.body)) < 1e-6 and s.y == m.y
                  for s, m in zip(_new, _side[::_of])),
          f"{[s.pos for s in _new]}")
    _at, _ends = [a.pos for a in _side[:_n]], max(sum(_clips), _spawn_time(_what))
    _t0, _still = _b.tick_count, True
    while any(_act_of(a, _skill).casting for a in _side[:_n]) and _b.tick_count < 400:
        _still &= [a.pos for a in _side[:_n]] == _at and not any(
            _act_of(a, "attack").swinging for a in _side[:_n]
            if _act_of(a, _skill).casting)
        _b.step()
    _took = _b.tick_count - _t0
    check("they all stand still until their clips are over and the summon is there",
          _still and abs(_took - _ends * 50) <= 3 and not any(s.spawning for s in _new),
          f"{_took} ticks against {_ends * 50:.0f}")
    for _ in range(300):
        _b.step()
    check("then they fight on, and the last has cast nothing",
          len(_made(_b)) == _n // _of and _b.casts.get(_skill) == _n
          and not any(_act_of(a, _skill).casting for a in _side)
          and _b.casts.get("attack", 0) > 0, f"{_b.casts}")

_b = _group("Thrower", 2)
_b.step()
_fishes, _two = _made(_b), _b.agents[:2]
_t0 = _b.tick_count
for _ in range(31):                 # both are past their clips and wait
    _b.step()
_wait = [_act_of(a, "Fish").channelling for a in _two]
_two[1].apply_status("stun", 1.0)
for a in _two:
    a.mana = 7.0
_until(_b, lambda: not _fishes[0].spawning)
_took = _b.tick_count - _t0
_until(_b, lambda: not any(_act_of(a, "Fish").casting for a in _two))
check("one that is stunned holds the summon up for as long, and casts again for free",
      _wait == [True] * 2 and abs(_took - _math.ceil(_spawn_time("Fish") / _b.dt) - 50) <= 2
      and _b.casts["Fish"] == 2 and all(a.mana >= 7.0 for a in _two) and _fishes[0].alive,
      f"{_wait}, {_took} ticks")

_b = _group("Thrower", 3)
_b.step()
for _ in range(31):
    _b.step()
_b.agents[0].hp = 0.0
for _ in range(3):
    _b.step()
check("one that dies before the summon is there takes it along, and the other is free",
      not _made(_b)[0].alive and _b.agents[1].circle is None
      and not _act_of(_b.agents[1], "Fish").casting)

_b = _group("Monk", 2)
_until(_b, lambda: _made(_b) and not _made(_b)[0].spawning)
_b.agents[0].hp = 0.0
for _ in range(5):
    _b.step()
check("a summon that is there outlives them", _made(_b)[0].alive)

# A group that loses one before it starts is made anew from those who are left.
_b = _group("Monk", 3)
_b.group_circles()
_first = _b.agents[0].circle
_b.agents[0].hp = 0.0
for _ in range(3):
    _b.step()
check("a group that has not started breaks up for free, and the next two take over",
      _first.broken and not _first.started and _b.casts.get("CatBot") == 2
      and [a.mana for a in _b.agents[1:3]] == [0.0] * 2 and len(_made(_b)) == 1,
      f"{_b.casts}")

if _core_available():
    for _label, _cls, _n, _foes, _ids, _mana in (
            ("two Monks and their CatBot", "Monk", 2, ["Mancrack"], [], None),
            ("four Monks who also link", "Monk", 4, ["Mancrack"] * 2, [], 100.0),
            ("four Monks against a BaraStunner", "Monk", 4, ["BaraStunner"], [], 100.0),
            ("seven Monks and three CatBots", "Monk", 7, ["Mancrack"] * 2, [], 100.0),
            ("two Throwers and their Fish", "Thrower", 2, ["Mancrack"], [], None),
            ("six Throwers with bombs and Fish", "Thrower", 6, ["Mancrack"] * 2, [], 60.0),
            ("four Throwers with FastTowers (218)", "Thrower", 4, ["Mancrack"], [218], 60.0),
            ("three Shooters and their Dalek", "Shooter", 3, ["Mancrack"], [], None),
            ("six Shooters with everything they have", "Shooter", 6, ["BigGuy"], [], 100.0),
            ("five Warriors and their Samurai", "Warrior", 5, ["Mancrack"] * 2, [], None),
            ("ten Tanks and their DeathKnight", "Tank", 10, ["Mancrack"] * 2, [], None),
            ("seven Dodgers and their BladeMailer", "Dodger", 7, ["Mancrack"] * 2, [], None),
            ("seven Dodgers who also dodge", "Dodger", 7, ["Mancrack"] * 2, [], 100.0)):
        # Ten units or more round two enemies push each other for long.
        _ok, _err = _both(lambda seed, a=_cls, b=_n, c=_foes, d=_mana, e=_ids:
                          _group(a, b, c, seed, 1500.0, d, e), seeds=5,
                          apart=2 * int((_cls, _n) in (("Monk", 7), ("Tank", 10))))
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== the Shooters' bombing ==")
# ShooterBombing (357), a `C_MassiveAttackSkill` like ClusterBombing: one bombing for
# all the Shooters of a side, which each of them who casts makes longer and faster.


def _shower(n, foes=("Mancrack",), seed=0, hp=4000.0, muts=(), all_skills=False, mana=None,
            left=None):
    """`n` Shooters with the bombing, the mana for one cast each and, without
    `all_skills`, nothing else to do. They have `left` of their health."""
    b = _cast_fight(seed, [_item_for("Shooter")] * n, list(foes), muts, hp=hp)
    side = [a for a in b.agents if a.team == 0]
    held = [320, 357] if all_skills else [357]
    apply_class_skills(_STRICT, side, [_for_class(_MBY[i], "Shooter") for i in held])
    for a in side:
        a.actions = [x for x in a.actions if all_skills or x.name == "ShooterBombing"]
        a.mana = mana or _act_of(a, "ShooterBombing").mana_cost
        a.hp = left or a.hp
    b = Battle(GRID, b.agents, seed=seed, tables=_STRICT)
    if not all_skills:
        for a in b.agents[n:]:
            a.apply_status("stun", 1e6)
    return b, b.agents[:n], b.agents[n:]


_b, (_u,), _ = _shower(1, all_skills=True)
_act = _act_of(_u, "ShooterBombing")
check("a Shooter that holds 320 and 357 has both skills, in the order it got them",
      [x.name for x in _u.actions] == ["attack", "SummonDalek", "ShooterBombing"]
      and [x.priority for x in _u.actions[1:]] == [300, 300], f"{[x.name for x in _u.actions]}")
_row = (_act.mana_cost, _act.cooldown, _act.params["damage"], _act.params["tick delay"],
        _act.params["attacksCount"])
check("its row on the strict tables is the install's", _row == (20, 40, 450, 0.1, 40), f"{_row}")


def _falls(n, ticks=400):
    """How many bombs have fallen by each tick after the first cast of `n` Shooters."""
    b, us, foes = _shower(n)
    foes[0].x, foes[0].y = 30.0, 40.0
    _until(b, lambda: b.barrages)
    bar, at, fell = b.barrages[0], b.tick_count, []
    drawn = [(b.bombs[0].x, b.bombs[0].y)]
    where, first = (bar.x, bar.y), (bar.owner is us[0], len(b.bombs), b.casts.get("ShooterBombing"))
    for _ in range(ticks):
        fell.append(bar.done)
        b.step()
        drawn += [(x.x, x.y) for x in b.bombs]
    return b, us, foes, bar, where, first, fell, drawn, at


_b, _us, _foes, _bar, _where, _first, _fell, _drawn, _ = _falls(1)
_swing = _act_of(_us[0], "ShooterBombing").clips[0][0]
check("one Shooter bombs round the nearest enemy, however far, in a circle kept inside the room",
      _where == (70.0, 70.0) and _first == (True, 1, 1) and _us[0].mana == 0.0
      and max(_math.dist(p, _where) for p in _drawn) <= 70.0 + 1e-6
      and max(_math.dist(p, _where) for p in _drawn) > 60.0, f"{_where}, {_first}")
check("40 bombs fall, the first at once and then one every 0.1 s",
      _fell[:11] == [1] * 5 + [2] * 5 + [3] and _fell.index(40) == 195 and _fell[-1] == 40
      and not _b.barrages, f"{_fell[:11]}, {_fell.index(40)}")
_ends = {n: (_falls(n)[6][-1], _falls(n)[6].index(_falls(n)[6][-1])) for n in (2, 3, 4)}
check("each Shooter more makes it half a second longer and one bomb a second faster",
      _ends == {2: (49, 219), 3: (60, 246), 4: (71, 270)}, f"{_ends}")

_b, (_u,), (_foe,) = _shower(1)
_until(_b, lambda: _b.bombs)
_bomb, _hp = _b.bombs[0], _foe.hp
_foe.x, _foe.y = _bomb.x + _foe.spec.body + 4.9, _bomb.y
_b.bombs = [_bomb]
_b.barrages.clear()
for _ in range(6):
    _b.step()
_still = _foe.hp == _hp
_b.step()
check("a bomb does 450 magical damage to who is within 5 of it, 0.14 s after it falls",
      _still and abs(_hp - _foe.hp - 450.0 * (1.0 - _foe.resistance)) < 1e-6,
      f"{_hp - _foe.hp:.1f} at a resistance of {_foe.resistance:.2f}")

# While one runs the others join it if an enemy is within it, and look every 0.15 s.
_b, (_u, _v), (_foe,) = _shower(2)
_foe.x, _foe.y = 100.0, 100.0
_v.mana = 0.0
_until(_b, lambda: _b.barrages)
_bar, _join = _b.barrages[0], _act_of(_v, "ShooterBombing")
_foe.x, _foe.y = _bar.x + 70.0 + _foe.spec.body + 0.5, _bar.y
_v.mana = 1e3
_no = [_join.ready(_join, _v, _b)]
_foe.x -= 1.0
for _ in range(9):
    _no.append(_join.ready(_join, _v, _b))
    _b.tick_count += 1
check("one that is ready joins only if an enemy is within the bombing, and looks every 0.15 s",
      _no == [False] * 9 + [True], f"{_no}")
_bar.count, _bar.done = 1.0, 1
_b.step()
_foe.x = _bar.x + 200.0
check("with none running it needs no more than an enemy",
      not _b.barrages and _join.ready(_join, _v, _b) and _join.aim is _foe)

_b, (_u,), (_foe, _far) = _shower(1, ("Mancrack", "Mancrack"))
_foe.x, _foe.y, _far.x, _far.y = _u.x + 60.0, _u.y, _u.x + 200.0, _u.y
_until(_b, lambda: _act_of(_u, "ShooterBombing").swinging)
_foe.hp = 0.0
_until(_b, lambda: _b.barrages, 100)
check("a cast whose target dies goes on, and bombs where it lay",
      _b.barrages and _act_of(_u, "ShooterBombing").aim is _foe
      and abs(_b.barrages[0].x - min(max(_foe.x, 70.0), ROOM_SIZE[0] - 70.0)) < 1e-6)

# The one that began it dies: it goes on for 0.5 s, until the death clip ends, and then
# with the first of the others, at once.
_b, (_u, _v, _x), (_foe,) = _shower(3)
_v.mana = _x.mana = 0.0
_v.hp = 1.0
_until(_b, lambda: _b.barrages)
_bar = _b.barrages[0]
for _ in range(7):
    _b.step()
_u.hp, _owners, _fell = 0.0, [], []
for _ in range(400):
    _b.step()
    _owners.append(_bar.owner)
    _fell.append(_bar.done)
check("when the Shooter that began it is a corpse, the next goes on, cast or not, with one at once",
      _owners[:24] == [_u] * 24 and _owners[24:] == [_v] * 376 and _fell[23:30] == [7] + [8] * 5 + [9]
      and _fell[-1] == 40 and _b.casts["ShooterBombing"] == 1, f"{_fell[20:32]}")
_b, (_u,), (_foe,) = _shower(1, hp=1e6)
_until(_b, lambda: _b.barrages)
_bar, _t0 = _b.barrages[0], _b.tick_count
_u.revival = Revival(9999.0, 0.0, 20.0, True)
_u.treeless.append(_u.revival)
_u.hp = 0.0
_until(_b, lambda: _u.living)
_back, _kept = _b.tick_count - _t0, _bar.done
_until(_b, lambda: not _b.barrages)
check("one that Revival brings back goes on bombing while it is down",
      _back > 50 and _kept == _back // 5 + 1 and _bar.done == 40 and _bar.owner is _u,
      f"{_back} ticks, {_kept} bombs")
_b, (_u, _v), (_foe,) = _shower(2)
_until(_b, lambda: _b.barrages)
_bar = _b.barrages[0]
_u.hp = _v.hp = 0.0
_u.temporary = _v.temporary = False
for _ in range(60):
    _b.step()
check("with no Shooter left it ends", not _b.barrages and _bar.done == 6, f"{_bar.done}")

_heirs = 0
for _seed in range(5):
    _b = _shower(6, ["BigGuy"] * 2, _seed, 1500.0, (), True, 100.0, 40.0)[0]
    for _ in range(600):
        _was = [(x, x.owner) for x in _b.barrages]
        _b.step()
        _heirs += sum(x.owner is not o for x, o in _was)
check("six frail Shooters against two BigGuys take a bombing over", _heirs >= 3, f"{_heirs} times in 5 fights")
if _core_available():
    for _label, _n, _foes, _ids, _mana, _left in (
            ("one Shooter that bombs", 1, ["Mancrack"], [], None, None),
            ("three Shooters that bomb", 3, ["Mancrack"] * 2, [], None, None),
            ("six Shooters with their Daleks", 6, ["Mancrack"] * 2, [], 100.0, None),
            ("six Shooters that take a bombing over", 6, ["BigGuy"] * 2, [], 100.0, 40.0),
            ("four Shooters with Revival (246)", 4, ["Mancrack"] * 4, [246], 1e3, 40.0)):
        _ok, _err = _both(lambda seed, a=_n, b=_foes, c=_ids, d=_mana, e=_left:
                          _shower(a, b, seed, 1500.0, c, True, d, e)[0], seeds=5)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== the Medic walks to whom it heals ==")
# `C_HealCSkill` and its own tree, NC-HealCSkill. The heal goes to the nearest
# hurt ally in reach, and a Medic with the mana walks to one that is not.
_med = _item_for("Medic")


def _ward(at, hurt, muts=(), items=None, foe=(400.0, 20.0), mana=100.0):
    """A Medic at (100, 100) and allies at `at` with `hurt` health missing, of
    1000 each, against one Mancrack that stands stunned at `foe`."""
    b = _cast_fight(0, [_med] + (items or ["broadsword"] * len(at)), ["Mancrack"], muts, hp=1000.0)
    medic, allies, enemy = b.agents[0], b.agents[1:-1], b.agents[-1]
    medic.x, medic.y = 100.0, 100.0
    for a, (x, y), h in zip(allies, at, hurt):
        a.x, a.y, a.hp = x, y, 1000.0 - h
        a.apply_status("stun", 1e6)
    enemy.x, enemy.y = foe
    enemy.apply_status("stun", 1e6)
    medic.mana = mana
    act = next(x for x in medic.actions if x.medic)
    return b, medic, allies, enemy, act


_heal_of = _ward([(120.0, 100.0)], [1.0])[4]
_amount, _reach = float(_heal_of.params["heal"]), _heal_of.range_world

_b, _m, (_near, _far), _, _h = _ward([(115.0, 100.0), (100.0, 125.0)], [10.0, 600.0])
_m.hp = 1.0
_b.step()
check("the heal goes to the nearest hurt ally in reach, not to the worst off or the Medic itself",
      _h.swinging and _h.aim is _near, f"{_h.swinging}")

_b, _m, (_a,), _, _h = _ward([(115.0, 100.0)], [0.0])
_m.hp = 1.0
_b.step()
check("a Medic that alone is hurt does not heal itself: it goes for the enemy",
      not _h.swinging and _m.running and _m.target is _b.agents[-1])

_b, _m, (_a,), _foe, _h = _ward([(200.0, 100.0)], [600.0], foe=(60.0, 100.0))
_went = _until(_b, lambda: _h.swinging, 1000)
_gap = _math.hypot(_a.x - _m.x, _a.y - _m.y) - _m.spec.body - _a.spec.body
check("a Medic walks away from an enemy to a hurt ally, until it is within 24 of it",
      _went and _reach == 24.0 and 24.0 - _m.speed * _b.dt - 1e-6 <= _gap <= 24.0
      and _b.casts.get("attack", 0) == 0,
      f"{_gap:.2f} between the bodies, casts {_b.casts}")

# In reach it waits out the cooldown there. Arriving, it does not.
_b, _m, (_a,), _foe, _h = _ward([(115.0, 100.0)], [900.0], foe=(100.0, 112.0))
_h.cooldown_left = 1.0
_until(_b, lambda: _h.swinging)
_stood = _b.tick_count
_a.hp = 1000.0
_until(_b, lambda: _b.casts.get("attack", 0) > 0)
check("next to an enemy it waits for the cooldown of its heal, and attacks once nobody is hurt",
      _stood in (50, 51) and _b.casts == {"Heal": 1, "attack": 1}, f"{_stood} ticks, {_b.casts}")
_b, _m, (_a,), _foe, _h = _ward([(200.0, 100.0)], [600.0])
_h.cooldown_left = 60.0
check("it heals as it arrives, whatever the cooldown", _until(_b, lambda: _h.swinging, 1000))

# The heal stands above the attack in the tree, and either wait stops a swing.
for _what, _spot in (("out of reach", (200.0, 100.0)), ("in reach, the heal cooling down", (115.0, 100.0))):
    _b, _m, (_a,), _foe, _h = _ward([_spot], [0.0], foe=(100.0, 112.0))
    _swing = _m.actions[1] if _m.actions[0] is _h else _m.actions[0]
    _until(_b, lambda: _swing.swinging)
    _h.cooldown_left = 5.0
    _b.step()
    _on = _swing.swinging
    _a.hp = 500.0
    _b.step()
    check(f"an ally hurt {_what} breaks off the Medic's swing", _on and not _swing.swinging)
_b, _m, (_a,), _foe, _h = _ward([(200.0, 100.0)], [600.0], foe=(100.0, 112.0), mana=0.0)
_until(_b, lambda: _b.casts.get("attack", 0) > 0)
check("without the mana it attacks", _b.casts == {"attack": 1} and _m.pos == (100.0, 100.0))

# A cast goes on when the ally has walked off or is whole, and is off, free of
# charge, when it dies.
_b, _m, (_a, _o), _, _h = _ward([(115.0, 100.0), (300.0, 100.0)], [600.0, 700.0])
_b.step()
_a.hp, _a.x = 1000.0, 250.0
_until(_b, lambda: not _h.swinging)
check("an ally that is whole by the end of the cast leaves the heal to the other one",
      _a.hp == 1000.0 and abs(_o.hp - 300.0 - _amount) < 1e-9 and _m.mana == 100.0 - _h.mana_cost,
      f"{_a.hp} {_o.hp}, mana {_m.mana}")
_b, _m, (_a,), _, _h = _ward([(115.0, 100.0)], [600.0])
_b.step()
_cast = _h.swinging
_a.hp = 0.0
_b.step()
check("the death of the ally stops the cast, which costs nothing",
      _cast and not _h.swinging and _m.mana == 100.0 and _h.cooldown_left == 0.0)

# What one does not need goes on to the lowest health, not the most missing.
_b, _m, (_a, _p, _q, _r), _, _h = _ward(
    [(115.0, 100.0), (300.0, 40.0), (300.0, 160.0), (300.0, 100.0)], [_amount - 6.0, 4.0, 500.0, 0.0])
_p.spec = dataclasses.replace(_p.spec, health=100.0)
_r.spec = dataclasses.replace(_r.spec, health=40.0)
_p.hp, _r.hp, _m.hp, _h.aim = 96.0, 40.0, 5.0, _a
_h.effect(_h, _m, _b)
check("what is left of a heal goes to the lowest health, then to the next, and never to the Medic",
      _a.hp == 1000.0 and _p.hp == 100.0 and abs(_q.hp - 502.0) < 1e-9 and _r.hp == 40.0
      and _m.hp == 5.0, f"{_a.hp} {_p.hp} {_q.hp} {_r.hp} {_m.hp}")
_p.hp = _q.hp = 50.0
_h.aim = _a
_h.effect(_h, _m, _b)
check("of two equal healths it takes the first in side order", _p.hp == min(100.0, 50.0 + _amount))
_a.hp = 1000.0 - 0.5 * _amount
_a.apply_status("anti_heal", 9.0)
_q.hp = 50.0
_h.effect(_h, _m, _b)
check("a heal that AntiHeal turns into damage passes nothing on",
      _a.hp < 1000.0 - 0.5 * _amount and _q.hp == 50.0, f"{_a.hp} {_q.hp}")

_b, _m, (_a,), _, _h = _ward([(180.0, 100.0)], [600.0], muts=[233])
_b.step()
check("RemoteHeal (233) takes the heal's reach to 80", _h.range_world == 80.0
      and _h.swinging and _m.pos == (100.0, 100.0), f"{_h.range_world}")


def _walled():
    """A Medic whose one hurt ally stands in the middle of 24 guns, with an
    enemy next to the Medic."""
    b = _cast_fight(0, [_med] + ["gun"] * 25, ["Mancrack"], [], hp=1000.0)
    medic, guns, enemy = b.agents[0], b.agents[1:-1], b.agents[-1]
    for k, a in enumerate(guns):
        a.x, a.y = 150.0 + 20.0 * (k % 5), 44.0 + 20.0 * (k // 5)
    guns[12].hp = 100.0
    enemy.spec = dataclasses.replace(enemy.spec, health=1e5)
    enemy.hp = 1e5
    medic.x, medic.y, medic.mana = 100.0, 84.0, 100.0
    enemy.x, enemy.y = 100.0, 100.0
    return b


# The answer to a search comes a frame later, so a Medic that finds no way
# waits one tick, attacks on the next and breaks that swing off as it asks again.
_b = _walled()
_m = _b.agents[0]
_h, _s = (next(x for x in _m.actions if x.name == n) for n in ("Heal", "attack"))
_seen = []
for _ in range(100):
    _b.step()
    _seen.append((_h.lost_at == _b.tick_count, _s.swinging))
check("a Medic with no way to the hurt ally asks every second tick, and its swings break off",
      [lost for lost, _ in _seen] == [k % 2 == 0 for k in range(100)]
      and any(swing for _, swing in _seen) and not any(a and s for a, s in _seen)
      and _m.pos == (100.0, 84.0) and not _b.casts.get("Heal"),
      f"{sum(lost for lost, _ in _seen)} searches, {sum(s for _, s in _seen)} swings")

if _core_available():
    _b, _was = _walled(), _walled()
    for _ in range(200):
        _b.step()
    _got = _fast_battle(GRID, _was.agents, dataclasses.replace(A, max_fight_seconds=4.001),
                        seed=0, tables=_STRICT)["hp"]
    _err = max(abs(a.hp - float(h)) for a, h in zip(_b.agents, _got))
    check("the core reproduces the Medic with no way to go, health by health",
          _err < 1e-3 and _b.agents[-1].hp < 1e5, f"{_err:.6f} apart")
    for _label, _squad, _foes, _ids in (
            ("two Medics and four broadswords", [_med] * 2 + ["broadsword"] * 4, ["Mancrack"] * 4, []),
            ("the same with RemoteHeal (233)", [_med] * 2 + ["broadsword"] * 4, ["Mancrack"] * 4, [233]),
            ("four Medics", [_med] * 4, ["Mancrack"] * 2, []),
            ("Medics and guns", [_med] * 3 + ["gun"] * 3, ["Mancrack"] * 3, []),
            ("Medics under AntiHeal", [_med] * 2 + ["broadsword"] * 2, ["AntiHealer", "Mancrack"], [])):
        _ok, _err = _both(lambda seed, a=_squad, b=_foes, c=_ids:
                          _cast_fight(seed, a, b, c, hp=250.0), seeds=6)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== the Medic's heal with CSHealMana (325), CSHealPurify (352) and Overheal (359) ==")
# The first two act as the cast is made, before the heal lands, on the ally it is for.
from sim.battle import Dot as _Dot
from sim.unit_skills import make_shield as _make_shield


def _healed(muts, hurt=(300.0, 300.0), mana=0.0, prepare=None, times=1):
    """What a heal of a Medic with `muts` does. The first ally is the one it is for."""
    b, medic, allies, _, act = _ward([(115.0, 100.0), (300.0, 100.0)], hurt, muts)
    act.aim = allies[0]
    for a in allies:
        a.statuses.clear()
        a.mana = mana
    if prepare is not None:
        prepare(b, *allies)
    for _ in range(times):
        act.effect(act, medic, b)
    return b, medic, allies


_b, _m, (_a, _o) = _healed([325])
check("325: the ally that is healed gets 30 mana, and nobody else does",
      _a.mana == 30.0 and _o.mana == 0.0 and _m.mana == 100.0 and _a.hp == 700.0 + _amount, f"{_a.mana} {_o.mana}")
_most = _a.spec.mana
_b, _m, (_a, _) = _healed([325], prepare=lambda b, a, o: setattr(a, "mana", _most - 10.0))
check("never more than it can hold", _a.mana == _most, f"{_a.mana} of {_most}")
_b, _m, (_a, _o) = _healed([325], hurt=(10.0, 300.0))
check("the ally that gets what is left of a heal gets no mana",
      _o.hp == 700.0 + _amount - 10.0 and (_a.mana, _o.mana) == (30.0, 0.0), f"{_o.hp} {_a.mana} {_o.mana}")
_b, _m, (_a, _) = _healed([])
check("without 325 a heal brings no mana", _a.mana == 0.0 and not _m.heal_mana)
_m.heal_mana = [(10.0, True)]
_b.before_heal(_m, _a)
check("a `percentage` would be one of the ally's own mana", _a.mana == 0.1 * _most, f"{_a.mana}")


def _ail(b, a, o):
    for x in (a, o):
        for s in ("stun", "silence", "anti_heal"):
            x.apply_status(s, 9.0)
        x.dots.append(_Dot(key=1, team=1, owner=None, damage=100.0, period=50, due=50, end=250))
        b.add_buff(x, duration=9.0, speed_flat=-1.0, source=901)
        b.add_buff(x, duration=9.0, armor_pct=20.0, source=902)
        x.taunts = [(b.agents[-1], 9.0)]
        x.target = b.agents[-1]


_b, _m, (_a, _o) = _healed([352], prepare=_ail)
check("352: the ally is rid of all that is bad for it and keeps the rest",
      not _a.statuses and not _a.dots and not _a.taunts and _a.target is None
      and [x.source for x in _a.buffs] == [902], f"{_a.statuses} {len(_a.dots)} {[x.source for x in _a.buffs]}")
check("it is so before the heal, which AntiHeal then does not turn", _a.hp == 700.0 + _amount, f"{_a.hp}")
check("nobody else is", len(_o.statuses) == 3 and len(_o.dots) == 1 and len(_o.buffs) == 2)
_b, _m, (_a, _) = _healed([], prepare=_ail)
check("without 352 it keeps them, and AntiHeal turns the heal", len(_a.statuses) == 3 and _a.hp < 700.0, f"{_a.hp}")

_b, _m, (_a, _o) = _healed([359], hurt=(10.0, 0.0))
check("359: what nobody needs of a heal is a shield on the ally that it was for",
      _a.hp == 1000.0 and _a.overheal == _amount - 10.0 and _o.overheal is None and _m.overheal is None, f"{_a.overheal}")
_b, _m, (_a, _o) = _healed([359], hurt=(10.0, 5.0))
check("also when another ally got a part of it",
      _o.hp == 1000.0 and _a.overheal == _amount - 15.0 and _o.overheal is None, f"{_a.overheal}")
_b, _m, (_a, _o) = _healed([359], hurt=(300.0, 0.0))
check("a heal that was needed leaves none", _a.overheal is None)
_b, _m, (_a, _o) = _healed([359], hurt=(0.0, 0.0), times=30)
check("each heal adds to it without a limit", _a.overheal == 30 * _amount, f"{_a.overheal}")
_b.lose(_a, 30 * _amount)
_left = _a.overheal
_b.lose(_a, 7.0)
check("it takes the damage in the unit's place, and ends like Shield's",
      _left == 0.0 and _a.overheal is None and _a.hp == 993.0, f"{_left} {_a.hp}")
_b, _m, (_a, _o) = _healed([359], hurt=(0.0, 0.0),
                           prepare=lambda b, a, o: a.apply_status("anti_heal", 9.0))
check("a heal that AntiHeal turned leaves none", _a.overheal is None and _a.hp < 1000.0)
_b, _m, (_a, _o) = _healed([], hurt=(0.0, 0.0))
check("without 359 what is left is lost", _a.overheal is None)

# `C_HealCSkill.ReadyToAct`: any ally will do for it while nobody is hurt.
_b, _m, (_near, _far), _, _h = _ward([(115.0, 100.0), (100.0, 125.0)], [0.0, 0.0], [359])
_b.step()
check("359: with nobody hurt it heals the nearest ally, whole as it is", _h.swinging and _h.aim is _near)
_until(_b, lambda: _near.overheal is not None)
check("and all of the heal is a shield", _near.overheal == _amount and _near.hp == 1000.0, f"{_near.overheal}")
_b, _m, (_near, _far), _, _h = _ward([(115.0, 100.0), (100.0, 125.0)], [0.0, 5.0], [359])
_b.step()
check("an ally that is hurt comes before a whole one that is nearer", _h.swinging and _h.aim is _far)
_b, _m, (_near, _far), _, _h = _ward([(115.0, 100.0), (200.0, 100.0)], [0.0, 5.0], [359])
_went = _until(_b, lambda: _h.swinging, 1000)
check("also when it has to walk to it", _went and _h.aim is _far and _near.overheal is None)
_b, _m, (_a,), _foe, _h = _ward([(200.0, 100.0)], [0.0], [359], foe=(60.0, 100.0))
_went = _until(_b, lambda: _h.swinging, 1000)
check("with the mana it walks to a whole ally and leaves the enemy alone",
      _went and _h.aim is _a and _m.x > 150.0 and _foe.hp == _foe.max_hp, f"{_m.x:.1f}")
_b, _m, (_a,), _foe, _h = _ward([(115.0, 100.0)], [0.0], [359], foe=(70.0, 100.0), mana=0.0)
_b.step()
check("without the mana it goes for the enemy", not _h.swinging and _m.target is _foe)

# Beside Shield's (262): the one that came first takes the damage first.
_sides = []
for _first in ("shield", "overheal"):
    _b, _m, (_a, _o) = _healed([359], hurt=(0.0, 0.0), times=0)
    _fill = _make_shield({"amount": 50.0})
    for _what in (_first, "overheal" if _first == "shield" else "shield"):
        if _what == "shield":
            _fill(None, _a, _b)
        else:
            _b.overheal(_a, 50.0)
    _b.lose(_a, 30.0)
    _sides.append((_a.shield, _a.overheal, _a.hp))
    _b.lose(_a, 80.0)
    _sides.append((_a.shield, _a.overheal, _a.hp))
check("with a Shield (262) as well, the one that came first goes first",
      _sides == [(20.0, 50.0, 1000.0), (None, None, 990.0), (50.0, 20.0, 1000.0), (None, None, 990.0)], f"{_sides}")
check("the three are for the Medics alone",
      all(_effect_on(build_player_squad(_STRICT, [(_med, 1), (_item_for("Tank"), 1)]), _MBY[i])["fraction"] == 0.5
          for i in (325, 352, 359)))

if _core_available():
    for _label, _squad, _foes, _ids in (
            ("325", [_med] * 2 + [_item_for("Mage")] * 3, ["Mancrack"] * 4, [325]),
            ("352", [_med] * 2 + ["broadsword"] * 3, ["AntiHealer", "Mancrack", "Mancrack"], [352]),
            ("359", [_med] * 3 + ["broadsword"] * 2, ["Mancrack"] * 4, [359]),
            ("the three together, with Shield (262)", [_med] * 3 + [_item_for("Tank")] * 3,
             ["AntiHealer", "Mancrack", "Mancrack"], [325, 352, 359, 262])):
        _seen = collections.Counter()

        def _watched(seed, a=_squad, b=_foes, c=_ids, seen=_seen):
            bat = _cast_fight(seed, a, b, c, hp=250.0)
            before, over, lose = bat.before_heal, bat.overheal, bat.lose

            def before_heal(ag, target):
                seen["heals"] += 1
                seen["cleansed"] += target.has("anti_heal")
                before(ag, target)
                seen["cleansed"] -= target.has("anti_heal")

            def overheal(ag, rest):
                seen["overheals"] += 1
                over(ag, rest)

            def both(ag, *args):
                seen["hits on both"] += bool(ag.shield and ag.overheal)
                return lose(ag, *args)
            bat.before_heal, bat.overheal, bat.lose = before_heal, overheal, both
            return bat
        _ok, _err = _both(_watched, seeds=6)
        _need = {325: "heals", 352: "cleansed", 359: "overheals", 262: "hits on both"}
        check(f"the core reproduces {_label} tick for tick",
              _ok and _err < 0.01 and all(_seen[_need[i]] for i in _ids),
              f"damage error {_err:.4f}%, {dict(_seen)}")

print("\n== PlagueAntiHeal (238), and the bonuses that go with a heal (234, 331) ==")
# `C_HealCSkill.CreateDamage` makes a Heal of the type HealClassSkill, and so is what is
# passed on. A BuffAttack that asks for that type goes to each unit healed.
_b, _m, (_a, _o) = _healed([234, 331], hurt=(10.0, 300.0))
_row1, _row2 = mutation_params(_MBY[234]), mutation_params(_MBY[331])
check("234 and 331: whom the Medic heals attacks faster and harder, also with the rest of a heal",
      all(u.attack_speed_bonus_pct == _row1["value1"] and u.damage == u.spec.damage + _row2["value1"]
          and sorted(x.remaining for x in u.buffs) == [_row1["duration"], _row2["duration"]]
          for u in (_a, _o)) and not _m.buffs, f"{[x.stats for x in _a.buffs]} {[x.stats for x in _o.buffs]}")
_b, _m, (_a, _o) = _healed([234, 331], times=2)
check("a second heal prolongs the first bonus and adds to the other",
      _a.attack_speed_bonus_pct == _row1["value1"] and _a.damage == _a.spec.damage + 2 * _row2["value1"]
      and not _o.buffs, f"{[x.stats for x in _a.buffs]}")
_b, _m, (_a, _) = _healed([], prepare=lambda b, a, o: setattr(
    b.agents[0], "on_attack", [("FearsomeAttack", {"percent": 100, "Duration": 2.0})]))
check("a heal sets off nothing that does not ask for one", not _a.has("panic") and _a.hp == 700.0 + _amount)


def _plagued(muts=(), times=1, prepare=None, mult=None):
    """What the skill of a Medic with 238 and `muts` does to the enemy."""
    b, medic, (ally,), foe, act = _ward([(115.0, 100.0)], [300.0], [238, *muts], foe=(120.0, 100.0))
    foe.spec = dataclasses.replace(foe.spec, resistance=0.25, mana=100.0)
    foe.mana, act.aim = 50.0, foe
    if mult is not None:
        act.params["mult"] = mult
    if prepare is not None:
        prepare(b, medic, foe)
    for _ in range(times):
        act.effect(act, medic, b)
    return b, medic, ally, foe, act


_b, _m, _a, _foe, _h = _plagued()
check("238: the heal is magical damage to an enemy, and the ally gets nothing",
      _h.name == "Plague" and not _h.heals and _a.hp == 700.0
      and abs(1000.0 - _foe.hp - 0.75 * _amount * mutation_params(_MBY[238])["mult"]) < 1e-6
      and _foe.mana == 50.0, f"{_foe.hp}")
_b, _m, _a, _foe, _ = _plagued(mult=2.0)
check("`mult` times as large as the heal", abs(1000.0 - _foe.hp - 1.5 * _amount) < 1e-6, f"{_foe.hp}")
_b, _m, _a, _foe, _ = _plagued([234, 331])
check("with 234 and 331 the enemy attacks slower and less hard",
      _foe.attack_speed_bonus_pct == -_row1["value1"]
      and _foe.damage == max(0.0, _foe.spec.damage - _row2["value1"]) and not _a.buffs,
      f"{[x.stats for x in _foe.buffs]}")
_b, _m, _a, _foe, _ = _plagued([325])
_b2, _, _, _foe2, _ = _plagued([325], times=3)
check("with 325 it loses 30 mana a cast, down to 0", (_foe.mana, _foe2.mana) == (20.0, 0.0)
      and _a.mana == _a.spec.mana, f"{_foe.mana} {_foe2.mana}")


def _ill(b, medic, foe):
    for x in (medic, foe):
        x.apply_status("anti_heal", 9.0)


_b, _m, _a, _foe, _ = _plagued([352], prepare=_ill)
check("with 352 the Medic rids itself of what is bad for it",
      not _m.has("anti_heal") and _foe.has("anti_heal"))
_b, _m, _a, _foe, _ = _plagued([359], times=2)
_lost = _foe.max_loss
check("with 359 each cast lowers the enemy's maximum health as well, for good",
      _lost == 2 * _amount and _foe.max_hp == 1000.0 - _lost and _foe.hp == 1000.0 - 1.5 * _amount
      and _foe.overheal is None and _a.overheal is None, f"{_foe.hp} of {_foe.max_hp}")
_b.cleanse(_foe)
check("it is a Negative status, which Purification ends", _foe.max_hp == 1000.0)
_b, _m, _a, _foe, _ = _plagued([359], times=60)
check("the maximum never goes under 1", _foe.max_hp == 1.0)

_b, _m, (_a,), _foe, _h = _ward([(115.0, 100.0)], [300.0], [238], foe=(250.0, 100.0))
_h.cooldown_left = 0.0
_went = _until(_b, lambda: _h.swinging, 1000)
_gap = _foe.x - _m.x - _m.spec.body - _foe.spec.body
check("the Medic walks to the nearest enemy, until it is within the heal's 24, past an ally that is hurt",
      _went and _h.aim is _foe and 20.0 <= _gap <= _reach and _a.hp == 700.0, f"{_gap:.1f}")
_full = _m.mana
_until(_b, lambda: _foe.hp < _foe.max_hp, 200)
check("it costs what the heal does", abs(_full - _m.mana - _heal_of.mana_cost) < 1.0
      and _h.cooldown == _heal_of.cooldown, f"{_full - _m.mana:.1f} mana")
check("233 gives it its reach too, whichever comes first",
      all(_ward([(115.0, 100.0)], [0.0], _ids)[4].range_world == 80.0 for _ids in ([233, 238], [238, 233])))
check("a unit that retreats still goes to such a Medic", _b.can_heal(_m) and not _b.can_heal(_a))

if _core_available():
    for _label, _squad, _foes, _ids in (
            ("234 and 331", [_med] * 2 + ["broadsword"] * 4, ["Mancrack"] * 4, [234, 331]),
            ("238", [_med] * 4 + ["broadsword"] * 2, ["Mancrack"] * 4, [238]),
            ("238 with the bonuses", [_med] * 4 + ["broadsword"] * 2, ["Mancrack"] * 4, [238, 234, 331]),
            ("238 with 325, 352 and 359", [_med] * 4 + ["broadsword"] * 2,
             ["AntiHealer", "Mancrack", "Mancrack", "Mancrack"], [325, 238, 352, 359])):
        _ok, _err = _both(lambda seed, a=_squad, b=_foes, c=_ids:
                          _cast_fight(seed, a, b, c, hp=250.0), seeds=6)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== Juggernaut (304): a blow a second while the Warrior goes after its target ==")
_row = mutation_params(_MBY[304])


def _fury(at=(130.0,), hp=5000.0, muts=(304,)):
    """A Warrior at (100, 100) with its mana full and enemies to its right that stand
    stunned at `at`."""
    b = _cast_fight(0, ["broadsword"], ["Mancrack"] * len(at), muts, hp=hp)
    w, foes = b.agents[0], b.agents[1:]
    w.x, w.y = 100.0, 100.0
    for o, x in zip(foes, at):
        o.x, o.y = x, 100.0
        o.spec = dataclasses.replace(o.spec, resistance=0.0)
        o.apply_status("stun", 1e6)
    w.mana = w.spec.mana
    return b, w, foes, next(x for x in w.actions if x.name == "Juggernaut")


def _blows(b, foe, ticks, prepare=None):
    """The tick and the size of each loss of health of `foe`."""
    out, was = [], foe.hp
    for k in range(ticks):
        if prepare is not None:
            prepare(k)
        b.step()
        if foe.hp < was:
            out.append((k, was - foe.hp))
        was = foe.hp
    return out


_b, _w, (_foe,), _j = _fury()
_full = _w.mana
_until(_b, lambda: _j.swinging, 300)
_start = _b.tick_count
check("it is cast at an enemy within its range, and paid for as it starts",
      _j.aim is _foe and abs(_full - _w.mana - _row["manacost"]) < 1.0
      and _j.cooldown_left > _row["cooldown"] - 0.1, f"{_full - _w.mana:.1f} mana")
_got = _blows(_b, _foe, 365)
_second = _b.in_ticks(_row["tickDelay"])
check("a blow each second and one as the cast ends, seven in all",
      [k + 1 for k, _ in _got] == [n * _second for n in range(1, 8)], f"{[k + 1 for k, _ in _got]}")
check("each with the Warrior's own damage", all(abs(d - _w.damage) < 1e-6 for _, d in _got), f"{_got[0][1]:.1f}")
check("the clip after it is its own", not _j.swinging and _j.clips == ((_row["duration"], 0.25),))

_b, _w, (_foe,), _j = _fury()
_foe.spec = dataclasses.replace(_foe.spec, resistance=0.25, armor=1e6)
_until(_b, lambda: _j.swinging, 300)
_w.fury_mult = 3.0
_b.add_stat_buff(_w, 100.0, (("damage", 50.0, True),))
_got = _blows(_b, _foe, 60)
check("the blows are magical, with the damage of the moment and without an attack's multiplier",
      len(_got) == 1 and _w.damage == 1.5 * _w.spec.damage and abs(_got[0][1] - 0.75 * _w.damage) < 1e-6,
      f"{_got}")

_b, _w, (_foe, _far), _j = _fury((130.0, 260.0))
_until(_b, lambda: _j.swinging, 300)
_foe.hp = 0.0
_b.step()
_b.step()
_turned, _x = _j.aim is _far and _j.swinging, _w.x
_got = _blows(_b, _far, 60)
check("its target dead, it turns to the nearest enemy, at any distance, and the blows reach it there",
      _turned and len(_got) == 1 and _far.x - _w.x > 40.0, f"{_far.x - _w.x:.0f} away")
_blows(_b, _far, 280)
check("it walks there meanwhile, and stands once their middles are within the range",
      _x < _w.x and _far.x - _w.x < _row["range"] and not _w.running, f"{_far.x - _w.x:.1f}")

_b, _w, (_foe,), _j = _fury()
_until(_b, lambda: _j.swinging, 300)
_mana = _w.mana
_got = _blows(_b, _foe, 200, lambda k: _w.apply_status("stun", 3.0) if k == 70 else None)
check("a stun ends it, and neither the mana nor the cooldown comes back",
      len(_got) == 1 and not _j.swinging and _j.cooldown_left > 0.0 and _w.mana < _mana + 5.0,
      f"{len(_got)} blows")
_b, _w, (_foe,), _j = _fury()
_until(_b, lambda: _j.swinging, 300)
_got = _blows(_b, _foe, 365, lambda k: _w.apply_status("silence", 9.0) if k == 70 else None)
check("a silence does not", len(_got) == 7, f"{len(_got)} blows")

_b, _w, (_foe,), _j = _fury()
_seen = []
_w.on_cast = [("x", {})]
import sim.mutations as _mutmod
_was_fire, _mutmod.fire_on_cast = _mutmod.fire_on_cast, lambda b, a, act: _seen.append(b.tick_count)
_until(_b, lambda: _j.swinging, 300)
_start = _b.tick_count
_blows(_b, _foe, 365)
_mutmod.fire_on_cast = _was_fire
check("the cast is announced once, as it starts", _seen == [_start], f"{_seen} {_start}")

if _core_available():
    for _label, _squad, _foes in (
            ("one against one", ["broadsword"], ["Mancrack"]),
            ("a mixed squad", ["broadsword"] * 4 + [_item_for("Mage")] * 2, ["Mancrack"] * 3 + ["Dalek"] * 2),
            ("enemies that throw and stun", ["broadsword"] * 5, ["Shielder", "Mancrack", "Claw", "AntiHealer"])):
        _ok, _err = _both(lambda seed, a=_squad, b=_foes: _cast_fight(seed, a, b, [304], hp=400.0), seeds=6)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01, f"damage error {_err:.4f}%")

print("\n== PassiveBlock (340): for mana, a Magical damage does nothing ==")
from sim import battle as _bt


def _target(muts, cls="Dodger", mana=100.0, foes=1, **foe):
    """A unit with `muts`, 1000 health, no armour and no action, and Mancracks that are stunned."""
    us, ms, b = _mut_fight(list(muts), item=_item_for(cls), n=1, foes=foes)
    u = us[0]
    u.spec = dataclasses.replace(u.spec, health=1000.0, armor=0.0, resistance=0.0, mana=1000.0)
    u.hp, u.mana, u.x, u.y, u.actions = 1000.0, mana, 100.0, 100.0, []
    for k, m in enumerate(ms):
        m.spec = dataclasses.replace(m.spec, **{"health": 1e6, "armor": 0.0, "resistance": 0.0, **foe})
        m.hp, m.evasions, m.x, m.y = 1e6, [], 300.0, 60.0 + 30.0 * k
        m.apply_status("stun", 1e6)
    return b, u, ms


_b, _u, (_m,) = _target([340])
_costs = _u.ward.mana_cost          # 10 in the install, 5 in the live data
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
check("a Magical damage is gone, for the row's mana and a cooldown of 4 s, and it is a cast",
      _costs == float(_MBY[340]["Param3Value"]) > 0.0
      and (_u.hp, _u.mana, _u.ward.cooldown_left, _b.casts.get("PassiveBlock"))
      == (1000.0, 100.0 - _costs, 4.0, 1),
      f"{_u.hp} {_u.mana} {_u.ward.cooldown_left}")
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
check("the next one lands while it cools down", _u.hp == 950.0 and _u.mana == 100.0 - _costs, f"{_u.hp}")
_until(_b, lambda: False, _b.in_ticks(4.0) - 1)
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
_early = _u.hp
_b.step()
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
check("and after 4 s it is ready again, not a tick sooner",
      _early == 900.0 and _u.hp == 900.0 and _u.mana == 100.0 - 2 * _costs, f"{_early} {_u.hp} {_u.mana}")

_through = {}
for _name, _type in (("Physical", _bt.DT_PHYSICAL), ("splash", _bt.DT_PHYSICAL | _bt.DT_SECONDARY),
                     ("a bounced lightning", _bt.DT_MAGICAL | _bt.DT_REFLECTED)):
    _b, _u, (_m,) = _target([340])
    _u.evasions, _u.actions = [], []
    _b.hit(1, _u, 50.0, magical=bool(_type & _bt.DT_MAGICAL), attacker=_m, dtype=_type)
    _through[_name] = (_u.hp, _u.mana)
check("a damage with a type bit outside Magical goes through and costs nothing",
      set(_through.values()) == {(950.0, 100.0)}, f"{_through}")
_b, _u, (_m,) = _target([340], mana=_costs - 0.1)
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
check("without the mana for it it does nothing", _u.hp == 950.0 and _u.mana == _costs - 0.1, f"{_u.hp}")
_b, _u, (_m,) = _target([340])
_u.apply_status("stun", 9.0)
_u.apply_status("silence", 9.0)
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
check("a stun and a silence do not stop it", _u.hp == 1000.0 and _u.mana == 100.0 - _costs, f"{_u.hp}")
_b, _u, (_m,) = _target([340])
_u.apply_status("anti_heal", 9.0)
_b.heal(_u, 50.0)
check("a heal that AntiHeal turned is a Heal when it asks", _u.hp == 950.0 and _u.mana == 100.0, f"{_u.hp}")
_b, _u, (_m,) = _target([340])
_b.burn(_u, _m, 1, 7, 90.0, 9.0, 9)
_until(_b, lambda: False, _b.in_ticks(9.0))
check("of a burn that beats once a second it takes every fourth beat",
      _u.hp == 940.0 and _u.mana == 100.0 - 3 * _costs, f"{_u.hp} {_u.mana}")
_b, _u, (_m,) = _target([340, 252])
_b.hit(1, _u, 50.0, magical=True, attacker=_m)
_until(_b, lambda: _m.hp < 1e6, 100)
check("with RandomDamage (252) the block hurts an enemy, as any cast does", _m.hp < 1e6, f"{_m.hp}")
_b, _u, (_m,) = _target([340])
_u.team = 1
Battle._not_ready(_u)
check("an enemy would start with the 4 s still to come", _u.ward.cooldown_left == 4.0)
_b, _u, (_m,) = _target([340, 214])
check("CooldownReduction (214) shortens it", 0.0 < _u.ward.cooldown < 4.0, f"{_u.ward.cooldown}")

# `Addon.OnApply` never runs for an Empty damage: a lightning that was blocked goes no further.
_onward = []
for _has in (False, True):
    _b, _u, (_m, _o) = _target([235], cls="Mage", foes=2)
    if _has:
        _m.ward = _bt.Ward(4.0, 0.0, _bt.DT_MAGICAL)
    _shot = _bt.Projectile(_u.x, _u.y, _m, 100.0, 0.0, 0, False, attacker=_u, dtype=_bt.DT_MAGICAL,
                           ray=0.2, bounces=2, share=0.5, struck=[])
    _next = _b._land(_shot)
    _onward.append((_m.hp, _next is not None and _next.target is _o))
check("a lightning goes on from a unit it hit and not from one that blocked it",
      _onward == [(1e6 - 100.0, True), (1e6, False)], f"{_onward}")

print("\n== DeferredDamage (247): what hurts the unit is lost over the next 3 s ==")


def _losses(b, u, hits, seconds=8.0, how=None):
    """Every loss of health of `u`, as (tick, amount), with `hits` of (tick, amount)."""
    how = how or (lambda x: b.hit(1, u, x, magical=True))
    out, last, start = [], u.hp, b.tick_count
    for t in range(b.in_ticks(seconds)):
        for at, amount in hits:
            if at == t:
                how(amount)
        if u.hp < last:
            out.append((b.tick_count - start, last - u.hp))
            last = u.hp
        b.step()
        if u.hp < last:
            out.append((b.tick_count - start, last - u.hp))
            last = u.hp
    return out


def _alike(got, want, slack=1e-6):
    return [t for t, _ in got] == [t for t, _ in want] and all(
        abs(a - b) < slack for (_, a), (_, b) in zip(got, want))


_b, _u, _ = _target([247])
_beat = _b.in_ticks(0.5)
_first_beat = _losses(_b, _u, [(0, 60.0)])[0][0]
check("the first part comes half a second later", _first_beat in (_beat, _beat + 1), f"{_first_beat}")
_at = [_first_beat + k * _beat for k in range(20)]
_b, _u, _ = _target([247])
_got = _losses(_b, _u, [(0, 60.0)])
check("60 damage is six parts of 10, half a second apart, and then no more",
      _alike(_got, [(t, 10.0) for t in _at[:6]]), f"{_got}")
_b, _u, _ = _target([247])
_got = _losses(_b, _u, [(0, 60.0), (int(1.4 * _beat), 60.0)])
check("a second hit is added to what is left, over six beats more, and the beat is kept",
      _alike(_got, [(_at[0], 10.0)] + [(t, 110.0 / 6) for t in _at[1:7]]), f"{_got}")
_b, _u, _ = _target([247])
_got = _losses(_b, _u, [(0, 60.0), (0, 30.0)])
check("two in one moment are one", _alike(_got, [(t, 15.0) for t in _at[:6]]), f"{_got}")
_b, _u, _ = _target([247])
_got = _losses(_b, _u, [(0, 60.0), (5 * _beat, 60.0)], seconds=12.0)
check("nothing is lost on the way, whenever they come",
      abs(sum(x for _, x in _got) - 120.0) < 1e-6 and _u.deferred.left == 0, f"{_got}")


def _by_the_game(hits, beats, tick=0.5, duration=3.0, dt=None):
    """The class's own arithmetic on `timeAmount` and `timeRemaining` (`Recalculate`,
    `ProlongTime`, `OnTimer`), in exact numbers: the parts as (tick, amount)."""
    from fractions import Fraction as F
    eps, tick, duration = F(1, 100000), F(tick), F(duration)
    amount = left = damage = F(0)
    out = []
    for t in range(beats):
        for at, x in hits:
            if at != t:
                continue
            if left <= 0:
                damage, amount, left = F(x) / (duration // tick), duration, duration - eps
                continue
            parts = amount // tick - (amount - left) // tick
            damage = (damage * parts + F(x)) / (duration // tick)
            time = duration - (tick - left % tick) + eps
            if left <= time - eps:
                left, amount = time - eps, max(amount, time)
        if left > 0:
            new = max(F(0), left - dt)
            fires = -(-left // tick) + (-new // tick)
            out += [(t + 1, float(damage))] * int(fires)
            left = new
    return out


from fractions import Fraction as _Fraction
_rng, _wrong, _told = random.Random(7), [], 0
for _ in range(300):
    _hits = sorted((_rng.randrange(0, 12 * _beat), float(_rng.randint(1, 60))) for _ in range(_rng.randint(1, 9)))
    _want = _by_the_game(_hits, 20 * _beat, dt=_Fraction(1, 2 * _beat))
    _d = _bt.Deferred(0.5, 6)
    _got, _t = [], 0
    for _t in range(20 * _beat):
        for _at_, _x in _hits:
            if _at_ == _t:
                if _d.left == 0:
                    _d.due = _t + _beat
                _d.damage, _d.left = (_d.damage * _d.left + _x) / _d.parts, _d.parts
        if _d.left and _t + 1 >= _d.due:
            _got.append((_t + 1, _d.damage))
            _d.left, _d.due = _d.left - 1, _d.due + _beat
    _told += len(_want)
    if not _alike(_got, _want):
        _wrong.append(_hits)
check("the counted beats are those of the game's own clock, over 300 random runs of hits",
      not _wrong and _told > 3000, f"{_told} parts, {len(_wrong)} runs differ")

_b, _u, (_m,) = _target([247])
_b._take_share(_u, 30.0)
_direct = _u.hp
_b._dying_dot(_u)
check("Direct damage is not put off: a link's share, or DyingDot",
      _direct == 970.0 and _u.hp == 970.0 - 1000.0 * _bt.DYING_PCT / 100.0 and _u.deferred.left == 0, f"{_u.hp}")
_kept = {}
for _name, _do in (("a blow", lambda b, u, m: b.hit(1, u, 60.0, attacker=m, dtype=_bt.DT_PHYSICAL | _bt.DT_SECONDARY)),
                   ("a burn", lambda b, u, m: b.burn(u, m, 1, 7, 60.0, 0.1, 1) or _until(b, lambda: False, 12)),
                   ("a heal turned", lambda b, u, m: u.apply_status("anti_heal", 9.0) or b.heal(u, 60.0)),
                   ("what a Reflection gives back", lambda b, u, m: setattr(m, "reflect_pct", 100.0)
                    or b.give_back(m, u, 60.0))):
    _b, _u, (_m,) = _target([247])
    _do(_b, _u, _m)
    _kept[_name] = (_u.hp, round(_u.deferred.damage * _u.deferred.left, 6))
check("a blow, a burn, a heal that AntiHeal turned and a Reflection's return are",
      set(_kept.values()) == {(1000.0, 60.0)}, f"{_kept}")

_b, _u, (_m,) = _target([247])
_make_shield({"amount": 25.0})(None, _u, _b)
_b.hit(1, _u, 60.0, magical=True)
_whole = _u.shield
_got = _losses(_b, _u, [])
check("a shield takes the parts as they come, not the blow",
      _whole == 25.0 and _alike(_got, list(zip(_at[2:6], [5.0, 10.0, 10.0, 10.0]))), f"{_whole} {_got}")
_b, _u, (_m,) = _target([247])
_m.hp, _m.vampirisms = 1000.0, [(50.0, True, _bt.DT_MAGICAL)]
_b.hit(1, _u, 60.0, magical=True, attacker=_m)
check("life steal has all of the blow at once", _u.hp == 1000.0 and _m.hp == 1030.0, f"{_m.hp}")
_b, _u, (_m,) = _target([247, 241])
_b.hit(1, _u, 60.0, magical=True)
_got = _losses(_b, _u, [])
check("Purification (241) neither casts for it nor clears it",
      "Purification" not in _b.casts and len(_got) == 6, f"{_b.casts} {len(_got)}")
_b, _u, (_m,) = _target([247])
_u.hp = 25.0
_b.hit(1, _u, 60.0, magical=True)
_until(_b, lambda: _u.hp <= 0.0, 400)
check("a unit can die of it, on the third part here", _u.hp <= 0.0 and _u.deferred.left == 3, f"{_u.deferred}")
_b, _u, (_m,) = _target([247, 340])
_b.hit(1, _u, 60.0, magical=True)
check("a damage that PassiveBlock took leaves nothing to put off", _u.deferred.left == 0 and _u.hp == 1000.0)
check("it is for the Dodgers alone",
      _effect_on(build_player_squad(_STRICT, [(_item_for("Dodger"), 1), (_med, 1)]), _MBY[247])["fraction"] == 0.5)

if _core_available():
    _dodger, _mage_ = _item_for("Dodger"), _item_for("Mage")
    for _label, _squad, _foes, _ids, _asks in (
            ("340 against burns", [_mage_] * 2 + ["broadsword"] * 3, ["Firestarter"] * 3, [340], "blocks"),
            ("340 against spells", ["broadsword"] * 4, ["AoeRanger"] * 3, [340], "blocks"),
            ("340 with RandomDamage (252), MultiCast (301) and CooldownReduction (214)",
             [_mage_] * 2 + ["broadsword"] * 3, ["Firestarter"] * 3, [340, 252, 301, 214], "blocks"),
            ("247 against blows", [_dodger] * 4, ["Mancrack"] * 3, [247], "deferred"),
            ("247 against burns and spells", [_dodger] * 4, ["Firestarter", "AoeRanger", "Mancrack"], [247], "deferred"),
            ("247 with Medics, Shield (262) and Overheal (359)", [_dodger] * 3 + [_med] * 2,
             ["AntiHealer", "Mancrack", "Mancrack"], [247, 262, 359], "deferred"),
            ("247 with Revival (246)", [_dodger] * 4, ["Mancrack"] * 4, [247, 246], "Revival"),
            ("the two together", [_dodger] * 4, ["Firestarter"] * 5, [247, 340], "blocks")):
        _seen = collections.Counter()

        def _watched(seed, a=_squad, b=_foes, c=_ids, seen=_seen):
            bat = _cast_fight(seed, a, b, c, hp=300.0)
            if 246 in c:                     # the row asks for 120 mana, and somebody has to die
                for ag in bat.agents[:len(a)]:
                    ag.spec = dataclasses.replace(ag.spec, mana=200.0, health=20.0)
                    ag.hp, ag.mana = 20.0, 200.0
            wards, defer, pay = bat._wards_off, bat._defer, bat._pay

            def wards_off(ag, raw, dtype):
                did = wards(ag, raw, dtype)
                seen["blocks"] += did
                return did

            def deferred(ag, dealt):
                seen["deferred"] += 1
                seen["added"] += ag.deferred.left > 0
                defer(ag, dealt)

            def paid(ag, skill, name):
                seen[name] += 1
                pay(ag, skill, name)
            bat._wards_off, bat._defer, bat._pay = wards_off, deferred, paid
            return bat
        _ok, _err = _both(_watched, seeds=6)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01 and _seen[_asks] > 10,
              f"damage error {_err:.4f}%, {dict(_seen)}")

print("\n== the Plant's Devour ==")
# `C_DevourSkill` and its own tree, NC-DevourSkill: the Plant takes a unit in its
# mouth and bites it once a second until it is dead or the Plant is stopped.
from sim.nav import closest_cell as _closest_cell
from sim.spec import body_of as _body_of
from sim.unit_skills import _targets_in_radius


def _mouth(squad, plants=1, muts=(), seed=0, hp=1000.0, plant_hp=40000.0):
    """Some units of `hp` health against Plants, as deployed."""
    rng, ms = random.Random(seed), [_MBY[i] for i in muts]
    specs = build_player_squad(_STRICT, [(i, 1) for i in squad])
    if ms:
        specs = apply_to_specs(specs, ms, random.Random(seed))
    t0 = deploy(GRID, LAYOUT, specs, 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, "Plant", 1, name="Plant", **_body_of(_STRICT, "Plant"))
                               for _ in range(plants)], 1, "e1", rng)
    apply_class_skills(_STRICT, t0)
    if ms:
        apply_to_agents(t0, ms, random.Random(seed))
    for a in t0 + t1:
        a.spec = dataclasses.replace(a.spec, health=hp if a.team == 0 else plant_hp)
        a.hp = a.spec.health
    return Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


def _jaws(gaps, squad=None, **kw):
    """A Plant in the middle of a node with nothing but its Devour, and units to
    its left, `gaps` from its body, that do nothing."""
    b = _readied(_mouth(squad or ["broadsword"] * len(gaps), **kw))
    units, plant = b.agents[:-1], b.agents[-1]
    plant.x, plant.y = 237.0, 98.5
    plant.actions = [x for x in plant.actions if x.name == "Devour"]
    for a, gap in zip(units, gaps):
        a.actions = []
        a.x, a.y = plant.x - plant.spec.body - a.spec.body - gap, plant.y
    return b, plant, units, plant.actions[0]


for _gap, _want in ((11.9, True), (12.1, False)):
    _b, _p, _, _d = _jaws([_gap])
    _b.step()
    check(f"a Plant {'grabs' if _want else 'does not reach'} a unit {_gap} from its body",
          _d.swinging is _want)

_b, _p, (_u,), _d = _jaws([5.0])
_in, _paid, _bites, _was = None, None, [], _u.hp
_bite = apply_damage(80.0, _u.armor, _u.resistance, magical=True)
for _ in range(260):
    _b.step()
    _in = _in or (_b.tick_count if _u.swallowed else None)
    _paid = _paid or (_b.tick_count if _p.mana == 110.0 else None)
    if _u.hp < _was - 1e-9:
        _bites.append((_b.tick_count, round(_was - _u.hp, 6)))
        _was = _u.hp
_n = [1 + _math.ceil(0.75 * A.tick_hz), _math.ceil(0.5833 * A.tick_hz), int(A.tick_hz)]
check("it swallows and pays 100 mana as the first clip ends, both clips at their own speed",
      _in == _paid == _n[0] and _b.animation(_p, _d, False) == 0.75
      and abs(_b.animation(_p, _d, True) - 0.5833) < 1e-3, f"tick {_in}, {_paid}")
check("the first bite comes a second after the grab, then one a second, each 8% of the prey's health",
      _bites == [(sum(_n) + k * _n[2], round(_bite, 6)) for k in range(3)], f"{_bites}")

_b, _p, (_u, _o), _d = _jaws([5.0, 30.0])
_u.apply_status("stun", 1.9)
_until(_b, lambda: _u.swallowed)
_shot = _b.foes_of(_p, None), _b.foes_of(_p, _d)
_hidden = _targets_in_radius(_b, _p, 200.0, _p.team)
_until(_b, lambda: not _u.has("stun"))
check("nobody goes for a swallowed unit, no area reaches it, and its statuses go on",
      all(_u not in s and _o in s for s in (*_shot, _hidden)) and _u.swallowed and not _u.alive)

_b, _p, (_u,), _d = _jaws([5.0])
_u.hp = 1.5 * _bite
_res = _b.run()
check("its side is not beaten while it lives in there, and it dies of the second bite",
      _res.winner == 1 and _res.ticks == sum(_n) + _n[2] and _p.prey is None, f"{_res.ticks}")

_b, _p, (_u, _o), _d = _jaws([5.0, 9.0])
_u.hp = 0.5 * _bite
_paid = []
while not _o.swallowed and _b.tick_count < 400:
    _was = _p.mana
    _b.step()
    if _p.mana < _was:
        _paid.append((_b.tick_count, _was - _p.mana))
check("after the last clip it takes the next one, for another 100 mana",
      not _u.living and _paid == [(_n[0], 100.0), (sum(_n) + _math.ceil(0.25 * A.tick_hz) + _n[0], 100.0)],
      f"{_paid}")

_b, _p, (_u, _o), _d = _jaws([2.0, 9.0], ["octopus-claws", "broadsword"])
_until(_b, lambda: _u.swallowed or _o.swallowed)
check("a Big unit is too much for it: it takes the small one behind",
      _u.spec.big and not _o.spec.big and _o.swallowed and not _u.swallowed)
_bigs = {c for c in ("Tentacle", "SciTower", "MegaNovice", "Plant", "Mancrack", "CatBot")
         if _body_of(_STRICT, c)["big"]}
check("the three class summons and the Plant are Big, a Mancrack and a CatBot are not",
      _bigs == {"Tentacle", "SciTower", "MegaNovice", "Plant"}, f"{_bigs}")

# The bodies take 24 between them. The first node farther than that is four across
# and one up, and with the Plant pushed up by a hair the one straight across.
for _what, _stop, _to in (
        ("a stun", lambda p: p.apply_status("stun", 1.0), (261.0, 104.5)),
        ("a panic", lambda p: p.apply_status("panic", 1.0), (261.0, 104.5)),
        ("a push", lambda p: setattr(p, "knockback", (0.0, 1.0, 1.0, -1.0)), (261.0, 98.5))):
    _b, _p, (_u,), _d = _jaws([5.0])
    _until(_b, lambda: _u.swallowed)
    _stop(_p)
    _b.step()
    check(f"{_what} makes the Plant let go, on the nearest node free of its body",
          _u.alive and _p.prey is None and _u.pos == _to and _u.hp == 1000.0, f"{_u.pos}")
_b, _p, (_u, _o), _d = _jaws([5.0, 40.0])
_until(_b, lambda: _u.swallowed)
_o.x, _o.y = 261.0, 104.5
_p.apply_status("stun", 1.0)
_b.step()
check("and free of everybody else's", _u.alive and _u.pos == (213.0, 104.5), f"{_u.pos}")
_b, _p, (_u,), _d = _jaws([5.0])
_until(_b, lambda: _u.swallowed)
_p.hp = 0.0
_b.step()
check("a Plant that dies leaves it where the Plant stood", _u.alive and _u.pos == (237.0, 98.5), f"{_u.pos}")
_b, _p, (_u,), _d = _jaws([5.0])
_b.a = dataclasses.replace(A, max_fight_seconds=1.5)
_res = _b.run()
check("the time limit frees it too, alive", _res.winner is None and _u.alive and _res.survivors[0] == 1)

_cells = [_closest_cell(ROOM, 9.5, 9.0, lambda x, y, k=k: (int((y - 8.5) / 6), int((x - 9) / 6)) in k)
          for k in ({(0, 0)}, {(1, 0)}, {(1, 0), (0, 2)}, {(1, 1), (0, 2)}, set())]
check("the search for a free node keeps the point, goes by steps and skips straight up and down",
      _cells == [(9.5, 9.0), (9.5, 9.0), (21.0, 8.5), (15.0, 14.5), (9.5, 9.0)], f"{_cells}")

if _core_available():
    for _label, _squad, _kw, _need in (
            ("a Plant that eats its way through", ["broadsword"] * 3, dict(hp=300.0), "grabs"),
            ("two Plants", ["broadsword", "shield", "gun", "gun"], dict(plants=2, plant_hp=3000.0), "grabs"),
            ("a Plant that dies with a unit in its mouth", ["broadsword"] * 5, dict(plant_hp=4000.0), "dead"),
            ("a Plant that Warriors stun (224)", ["broadsword"] * 5, dict(plant_hp=9000.0, muts=[224]), "stopped"),
            ("a Plant that Throwers push (236)", ["shield"] * 2 + ["throwing-grenade"] * 3,
             dict(plant_hp=6000.0, muts=[236]), "stopped")):
        _tally = collections.Counter()

        def _watched(seed, squad=_squad, kw=_kw, tally=_tally):
            b = _mouth(squad, seed=seed, **kw)
            grab, out = b.swallow, b.let_out

            def swallow(ag, prey):
                tally["grabs"] += 1
                grab(ag, prey)

            def let_out(ag):
                if ag.prey.swallowed and ag.prey.hp > 0.0:
                    tally["stopped" if ag.hp > 0.0 else "dead"] += 1
                out(ag)
            b.swallow, b.let_out = swallow, let_out
            return b
        _ok, _err = _both(_watched, seeds=6)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01 and _tally[_need] > 0,
              f"damage error {_err:.4f}%, {dict(_tally)}")
    _short = dataclasses.replace(A, max_fight_seconds=6.001)
    _py = _mouth(["shield"] * 2, seed=1)
    _py.a = _short
    _caught = collections.Counter()
    _end = _py._end
    _py._end = lambda w: (_caught.update(inside=sum(a.swallowed for a in _py.agents)), _end(w))[1]
    _py.run()
    _got = _fast_battle(GRID, _mouth(["shield"] * 2, seed=1).agents, _short, seed=1, tables=_STRICT)
    _err = max(abs(a.hp - float(h)) for a, h in zip(_py.agents, _got["hp"]))
    check("the core frees the unit at the time limit, health by health",
          _err < 1e-2 and _got["winner"] is None and _caught["inside"] == 1, f"{_err:.4f} apart, {dict(_caught)}")

# The same goes for every skill of a unit's own: `C_ActiveSkill` hands the animator
# one clip at a time, and only a class skill or an attack the pair to squeeze.
for _cls, _cs, _first in (("Samurai", "StatBonusCast", 2.14), ("Silencer", "Silence", 2.0),
                          ("Specter", "ManaBurn", 0.5), ("CannedDude", "ClusterBombing", 0.73)):
    _b = _cast_fight(0, ["broadsword"], [_cls])
    _d = next(x for x in _b.agents[1].actions if x.name == _cs)
    _lands = []
    _d.effect = lambda *a, b=_b, to=_lands: to.append(b.tick_count)
    _until(_b, lambda: _d.swinging)
    _from = _b.tick_count
    _until(_b, lambda: _lands)
    check(f"a {_cls} casts {_cs} at the clip's own speed, though the cooldown is {_d.cooldown:g} s",
          sum(_d.clips[_d.variant]) > _d.cooldown and _lands[0] - _from == _math.ceil(_first * A.tick_hz),
          f"{_lands[0] - _from} ticks for {_first} s")
if _core_available():
    for _cls in ("Samurai", "Silencer", "Specter", "CannedDude"):
        _ok, _err = _both(lambda seed, c=_cls: _cast_fight(seed, ["broadsword"], [c], hp=1500.0), seeds=6)
        check(f"the core gives a {_cls} the same time for it", _ok and _err < 0.01, f"damage error {_err:.4f}%")

print("\n== the LeechSummoner's leeches ==")
# `C_LeechSummonSkill`, `M_LeechStatus` and `C_CollectLeechesSkill`: it shoots
# five leeches across the room, each bites a unit for 3 s and hatches into a
# Leech, and it eats those to heal.
from sim.battle import LEECH_FLIGHT, LEECH_KEY, LEECH_SEARCH
from sim.battle import build_unit_tree as _unit_tree


def _leech_fight(squad, foes, seed=0, hp=1.0):
    """A squad on `hp` times its health against some enemies."""
    rng = random.Random(seed)
    t0 = deploy(GRID, LAYOUT, build_player_squad(_STRICT, [(i, 1) for i in squad]), 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, c, 1, name=c, **_body_of(_STRICT, c)) for c in foes],
                1, "e1", rng)
    apply_class_skills(_STRICT, t0)
    for a in t0:
        a.spec = dataclasses.replace(a.spec, health=a.spec.health * hp)
        a.hp = a.spec.health
    return Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


def _only(unit, *names):
    """Leave a unit these actions alone. Its tree holds them too."""
    unit.actions = [x for x in unit.actions if x.name in names]
    unit.tree = _unit_tree(unit.actions)


def _lure(n, seed=0):
    """A LeechSummoner that never attacks and `n` units that do nothing, far to
    its left."""
    b = _readied(_leech_fight(["broadsword"] * n, ["LeechSummoner"], seed=seed))
    units, ls = b.agents[:-1], b.agents[-1]
    _only(ls, "LeechSummon", "CollectLeeches")
    ls.x, ls.y = 250.0, 100.0
    for k, a in enumerate(units):
        _only(a)
        a.spec = dataclasses.replace(a.spec, health=1e5)
        a.hp = 1e5
        a.x, a.y = 60.0, 20.0 + 24.0 * k
    return b, ls, units, {x.name: x for x in ls.actions}


def _bite_of(a):
    return next((d for d in a.dots if d.key == LEECH_KEY), None)


def _young(b):
    return [a for a in b.agents if a.inert and a.living]


for _n, _want in ((7, 5), (3, 3)):
    _b, _ls, _us, _acts = _lure(_n)
    _until(_b, lambda: _b.leeches)
    _to = [id(s.target) for s in _b.leeches]
    check(f"{_want} leeches leave for {_n} units, no two for the same one, for 210 mana",
          len(_to) == len(set(_to)) == _want and _ls.mana == _ls.spec.mana - 210.0, f"{len(_to)}, {_ls.mana}")

_t0, _u = _b.tick_count, _us[0]
_until(_b, lambda: _bite_of(_u))
_fly, _t1, _hits, _was = _b.tick_count - _t0, _b.tick_count, [], _u.hp
while _bite_of(_u) and _b.tick_count < _t1 + 500:
    _b.step()
    if _u.hp < _was - 1e-9:
        _hits.append((_b.tick_count - _t1, round(_was - _u.hp, 6)))
        _was = _u.hp
_part = round(apply_damage(20.0, _u.armor, _u.resistance, magical=True), 6)
check("they fly for 0.4 s, and each bites for 120 Magical damage in six parts over 3 s",
      _fly == LEECH_FLIGHT * A.tick_hz and _hits == [(25 * k, _part) for k in range(1, 7)], f"{_fly}, {_hits}")
check("as it ends a Leech hatches where its carrier stands",
      _b.tick_count - _t1 == 150 and len(_young(_b)) == 3
      and min(_math.dist(a.pos, _u.pos) for a in _young(_b)) < 24.0,
      f"{_b.tick_count - _t1}, {[a.pos for a in _young(_b)]}")
_leech = _young(_b)[0]
_at = _leech.pos
for _ in range(100):
    _b.step()
check("a Leech is a body in the way that does nothing and that nothing goes for or reaches",
      _leech.pos == _at and _leech.stands and not _leech.alive
      and all(o not in _b.foes_of(_us[0], None) for o in _young(_b))
      and not any(o.inert for o in _targets_in_radius(_b, _us[0], 500.0, 1)))

_b, _ls, _us, _acts = _lure(4)
_shoot = _acts["LeechSummon"]
_until(_b, lambda: _bite_of(_us[0]))
_n0, _end0 = _bite_of(_us[0]).eggs, _bite_of(_us[0]).end
for _ in range(50):
    _b.step()
for _a in _us[2:]:
    _a.dots = []
_b.shoot_leeches(_ls, _shoot)
_to = [_b.agents.index(s.target) for s in _b.leeches]
check("the units without one come first, then those that carry one",
      set(_to[:2]) == {2, 3} and set(_to[2:]) == {0, 1} and len(_to) == 4, f"{_to}")
_until(_b, lambda: not _b.leeches)
_d = _bite_of(_us[0])
check("a second one starts the 3 s over and adds a Leech, and the bites keep their beat",
      (_n0, _d.eggs, _d.end - _end0) == (1, 2, 70) and sum(d.key == LEECH_KEY for d in _us[0].dots) == 1,
      f"{_n0}, {_d.eggs}, {_d.end - _end0}")
_was = len(_young(_b))
_until(_b, lambda: not _bite_of(_us[0]))
check("and both hatch together", sum(_math.dist(a.pos, _us[0].pos) < 24.0 for a in _young(_b)) >= 2
      and len(_young(_b)) - _was == 6, f"{len(_young(_b)) - _was}")

_b, _ls, _us, _acts = _lure(3)
_us[0].status_evasions = [(100.0, 2)]
_until(_b, lambda: _b.leeches)
_until(_b, lambda: not _b.leeches)
check("a leech is a Negative status: Status Evasion turns it away, and nothing hatches",
      [bool(_bite_of(a)) for a in _us] == [False, True, True])
_us[1].hp = 0.0
_at = _us[1].pos
_b.step()
check("a carrier that dies lets its Leech out at once, where it fell",
      len(_young(_b)) == 1 and _math.dist(_young(_b)[0].pos, _at) < 24.0 and not _us[1].alive)
_ls.hp = 0.0
_until(_b, lambda: not _bite_of(_us[2]), 200)
check("and they hatch though the LeechSummoner is dead", len(_young(_b)) == 2 and not _ls.living)


def _larder(missing, gap=60.0, **status):
    """A LeechSummoner without `missing` health, with a Leech `gap` from its body
    and a unit that does nothing between them."""
    b, ls, (u,), _ = _lure(1)
    _only(ls, "CollectLeeches")
    ls.hp = ls.max_hp - missing
    leech = b.summon(ls, "Leech", 1, at=(120.0, 100.0), temporary=True)
    leech.inert = True
    ls.x, ls.y = leech.x + leech.spec.body + ls.spec.body + gap, leech.y
    u.x, u.y = (leech.x + ls.x) / 2.0, leech.y
    for name, seconds in status.items():
        ls.apply_status(name, seconds)
    return b, ls, leech, u


for _missing, _want in ((1999.0, False), (2001.0, True)):
    _b, _ls, _l, _ = _larder(_missing)
    _ate = _until(_b, lambda: not _l.living, 600)
    check(f"with {_missing:g} health missing it {'eats' if _want else 'leaves'} the Leech",
          _ate is _want and (_ls.x < 170.0) is _want, f"{_ate}, at {_ls.x:g}")
_b, _ls, _l, _u = _larder(9000.0)
_ys, _hp0, _n = [], _ls.hp, len(_b.agents)
while _l.living and _b.tick_count < 600:
    _b.step()
    _ys.append(_ls.y)
check("it walks straight through whoever is in between",
      not _l.living and max(abs(y - _l.y) for y in _ys) < 1e-6 and _ls.x < _u.x + 40.0, f"{_ls.pos}")
check("eating heals 4000 and takes no mana, and the Leech is gone without a death",
      _ls.hp == _hp0 + 4000.0 and _ls.mana == _ls.spec.mana and _l.death_handled and len(_b.agents) == _n,
      f"{_ls.hp - _hp0}")
_gap = _ls.x - _l.x - _ls.spec.body - _l.spec.body
check("from no more than 8 away", _gap <= 8.0, f"{_gap:.2f}")
_b, _ls, _l, _ = _larder(9000.0, silence=30.0)
check("silence does not stop it from eating", _until(_b, lambda: not _l.living, 600))
_b, _ls, _l, _ = _larder(9000.0, anti_heal=30.0)
_hp0 = _ls.hp
_until(_b, lambda: not _l.living, 600)
check("under AntiHeal a Leech costs it that much Magical damage",
      abs(_hp0 - _ls.hp - apply_damage(4000.0, _ls.armor, _ls.resistance, magical=True)) < 1e-6,
      f"{_hp0 - _ls.hp:.1f}")
_b, _ls, _l, _ = _larder(9000.0, gap=100.0)
_f = _ls.actions[0]
_until(_b, lambda: _ls.running, 100)
_first = _f.search_at - _b.tick_count
check("it looks for the nearest Leech again after 5 s, not before",
      abs(_first - LEECH_SEARCH * A.tick_hz) <= 1, f"{_first}")

# `C_Team.CheckDeath`: a side with nothing left but Temporary units has lost.
# `C_SummonSkill` makes them so on the player's side alone, the class skills on
# both, and a Leech is one on either.
_b, _ls, _us, _ = _lure(3)
_until(_b, lambda: _young(_b))
_ls.hp = 0.0
_res = _b.run()
check("Leeches do not keep their side in the fight", _res.winner == 0 and len(_young(_b)) == 3,
      f"winner {_res.winner} after {_res.ticks} ticks")


def _orphans(side, squad, cls, foes=("Mancrack",)):
    """What `cls` counts for once the units that made it are dead: the unit, and
    whether the fight ends on the next tick."""
    b = _cast_fight(0, squad, list(foes))
    _until(b, lambda: any(a.summoned and a.spec.cls == cls and not a.spawning for a in b.agents))
    new = next(a for a in b.agents if a.summoned and a.spec.cls == cls)
    for a in b.agents:
        if a.team == side and not a.summoned:
            a.hp = 0.0
    t0 = b.tick_count
    b.a = dataclasses.replace(A, max_fight_seconds=(t0 + 20) / A.tick_hz)
    res = b.run()
    return new, res.winner == 1 - side and res.ticks - t0 <= 2


_z, _over = _orphans(1, ["broadsword"], "Zombie", ["Necromancer"])
check("an enemy Necromancer's Zombie fights on without it", _z.living and _z.counts and not _over)
_b = _cast_fight(0, ["broadsword"], ["Necromancer"])
for _a in _b.agents:
    _a.team = 1 - _a.team
_until(_b, lambda: any(a.summoned for a in _b.agents))
_z = next(a for a in _b.agents if a.summoned)
check("one on the player's side would be Temporary", _z.team == 0 and _z.living and not _z.counts)
_tw, _over = _orphans(0, [_sci] * 3, "SciTower")
check("a squad with only its SciTower left has lost, though the tower stands",
      _tw.living and _tw.temporary and _over)
_mega = _novice_fight(5, "Novice", 3, seed=2)[2]
_until(_mega, lambda: any(a.spec.cls == "MegaNovice" for a in _mega.agents), 200)
_b = _touching(0, "PoringMedium", players=1, enemy_hp=1.0)
_until(_b, lambda: any(a.summoned for a in _b.agents))
check("a MegaNovice and what a unit turns into as it dies are not Temporary",
      all(a.counts for a in _mega.agents if a.spec.cls == "MegaNovice")
      and all(a.counts for a in _b.agents if a.summoned and a.living))

if _core_available():
    for _label, _squad, _foes, _kw, _need in (
            ("a LeechSummoner that eats", ["broadsword"] * 6, ["LeechSummoner"], dict(hp=8.0), "ate"),
            ("two that shoot at the same units", ["shield"] * 3 + ["crossbow"] * 2, ["LeechSummoner"] * 2,
             dict(hp=12.0), "second"),
            ("one that dies with leeches out", ["gun"] * 6, ["LeechSummoner", "Plant"],
             dict(hp=8.0, frail=True), "orphan"),
            ("leeches on units that die", ["broadsword"] * 4, ["LeechSummoner"], {}, "early"),
            ("Tanks that turn leeches away (Status Evasion)", ["shield"] * 4, ["LeechSummoner"],
             dict(hp=8.0, evade=True), "evaded")):
        _tally = collections.Counter()

        def _watched(seed, squad=_squad, foes=_foes, kw=_kw, tally=_tally):
            kw = dict(kw)
            evade, frail = kw.pop("evade", False), kw.pop("frail", False)
            b = _leech_fight(squad, foes, seed=seed, **kw)
            if evade:
                for a in b.agents[:len(squad)]:
                    a.status_evasions = [(40.0, 2)]
            if frail:
                b.agents[len(squad)].hp *= 0.045      # it dies after its first cast
            land, hatch, eat = b._leech_lands, b.hatch, b.eat_leech

            def _leech_lands(shot):
                had = sum(d.eggs for d in shot.target.dots)
                land(shot)
                tally["second"] += had > 0 and sum(d.eggs for d in shot.target.dots) > had
                tally["evaded"] += shot.target.alive and sum(d.eggs for d in shot.target.dots) == had

            def _hatch(ag, d):
                tally["early"] += ag.hp <= 0.0
                tally["orphan"] += not d.mother.living
                hatch(ag, d)

            def _eat(ag, act):
                tally["ate"] += 1
                eat(ag, act)
            b._leech_lands, b.hatch, b.eat_leech = _leech_lands, _hatch, _eat
            return b
        _ok, _err = _both(_watched, seeds=5, apart=int(_need == "second"))
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01 and _tally[_need] > 0,
              f"damage error {_err:.4f}%, {dict(_tally)}")

print("\n== fear and Panic ==")
# `C_PanicSkill` frightens its own unit, and NC-Fear is the run it goes on
# (notes/reference-sim.md, "Panic and NC-Fear").
from sim.battle import FEAR_CORNERS as _FEAR_CORNERS
from sim.battle import FEAR_LOOK as _FEAR_LOOK


def _scared(cls, at, foes, secs=None):
    """A unit of `cls` at a place against units at others that do nothing,
    frightened for `secs` when that is given."""
    b = _cast_fight(0, ["broadsword"] * len(foes), [cls])
    ag = b.agents[-1]
    for o, (o.x, o.y) in zip(b.agents, foes):
        _only(o)
    ag.x, ag.y = at
    if secs is not None:
        _only(ag, "attack")
        ag.apply_status("panic", secs)
    return b, ag, b.agents[:-1]


_b, _r, (_f,) = _scared("Rat", (240.0, 98.5), [(440.0, 98.5)])
_free = _r.speed
_until(_b, lambda: _r.has("panic"), 200)
check("a Rat frightens itself, wherever its enemies are, and gets 50% more speed and no taunt",
      _b.tick_count < A.tick_hz and not _f.has("panic") and not _f.taunts
      and abs(_r.speed / _free - 1.5) < 1e-9, f"tick {_b.tick_count}, {_r.speed / _free:.3f}")
_runs = _until(_b, lambda: _r.fear.cowers, 1500)
_corner = min((ROOM.to_world(*c) for c in _FEAR_CORNERS), key=lambda c: _math.dist(c, _r.pos))
check("it runs from the nearest enemy to a corner of the room and cowers there",
      _runs and _corner[0] < 20.0 and _math.dist(_corner, _r.pos) < _r.spec.body, f"{_r.pos}")
_at, (_f.x, _f.y) = _r.pos, (_r.x + 30.0, _r.y)
for _ in range(100):
    _b.step()
check("where it stays, whoever comes near", _r.pos == _at and not _r.running)

for _gap, _want in ((44.0, True), (46.0, False)):
    _b, _s, (_f,) = _scared("PoringSmall2", (240.0, 98.5), [(0.0, 98.5)])
    _f.x = _s.x - _s.spec.body - _f.spec.body - _gap
    _only(_s, "Panic")
    _b.step()
    check(f"a slime {'panics' if _want else 'stays calm'} with an enemy {_gap:g} from its body",
          _s.actions[0].swinging is _want)

# The taunt that comes with it: who already has a taunter keeps its target.
_b, _s, (_n, _t, _o, _far) = _scared(
    "PoringSmall2", (240.0, 98.5), [(210.0, 98.5), (240.0, 130.0), (240.0, 60.0), (30.0, 98.5)])
_mate = _b.summon(_s, "Rat", 1, at=(300.0, 98.5))
_only(_mate)
for _u in (_n, _t, _o, _far):
    _u.target = _mate
_o.taunts = [(_mate, 50.0)]
_act = next(a for a in _s.actions if a.name == "Panic")
_act.effect(_act, _s, _b)
check("its taunt reaches those within 80, who drop their target unless somebody else has them taunted",
      [_u.target for _u in (_n, _t, _o, _far)] == [None, None, _mate, _mate]
      and [[x is _s for x, _ in _u.taunts] for _u in (_n, _t, _o, _far)] == [[True], [True], [False, True], []],
      f"{[(_u.target and _u.target.spec.name, len(_u.taunts)) for _u in (_n, _t, _o, _far)]}")

# Where to: the wall straight away from the enemy while that is far off on both
# axes, and the corner nearest to that direction once it is not.
_b, _r, (_f,) = _scared("Rat", (240.0, 98.5), [(200.0, 88.5)], secs=2.0)
_b.step()
_first = _r.fear.place
check("a frightened unit makes for the wall straight away from the nearest enemy",
      _first == (465.0, 158.5), f"{_first}")
_f.x = 400.0
_n = 1
while _r.fear.place == _first and _n < 100:
    _b.step()
    _n += 1
check("and looks where to run again after half a second",
      _n == int(_FEAR_LOOK * A.tick_hz) + 1 and _r.fear.place[0] < 240.0, f"{_n} ticks, {_r.fear.place}")
_until(_b, lambda: not _r.has("panic"), 200)
_ended = _b.tick_count, _r.fear, _r.target
check("when the fear is over it goes for its enemy again",
      _ended == (int(2.0 * A.tick_hz), None, _f) and _until(_b, lambda: _b.damage_done[1] > 0.0, 200),
      f"tick {_ended[0]}")

_b, _r, (_f,) = _scared("Rat", (240.0, 98.5), [(200.0, 98.5)], secs=5.0)
for _ in range(20):
    _b.step()
_r.apply_status("stun", 0.5)
_b.step()
_at = _r.pos
for _ in range(10):
    _b.step()
_stood = _r.pos == _at and _r.fear is None
check("a stun holds it, and it runs on after", _stood and _until(_b, lambda: _r.running, 40))

# Three in one corner: each stops short of those that cower there.
_b, _r, (_f,) = _scared("Rat", (60.0, 98.5), [(200.0, 98.5)], secs=60.0)
_pack = [_r] + [_b.summon(_r, "Rat", 1, at=(66.0, 98.5 + k)) for k in (-12.0, 12.0)]
for _u in _pack[1:]:
    _only(_u)
    _u.spawning = False
    _u.apply_status("panic", 60.0)
_all = _until(_b, lambda: all(u.fear is not None and u.fear.cowers for u in _pack), 2000)
_apart = min(_math.dist(u.pos, o.pos) for u in _pack for o in _pack if u is not o)
check("those that cower leave each other room", _all and _apart > 0.9 * _r.spec.body, f"{_apart:.1f}")

if _core_available():
    def _panic_mutation(seed):
        """Four Novices with WheelOfFortune's Panic (5) and four Shooters."""
        rng = random.Random(seed)
        t0 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, "Novice", 1, name="Novice") for _ in range(4)]
                    + build_player_squad(_STRICT, [("crossbow", 1)] * 4), 0, "p", rng)
        t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, "Mancrack", 1, name="Mancrack")
                                   for _ in range(4)], 1, "e1", rng)
        apply_class_skills(_STRICT, t0, [_MBY[5]])
        apply_to_agents(t0, [_MBY[5]], random.Random(seed))
        return Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)

    for _label, _build in (
            ("Rats that run", lambda s: _cast_fight(s, ["broadsword"] * 4 + ["crossbow"] * 2,
                                                    ["Rat"] * 3 + ["Mancrack"] * 2, hp=400.0)),
            # With a crowd after two of them, a nudge of 1e-7 to where the units
            # start changes the reference's own fight in 32 of 48 seeds.
            ("a slime that runs and taunts", lambda s: _cast_fight(
                s, ["broadsword"] * 2, ["PoringSmall2"], hp=600.0)),
            ("Novices with Panic (5)", _panic_mutation),
            ("fear from hits (14)", lambda s: _mut_fight([14], seed=s)[2])):
        _runs = collections.Counter()

        def _seen_run(seed, build=_build, tally=_runs):
            b = build(seed)
            flee = b.flee

            def _flee(ag):
                flee(ag)
                tally["ran"] += ag.running
                tally["cowered"] += ag.fear is not None and ag.fear.cowers
            b.flee = _flee
            return b
        _ok, _err = _both(_seen_run, seeds=5)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01 and _runs["ran"] > 0,
              f"damage error {_err:.4f}%, {dict(_runs)}")

print("\n== the toss ==")
# Toss (mutation 237 for the Thrower; the Claw's row 35 and the SkeletonHand's row
# 58). The thrower takes the nearest Throwable ally within 18 of their bodies, holds
# it from the event of its first clip (0.0833 s) and lets go as that clip ends
# (0.8333 s), at the place where an enemy drawn at random is then. The unit starts at
# 400 and stops there after d / 200 s, comes down once it is slower than 240, and
# 0.12 s after it touches the ground (0.1765 s into that clip) its own attack lands
# as Magical damage on every enemy within the row's radius of it.
def _throw(*xs, items=("throwing-grenade", "broadsword"), muts=(237,)):
    """A thrower ready to cast at (100, middle), the other items 20 to its right, and
    stunned Mancracks at `xs`. Nobody does anything but throw."""
    team, foes, b = _mut_fight(list(muts), foes=len(xs), loadout=[(i, 1) for i in items])
    for ag in b.agents:
        ag.apply_status("stun", 1e6)
        ag.y = _hh / 2
    team[0].statuses.clear()
    team[0].x, team[0].mana = 100.0, team[0].spec.mana
    for o in team[1:]:
        o.x = 120.0
    for o, x in zip(foes, xs):
        o.x, o.hp = x, 1e5
    _only(team[0], "Toss")
    return b, team, foes, team[0].actions[0]


_tb, (_th, _un), (_m1,), _ts = _throw(300.0)
_full = _th.mana
_seen, _path = {}, []
while "up" not in _seen and _tb.tick_count < 200:
    _tb.step()
    _t = _un.thrown
    for _k, _on in (("start", _t is not None), ("caught", _t is not None and _t.caught),
                    ("thrown", _un.flung), ("down", "thrown" in _seen and not _un.aloft),
                    ("hit", _m1.hp < 1e5), ("up", "down" in _seen and _t is None)):
        if _on:
            _seen.setdefault(_k, _tb.tick_count)
    if _seen.get("start") == _tb.tick_count:
        _at_start = _th.mana, _ts.cooldown_left
    if _seen.get("thrown") == _tb.tick_count:
        _hand, _after, _d = (_un.x - _th.x, _th.y - _un.y), _th.mana, _math.hypot(
            _m1.x - _un.x, _m1.y - _un.y)
    if _un.flung:
        _path.append((_un.x, _un.y))
_from = _seen["start"]
check("Toss reserves its mana at the start and pays as the unit leaves the hand",
      _at_start[0] == _full and _after == _full - _ts.mana_cost == _full - 50.0,
      f"{_full}, {_at_start}, {_after}")
check("its cooldown of 23 s runs from the start", 22.9 < _at_start[1] <= 23.0, f"{_at_start[1]}")
check("the unit is caught 0.08 s into the throw and leaves the hand at (10, 8) after 0.84 s",
      _seen["caught"] - _from == 4 and _seen["thrown"] - _from == 42
      and max(abs(_hand[0] - 10.0), abs(_hand[1] - 8.0)) < 1e-6, f"{_seen}, hand {_hand}")
_moved = [_math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(_path)]
_moved = [m for m in _moved if m > 1e-9][:-1]
check("it leaves at 400 a second and slows down by 80000 / d",
      abs(_moved[0] - 8.0) < 1e-6
      and all(abs((a - b) - 80000.0 / _d * 0.02 ** 2) < 1e-6 for a, b in itertools.pairwise(_moved)),
      f"{_moved[:3]}")
_stop = max(_math.hypot(p[0] - _path[0][0], p[1] - _path[0][1]) for p in _path)
check("and stops where the enemy was, d / 200 s on", abs(_stop - _d) < 0.05 * _d
      and abs(len(_moved) * 0.02 - _d / 200.0) < 0.05, f"{_stop:.1f} of {_d:.1f}, {len(_moved)} ticks")
check("its own attack lands once, as Magical, 0.12 s after it touches the ground",
      abs(1e5 - _m1.hp - _un.damage * (1.0 - _m1.spec.resistance)) < 0.02
      and _m1.spec.armor > 0.0
      and _seen["hit"] - _seen["down"] == 6, f"{1e5 - _m1.hp} of {_un.damage}, {_seen}")
check("it gets up in a free place once its clip of 0.82 s is over",
      _seen["up"] - _seen["down"] == 32
      and _math.hypot(_un.x - _m1.x, _un.y - _m1.y) >= _un.spec.body + _m1.spec.body, f"{_seen}")

_tb, (_th, _un), (_m1,), _ts = _throw(300.0)
_until(_tb, lambda: _un.thrown is not None, 10)
_open = _un.alive
_until(_tb, lambda: _un.aloft, 10)
_hp = _un.hp
_landed = _tb.hit(1, _un, 50.0, attacker=_m1)
check("the unit can be hit until it is caught, and not from then on",
      _open and not _landed and _un.hp == _hp and not _un.alive and _un.living)
_th.apply_status("stun", 1.0)
_was = _th.mana
_tb.step()
check("a stun breaks the throw off: the unit is let go where it stood and nothing is paid",
      _un.thrown is None and _th.toss is None and _un.alive and (_un.x, _un.y) == (120.0, _hh / 2)
      and _th.mana == _was)

_tb, (_th, _un), (_m1,), _ts = _throw(300.0)
_until(_tb, lambda: _un.flung, 60)
_tb.push(_un, _un.x + 1.0, _un.y, 200.0, -240.0)
_th.hp = 0.0
_until(_tb, lambda: _un.thrown is None, 120)
check("once it is in the air neither a push nor the thrower's death stops it",
      _un.knockback is None and _un.x > 240.0 and _m1.hp < 1e5, f"{_un.x:.1f}")

_tb, (_th, _un), _ms, _ts = _throw(300.0, 307.0, 340.0)
_until(_tb, lambda: _un.thrown is not None and _un.thrown.foe is not None, 10)
_un.thrown.foe = _ms[0]
_until(_tb, lambda: _un.flung and _un.thrown is not None and _ms[0].hp < 1e5, 120)
check("everybody within the radius of it is hit, and nobody farther away",
      _ms[0].hp == _ms[1].hp < 1e5 == _ms[2].hp, f"{[1e5 - m.hp for m in _ms]}")

_picks = set()
for _seed in range(30):
    _tb, (_th, _un), _ms, _ts = _throw(200.0, 300.0, 400.0)
    _tb.rng = random.Random(_seed)
    _ms[2].hp = 0.0
    _until(_tb, lambda: _un.thrown is not None and _un.thrown.caught, 10)
    _picks.add(_ms.index(_un.thrown.foe))
check("it is thrown at any living enemy, the nearest or not", _picks == {0, 1}, f"{_picks}")

_got, _walks = [], False
for _far, _throwable in ((33.9, True), (34.2, True), (20.0, False)):
    _tb, (_th, _un), (_m1,), _ts = _throw(400.0)
    _un.x, _un.spec = 100.0 + _far, dataclasses.replace(_un.spec, throwable=_throwable)
    _tb.step()
    _got.append(_un.thrown is not None)
    _walks |= _th.x != 100.0
check("only a Throwable ally within 18 of their bodies is taken, and the thrower does not walk to one",
      _got == [True, False, False] and not _walks, f"{_got}")

# At a wall it stops at once.
_tb, (_th, _un), (_m1,), _ts = _throw(470.0)
_until(_tb, lambda: _un.flung, 60)
_un.thrown.dx, _un.thrown.dy = -1.0, 0.0
_until(_tb, lambda: _un.thrown.speed == 0.0, 60)
check("a wall stops it at once", _un.x <= _un.spec.size * 8.0 and _un.thrown is not None, f"{_un.x}")


def _hand_throw(cls, seed=0):
    """An enemy ready to throw, a stunned broadsword next to it and another
    far away."""
    b, (h,), (p, q) = _pen(cls, foes=2)
    h.statuses.clear()
    h.x, h.y, h.mana = 240.0, _hh / 2, h.spec.mana
    p.x, p.y, q.x, q.y = 262.0, _hh / 2, 40.0, 40.0
    p.hp = q.hp = 1e5
    _only(h, next(a.name for a in h.actions if "Toss" in a.name))
    b.rng = random.Random(seed)
    return b, h, p, q


_places = []
for _seed in range(20):
    _tb, _h, _p1, _p2 = _hand_throw("Claw", _seed)
    _until(_tb, lambda: _p1.flung, 100)
    _to = _p1.thrown.place
    _until(_tb, lambda: _p1.thrown is None, 200)
    _places.append((*_to, _p1.hp, _p2.hp))
check("a Claw throws an enemy at a random place of the layout, and nobody is hurt",
      all(0.0 <= x <= 480.0 and 0.0 <= y <= 192.0 and h1 == h2 == 1e5 for x, y, h1, h2 in _places)
      and len({x for x, *_ in _places}) == 20
      and max(x for x, *_ in _places) - min(x for x, *_ in _places) > 240.0,
      f"{[(round(x), round(y)) for x, y, *_ in _places[:4]]}")

_ends = []
for _x in (200.0, 280.0):
    _tb, _h, _p1, _p2 = _hand_throw("SkeletonHand")
    _h.x, _p1.x = _x, _x + 22.0
    _until(_tb, lambda: _p1.flung, 100)
    _from, _gone = _tb.tick_count, not _p1.alive
    _until(_tb, lambda: _p1.hp < 1e5, 60)
    _back = _tb.tick_count - _from
    _lost = 1e5 - _p1.hp
    _until(_tb, lambda: _p1.thrown is None, 100)
    _ends.append((_gone, round(_p1.x), _back, round(_lost, 2), _tb.tick_count - _from - _back))
check("a SkeletonHand's portal is at the other end of the room, 0.2 s and 446 Magical damage away",
      [e[:4] for e in _ends] == [(True, 456, 10, 446.0), (True, 24, 10, 446.0)], f"{_ends}")
check("and the unit lies there for its landing clip", {e[4] for e in _ends} == {41}, f"{_ends}")

if _core_available():
    # The same fights in both engines, a throw in most of them.
    for _name, _lo, _enemy, _muts in (
            ("Throwers", [(_item_for("Thrower"), 1)] * 3 + [("broadsword", 1)] * 3, "Mancrack", [237]),
            ("Throwers with MultiCast", [(_item_for("Thrower"), 1)] * 5, "Mancrack", [237, 301])):
        _landed, _same, _gap = 0, True, 0.0
        for _seed in range(8):
            _bs = [_mut_fight(_muts, seed=_seed, loadout=_lo, enemy=_enemy)[2] for _ in range(2)]
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _landed += _bs[0].casts.get("Toss", 0)
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core throws as the oracle does: {_name}, health and all",
              _landed > 0 and _same and _gap < 1e-2, f"{_landed} throws, health gap {_gap:.1e}")

print("\n== SuperPunch, and what a cast gives back ==")
# SuperPunch (212): an active skill with no tree. Off cooldown and with the mana for
# it, the unit pays, and `damageMult` is multiplied by the row's `mult` until its next
# physical damage is created. This row: 5 s, 20 mana, twice the damage.
def _puncher(cls="Tank", muts=(212,), mana=1e4, x=20.0, **foe):
    """One unit that attacks a Mancrack that is stunned and stands `x` away."""
    (u,), (m,), b = _mut_fight(list(muts), item=_item_for(cls), n=1, foes=1)
    m.spec = dataclasses.replace(m.spec, **{"armor": 0.0, "resistance": 0.0, "health": 1e6, **foe})
    m.hp, m.evasions = 1e6, []
    m.apply_status("stun", 1e6)
    u.spec = dataclasses.replace(u.spec, mana=1e6)
    u.mana, u.x, u.y, m.x, m.y = mana, 100.0, 100.0, 100.0 + x, 100.0
    return b, u, m


def _blows(b, u, m, seconds):
    """The time of each loss of health of `m`, and how many times the attack's damage."""
    out, hp = [], m.hp
    while b.tick_count < seconds * 50:
        b.step()
        if m.hp < hp:
            out.append((b.tick_count, round((hp - m.hp) / u.damage, 3)))
        hp = m.hp
    return out


_b, _u, _m = _puncher()
_b.step()
_paid = _u.mana, _u.fury_mult, _u.punch.cooldown_left
_got = _blows(_b, _u, _m, 20.0)
check("SuperPunch takes its 20 mana at once and doubles the damage",
      _paid == (1e4 - 20.0, 2.0, 5.0), f"{_paid}")
# Ready again 250 ticks after each payment, and it waits for the next attack.
_want, _ready, _paid_at = [], 1, []
for _t, _ in _got:
    _on = _t >= _ready
    _want.append((_t, 2.0 if _on else 1.0))
    if _on:
        _paid_at.append(_ready)
        _ready = max(_ready + 250, _t + 1)
check("the next attack alone gets it, and it is there again 5 s after it was paid for",
      _got == _want and len(_paid_at) == 4 and len(_got) > 8, f"{_got}")
check("one payment for each", _b.casts["SuperPunch"] * 20.0 == 1e4 - _u.mana, f"{_b.casts}")

_b, _u, _m = _puncher(mana=19.0)
check("without the mana it does nothing",
      {k for _, k in _blows(_b, _u, _m, 8.0)} == {1.0} and _u.mana == 19.0)
_states = {}
for _st in ("stun", "silence", "panic"):
    _b, _u, _m = _puncher()
    _u.apply_status(_st, 1.0)
    _b.step()
    _states[_st] = _u.punch.loaded
check("a stunned unit gets ready for it, and one that cannot cast does not",
      _states == {"stun": True, "silence": False, "panic": False}, f"{_states}")

_b, _u, _m = _puncher("Thrower", x=60.0)
_until(_b, lambda: _b.projectiles, 200)
_shot = _b.projectiles[0].damage / _u.damage, _u.fury_mult, _u.punch.loaded
check("a shot takes it along at its launch", _shot == (2.0, 1.0, False) and _m.hp == 1e6, f"{_shot}")
_b, _u, _m = _puncher()
_m.evasions = [(100.0, 100.0, False)]
_until(_b, lambda: _u.punch.loaded, 5)
_was = _until(_b, lambda: not _u.punch.loaded, 200)
check("an attack that is evaded has used it up", _was and _m.hp == 1e6 and _u.fury_mult == 1.0)
_b, _u, _m = _puncher()
_b.step()
_b.add_stat_buff(_u, 60.0, (("damage", 50.0, True),))
_blows(_b, _u, _m, 2.0)
check("a percentage on Damage writes the multiplier anew, and the end of the punch divides it",
      _u.fury_mult == 0.5, f"{_u.fury_mult}")

_free = []
for _muts in ((212, 301), (212, 214), (214, 212)):
    _b, _u, _m = _puncher(muts=_muts)
    _u.on_cast = [(n, {**p, "chance": 100}) for n, p in _u.on_cast]
    _hits = _blows(_b, _u, _m, 10.0)
    _free.append((_u.mana, {k for _, k in _hits}, _u.punch.cooldown))
check("MultiCast gives its mana and its cooldown back, and every attack is one",
      _free[0] == (1e4, {2.0}, 5.0), f"{_free[0]}")
check("CooldownReduction (10% here) shortens its cooldown, held before it or after",
      _free[1] == _free[2] and _free[1][2] == 4.5, f"{_free[1:]}")
_stuns = [next(x.cooldown for x in _puncher(muts=_k)[1].actions if x.name == "Stun")
          for _k in ((208, 214), (214, 208))]
check("and off a skill that a later mutation brings", _stuns[0] == _stuns[1] < 13.0, f"{_stuns}")

# `C_MultiCastSkill.MakeFreeCast` is a refund. The unit casts again by itself.
_team, (_m,), _b = _mut_fight([], item=_item_for("Mage"), n=3, foes=1)
_m.spec = dataclasses.replace(_m.spec, health=1e6, resistance=0.0)
_m.hp, _u = 1e6, _team[0]
_m.apply_status("stun", 1e6)
for _k, _a in enumerate(_team):
    _a.x, _a.y, _a.mana = 100.0, 60.0 + 30.0 * _k, _a.spec.mana if _k == 0 else 0.0
    _only(_a, "Mage")
_m.x, _m.y = 130.0, 60.0
_act = _u.actions[0]
_u.on_cast = [("MultiCast", {"chance": 100, "saveManaPercent": 100, "saveCooldownPercent": 100})]
_until(_b, lambda: _m.hp < 1e6, 200)
check("a cast that MultiCast makes free lands once and is ready again",
      1e6 - _m.hp == _act.params["damage"] and _u.mana == _u.spec.mana and _act.cooldown_left == 0.0,
      f"{1e6 - _m.hp} damage, {_u.mana} mana, {_act.cooldown_left} s")

# `C_BombCSkill.ExplodeAddon.GetDamage` asks for Magical damage.
_bombs = []
for _armor, _res in ((0.0, 0.0), (1000.0, 0.0), (0.0, 0.5)):
    _team, (_m,), _b = _mut_fight([], item=_item_for("Thrower"), n=2, foes=1)
    _m.spec = dataclasses.replace(_m.spec, health=1e6, armor=_armor, resistance=_res)
    _m.hp, _u = 1e6, _team[0]
    _m.apply_status("stun", 1e6)
    _u.mana = _u.spec.mana
    for _a in _team:
        _only(_a, "Bomb")
    _u.x, _u.y, _m.x, _m.y = 100.0, 100.0, 150.0, 100.0
    _until(_b, lambda: _m.hp < 1e6, 200)
    _bombs.append(1e6 - _m.hp)
check("the Thrower's bomb is magic: armour does not stop it, resistance does",
      _bombs[0] == _bombs[1] > 0.0 and _bombs[2] == _bombs[0] / 2, f"{_bombs}")

if _core_available():
    for _name, _lo, _enemy, _muts in (
            ("Tanks", [(_item_for("Tank"), 1)] * 4, "Dalek", [212]),
            ("Throwers", [(_item_for("Thrower"), 1)] * 4, "Mancrack", [212]),
            ("a mixed squad with MultiCast and CooldownReduction",
             [(_item_for(c), 1) for c in ("Warrior", "Monk", "Scientist", "Dodger", "Thrower")],
             "Mancrack", [212, 301, 214, 208])):
        _loads, _same, _gap = 0, True, 0.0
        for _seed in range(8):
            _bs = [_mut_fight(_muts, seed=_seed, loadout=_lo, enemy=_enemy)[2] for _ in range(2)]
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _loads += _bs[0].casts.get("SuperPunch", 0)
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core punches as the oracle does: {_name}, health and all",
              _loads > 8 and _same and _gap < 1e-2, f"{_loads} punches, health gap {_gap:.1e}")

print("\n== Purification: a unit rids itself of what is bad for it ==")
from sim.battle import Cleanse, LeechShot
# Purification (241): another skill with no tree. This row: 3 s, 45 mana, Negative alone.
def _cleaner(cls="Tank", muts=(241,), mana=1e4, **foe):
    """`_puncher`'s fight, and the unit's Purification."""
    b, u, m = _puncher(cls, muts, mana, **foe)
    return b, u, m, next(s for s in u.treeless if s is not u.punch)


_b, _u, _m, _s = _cleaner()
_until(_b, lambda: False, 100)
_b.add_stat_buff(_u, 60.0, (("armor", 10.0, True),))
_until(_b, lambda: False, 100)
check("Purification waits for something to clear, and a bonus is not that",
      "Purification" not in _b.casts and _u.mana == 1e4 and len(_u.buffs) == 1)

_ends = {}
for _name, _do in (
        ("stun", lambda b, u, m: b.afflict(u, "stun", 9.0)),
        ("silence", lambda b, u, m: b.afflict(u, "silence", 9.0)),
        ("panic", lambda b, u, m: b.afflict(u, "panic", 9.0)),
        ("anti-heal", lambda b, u, m: b.afflict(u, "anti_heal", 9.0)),
        ("taunt", lambda b, u, m: u.taunts.append((m, 9.0))),
        ("burn", lambda b, u, m: b.burn(u, m, 1, 7, 90.0, 9.0, 9)),
        ("slow", lambda b, u, m: b.add_stat_buff(u, 9.0, (("speed", -20.0, True),)))):
    _b, _u, _m, _s = _cleaner()
    _b.add_stat_buff(_u, 60.0, (("armor", 10.0, True),))
    _do(_b, _u, _m)
    _b.step()
    _ends[_name] = (_u.mana, _s.cooldown_left, _b.casts.get("Purification"), len(_u.buffs),
                    any(_u.statuses.values()) or bool(_u.taunts) or bool(_u.dots))
check("every negative status goes at once for its 45 mana, stunned or silent or not",
      set(_ends.values()) == {(1e4 - 45.0, 3.0, 1, 1, False)}, f"{_ends}")

_b, _u, _m, _s = _cleaner()
_u.attack_tolls.append([-9, 5.0, 60.0])
_u.apply_status("empty", 60.0)
_u.dying_due = _b.tick_count + 10_000
_b.link_units([_u], 60.0, 10.0)
_until(_b, lambda: False, 20)
check("a mana toll, a link, a HealBot's empty tank and DyingDot are not negative statuses",
      "Purification" not in _b.casts and _u.attack_tolls and _u.has("empty") and _u.link is not None)

_b, _u, _m, _s = _cleaner()
_gone = []
for _ in range(400):
    if not _u.has("stun"):
        _b.afflict(_u, "stun", 60.0)
        _gone.append(_b.tick_count)
    _b.step()
check("the next one has to wait for the 3 s", [_t - _gone[1] for _t in _gone[1:4]] == [0, 150, 300],
      f"{_gone}")
_b, _u, _m, _s = _cleaner(mana=44.0)
_b.afflict(_u, "stun", 60.0)
_until(_b, lambda: False, 100)
_short = _u.has("stun") and _u.mana == 44.0
_u.mana = 45.0
_b.step()
check("and for the mana", _short and not _u.has("stun") and _u.mana == 0.0)

# The skill comes before the unit's tree, which never sees the stun.
_swings = []
for _stun, _mana in ((0.0, 1e4), (1.0, 1e4), (1.0, 0.0)):
    _b, _u, _m, _s = _cleaner(mana=_mana)
    _until(_b, lambda: False, 5)
    _b.afflict(_u, "stun", _stun)
    _swings.append([_t for _t, _ in _blows(_b, _u, _m, 6.0)])
check("a stun it clears does not break the swing, and one it cannot pay for does",
      _swings[0] == _swings[1] and _swings[0][0] < 20 and _swings[2][0] > 50, f"{_swings}")
_b, _u, _m, _s = _cleaner()
_u.target, _u.taunts = _m, [(_m, 9.0)]
_b._purify(_u, _s)
check("the taunter is dropped with its taunt", _u.target is None and not _u.taunts)
_b = _leech_fight(["broadsword"] * 2, ["LeechSummoner"])
_u, _s = _b.agents[0], next(a for a in _b.agents if a.team == 1)
_act = next(a for a in _s.actions if a.name == "LeechSummon")
_b._leech_lands(LeechShot(0, _u, _s, _act))
_u.treeless, _u.mana, _n = [Cleanse(3.0, 45.0)], 1e4, len(_b.agents)
_b._purify(_u, _u.treeless[0])
check("a bite that is cleared leaves its Leech all the same",
      not _u.dots and len(_b.agents) == _n + 1 and _b.agents[-1].inert)

_free = []
for _muts in ((241, 301), (241, 214), (214, 241)):
    _b, _u, _m, _s = _cleaner(muts=_muts)
    _u.on_cast = [(n, {**p, "chance": 100}) for n, p in _u.on_cast]
    _b.afflict(_u, "stun", 60.0)
    _b.step()
    _free.append((_u.mana, round(_s.cooldown_left, 6)))
check("MultiCast gives it back, and CooldownReduction (10% here) shortens it",
      _free == [(1e4, 0.0), (1e4 - 45.0, 2.7), (1e4 - 45.0, 2.7)], f"{_free}")
_first = []
for _muts in ((212, 241), (241, 212)):
    _b, _u, _m, _s = _cleaner(muts=_muts, mana=50.0)
    _b.afflict(_u, "stun", 60.0)
    _b.step()
    _first.append(sorted(set(_b.casts) - {"attack"}))
check("with mana for one of two, the mutation that came first gets it",
      _first == [["SuperPunch"], ["Purification"]], f"{_first}")

if _core_available():
    _everyone = [(_item_for(c), 1) for c in ("Warrior", "Monk", "Mage", "Dodger", "Thrower", "Shooter")]
    for _enemy, _muts, _foes in (
            ("Firestarter", [241], 2), ("AoeRanger", [241], 6), ("Orb", [241], 6),
            ("LeechSummoner", [241], 6), ("DeathKnight", [241], 6), ("AntiHealer", [241], 6),
            ("Scorpotaur", [212, 241, 301, 214], 6), ("Slower", [241, 212, 351], 6)):
        _casts, _same, _gap = 0, True, 0.0
        for _seed in range(6):
            _bs = [_mut_fight(_muts, seed=_seed, loadout=_everyone, enemy=_enemy, foes=_foes)[2]
                   for _ in range(2)]
            for _x in _bs:
                for _a in _x.agents[:6]:  # time for the enemy to cast, and mana for more than a punch
                    _a.spec = dataclasses.replace(_a.spec, health=20.0 * _a.spec.health, mana=5.0 * _a.spec.mana)
                    _a.hp, _a.mana = 20.0 * _a.hp, 5.0 * _a.mana
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _casts += _bs[0].casts.get("Purification", 0)
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(max(a.hp, 0.0) - max(float(h), 0.0))
                                 for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core cleanses as the oracle does: {_enemy} against {_muts}",
              _casts > 3 and _same and _gap < 5e-2, f"{_casts} casts, health gap {_gap:.1e}")

print("\n== Revival: a unit that dies comes back ==")
# Revival (246). This row: 120 mana, 20% of the health, once in 9999 s. A human takes
# half a second to die (25 ticks), and the effect gives it back 1.8 s later (90).
def _faller(cls="Tank", muts=(246,), mana=1e4, **revival):
    """`_puncher`'s fight, and the unit's Revival."""
    b, u, m = _puncher(cls, muts, mana)
    u.revival.__dict__.update(revival)
    return b, u, m, u.revival


def _down(b, u, hp=0.0):
    """The unit dies: the ticks until it is up again (None if it stays down)."""
    u.hp, t0 = hp, b.tick_count
    b.step()
    while u.reviving and not u.living:
        b.step()
    return b.tick_count - t0 - 1 if u.living else None


_b, _u, _m, _r = _faller()
_at, _full = (_u.x, _u.y), _u.max_hp
_time = _down(_b, _u)
check("a unit with the mana is back after its death and 1.8 s, where it fell",
      _time == 25 + 90 and (_u.x, _u.y) == _at, f"{_time} ticks")
check("with 20% of its health, and the mana it died with less the 120",
      abs(_u.hp - 0.2 * _full) < 1e-9 and _u.mana == 1e4 - 120.0, f"{_u.hp} of {_full}, {_u.mana}")
check("the bot, which has a death clip of its own, takes that long to die",
      abs(death_time(dataclasses.replace(_u.spec, attack=dataclasses.replace(
          _u.spec.attack, avatar="bot"))) - 1.86) < 0.01 and death_time(_u.spec) == 0.5)
_n = _b.tick_count
_hits = [_t - _n for _t, _ in _blows(_b, _u, _m, _n / 50.0 + 3.0)]
check("it lands for half a second, and fights on", _hits and 25 <= _hits[0] < 60, f"{_hits}")
check("the cooldown is over once in 9999 s: the second death is the last",
      _down(_b, _u) is None and not _u.living)

_ends = {}
for _name, _mana, _set in (("119 mana", 119.0, {}), ("120 mana", 120.0, {}),
                           ("on cooldown", 1e4, {"cooldown_left": 60.0}),
                           ("0.4 s short", 1e4, {"cooldown_left": 0.4})):
    _b, _u, _m, _r = _faller(mana=_mana, **_set)
    _u.hp = 0.0
    _b.step()
    _held = 0
    while _u.reviving and not _u.living:
        _held += 1
        _b.step()
    _ends[_name] = (_held, _u.living)
check("the mana is asked for at the death and the cooldown at the corpse, and it stands still meanwhile",
      _ends == {"119 mana": (0, False), "120 mana": (115, True), "on cooldown": (25, False),
                "0.4 s short": (25, False)}, f"{_ends}")

_res = {}
for _name, _cool in (("comes back", 0.0), ("does not", 60.0)):
    _b, _u, _m, _r = _faller(cooldown_left=_cool)
    _m.statuses.clear()
    _u.hp = 0.0
    _b._process_deaths()
    _out = _b.run()
    _res[_name] = (_out.winner, _out.ticks > 115, _b.casts.get("Revival", 0))
check("its side is not beaten before it is settled, and is once it stays down",
      _res["does not"] == (1, False, 0) and _res["comes back"] == (1, True, 1), f"{_res}")
_b, _u, _m, _r = _faller()
_m.hp = _u.hp = 0.0
_b._process_deaths()
_out = _b.run()
check("a winner's unit that is coming back is there after the fight",
      _out.winner == 0 and _u.living and abs(_u.hp - 0.2 * _u.max_hp) < 1e-9 and
      _u.mana == 1e4 - 120.0, f"{_out.winner}, {_u.hp}")

_b, _u, _m, _r = _faller()
_m.statuses.clear()
_u.hp = 0.0
_b.step()
_seen = set()
while _u.reviving:
    _seen.add(_m.target is _u and _b.pick_target(_m) is _u)
    _b.step()
check("nobody goes for it while it is down", _seen == {False})

_b, _u, _m, _r = _faller(value=70.0, percentage=False)
_down(_b, _u)
_flat = _u.hp
_b, _u, _m, _r = _faller(value=1e9, percentage=False)
_down(_b, _u)
check("without `percentage` it is that much health, up to the maximum",
      _flat == 70.0 and _u.hp == _u.max_hp, f"{_flat}, {_u.hp}")

_free = []
for _muts in ((246, 301), (246, 214)):
    _b, _u, _m, _r = _faller(muts=_muts)
    _u.on_cast = [(n, {**p, "chance": 100}) for n, p in _u.on_cast]
    _down(_b, _u)
    _free.append((_u.mana, _r.cooldown_left > 0.0, _r.cooldown < 9999.0))
check("MultiCast gives the cooldown back and not the mana, and CooldownReduction shortens it",
      _free == [(1e4 - 120.0, False, False), (1e4 - 120.0, True, True)], f"{_free}")

# A burn kills before the unit's tree runs, and the tree then calls it a corpse.
_ends = []
for _which in ("Revival", "ResurrectionChance"):
    _b, _u, _m, _r = _faller()
    if _which == "ResurrectionChance":
        _u.revival, _u.treeless, _u.resurrect = None, [], (100.0, 50.0, True)
    _b.burn(_u, _m, 1, 7, 1e9, 0.1, 1)
    _until(_b, lambda: False, 130)
    _ends.append((_u.living, _u.corpse, bool(_b.casts.get("attack"))))
check("one killed by a burn comes back like any other, to fight",
      _ends == [(True, False, True)] * 2, f"{_ends}")

if _core_available():
    _everyone = [(_item_for(c), 1) for c in ("Warrior", "Monk", "Mage", "Dodger", "Thrower", "Shooter")]
    for _enemy, _muts, _foes, _cool in (
            ("Firestarter", [], 2, 9999.0), ("LeechSummoner", [353], 6, 9999.0),
            ("DeathKnight", [], 6, 9999.0), ("AntiHealer", [241, 212], 6, 9999.0),
            ("Slower", [212, 351], 6, 2.0), ("Mancrack", [301, 214], 8, 0.5)):
        _casts, _same, _gap = 0, True, 0.0
        for _seed in range(6):
            _bs = [_mut_fight(_muts, seed=_seed, loadout=_everyone, enemy=_enemy, foes=_foes)[2]
                   for _ in range(2)]
            for _x in _bs:
                for _a in _x.agents[:6]:
                    _a.revival = Revival(_cool, 20.0, 20.0, True)
                    _a.treeless.append(_a.revival)
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _casts += _bs[0].casts.get("Revival", 0)
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(max(a.hp, 0.0) - max(float(h), 0.0))
                                 for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core brings back as the oracle does: {_enemy} against {_muts}",
              _casts > 3 and _same and _gap < 5e-2, f"{_casts} returns, health gap {_gap:.1e}")

print("\n== BeforeFightSummon: one more unit as the fight starts ==")
from sim.battle import LANDING_PUSH, summoned_agent
from sim.mutations import is_standard_zone, summon_place
for _i, _cls in ((249, "MancrackConsumable"), (250, "Zombie"), (251, "TomatoConsumable")):
    _t0, _t1, _b = _mut_fight([_i])
    _z = _t0[-1]
    check(f"mutation {_i} adds a {_cls}, whole, with all its mana, for this fight only",
          len(_t0) == 5 and _z.spec.cls == _cls and _z.team == 0 and _z.temporary and _z.summoned and _z.spawning
          and _z.hp == _z.spec.health and _z.mana == _z.spec.mana and not any(a.temporary for a in _t0[:-1]))
    # The same unit summoned between two ticks of a fight.
    _c = _mut_fight([])[2]
    _y = _c.summon(_c.agents[0], _cls, 1, _spawn_time(_cls), at=(_z.x, _z.y))
    _ticks = []
    for _bb, _u in ((_b, _z), (_c, _y)):
        _from = _bb.tick_count
        _until(_bb, lambda: not _u.spawning, 200)
        _ticks.append(_bb.tick_count - _from)
    check("it takes as long to appear as one summoned during a fight",
          _ticks[0] == _ticks[1] and abs(_ticks[0] / 50.0 - _spawn_time(_cls)) < 0.05,
          f"{_ticks} ticks, a clip of {_spawn_time(_cls)} s")
_t0 = _mut_fight([249, 251])[0]
check("two of them add two units", [a.spec.cls for a in _t0[4:]] == ["MancrackConsumable", "TomatoConsumable"])

# Where: `TryGetForwardPosition` in the standard zone, `TryGetRandomPosition` elsewhere.
def _places(layout, n=600):
    rng, grid = random.Random(0), Grid.from_layout(layout)
    zone = set(layout.zone("p"))
    at = [summon_place(layout, grid, 1, rng) for _ in range(n)]
    cells = {(int((y - grid.y0) // 24), int((x - grid.x0) // 24)) for x, y in at}
    return zone, cells, [(x - grid.x0) % 24 for x, _ in at]


_std = [lay for lay in LAYOUTS if lay.zone("p") and is_standard_zone(lay.zone("p"))]
_zone, _cells, _xs = _places(LAYOUT)
_front = max(c for _, c in _zone)
check("in the standard zone it lands in the column nearest the enemy, anywhere in a cell",
      LAYOUT in _std and _cells == {z for z in _zone if z[1] == _front} and len(_cells) == 7
      and min(_xs) < 1.0 and max(_xs) > 23.0, f"{sorted(_cells)}")
_odd = next(lay for lay in LAYOUTS if lay.id == 666)
_zone, _cells, _ = _places(_odd)
check("in another zone it lands in any of its cells", _odd not in _std and _cells == _zone,
      f"{len(_cells)} of {len(_zone)} cells")
_typed = next(lay for lay in _std if lay.type != 0)
_zone, _cells, _ = _places(_typed)
check("and in the standard zone of a room of another type too", _cells == _zone and len(_zone) == 49)
_by_pack = {lay.id: lay in _std and lay.type == 0 for lay in LAYOUTS}
_run = _RS.new(_STRICT, seed=1)
_use = collections.Counter(_by_pack[_run.pack_layout(p["ID"])] for p in _STRICT["EnemyPacks"]
                           if _run.pack_layout(p["ID"]) in _by_pack)
check("nearly every pack is met in a room with the standard zone",
      _use[False] <= 2 and _use[True] > 100, f"{dict(_use)}")

# The push: 70 a second, losing 150 a second.
def _landing(gap, team=1, sustain=1.0, muts=(249,)):
    """A stunned unit whose body is `gap` from the summon's: how far it is moved."""
    t0, t1 = [], []
    near_, far = (_HAgent(spec=s, team=team, x=0.0, y=0.0, hp=s.health)
                  for s in build_player_squad(_STRICT, [("broadsword", 1)] * 2))
    first = _HAgent(spec=near_.spec, team=0, x=30.0, y=30.0, hp=near_.spec.health)
    t0.append(first)
    (t0 if team == 0 else t1).append(near_)
    t1.append(far)
    far.team, far.x, far.y = 1, 400.0, 180.0
    rng = random.Random(3)
    at = summon_place(LAYOUT, GRID, 1, rng)
    body = summoned_agent(_STRICT, first, "MancrackConsumable", 1).spec.body
    d = body + near_.spec.body + gap
    near_.x, near_.y, near_.sustain = at[0] + 0.6 * d, at[1] + 0.8 * d, sustain
    before_fight_summons(_STRICT, GRID, LAYOUT, t0, t1, [_MBY[i] for i in muts], random.Random(3))
    b = Battle(GRID, t0 + t1, seed=0, tables=_STRICT)
    was = near_.x, near_.y
    pushed = near_.knockback
    for a in b.agents:
        a.apply_status("stun", 60.0)
    for _ in range(50):
        b.step()
    return pushed, near_.x - was[0], near_.y - was[1]


_far = LANDING_PUSH[0] ** 2 / -2.0 / LANDING_PUSH[1]
for _team in (0, 1):
    _p, _dx, _dy = _landing(-1.0, _team)
    check(f"it pushes a unit of side {_team} that it lands on about 16 away from it",
          _p is not None and abs(_math.hypot(_dx, _dy) - _far) < 1.0 and abs(_dx / _dy - 0.75) < 1e-6,
          f"{_math.hypot(_dx, _dy):.2f}, {_far:.2f} on paper")
check("and not one it does not touch", _landing(0.1) == (None, 0.0, 0.0))
_p, _dx, _dy = _landing(-1.0, sustain=6.5)
check("Sustain cuts that push short as it does any other",
      _p[3] == LANDING_PUSH[1] * 6.5 and _math.hypot(_dx, _dy) < _far / 4)

# Only Temporary units left: the side has lost (`C_Team.CheckDeath`).
_t0, _t1, _b = _mut_fight([250])
_until(_b, lambda: not _t0[-1].spawning)
for _a in _t0[:-1]:
    _a.hp = 0.0
_from = _b.tick_count
_res = _b.run()
check("a squad with only its summon left has lost",
      _res.winner == 1 and _res.ticks - _from <= 2 and _t0[-1].living)

# A whole room of a run: the summon counts for no Underdog and does not stay.
def _room(muts, seed=4):
    run = _RS.new(_STRICT, seed=seed)
    run.use_fast_core = False
    run.mutations = [_MBY[i] for i in muts]
    seen = []
    def spy(grid, agents, **kwargs):
        seen.append(agents)
        return Battle(grid, agents, **kwargs)
    import sim.run as module
    keep, module.Battle = module.Battle, spy
    try:
        size = len(run.squad)
        run.fight(next(r for r in run.rooms.rooms.values() if r.kind == "fight"),
                  enemies=run.ally_specs([("Mancrack", 1)] * 7))
    finally:
        module.Battle = keep
    return size, len(run.squad), [a for a in seen[0] if a.team == 0], [a for a in seen[0] if a.team == 1]


_dog = next(i for i, m in _MBY.items() if m["Name"] == "Underdog")
_n, _left, _with, _foes = _room([_dog, 249])
_n0, _left0, _without, _foes0 = _room([_dog])
_bare = _room([])[2]
check("the squad fights with one more unit and does not keep it",
      len(_with) == len(_without) + 1 == _n + 1 and _left <= _n, f"{len(_with)}, squad {_n} to {_left}")
_armor = [[a.spec.armor - b.spec.armor for a, b in zip(team, _bare)] for team in (_with, _without)]
check("Underdog counts the sides before it is there", _armor == [[10.0 * (7 - _n)] * _n] * 2 and _n < 7,
      f"{_n} against {len(_foes)}: {_armor[0]}")

if _core_available():
    _everyone = [(_item_for(c), 1) for c in ("Warrior", "Monk", "Mage", "Dodger", "Thrower", "Shooter")]
    for _enemy, _muts in (("Mancrack", [249]), ("Firestarter", [250]), ("Slower", [251, 242]),
                          ("DeathKnight", [249, 250, 251]), ("LeechSummoner", [250, 363, 236])):
        _same, _hits = 0, 0
        for _seed in range(8):
            _bs = [_mut_fight(_muts, seed=_seed, loadout=_everyone, enemy=_enemy)[2] for _ in range(2)]
            _hits += sum(a.knockback is not None for a in _bs[0].agents)
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _same += _ends_alike(_res, _bs[0].agents, _fr, 5e-2)
        check(f"the core fights beside it as the oracle does: {_enemy} against {_muts}, health and all",
              _same >= 8 - (_enemy == "LeechSummoner"), f"{_same} of 8, {_hits} pushed")

print("\n== SwapAttack: another attack for a class ==")
# The Tentacle shoots (229), the SciTower gets a ray (276), the Monk reaches further
# (292). The first two are of kind Summon and wait for a unit of theirs.
def _swap_fight(cls, muts, x, seconds=12.0):
    """Three of `cls`, which summon, and a stunned Mancrack `x` away from them: the
    summon, its blows as (tick, health lost), and how far off it was at the first."""
    team, (m,), b = _mut_fight(list(muts), item=_item_for(cls), n=3, foes=1)
    m.spec = dataclasses.replace(m.spec, armor=0.0, resistance=0.0, health=1e6)
    m.hp, m.evasions = 1e6, []
    m.apply_status("stun", 1e6)
    for k, u in enumerate(team):
        u.mana, u.x, u.y = u.spec.mana, 60.0 + 10.0 * k, 100.0
        u.spec = dataclasses.replace(u.spec, damage=0.0)
    m.x, m.y = 70.0 + x, 100.0
    out, hp, off = [], m.hp, None
    while b.tick_count < seconds * 50:
        b.step()
        if m.hp < hp:
            out.append((b.tick_count, hp - m.hp))
            s = next(a for a in b.agents if a.summoned)
            off = off or _math.dist(s.pos, m.pos)
        hp = m.hp
    return next((a for a in b.agents if a.summoned), None), out, off


def _gaps(blows):
    return {b[0] - a[0] for a, b in itertools.pairwise(blows)}


_near, _got, _off = _swap_fight("Cultist", (), 110.0)
_far, _got2, _off2 = _swap_fight("Cultist", (229,), 110.0)
check("a Tentacle goes up to what it hits; with 229 it shoots from where it stands, 110 away",
      _off < 48.0 and _off2 == 110.0 and _far.pos == (70.0, 100.0), f"{_off}, {_off2}")
check("its shot deals the damage of the blow, as often",
      {d for _, d in _got} == {d for _, d in _got2} == {_near.spec.damage}
      and _gaps(_got) == _gaps(_got2) == {125}, f"{_got} {_got2}")
_row = mutation_params(_MBY[229])["range"]
_, _got, _off = _swap_fight("Cultist", (229,), 220.0)
check("it comes as close as the row's range and the two bodies, and the shot takes its time",
      _row + 14.0 < _off <= _row + 16.0
      and (not _attacks_file.exists() or _far.spec.attack.speed == 220.0), f"{_off}")

_idle, _got, _ = _swap_fight("Scientist", (), 60.0)
_ray, _got2, _off2 = _swap_fight("Scientist", (276,), 220.0)
check("a SciTower attacks nobody; with 276 it deals 299 every 2 s at any distance",
      _idle.spec.damage == 0.0 and not _got and _off2 == 220.0
      and {d for _, d in _got2} == {299.0} and _gaps(_got2) == {100}, f"{_got} {_got2}")
_t0, _, _b = _mut_fight([276], item=_item_for("Scientist"), n=3, foes=1)
_t0[0].summon_bonus = [("damage", 100.0)]
_other = _b.summon(_b.agents[3], "SciTower", 1)
check("the team's summon bonus goes on top, and the other side's towers stay as they are",
      _b.summon(_t0[0], "SciTower", 1).spec.damage == 598.0 and _other.spec.damage == 0.0)

_monk = build_player_squad(_STRICT, [(_item_for("Monk"), 1)])
_kung, = apply_to_specs(_monk, [_MBY[294], _MBY[292]], random.Random(0))
_hard, = apply_to_specs(_monk, [_MBY[294]], random.Random(0))
check("292 gives the Monk a range of 25 and nothing else, and a melee bonus still finds it",
      _monk[0].range_world == 8.0 and _hard.damage > _monk[0].damage
      and dataclasses.replace(_kung, range_world=8.0, attack=_hard.attack) == _hard
      and _kung.range_world == 25.0 and _kung.attack_kind == _hard.attack_kind
      and _kung.attack.clips == _hard.attack.clips, f"{_kung}")
_squad = build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Cultist", "Cultist", "Monk", "Tank")])
_shares = [_effect_on(_squad, _MBY[i])["fraction"] for i in (229, 276, 292)]
check("a row for what a class summons counts the units of that class", _shares == [0.5, 0.0, 0.25],
      f"{_shares}")

if _core_available():
    for _cls, _id in (("Cultist", 229), ("Scientist", 276), ("Monk", 292)):
        _same, _n = 0, 0
        for _seed in range(8):
            _bs = [_mut_fight([_id], seed=_seed, item=_item_for(_cls), n=3, foes=3)[2]
                   for _ in range(2)]
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _same += _ends_alike(_res, _bs[0].agents, _fr)
            _n += sum(a.summoned for a in _bs[0].agents)
        check(f"the core fights the same with {_id}, health and all", _same >= 7
              and (_n > 0) == (_cls != "Monk"), f"{_same} of 8, {_n} summons")

print("\n== RubberProjectile and ChainLightning: shots that bounce ==")
# 248: a Shooter's shot goes on from what it hits to the nearest unit of the same
# side. 235: so does the lightning of the Mage's class skill, to units it has not hit.
def _bounce_fight(cls, muts, xs=(60.0, 90.0, 120.0, 150.0), n=1, item=None):
    """`n` of `cls` in front of stunned Mancracks at `xs` from them, and the list its
    hits go to: (tick, which one, damage before armour, damage type)."""
    us, ms, b = _mut_fight(list(muts), item=item or _item_for(cls), n=n, foes=len(xs))
    for k, u in enumerate(us):
        u.mana, u.x, u.y = u.spec.mana, 60.0, 100.0 + 12.0 * k
    for m, x in zip(ms, xs):
        m.spec = dataclasses.replace(m.spec, armor=0.0, resistance=0.0, health=1e6)
        m.hp, m.evasions, m.reflect_pct = 1e6, [], 0.0
        m.apply_status("stun", 1e6)
        m.x, m.y = 60.0 + x, 100.0
    hits, hit = [], b.hit

    def spy(team, tgt, raw, magical=False, attacker=None, dtype=0):
        if team == 0:
            hits.append((b.tick_count, ms.index(tgt), round(raw, 3), dtype or 1 + magical))
        return hit(team, tgt, raw, magical=magical, attacker=attacker, dtype=dtype)
    b.hit = spy
    return b, us, ms, hits


def _bounces(hits):
    """The hits of the first shot: which units, their damage as shares, the gaps in ticks."""
    first = hits[:1] + list(itertools.takewhile(lambda h: h[3] & 16, hits[1:]))
    return ([h[1] for h in first], [round(h[2] / first[0][2], 4) for h in first],
            [b[0] - a[0] for a, b in itertools.pairwise(first)])


_row = mutation_params(_MBY[248])
_shares = [round(_row["damageReduction"] ** k, 4) for k in range(_row["reboundCount"] + 1)]
_b, _u, _m, _hits = _bounce_fight("Shooter", ())
_until(_b, lambda: False, 90)
_plain = list(_hits)
_b, _u, _m, _hits = _bounce_fight("Shooter", (248,))
_until(_b, lambda: False, 90)
check("a Shooter's shot goes to the nearest unit and back, and keeps the row's share each time",
      len(_plain) == 1 and _plain[0] == _hits[0]
      and _bounces(_hits)[:2] == ([0, 1, 0, 1], _shares), f"{_plain} {_hits}")
check("a bounce is Physical and Reflected, so ModifyDamage adds nothing to it",
      {h[3] for h in _hits[1:]} == {17} and _b._damage_bonus(_u[0], 7.0, 17) == 7.0)
_b, _u, _m, _hits = _bounce_fight("Shooter", (248,), xs=(60.0, 300.0))
_until(_b, lambda: len(_hits) > 1, 200)
check("it flies on however far the next one is", [h[1] for h in _hits] == [0, 1], f"{_hits}")
_b, _u, _m, _hits = _bounce_fight("Shooter", (248,), xs=(60.0,))
_until(_b, lambda: False, 90)
check("and stops where there is nobody else", len(_hits) == 1, f"{_hits}")

# What stops a bounce, and what does not. The unit in front is hit first.
_ends = {}
for _st in ("evades", "dodges", "blocks", "dies", "in the air", "weak"):
    _b, _u, _m, _hits = _bounce_fight("Shooter", (248,))
    if _st == "evades":
        _m[0].evasions = [(100.0, 100.0, False)]
    elif _st == "dodges":
        _give_dodge(_m[0], 1e6)
        _m[0].statuses.clear()
    elif _st == "blocks":
        _m[0].block_left, _m[0].block_mask = 1, 1
    elif _st == "weak":
        _u[0].spec = dataclasses.replace(_u[0].spec, damage=1.0 / _row["damageReduction"] - 0.01)
    _until(_b, lambda: _b.projectiles, 60)
    if _st == "dies":
        _m[0].hp = 0.0
    elif _st == "in the air":
        _m[0].aloft = _m[0].actions[0].flying = True
    _until(_b, lambda: False, 40)
    _ends[_st] = [h[1] for h in _hits]
    assert _st != "in the air" or _m[0].aloft
check("no bounce off a unit that evades, dodges or blocks the shot, nor with under 1 damage left",
      all(_ends[k] == [0] for k in ("evades", "dodges", "blocks", "weak")), f"{_ends}")
check("a shot whose target died or left the ground bounces off the place all the same",
      _ends["dies"][:1] == [1] and _ends["in the air"][:1] == [1], f"{_ends}")

if _attacks_file.exists():
    _b, _u, _m, _hits = _bounce_fight("Shooter", (248,), item="plasma-cannon")
    _until(_b, lambda: False, 105)
    check("the plasma cannon's ray lasts a second and each of its bounces a quarter of one",
          _bounces(_hits) == ([0, 1, 0, 1], _shares, [12, 13, 12]), f"{_hits}")

_row = mutation_params(_MBY[235])
_b, _u, _m, _hits = _bounce_fight("Mage", (), n=3)
_until(_b, lambda: False, 90)
_bolts = [h for h in _hits if h[3] & 2]
_b, _u, _m, _hits = _bounce_fight("Mage", (235,), n=3)
_until(_b, lambda: False, 90)
_chain = [h for h in _hits if h[3] & 2]
check("a chained lightning hits its target as before, then each unit once, for half as much each time",
      [h[:3] for h in _bolts] == [h[:3] for h in _chain[:3]]
      and [h[1] for h in _chain[::3]] == [0, 1, 2, 3]
      and [h[2] / _chain[0][2] for h in _chain[::3]] == [_row["damageReduction"] ** k for k in range(4)]
      and {h[3] for h in _chain} == {18}, f"{_bolts} {_chain}")
_b, _u, _m, _hits = _bounce_fight("Mage", (235, 355), n=3)
_until(_b, lambda: False, 90)
_more = [h[2] for h in _hits if h[3] & 2][::3]
_add = mutation_params(_MBY[355])["Value"]
check("what ModifyDamage adds goes in once, and is halved with the rest",
      _more == [(_chain[0][2] + _add) * _row["damageReduction"] ** k for k in range(4)], f"{_more}")
_b, _u, _m, _hits = _bounce_fight("Mage", (235,), n=3, xs=(60.0, 80.0, 100.0, 120.0, 140.0, 160.0))
_until(_b, lambda: False, 120)
check("it goes on as often as the row says", _row["reboundCount"] == 4
      and [h[1] for h in _hits if h[3] & 2][::3] == [0, 1, 2, 3, 4], f"{_hits}")
_squad = build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Mage", "Shooter", "Monk", "Tank")])
check("235 counts the Mages of a squad and 248 its Shooters",
      [_effect_on(_squad, _MBY[i])["fraction"] for i in (235, 248)] == [0.25, 0.25])

if _core_available():
    _guns = [(n, 1) for n, c in _ITEM_CLASS.items() if c == "Shooter"]
    for _name, _ids, _lo, _enemy, _dodge in (
            ("every Shooter weapon", [248], _guns, "Mancrack", 0.0),
            ("Mages", [235, 355], [(_item_for("Mage"), 1)] * 4, "Mancrack", 0.0),
            ("both, against units that dodge", [235, 248],
             [(_item_for("Mage"), 1)] * 3 + _guns, "Mancrack", 1.0),
            ("both, against units that splash", [235, 248],
             [(_item_for("Mage"), 1)] * 3 + _guns, "Dalek", 0.0)):
        _same, _gap, _n = True, 0.0, 0
        for _seed in range(8):
            _bs = [_mut_fight(_ids, seed=_seed, loadout=_lo, enemy=_enemy)[2] for _ in range(2)]
            for _o in [_o for _b in _bs for _o in _b.agents if _o.team == 1]:
                if _dodge:
                    _give_dodge(_o, _dodge)
                    _o.actions[0].cooldown_left = _dodge     # the core starts an enemy's like this
            _send, _count = _bs[0]._bounce, []
            _bs[0]._bounce = lambda p, send=_send, count=_count: count.append(send(p)) or count[-1]
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _n += sum(p is not None for p in _count)
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core bounces as the oracle does: {_name}, health and all",
              _n > 20 and _same and _gap < 1e-2, f"{_n} bounces, health gap {_gap:.1e}")

print("\n== ImprovedSciCast (348): a SciTower's Damage bonus goes on magic ==")
_sci_eff, _seen_sci = _make_sci(_sci_p), set()
_t0s3, _t1s3, _bs3 = _mut_fight([348], item=_item_for("Scientist"), n=3, foes=2)
for _k in range(60):
    for _a in _bs3.agents:
        _a.buffs = []
    _sci_eff(None, _t0s3[0], _bs3)
    _seen_sci |= {(a.team, *s) for a in _bs3.agents for b in a.buffs for s in b.stats}
check("the bonus on Damage is one on magic, and the other five casts are what they were",
      _seen_sci == {(0, "armor", 20.0, True), (0, "magic_damage", 10.0, True), (0, "attack_speed", 10.0, True),
                    (1, "armor", -20.0, True), (1, "damage", -10.0, True), (1, "attack_speed", -10.0, True)},
      f"{sorted(_seen_sci)}")
check("the tower of a squad that has it is one of those, and the other side's is not",
      _bs3.summon(_t0s3[0], "SciTower", 1).sci_magic and not _bs3.summon(_t1s3[0], "SciTower", 1).sci_magic)


def _dealt(muts=(), stats=(("magic_damage", 10.0, True),), send=None):
    """What a Mage takes from a unit without armour, holding `stats`."""
    (u,), (m,), b = _mut_fight(list(muts), item=_item_for("Mage"), n=1, foes=1)
    m.spec = dataclasses.replace(m.spec, armor=0.0, resistance=0.0, health=1e6)
    m.hp, m.evasions = 1e6, []
    b.add_stat_buff(u, 60.0, stats)
    send(b, u, m)
    return round(1e6 - m.hp, 4)


_magic = {"a spell": lambda b, u, m: b.hit(0, m, 100.0, magical=True, attacker=u),
          "a blow": lambda b, u, m: b.hit(0, m, 100.0, attacker=u),
          "a copy": lambda b, u, m: b.hit(0, m, 100.0, magical=True, attacker=u, dtype=18),
          "a burn": lambda b, u, m: b.burn(m, u, 0, 7, 100.0, 1.0, 1) or _until(b, lambda: m.hp < 1e6, 90)}
_got = {k: _dealt(send=f) for k, f in _magic.items()}
check("10% on magic: a spell and a burn deal more, a blow and a copy of a damage do not",
      _got == {"a spell": 110.0, "a blow": 100.0, "a copy": 100.0, "a burn": 110.0}, f"{_got}")
_add = mutation_params(_MBY[355])["Value"]
_got = _dealt(muts=(355,), send=_magic["a spell"])
check("it goes on top of what ModifyDamage (355) adds", _got == round((100.0 + _add) * 1.1, 4), f"{_got}")
_got = _dealt(stats=(("magic_damage", 10.0, True),) * 2, send=_magic["a spell"])
check("two towers multiply", _got == 121.0, f"{_got}")
(_u,), _, _b = _mut_fight([], n=1, foes=1)
_u.fury_mult = 1.5
_b.add_stat_buff(_u, 5.0, (("magic_damage", 10.0, True),))
check("it leaves BattleFury and the attack's damage alone, and it is Positive",
      _u.fury_mult == 1.5 and _u.damage == _u.spec.damage and _bt.quality(_u.buffs[-1].stats) == _bt.Q_POSITIVE)
_squad = build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Mage", "Scientist", "Monk", "Tank")])
check("348 counts the Scientists of a squad and 342 its Mages",
      [_effect_on(_squad, _MBY[i])["fraction"] for i in (348, 342)] == [0.25, 0.25])

print("\n== BlindingLightning (342): a Mage's lightning leaves a blow for an attack ==")
# `M_BlindSkillStatus`: for 3 s the unit has a plain attack with a range of 10. The
# lightning is that of the Mage's class skill, and so are the ones it goes on to.
_b, _u, _m, _plain = _bounce_fight("Mage", (), n=3)
_until(_b, lambda: len(_plain) >= 3, 90)
_b, _u, _m, _hits = _bounce_fight("Mage", (342,), n=3)
_until(_b, lambda: _m[0].has("blind"), 90)
_from, _hit_at = _b.tick_count, _hits[0][0]
_until(_b, lambda: not _m[0].has("blind"), 300)
check("the lightning is what it was, and the unit it hits is blind for 3 s from the last of the three",
      _hits[:3] == _plain and _from == _hit_at
      and _b.tick_count - _hits[2][0] in (149, 150) and mutation_params(_MBY[342])["duration"] == 3,
      f"{_from} {_b.tick_count} {_hits[:3]}")
check("the ones beside it are not", not any(m.has("blind") for m in _m[1:]))
_b, _u, _m, _hits = _bounce_fight("Mage", (342, 235), n=3)
_when = {}
for _ in range(120):
    _b.step()
    for _k, _o in enumerate(_m):
        if _o.has("blind"):
            _when.setdefault(_k, _b.tick_count)
_chain = {}
for _h in _hits:
    if _h[3] & 2:
        _chain.setdefault(_h[1], _h[0])
check("a chained one (235) blinds each unit as it hits it", len(_when) == 4 and _when == _chain, f"{_when} {_chain}")
_ends = {}
for _st in ("lands", "evades", "blocks", "dies", "resists statuses"):
    _b, _u, _m, _hits = _bounce_fight("Mage", (342,), n=3, xs=(60.0,))
    if _st == "evades":
        _b._slips, _b.slips = _b.slips, lambda ag, m=_m[0]: ag is m or _b._slips(ag)
    elif _st == "blocks":
        _m[0].block_left, _m[0].block_mask = 9, 2
    elif _st == "dies":
        _m[0].hp = 1.0
    elif _st == "resists statuses":
        _m[0].status_evasions = [(100.0, 7)]
    _until(_b, lambda: len(_hits) >= 3 or _m[0].hp <= 0.0, 90)
    _ends[_st] = _m[0].has("blind")
check("one that is evaded, blocked or kills does not blind, and StatusEvasion turns no blind away",
      _ends == {"lands": True, "evades": False, "blocks": False, "dies": False, "resists statuses": True}, f"{_ends}")
_b, _u, _m, _hits = _bounce_fight("Mage", (342,), n=1, xs=(60.0,))
_b.blind(_u[0], _m[0])
_m[0].apply_status("silence", 9.0)
_b.cleanse(_m[0])
check("it is Neutral: what clears Negative statuses leaves it", _m[0].has("blind") and not _m[0].has("silence"))


def _sees(cls, x, seconds=0.0):
    """A `cls` without its skill, `x` away from a unit that is stunned and would blind it:
    the fight, both, and the blows of `seconds` as (tick, damage, how far off)."""
    (u,), (m,) = (deploy(GRID, LAYOUT, specs, team, zone, random.Random(0)) for team, zone, specs in (
        (0, "p", build_player_squad(_STRICT, [("broadsword", 1)])), (1, "e1", [build_unit(_UBC_S, cls, 1, name=cls)])))
    for a in (u, m):
        a.spec = dataclasses.replace(a.spec, armor=0.0, resistance=0.0, health=1e6, skills=())
        a.hp = 1e6
    b = Battle(GRID, [u, m], seed=0, tables=_STRICT)
    u.apply_status("stun", 1e6)
    u.x, u.y, m.x, m.y = 60.0, 100.0, 60.0 + x, 100.0
    u.blinds = 3.0
    blows, was = [], u.hp
    for _ in range(round(seconds / b.dt)):
        b.step()
        if u.hp < was:
            blows.append((b.tick_count, round(was - u.hp, 3), round(_math.dist(u.pos, m.pos), 1)))
            was = u.hp
    return b, u, m, blows


_gun = next(c for c in _UBC_S if c != "Leech" and build_unit(_UBC_S, c, 1).range_world >= 90.0
            and build_unit(_UBC_S, c, 1, name=c).attack_kind == _bt.FLY and build_unit(_UBC_S, c, 1).speed > 0.0)
_b, _u, _m, _blows = _sees(_gun, 80.0, seconds=6.0)
_far = _m.x
_b.blind(_u, _m)
_t0b, _was, _late = _b.tick_count, _u.hp, []
while _m.has("blind"):
    _b.step()
    if _u.hp < _was:
        _late.append((_b.tick_count - _t0b, _math.dist(_u.pos, _m.pos)))
        _was = _u.hp
_reach = _bt.BLIND_RANGE + _u.spec.body + _m.spec.body
check(f"a {_gun} shoots from 80 away; blind it walks up and strikes from where a range of 10 lets it",
      _blows and {d for *_, d in _blows} == {80.0} and _far == 140.0 and _late
      and all(d <= _reach + 1e-6 for _, d in _late) and _m.reach == _m.spec.range_world > _reach,
      f"{_blows[:2]} {_late} {_reach}")
_near = _m.x
_until(_b, lambda: _b.projectiles, 200)
check("and once it sees again it shoots from there", _b.projectiles and _m.x == _near, f"{_near} {_m.x}")

_b, _u, _m, _ = _sees(_gun, 80.0)
_until(_b, lambda: _m.actions[-1].swinging, 200)
_mid = _m.actions[-1]
_busy = (_mid.name, _mid.cooldown_left > 0.0, _m.target is _u)
_b.blind(_u, _m)
check("what it was doing is broken off, and its attack is ready at once",
      _busy == ("attack", True, True) and (_mid.swinging, _mid.cooldown_left, _m.target) == (False, 0.0, None))
_until(_b, lambda: _mid.swinging, 400)
_b.step()
_left, _swing = _m.statuses["blind"], _mid.anim_timer
_b.blind(_u, _m)
check("another lightning puts the time up again and breaks nothing off",
      _left < 2.99 and _m.statuses["blind"] == 3.0 and _mid.swinging and _mid.anim_timer == _swing > 0.0)
_until(_b, lambda: _mid.swinging, 400)
_m.statuses["blind"], _swings = 3 * _b.dt, _b.casts["attack"]
_until(_b, lambda: not _m.has("blind"), 10)
check("the end of it breaks a blow off in the same way, and the next one is a shot",
      _mid.swinging and _b.casts["attack"] == _swings + 1 and _mid.clips == _m.spec.attack.clips
      and _m.attack_kind == _bt.FLY, f"{_swings} {_b.casts}")

_, _u, _m, _blows = _sees("Fish", 20.0, seconds=3.0)
_burst = _m.hp
_b, _u, _m, _ = _sees("Fish", 20.0)
_b.blind(_u, _m)
_until(_b, lambda: _b.casts.get("attack"), 100)
_until(_b, lambda: False, 20)
check("a Fish blows itself up, and not while it is blind", _burst <= 0.0 < _m.hp and _b.casts["attack"] > 0,
      f"{_burst} {_m.hp}")
_t0, _, _b = _mut_fight([], item=_item_for("Scientist"), n=3, foes=1)
_mine = _b.summon(_t0[0], "SciTower", 1)
_mine.actions[-1].cooldown_left = 7.0
_t0[0].blinds = 3.0
_b.blind(_t0[0], _mine)
check("a SciTower gets no attack out of it", _mine.has("blind") and _mine.actions[-1].cooldown_left == 7.0)
_own = {}
for _cls in ("Mage", "Medic", "Cultist"):
    (_u, *_), _, _b = _mut_fight([342], item=_item_for(_cls), n=3, foes=1)
    _skill = next((a for a in _u.actions if a.name != "attack"), None)
    if _skill is None:
        continue
    _sight = _b.reach_of(_u, _skill), _b.reach_of(_u, _u.actions[-1])
    _u.apply_status("blind", 3.0)
    _own[_cls] = (_skill.unit_range, _sight[0], _b.reach_of(_u, _skill), _b.reach_of(_u, _u.actions[-1]))
check("a skill without a range of its own shortens with the attack, and one with its own does not",
      {v[0] for v in _own.values()} == {True, False}
      and all(new == (10.0 if short else old) and blow == 10.0 for short, old, new, blow in _own.values()), f"{_own}")

if _core_available():
    _three = [_item_for("Mage")] * 3
    _sci3 = [_item_for("Scientist")] * 3
    for _label, _squad, _foes, _ids, _hp, _first, _asks in (
            ("342 against shots", _three + ["broadsword"], ["Dalek", "Dalek", "AoeRanger", "Shocker"], [342], 600.0, 0, "ends"),
            ("342 with ChainLightning (235)", _three + ["broadsword"], ["Mancrack"] * 3 + ["Dalek"] * 2,
             [342, 235], 600.0, 0, "ends"),
            ("342 against skills and a Fish", _three + ["broadsword"] * 2,
             ["SpiderSummoner", "SwoopBird", "Samurai", "Fish"], [342], 600.0, 0, "ends"),
            ("342 against a Plant and a Claw", _three + ["broadsword"] * 2, ["Plant", "Claw", "Claw"],
             [342], 1200.0, 0, "ends"),
            ("348 with Mages", _sci3 + _three, ["Mancrack"] * 4, [348], 1500.0, 12, "spells"),
            ("348 with 276, 342 and 235", _sci3 + _three, ["Dalek"] * 3 + ["Mancrack"],
             [348, 276, 342, 235], 1500.0, 17, "spells")):
        _seen = collections.Counter()

        def _watched(seed, a=_squad, b=_foes, c=_ids, hp=_hp, seen=_seen):
            bat = _cast_fight(seed, a, b, c, hp=hp)
            blind, fresh, dealt = bat.blind, bat.new_attack, bat._damage_bonus

            def blinds(by, tgt):
                was = tgt.has("blind")
                blind(by, tgt)
                seen["blinds"] += tgt.has("blind") and not was

            def attack(ag):
                seen["ends"] += not ag.has("blind")
                fresh(ag)

            def bonus(ag, raw, dtype):
                out = dealt(ag, raw, dtype)
                seen["spells"] += bool(dtype & 2) and ag.buff_fold("magic_damage")[0] > 1.0
                return out
            bat.blind, bat.new_attack, bat._damage_bonus = blinds, attack, bonus
            return bat
        _ok, _err = _both(_watched, seeds=6, first=_first)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01 and _seen[_asks] > 5,
              f"damage error {_err:.4f}%, {dict(_seen)}")

print("\n== Fireball (279), and which skill a unit tries first ==")
# `C_FireballSkill`: a ball that follows its target. The blast hangs on the target, so it
# hurts those around that one 0.08 s after the ball is down, wherever it is by then.
_row = mutation_params(_MBY[279])
_blast = round(float(_row["damage"]), 3), 2


def _ball(xs, muts=(279,), n=1, thrown=True):
    """`_bounce_fight` with Mages, at the tick the first ball is in the air, and the hits
    of the balls alone."""
    b, us, ms, hits = _bounce_fight("Mage", muts, n=n, xs=xs)
    assert not thrown or _until(b, lambda: b.fireballs, 200)
    return b, us, ms, lambda: [(t, k) for t, k, *what in hits if tuple(what) == _blast]


_body = _bounce_fight("Mage", (279,))[2][0].spec.body
_edge = _row["radius"] + _body
_b, _u, _m, _burnt = _ball((60.0, 60.0 + _edge - 0.5, 60.0 + _edge + 0.5))
_t0, _paid = _b.tick_count, _u[0].spec.mana - _u[0].mana
_until(_b, lambda: _burnt(), 60)
check("the ball flies 250 a second and the blast comes 0.08 s after it, for the row's mana",
      _burnt()[0][0] - _t0 in (15, 16) and _paid == _row["manacost"] and _b.fireballs == [], f"{_burnt()} {_t0} {_paid}")
check("it hurts those whose body it reaches from its target, once each",
      [k for _, k in _burnt()] == [0, 1], f"{_burnt()}")
_act = next(a for a in _u[0].actions if a.name == "Fireball")
_m[0].x += 200.0
_until(_b, lambda: _b.fireballs, 900)
check("the next one comes the row's cooldown later, at whoever is nearest by then",
      9.0 <= (_b.tick_count - _t0) * _b.dt < 9.5 and _b.fireballs[0].target is _m[1] and _act.aim is None,
      f"{(_b.tick_count - _t0) * _b.dt:.2f}")

_far = (60.0, 90.0, 200.0, 230.0)         # two pairs, each within one blast
_got = {}
for _st in ("walks off", "walks off as the ball lands", "dies", "dies as the ball lands",
            "cannot be hurt", "caster dies"):
    _b, _u, _m, _burnt = _ball(_far)
    _one = _b.fireballs[0]
    _until(_b, lambda: _one.due if "lands" in _st else True, 60)
    if "dies" in _st:
        (_u if "caster" in _st else _m)[0].hp = 0.0
    if "walks" in _st:
        _m[0].x += 140.0
    if "hurt" in _st:
        _m[0].disguised = True         # as a unit in the air
        _b.step()
        _m[0].x += 140.0
    _until(_b, lambda: _burnt() or not _b.fireballs, 90)
    _got[_st] = [k for _, k in _burnt()], _one.goal is not None, round((_one.x - 60.0) / 10.0)
check("it follows a target that moves, and the blast is around where that one is by then",
      _got["walks off"][:2] == ([0, 2, 3], False) and _got["walks off"][2] >= 19
      and _got["walks off as the ball lands"] == ([0, 2, 3], False, 6), f"{_got}")
check("a target that dies is flown to, and the blast hurts those beside it",
      _got["dies"] == ([1], True, 6) and _got["dies as the ball lands"] == ([1], False, 6), f"{_got}")
check("one that leaves the ground is not followed, but the blast is around it and spares it",
      _got["cannot be hurt"] == ([2, 3], True, 6), f"{_got}")
check("the Mage need not live to see it", _got["caster dies"] == ([0, 1], False, 6), f"{_got}")
_b, _u, _m, _burnt = _ball((60.0,))
_b.agents[1].spec = dataclasses.replace(_m[0].spec, resistance=0.5)
_was = _m[0].hp
_until(_b, _burnt, 60)
check("it is Magical", round(_was - _m[0].hp, 3) == _blast[0] / 2, f"{_was - _m[0].hp}")

# `C_ActiveSkill.priority`: 300 with a class group and 200 without, and `C_Unit.AddAction`
# keeps the order they came in between equals.
_b, _u, _m, _burnt = _ball((60.0,), n=3, thrown=False)
_order = [a.name for a in sorted(_u[0].actions, key=lambda a: -a.priority)]
_until(_b, lambda: _b.casts.get("Fireball"), 200)
check("a Mage with both ready casts the class skill first, then the ball",
      _order == ["Mage", "Fireball", "attack"] and _b.casts["Mage"] >= 1, f"{_order} {_b.casts}")
from sim.mutations import handler_for_row

_squad = [(_item_for(c), 1) for c in sorted({c for c in _ITEM_CLASS.values() if c}) for _ in range(3)]
_wrong, _tried = [], 0
for _i, _r in sorted(_MBY.items()):
    _timed = _r["Name"] in ("StatBonus", "OraStatBonus") and is_timed(mutation_params(_r))
    if handler_for_row(_r).kind != "active" and not _timed:
        continue
    _t0, _, _ = _mut_fight([_i], loadout=_squad, foes=1)
    for _u in _t0:
        _new = [a.name for a in _u.actions if a.name.split(":")[-1] == _r["Name"]]
        _all = [a.name for a in sorted(_u.actions, key=lambda a: -a.priority)]
        _tried += bool(_new) and len(_all) == 3
        if _new and _all[-2:] != [*_new, "attack"]:
            _wrong.append((_i, _u.spec.cls, _all))
check("what a mutation adds comes after the class skill and before the attack", _tried > 50 and not _wrong,
      f"{_tried} units, {_wrong[:3]}")

if _core_available():
    _three = [_item_for("Mage")] * 3
    for _label, _squad, _foes, _ids, _hp, _asks in (
            ("279 beside the Mages' own skill", _three + ["broadsword"], ["Mancrack"] * 4 + ["Dalek"] * 2, [279], 900.0,
             "hurt"),
            ("279 at units that die on the way", _three + ["crossbow"] * 3, ["Mancrack"] * 6, [279], 150.0, "fell"),
            ("279 at a SwoopBird", _three + ["broadsword"], ["SwoopBird"] * 3, [279], 1500.0, "flew"),
            ("279 with MultiCast and RandomDamage (252)", _three + ["broadsword"] * 2, ["Dalek", "Claw", "Plant"],
             [279, 252, *(i for i, m in _MBY.items() if m["Name"] == "MultiCast")], 1200.0, "hurt")):
        _seen = collections.Counter()

        def _watched(seed, a=_squad, b=_foes, c=_ids, hp=_hp, seen=_seen):
            bat = _cast_fight(seed, a, b, c, hp=hp)
            blast = bat._fire_blast

            def bursts(ball):
                was = sum(o.hp for o in bat.agents if o.team == 1)
                blast(ball)
                seen["hurt"] += sum(o.hp for o in bat.agents if o.team == 1) < was
                seen["fell"] += ball.goal is not None and not ball.target.living
                seen["flew"] += ball.goal is not None and ball.target.living
            bat._fire_blast = bursts
            return bat
        _ok, _err = _both(_watched, seeds=12 if _asks == "flew" else 6)
        check(f"the core reproduces {_label} tick for tick", _ok and _err < 0.01 and _seen[_asks] > 5,
              f"damage error {_err:.4f}%, {dict(_seen)}")

print("\n== RandomDamage: a cast also hurts an enemy somewhere ==")
from sim.data import LIVE_METADATA as _LIVE_META
from sim.battle import STRIKE_TIME, apply_damage
from sim.mutations import fire_on_cast


def _strike_log(b):
    """Every strike the fight makes and every one that lands, with its tick."""
    made, landed, send, hit = [], [], b.strike_random, b.hit

    def strike(ag, damage):
        n = len(b.strikes)
        send(ag, damage)
        made.extend((b.tick_count, x) for x in b.strikes[n:])

    def on_hit(team, tgt, raw, **kw):
        due = [x for x in b.strikes if x.due <= b.tick_count and x.target is tgt and x.caster is kw.get("attacker")]
        if due and raw == due[0].damage:
            landed.append((b.tick_count, due[0], kw["magical"]))
        return hit(team, tgt, raw, **kw)
    b.strike_random, b.hit = strike, on_hit
    return made, landed


_rows = {src: next(mutation_params(m)["amount"] for m in load_ruleset(source=src)["SimpleMutations"] if m["ID"] == 252)
         for src in (["install", "live"] if _LIVE_META.exists() else ["install"])}
check("252 deals 50, in every copy of the data", set(_rows.values()) == {50}, f"{_rows}")

_casts, _made_n, _late, _wrong = 0, 0, set(), 0
for _seed in range(6):
    _t0, _t1, _b = _mut_fight([252], item=_item_for("Mage"), seed=_seed)
    _made, _landed = _strike_log(_b)
    _b.run()
    _casts += sum(round((a.spec.mana - a.mana) / a.actions[0].mana_cost) for a in _t0)   # those paid for
    _made_n += len(_made)
    _late |= {t - next(m for m, y in _made if y is x) for t, x, _ in _landed}
    _wrong += sum(x.target.team != 1 or x.caster.team != 0 or not mag for _, x, mag in _landed)
check("each skill cast sends one, and an attack sends none",
      _casts > 20 and _made_n == _casts, f"{_casts} casts, {_made_n} strikes")
check("it lands on an enemy two ticks later, as Magical damage",
      _late == {2} and round(STRIKE_TIME * 50) == 2 and not _wrong, f"{_late} ticks, {_wrong} wrong")


def _struck(prepare=None, mut_ids=(252,), later=None):
    """One cast in a fight where nobody can act: the strike, and what each enemy lost."""
    t0, t1, b = _mut_fight(list(mut_ids), item=_item_for("Mage"))
    for a in b.agents:
        a.apply_status("stun", 60.0)
        a.evasions = []
    if prepare:
        prepare(t0, t1, b)
    b.step()
    was = [a.hp for a in t1]
    fire_on_cast(b, t0[0], t0[0].actions[0])
    sent = list(b.strikes)
    if later:
        later(t0, t1, b, sent)
        was = [a.hp for a in t1]
    for _ in range(3):
        b.step()
    return sent, [w - a.hp for w, a in zip(was, t1)], t1


_sent, _lost, _foes = _struck()
_k = _foes.index(_sent[0].target)
check("one enemy takes 50 less its resistance, and nobody else anything",
      abs(_lost[_k] - apply_damage(50.0, _foes[_k].armor, _foes[_k].resistance, magical=True)) < 1e-6
      and sum(x > 0 for x in _lost) == 1, f"{[round(x, 2) for x in _lost]}")
_sent, _lost, _foes = _struck(mut_ids=(252, 355))
_more = mutation_params(_MBY[355])
check("what raises the caster's Magical damage raises this too (355)", max(_lost) > 50.5, f"{max(_lost):.1f}, {_more}")
_sent, _lost, _ = _struck(later=lambda t0, t1, b, sent: setattr(t0[0], "hp", 0.0))
check("it lands though its caster has died meanwhile", max(_lost) > 40.0)
_sent, _lost, _ = _struck(later=lambda t0, t1, b, sent: setattr(sent[0].target, "hp", 0.0))
check("and hurts nobody if its target has", len(_sent) == 1 and max(_lost) <= 0.0)


def _out(t0, t1, b):
    t1[0].hp, t1[1].inert, t1[2].aloft = 0.0, True, True
    t1[3].x += 5000.0


_t0, _t1, _b = _mut_fight([252], item=_item_for("Mage"))
_out(_t0, _t1, _b)
_n = collections.Counter()
for _ in range(3000):
    _b.strike_random(_t0[0], 50.0)
    _n[_t1.index(_b.strikes.pop().target)] += 1
check("any enemy that can be hurt, each as likely, however far",
      set(_n) == {3, 4, 5} and all(abs(v / 3000 - 1 / 3) < 0.03 for v in _n.values()), f"{dict(_n)}")
for _a in _t1:
    _a.hp = 0.0
_state = _b.rng.getstate()
_b.strike_random(_t0[0], 50.0)
check("with no enemy left there is no strike and no draw", not _b.strikes and _b.rng.getstate() == _state)

if _core_available():
    for _name, _ids, _lo, _enemy in (
            ("Mages", [252], [(_item_for("Mage"), 1)] * 4, "Mancrack"),
            ("with MultiCast and more Magical damage", [252, 301, 355], [(_item_for("Mage"), 1)] * 4, "Mancrack"),
            ("the skills without a tree", [252, 212, 241, 246], [("broadsword", 1), (_item_for("Tank"), 1)] * 3, "Dalek"),
            *((f"{x}s and {y}s", [252], [(_item_for(c), 1) for c in (x, y) for _ in range(3)], "Dalek")
              for x, y in (("Medic", "Tank"), ("Monk", "Thrower"), ("Cultist", "Scientist")))):
        _same, _gap, _n, _kinds = True, 0.0, 0, set()
        for _seed in range(8):
            _bs = [_mut_fight(_ids, seed=_seed, loadout=_lo, enemy=_enemy)[2] for _ in range(2)]
            _made, _ = _strike_log(_bs[0])
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _n += len(_made)
            _kinds |= {x.caster.spec.cls for _, x in _made}
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core strikes as the oracle does: {_name}, health and all",
              _n > 10 and len(_kinds) == len({_ITEM_CLASS[i] for i, _ in _lo}) and _same and _gap < 1e-2,
              f"{_n} strikes by {sorted(_kinds)}, health gap {_gap:.1e}")

print("\n== MedicRetreat: a badly hurt unit goes to a Medic ==")
from sim.actions import resolve_class_skills
from sim.battle import DT_CANT_BE_EVADED, DT_MAGICAL, SpiritLink

_rows = {src: next(mutation_params(m) for m in load_ruleset(source=src)["SimpleMutations"] if m["ID"] == 258)
         for src in (["install", "live"] if _LIVE_META.exists() else ["install"])}
check("258 is below 20%, until 80%, with a chance of 35, in every copy of the data",
      all((p["stat"], p["statThreshold"], p["statLimit"], p["chance"]) == ("Health", 20, 80, 35)
          and not p.get("improveHealValue") for p in _rows.values()), f"{list(_rows)}")
check("a class skill holds for a single Medic, so each one can heal",
      "Medic" in resolve_class_skills(_STRICT, {"Medic": 1}))


def _retreat(share=0.1, medics=((300.0, 0.0),), item="broadsword", ids=(258,), foe=None, enemy="Mancrack"):
    """One unit at some of its health, its Medics at places seen from it, and one enemy
    out of the way or at a place."""
    t0, t1, b = _mut_fight(list(ids), loadout=[(item, 1)] + [(_item_for("Medic"), 1)] * len(medics),
                           enemy=enemy, foes=1)
    a = t0[0]
    a.x, a.y, a.hp = 200.0, 200.0, a.max_hp * share
    _no_dodge(a)
    for m, (dx, dy) in zip(t0[1:], medics):
        m.x, m.y, m.mana = a.x + dx, a.y + dy, m.spec.mana
        m.apply_status("stun", 60.0)
    if foe is None:
        t1[0].apply_status("stun", 60.0)
    t1[0].x, t1[0].y = (a.x + foe[0], a.y + foe[1]) if foe else (a.x, a.y + 250.0)
    return a, t0[1:], t1[0], b


def _on(a, b, hp):
    """Whether it retreats once its health is that share of the maximum."""
    a.hp = a.max_hp * hp
    b.check_retreat(a)
    return a.retreat.on


_a, _, _, _b = _retreat(1.0)
check("it starts below 20% and not at it, and lasts until 80%",
      [_on(_a, _b, x) for x in (0.5, 0.2, 0.19, 0.5, 0.79, 0.8, 0.5, 0.21, 0.1)]
      == [False, False, True, True, True, False, False, False, True])

_a, _ms, _, _b = _retreat(medics=((-250.0, 0.0), (200.0, 0.0), (150.0, 0.0)))
_ms[2].mana = _ms[2].actions[0].mana_cost - 1.0
_b.step()
check("it goes to the nearest Medic that has the mana for a heal", _a.retreat.act.aim is _ms[1] and _a.running)
_ms[2].mana = _ms[2].spec.mana
_b.step()
check("and keeps that one though another is nearer", _a.retreat.act.aim is _ms[1])
_ms[1].mana = 0.0
_b.step()
check("until its mana is gone, and then turns to the nearest again", _a.retreat.act.aim is _ms[2])
_there = _until(_b, lambda: not _a.running, 600)
_gap = _math.hypot(_a.x - _ms[2].x, _a.y - _ms[2].y)
check("it stops within 18 of the Medic, middle to middle", _there and 10.0 < _gap < 18.0, f"{_gap:.1f}")

_a, _ms, _, _b = _retreat()
_b.step()
_ms[0].mana = 0.0
_b.step()
_off = not _a.retreat.on
_ms[0].mana = _ms[0].spec.mana
_b.step()
_still = not _a.retreat.on
_a.hp -= 0.5
_b.step()
check("without a Medic that can heal it is over, until the unit's health changes again",
      _off and _still and _a.retreat.on)
_heal = next(x for x in _ms[0].actions if x.heals)
_ms[0].mana, _heal.swinging = _heal.mana_cost * 1.5, True
check("the mana of a heal under way does not count", not _b.can_heal(_ms[0]))
_ms[0].mana = _heal.mana_cost * 2.0
check("what is left of it does", _b.can_heal(_ms[0]))

_swings = {}
for _name, _share in (("whole", 1.0), ("hurt", 0.1)):
    _a, _ms, _foe, _b = _retreat(_share, foe=(20.0, 0.0))
    _foe.apply_status("stun", 60.0)
    _was = _foe.hp
    _b.step()
    _a.taunts = [(_foe, 60.0)]
    _a.apply_status("silence", 60.0)
    for _ in range(150):
        _b.step()
    _swings[_name] = _was - _foe.hp, _math.hypot(_a.x - _ms[0].x, _a.y - _ms[0].y)
check("it leaves the enemy beside it, silenced and taunted too, and attacks nobody",
      _swings["whole"][0] > 0 and _swings["hurt"][0] == 0 and _swings["hurt"][1] < _swings["whole"][1] - 100.0,
      f"{ {k: [round(x, 1) for x in v] for k, v in _swings.items()} }")
_a, _ms, _foe, _b = _retreat(1.0, foe=(20.0, 0.0))
_foe.apply_status("stun", 60.0)
_mid = _until(_b, lambda: _a.actions[0].swinging, 200)
_a.hp = _a.max_hp * 0.1
_b.step()
check("a swing under way is broken off", _mid and not any(x.swinging for x in _a.actions))
_a, _, _, _b = _retreat()
_a.apply_status("stun", 0.2)
_at = _a.pos
for _ in range(5):
    _b.step()
check("a stun holds it", _a.pos == _at and not _a.running)

_a, _ms, _, _b = _retreat(medics=((25.0, 0.0),))
for _ in range(60):
    _b.step()
check("a unit that stands within 18 and the two bodies stays there, and does nothing else",
      not _a.running and abs(_a.x - 200.0) < 1e-6 and _a.retreat.on
      and _a.retreat.act.range_world + _a.spec.body + _ms[0].spec.body > 25.0)


def _evades(send, n=3000, share=0.1, medic=True, **kw):
    """The share of `n` damages that take nothing from it."""
    a, ms, foe, b = _retreat(share, **kw)
    ms[0].mana = 0.0 if medic is None else ms[0].mana
    full, missed = a.hp, 0
    b.check_retreat(a)
    ms[0].hp = ms[0].hp if medic is not False else 0.0
    for _ in range(n):
        a.hp = full
        send(b, a, foe, ms[0])
        missed += a.hp == full
    return missed / n


def _linked(b, a, foe, m):
    link = SpiritLink(remaining=100.0, share_pct=50.0, members=[a, m])
    a.link = m.link = link
    b.hit(1, m, 1.0, magical=True, attacker=foe)
    m.hp = m.max_hp


def _reflected(b, a, foe, m):
    foe.reflect_pct, foe.hp = 100.0, foe.max_hp
    b.hit(0, foe, foe.armor + 5.0, attacker=a)


_kinds = {
    "an attack": lambda b, a, foe, m: b.hit(1, a, 5.0, attacker=foe),
    "a spell": lambda b, a, foe, m: b.hit(1, a, 1.0, magical=True, attacker=foe),
    "splash": lambda b, a, foe, m: b.hit(1, a, 5.0, attacker=foe, dtype=DT_PHYSICAL | DT_SECONDARY),
    "a burn": lambda b, a, foe, m: b.hit(1, a, 1.0, magical=True, dtype=DT_MAGICAL),
    "the late fight": lambda b, a, foe, m: b._dying_dot(a),
    "a share of a link": _linked,
    "a reflection": _reflected,
}
_got = {k: _evades(f) for k, f in _kinds.items()}
check("while it retreats it evades 35% of every kind of damage",
      all(abs(v - 0.35) < 0.035 for v in _got.values()), f"{ {k: round(v, 3) for k, v in _got.items()} }")
_hit = _kinds["an attack"]
_got = [_evades(_hit, 300, share=0.5), _evades(_hit, 300, medic=False),
        _evades(lambda b, a, foe, m: b.hit(1, a, 5.0, attacker=foe, dtype=DT_PHYSICAL | DT_CANT_BE_EVADED), 300)]
check("not above 20%, nor with no Medic alive, nor what cannot be evaded", _got == [0, 0, 0], f"{_got}")
_a, _, _foe, _b = _retreat()
_a.apply_status("anti_heal", 60.0)
_b.check_retreat(_a)
_lost = 0
for _ in range(100):
    _was = _a.hp = _a.max_hp * 0.1
    _b.heal(_a, 1.0)
    _lost += _a.hp < _was
check("a heal under AntiHeal always lands", _lost == 100)

for _which, _ids in (("Revival", (258, 246)), ("ResurrectionChance", (258, 245))):
    _a, _ms, _, _b = _retreat(1.0, ids=_ids)
    _a.mana = _a.spec.mana
    if _a.revival is not None:
        _a.revival.mana_cost = 0.0
        _a.revival.value = 50.0
    else:
        _a.resurrect = 100.0, 50.0, True
    _a.hp = -5.0
    _back = _until(_b, lambda: _a.living, 400)
    _b.step()
    check(f"a unit that {_which} brings back at half its health goes to a Medic still",
          _back and 45.0 < 100.0 * _a.hp / _a.max_hp < 60.0 and _a.retreat.on)

if _core_available():
    for _cls in ("Warrior", "Tank", "Shooter", "Monk", "Scientist", "Thrower", "Dodger"):
        _same, _gap, _n, _slips = True, 0.0, 0, 0
        for _seed in range(8):
            _bs = []
            for _ in range(2):
                _t0, _, _b = _mut_fight(
                    [258] + [[], [246], [245], [221]][_seed % 4], seed=_seed, foes=2 + _seed % 2,
                    loadout=[(_item_for(_cls), 1)] * (1 + _seed % 3) + [(_item_for("Medic"), 1)] * (1 + _seed % 2),
                    enemy=("Mancrack", "Novice", "Zombie", "Shocker")[_seed // 2])
                for _a in _t0:
                    if _a.retreat is not None:
                        _a.hp = _a.max_hp * (0.1 + 0.03 * (_seed % 4))
                _bs.append(_b)
            _b, _slip, _count = _bs[0], _bs[0].slips, []
            _b.slips = lambda ag, slip=_slip, count=_count: count.append(slip(ag)) or count[-1]
            _step = _b.step

            def _stepped(b=_b, step=_step):
                global _n
                step()
                _n += sum(a.retreat is not None and a.retreat.on and a.living for a in b.agents)
            _b.step = _stepped
            _res = _b.run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _slips += sum(_count)
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_b.agents, _fr["hp"])])
        check(f"the core retreats as the oracle does: {_cls}, health and all",
              _n > 50 and _same and _gap < 1e-2, f"{_n} ticks, {_slips} evaded, health gap {_gap:.1e}")

print("\n== Shield, which takes the damage in a unit's place (262) ==")
# `C_ShieldSkill`: an ordinary cast on the unit itself. Its status hangs on
# `C_Unit.OnModifiedDamage`, the last change to a damage before the health goes down.
_rows = {src: next(mutation_params(m) for m in load_ruleset(source=src)["SimpleMutations"] if m["ID"] == 262)
         for src in ("install", *(("live",) if _LIVE_META.exists() else ()))}
check("262 takes 400 damage and comes back every 10 s, in every copy of the data",
      all((p["amount"], p["cooldown"]) == (400, 10) for p in _rows.values()), f"{_rows}")


def _shielded(left=400.0, n=1, ids=(262,), item="broadsword", hp=None):
    """Units with the skill and one stunned enemy out of the way."""
    t0, t1, b = _mut_fight(list(ids), item=item, n=n, foes=1)
    for k, a in enumerate(t0):
        a.x, a.y, a.shield = 200.0 + 30.0 * k, 200.0, left
        _no_dodge(a)
        a.hp = a.max_hp if hp is None else hp
    t1[0].x, t1[0].y = 200.0, 450.0
    t1[0].apply_status("stun", 1e6)
    return t0, t1[0], b


(_a,), _, _b = _shielded(None)
_act = next(x for x in _a.actions if x.name == "Shield")
_a.mana = 0.0
_b.step()
_early = _act.casting or _act.swinging or _a.shield is not None
_a.mana = _a.spec.mana
_first = _until(_b, lambda: _a.shield is not None, 200)
check("it is cast with no enemy near, once there is mana for it",
      not _early and _first and _a.shield == 400.0 and _a.mana == _a.spec.mana - _act.mana_cost
      and _math.hypot(_a.x - 200.0, _a.y - 450.0) > 150.0)
for _ in range(1500):
    _a.mana = _a.spec.mana
    _b.step()
check("a whole shield has no time limit and is not cast again",
      _a.shield == 400.0 and _b.casts["Shield"] == 1, f"{_b.casts['Shield']} casts")
_a.shield = 399.0
_until(_b, lambda: (setattr(_a, "mana", _a.spec.mana), _a.shield == 400.0)[1], 200)
check("one that took a point is made whole, and does not add up",
      _a.shield == 400.0 and _b.casts["Shield"] == 2)
_a.shield, _from = 1.0, _b.tick_count
_until(_b, lambda: (setattr(_a, "mana", _a.spec.mana), _a.shield == 400.0)[1], 1500)
check("but not before its 10 seconds are over", 9.0 < (_b.tick_count - _from) * _b.dt < 11.5,
      f"{(_b.tick_count - _from) * _b.dt:.2f} s")


def _loses(send, left, n=1, **kw):
    """The health a damage takes from the first unit, and what is left of its shield."""
    t0, foe, b = _shielded(left, n, **kw)
    was = t0[0].hp
    send(b, t0, foe)
    return was - t0[0].hp, t0[0].shield


def _share(b, t0, foe):
    link = SpiritLink(remaining=100.0, share_pct=50.0, members=list(t0[:2]))
    t0[0].link = t0[1].link = link
    b.hit(1, t0[1], 60.0, magical=True, attacker=foe)


def _back(b, t0, foe):
    foe.reflect_pct = 100.0
    b.hit(0, foe, 60.0, attacker=t0[0])


def _turned(b, t0, foe):
    t0[0].apply_status("anti_heal", 60.0)
    b.heal(t0[0], 60.0)


_sent = {
    "an attack": lambda b, t0, foe: b.hit(1, t0[0], 60.0, attacker=foe),
    "a spell": lambda b, t0, foe: b.hit(1, t0[0], 60.0, magical=True, attacker=foe),
    "splash": lambda b, t0, foe: b.hit(1, t0[0], 60.0, attacker=foe, dtype=DT_PHYSICAL | DT_SECONDARY),
    "what cannot be evaded": lambda b, t0, foe: b.hit(1, t0[0], 60.0, dtype=DT_PHYSICAL | DT_CANT_BE_EVADED),
    "the late fight": lambda b, t0, foe: b._dying_dot(t0[0]),
    "a share of a link": _share,
    "a reflection": _back,
    "a heal under AntiHeal": _turned,
}
_plain = {k: _loses(f, None, 2)[0] for k, f in _sent.items()}
_got = {k: _loses(f, 400.0, 2) for k, f in _sent.items()}
check("every kind of damage goes to the shield, less the armour the unit has",
      all(_plain[k] > 0.0 and lost == 0.0 and abs(400.0 - left - _plain[k]) < 1e-9
          for k, (lost, left) in _got.items()), f"{ {k: round(400.0 - v[1], 2) for k, v in _got.items()} }")
_one = _plain["a spell"]
_got = [_loses(_sent["a spell"], x) for x in (_one - 1.0, _one, _one + 1.0, 0.0)]
check("what is too much for it hurts the unit and ends it; just enough leaves it on, empty",
      all(abs(lost - want) < 1e-9 for (lost, _), want in zip(_got, (1.0, 0.0, 0.0, _one)))
      and [left if left is None else round(left, 9) for _, left in _got] == [None, 0.0, 1.0, None], f"{_got}")

(_a,), _foe, _b = _shielded()
_foe.shield, _a.vampirisms, _a.hp = 400.0, [(50.0, True, DT_PHYSICAL)], 1.0
_foe.hp, _was = _foe.max_hp, _foe.max_hp
_b.hit(0, _foe, 60.0, attacker=_a)
check("life steal reads the damage before the shield takes it",
      _foe.hp == _was and abs(_a.hp - 1.0 - 0.5 * (400.0 - _foe.shield)) < 1e-9, f"{_a.hp - 1.0:.1f}")
(_a,), _foe, _b = _shielded(None)
_foe.shield, _foe.reflect_pct, _was = 400.0, 50.0, _a.hp
_b.hit(0, _foe, 60.0, attacker=_a)
check("and so does Reflection", abs(_was - _a.hp - 0.5 * (400.0 - _foe.shield)) < 1e-9 and _was > _a.hp)
(_a, _o), _foe, _b = _shielded(None, 2)
_a.link = _o.link = SpiritLink(remaining=100.0, share_pct=50.0, members=[_a, _o])
_a.shield, _was = 400.0, _o.hp
_b.hit(1, _a, 60.0, magical=True, attacker=_foe)
check("the spirit link has its share first", abs(_was - _o.hp - 0.5 * _one) < 1e-9
      and abs(400.0 - _a.shield - 0.5 * _one) < 1e-9)
(_a,), _foe, _b = _shielded()
_a.mana = _foe.mana = 0.0
_b.hit(1, _a, 60.0, attacker=_foe)
check("damage the shield took brings no mana", _a.mana == 0.0 and _foe.mana == 0.0)

(_a,), _foe, _b = _shielded(77.0, ids=(262, 246))
_a.mana, _a.revival.mana_cost, _a.hp = 0.0, 0.0, -5.0
_up = _until(_b, lambda: _a.living, 400)
check("a unit that Revival brings back still has its shield", _up and _a.shield == 77.0)

if _core_available():
    for _label, _ids, _items in (
            ("Warriors", [262], ("broadsword",)),
            ("with a link", [262], (_item_for("Monk"), "broadsword")),
            ("repeated by MultiCast", [262, 301], (_item_for("Mage"),)),
            ("brought back by Revival", [262, 246], ("broadsword", _item_for("Tank"))),
            ("with life steal", [262, 23], (_item_for("Dodger"), "broadsword"))):
        _same, _gap, _casts, _took = True, 0.0, 0, 0.0
        for _seed in range(6):
            _bs = []
            for _ in range(2):
                _t0, _t1, _b = _mut_fight(_ids, seed=_seed, foes=2 + _seed % 3,
                                          loadout=[(_items[k % len(_items)], 1) for k in range(2 + _seed % 2)],
                                          enemy=("Mancrack", "Zombie", "Shocker")[_seed % 3])
                if _seed % 2:
                    _t1[0].reflect_pct = 30.0
                _bs.append(_b)
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _casts += _res.casts.get("Shield", 0)
            _took += sum(400.0 - (a.shield or 0.0) for a in _bs[0].agents[:2])
            _same &= _res.winner == _fr["winner"] and _res.ticks == _fr["ticks"]
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core shields as the oracle does: {_label}, health and all",
              _casts > 6 and _took > 0.0 and _same and _gap < 1e-2, f"{_casts} casts, health gap {_gap:.1e}")

print("\n== what a unit has as the fight starts: all its mana, and which skills are ready ==")
# `CS_Units.PopulateUnitModel` fills the mana of every new unit and no damage pays any.
# `C_Action.BeforeFight` then makes an action ready (`ResetCooldownBeforeFight`: the
# player's side, and every default attack) or leaves its whole cooldown to come. The
# fight's clock starts half a second before the units do (`C_Fight._Delay`).
_everyone = [(_item_for(c), 1) for c in ("Mage", "Medic", "Scientist", "Thrower", "Tank", "Monk")]
_t0, _t1, _b = _mut_fight([], loadout=_everyone, enemy="Samurai", foes=1)
_new = [_b.summon(a, "Samurai", 1) for a in (_t0[0], _t1[0])]
check("a unit starts with all its mana, on either side, and so does a summoned one",
      all(a.mana == a.spec.mana for a in _t0 + _t1 + _new) and all(a.mana > 0.0 for a in _t0[:4] + _t1 + _new),
      f"{[a.mana for a in _t0 + _t1 + _new]}")
_wait = {(a.team, x.name): (x.cooldown_left, x.cooldown) for a in _t0 + _t1 + _new for x in a.actions}
check("the player's skills are ready and an enemy's have their whole cooldown to come, summoned or not",
      all(left == (cool if side == 1 and name != "attack" else 0.0) for (side, name), (left, cool) in _wait.items())
      and all(x.cooldown_left == (x.cooldown if a.team == 1 and x.name != "attack" else 0.0)
              for a in _new for x in a.actions)
      and sum(left > 0.0 for left, _ in _wait.values()) >= 2, f"{_wait}")
_u, _e = _t0[0], _t1[0]
_u.mana = _e.mana = 7.0
for _magical in (False, True):
    _b.hit(0, _e, 30.0, magical=_magical, attacker=_u)
    _b.hit(1, _u, 30.0, magical=_magical, attacker=_e)
check("damage brings no mana, to the one who deals it or the one who takes it",
      _u.hp < _u.max_hp and _e.hp < _e.max_hp and (_u.mana, _e.mana) == (7.0, 7.0), f"{_u.mana}, {_e.mana}")

for _cls, _cs in (("Samurai", "StatBonusCast"), ("Silencer", "Silence")):
    _b = _cast_fight(0, ["broadsword"], [_cls])
    _x = next(x for x in _b.agents[1].actions if x.name == _cs)
    _until(_b, lambda: _x.swinging)
    check(f"a {_cls}'s first {_cs} comes after its cooldown of {_x.cooldown:g} s, not at once",
          0 <= _b.tick_count - _x.cooldown * A.tick_hz <= 100, f"at {_b.tick_count / A.tick_hz:.2f} s")


def _refills(period, joins=0, down=(), ticks=1600):
    """The ticks on which a unit gets mana from a Regeneration, if it comes `joins`
    ticks into the fight and is dying from the first to the second of `down`."""
    b = _mut_fight([], n=1, foes=1)[2]
    for a in b.agents:
        a.apply_status("stun", 1e6)
    for _ in range(joins):
        b.step()
    a = b.summon(b.agents[0], "Samurai", 1) if joins else b.agents[0]
    a.spec = dataclasses.replace(a.spec, mana=1e6)
    a.regen, a.regen_due, a.mana, got = ("Mana", period, 5.0), b.regen_from(period), 0.0, []
    a.revival = Revival(9999.0, 0.0, 20.0, True) if down else None
    while b.tick_count < ticks:
        if down and b.tick_count == down[0]:
            a.hp = 0.0
        was = a.mana
        b.step()
        if a.mana > was:
            got.append(b.tick_count)
    return got


check("Regeneration goes by the fight's clock, which is half a second ahead of the units",
      _refills(10.0) == [475, 975, 1475] and _refills(0.5, ticks=110) == [25, 50, 75, 100],
      f"{_refills(10.0)}, {_refills(0.5, ticks=110)}")
check("a unit that joins later gets its own on the same beats", _refills(10.0, joins=130) == [475, 975, 1475],
      f"{_refills(10.0, joins=130)}")
check("one that is down on a beat goes without", _refills(10.0, down=(440,)) == [975, 1475],
      f"{_refills(10.0, down=(440,))}")

_b, _u, _m, _r = _faller()
_x = _u.actions[0]
_x.cooldown_left = 5.0
_time = _down(_b, _u)
check("the cooldowns of a unit that is down stand still", _time == 115 and 4.9 < _x.cooldown_left <= 5.0,
      f"{_x.cooldown_left:.2f} s left after {_time} ticks")

if _core_available():
    def _beats(seed, period, value, stat="Mana", back=False):
        """Three Mages and two Tanks against a Samurai and a Silencer, all with a Regeneration."""
        b = _cast_fight(seed, [_item_for("Mage")] * 3 + [_item_for("Tank")] * 2, ["Samurai", "Silencer"], hp=900.0)
        for a in b.agents:
            a.regen, a.regen_due = (stat, period, value), b.regen_from(period)
            if back and a.team == 0:
                a.revival = Revival(9999.0, 0.0, 60.0, True)
                a.treeless.append(a.revival)
        return b
    for _label, _kw in (("10 mana every 0.5 s", dict(period=0.5, value=10.0)),
                        ("150 mana every 10 s", dict(period=10.0, value=150.0)),
                        ("20 health every 0.5 s", dict(period=0.5, value=20.0, stat="Health")),
                        ("units that come back between two beats of 3 s", dict(period=3.0, value=40.0, back=True))):
        _same, _n = 0, 0
        for _seed in range(6):
            _bs = [_beats(_seed, **_kw) for _ in range(2)]
            _res = _bs[0].run()
            _same += _ends_alike(_res, _bs[0].agents, _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT), 5e-2)
            _n += sum(v for k, v in _res.casts.items() if k != "attack")
        check(f"the core regenerates as the oracle does: {_label}", _same == 6 and _n > 20, f"{_same} of 6, {_n} casts")

print("\n== CasualitiesEating: with half the squad lost, the rest eat and hit harder (305) ==")
# `C_CasualitiesMutation.OnUnitRemoved` counts who is left each time a unit becomes a
# corpse, and `C_CasualitiesEatingMutation.Trigger` feeds them and gives them the bonus.
_rows = {src: next(mutation_params(m) for m in load_ruleset(source=src)["SimpleMutations"] if m["ID"] == 305)
         for src in ("install", *(("live",) if _LIVE_META.exists() else ()))}
check("305 asks for 50% of the squad and gives 30% armour and damage, in every copy of the data",
      all((p["humansLost"], p["percentage"], p["stats"], p["bonusValue"], p["bonusPercentage"])
          == (50, "true", "Armor,Damage", 30, "true") for p in _rows.values()), f"{_rows}")


def _table(n, dead=0, ids=(305,), item="broadsword", feeds=None):
    """`n` units with the mutation, `dead` of them on no health, and a stunned enemy out of the way."""
    t0, t1, b = _mut_fight(list(ids), item=item, n=n, foes=1)
    t1[0].x, t1[0].y = 200.0, 450.0
    t1[0].apply_status("stun", 1e6)
    _no_dodge(*t0)
    if feeds is not None:
        b.meal.feeds = feeds
    for a in t0[:dead]:
        a.hp = 0.0
    return t0, t1[0], b


def _mealtime(b, ticks=200):
    """The ticks until the squad eats, or None."""
    start = b.tick_count
    return b.tick_count - start if _until(b, lambda: b.meal.fed > 0, ticks) else None


_t0, _, _b = _table(4, 2)
_dmg, _arm = _t0[3].damage, _t0[3].armor
_clip = _b.in_ticks(death_time(_t0[0].spec))
_time = _mealtime(_b)
check("two of four fallen: the other two eat once the first of the dead is a corpse",
      _b.meal.fed == 2 and _time == _clip + 1 and _clip > 20, f"tick {_time}, death clip {_clip}")
check("and have 30% more damage and armour, in a status for each",
      all(abs(a.damage - 1.3 * _dmg) < 1e-9 and abs(a.armor - 1.3 * _arm) < 1e-9 and len(a.buffs) == 2
          for a in _t0[2:]) and _arm > 0.0, f"{_dmg} -> {_t0[3].damage}, {_arm} -> {_t0[3].armor}")
for _ in range(2000):
    _b.step()
_t0[2].hp = 0.0
for _ in range(100):
    _b.step()
check("it lasts the fight and comes once",
      _b.meal.fed == 2 and abs(_t0[3].damage - 1.3 * _dmg) < 1e-9 and len(_t0[3].buffs) == 2)
_got = {(n, dead): _mealtime(_table(n, dead)[2]) is not None for n, dead in
        ((2, 1), (3, 1), (3, 2), (4, 1), (5, 2), (5, 3), (7, 3), (7, 4), (2, 2))}
check("the share is rounded down, and nobody eats if nobody is left",
      _got == {(2, 1): True, (3, 1): False, (3, 2): True, (4, 1): False, (5, 2): False,
               (5, 3): True, (7, 3): False, (7, 4): True, (2, 2): False}, f"{_got}")
_t0, _, _b = _table(6, 3, feeds=2)
_first = _mealtime(_b)
_t0[3].hp = 0.0
_time = _mealtime(_b)
check("without food for all three left it waits, and the next loss asks again",
      _first is None and _time == _clip + 1 and _b.meal.fed == 2, f"{_first}, then {_time}")

_t0, _t1, _b = _mut_fight([305, 250], n=4, foes=1)
_t1[0].apply_status("stun", 1e6)
_extra = [a for a in _b.agents if a.team == 0 and a.summoned]
_t0[0].hp = _t0[1].hp = 0.0
_time = _mealtime(_b)
check("a summon is not one of the squad: it neither counts nor eats",
      len(_extra) == 1 and _b.meal.original == 4 and _b.meal.fed == 2 and not _extra[0].buffs)
_t0, _, _b = _table(4, 2)
_t0[2].status_evasions = [(100.0, 1)]
_mealtime(_b)
check("a unit that turns good statuses away eats and gets no bonus",
      _b.meal.fed == 2 and not _t0[2].buffs and len(_t0[3].buffs) == 2)
_t0, _foe, _b = _table(4, 2)
_b.step()
_foe.hp = 0.0
_res = _b.run()
check("the dead who are no corpses yet as the last enemy falls still count, and the food is spent",
      _res.winner == 0 and _res.ticks < _clip and _res.fed == 2, f"{_res.ticks} ticks, {_res.fed} ate")
_t0, _, _b = _table(4, 2, ids=(305, 246))
for _a in _t0:
    _a.revival.mana_cost = 0.0
_time = _mealtime(_b)
check("a unit that Revival is bringing back is lost until it is up",
      _time == _clip + 1 and _b.meal.fed == 2 and all(a.reviving for a in _t0[:2]))
_until(_b, lambda: all(a.hp > 0.0 for a in _t0[:2]), 400)
check("and has no bonus when it is", all(a.living and not a.buffs for a in _t0[:2]))



def _with_novices(seed, foes=3, enemy="Mancrack", humans=3):
    """Three Novices who merge into a MegaNovice, Warriors beside them, and the mutation."""
    rng, muts = random.Random(seed), [_MBY[305], _M306]
    specs = ([build_unit(_UBC_S, "Novice", 1, name="Novice") for _ in range(3)]
             + build_player_squad(_STRICT, [("broadsword", 1)] * humans))
    t0 = deploy(GRID, LAYOUT, specs, 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, enemy, 1, name=enemy) for _ in range(foes)], 1, "e1", rng)
    apply_class_skills(_STRICT, t0, muts)
    apply_to_agents(t0, muts, random.Random(seed))
    return t0, t1, Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


_t0, _t1, _b = _with_novices(1)
for _a in _t1:
    _a.apply_status("stun", 1e6)
_until(_b, lambda: sum(a.absorbed for a in _t0) == 3, 300)
_mega = next(a for a in _b.agents if a.spec.cls == "MegaNovice")
_t0[3].hp = _t0[4].hp = 0.0
_first = _mealtime(_b, 60)
_mega.hp = 0.0
_time = _mealtime(_b, 60)
check("Novices who are one MegaNovice count as three, and die with it",
      _b.meal.original == 6 and _first is None and _time is not None and _b.meal.fed == 1,
      f"{_first}, then {_time}, {_b.meal.fed} ate")

# The hunger comes off with the meal: the penalties on damage and armour, and HungerFury's
# attack speed (227: 40% at hunger level 1, 60% above), which is there for the hungry.
for _hunger, _anti in ((1, False), (2, False), (2, True)):
    _fed, _hungry = [], []
    for _lvl, _to in ((0, _fed), (_hunger, _hungry)):
        _run = _RS.new(_STRICT, seed=5)
        _run.squad = [type(_run.squad[0])("broadsword") for _ in range(4)]
        _run.mutations = [_MBY[305], _MBY[227]]
        _run.food.hunger_level, _run.food.amount = _lvl, 3.0
        _t0 = deploy(GRID, LAYOUT, _run.specs(no_hunger=_anti), 0, "p", random.Random(1))
        apply_class_skills(_STRICT, _t0)
        apply_to_agents(_t0, _run.mutations, random.Random(1))
        _run.set_table(_t0, 3, _anti)
        _to += _t0
    _was = [(a.damage, a.armor, a.spec.attack_period) for a in _hungry]
    _aside = _hungry[0].actions[-1] if _hungry[0].actions[-1].name == "attack" else next(
        x for x in _hungry[0].actions if x.name == "attack")
    _aside.since = _aside.cooldown_left = _half = 0.5 * _aside.cooldown
    for _a in _hungry[:3]:
        _a.eat()
    _speeds = [next(x for x in a.actions if x.name == "attack").cooldown for a in (_fed[0], _hungry[0])]
    check(f"hunger level {_hunger}{' under an AntiHunger' if _anti else ''} leaves the units that eat",
          all(abs(getattr(a, k) - getattr(f, k)) < 1e-9 for a, f in zip(_hungry[:3], _fed)
              for k in ("damage", "armor")) and abs(_speeds[0] - _speeds[1]) < 1e-9
          and abs(_hungry[0].spec.attack_period - _fed[0].spec.attack_period) < 1e-9
          and abs(_aside.cooldown_left - (_aside.cooldown - _half)) < 1e-9
          and (_was[0][0] == _fed[0].damage) == _anti and _was[0][2] < _fed[0].spec.attack_period
          and _hungry[3].hunger == () and _hungry[0].meal.feeds == 3, f"{_was[0]}")

_run = _RS.new(_STRICT, seed=5)
_run.squad = [type(_run.squad[0])("broadsword") for _ in range(6)]
_run.mutations = [_MBY[305], _MBY[269]]
_run.food.amount, _run.food.moves_left, _run.food.hunger_level = 3.0, 2, 2
_t0 = deploy(GRID, LAYOUT, _run.specs(), 0, "p", random.Random(1))
apply_to_agents(_t0, _run.mutations, random.Random(1))
_run.set_table(_t0, 6, False)
check("the food is enough for as many as UnderFeed (269) makes of it: 3 for 4",
      _t0[0].meal.feeds == 4 and [_run.food_needed(n) for n in (3, 4, 5)] == [2.0, 3.0, 4.0])
_team = [_ns(alive=k < 4, hp=1.0, max_hp=1.0) for k in range(6)]
_run._after_fight(_team, [], _ns(winner=0, seconds=1.0, fed=4))
check("the run pays it from the larder, and the squad is not hungry any more",
      (_run.food.amount, _run.food.moves_left, _run.food.hunger_level) == (0.0, _run.food.max_moves, 0),
      f"{_run.food}")

if _core_available():
    for _label, _ids, _items, _by in (
            ("Warriors", [305], ("broadsword",), None),
            ("hungry, with HungerFury", [305], ("broadsword", _item_for("Shooter")), (0.4, 0.4, 1.6)),
            ("brought back by Revival", [305, 246], ("broadsword", _item_for("Tank")), (0.7, 0.7, 1.0)),
            ("Novices and their MegaNovice", None, None, (0.7, 0.7, 1.0))):
        _same, _gap, _n = True, 0.0, 0
        for _seed in range(8):
            _bs = []
            for _ in range(2):
                _with = dict(seed=_seed, foes=2 + _seed % 3, enemy=("Mancrack", "Zombie", "Shocker")[_seed % 3])
                _t0, _t1, _b = _with_novices(**dict(_with, foes=4 + _seed % 3), humans=3 + _seed % 2) if _ids is None else _mut_fight(
                    _ids, **_with, loadout=[(_items[k % len(_items)], 1) for k in range(3 + _seed % 3)])
                for _a in _t0 if _by else ():
                    if _a.meal is not None:
                        _a.hunger = tuple(zip(("damage", "armor", "attack_speed"), _by))
                        for _k, _f in _a.hunger:
                            _a.spec = _a.spec.scaled(_k, _f)
                        next(x for x in _a.actions if x.name == "attack").cooldown /= _by[2]
                _t0[0].meal.feeds = 1 if _seed == 7 else 40
                _bs.append(_b)
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _n += _res.fed > 0
            _same &= (_res.winner, _res.ticks, _res.fed) == (_fr["winner"], _fr["ticks"], _fr["fed"])
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core feeds as the oracle does: {_label}, health and all",
              _n >= 4 and _same and _gap < 1e-2, f"{_n} of 8 fights with a meal, health gap {_gap:.1e}")

print("\n== blinks: away from a blow, or onto the farthest enemy (308) ==")
# `C_BlinkAwaySkill`, which the RangeBlinkers have and 308 gives the Throwers, and
# `C_MushroomBlinkSkill`. The row in the install: 25 of radius, a stun of 3 s, 10 s
# of cooldown and 20 mana.


def _blinker(near_by=2, seed=3, hurt=True, own="Thrower"):
    """A unit with a blink in the middle of the room, beside `near_by` enemies who are
    kept still, and a blow on it."""
    if own == "Thrower":
        t0, t1, b = _mut_fight([308], item=_item_for("Thrower"), n=1, foes=near_by + 1, seed=seed)
    else:
        size = int((_STRICT["Meta"]["Classes"].get(own) or {}).get("Size") or 1)
        t0 = _place_at(GRID, [build_unit(_UBC_S, own, 1, name=own, size=size)], _CELLS[:1], team=0)
        t1 = _place_at(GRID, [build_unit(_UBC_S, "Mancrack", 1, name="Mancrack")
                              for _ in range(near_by + 1)], _CELLS[1:near_by + 2], team=1)
        b = Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)
        _readied(b)
    u = t0[0]
    u.x, u.y = 200.0, 150.0
    for k, foe in enumerate(t1):
        foe.x, foe.y = (200.0 + 30.0 * (-1) ** k, 150.0) if k < near_by else (420.0, 150.0)
        foe.actions = []
    u.spec = u.spec.scaled("health", 100.0)
    u.hp = u.max_hp
    u.evasions = []
    if hurt:
        b.hit(1, u, 10.0, attacker=t1[0])
    return u, t1, b, next(x for x in u.actions if "Blink" in x.name)


_row = mutation_params(_MBY[308])
check("HumanBlinkAway (308) is in the install as read",
      (_row["radius"], _row["duration"], _row["manaCost"], _row["Cooldown"]) == (25, 3, 20, 10), f"{_row}")
_u, _foes, _b, _act = _blinker()
check("a blow makes a Thrower's blink due, and only a Thrower has it",
      _act.struck and _act.name == "HumanBlinkAway"
      and not any("Blink" in x.name for a in _mut_fight([308])[0] for x in a.actions))
_from, _mana = _u.pos, _u.mana
_up = _until(_b, lambda: _u.aloft, 100)
_hp = _u.hp
_b.hit(1, _u, 50.0, attacker=_foes[0])
check("it starts with the unit out of reach, and nothing is paid yet",
      _up and _u.hp == _hp and _u.pos == _from and _u.mana >= _mana and not _act.struck)
_until(_b, lambda: not _u.aloft, 200)
_away = min(_math.hypot(_u.x - f.x, _u.y - f.y) for f in _foes)
check("it ends out of reach of every enemy, by its own range, and is paid for",
      _away > _u.spec.range_world + _u.spec.body and _u.mana < _mana - 15.0
      and _act.cooldown_left > 9.0 and _u.target is None,
      f"{_away:.0f} from the nearest, range {_u.spec.range_world:.0f}, {_mana:.0f} -> {_u.mana:.0f} mana")
_t = _b.tick_count
_until(_b, lambda: _foes[0].has("stun"), 50)
check("and those who stood around the old place are stunned 0.12 s later, for the row's 3 s",
      _b.tick_count - _t == _b.in_ticks(0.12) and _foes[1].has("stun") and not _foes[2].has("stun")
      and abs(_foes[0].statuses["stun"] - 3.0) < 0.05,
      f"{_b.tick_count - _t} ticks, {_foes[0].statuses}")
_b.hit(1, _u, 10.0, attacker=_foes[0])
check("a second blow does nothing while the cooldown runs", not _act.struck)

_due = {}
for _name, _how in {
        "magic": lambda b, u, foe, act: b.hit(1, u, 10.0, magical=True, attacker=foe),
        "splash": lambda b, u, foe, act: b.hit(1, u, 10.0, attacker=foe, dtype=DT_PHYSICAL | DT_SECONDARY),
        "no mana": lambda b, u, foe, act: (setattr(u, "mana", 19.0), b.hit(1, u, 10.0, attacker=foe)),
        "stunned": lambda b, u, foe, act: (u.apply_status("stun", 1.0), b.hit(1, u, 10.0, attacker=foe)),
        "silenced": lambda b, u, foe, act: (u.apply_status("silence", 1.0), b.hit(1, u, 10.0, attacker=foe)),
        "a blow of nothing": lambda b, u, foe, act: b.hit(1, u, 0.0, attacker=foe),
        "an arrow": lambda b, u, foe, act: b.hit(1, u, 10.0, attacker=foe)}.items():
    _u, _foes, _b, _act = _blinker(hurt=False)
    _how(_b, _u, _foes[0], _act)
    _due[_name] = _act.struck
check("magic, splash and a unit that cannot act or pay set nothing off",
      _due == {"magic": False, "splash": False, "no mana": False, "stunned": False,
               "silenced": False, "a blow of nothing": True, "an arrow": True}, f"{_due}")
_u, _foes, _b, _act = _blinker(hurt=False)
for _foe in _foes:
    _foe.apply_status("stun", 1e6)
for _ in range(300):
    _b.step()
check("and without a blow it never goes", "HumanBlinkAway" not in _b.casts and not _act.struck)

_u, _foes, _b, _act = _blinker(own="RangeBlinker")
_until(_b, lambda: _u.aloft, 100)
_t = _b.tick_count
_until(_b, lambda: not _u.aloft, 100)
_down = _b.tick_count - _t
_until(_b, lambda: _foes[0].has("stun"), 100)
_late = _b.tick_count - _t
check("a RangeBlinker does the same, but its clip has an event before its end: the stun is due from there",
      _late == _b.in_ticks(1 / 6) + _b.in_ticks(0.12) and 0 < _late - _down < _b.in_ticks(0.12),
      f"down after {_down} ticks, the stun after {_late}")
_u, _foes, _b, _act = _blinker(own="Mushroom", hurt=False)
_far = _foes[-1]
_hp = _far.hp
_until(_b, lambda: _u.aloft, 400)
_until(_b, lambda: not _u.aloft, 400)
check("a Mushroom goes by itself, onto the farthest enemy",
      _math.hypot(_u.x - _far.x, _u.y - _far.y) < 1.0, f"{_u.pos} and {_far.pos}")
_until(_b, lambda: _far.hp < _hp, 50)
check("which then takes its attack's damage as magic and is pushed away",
      abs(_hp - _far.hp - apply_damage(_u.damage, _far.armor, _far.resistance, magical=True)) < 1e-6
      and _far.knockback is not None, f"{_hp - _far.hp:.1f} of {_u.damage}")

if _core_available():
    # Small squads for the Mushroom: with eight around it two are often as far away
    # as each other to a hundredth, and the two float widths choose differently.
    for _label, _enemy, _foes, _ids, _item, _pairs in (
            ("Throwers with 308 against Mancracks", "Mancrack", 8, [308], "Thrower", 2),
            ("Throwers with 308 against RangeBlinkers", "RangeBlinker", 2, [308], "Thrower", 2),
            ("RangeBlinkers", "RangeBlinker", 2, [], "Shooter", 2),
            ("Mushrooms", "Mushroom", 1, [], "Tank", 3)):
        _same, _gap, _n = 0, 0.0, 0
        for _seed in range(8):
            _bs = [_mut_fight(_ids, seed=_seed, enemy=_enemy, foes=_foes + _seed % 2,
                              loadout=[(_item_for(_item), 1), ("broadsword", 1)] * _pairs)[2] for _ in range(2)]
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _n += sum(v for k, v in _res.casts.items() if "Blink" in k)
            _same += (_res.winner, _res.ticks) == (_fr["winner"], _fr["ticks"])
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core blinks as the oracle does: {_label}, health and all",
              _n >= 4 and _same == 8 and _gap < 0.5, f"{_n} blinks, {_same} of 8 alike, health gap {_gap:.1e}")

print("\n== mines on the enemy (343) and the Tentacle's fright (371) ==")
# `C_MineSweeperSkill`: the units' Physical damage leaves a status on what it hits,
# and where that one falls 100 Magical damage goes off within 25.


def _minefield(gaps=(0.0, 20.0), ids=(343,), seed=1):
    """A squad of two that carries the mutation, off in a corner, and Mancracks in a row
    whose first is hit: the others stand `gaps` away from it."""
    t0, t1, b = _mut_fight(list(ids), n=2, foes=len(gaps), seed=seed)
    for k, u in enumerate(t0):
        u.x, u.y = 40.0, 60.0 + 40.0 * k
    for foe, gap in zip(t1, gaps):
        foe.x, foe.y = 300.0 + gap, 150.0
        foe.evasions = []
    for u in t0 + t1:
        u.apply_status("stun", 1e6)
    return t0, t1, b


_row = mutation_params(_MBY[343])
check("MineSweeper (343) is in the install as read", (_row["radius"], _row["damage"]) == (25, 100), f"{_row}")
_laid = {}
for _name, _how in {
        "a blow": lambda b, u, foe: b.hit(0, foe, 1.0, attacker=u),
        "magic": lambda b, u, foe: b.hit(0, foe, 1.0, magical=True, attacker=u),
        "splash": lambda b, u, foe: b.hit(0, foe, 1.0, attacker=u, dtype=DT_PHYSICAL | DT_SECONDARY),
        "nobody's": lambda b, u, foe: b.hit(0, foe, 1.0)}.items():
    _t0, _t1, _b = _minefield()
    _how(_b, _t0[0], _t1[0])
    _laid[_name] = _t1[0].mine is not None
check("only a unit's own Physical damage lays a mine",
      _laid == {"a blow": True, "magic": False, "splash": False, "nobody's": False}, f"{_laid}")
_t0, _t1, _b = _minefield()
_b.hit(0, _t1[0], 1.0, attacker=_t0[1])
_b.hit(0, _t1[0], 1.0, attacker=_t0[0])
check("a unit holds one mine, the first one's", _t1[0].mine == (25, 100, _t0[1]))
_b.hit(1, _t0[0], 1.0, attacker=_t1[0])
check("and the enemy lays none", _t0[0].mine is None)

_body = _t1[0].spec.body
_edge = 25.0 + 1.5 * _body
_t0, _t1, _b = _minefield(gaps=(0.0, 20.0, _edge - 0.1, _edge + 0.1))
_t0[1].x, _t0[1].y = 300.0, 160.0
_hp = [u.hp for u in _t1 + _t0]
_b.hit(0, _t1[0], 1e6, attacker=_t0[0])
_b.step()
_t = _b.tick_count
check("the blow that kills lays it too, and nothing goes off at once",
      not _t1[0].living and _t1[1].hp == _hp[1] and len(_b.mines) == 1)
_done = _b.damage_done[0]
_until(_b, lambda: _t1[1].hp < _hp[1], 50)
_lost = [round(h - u.hp, 6) for h, u in zip(_hp, _t1 + _t0)][1:]
_dealt = round(apply_damage(100.0, _t1[1].armor, _t1[1].resistance, magical=True), 6)
check("0.08 s later it takes 100 Magical from its own side within 25 and the bodies, and from nobody else",
      _b.tick_count - _t == 4 and _lost == [_dealt, _dealt, 0.0, 0.0, 0.0],
      f"{_b.tick_count - _t} ticks, {_lost}, {_dealt} each")
check("the damage is the squad's, and the blast lays no mine of its own",
      abs(_b.damage_done[0] - _done - 2 * _dealt) < 1e-6 and all(u.mine is None for u in _t1[1:]))

_t0, _t1, _b = _minefield(gaps=(0.0, 20.0, 50.0))
_t1[1].hp = 5.0
for _foe in (_t1[1], _t1[0]):
    _b.hit(0, _foe, 1e6 if _foe is _t1[0] else 1.0, attacker=_t0[0])
_t0[0].hp = 0.0
_hp = _t1[2].hp
_ok = _until(_b, lambda: _t1[2].hp < _hp, 50)
check("a mine sets off the next one, also when the unit that laid them is dead",
      _ok and not _t1[1].living and _b.tick_count == 9, f"tick {_b.tick_count}")
_t0, _t1, _b = _minefield()
_t1[0].status_evasions = [(100.0, 2)]
_b.hit(0, _t1[0], 1.0, attacker=_t0[0])
check("a unit that evades what is Negative gets none", _t1[0].mine is None)

# `C_FearTentacleSkill.BeforeFight`, which a unit that joins the fight runs as it is made.
_who = {}
for _seed in range(60):
    _t0, _t1, _b = _mut_fight([371], item=_item_for("Cultist"), n=3, foes=3, seed=_seed)
    _new = _b.summon(_t0[0], "Tentacle", 1, spawn=0.25)
    _hit = [k for k, foe in enumerate(_t1) if foe.has("panic")]
    _who[tuple(_hit)] = _who.get(tuple(_hit), 0) + 1
check("a Tentacle frightens one enemy, any of them, for the row's 2 s before it has even risen",
      set(_who) == {(0,), (1,), (2,)} and min(_who.values()) >= 10 and _new.spawning
      and _t1[_hit[0]].statuses["panic"] == mutation_params(_MBY[371])["duration"] == 2, f"{_who}")
_other = _b.summon(_t0[0], "SciTower", 1)
_there = _b.summon(_t1[0], "Tentacle", 1)
_plain = _mut_fight([], item=_item_for("Cultist"), n=3, foes=3)
_plain[2].summon(_plain[0][0], "Tentacle", 1)
check("no other summon does, nor the enemy's, nor a Tentacle without the mutation",
      _other.fears == _there.fears == () and not any(u.has("panic") for u in _t0 + _plain[1]))
_t0, _t1, _b = _mut_fight([371], item=_item_for("Cultist"), n=3, foes=3)
_ok = _until(_b, lambda: any(u.summoned for u in _b.agents), 500)
check("three Cultists' own cast does it the tick their Tentacle comes",
      _ok and sum(foe.has("panic") for foe in _t1) == 1)
check("371 counts the Cultists of a squad, 343 everybody",
      [_effect_on(build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Cultist", "Tank")]),
                  _MBY[i])["fraction"] for i in (371, 343)] == [0.5, 1.0])

if _core_available():
    for _label, _ids, _item, _n0 in (("343, swords", [343], "broadsword", 5),
                                     ("343, Shooters", [343], _item_for("Shooter"), 5),
                                     ("371", [371], _item_for("Cultist"), 6),
                                     ("both", [343, 371], _item_for("Cultist"), 6)):
        _same, _gap, _n = 0, 0.0, 0
        for _seed in range(8):
            _bs = [_mut_fight(_ids, seed=_seed, item=_item, n=_n0, foes=8,
                              enemy="PoringSmall" if _seed % 2 else "Mancrack")[2] for _ in range(2)]
            _seen = []
            _blow, _fright = _bs[0].blow_up, _bs[0].frighten
            _bs[0].blow_up = lambda m, f=_blow: (_seen.append(1), f(m))
            _bs[0].frighten = lambda a, s, f=_fright: (_seen.append(1), f(a, s))
            _res = _bs[0].run()
            _fr = _fast_battle(GRID, _bs[1].agents, seed=_seed, tables=_STRICT)
            _n += len(_seen)
            _same += (_res.winner, _res.ticks) == (_fr["winner"], _fr["ticks"])
            _gap = max([_gap] + [abs(a.hp - float(h)) for a, h in zip(_bs[0].agents, _fr["hp"])])
        check(f"the core does as the oracle: {_label}, health and all",
              _n >= 8 and _same == 8 and _gap < 0.5, f"{_n} times, {_same} of 8 alike, health gap {_gap:.1e}")

print("\n== the Monks' link, CSLinkDamage (327) and SeparateSpiritLinker (347) ==")
from sim.actions import LINK_THRESHOLD
from sim.battle import SpiritLink, link_action


def _monks(places, others=(), foes=((400.0, 200.0),), most=None, muts=(), seed=1, held=True):
    """Monks at `places`, other units as (class, x, y) and Mancracks at `foes`, all of
    them stunned but for the Monks. `most` is how many units may join a link."""
    t0, t1, b = _mut_fight(list(muts), foes=len(foes), seed=seed, loadout=[
        (_item_for(c), 1) for c in ["Monk"] * len(places) + [c for c, _, _ in others]])
    for u, (x, y) in zip(t0 + t1, [*places, *((x, y) for _, x, y in others), *foes]):
        u.x, u.y = x, y
        if held and link_action(u) is None:
            u.apply_status("stun", 1e6)
    for u in t0:
        if most is not None and link_action(u) is not None:
            link_action(u).params = {**link_action(u).params, "additional allied units": most}
    return t0, t1, b


def _names(units, team):
    return [next(k for k, u in enumerate(team) if u is m) for m in units]


def _linked_by(b, t0, ticks=200):
    """Step until there is a link, and say which units are in it."""
    assert _until(b, lambda: any(u.link for u in t0), ticks)
    return _names(next(u.link for u in t0 if u.link).members, t0)


_row3 = [(60.0, 60.0), (60.0, 90.0), (60.0, 120.0)]
_levels = [resolve_class_skills(_STRICT, {"Monk": n})["Monk"]["params"] for n in (3, 4, 5)]
check("the link of three, four and five Monks: how long, how much, how many more units, from 20% up",
      [(p["duration"], p["share percent"], p["additional allied units"], p[LINK_THRESHOLD])
       for p in _levels] == [(5, 30, 6, 20), (7, 50, 9, 20), (9, 85, 12, 20)], f"{_levels}")

_formed = {}
for _name, _n, _how in (("two", 2, None), ("three", 3, None), ("three, far apart", 3, "far"),
                        ("one silent", 3, "silence"), ("one stunned", 3, "stun"), ("one short of mana", 3, "mana")):
    _t0, _t1, _b = _monks([(60.0 + (120.0 * k if _how == "far" else 0.0), 60.0 + 30.0 * k) for k in range(_n)])
    if _n == 2:
        for _u in _t0:
            _u.actions = [*_monks(_row3)[0][0].actions]
    if _how in ("silence", "stun"):
        _t0[1].apply_status(_how, 60.0)
    if _how == "mana":
        _t0[1].mana = 29.0
    _b.group_links()
    _formed[_name] = [u.link_group is not None for u in _t0]
check("three Monks that could cast do it together, wherever they stand, and fewer never do",
      _formed == {"two": [False] * 2, "three": [True] * 3, "three, far apart": [True] * 3,
                  "one silent": [False] * 3, "one stunned": [False] * 3,
                  "one short of mana": [False] * 3}, f"{_formed}")

# Seven Monks in a row: 0 has the smallest x + y, and the threes go by the distance to it.
_t0, _t1, _b = _monks([(100.0 + 30.0 * k, 100.0) for k in (3, 0, 1, 5, 2, 4, 6)], most=0)
_b.group_links()
_groups = [_names(g.units, _t0) for g in _b.link_groups]
check("the Monk nearest the corner leads, and each three are the next nearest to it",
      _groups == [[1, 2, 4], [0, 5, 3]] and not _t0[6].link_busy, f"{_groups}")

# Three Monks, then a row that leads away from them: each is nearest to the one before.
_away = [("Tank", 200.0, 90.0), ("Tank", 60.0, 170.0), ("Tank", 60.0, 215.0), ("Tank", 250.0, 90.0)]
_got = {}
for _most in (0, 1, 2, 3, 9):
    _t0, _t1, _b = _monks(_row3, _away, most=_most)
    _b.group_links()
    _got[_most] = _names(_b.link_groups[0].units, _t0)[3:]
check("the others join one by one, each time the nearest to any that is in",
      _got == {0: [], 1: [4], 2: [4, 5], 3: [4, 5, 3], 9: [4, 5, 3, 6]}, f"{_got}")

# Five Monks, two of them out of mana and far off, and a Tank beside the others.
_got = []
for _first in (True, False):
    _t0, _t1, _b = _monks([*_row3, (300.0, 60.0), (300.0, 90.0)], [("Tank", 80.0, 90.0)], most=2)
    _t0[3].mana = _t0[4].mana = 0.0
    _b.no_link_yet[0] = _first
    _b.group_links()
    _got.append(_names(_b.link_groups[0].units, _t0)[3:])
check("Monks that can not cast go before the others in the side's first link, and not after it",
      _got == [[4, 3], [5]], f"{_got}")
_got = []
for _first, _most in ((True, 9), (False, 9), (False, 5), (False, 4)):
    _t0, _t1, _b = _monks([(60.0 + 20.0 * k, 60.0) for k in range(5)], [("Tank", 60.0, 90.0)], most=_most)
    _b.no_link_yet[0] = _first
    _b.group_links()
    _got.append(_names(_b.link_groups[0].units, _t0)[3:])
check("a Monk or two that are left over join as well, later only where the others leave room",
      _got == [[4, 3, 5], [4, 3, 5], [3, 5], [5]], f"{_got}")

_t0, _t1, _b = _monks(_row3, [("Tank", 90.0, 90.0), ("Medic", 90.0, 120.0)])
_mana = [u.mana for u in _t0]
_first = _linked_by(_b, _t0)
_links = [u.link for u in _t0]
_until(_b, lambda: not any(link_action(u).casting for u in _t0[:3]), 200)
check("the first of the three to finish links them all, and each pays for the cast",
      sorted(_first) == [0, 1, 2, 3, 4] and all(_links)
      and [m - u.mana for m, u in zip(_mana, _t0)][:3] == [30.0] * 3
      and [u.link for u in _t0] == _links and _b.casts["SpiritLink"] == 3
      and not any(u.link_busy or u.link_group for u in _t0) and not _b.link_groups,
      f"{_first}, mana {[u.mana for u in _t0]}")
_lasts = {}
for _n in (0, 6):
    _t0, _t1, _b = _monks(_row3, [("Tank", 90.0 + 25.0 * k, 90.0) for k in range(_n)])
    _linked_by(_b, _t0)
    _from = _b.tick_count
    _until(_b, lambda: not any(u.link for u in _t0), 600)
    _lasts[_n + 3] = (_b.tick_count - _from) * _b.dt
check("a link lasts its 5 seconds however many units are in it",
      all(abs(v - 5.0) <= 0.021 for v in _lasts.values()), f"{_lasts}")

# Its tree has no guard: a Monk stops its attack for the cast.
_t0, _t1, _b = _monks(_row3, foes=((75.0, 90.0),))
for _u in _t0:
    link_action(_u).cooldown_left = 0.2
_cut, _hurt = 0, _t1[0].hp
for _ in range(30):
    _was = [any(x.swinging and x.anim_timer > 0.05 for x in u.actions if x.name == "attack") for u in _t0]
    _b.step()
    _cut += sum(w and link_action(u).swinging for w, u in zip(_was, _t0))
check("the cast breaks into an attack", _cut == 3 and _t1[0].hp == _hurt, f"{_cut} attacks broken off")

# A link that still runs: its units come on top of the number.
_t0, _t1, _b = _monks(_row3, [("Tank", 90.0, 60.0), ("Tank", 90.0, 90.0), ("Tank", 400.0, 60.0),
                              ("Tank", 400.0, 90.0)], most=1)
_b.link_units([_t0[3], _t0[5], _t0[6]], 60.0, 30.0)
_t0[6].hp = 0.0
_b.group_links()
_group = _b.link_groups[0]
_got = _names(_group.units, _t0), _names(_group.related, _t0)
_ok = _got == ([0, 1, 2, 3], [5]) and _t0[5].link_busy
_t0[5].link = None
_b.group_links()
_ok &= not _group.related and not _t0[5].link_busy
_t0[5].link, _t0[3].link = _t0[3].link, _t0[3].link
check("the units that one of them is still linked to come along, but the dead or those whose "
      "link has ended do not", _ok, f"{_got}")

# Casts that are broken off.
_t0, _t1, _b = _monks(_row3, [("Tank", 90.0, 90.0)])
_until(_b, lambda: all(link_action(u).swinging for u in _t0[:3]), 50)
_t0[1].apply_status("stun", 0.5)
_got = _linked_by(_b, _t0)
check("a Monk that is stunned over it pays nothing and is not in the link, the others go on",
      _got == [0, 2, 3] and _t0[1].link is None and _t0[1].mana == _mana[1]
      and link_action(_t0[1]).cooldown_left == 0.0 and not _t0[1].link_busy, f"{_got}")
_t0, _t1, _b = _monks(_row3, [("Tank", 90.0, 90.0)])
_until(_b, lambda: all(link_action(u).swinging for u in _t0[:3]), 50)
_t0[0].hp = 0.0
for _u in _t0[1:3]:
    _u.apply_status("stun", 0.5)
_b.step()
_b.step()
check("without a Monk left the group is over and its units are free",
      not _b.link_groups and not any(u.link_busy or u.link_group for u in _t0)
      and not any(u.link for u in _t0))
_again = _until(_b, lambda: any(u.link for u in _t0), 300)
check("and two Monks do not cast", not _again and _b.casts.get("SpiritLink") == 3, f"{_b.casts}")

# MultiCast gives the cooldown and the mana back while the clip still runs.
_t0, _t1, _b = _monks(_row3, muts=(301,))
for _u in _t0:
    _u.on_cast = [(n, {**p, "chance": 100, "saveManaPercent": 100, "saveCooldownPercent": 100})
                  for n, p in _u.on_cast]
_early = 0
for _ in range(400):
    _b.step()
    _early += any(link_action(u).casting and not link_action(u).swinging and u.link_group for u in _t0)
check("a Monk casts again only once its last cast is over", _b.casts["SpiritLink"] >= 6 and not _early,
      f"{_b.casts['SpiritLink']} casts")

# What the others take.
_parts = {}
for _name, _dealt, _hp, _kw in (
        ("even", 90.0, (500.0, 500.0, 500.0), {}), ("one at 20%", 90.0, (500.0, 200.0, 500.0), {}),
        ("one near it", 90.0, (500.0, 210.0, 500.0), {}), ("both near it", 90.0, (500.0, 210.0, 205.0), {}),
        ("a scratch", 0.3, (500.0, 500.0, 500.0), {}), ("one dead", 90.0, (500.0, 0.0, 500.0), {}),
        ("the hurt one", 90.0, (150.0, 500.0, 500.0), {}), ("one in the air", 90.0, (500.0, 500.0, 500.0), {"aloft": 1})):
    _t0, _t1, _b = _monks(_row3)
    if "aloft" in _kw:
        _t0[1].aloft = True
    _b.link_units(_t0, 60.0, 30.0, 20.0)
    _max = _t0[0].max_hp
    for _u, _h in zip(_t0, _hp):
        _u.hp = _h * _max / 1000.0
    _was = [u.hp for u in _t0]
    _given = _b.share_out(_t0[0], _dealt * _max / 1000.0) * 1000.0 / _max
    _parts[_name] = [round(_given, 3)] + [round((w - u.hp) * 1000.0 / _max, 3) for w, u in zip(_was, _t0)]
check("the linked units take 30% in equal parts, none goes below 20% of its health for it, and "
      "what one can not take the next does",
      _parts["even"] == [27.0, 0.0, 13.5, 13.5] and _parts["one at 20%"] == [27.0, 0.0, 0.0, 27.0]
      and _parts["one near it"] == [27.0, 0.0, 10.0, 17.0] and _parts["both near it"] == [15.0, 0.0, 10.0, 5.0]
      and _parts["one dead"] == [27.0, 0.0, 0.0, 27.0] and _parts["the hurt one"] == [27.0, 0.0, 13.5, 13.5],
      f"{_parts}")
check("what a unit in the air should take is lost", _parts["one in the air"] == [27.0, 0.0, 0.0, 13.5],
      f"{_parts['one in the air']}")
_t0, _t1, _b = _monks(_row3)
_b.link_units(_t0, 60.0, 30.0, 20.0)
_was = [u.hp for u in _t0]
_b.share_out(_t0[0], 0.3)
check("less than 0.1 is not shared", [u.hp for u in _t0] == _was)

# SeparateSpiritLinker (347).
_parts = {}
for _name, _beside, _dealt, _hurt, _set, _muts in (
        ("a Tank", 1, 100.0, 0, {}, (347,)), ("without it", 1, 100.0, 0, {}, ()),
        ("two", 2, 100.0, 0, {}, (347,)), ("one near its end", 2, 100.0, 0, {4: 10.0}, (347,)),
        ("one dead", 2, 100.0, 0, {4: 0.0}, (347,)), ("the Tank itself", 1, 100.0, 3, {}, (347,)),
        ("one Tank of two", 2, 100.0, 3, {}, (347,)), ("a scratch", 1, 0.2, 0, {}, (347,)),
        ("half to the Tanks", 2, 100.0, 0, {}, (347,))):
    _t0, _t1, _b = _monks(_row3, [("Tank", 60.0, 120.0 + 25.0 * k) for k in range(_beside)], muts=_muts)
    if _name.startswith("half"):
        for _u in _t0[3:]:
            _u.takes_for_link = 0.5
    _b.link_units(_t0, 60.0, 30.0, 20.0)
    for _k, _h in _set.items():
        _t0[_k].hp = _h
    _was = [u.hp for u in _t0]
    _given = _b.share_out(_t0[_hurt], _dealt)
    _parts[_name] = [round(_given, 3)] + [round(w - u.hp, 3) for w, u in zip(_was, _t0)]
check("347: a Tank takes the whole share, and the other units nothing",
      _parts["a Tank"] == [30.0, 0.0, 0.0, 0.0, 30.0] and _parts["without it"] == [30.0, 0.0, 10.0, 10.0, 10.0],
      f"{_parts['a Tank']}, without 347 {_parts['without it']}")
check("two split it, though it takes one below 20% or kills it",
      _parts["two"] == _parts["one near its end"] == [30.0, 0.0, 0.0, 0.0, 15.0, 15.0], f"{_parts['one near its end']}")
check("and the part of one that has died since is lost",
      _parts["one dead"] == [30.0, 0.0, 0.0, 0.0, 15.0, 0.0], f"{_parts['one dead']}")
check("what the only Tank takes is split among all as ever, and with two the other one takes it",
      _parts["the Tank itself"] == [30.0, 10.0, 10.0, 10.0, 0.0]
      and _parts["one Tank of two"] == [30.0, 0.0, 0.0, 0.0, 0.0, 30.0],
      f"{_parts['the Tank itself']}, {_parts['one Tank of two']}")
check("the smallest damage is shared too", _parts["a scratch"] == [0.06, 0.0, 0.0, 0.0, 0.06], f"{_parts['a scratch']}")
check("a `separateShare` under 1 would leave the others the rest",
      _parts["half to the Tanks"] == [30.0, 0.0, 7.5, 7.5, 7.5, 7.5], f"{_parts['half to the Tanks']}")
check("347 is for the Tanks alone",
      _effect_on(build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Monk", "Tank")]),
                 _MBY[347])["fraction"] == 0.5)

# CSLinkDamage.
_rows = {src: next(mutation_params(m) for m in load_ruleset(source=src)["SimpleMutations"] if m["ID"] == 327)
         for src in (["install", "live"] if _LIVE_META.exists() else ["install"])}
check("327 deals 200 within 25 in the install and 400 in the live data",
      [(p["damage"], p["radius"]) for p in _rows.values()] == [(200, 25), (400, 25)][:len(_rows)], f"{_rows}")
check("327 is for the Monks alone",
      _effect_on(build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Monk", "Tank")]),
                 _MBY[327])["fraction"] == 0.5)


def _burst(foes, others=(), muts=(327,), prepare=None):
    """What a cast takes from each enemy, in ticks of its own."""
    t0, t1, b = _monks(_row3, others, foes, muts=muts)
    for u in t1:
        _no_dodge(u)
        u.evasions = []
        u.hp = u.max_hp
    for u in t0:
        u.spec = dataclasses.replace(u.spec, damage=0.0)     # their attacks take nothing
    if prepare is not None:
        prepare(t0, t1, b)
    was, log = [u.hp for u in t1], []
    for _ in range(150):
        b.step()
        now = [u.hp for u in t1]
        if now != was:
            log.append([w - h for w, h in zip(was, now)])
        was = now
    return t0, t1, b, log


_edge = 25.0 + _monks(_row3)[0][0].spec.body + _monks(_row3)[1][0].spec.body / 2
_t0, _t1, _b, _log = _burst(((60.0 + _edge - 0.5, 90.0), (60.0 + _edge + 0.5, 90.0), (62.0, 105.0), (200.0, 90.0)))
_one = apply_damage(200.0, _t1[0].armor, _t1[0].resistance, magical=True)
check("327: as the three link, each enemy within 25 of one of them takes its damage once",
      len(_log) == 1 and all(abs(x - w) < 1e-6 for x, w in zip(_log[0], (_one, 0.0, _one, 0.0)))
      and _b.casts["SpiritLink"] == 3, f"{_log}, one is {_one:.1f}")
_t0, _t1, _b, _log = _burst(((200.0, 90.0), (250.0, 90.0)), [("Tank", 180.0, 90.0)])
check("a unit that they link is as good as a Monk", len(_log) == 1 and _log[0][0] > 0.0 and not _log[0][1], f"{_log}")
_t0, _t1, _b, _log = _burst(((75.0, 90.0),), muts=())
check("without 327 the cast hurts nobody", not _log, f"{_log}")


def _lone(t0, t1, b):
    # The other two are stopped, and with nobody else to link the last one casts for itself.
    b.step()
    for u in t0[:2]:
        u.apply_status("stun", 60.0)


_t0, _t1, _b, _log = _burst(((75.0, 90.0),), prepare=_lone)
check("a Monk left alone links itself and hurts nobody",
      not _log and _t0[2].link is not None and len(_t0[2].link.members) == 1, f"{_log}")


def _flying(t0, t1, b):
    t1[0].aloft = t1[0].actions[0].flying = True


_t0, _t1, _b, _log = _burst(((75.0, 90.0),), prepare=_flying)
check("nor does it reach a unit in the air", not _log, f"{_log}")

if _core_available():
    def _close(muts, monks, others, foes, seed):
        """A fight that starts at arm's length, so that the first cast reaches somebody."""
        rng = random.Random(seed)
        spots = [(60.0 + 24.0 * (k // 5) + rng.uniform(0.0, 4.0), 60.0 + 30.0 * (k % 5) + rng.uniform(0.0, 4.0))
                 for k in range(monks + len(others) + foes)]
        ours = spots[:monks + len(others)]
        far = max(x for x, _ in ours) + 30.0 - 60.0
        return _monks(ours[:monks], [(c, *at) for c, at in zip(others, ours[monks:])],
                      [(x + far, y) for x, y in spots[:foes]], muts=muts, seed=seed, held=False)[2]

    for _label, _ids, _n, _others, _foes in (
            ("three Monks", [], 3, [], 3), ("seven and others", [], 7, ["Tank"] * 2, 5),
            ("327", [327], 5, ["Tank", "Tank", "Medic"], 6),
            ("347", [347], 3, ["Tank", "Tank", "Shooter"], 6), ("347 with 326", [347, 326], 5, ["Tank"] * 2, 6),
            ("327 with 326 and 301", [327, 326, 301], 6, ["Cultist"] * 3, 6)):
        _same, _gap, _casts, _took = 0, 0.0, 0, []
        for _seed in range(8):
            _b, _twin = (_close(_ids, _n, _others, _foes, _seed) for _ in range(2))

            def _counted(ag, members, duration, was=_b._link_addons, b=_b):
                before = b.damage_done[0]
                was(ag, members, duration)
                _took.append(b.damage_done[0] - before)
            _b._link_addons = _counted
            _res = _b.run()
            _fr = _fast_battle(GRID, _twin.agents, seed=_seed, tables=_STRICT)
            _casts += _b.casts.get("SpiritLink", 0)
            # A last hit may land a tick apart, by the rounding of float32.
            _same += _res.winner == _fr["winner"] and abs(_res.ticks - _fr["ticks"]) <= 1
            _gap = max([_gap] + [abs(max(a.hp, 0.0) - max(float(h), 0.0)) for a, h in zip(_b.agents, _fr["hp"])])
        check(f"the core links as the oracle does: {_label}, health and all",
              _casts >= 24 and _same == 8 and _gap < 0.5 and (sum(_took) > 0.0) == (327 in _ids),
              f"{_casts} casts, {_same} of 8 alike, health gap {_gap:.1e}, {sum(_took):.0f} damage by 327")

print("\n== Impostor: a Dodger starts behind the enemy, in disguise ==")
from sim.mutations import send_impostor

_row = mutation_params(_MBY[369])
check("Impostor (369) is in the install as read",
      (_MBY[369]["Class"], _row["value"], str(_row["percentage"]).lower(), _row["timer"])
      == ("Dodger", 70, "true", 5), f"{_row}")


def _sent(own=("Dodger", "Dodger", "Warrior"), foes=4, muts=(369,), prepare=None, seed=1):
    """A fight with an Impostor. Before he is chosen `prepare` sees both sides."""
    specs = build_player_squad(_STRICT, [(_item_for(c), 1) for c in own])
    held = [_MBY[i] for i in muts]
    specs = apply_to_specs(specs, held, random.Random(seed))
    pack = next(p for p in _STRICT["EnemyPacks"] if p["Class"] == "Mancrack")
    rng = random.Random(seed)
    t0 = deploy(GRID, LAYOUT, specs, 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, build_enemy_pack(_STRICT, pack)[:foes], 1, "e1", rng) if foes else []
    apply_class_skills(_STRICT, t0)
    apply_to_agents(t0, held, random.Random(seed))
    if prepare:
        prepare(t0, t1)
    places = [a.pos for a in t0]
    send_impostor(t0, t1, held)
    return t0, t1, places, Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


def _hurt(*shares):
    def prepare(t0, t1):
        for a, share in zip(t0, shares):
            a.hp = a.max_hp * share
    return prepare


_who = {}
for _name, _own, _shares in (
        ("both whole", ("Dodger", "Dodger", "Warrior"), (1.0, 1.0, 1.0)),
        ("the first one hurt", ("Dodger", "Dodger", "Warrior"), (0.5, 0.6, 1.0)),
        ("a Warrior first", ("Warrior", "Dodger", "Dodger"), (1.0, 0.2, 0.1)),
        ("no Dodger", ("Warrior", "Monk"), (1.0, 1.0))):
    _t0, _t1, _was, _b = _sent(_own, prepare=_hurt(*_shares))
    _who[_name] = [k for k, a in enumerate(_t0) if a.disguised]
    assert _who[_name] == [k for k, a in enumerate(_t0) if a.pos != _was[k]]
check("the Dodger with the most health goes, the first of equals, and nobody else",
      _who == {"both whole": [0], "the first one hurt": [1], "a Warrior first": [1], "no Dodger": []}, f"{_who}")
check("without an enemy nobody goes", not any(a.disguised for a in _sent(foes=0)[0]))


def _spread(t0, t1):
    t0[0].x, t0[0].y = 60.0, 100.0
    for foe, at in zip(t1, ((200.0, 100.0), (300.0, 30.0), (300.0, 180.0), (250.0, 100.0))):
        foe.x, foe.y = at


_t0, _t1, _was, _b = _sent(prepare=_spread)
check("he stands on the far side of the enemy farthest from him, body to body",
      _t0[0].pos == (300.0 + _t0[0].spec.body + _t1[2].spec.body, 180.0), f"{_t0[0].pos}")


def _still(t0, t1):
    """The enemies stand still, and the others of the squad are far from them."""
    _spread(t0, t1)
    _no_dodge(*t0, *t1)
    for foe in t1:
        foe.spec = foe.spec.scaled("health", 100.0)
        foe.hp = foe.max_hp


def _idle(units):
    for a in units:
        a.apply_status("stun", 1e6)


_t0, _t1, _was, _b = _sent(prepare=_still)
_u, _plain = _t0[0], _t0[1].damage
check("until his first attack his damage has the row's 70% more",
      abs(_u.damage - 1.7 * _plain) < 1e-9 and _u.max_hp == _t0[1].max_hp, f"{_plain} -> {_u.damage}")
_hp = _u.hp
_b.hit(1, _u, 50.0, attacker=_t1[0])
_b.hit(1, _u, 50.0, magical=True, attacker=_t1[0])
_b.afflict(_u, "anti_heal", 0.5)
_b.heal(_u, 50.0)
check("nothing hurts him, and a status still lands", _u.hp == _hp and _u.has("anti_heal"))
check("no enemy goes for him, and he casts nothing",
      _u.cant_cast and all(_u not in _b.foes_of(f, None) for f in _t1) and all(
          _b.pick_target(f, None) is not _u for f in _t1))
_idle(_t1 + _t0[1:])
_struck = []
_b.hit = lambda team, tgt, raw, *a, was=_b.hit, **kw: (
    _struck.append((_b.tick_count, raw, _u.disguised)), was(team, tgt, raw, *a, **kw))[1]
_until(_b, lambda: len(_struck) >= 2, 400)
check("his first attack hits with it and shows who he is, and the next is a plain one",
      len(_struck) == 2 and abs(_struck[0][1] - 1.7 * _plain) < 1e-9 and abs(_struck[1][1] - _plain) < 1e-9
      and not _struck[0][2] and not _u.buffs and _u in _b.foes_of(_t1[0], None),
      f"{[(t, round(d, 1)) for t, d, _ in _struck]}")
_hp = _u.hp
_b.hit(1, _u, 50.0, attacker=_t1[0])
check("and from there he can be hurt", _u.hp < _hp and not _u.cant_cast)

_t0, _t1, _was, _b = _sent(prepare=_still)
_idle(_t1 + _t0[1:])
for _foe in _t1:
    _foe.evasions = [(100.0, 100.0, False)]
_hp = [f.hp for f in _t1]
_until(_b, lambda: not _t0[0].disguised, 200)
check("an attack that is evaded has used the bonus up too",
      [f.hp for f in _t1] == _hp and _t0[0].damage == _plain and _b.tick_count < 200, f"tick {_b.tick_count}")

_t0, _t1, _was, _b = _sent(prepare=_still)
_idle(_t0 + _t1)
_until(_b, lambda: not _t0[0].disguised, 400)
check("without an attack it ends 5 s after the fight starts, 0.5 s of which come before the sim's clock",
      _b.tick_count == _b.in_ticks(4.5) and _t0[0].damage == _plain and _t0[0].alive,
      f"{_b.tick_count * _b.dt:.2f} s")

_t0, _t1, _was, _b = _sent(prepare=_still, muts=(369, 212))
_idle(_t1 + _t0[1:])
_u = _t0[0]
_u.punch.mana_cost = 0.0
_b.step()
_early = _u.punch.loaded, _t0[1].punch.loaded, _t0[1].punch.mana_cost > _t0[1].mana
_struck = []
_b.hit = lambda team, tgt, raw, *a, was=_b.hit, **kw: (_struck.append(raw), was(team, tgt, raw, *a, **kw))[1]
_until(_b, lambda: len(_struck) >= 2, 400)
check("SuperPunch waits until he is seen through, so the two never meet in one attack",
      not _early[0] and (_early[1] or _early[2]) and abs(_struck[0] - 1.7 * _plain) < 1e-9
      and abs(_struck[1] - _u.punch.mult * _plain) < 1e-6, f"{_early}, {_struck}, x{_u.punch.mult}")

_t0, _t1, _was, _b = _sent(("Dodger",), foes=1, prepare=_still)
_idle(_t0 + _t1)
_t1[0].hp = 0.0
_res = _b.run()
check("a fight that ends first counts him among those left",
      _res.winner == 0 and _res.survivors[0] == 1 and _t0[0].alive and not _t0[0].buffs, f"{_res.survivors}")


def _impostor_room(shares, muts=(369, 249), seed=4):
    """Who goes in a room of a run, where the wounds of the last fight count."""
    run = _RS.new(_STRICT, seed=seed)
    run.use_fast_core = False
    run.mutations = [_MBY[i] for i in muts]
    run.squad = [dataclasses.replace(run.squad[0], item=_item_for("Dodger"), hp=share) for share in shares]
    seen = []

    def spy(grid, agents, **kwargs):
        seen.append([(a.disguised, a.x, a.hp) for a in agents if a.team == 0])
        return Battle(grid, agents, **kwargs)
    import sim.run as module
    keep, module.Battle = module.Battle, spy
    try:
        run.fight(next(r for r in run.rooms.rooms.values() if r.kind == "fight"),
                  enemies=run.ally_specs([("Mancrack", 1)] * 3))
    finally:
        module.Battle = keep
    return [k for k, (hidden, _, _) in enumerate(seen[0]) if hidden], seen[0]


_went = [_impostor_room(s)[0] for s in ((0.4, 0.9, 0.7), (1.0, 0.9, 1.0), (0.3, 0.2, 0.5))]
check("in a run the wounds of the last fight decide who goes", _went == [[1], [0], [2]], f"{_went}")

if _core_available():
    def _pair369(own, muts, foes, seed):
        def make():
            specs = [(_item_for(own[k % len(own)]), 1) for k in range(len(own))]
            t0, t1, b = _mut_fight([i for i in muts if i != 369], seed=seed, loadout=specs, foes=foes)
            send_impostor(t0, t1, [_MBY[369]] if 369 in muts else [])
            return b
        return make(), make()

    for _label, _own, _ids in (
            ("alone", ("Dodger",), (369,)),
            ("a squad", ("Dodger", "Warrior", "Medic", "Shooter", "Dodger"), (369,)),
            ("with SuperPunch, Craggy and MedicRetreat", ("Dodger", "Medic", "Tank", "Dodger"), (369, 212, 317, 258)),
            ("with BuffAttack and PassiveStun", ("Dodger", "Dodger", "Mage"), (369, 318, 224))):
        _same, _alike, _gap, _hidden = 0, 0, 0.0, 0
        for _seed in range(8):
            _b, _twin = _pair369(_own, _ids, 2 * len(_own), _seed)
            _hidden += sum(a.disguised for a in _twin.agents)
            _res = _b.run()
            _fr = _fast_battle(GRID, _twin.agents, seed=_seed, tables=_STRICT)
            _same += _res.winner == _fr["winner"]
            _apart = max(abs(max(a.hp, 0.0) - max(float(h), 0.0)) for a, h in zip(_b.agents, _fr["hp"]))
            _alike += _res.ticks == _fr["ticks"] and _apart < 0.5
            _gap = max(_gap, _apart)
        # A crowded fight can drift by the rounding of float32, with an Impostor or
        # without. The squad's does on seed 7, where Python parts from itself too when
        # everybody starts 0.00001 to the side.
        check(f"the core plays an Impostor as the oracle does: {_label}, health and all",
              _hidden == 8 and _same == 8 and _alike >= 7,
              f"{_same} of 8 winners, {_alike} of 8 the same, largest health gap {_gap:.1e}")

print("\n== What a Dodge avoids, and what a Reflection gives back ==")
# `C_DodgeSkill` is an active skill that a blow sets off: Physical, and neither
# Secondary nor CantBeEvaded. The blow does nothing, and the unit jumps back when its
# tree gets there (NC-DodgeCSkill), which is when the cooldown starts. Until
# 2026-12-24 it took the first damage of any kind, from a stunned unit too, and
# nobody jumped. `C_ReflectionSkill` gives back what a Physical blow took, and the
# attacker's armour does not lower it.
def _dodgers(n=2, ids=(), foes=1, x=30.0, seed=1):
    """Dodgers beside each other and Mancracks `x` away that do nothing."""
    t0, t1, b = _mut_fight(list(ids), item=_item_for("Dodger"), n=n, foes=foes, seed=seed)
    for k, u in enumerate(t0):
        u.x, u.y = 200.0, 100.0 + 60.0 * k
    for k, foe in enumerate(t1):
        foe.x, foe.y, foe.evasions = 200.0 + x, 100.0 + 60.0 * k, []
        foe.apply_status("stun", 1e6)
    return t0, t1, b


_t0, _t1, _b = _dodgers()
_u, _foe = _t0[0], _t1[0]
_dodge = next(a for a in _u.actions if a.name == "Dodge")
_swing = next(a for a in _u.actions if a.name == "attack")
check("a Dodger's skill is an action above its attack, with the cooldown of its row",
      [a.name for a in _u.actions] == ["Dodge", "attack"] and _dodge.priority > _swing.priority
      and _dodge.cooldown == 15.0, f"{_dodge.cooldown}")
_until(_b, lambda: _swing.swinging, 200)
_began, _was, _at = _swing.swinging, _u.hp, _u.x
_got = [_b.hit(1, _u, 20.0, attacker=_foe) for _ in range(3)]
_still_ready = _dodge.cooldown_left
_b.step()
check("every blow that comes before its tree does is avoided, and the jump breaks off its swing",
      _began and _got == [False] * 3 and _u.hp == _was and _still_ready == 0.0
      and not _swing.swinging and _u.knockback is not None,
      f"{_got}, {_u.hp}")
_landed = _b.hit(1, _u, 20.0, attacker=_foe)
_until(_b, lambda: _u.knockback is None, 200)
check("it jumps back 40 units from the nearest enemy, and in the air a blow lands",
      _landed and abs((_at - _u.x) - _JB_SPEED ** 2 / (-2.0 * _JB_ACCEL)) < 2.0,
      f"{_at - _u.x:.1f}")
_rest = _dodge.cooldown_left
check("the cooldown runs from the jump", 15.0 - 0.7 < _rest < 15.0 - 0.4, f"{_rest:.2f} s left")

_out = {}
for _label, _kw, _do in (
        ("splash", {"dtype": DT_PHYSICAL | DT_SECONDARY}, None),
        ("magic", {"magical": True}, None),
        ("stunned", {}, lambda u, b: u.apply_status("stun", 1.0)),
        ("silenced", {}, lambda u, b: u.apply_status("silence", 1.0)),
        ("pushed", {}, lambda u, b: b.push(u, 0.0, 0.0, 70.0, -150.0)),
        ("a plain blow", {}, None)):
    _t0, _t1, _b = _dodgers()
    if _do is not None:
        _do(_t0[0], _b)
    _out[_label] = _b.hit(1, _t0[0], 20.0, attacker=_t1[0], **_kw)
check("splash, magic and a blow on a unit that cannot act or cast land",
      _out == {k: k != "a plain blow" for k in _out}, f"{_out}")

_t0, _t1, _b = _dodgers(ids=(351, 214))
_u, _row = _t0[0], mutation_params(_MBY[351])
_dodge = next(a for a in _u.actions if a.name == "Dodge")
_b.hit(1, _u, 20.0, attacker=_t1[0])
_b.step()
check("a Dodge is a cast: 214 shortens its cooldown and 351 gives its bonus",
      _dodge.cooldown < 15.0 and len(_u.buffs) == 1 and not _t0[1].buffs, f"{_dodge.cooldown:.1f} s, {_row}")

_t0, _t1, _b = _dodgers(ids=(258,))
check("MedicRetreat comes below a Dodger's skill and above its attack",
      [a.name for a in sorted(_t0[0].actions, key=lambda a: -a.priority)] == ["Dodge", "MedicRetreat", "attack"])

_t0, _t1, _b = _dodgers()
_u, _foe = _t0[0], _t1[0]
_no_dodge(_u)
_u.reflect_pct, _foe.hp = 50.0, _foe.max_hp
_lost = []
for _kw in ({}, {"dtype": DT_PHYSICAL | DT_SECONDARY}, {"magical": True}):
    _was = _foe.hp, _u.hp
    _b.hit(1, _u, 20.0, attacker=_foe, **_kw)
    _lost.append((round(_was[0] - _foe.hp, 6), round(_was[1] - _u.hp, 6)))
check("a Reflection gives back its share of a physical blow, none of splash or magic, whatever the armour",
      _foe.armor > 0.0 and _lost[0][0] == _lost[0][1] / 2 > 0.0 and _lost[1][0] == _lost[2][0] == 0.0
      and _lost[2][1] > 0.0, f"{_lost}")

if _core_available():
    for _label, _own, _ids, _enemy, _n in (
            ("five Dodgers", ("Dodger",) * 5, (), "Mancrack", 8),
            ("Dodgers that cast more and faster", ("Dodger",) * 5, (351, 214, 301, 252), "Mancrack", 8),
            ("Dodgers that retreat", ("Dodger",) * 4 + ("Medic",) * 2, (258,), "Mancrack", 8),
            ("Dodgers against Shooters' bounces", ("Shooter", "Dodger") * 2, (248,), "Ostrich", 3),
            ("against a Reflection", ("Warrior", "Shooter", "Monk", "Monk", "Monk"), (), "BladeMailer", 6)):
        _same, _alike, _gap, _jumps = 0, 0, 0.0, 0
        for _seed in range(8):
            _b, _twin = (_mut_fight(list(_ids), seed=_seed, loadout=[(_item_for(c), 1) for c in _own],
                                    enemy=_enemy, foes=_n)[2] for _ in range(2))
            _res = _b.run()
            _fr = _fast_battle(GRID, _twin.agents, seed=_seed, tables=_STRICT)
            _jumps += _res.casts.get("Dodge", 0)
            _same += _res.winner == _fr["winner"]
            _alike += _res.ticks == _fr["ticks"]
            if _res.ticks == _fr["ticks"]:
                _gap = max([_gap] + [abs(max(a.hp, 0.0) - max(float(h), 0.0))
                                     for a, h in zip(_b.agents, _fr["hp"])])
        check(f"the core plays them as the oracle does: {_label}",
              _same == 8 and _alike >= 7 and _gap < 0.5 and (_jumps > 0 or _enemy == "BladeMailer"),
              f"{_same} of 8 winners, {_alike} of 8 lengths, health gap {_gap:.1e}, {_jumps} jumps")

print("\n== a unit that comes out pushes those it touches, and the SpiderSummoner's egg ==")
# `TeamExtensions.PushBack`, `C_SpiderSummonSkill` and `C_TransformAfterDeathSkill`
# (notes/reference-sim.md, "The push of a unit that comes out").
from sim.battle import EGG_SPEED, EGG_SPREAD, EGG_WAVE, LANDING_PUSH


def _lined_up(squad, foes, seed=0):
    """Units that do nothing, with health to spare: each is (class, x, y)."""
    ags = [_place_at(GRID, [build_unit(_UBC_S, c, 1, name=c, **_body_of(_STRICT, c))], _CELLS[:1], team=t)[0]
           for t, side in enumerate((squad, foes)) for c, _, _ in side]
    b = Battle(GRID, ags, seed=seed, tables=_STRICT)
    for a, (_, x, y) in zip(ags, [*squad, *foes]):
        _only(a)
        a.spec = dataclasses.replace(a.spec, health=1e5)
        a.x, a.y, a.hp = x, y, 1e5
    return _readied(b)


def _brood(own=((60.0, 100.0), (100.0, 100.0)), seed=0):
    """A SpiderSummoner with nothing but its egg, and some Novices to its left."""
    b = _lined_up([("Novice", x, y) for x, y in own], [("SpiderSummoner", 250.0, 100.0)], seed)
    ss = b.agents[-1]
    whole = Battle(GRID, [dataclasses.replace(ss, actions=[])], tables=_STRICT).agents[0]
    ss.actions = [x for x in whole.actions if x.name == "SpiderSummon"]
    ss.actions[0].cooldown_left = 0.0
    ss.tree = _unit_tree(ss.actions)
    return b, ss, b.agents[:-1], ss.actions[0]


_b, _ss, _us, _act = _brood()
_until(_b, lambda: _b.eggs)
_egg, _t0 = _b.eggs[0], _b.tick_count
check("the egg goes to where the farthest enemy stands, for 260 mana, and the next one looks anew",
      (_egg.x, _egg.y) == (60.0, 100.0) and _ss.mana == _ss.spec.mana - 260.0 and _act.aim is None, f"{_egg.x}")
check("at 300 a second, and its wave comes 0.12 s after it lands",
      _egg.due - _t0 == round((190.0 / EGG_SPEED + EGG_WAVE) * A.tick_hz), f"{_egg.due - _t0}")
_edge = 60.0 + 30.0 + _us[1].spec.body
_us[0].x, _us[1].x = 150.0, _edge - 0.01        # one walks away, the other comes near enough
_ss.x, _ss.y = 60.0, 112.0                        # and its own side is not hurt
_cost = apply_damage(100.0, _us[1].armor, _us[1].resistance, magical=True)
_until(_b, lambda: not _b.eggs)
_new = _b.agents[-1]
check("100 Magical damage to the enemies within 30 of there and no others",
      [round(1e5 - a.hp, 6) for a in _us] == [0.0, round(_cost, 6)] and _ss.hp == 1e5,
      f"{[1e5 - a.hp for a in _b.agents[:3]]}")
check("the spider comes out within 8 of there on each axis, and takes 1.17 s to appear",
      _new.spec.cls == "SpiderSummon" and max(abs(_new.x - 60.0), abs(_new.y - 100.0)) <= EGG_SPREAD
      and _new.spawning and abs(_new.anim_timer - 1.17) < 0.05 and not _new.temporary, f"{_new.pos}, {_new.anim_timer:g}")
check("it pushes away whoever it touches, of its own side too, and is not pushed itself",
      _ss.knockback is not None and _new.knockback is None
      and all((a.knockback is not None) is (_math.dist(a.pos, _new.pos) <= a.spec.body + _new.spec.body)
              for a in (*_us, _ss)))

_far = LANDING_PUSH[0] ** 2 / -2.0 / LANDING_PUSH[1]
_b = _lined_up([("Novice", 100.0, 100.0), ("Novice", 130.0, 100.0), ("Novice", 100.0, 100.0)],
               [("Novice", 100.0, 110.0), ("Novice", 90.0, 100.0)])
_a0, _a1, _new, _e0, _e1 = _b.agents
_e1.sustain = 2.0
_b.push_away(_new)
_at = [a.pos for a in _b.agents]
_side = _a0.knockback
while any(a.knockback for a in _b.agents):
    _b.step()
_went = [_math.dist(a.pos, p) for a, p in zip(_b.agents, _at)]
check("about 16 away, straight from the new one, and half as far with twice the slowing down",
      abs(_went[3] - _far) < 1.0 and abs(_e0.x - 100.0) < 1e-6 and _e0.y > 120.0
      and abs(_went[4] - _far / 2) < 1.0 and _e1.x < 90.0, f"{[round(d, 2) for d in _went]}")
check("those it does not touch stay, and the new one too", _went[1] == _went[2] == 0.0, f"{_went}")
check("one on the very same point goes in a random direction",
      abs(_went[0] - _far) < 1.0 and abs(_math.hypot(*_side[:2]) - 1.0) < 1e-9 and 0.0 not in _side[:2], f"{_side}")

_b, _ss, _us, _act = _brood()
_until(_b, lambda: _b.eggs)
_ss.hp = 0.0
_res = None
_b.a = dataclasses.replace(_b.a, max_fight_seconds=(_b.eggs[0].due + 60) / A.tick_hz)
_res = _b.run()
check("a side with an egg in the air is not beaten yet, and then has its spider",
      _res.winner is None and [a.spec.cls for a in _b.agents if a.team == 1 and a.living] == ["SpiderSummon"])
_b.agents[-1].hp = 0.0
_b.a = dataclasses.replace(_b.a, max_fight_seconds=60.0)
check("without either it is", _b.run().winner == 0)

_b, _ls, _us, _acts = _lure(1)
_until(_b, lambda: _bite_of(_us[0]))
_bite_of(_us[0]).eggs = 2
_from = _us[0].pos
_until(_b, lambda: _young(_b))
_two = _young(_b)
check("a Leech pushes its carrier, and the second one the first",
      _us[0].knockback is not None and [a.knockback is not None for a in _two] == [True, False])
while any(a.knockback for a in _b.agents):
    _b.step()
check("so that they come to stand apart", _math.dist(_two[0].pos, _two[1].pos) > _far - 1.0
      and _math.dist(_us[0].pos, _from) > _far - 1.0 and all(a.inert for a in _two))

_b = _lined_up([("Novice", 60.0, 100.0)], [("PoringMedium", 250.0, 100.0), ("Novice", 262.0, 100.0)])
_whole = Battle(GRID, [dataclasses.replace(_b.agents[1], actions=[], on_death=[])], tables=_STRICT).agents[0]
_b.agents[1].on_death = _whole.on_death
_b.agents[1].hp = 0.0
_b.step()
_kids = _b.agents[3:]
_r = _b.agents[1].spec.body - _kids[0].spec.body / 2
check("a PoringMedium leaves three small ones, up to 12 from it on each axis, that push the others",
      [a.spec.cls for a in _kids] == ["PoringSmall"] * 3 and _r == 12.0
      and all(max(abs(a.x - 250.0), abs(a.y - 100.0)) <= _r for a in _kids)
      and len({a.pos for a in _kids}) == 3 and _kids[2].knockback is None
      and _b.agents[2].knockback is not None, f"{[a.pos for a in _kids]}")
_b = _lined_up([("Novice", 60.0, 100.0)], [("Ostrich", 250.0, 100.0), ("Novice", 260.0, 100.0)])
_whole = Battle(GRID, [dataclasses.replace(_b.agents[1], actions=[], on_death=[])], tables=_STRICT).agents[0]
_b.agents[1].on_death = _whole.on_death
_b.agents[1].hp = 0.0
_b.step()
check("one that turns into one other stands where it fell, and pushes nobody",
      _b.agents[-1].spec.cls == "OstrichRider" and _b.agents[-1].pos == (250.0, 100.0)
      and _b.agents[2].knockback is None)

if _core_available():
    # A charge that ends one tick apart parts two fights with Ostriches, as it
    # did before anything was pushed.
    for _label, _squad, _foes, _hp, _left in (
            ("two SpiderSummoners", ["broadsword"] * 4 + ["crossbow"] * 2, ["SpiderSummoner"] * 2, 6.0, 0.05),
            ("one behind a wall of Mancracks", ["shield"] * 2 + ["gun"] * 4,
             ["Mancrack"] * 6 + ["SpiderSummoner"], 6.0, 0.3),
            ("two LeechSummoners", ["broadsword"] * 6, ["LeechSummoner"] * 2, 8.0, 0.05),
            ("PoringMediums", ["broadsword"] * 4 + ["gun"] * 2, ["PoringMedium"] * 3, 6.0, 0.02),
            ("Ostriches", ["broadsword"] * 4 + ["gun"] * 2, ["Ostrich"] * 3, 6.0, 0.1)):
        _same, _alike, _gap, _pushed, _won = 0, 0, 0.0, 0, 0
        for _seed in range(8):
            _b, _twin = (_leech_fight(_squad, _foes, seed=_seed, hp=_hp) for _ in range(2))
            for a in (*_b.agents, *_twin.agents):
                a.hp *= _left if a.team else 1.0
            _say = _b.push_away

            def _counted(new, say=_say):
                global _pushed
                _pushed += 1
                say(new)
            _b.push_away = _counted
            _res = _b.run()
            _fr = _fast_battle(GRID, _twin.agents, seed=_seed, tables=_STRICT)
            _same += _res.winner == _fr["winner"]
            _won += _res.winner == 0
            _alike += _res.ticks == _fr["ticks"]
            if _res.ticks == _fr["ticks"]:
                _gap = max([_gap] + [abs(max(a.hp, 0.0) - max(float(h), 0.0))
                                     for a, h in zip(_b.agents, _fr["hp"])])
        check(f"the core plays them as the oracle does: {_label}",
              _same == 8 and _gap < 0.5 and (_alike >= 4 if _foes[0] == "Ostrich" else _alike >= 7 and _pushed > 0),
              f"{_same} of 8 winners, {_alike} of 8 lengths, health gap {_gap:.1e}, {_pushed} came out, {_won} won")

print("\n== a hit or a cost that comes out even ==")
# Sums that come to 0 health or to a cost exactly can miss it in the last digit, not
# in the same way in 32 and in 64 bits (notes/reference-sim.md, "Two ties").
from sim.actions import MANA_TIE
from sim.battle import HP_TIE


def _even(own, foe, hp=None, mana=None, times=1.0, seconds=30.0):
    """One of `own` against one `foe`, whose health or mana is set. The ticks to the
    end and what the squad's unit has left, in the oracle and in the core."""
    out = []
    for core in (False, True):
        b = _leech_fight([own], [foe], seed=3, hp=times)
        us, it = b.agents
        us.x, us.y, it.x, it.y = 200.0, 100.0, 230.0, 100.0
        us.evasions, it.evasions = [], []
        it.hp = it.hp if hp is None else hp
        if mana is not None:
            it.mana = mana
            for x in it.actions:        # ready before a hit brings any mana back
                if x.name != "attack":
                    x.cooldown = x.cooldown_left = 0.1
        b.a = dataclasses.replace(b.a, max_fight_seconds=seconds)
        if core:
            r = _fast_battle(GRID, b.agents, seed=3, tables=_STRICT, assumptions=b.a)
            out.append((r["ticks"], round(float(r["hp"][0]), 1)))
        else:
            out.append((b.run().ticks, round(b.agents[0].hp, 1)))
    return out


_b = _leech_fight(["broadsword"], ["Mancrack"], seed=3, hp=1.0)
_blow = apply_damage(_b.agents[0].spec.damage, _b.agents[1].armor, _b.agents[1].resistance)
if _core_available():
    _ends = [_even("broadsword", "Mancrack", hp=3 * _blow + d) for d in (-1.0, HP_TIE / 2, HP_TIE * 20)]
    check("a hit that leaves less than 0.001 health kills, in both engines, and one that leaves more does not",
          all(o == c for o, c in _ends) and _ends[0] == _ends[1] and _ends[2][0][0] > _ends[1][0][0], f"{_ends}")
    _ends = [_even("shield", "SpiderSummoner", mana=260.0 + d, times=20.0, seconds=4.5)
             for d in (1.0, -MANA_TIE / 2, -1.0)]
    check("mana that is less than 0.001 short pays for a skill of the tree, in both engines, and more is not",
          all(o == c for o, c in _ends) and _ends[0] == _ends[1] != _ends[2], f"{_ends}")

print("\n== the Shooters' aura, on summons too (330, 339) ==")
# `C_StatBonusCSGroup.OnInserted`: whoever joins the side gets the status as well.


def _aura_side(shooters, muts=(), extra=(), foes=("Mancrack",), seed=0, hp=4000.0):
    """The squad with its class skills and mutations, as a run gives them."""
    rng, ms = random.Random(seed), [_MBY[i] for i in muts]
    specs = build_player_squad(_STRICT, [(_item_for("Shooter"), 1)] * shooters
                               + [(i, 1) for i in extra])
    specs = apply_to_specs(specs, ms, random.Random(seed))
    t0 = deploy(GRID, LAYOUT, specs, 0, "p", rng)
    t1 = deploy(GRID, LAYOUT, [build_unit(_UBC_S, c, 1, name=c) for c in foes], 1, "e1", rng)
    apply_class_skills(_STRICT, t0, ms)
    apply_to_agents(t0, ms, random.Random(seed))
    before_fight_summons(_STRICT, GRID, LAYOUT, t0, t1, ms, random.Random(seed))
    for a in t0 + t1:
        a.spec = dataclasses.replace(a.spec, health=hp)
        a.hp = hp
    return t0, t1, Battle(GRID, t0 + t1, seed=seed, tables=_STRICT)


def _summon_gets(shooters, muts=()):
    """The aura on a Warrior beside the Shooters, and how much faster a CatBot hits."""
    t0, t1, b = _aura_side(shooters, muts, ("broadsword",))
    mine, theirs = b.summon(t0[-1], "CatBotSummon", 1), b.summon(t1[0], "CatBotSummon", 1)
    ratio = _cd(theirs) / _cd(mine)
    return round(t0[-1].attack_speed_pct, 6), round(100.0 * ratio - 100.0, 6)


_got = {n: _summon_gets(n) for n in (1, 2, 3, 4, 5)}
check("2, 3, 4 and 5 Shooters make their side attack 10, 20, 40 and 70% faster, a summon as well",
      _got == {1: (0.0, 0.0), 2: (10.0, 10.0), 3: (20.0, 20.0), 4: (40.0, 40.0), 5: (70.0, 70.0)},
      f"{_got}")
_got = [_summon_gets(3, m) for m in ((339,), (330,), (330, 339), (339, 330))]
check("339 adds 10 to it for all, and 330 doubles what a summon gets, the 10 included",
      _got == [(30.0, 30.0), (20.0, 40.0), (30.0, 60.0), (30.0, 60.0)], f"{_got}")
check("neither does anything without two Shooters", _summon_gets(1, (330, 339)) == (0.0, 0.0))
if _core_available():
    for _label, _n, _ids, _more in (
            ("no mutation", 3, [], ["Cultist"] * 3), ("330", 3, [330], ["Cultist"] * 3),
            ("339", 2, [339], ["Cultist"] * 3), ("both, and a grid bonus", 4, [330, 339, 363], ["Monk"] * 3)):
        _made = 0

        def _with_summons(seed):
            return _aura_side(_n, _ids, [_item_for(c) for c in _more], ("Mancrack", "Mancrack"), seed)[2]
        _ok, _err = _both(_with_summons, seeds=6)
        _probe = _with_summons(0)
        _probe.run()
        _made = sum(a.summoned for a in _probe.agents)
        check(f"the core gives summons the aura as the oracle does: {_label}",
              _ok and _err < 0.01 and _made > 0, f"{_made} summons, damage error {_err:.4f}%")

print("\n== an attack's wait, when the attack speed changes under it ==")
# `C_Action.Update` counts the seconds since the swing, and `IsNotOnCooldown` asks if they
# reach the attack period of the moment.


def _swings(changes, ticks=400):
    """The ticks at which a Shooter's swings begin. `changes` are (seconds after the first
    swing, percentage, for how long)."""
    _, _, b = _mut_fight([], item=_item_for("Shooter"), n=1, foes=1, seed=0)
    u, foe = b.agents
    foe.apply_status("stun", 1e6)
    foe.spec = dataclasses.replace(foe.spec, health=1e6)
    foe.hp, foe.x, foe.y, u.x, u.y = 1e6, 80.0, 60.0, 60.0, 60.0
    act, at, was = _act_of(u, "attack"), [], 0.0
    todo = sorted(changes)
    for _ in range(ticks):
        while at and todo and b.tick_count - at[0] >= round(todo[0][0] * A.tick_hz):
            _, pct, seconds = todo.pop(0)
            b.add_stat_buff(u, seconds, (("attack_speed", pct, True),))
        b.step()
        if act.since < was or (not at and act.cooldown_left > 0.0):
            at.append(b.tick_count)
        was = act.since
    return [round((t - at[0]) / A.tick_hz, 2) for t in at], act.cooldown


_plain, _period = _swings([])
check("with a steady attack speed the swings are a period apart",
      all(abs(b - a - _period) <= 0.041 for a, b in itertools.pairwise(_plain)) and len(_plain) > 3,
      f"{_plain[:5]}, period {_period:.2f}")
_fast, _ = _swings([(0.75 * _period, 100.0, 1e6)])
check("twice the attack speed three quarters into the wait ends it at once",
      abs(_fast[1] - 0.75 * _period) <= 0.061 and abs(_fast[2] - _fast[1] - 0.5 * _period) <= 0.061,
      f"{_fast[:4]}")
_slow, _ = _swings([(0.75 * _period, -50.0, 1e6)])
check("half of it makes the whole wait twice as long, what is over included",
      abs(_slow[1] - 2.0 * _period) <= 0.061, f"{_slow[:4]}")
_none, _ = _swings([(0.25 * _period, -100.0, 2.0 * _period)])
check("a unit with no attack speed does not swing, and its wait is over when it has it back",
      abs(_none[1] - 2.25 * _period) <= 0.081 and abs(_none[2] - _none[1] - _period) <= 0.061,
      f"{_none[:4]}")

print("\n== BlindDefense (667): a Tank that taunts stands, does not hit and is hard to hurt ==")
_brace = _MBY[667]["Param1Value"]
_states = {}
for _ids in ((), (667,), (667, 328)):
    _t, _e, _b = _tanks(_row3, [(110.0, 90.0)], muts=_ids)
    _readied(_b)
    _was = [a.armor for a in _t]
    _until(_b, lambda: _e[0].taunts, 200)
    _u = next(a for a, w in zip(_t, _was) if a.armor > w)
    _w, _rest = _was[_t.index(_u)], [a for a in _t if a is not _u]
    _spot, _gain = (_u.x, _u.y), _u.armor - _w
    _held = (_u.speed, _u.attack_speed_bonus_pct, [a.speed > 0.0 for a in _rest])
    _act, _swung, _went, _long, _began = _act_of(_u, "attack"), 0, 0.0, 0, _b.tick_count
    while _u.speed == 0.0 and _long < 400:
        _b.step()
        _long += 1
        if _u.speed == 0.0:
            _swung += _act.swinging
            _went = max(_went, _math.dist(_spot, (_u.x, _u.y)))
    _states[_ids] = (_gain, _held, _swung, round(_went, 6), round(_long / A.tick_hz, 2))
_gains = [v[0] for v in _states.values()]
check("the one that taunts has the row's 120 armour, and the skill's own 50% counts on it too",
      _brace == 120 and abs(_gains[1] - _gains[0] - 1.5 * _brace) < 1e-6
      and abs(_gains[2] - _gains[1]) < 1e-6, f"{_gains}")
check("and neither speed nor attack speed, for as long as the taunt, which 328 makes longer",
      _states[()][1][0] > 0.0 and all(_states[k][1] == (0.0, -100.0, [True, True])
                                      for k in ((667,), (667, 328)))
      and abs(_states[(667,)][4] - 3.0) <= 0.021 and abs(_states[(667, 328)][4] - 4.0) <= 0.021,
      f"{ {k: v[1:] for k, v in _states.items()} }")
check("in that time it neither moves nor swings",
      _states[(667,)][2] == 0 and _states[(667,)][3] == 0.0, f"{_states[(667,)]}")

_t, _e, _b = _tanks([(60.0, 60.0)], [(110.0, 60.0)], muts=(667,))
_u, _w = _t[0], _t[0].armor
_b.taunt(_u, 1.0)
_n1, _a1 = sum(any(s[0] == "speed" for s in b.stats) for b in _u.buffs), _u.armor
for _ in range(25):
    _b.step()
_b.taunt(_u, 1.0)
_n2, _a2 = sum(any(s[0] == "speed" for s in b.stats) for b in _u.buffs), _u.armor
for _ in range(45):
    _b.step()
_still = _u.speed
for _ in range(7):
    _b.step()
check("a second taunt only makes it last longer",
      (_n1, _n2) == (1, 1) and _a1 == _a2 and _a1 - _w >= _brace and _still == 0.0
      and _u.speed > 0.0, f"{_n1} then {_n2}, armour {_w} {_a1} {_a2}")
if _core_available():
    # The last one ends before a second Mass Taunt: 100 s of ticks add up to a tick more
    # in the core's single precision.
    for _label, _ids, _foes, _hp in (("Mancracks", [667], ("Mancrack",) * 3, 1511.3),
                                     ("Slowers", [667], ("Slower",) * 3, 1511.3),
                                     ("328 and 666 too", [667, 328, 666], ("Mancrack",) * 3, 311.3)):
        def _braced(seed):
            return _cast_fight(seed, [_item_for("Tank")] * 3, list(_foes), _ids, hp=_hp)
        _ok, _err = _both(_braced, seeds=8)
        _cnt = _braced(0)
        _n = _until(_cnt, lambda: any(a.speed == 0.0 and a.team == 0 and a.armor > 100.0
                                      for a in _cnt.agents))
        check(f"the core braces as the oracle does: {_label}", _ok and _err < 0.01 and _n,
              f"damage error {_err:.4f}%")

print("\n== DodgeAura (341): who is no Dodger evades ==")
from sim.mutations import boost_agent_chances as _raise_chances


def _aura_dodge(dodgers, ids=(341,), extra=("broadsword",)):
    t0, t1, b = _mut_fight(list(ids), foes=1, loadout=[(_item_for("Dodger"), 1)] * dodgers
                           + [(i, 1) for i in extra])
    new = b.summon(t0[-1], "CatBotSummon", 1)
    return ([a.evasions for a in t0[:dodgers]], [e[0] for e in t0[-1].evasions],
            [e[0] for e in new.evasions], [e[0] for e in t1[0].evasions])


_got = {n: _aura_dodge(n) for n in range(7)}
_want = {0: [], 1: [], 2: [4.0], 3: [8.0], 4: [12.0], 5: [16.0], 6: [16.0]}
check("2, 3, 4 and 5 Dodgers give the others a chance of 4, 8, 12 and 16% to evade, a summon as well",
      all(_got[n][1] == _got[n][2] == w for n, w in _want.items()), f"{ {n: g[1:3] for n, g in _got.items()} }")
check("the Dodgers get none of it, nor does an enemy",
      not any(any(g[0]) or g[3] for g in _got.values()))
_t0, _t1, _b = _mut_fight([341], foes=1, loadout=[(_item_for("Dodger"), 1)] * 3 + [("broadsword", 1)])
_u, _foe, _own = _t0[-1], _t1[0], (50.0, 100.0, False)
check("it works at any health and does not make the unit jump back", _u.evasions == [(8.0, 100.0, False)])
_shares = []
for _ev in (_u.evasions, [_own, *_u.evasions]):
    _u.evasions, _miss = _ev, 0
    for _ in range(4000):
        _u.hp = _u.max_hp
        _b.hit(1, _u, 1.0, attacker=_foe)
        _miss += _u.hp == _u.max_hp
    _shares.append(_miss / 4000.0)
check("it is a roll of its own beside an evasion the unit has: 8%, and 54% with one of 50%",
      abs(_shares[0] - 0.08) < 0.02 and abs(_shares[1] - 0.54) < 0.03, f"{_shares}")
_t0, _, _ = _mut_fight([341], foes=1, loadout=[(_item_for("Dodger"), 1)] * 3 + [("broadsword", 1)])
_raise_chances(_t0[-1], _bonuses([_MBY[215]], "Warrior"))
check("ChanceIncrease (215) raises it", abs(_t0[-1].evasions[0][0] - 8.0 * 1.15) < 1e-9,
      f"{_t0[-1].evasions}")
if _core_available():
    for _label, _squad in (("a squad", ["Dodger"] * 3 + ["Warrior"] * 2),
                           ("with summons", ["Dodger"] * 2 + ["Cultist"] * 3)):
        _ok, _err = _both(lambda seed: _cast_fight(seed, [_item_for(c) for c in _squad],
                                                   ["Mancrack"] * 3, [341], hp=900.0), seeds=8, first=8)
        check(f"the core evades by it as the oracle does: {_label}", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== LightningChance (333): with Mages, a Dodger's blows call down lightning ==")
from sim.battle import DT_REFLECTED as _DT_COPY

_knife, _ring = _item_for("Dodger"), _item_for("Mage")


def _stormy(mages, ids=(333,), foes=1):
    t0, t1, b = _mut_fight(list(ids), foes=foes,
                           loadout=[(_knife, 1)] * 3 + [(_ring, 1)] * mages + [("broadsword", 1)])
    for a in t1:
        a.evasions, a.spec = [], dataclasses.replace(a.spec, resistance=0.0, health=1e9)
        a.hp = 1e9
    return t0, t1, b


_groups = {r["HumansRequired"]: r["Param1"] for r in _STRICT["ClassSkills"] if r["Name"] == "Mage"}
_got = {n: [a.storm for a in _stormy(n)[0]] for n in range(max(_groups) + 1)}
check("a Dodger has it from the third Mage on, 23% of what the three of a cast do together",
      all(g[:3] == ([(40.0, 3 * _groups[max(k for k in _groups if k <= n)] * 23 / 100.0)] * 3
                    if n >= min(_groups) else [None] * 3) for n, g in _got.items()),
      f"{ {n: g[0] for n, g in _got.items()} }")
check("nobody else has it", all(x is None for g in _got.values() for x in g[3:]))


def _bolts(b, by, foe, dtype, n=4000):
    b.strikes.clear()
    for _ in range(n):
        b.hit(0, foe, 1.0, attacker=by, dtype=dtype)
    return len(b.strikes) / n


_t0, _t1, _b = _stormy(3)
_u, _foe = _t0[0], _t1[0]
_shares = [_bolts(_b, _u, _foe, d) for d in (DT_PHYSICAL, _DT_MAG, DT_PHYSICAL | DT_SECONDARY,
                                             DT_PHYSICAL | _DT_COPY)]
check("40% of its Physical damages call one, and no magic, splash or copy does",
      abs(_shares[0] - 0.4) < 0.03 and _shares[1:] == [0.0] * 3, f"{_shares}")
_foe.evasions = [(100.0, 100.0, False)]
check("an evaded blow calls it as often", abs(_bolts(_b, _u, _foe, DT_PHYSICAL) - 0.4) < 0.03)


def _one_bolt(ids, foes=1):
    """The lost health of each enemy, tick by tick, after one lightning on the first."""
    t0, t1, b = _stormy(3, ids, foes)
    for a in t0 + t1:
        a.apply_status("stun", 100.0)
    t0[0].storm = (100.0, t0[0].storm[1])
    b.hit(0, t1[0], 0.0, attacker=t0[0])
    out = []
    for _ in range(60):
        b.step()
        out.append([round(1e9 - a.hp, 1) for a in t1])
    return out, t1, b


_lost, _, _b = _one_bolt([333])
_at = next(i for i, x in enumerate(_lost, 1) if x[0] > 0)
check("it strikes 0.08 s later, once, as magic",
      abs(_at / _b.a.tick_hz - 0.08) <= 0.021 and _lost[-1][0] == 82.8, f"tick {_at}, {_lost[-1]}")
_lost, _, _ = _one_bolt([333, 355])
check("ModifyDamage (355) adds its 90 to it", _lost[-1][0] == 172.8, f"{_lost[-1]}")
_lost, _seen, _ = _one_bolt([333, 342])
check("with BlindingLightning (342) it blinds", _seen[0].has("blind") and _lost[-1][0] == 82.8)
_lost, _, _ = _one_bolt([333, 235], foes=3)
check("with ChainLightning (235) it goes on to other enemies",
      _lost[-1][0] == 82.8 and sum(x > 0 for x in _lost[-1]) > 1, f"{_lost[-1]}")
if _core_available():
    for _label, _ids in (("alone", [333]), ("chained and blinding", [333, 235, 342])):
        _ok, _err = _both(lambda seed: _cast_fight(seed, [_knife] * 3 + [_ring] * 3,
                                                   ["Mancrack"] * 3, _ids, hp=900.0), seeds=8)
        check(f"the core calls it down as the oracle does: {_label}", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== Tank (273): a Tentacle has the Tanks' skill ==")
# `C_TankMutation` gives every Tentacle of the side a `C_TankSkill`, the class skill
# without a class group: no three that cast together, a range of 70 and a taunt over 90.
_cult = _item_for("Cultist")


def _tentacled(ids=(273,), foes=3, seed=1):
    """A Tentacle of three Cultists', and its enemies far from it. Everybody else is
    stunned."""
    t0, t1, b = _mut_fight(list(ids), item=_cult, n=3, foes=foes, seed=seed)
    ten = b.summon(t0[0], "Tentacle", 1, at=(100.0, 100.0))
    for a in t0 + t1:
        a.apply_status("stun", 1e6)
    for k, a in enumerate(t1):
        a.x, a.y, a.hp = 400.0, 100.0 + 40.0 * k, 1e6
        a.spec = dataclasses.replace(a.spec, health=1e6)
    return ten, t1, b


_row = mutation_params(_MBY[273])
_ten, _t1, _b = _tentacled()
_act = next(a for a in _ten.actions if a.name == "TankSkill")
check("a Tentacle has it, with the row's numbers and the Tank's range",
      (_act.mana_cost, _act.cooldown, _act.range_world) == (_row["manacost"], _row["cooldown"], 70.0),
      f"{_act.mana_cost} mana, {_act.cooldown} s, {_act.range_world}")
check("no other unit and no other summon has, nor the enemy's Tentacle, nor one without 273",
      not any(a.name == "TankSkill" for u in (
          *_b.agents[:-1], _b.summon(_b.agents[0], "SciTower", 1), _b.summon(_t1[0], "Tentacle", 1),
          _tentacled(())[0]) for a in u.actions))

_ten, _t1, _b = _tentacled()
_t1[0].x, _t1[0].y = _ten.x + 180.0, _ten.y
_ok, _x = _until(_b, lambda: _ten.actions[-1].swinging, 300), _ten.x
check("it goes up to an enemy until that one is within 70, bodies included",
      _ok and _x > 100.0 and 66.0 <= _t1[0].x - _x - _ten.spec.body - _t1[0].spec.body <= 70.0
      and not _t1[0].taunts, f"at {_t1[0].x - _x:.1f}")
_ten, _t1, _b = _tentacled()
for _foe, _dx in zip(_t1, (40.0, 85.0, 180.0)):
    _foe.x, _foe.y = _ten.x + _dx, _ten.y
_plain = _ten.armor
_full = _ten.mana
_ok = _until(_b, lambda: _t1[0].taunts, 100)
check("its cast makes every enemy within 90 attack it for 5 s, and none farther away",
      _ok and [[(o is _ten, round(s, 6)) for o, s in u.taunts] for u in _t1]
      == [[(True, 5.0)], [(True, 5.0)], []], f"{[u.taunts and u.taunts[0][1] for u in _t1]}")
check("it has half again its armour and 10 less speed as long, for the row's mana",
      abs(_ten.armor - 1.5 * _plain) < 1e-6 and abs(_ten.spec.speed - _ten.speed - 10.0) < 1e-6
      and abs(_full - _ten.mana - _row["manacost"]) < 1.0,
      f"armour {_plain} to {_ten.armor}, mana {_full} to {_ten.mana}")
for _ in range(255):
    _b.step()
check("all of it ends then, and it waits out its cooldown",
      _ten.armor == _plain and _ten.speed == _ten.spec.speed and not _t1[0].taunts
      and 12.0 < _ten.actions[-1].cooldown_left < 13.0 + 1e-6, f"{_ten.actions[-1].cooldown_left:.2f} s left")
check("273 counts the Cultists of a squad",
      _effect_on(build_player_squad(_STRICT, [(_item_for(c), 1) for c in ("Cultist", "Tank")]),
                 _MBY[273])["fraction"] == 0.5)
if _core_available():
    for _label, _ids, _n0 in (("one Tentacle", [273], 3), ("two, that frighten too", [273, 371], 6)):
        _ok, _err = _both(lambda seed: _cast_fight(seed, [_cult] * _n0, ["Mancrack"] * 5, _ids,
                                                   hp=900.0), seeds=8)
        check(f"the core taunts as the oracle does: {_label}", _ok and _err < 0.01,
              f"damage error {_err:.4f}%")

print("\n== the live data ==")
# The server's copy the game plays (`tools/decrypt_client_data.py`); only
# checked where it has been extracted.
if _LIVE_META.exists():
    _lv = load_ruleset(source="live")
    _uf = [mutation_params(m) for m in _lv["SimpleMutations"] if m["ID"] == 269]
    check("the live ruleset loads, with every table the install's has",
          sorted(_lv) == sorted(_STRICT), f"{sorted(set(_STRICT) ^ set(_lv))}")
    check("live UnderFeed (269) cuts food by 30%, as the recorded run showed",
          _uf and _uf[0].get("value") == 30, f"{_uf}")
    _reaches = {}
    for _name, _tab in (("install", _STRICT), ("live", _lv)):
        _row = next(m for m in _tab["SimpleMutations"] if m["ID"] == 233)
        _reaches[_name] = mutation_params(_row)["range"]
    check("RemoteHeal (233) reaches 80 in the install and 100 in the live data",
          _reaches == {"install": 80, "live": 100}, f"{_reaches}")
    _lst = RunState.new(_lv, seed=3)
    check("a run starts on the live data", _lst.rooms is not None and _lst.squad)
else:
    print("  (no live data extracted; skipped)")

print("\n== throughput ==")
t0 = time.perf_counter()
n = 20
runs = [fight([("broadsword", 1)] * 6, "Mancrack", 6, s) for s in range(n)]
el = time.perf_counter() - t0
ticks = sum(r.ticks for r in runs)
print(f"      {n} battles, {ticks} ticks in {el:.2f}s -> {ticks/el:,.0f} ticks/s, "
      f"{el/n*1000:.0f} ms per battle")

print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
