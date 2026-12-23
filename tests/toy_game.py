"""A small made-up game, so that whole runs and the trainer can be tested without
the real one.

The balance tables are extracted from a local copy of the game and never
committed, so CI has none. This writes a ruleset of three short levels into a
folder, in the shape the extraction gives, and points the simulator at it. The
loader, the level generator, the shops, the dialogs, the mutations, the grid and
both battle engines then run as they do on the real tables. Names that the code
looks up (classes, class skills, mutation controllers) are the game's. Every
number, every item and the text are invented, and so are the behaviour trees,
which are the shortest that let a unit walk, attack and cast.
"""
from __future__ import annotations

import contextlib
import json
import pathlib

import pytest

SKILLS = {"Warrior": "CriticalStrike", "Tank": "Tank", "Shooter": "ASAura",
          "Medic": "Heal", "Mage": "Mage"}
ENEMIES = ("Grunt", "Archer", "Brute", "Boss")


# ------------------------------------------------------------------- tables

def _unit(cls, level, health, damage, speed, power, *, rng=0, armor=0, resist=0,
          mana=100, attack_speed=1.0):
    return {"Class": cls, "Level": level, "Health": health, "Damage": damage,
            "Speed": speed, "Power": power, "Range": rng, "Armor": armor,
            "Resistance": resist, "Mana": mana, "AttackSpeed": attack_speed,
            "ExpReward": 6 + 3 * level}


def _units():
    rows = [_unit("Novice", k, 90 + 30 * k, 11 + 5 * k, 60, 10 * k * k, resist=5)
            for k in range(1, 6)]
    for k in range(1, 4):
        grow = 1 + 0.6 * (k - 1)
        rows += [_unit("Grunt", k, 85 * grow, 11 * grow, 55, 14 * k),
                 _unit("Archer", k, 55 * grow, 9 * grow, 50, 16 * k, rng=6),
                 _unit("Brute", k, 230 * grow, 23 * grow, 40, 45 * k, armor=3 * k,
                       attack_speed=0.6),
                 _unit("Boss", k, 700 * grow, 38 * grow, 45, 150 * k, armor=4 * k,
                       attack_speed=0.7)]
    return rows


def _item(name, cls, cost, quality, **stats):
    base = dict.fromkeys(("Armor", "AttackSpeed", "Damage", "Health", "Mana",
                          "Range", "Resistance"), 0)
    base.update({f"{k}PerLevel": 0 for k in list(base)})
    return {"Name": name, "Class": cls, "Cost": cost, "Quality": quality,
            "Speed": 0, "Power": 15 * quality, "ExpReward": 0, **base, **stats}


def _items():
    return [
        _item("toy-sword", "Warrior", 3, 1, Damage=14, DamagePerLevel=12),
        _item("toy-axe", "Warrior", 7, 2, Damage=31, DamagePerLevel=12, AttackSpeed=-15),
        _item("toy-shield", "Tank", 4, 1, Health=110, HealthPerLevel=15, Armor=3),
        _item("toy-door", "Tank", 8, 2, Health=240, HealthPerLevel=15, Armor=6, Speed=-5),
        _item("toy-bow", "Shooter", 4, 1, Damage=9, DamagePerLevel=12, Range=7),
        _item("toy-cannon", "Shooter", 9, 3, Damage=33, DamagePerLevel=12, Range=8),
        _item("toy-kit", "Medic", 5, 1, Damage=3, Range=5, Mana=20),
        _item("toy-wand", "Mage", 6, 2, Damage=12, DamagePerLevel=10, Range=6, Mana=20),
    ]


def _skill_rows():
    names = {
        "CriticalStrike": ("chance", "value"),
        "Tank": ("mana", "cooldown", "duration", "armor bonus (%)", "speed nerf (abs.)"),
        "ASAura": ("value", "stat", "isAura", "duration", "percentage"),
        "Heal": ("heal", "mana", "cooldown"),
        "Mage": ("damage", "mana", "cooldown"),
    }
    values = {
        "CriticalStrike": ((1, (15, 180)), (3, (25, 220))),
        "Tank": ((1, (40, 7, 3, 40, -10)), (3, (40, 6, 4, 70, -10))),
        "ASAura": ((1, (12, "AttackSpeed", True, 0, True)),
                   (3, (25, "AttackSpeed", True, 0, True))),
        "Heal": ((1, (35, 30, 3)), (2, (60, 30, 3))),
        "Mage": ((1, (45, 40, 5)), (2, (80, 40, 5))),
    }
    rows = []
    for name, levels in values.items():
        for level, (humans, params) in enumerate(levels, 1):
            row = {"Name": name, "Level": level, "HumansRequired": humans}
            for i, (key, value) in enumerate(zip(names[name], params, strict=True), 1):
                row[f"comment{i}"], row[f"Param{i}"] = key, value
            rows.append(row)
    return rows


def _params(**params):
    out = {}
    for i, (name, value) in enumerate(params.items(), 1):
        out[f"Param{i}Name"], out[f"Param{i}Value"] = name, value
    return out


def _mutations():
    def bonus(ident, cls, stat, value, percentage):
        return {"ID": ident, "Name": "StatBonus", "Class": cls,
                **_params(stat=stat, value=value, percentage=percentage)}
    return [bonus(1, "All", "Health", 15, True), bonus(2, "All", "Armor", 3, False),
            bonus(3, "Warrior", "Damage", 25, True), bonus(4, "Shooter", "AttackSpeed", 20, True),
            bonus(5, "Tank", "Health", 90, False), bonus(6, "Medic,Mage", "Damage", 9, False),
            {"ID": 7, "Name": "CriticalStrike", "Class": "All", **_params(chance=10, value=200)}]


GRID = {
    "Width": 3, "Height": 2, "Progress": [0, 2, 3],
    "Mutations": {
        "[0, 0]": {"Name": "StatBonus", "Stat": "Health", "percentage": True,
                   "Costs": [6, 12], "Bonuses": [8, 16], "Right": True},
        "[0, 1]": {"Name": "StatBonus", "Stat": "Damage", "percentage": True,
                   "Costs": [7, 14], "Bonuses": [6, 12]},
        "[1, 0]": {"Name": "RoomCount", "Costs": [15], "roomses": [1],
                   "rerollShrineses": [1], "Right": True},
        "[1, 1]": {"Name": "ItemDiscount", "Costs": [9], "Percents": [40]},
        "[2, 0]": {"Name": "HealAfterFight", "Costs": [18, 25], "percents": [10, 20]},
        "[2, 1]": {"Name": "Deposit", "Costs": [20], "percent": 10, "thresholds": [30]},
    },
    "SimpleMutations": [{"Name": "GetItemBack", "percent": 50},
                        {"Name": "AdditionalRerolls", "value": 1}],
}


def _levels():
    rows = []
    for k in range(1, 4):
        rows.append({
            "ID": k, "Biom": "Toy", "MinRooms": 7, "MaxRooms": 8,
            "MinStyleID": k, "MaxStyleID": k,
            "PowerPerRoom": 45 * k, "GoldPerRoom": 7 + 2 * k, "TotalFood": 14 + 4 * k,
            "ItemShops": 1, "FoodShops": 1, "Shrines": 1, "RerollShrines": 1, "StatShops": 0,
            "DefaultMult": 1, "ItemsMult": 1, "FoodMult": 1, "TreasureMult": 1, "BossMult": 2.5,
            "SecretRoom": None, "Quest": None})
    return rows


def _packs():
    """(EnemyPacks, LayoutsByPack, PacksByStyle): a melee pack, a mixed one and a
    boss for each level, whose style has the level's number."""
    rows, layouts, styles = [], [], []

    def pack(ident, style, layout, room, *units):
        for cls, level, lo, hi, zone in units:
            rows.append({"ID": ident, "Class": cls, "Level": level, "Min": lo, "Max": hi,
                         "Zone": zone, "RoomType": room, "Item": None})
        layouts.append({"Pack": ident, "Layout": layout})
        styles.append({"Pack": ident, "Style": style})

    for k in range(1, 4):
        pack(10 * k, k, 1, "Default", ("Grunt", k, 1, 9, "e1"))
        pack(10 * k + 1, k, 2, "Default", ("Brute", k, 1, 3, "e1"), ("Archer", k, 1, 5, "e2"))
        pack(10 * k + 2, k, 2, "Boss", ("Boss", k, 1, 1, "e1"), ("Archer", k, 1, 3, "e2"))
    return rows, layouts, styles


# Two rooms: the player's zone on the left, one or two enemy zones on the right.
LAYOUTS = """\
id,1,type,0,a6
,,,,,,,,,,,,
,p:1,p,p,p:2,s,,,,e1,e1,e1,
,p,p,p,p,,,,,e1,e1,e1,
,p,p,p,p,,,,,e1,e1,e1,
,p:3,p,p,p:4,,,,,,,,
-
id,2,type,0,b6
,p:1,p,p,p:2,s,,,e1,e1,,e2,e2
,p,p,p,p,,,,e1,e1,,e2,e2
,p,p,p,p,,,,e1,e1,,e2,e2
,p:3,p,p,p:4,,,,,,,,
-
"""

DIALOGS = [
    {"title": "Dialog.ToyDoor.Title", "body": {"text": "A locked door.", "choices": [
        {"button": "Pay", "outcomes": [{"text": "It opens.", "events": [
            {"className": "MinusGold", "parameters": {"amount": 2}},
            {"className": "PlusFood", "parameters": {"amount": 6}}]}]},
        {"button": "Push", "outcomes": [
            {"weight": 2, "text": "It gives way.", "events": [
                {"className": "PlusGold", "parameters": {"amount": 3}}]},
            {"weight": 1, "text": "It does not.", "events": [
                {"className": "RemoveHealth", "parameters": {"percent": 15}}]}]},
        {"button": "Leave"}]}},
    {"title": "Dialog.ToyStranger.Title", "body": {"text": "A stranger.", "choices": [
        {"button": "Welcome", "outcomes": [{"text": "One more.", "events": [
            {"className": "HasSlot"},
            {"className": "GiveUnit", "parameters": {"classes": ["Novice"], "levels": [1]}},
            {"className": "MinusFood", "parameters": {"amount": 3}}]}]},
        {"button": "Train", "outcomes": [{"text": "A lesson.", "events": [
            {"className": "GiveExperience", "parameters": {"amount": 8, "perUnit": True}}]}]}]}},
    {"title": "Dialog.ToyChest.Title", "body": {"text": "A chest.", "choices": [
        {"button": "Item", "outcomes": [{"text": "A sword.", "events": [
            {"className": "GiveItem", "parameters": {"item": "toy-sword"}}]}]},
        {"button": "Mutation", "outcomes": [{"text": "A glow.", "events": [
            {"className": "GiveMutation", "parameters": {"id": 2}}]}]}]}},
]


def _tables() -> dict:
    packs, layouts, styles = _packs()
    classes = {"Novice": {"Prefab": "Novice", "Avatar": "novice", "Skill": None,
                          "DefaultAttack": "", "Size": 1, "Attrs": "Pushable|Throwable"}}
    for cls, skill in SKILLS.items():
        classes[cls] = {**classes["Novice"], "Skill": skill,
                        "DefaultAttack": "Ranged" if cls in ("Shooter", "Medic", "Mage") else ""}
    for cls in ENEMIES:
        classes[cls] = {**classes["Novice"], "Size": 2 if cls == "Boss" else 1,
                        "DefaultAttack": "Ranged" if cls == "Archer" else ""}
    return {
        "Units": _units(), "Items": _items(), "ClassSkills": _skill_rows(), "Skills": [],
        "ItemShopData": [
            {"Level": 1, "Price": 8, "Quantity": 3, "RollCost": 1,
             "Q1Prob": 80, "Q2Prob": 20, "Q3Prob": None},
            {"Level": 2, "Price": 14, "Quantity": 4, "RollCost": 1,
             "Q1Prob": 40, "Q2Prob": 45, "Q3Prob": 15}],
        "SimpleMutations": _mutations(), "Mutations": GRID,
        "MutationsByLevel": [{"Level": level, "Mutation": m["ID"]}
                             for level in range(1, 4) for m in _mutations()],
        "Meta": {"Classes": classes, "Items": {}},
        "Squads": [
            {"name": "ToyOne", "units": [{"item": "toy-sword", "cells": ["1:1"]},
                                         {"item": "toy-bow", "cells": ["2:0"]},
                                         {"item": None, "cells": ["2:2"]},
                                         {"item": "toy-shield", "cells": ["1:2"]}]},
            {"name": "ToyTwo", "unlockCondition": "Mage",
             "units": [{"item": "toy-kit", "cells": ["0:0"]},
                       {"item": "toy-wand", "cells": ["0:1"]},
                       {"item": "toy-shield", "cells": ["3:1"]},
                       {"item": None, "cells": ["3:2"]}]}],
        "Consumables": [
            {"ID": 1, "Name": "Heal", "Direct": False, "Cost": 4, "Count": 1,
             **_params(percent=40)},
            {"ID": 2, "Name": "AntiHunger", "Direct": False, "Cost": 3, "Count": 1,
             **_params(roomCount=4)}],
        "ConsumablesByLevel": [{"Level": level, "Consumable": c}
                               for level in range(1, 4) for c in (1, 2)],
        "Rooms": {"Shops": {
            "Items": {"RollCost": 1, "HumanCost": 3},
            "Consumables": {"SellCost": 1},
            "Food": {"Packs": [[5, 2], [12, 4], [30, 9]]}}},
        "Levels": _levels(),
        "Game": {"Gold": 9,
                 "Food": {"amount": 16, "moves": [3, 4], "damagePenalties": [0, 15, 40],
                          "armorPenalties": [0, 15, 40], "foodPerSacrifice": 5},
                 "ExperienceForLevels": [20, 45, 90, 160],
                 "Dialogs": ["ToyDoor", "ToyStranger", "ToyChest"],
                 "Team": {"Humans": 4}},
        "EnemyPacks": packs, "LayoutsByPack": layouts, "PacksByStyle": styles,
        "Quests": {},
    }


# ---------------------------------------------------------- behaviour trees

def _graph(root) -> dict:
    """A tree of (kind, fields, *children) as the NodeCanvas JSON of the game's."""
    nodes, links = [], []

    def add(node) -> str:
        kind, fields, *children = node
        ident = str(len(nodes))
        nodes.append({"$id": ident, "$type": f"NodeCanvas.BehaviourTrees.{kind}", **fields})
        for child in children:
            slot = len(links)
            links.append(None)
            links[slot] = {"_sourceNode": {"$ref": ident}, "_targetNode": {"$ref": add(child)}}
        return ident

    add(root)
    return {"nodes": nodes, "connections": links}


def _do(name):
    return ("ActionNode", {"_action": {"$type": name}})


def _is(name):
    return ("ConditionNode", {"_condition": {"$type": name}})


def _own(name):
    return f"BT.DefaultAttack.{name}"


DYNAMIC = {"dynamic": True}


def _trees() -> dict:
    execute = ("Guard", {"token": {"_value": "AttackGuard"}},
               ("SwitchSequence", {}, _do(_own("StartExecution")),
                ("Sequencer", {},
                 ("Interruptor", {"_condition": {"_invert": True,
                                                 "$type": _own("IsStillApplicable")}},
                  _do("WaitForAnimation")),
                 _do(_own("AfterAttackAnimation"))),
                ("Sequencer", {}, _do("WaitForAnimation"), _do(_own("AfterRecoveryAnimation")))))
    walk = ("Selector", DYNAMIC, _is(_own("ReadyToAct")), _do(_own("FollowPath")))
    attack = ("Sequencer", {},
              ("Sequencer", DYNAMIC, walk,
               ("Selector", {}, _do(_own("StopIfRunning")),
                _do(_own("IsNotOnCooldownContinuous")))),
              execute)
    cast = ("Sequencer", {},
            ("Sequencer", DYNAMIC, _is(_own("IsEnoughMana")), _is(_own("IsNotOnCooldown")),
             _is(_own("ReadyToAct"))),
            execute)
    base = ("Selector", DYNAMIC,
            ("Sequencer", {}, _is("ShouldDie"), _do("Die"), _do("WaitForAnimation"),
             _do("BecomeCorpse")),
            ("ConditionalEvaluator", {"_condition": {"$type": "IsStunned"}}, _do("Stunned")),
            ("ConditionalEvaluator",
             {"_condition": {"$type": "NodeCanvas.Framework.ConditionList", "conditions": [
                 {"$type": "IsFight"}, {"_invert": True, "$type": "Team2IsDying"}]}},
             ("BinarySelector", {"_condition": {"$type": "CanFight"}}, ("Selector", DYNAMIC))))
    return {"NC-BaseUnit": _graph(base), "NC-DefaultAttack": _graph(attack),
            **{name: _graph(cast) for name in
               ("NC-Skill", "NC-TankCSkill", "NC-HealCSkill", "NC-MageCSkill")}}


# ------------------------------------------------------------- installing it

def write(root: pathlib.Path) -> None:
    """The ruleset as files under `root`."""
    main, trees = root / "EncryptedMainGroup", root / "bt"
    main.mkdir(parents=True)
    trees.mkdir()
    tables = _tables()
    for name, rows in tables.items():
        (main / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    for name in ("RoomLayouts", "SpecialRoomLayouts"):
        (main / f"{name}.csv").write_text(LAYOUTS if name == "RoomLayouts" else "",
                                          encoding="utf-8")
    (main / "dialogs.json").write_text(json.dumps(DIALOGS), encoding="utf-8")
    (root / "metadata.txt").write_text(json.dumps({"Modes": {
        "Common": {"Files": {name: f"{name}.json" for name in tables},
                   "CSV": {name: f"{name}.csv"
                           for name in ("RoomLayouts", "SpecialRoomLayouts")}},
        "Default": {"Files": {}, "Chips": {"default": {"Files": {}}}}}}), encoding="utf-8")
    for name, graph in _trees().items():
        (trees / f"{name}.json").write_text(json.dumps(graph), encoding="utf-8")


@contextlib.contextmanager
def installed(root: pathlib.Path):
    """Point the simulator at the toy game in `root` for the length of a `with`.

    What was read from the real files before stays aside meanwhile and comes back
    after, and nothing read from the toy's is kept.
    """
    from sim import attacks, battle, data, dialogs, quests

    if not (root / "metadata.txt").exists():
        write(root)
    main = root / "EncryptedMainGroup"
    readers = (attacks._extracted, attacks.flight_clips, attacks.spawn_time, attacks.attack_of)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "METADATA", root / "metadata.txt")
        patch.setattr(data, "MAIN", main)
        real_read = data._read
        patch.setattr(data, "_read", lambda path, at=main, fallback=None:
                      real_read(path, at, fallback))
        # No attacks.json and no metadata: every unit has the assumed clips.
        patch.setattr(attacks, "ATTACKS", root / "none")
        patch.setattr(attacks, "METADATA", root / "none")
        patch.setattr(battle, "BT_DIR", root / "bt")
        patch.setattr(battle, "_GRAPH_CACHE", {})
        patch.setattr(dialogs, "DIALOGS", main / "dialogs.json")
        patch.setattr(dialogs, "_TABLE", None)
        patch.setattr(quests, "TREES", root / "none")
        patch.setattr(quests, "_TREES", None)
        for reader in readers:
            reader.cache_clear()
        try:
            yield root
        finally:
            for reader in readers:
                reader.cache_clear()
