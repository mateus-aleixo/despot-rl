"""The game's own tables, as extracted into data/: are they still the ones every
number in this project was measured on, and are they what the code takes them for?

The first part compares a hash of every row with `tests/fingerprints.json`. When
the game was updated, or the extraction changed on purpose, check the rows it
names and run `python tools/fingerprint_data.py --write`. The second part states
in plain numbers what comments in `sim/` say about the tables.
"""
import collections

import fingerprint_data
import pytest

from sim.battle import BT_DIR
from sim.data import (giveable_items, items_by_name, load_ruleset, parse_room_layouts,
                      units_by_class)
from sim.mutations import kind_applies
from sim.run import starting_squad
from sim.spec import build_unit

SOURCES = ["install", "live"]


def params(row):
    """The parameters a row names, without the defaults the model adds."""
    return {row[f"Param{i}Name"]: row[f"Param{i}Value"]
            for i in range(1, 11) if row.get(f"Param{i}Name")}


# -- the hashes themselves, which need no data ------------------------------

def test_a_hash_ignores_the_order_of_columns_and_how_a_whole_number_is_written():
    digest = fingerprint_data.digest
    assert digest({"Health": 70, "Damage": 20}) == digest({"Damage": 20.0, "Health": 70.0})


@pytest.mark.parametrize("other", [{"Health": 71}, {"Health": "70"}, {"Health": None}, {}])
def test_a_hash_changes_with_the_value(other):
    assert fingerprint_data.digest({"Health": 70}) != fingerprint_data.digest(other)


def test_a_changed_a_missing_and_a_new_row_are_named():
    def table(*rows):
        return {"Units": fingerprint_data.of_rows(
            [{"Class": c, "Level": n, "Health": h} for c, n, h in rows], ("Class", "Level"))}

    was = table(("Mage", 1, 70), ("Tank", 1, 90))
    assert fingerprint_data.differences(was, was) == []
    assert fingerprint_data.differences(was, table(("Mage", 1, 75), ("Tank", 1, 90))) == [
        "Units: Mage 1 changed"]
    assert fingerprint_data.differences(was, table(("Mage", 1, 70), ("Rat", 1, 90))) == [
        "Units: (order of the rows) changed", "Units: Tank 1 gone", "Units: Rat 1 new"]


def test_rows_that_swap_places_are_noticed():
    rows = [{"Name": "gun"}, {"Name": "bed"}]
    a, b = (fingerprint_data.of_rows(r, ("Name",)) for r in (rows, rows[::-1]))
    assert [k for k in a if a[k] != b[k]] == [fingerprint_data.ORDER]


# -- the data on disk -------------------------------------------------------

@pytest.fixture(params=SOURCES)
def source(request):
    if request.param == "live" and not fingerprint_data.has_live():
        pytest.skip("needs the live tables, see tools/decrypt_client_data.py")
    return request.param


@pytest.fixture
def tables(source):
    return load_ruleset(source=source)


@pytest.mark.needs_data
def test_no_row_has_changed(source):
    have = (fingerprint_data.install() if source == "install"
            else fingerprint_data.of_ruleset(source))
    lines = fingerprint_data.differences(fingerprint_data.saved(source), have)
    assert not lines, "\n".join(lines[:40] + [f"{len(lines)} rows in all"])


@pytest.mark.needs_data
def test_a_human_with_a_broadsword_at_level_1(tables):
    # 70 + 160 health, 1 + 5 armour, 80 + 20 speed (the game's own prefab says
    # 100), a swing every 2 s, and 60 damage on top of the bare human's.
    novice = units_by_class(tables)["Novice"][1]
    u = build_unit(units_by_class(tables), "Novice", 1, items_by_name(tables)["broadsword"])
    assert (u.health, u.armor, u.speed, u.attack_period) == (230.0, 6.0, 100.0, 2.0)
    assert u.damage == novice["Damage"] + 60.0


@pytest.mark.needs_data
@pytest.mark.parametrize("source, damage", [("install", [20, 30, 40, 50, 60]),
                                            ("live", [40, 60, 80, 100, 120])], indirect=["source"])
def test_the_live_tables_double_a_novices_damage(source, damage):
    novice = units_by_class(load_ruleset(source=source))["Novice"]
    assert [novice[n]["Damage"] for n in (1, 2, 3, 4, 5)] == damage


@pytest.mark.needs_data
def test_no_item_has_resistance(tables):
    assert not [r["Name"] for r in tables["Items"]
                if r.get("Resistance") or r.get("ResistancePerLevel")]


@pytest.mark.needs_data
def test_six_items_are_never_handed_out_and_are_worth_nothing(tables):
    rows = items_by_name(tables)
    props = set(rows) - set(giveable_items(tables))
    assert props == {"plant-leaf", "leaflet", "cube-part", "comic-book", "rat-flute", "mik-helmet"}
    assert all(not rows[n].get(c) for n in props for c in ("Damage", "Health", "Power"))


@pytest.mark.needs_data
def test_a_run_opens_with_a_sword_a_crossbow_a_shield_and_a_bare_human(tables):
    squad, cells = starting_squad(tables)
    assert [h.item for h in squad] == ["stone-sword", "crossbow", None, "shield"]
    assert len(cells) == 4
    assert tables["Game"]["Gold"] == 10 and tables["Game"]["Food"]["amount"] == 40


@pytest.mark.needs_data
def test_what_the_item_shop_and_the_levels_of_a_human_cost(tables):
    assert [(r["Price"], r["Quantity"]) for r in tables["ItemShopData"]] == [
        (0, 3), (3, 4), (6, 5), (12, 6), (12, 7)]
    assert tables["Game"]["ExperienceForLevels"] == [50, 120, 400, 1000]


@pytest.mark.needs_data
def test_food_is_never_free_and_consumables_always_are(tables):
    assert [cost for _, cost in tables["Rooms"]["Shops"]["Food"]["Packs"]] == [2, 3, 9, 27, 55]
    assert {row["Cost"] for row in tables["Consumables"]} == {0}


@pytest.mark.needs_data
def test_every_pack_a_level_can_draw_has_one_layout(tables):
    layouts = {lay.id for lay in parse_room_layouts(tables["RoomLayouts"])}
    given = collections.defaultdict(list)
    for row in tables["LayoutsByPack"]:
        given[row["Pack"]].append(row["Layout"])
    drawn = {row["Pack"] for row in tables["PacksByStyle"]
             if any(lv["MinStyleID"] <= row["Style"] <= lv["MaxStyleID"]
                    for lv in tables["Levels"])}
    assert len(drawn) > 100
    assert all(len(given[p]) == 1 and given[p][0] in layouts for p in drawn)


@pytest.mark.needs_data
def test_every_quest_pack_has_a_fixed_size(tables):
    packs = [p for quest in tables["Quests"].values()
             for room in (quest.get("RoomParams") or {}).values() for p in room.get("Packs") or []]
    assert packs and all(p["Min"] == p["Max"] for p in packs)


@pytest.mark.needs_data
def test_each_level_has_one_altar_or_shrine(tables):
    # `mutation_pool_by_id_all_unlocked`: two of them would share one pool.
    assert [row["ID"] for row in tables["Levels"]] == list(range(1, 13))
    assert {row["Shrines"] + row["RerollShrines"] for row in tables["Levels"]} == {1}


@pytest.mark.needs_data
def test_the_secret_rooms_shop_has_no_pool(tables):
    # `quests_partly_ported`, 6.
    assert not [m["ID"] for m in tables["SimpleMutations"] if m.get("Pool")]
    assert "Treasures" not in tables["Rooms"] and "Treasures" not in tables["Game"]


@pytest.mark.needs_data
def test_no_dialog_weighs_more_than_another(tables):
    # `dialogs_single_choice_auto`, 5.
    assert len(tables["Dialogs"]) == 96
    assert not [d["title"] for d in tables["Dialogs"] if "weight" in d or "weight" in d["body"]]


@pytest.mark.needs_data
@pytest.mark.parametrize("table, read", [("SimpleMutations", 8), ("Skills", 10),
                                         ("Consumables", 5), ("ClassSkills", 6)])
def test_no_row_has_more_parameters_than_the_code_reads(tables, table, read):
    used = {int("".join(filter(str.isdigit, column))) for row in tables[table]
            for column, value in row.items() if column.startswith("Param") and value is not None}
    assert used and max(used) <= read


@pytest.mark.needs_data
def test_no_flat_bonus_on_attack_speed_or_resistance(tables):
    # `apply_stat_bonus`: the game does nothing with one.
    rows = [params(m) for m in tables["SimpleMutations"]]
    assert not [p for p in rows if p.get("stat") in ("AttackSpeed", "Resistance")
                and str(p.get("percentage")).lower() == "false"]


@pytest.mark.needs_data
def test_the_stat_bonuses_for_some_kinds_of_unit(tables):
    # `kind_applies` knows no other kind for a bonus.
    kinds = {m["ID"]: params(m).get("kind") for m in tables["SimpleMutations"]
             if m["Name"] == "StatBonus"}
    assert {i: k for i, k in kinds.items() if k} == {
        161: "TeamMember", 190: "TeamMember", 283: "TeamMember", 294: "Melee", 298: "TeamMember"}
    shooter = build_unit(units_by_class(tables), "Novice", 1, items_by_name(tables)["crossbow"])
    rows = {m["ID"]: m for m in tables["SimpleMutations"]}
    assert [kind_applies(rows[i], shooter) for i in (161, 190, 283, 294, 298)] == [
        True, True, True, False, True]


@pytest.mark.needs_data
def test_vampirism_feeds_on_physical_damage_alone(tables):
    rows = {m["ID"]: params(m) for m in tables["SimpleMutations"] if m["Name"] == "Vampirism"}
    skills = [params(s) for s in tables["Skills"] if s["CSClass"] == "Vampirism"]
    assert rows and skills
    every = [*rows.values(), *skills]
    assert {p.get("damageType", "Physical") for p in every} == {"Physical"}
    assert all("value" in p and "percent" not in p for p in every)
    assert [i for i, p in rows.items() if str(p.get("percentage")).lower() == "false"] == [263]


@pytest.mark.needs_data
def test_no_parallel_node_names_a_policy():
    trees = [p.read_text(encoding="utf-8") for p in sorted(BT_DIR.glob("*.json"))]
    assert len(trees) == 27 and any("Parallel" in t for t in trees)
    assert not any("_policy" in t for t in trees)
