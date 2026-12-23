"""What each entry of sim/assumptions.py says about the simulation.

Every assumption has at least one test here, which shows what the sim does because
of it. The test also names the value it was written for (`assumes`), so changing
an assumption fails the tests that rested on the old one. When that happens,
correct the code, then the test, then the value it names.

Most of them build a small fight by hand and need no game data. The ones about a
run do, and so do two that need a real behaviour tree.
"""
import dataclasses
import functools
import itertools
import math
import random
from collections import Counter
from types import SimpleNamespace

import pytest

from sim import battle as battle_module
from sim import dialogs
from sim.actions import Action
from sim.assumptions import DEFAULT, ROOM_SIZE
from sim.attacks import spawn_time
from sim.battle import (DT_PHYSICAL, LEECH_KEY, TOSS_ROOM, Agent, Battle, Circle,
                        Revival, Toss)
from sim.bt_leaves import BTContext
from sim.mapgen import DIRS, NEVER, NO, YES, Generator, choose_portals
from sim.mutations import (apply_to_agents, apply_to_specs, boost_agent_chances, chance_bonuses,
                           offer_classes, offered_at_level)
from sim.quests import PitQuest, draw_quest, make_quest
from sim.run import Consumable, Human, RunState, consumable_family
from sim.spec import UnitSpec, build_player_squad
from sim.unit_skills import Swoop, knockback_entry, make_toss, swoop_land, swoop_pick

# Every field a test below is about, with the value it was written for.
COVERED: dict = {}


def assumes(**values):
    """The test rests on these assumptions and holds only for these values."""
    COVERED.update(values)

    def wrap(test):
        @functools.wraps(test)
        def run(*args, **kwargs):
            for name, value in values.items():
                assert getattr(DEFAULT, name) == value, f"this test was written for {name}={value}"
            return test(*args, **kwargs)
        return run
    return wrap


# ---------------------------------------------------------------- a fight by hand

class Idle:
    """A behaviour tree that does nothing, so units act only where a test says so."""

    def __init__(self):
        self.resets = 0

    def tick(self, ctx):
        pass

    def reset(self):
        self.resets += 1


def unit(**stats):
    base = dict(name="x", cls="x", level=1, health=100.0, damage=20.0, attack_speed=1.0,
                range_world=0.0, armor=0.0, resistance=0.0, speed=80.0, mana=50.0, power=0.0)
    return UnitSpec(**{**base, **stats})


def fighter(team, x, y=100.0, hp=None, **stats):
    spec = unit(**stats)
    return Agent(spec=spec, team=team, x=x, y=y, hp=spec.health if hp is None else hp, tree=Idle())


def fight(*agents, **kwargs):
    return Battle(None, list(agents), build_trees=False, **kwargs)


def row(name, cls="All", **params):
    """A mutation row the way Mutations.json writes one."""
    out = {"ID": 1, "Name": name, "Class": cls}
    for i, (key, value) in enumerate(params.items(), 1):
        out[f"Param{i}Name"], out[f"Param{i}Value"] = key, value
    return out


# ---------------------------------------------------------------- time and attacks

@assumes(tick_hz=50.0)
def test_a_second_is_fifty_steps():
    b = fight(fighter(0, 100.0), fighter(1, 300.0))
    b.agents[0].apply_status("stun", 1.0)
    steps = 0
    while b.agents[0].has("stun"):
        b.step()
        steps += 1
    assert steps == 50


@assumes(attack_speed_is_rate=True)
def test_attack_speed_counts_swings_per_second():
    assert unit(attack_speed=0.5).attack_period == 2.0
    assert unit(attack_speed=2.0).attack_period == 0.5


@assumes(targeting="nearest")
def test_a_unit_goes_for_the_nearest_enemy_and_keeps_to_it_until_it_dies():
    a = fighter(0, 100.0, range_world=300.0)
    weak, close = fighter(1, 260.0, hp=1.0), fighter(1, 200.0)
    b = fight(a, weak, close)
    attack = a.actions[0]
    assert b.acquire(a, attack) and a.target is close
    weak.x = 120.0
    assert b.acquire(a, attack) and a.target is close
    close.hp = 0.0
    assert b.acquire(a, attack) and a.target is weak


@assumes(attack_anim_s=0.417, recovery_anim_s=0.750)
def test_a_swing_without_known_clips_takes_these_times():
    a = fighter(0, 100.0, attack_speed=0.5)
    b = fight(a)
    attack = a.actions[0]
    assert attack.clips == ()
    assert (b.animation(a, attack, False), b.animation(a, attack, True)) == (0.417, 0.750)


@assumes(spawn_anim_s=0.5)
def test_a_summon_without_a_known_clip_appears_in_half_a_second():
    assert spawn_time("a class with no prefab") == 0.5


@assumes(cooldown_starts_at_swing=True)
def test_the_cooldown_starts_with_the_swing():
    a = fighter(0, 100.0, attack_speed=0.5)
    b = fight(a, fighter(1, 110.0))
    ctx = BTContext(a, b)
    ctx.action = attack = a.actions[0]
    ctx.run_action({"$type": "BT.DefaultAttack.StartExecution"}, None)
    assert attack.swinging and attack.cooldown_left == 2.0


@pytest.mark.needs_data
@assumes(cooldown_starts_at_swing=True)
def test_swings_start_one_attack_period_apart(tables):
    spec, = build_player_squad(tables, [("broadsword", 1)])
    a = Agent(spec=spec, team=0, x=100.0, y=100.0, hp=spec.health)
    dummy = fighter(1, 116.0, health=1e6)
    b = Battle(None, [a, dummy])
    dummy.tree = Idle()
    swings = []
    while len(swings) < 5:
        b.step()
        if b.casts.get("attack", 0) > len(swings):
            swings.append(b.tick_count)
    assert dummy.hp < 1e6
    # Counted from the hit, the animation before it would come on top.
    assert {j - i for i, j in itertools.pairwise(swings)} == {round(spec.attack_period * 50)}


@assumes(projectile_speed=300.0)
def test_a_projectile_nobody_described_covers_300_a_second():
    a, foe = fighter(0, 100.0, range_world=200.0, melee=False), fighter(1, 159.0)
    b = fight(a, foe)
    a.target = foe
    b.land_attack(a, a.actions[0])
    steps = 0
    while foe.hp == 100.0:
        b.step()
        steps += 1
    assert steps == 10          # 6 a step, over 59


@assumes(mana_per_damage_dealt=0.5, mana_per_damage_taken=0.5)
def test_damage_gives_half_its_worth_in_mana_to_both_sides():
    a, foe = fighter(0, 100.0), fighter(1, 110.0, armor=2.0)
    fight(a, foe).hit(0, foe, 20.0, attacker=a)
    assert foe.hp == 82.0
    assert a.mana == foe.mana == 9.0        # of the damage that got through


# ---------------------------------------------------------------- how a fight ends

@assumes(max_fight_seconds=600.0)
def test_a_fight_nobody_can_win_is_a_draw_after_ten_minutes():
    b = fight(fighter(0, 100.0, resistance=1.0), fighter(1, 300.0, resistance=1.0))
    b.tick_count = 590 * 50
    result = b.run()
    assert (result.winner, result.seconds) == (None, 600.0)
    assert result.survivors == {0: 1, 1: 1}


def test_the_ten_minutes_are_only_a_guard():
    # DyingDot takes a tenth of the maximum every 3 s from 180 s on.
    b = fight(fighter(0, 100.0), fighter(1, 300.0))
    b.tick_count = 170 * 50
    assert b.run().seconds == 210.0


@assumes(dying_dot_skips_avoidance=True)
def test_dying_dot_meets_the_resistance_and_nothing_else():
    a, ally = fighter(0, 100.0, health=200.0, resistance=0.25), fighter(0, 120.0)
    b = fight(a, ally, fighter(1, 300.0))
    a.evasions = [(100.0, 100.0, False)]
    a.dodge_cooldown = a.unit_dodge_cooldown = 5.0
    b.add_spirit_link(a, 60.0, 50.0, 1)
    b._dying_dot(a)
    assert a.hp == 200.0 - 0.75 * 20.0
    assert a.mana == 7.5
    assert ally.hp == 100.0
    assert a.dodge_ready_in == a.unit_dodge_ready_in == 0.0


# ---------------------------------------------------------------- bonuses

@assumes(class_diversity_repicks_on_death=False)
def test_a_class_diversity_bonus_dies_with_the_unit_that_had_it():
    bonus = row("ClassDiversity", "Monk", stat="Damage", bonus=5, percentage="false",
                otherClass="Mage")
    specs = [unit(cls="Monk") for _ in range(3)] + [unit(cls="Mage") for _ in range(2)]
    team = [Agent(spec=s, team=0, x=60.0 + 40.0 * i, y=100.0, hp=s.health, tree=Idle())
            for i, s in enumerate(apply_to_specs(specs, [bonus], random.Random(0)))]
    blessed = [a for a in team if a.damage != 20.0]
    assert [a.damage for a in blessed] == [30.0] and blessed[0].spec.cls == "Monk"
    b = fight(*team, fighter(1, 400.0))
    blessed[0].hp = 0.0
    for _ in range(100):
        b.step()
    assert {a.damage for a in team if a.alive} == {20.0}


@assumes(health_bonus_heals=True)
def test_a_health_bonus_keeps_the_share_of_health_as_it_lands_and_as_it_ends():
    half, full = fighter(0, 100.0, hp=50.0), fighter(0, 140.0)
    b = fight(half, full, fighter(1, 300.0))
    for a in (half, full):
        b.add_stat_buff(a, 1.0, [("health", 200.0, False)])
    assert (half.hp, full.hp) == (150.0, 300.0)
    for _ in range(51):
        b.step()
    assert (half.hp, full.hp) == (50.0, 100.0)


@assumes(break_apart_keeps_summon_bonus=True)
def test_a_meganovice_splits_with_the_summon_bonus_and_without_its_buffs():
    novices = [fighter(0, 100.0), fighter(0, 100.0)]
    spec = unit(health=200.0).scaled("health", 2.0)         # the grid's bonus
    mega = Agent(spec=spec, team=0, x=100.0, y=100.0, hp=100.0, absorbing=list(novices))
    for o in novices:
        o.absorbed = True
    b = fight(mega, *novices, fighter(1, 300.0))
    b.add_stat_buff(mega, 60.0, [("health", 100.0, True)])  # a buff on top
    assert mega.hp == 200.0
    b.break_apart()
    # 100 between the two. Taking the grid's bonus out as well would leave 25 each.
    assert [o.hp for o in novices] == [50.0, 50.0]


@assumes(chance_increase_applies_once=True)
def test_a_chance_increase_raises_each_chance_once():
    held = [row("Evasion", chance=20), row("ChanceIncrease", value=50, percentage="true")]
    a = fighter(0, 100.0)
    a.crit_chance = 10.0
    apply_to_agents([a], held)
    boost_agent_chances(a, chance_bonuses(held, a.spec.cls))
    assert a.crit_chance == pytest.approx(15.0)             # the unit's own
    assert a.evasions[0][0] == pytest.approx(30.0)          # and one a mutation gave it


@assumes(pseudo_random_is_uniform=True)
def test_a_success_is_as_likely_right_after_another():
    a = fighter(1, 110.0)
    b = fight(fighter(0, 100.0), a, seed=3)
    a.evasions = [(30.0, 100.0, False)]
    rolls = [b._evaded(a, None, DT_PHYSICAL) for _ in range(20000)]
    after = [later for sooner, later in itertools.pairwise(rolls) if sooner]
    assert sum(rolls) / len(rolls) == pytest.approx(0.3, abs=0.015)
    assert sum(after) / len(after) == pytest.approx(0.3, abs=0.025)


# ---------------------------------------------------------------- what a hit carries

@assumes(vampirism_shares_with_healers=False)
def test_the_attacker_keeps_all_that_vampirism_heals():
    a, medic, foe = fighter(0, 100.0, hp=10.0), fighter(0, 90.0, hp=10.0), fighter(1, 110.0)
    a.vampirisms = [(50.0, True, DT_PHYSICAL)]
    fight(a, medic, foe).hit(0, foe, 20.0, attacker=a)
    assert (a.hp, medic.hp) == (20.0, 10.0)


@assumes(knockback_type_is_uniform=True)
def test_push_and_fly_throw_a_unit_back_alike():
    pushes = []
    for kind in ("Push", "Fly"):
        a, foe = fighter(0, 100.0), fighter(1, 110.0)
        a.knockbacks = [knockback_entry({"chance": 100, "speed": 200, "acceleration": -400,
                                         "knockbackType": kind})]
        fight(a, foe).hit(0, foe, 5.0, attacker=a)
        pushes.append(foe.knockback)
    assert pushes == [(1.0, 0.0, 200.0, -400.0)] * 2


@assumes(knockback_radius_pushes_from_attacker=True)
def test_a_wide_knockback_pushes_everybody_away_from_the_attacker():
    a, between, victim = fighter(0, 100.0), fighter(1, 130.0), fighter(1, 150.0)
    a.knockbacks = [(100.0, 60.0, 200.0, -400.0, 0)]
    fight(a, between, victim).hit(0, victim, 5.0, attacker=a)
    # Away from the victim the one between them would come at the attacker.
    assert between.knockback[:2] == victim.knockback[:2] == (1.0, 0.0)


@assumes(explosion_centred_on_the_victim=True)
def test_an_explosion_reaches_round_the_unit_that_was_hit():
    a = fighter(0, 100.0, range_world=300.0)
    by_attacker, victim, by_victim = fighter(1, 130.0), fighter(1, 300.0), fighter(1, 330.0)
    a.explodes = [(30.0, 40.0, 100.0, 0)]
    fight(a, by_attacker, victim, by_victim).hit(0, victim, 10.0, attacker=a)
    assert [o.hp for o in (by_attacker, victim, by_victim)] == [100.0, 60.0, 70.0]


# ---------------------------------------------------------------- fear, circles, prey, flight

@assumes(fear_runs_to_the_room_edge=True)
def test_a_frightened_unit_runs_to_the_edge_of_the_room():
    a, foe = fighter(0, 240.0, 100.0), fighter(1, 180.0, 80.0)
    b = fight(a, foe)
    # Straight away from the enemy, 3 across for 1 down, the right edge comes first.
    edge = ROOM_SIZE[0], 100.0 + (ROOM_SIZE[0] - 240.0) / 3.0
    place, there = b.refuge(a)
    assert not there and math.dist(place, edge) < 18.0      # the nearest node a body fits on


@assumes(fear_runs_to_the_room_edge=True)
def test_a_fear_breaks_off_the_swing():
    a = fighter(0, 240.0)
    b = fight(a, fighter(1, 200.0))
    b.step()
    assert a.tree.resets == 0
    a.apply_status("panic", 1.0)
    b.step()
    assert a.tree.resets == 1 and a.running


@assumes(circles_are_the_tightest_threes=True)
def test_six_cultists_split_into_the_two_threes_that_stand_together():
    left = [fighter(0, x, y) for x, y in ((60.0, 60.0), (70.0, 90.0), (90.0, 70.0))]
    right = [fighter(0, x, y) for x, y in ((300.0, 60.0), (320.0, 90.0), (330.0, 70.0))]
    mixed = [left[0], right[0], left[1], right[1], left[2], right[2]]
    assert Battle._split_in_threes(mixed) == [left, right]


@assumes(circles_are_the_tightest_threes=True)
def test_a_circle_whose_place_is_taken_moves_to_the_nearest_free_cell():
    b = fight()
    assert b._circle_middle(240.0, 100.0) == (240.0, 100.0)
    b.circles.append(Circle("Cultist", 240.0, 100.0))
    # The cells (2 down, 3 right) and (3 down, 2 right) are the nearest with their
    # middles 48 away, and the upper row goes first.
    assert b._circle_middle(240.0, 100.0) == (282.0, 126.0)


@pytest.mark.needs_data
@assumes(circles_are_the_tightest_threes=True)
def test_a_member_of_a_circle_stops_within_three_of_its_place(tables):
    b = cultists(tables)
    b.step()
    circle, = b.circles
    away = [math.dist(m.pos, p) for m, p in zip(circle.members, circle.places)]
    assert min(away) > 7.0                  # nobody could cast from where they stood
    for _ in range(100):
        b.step()
    away = [math.dist(m.pos, p) for m, p in zip(circle.members, circle.places)]
    assert circle.started and not circle.broken
    assert all(0.0 < d <= 3.0 for d in away)


def swallowed_by(b, plant, prey):
    b.swallow(plant, prey)
    plant.actions[0].holding = True         # it keeps its mouth shut
    return prey


@assumes(swallowed_unit_is_out_of_reach=True)
def test_nothing_new_reaches_a_unit_in_a_plants_mouth():
    plant, shooter = fighter(1, 200.0), fighter(1, 260.0, range_world=200.0, melee=False)
    prey, beside = fighter(0, 180.0), fighter(0, 150.0)
    b = fight(plant, shooter, prey, beside)
    b.step()
    assert id(prey) in b.crowd.held
    shooter.target = prey
    b.land_attack(shooter, shooter.actions[0])
    swallowed_by(b, plant, prey)
    b.step()
    assert not b.projectiles                            # the shot on its way is gone
    assert id(prey) not in b.crowd.held                 # and so is the unit from its nodes
    assert b.pick_target(plant) is beside
    plant.explodes = [(30.0, 60.0, 100.0, 0)]
    b.hit(1, beside, 10.0, attacker=plant)
    assert (prey.hp, beside.hp) == (100.0, 60.0)


@assumes(swallowed_unit_is_out_of_reach=True)
def test_a_swallowed_unit_burns_on_and_counts_for_its_side():
    plant, prey = fighter(1, 200.0), fighter(0, 180.0)
    b = fight(plant, prey)
    b.burn(prey, plant, 1, 7, total=40.0, duration=2.0, ticks=4)
    swallowed_by(b, plant, prey)
    for _ in range(100):
        b.step()
    assert prey.hp == 60.0 and prey.counts and not prey.alive


@assumes(swallowed_unit_is_out_of_reach=True)
def test_a_circle_holds_while_one_of_its_three_is_swallowed():
    plant, three = fighter(1, 200.0), [fighter(0, 100.0 + 20.0 * k) for k in range(3)]
    b = fight(plant, *three)
    circle = Circle("Cultist", 120.0, 100.0, members=three)
    for m in three:
        m.circle = circle
    swallowed_by(b, plant, three[2])
    spell = Action("Cultist", "", 0.0, 10.0, 0.0)
    assert b.in_circle(three[0], spell) and not circle.broken
    three[2].hp = 0.0
    assert not b.in_circle(three[0], spell) and circle.broken


@assumes(swallowed_unit_is_out_of_reach=True)
def test_one_that_comes_back_to_life_stands_where_it_was_swallowed():
    plant, prey = fighter(1, 200.0), fighter(0, 170.0, 60.0)
    b = fight(plant, prey)
    prey.resurrect = 100.0, 50.0, True
    swallowed_by(b, plant, prey)
    prey.hp = 0.0
    b._process_deaths()
    assert prey.alive and (prey.x, prey.y, prey.hp) == (170.0, 60.0, 50.0)


@assumes(leeches_only_stand_and_wait=True)
def test_a_leech_stands_in_the_way_and_nothing_else_touches_it():
    mother, foe = fighter(1, 300.0), fighter(0, 200.0)
    leech = fighter(1, 220.0)
    leech.inert = leech.temporary = True
    b = fight(mother, foe, leech)
    foe.explodes = [(30.0, 200.0, 100.0, 0)]
    b.hit(0, mother, 10.0, attacker=foe)
    b.burn(leech, foe, 0, 7, total=40.0, duration=2.0, ticks=4)
    b.tick_count = 180 * 50 - 1
    for _ in range(200):
        b.step()
    assert mother.hp < 60.0 and foe.hp < 100.0          # the long fight wears them down
    assert leech.hp == 100.0
    assert b.pick_target(foe) is mother
    assert id(leech) in b.crowd.held
    mother.hp = 0.0
    assert b.run().winner == 0                          # its side does not go on for it


@assumes(leeches_only_stand_and_wait=True)
def test_there_is_no_ceiling_on_the_leeches_of_a_side():
    carrier = fighter(0, 200.0)
    b = fight(carrier, fighter(1, 300.0))
    hatched = []
    b.summon = lambda mother, cls, level, **kw: hatched.append(fighter(1, 200.0)) or hatched[-1]
    bite = SimpleNamespace(key=LEECH_KEY, eggs=300, mother=b.agents[1],
                           skill=SimpleNamespace(params={"class": "Leech", "level": 1}))
    b.hatch(carrier, bite)
    assert len(hatched) == 300 and all(o.inert for o in hatched)


@assumes(swoop_picks_among_everybody=True)
def test_a_taunt_holds_a_swoop_birds_attack_and_not_its_swoop():
    bird, foes = fighter(1, 100.0), [fighter(0, 200.0 + 30.0 * k) for k in range(3)]
    b = fight(bird, *foes)
    bird.taunts = [[foes[0], 5.0]]
    swoop = Action("Swoop", "", 0.0, 10.0, 0.0)
    picks = Counter()
    for _ in range(3000):
        swoop_pick(swoop, bird, b)
        picks[id(swoop.aim)] += 1
    assert b.foes_of(bird, bird.actions[0]) == foes[:1]
    assert [picks[id(o)] / 3000 for o in foes] == pytest.approx([1 / 3] * 3, abs=0.04)


@assumes(swoop_picks_among_everybody=True)
def test_a_swoop_a_hundredth_short_of_its_target_has_landed():
    for gap, down in ((0.009, True), (0.5, False)):
        bird, foe = fighter(1, 100.0), fighter(0, 200.0)
        bird.x = foe.x - bird.spec.body - foe.spec.body - gap
        b, at = fight(bird, foe), bird.x
        swoop = Action("Swoop", "", 0.0, 10.0, 0.0, aim=foe, charge=Swoop())
        assert swoop_land(swoop, bird, b) is down
        assert (bird.x == at) is down


def thrown(foe_x, **stats):
    """A unit just thrown from (200, 100) at an enemy at `foe_x`."""
    thrower, ammo, foe = fighter(0, 200.0), fighter(0, 190.0, **stats), fighter(1, foe_x)
    b = fight(thrower, ammo, foe)
    thrower.toss = ammo.thrown = toss = Toss(thrower, ammo, "Enemy", 30.0, 25.0, catch_at=0)
    b.catch(toss)
    b.launch(toss)
    return b, thrower, ammo, foe


@assumes(thrown_unit_is_in_nobodys_way=True)
def test_a_throw_starts_from_the_side_it_goes_to():
    assert thrown(400.0)[2].x > 200.0
    assert thrown(50.0)[2].x < 200.0


@assumes(thrown_unit_is_in_nobodys_way=True)
def test_a_unit_in_flight_is_in_nobodys_way_and_no_push_moves_it():
    b, _, ammo, _ = thrown(400.0)
    b.push(ammo, 400.0, 100.0, 500.0, -100.0)
    assert ammo.knockback is None
    free = []
    while ammo.flung:
        b.step()
        free.append(id(ammo) not in b.crowd.held)
    assert all(free) and len(free) > 20
    b.step()
    assert id(ammo) in b.crowd.held


@assumes(thrown_unit_is_in_nobodys_way=True)
def test_a_landing_clip_without_an_event_touches_the_ground_as_it_ends(monkeypatch):
    down = {}
    for touch in (0.1, -1.0):
        monkeypatch.setattr(battle_module, "flight_clips", lambda avatar: (0.0, 0.8, touch))
        b, _, ammo, _ = thrown(400.0)
        while ammo.aloft:
            b.step()
        toss = ammo.thrown
        down[touch] = toss is None or b.tick_count >= toss.ends_at
    assert down == {0.1: False, -1.0: True}


@assumes(thrown_unit_is_in_nobodys_way=True)
def test_a_repeated_throw_throws_nobody():
    b, thrower, ammo, _ = thrown(400.0)
    for _ in range(20):
        b.step()            # until it is well out of the hand
    toss, before = ammo.thrown, [(o.pos, o.swallowed, o.thrown is None) for o in b.agents]
    make_toss({})(Action("Toss", "", 0.0, 10.0, 0.0), thrower, b)
    assert ammo.thrown is toss
    assert [(o.pos, o.swallowed, o.thrown is None) for o in b.agents] == before


@assumes(thrown_unit_is_in_nobodys_way=True)
def test_a_circle_holds_while_one_of_its_three_is_thrown():
    b, _, ammo, _ = thrown(400.0)
    others = [fighter(0, 100.0), fighter(0, 120.0)]
    circle = Circle("Cultist", 110.0, 100.0, members=[*others, ammo])
    for m in circle.members:
        m.circle = circle
    assert b.in_circle(others[0], Action("Cultist", "", 0.0, 10.0, 0.0)) and not circle.broken


@assumes(thrown_unit_is_in_nobodys_way=True)
def test_a_claw_throws_anywhere_in_a_layout_of_20_by_8():
    claw, ammo, foe = fighter(1, 240.0), fighter(1, 230.0), fighter(0, 400.0)
    b = fight(claw, ammo, foe)
    places = []
    for _ in range(2000):
        toss = Toss(claw, ammo, "RandomPlace", 1e4, 0.0, catch_at=0)
        b.catch(toss)
        places.append(toss.place)
    assert TOSS_ROOM == (20, 8)
    for axis, cells in enumerate(TOSS_ROOM):
        at = [p[axis] for p in places]
        assert 0.0 <= min(at) < 5.0 and cells * 24.0 - 5.0 < max(at) <= cells * 24.0


DOWN = 25 + 90          # ticks: half a second of dying, and 1.8 s until it is back


def fallen(**kwargs):
    """A unit with Revival that has just died, and an enemy far away."""
    one = fighter(0, 100.0, mana=60.0)
    one.mana = 60.0
    one.revival = Revival(cooldown=9999.0, mana_cost=60.0, value=20.0, percentage=True)
    one.treeless.append(one.revival)
    b = fight(one, fighter(1, 400.0))
    for name, value in kwargs.items():
        setattr(one, name, value)
    return b, one


def die(b, one, ticks=DOWN):
    one.hp = 0.0
    b._process_deaths()
    for _ in range(ticks):
        b.step()


@assumes(revived_unit_keeps_its_timers=True)
def test_the_timers_of_a_unit_run_on_while_it_is_down():
    b, one = fallen()
    b.add_stat_buff(one, 60.0, (("armor", 10.0, True),))
    b.add_stat_buff(one, 1.0, (("speed", 10.0, True),))
    b.burn(one, b.agents[1], 1, 7, total=30.0, duration=3.0, ticks=6)
    one.apply_status("anti_heal", 9.0)
    for status in ("stun", "silence", "panic"):
        one.apply_status(status, 9.0)
    one.taunts.append((b.agents[1], 9.0))
    die(b, one, DOWN - 1)
    assert not one.living and one.reviving
    b.step()
    assert one.living and not one.reviving and one.hp == 20.0
    assert [round(x.remaining, 3) for x in one.buffs] == [60.0 - DOWN / 50.0]
    assert [k for k, left in one.statuses.items() if left > 0.0] == ["anti_heal"]
    assert not one.taunts
    for _ in range(50):
        b.step()
    assert one.hp == 10.0                       # the two of the six ticks that were left


@assumes(revived_unit_keeps_its_timers=True)
def test_battle_fury_keeps_its_beat_through_a_death():
    b, one = fallen()
    b.fury_on, b.fury_period = True, 60
    one.fury_due = 10
    die(b, one)
    assert (one.fury_due, one.fury_mult) == (130, battle_module.FURY_MULT ** 2)


@assumes(revived_unit_keeps_its_timers=True)
def test_a_resurrection_is_tried_before_the_revival():
    b, one = fallen(resurrect=(100.0, 50.0, True))
    die(b, one, 0)
    assert one.living and one.hp == 50.0 and one.mana == 60.0 and not one.reviving
    die(b, one)
    assert one.living and one.hp == 20.0 and one.mana == 0.0


# ---------------------------------------------------------------- the map

@assumes(map_adjust_order_approximate=True)
def test_a_position_that_was_refused_comes_back_in_its_old_place():
    g = Generator(8, random.Random(0))
    assert g.open_positions() == list(DIRS)
    g.state[DIRS[0]] = NO
    assert g.open_positions() == list(DIRS[1:])
    g.dead_ends()           # puts back what was refused
    assert g.open_positions() == list(DIRS)


@assumes(map_adjust_order_approximate=True)
def test_dead_ends_are_ordered_by_the_walk_from_the_seed():
    g = Generator(8, random.Random(0))
    g.state = {(0, 0): YES, (1, 0): YES, (0, 1): YES, (0, 2): YES, (0, 3): YES}
    assert g.dead_ends() == [(0, 3), (1, 0)]
    # With the seed cut it is the walk from the first room left.
    g.state = {(0, 0): NEVER, (0, 1): YES, (0, 2): YES, (0, 3): YES}
    assert g.dead_ends() == [(0, 3), (0, 1)]


def portals(adj, cells, boss, start, **kwargs):
    def walk(source):
        dist, queue = {source: 0}, [source]
        for p in queue:
            for q in adj[p]:
                if q not in dist:
                    dist[q] = dist[p] + 1
                    queue.append(q)
        return dist
    dist = {p: walk(p) for p in adj}
    average = {p: sum(dist[p].values()) / len(adj) for p in adj}
    ends = {p: len(adj[p]) == 1 for p in adj}
    return choose_portals(cells, {boss: "boss", start: "start"}, dist, average, ends,
                          boss=boss, start=start, forced_start=False, **kwargs)


@assumes(map_sort_ties_stable=True)
def test_equally_spread_dead_ends_get_portals_in_the_order_of_the_list():
    # Four arms of two rooms round the boss: their ends are all as far apart.
    arms = {"a": "A", "b": "B", "c": "C", "d": "D"}
    adj = {"0": list(arms), **{i: ["0", o] for i, o in arms.items()},
           **{o: [i] for i, o in arms.items()}}
    cells = ["0", "a", "b", "c", "d", "A", "B", "C", "D"]
    assert portals(adj, cells, "0", "a", count=2, threshold=3)[:2] == ["A", "B"]
    assert portals(adj, cells[::-1], "0", "a", count=2, threshold=3)[:2] == ["D", "C"]


@assumes(map_room_list_order_by_touch=True)
def test_rooms_come_in_the_order_their_positions_were_first_touched():
    g = Generator(8, random.Random(0))
    assert g.maybe_make_room(DIRS[3]) and g.maybe_make_room(DIRS[0])
    assert g.rooms() == [(0, 0), DIRS[0], DIRS[3]]


@assumes(map_room_list_order_by_touch=True)
def test_enough_dead_ends_are_topped_up_in_the_order_of_the_room_list():
    # A corridor of nine with the boss and the start hanging off its middle. The
    # two rooms that join the ends decide which end is the more spread out.
    adj = {k: [n for n in (k - 1, k + 1) if 0 <= n <= 8] for k in range(9)}
    adj[4] += [9]
    adj.update({9: [4, 10], 10: [9]})
    kwargs = dict(boss=10, start=9, count=2, threshold=3)
    assert portals(adj, sorted(adj), **kwargs)[:2] == [8, 0]
    assert portals(adj, sorted(adj, reverse=True), **kwargs)[:2] == [0, 8]


# ---------------------------------------------------------------- a run

@pytest.fixture(scope="module")
def tables():
    from sim.data import load_ruleset
    return load_ruleset()


def cultists(tables):
    """Three humans with the Cultists' item, ready to cast, against one that waits."""
    from sim.battle import apply_class_skills
    from sim.data import items_by_name
    item = next(name for name, r in items_by_name(tables).items() if r.get("Class") == "Cultist")
    team = [Agent(spec=s, team=0, x=150.0 + 40.0 * k, y=80.0 + 13.0 * k, hp=s.health)
            for k, s in enumerate(build_player_squad(tables, [(item, 1)] * 3))]
    apply_class_skills(tables, team)
    for a in team:
        a.mana = a.spec.mana
    dummy = fighter(1, 400.0, health=1e6)
    b = Battle(None, team + [dummy], tables=tables)
    dummy.tree = Idle()
    return b


@pytest.fixture
def run(tables):
    return RunState.new(tables, seed=4, dialogs=False, quests=False)


def carry(run, family):
    """The run holds one consumable of a family, and can use it as ("use", 0)."""
    held = next(c for c in run.tables["Consumables"] if consumable_family(c) == family)
    run.consumables = [Consumable(row=held, charges=1)]
    return held


@pytest.mark.needs_data
@assumes(mutation_pool_by_id_all_unlocked=True)
def test_every_mutation_of_the_level_is_in_the_pool_for_each_of_its_classes(run):
    every = [(m["ID"], c) for m in offered_at_level(run.tables, 1) for c in offer_classes(m)]
    assert len(every) > 100
    assert [(m["ID"], c) for m, c in run.mutation_pool()] == every
    run.mutations.append({**run.mutation_by_id(every[0][0]), "Class": every[0][1]})
    assert [(m["ID"], c) for m, c in run.mutation_pool()] == every[1:]


@pytest.mark.needs_data
@assumes(last_boss_speech_outlasts_the_summon=True)
def test_the_last_boss_meets_the_summon_as_the_fight_starts(run, monkeypatch):
    run.level = len(run.tables["Levels"])
    run.generate_level()
    run.mutations.append(run.mutation_by_id(249))
    fights = []

    def seen(grid, agents, **kwargs):
        fights.append((kwargs["final_boss"], [(a.spec.cls, a.spawning) for a in agents if a.team == 0]))
        return Battle(grid, agents, **kwargs)

    monkeypatch.setattr("sim.run.Battle", seen)
    run.fight(next(r for r in run.rooms.rooms.values() if r.kind == "boss"))
    final, squad = fights[0]
    assert final and squad[-1] == ("MancrackConsumable", True)
    assert not any(spawning for _, spawning in squad[:-1])


@pytest.mark.needs_data
@assumes(mutation_pool_by_id_all_unlocked=True)
def test_an_altar_draws_its_shelf_when_the_squad_first_comes_in(run):
    run.level = 3           # the first level has none
    run.generate_level()
    altar = next(r for r in run.rooms.rooms.values() if r.kind == "mutation_shop")
    assert altar.offer_mutations is None
    run.ensure_stock(altar)
    shelf = list(altar.offer_mutations)
    assert len(shelf) == 3 and all(shelf)
    run.ensure_stock(altar)
    assert altar.offer_mutations == shelf


@pytest.mark.needs_data
@assumes(mutation_pool_by_id_all_unlocked=True)
def test_a_mutation_given_by_id_draws_its_class_the_way_a_shelf_does(run):
    row_ = next(m for m in offered_at_level(run.tables, 1) if len(offer_classes(m)) == 10)
    classes = [run.give_mutation(row_["ID"])["Class"] for _ in range(10)]
    assert sorted(classes) == sorted(offer_classes(row_)) and classes != offer_classes(row_)
    assert run.give_mutation(row_["ID"]) is None            # held for every class by now
    assert all(run.mutation_picks[row_["ID"], c] == 1 for c in classes)


@pytest.mark.needs_data
@assumes(consumables_used_before_entering=True)
def test_a_room_cleaner_waits_for_the_next_room_and_wins_it_unfought(run, monkeypatch):
    carry(run, "cleaner")
    run.use_consumable(0)
    assert run.armed == {"cleaner": True} and not run.consumables
    monkeypatch.setattr(run, "fight", lambda room: pytest.fail("it fought"))
    rid = next(r for r in run.rooms.doors(run.room) if r != run.rooms.boss)
    run._arrive(rid, {})
    assert run.rooms.rooms[rid].cleared and not run.armed


@pytest.mark.needs_data
@assumes(consumables_used_before_entering=True)
def test_a_resurrection_brings_the_dead_back_whole(run):
    carry(run, "resurrection")
    here = run.rooms.rooms[run.room]
    dead = run.squad.pop()
    dead.hp = 0.0
    here.corpses.append(dead)
    run.use_consumable(0)
    assert run.squad[-1] is dead and dead.hp == 1.0


@pytest.mark.needs_data
@assumes(consumables_used_before_entering=True)
def test_an_anti_hunger_lasts_one_fight(run, monkeypatch):
    carry(run, "anti_hunger")
    run.use_consumable(0)
    seen, specs = [], run.specs
    monkeypatch.setattr(run, "specs", lambda no_hunger=False: seen.append(no_hunger) or specs())
    room = next(r for r in run.rooms.rooms.values() if r.kind == "fight")
    run.fight(room)
    run.fight(room)
    assert seen == [True, False]


@pytest.mark.needs_data
@assumes(consumables_used_before_entering=True)
def test_a_consumable_listed_twice_for_a_level_is_drawn_twice_as_often(run):
    a, c = run.tables["Consumables"][:2]
    run.tables = {**run.tables, "ConsumablesByLevel": [
        {"Level": 1, "Consumable": x["ID"]} for x in (a, a, c)]}
    first = Counter(run.draw_consumables(1)[0]["ID"] for _ in range(3000))
    assert first[a["ID"]] / 3000 == pytest.approx(2 / 3, abs=0.04)      # and no history
    run.consumables = [Consumable(row=a, charges=1)]
    assert run.draw_consumables(3) == [c]


@pytest.mark.needs_data
@assumes(consumables_used_before_entering=True)
def test_a_teleport_with_nothing_hidden_goes_to_some_other_room(run, monkeypatch):
    went = []
    monkeypatch.setattr(run, "_arrive", lambda rid, out: went.append(rid))
    hidden = {rid for rid, r in run.rooms.rooms.items() if r.state == 0}
    for _ in range(300):
        for rid, r in run.rooms.rooms.items():
            r.state = 0 if rid in hidden else 1
        carry(run, "teleport")
        run.use_consumable(0)
    assert hidden and set(went) == hidden
    went.clear()
    for _ in range(300):
        for r in run.rooms.rooms.values():
            r.state = 1
        carry(run, "teleport")
        run.use_consumable(0)
    assert set(went) == set(run.rooms.rooms) - {run.room}


@pytest.mark.needs_data
@assumes(consumables_used_before_entering=True)
def test_a_heal_for_one_goes_to_the_most_wounded(run):
    carry(run, "heal_one")
    for h, hp in zip(run.squad, (0.6, 0.1, 0.3, 1.0)):
        h.hp = hp
    run.use_consumable(0)
    assert [h.hp for h in run.squad] == [0.6, pytest.approx(run.squad[1].hp), 0.3, 1.0]
    assert run.squad[1].hp > 0.1


# ---------------------------------------------------------------- dialogs

@pytest.fixture
def talk(run, monkeypatch):
    """A run whose only dialogs are the ones a test hands it."""
    def start(**bodies):
        monkeypatch.setattr(dialogs, "_TABLE", bodies)
        run.dialogs_on, run.dialog_pool = True, list(bodies)
        return run.start_level_dialog()
    run.talk = start
    return run


def event(name, **parameters):
    return {"className": name, "parameters": parameters}


@pytest.mark.needs_data
@assumes(dialogs_single_choice_auto=True)
def test_a_single_choice_is_taken_without_asking(talk):
    gold = talk.gold
    choice = {"choices": [{}, {}]}
    assert talk.talk(d={"choices": [{"events": [event("PlusGold", amount=5)],
                                     "outcomes": [choice]}]})
    assert talk.gold == gold + 5 and talk.dialog.path == "1"
    assert talk._dialog_engine().legal(talk.dialog) == [0, 1]


@pytest.mark.needs_data
@assumes(dialogs_single_choice_auto=True)
def test_a_dialog_that_goes_round_closes_after_forty_choices(talk):
    talk.talk(d={"choices": [{"link": "#"}, {"link": "#"}]})
    engine, dialog = talk._dialog_engine(), talk.dialog
    assert [engine.choose(dialog, k % 2) for k in range(40)] == [True] * 39 + [False]


@pytest.mark.needs_data
@assumes(dialogs_single_choice_auto=True)
def test_a_dialog_never_takes_the_last_human(talk):
    talk.talk(d={"choices": [{}, {}]})
    talk.dialog.units = list(talk.squad)
    talk._dialog_engine()._apply(talk.dialog, event("RemoveUnit", number=len(talk.squad)))
    assert len(talk.squad) == 1


@pytest.mark.needs_data
@assumes(dialogs_single_choice_auto=True)
def test_an_item_from_a_dialog_goes_to_the_bare_human_who_gains_most(talk, monkeypatch):
    talk.talk(d={"choices": [{}, {}]})

    def give():
        talk._dialog_engine()._apply(talk.dialog, event("GiveItem", item="broadsword"))
        return [h.item for h in talk.squad]

    # An item adds the same Power at every level, so the first of them has it.
    talk.squad = [Human("shield"), Human(None, level=1), Human(None, level=3)]
    assert give() == ["shield", "broadsword", None]
    assert give() == ["shield", "broadsword", "broadsword"] and not talk.stash
    give()
    assert [s.name for s in talk.stash] == ["broadsword"]
    # If it added more to a higher level, that one would.
    monkeypatch.setattr(talk, "item_power", lambda item, level: level if item else 0)
    talk.squad = [Human("shield"), Human(None, level=1), Human(None, level=3)]
    assert give() == ["shield", None, "broadsword"]


@pytest.mark.needs_data
@assumes(dialogs_single_choice_auto=True)
def test_every_dialog_that_can_start_is_as_likely(talk):
    open_ = {"choices": [{}, {}]}
    dear = {"events": [event("CheckGold", amount=1e9)], **open_}
    seen = Counter()
    for _ in range(3000):
        talk.talk(a=open_, b={"weight": 50, **open_}, c=open_, d=dear)
        seen[talk.dialog.name] += 1
    assert set(seen) == {"a", "b", "c"}
    assert [seen[k] / 3000 for k in "abc"] == pytest.approx([1 / 3] * 3, abs=0.04)


@pytest.mark.needs_data
@assumes(dialogs_single_choice_auto=True)
def test_a_dejavu_rewinds_the_run_once_and_leaves_the_dice_alone(run):
    carry(run, "dejavu")
    run.dejavu_save()
    gold = run.gold
    run.gold, run.finished = 0.0, True
    run.rng.random()
    stream = run.rng.getstate()
    assert run.dejavu_rewind()
    assert run.gold == gold and not run.finished and not run.consumables
    assert run.rng.getstate() == stream
    assert not run.dejavu_rewind()


# ---------------------------------------------------------------- quests

@assumes(quests_partly_ported=True)
def test_every_quest_of_a_level_is_as_likely_run_after_run():
    rng, level = random.Random(1), {"Quest": "Sci, Pit, Cube"}
    drawn = [draw_quest(level, rng) for _ in range(6000)]
    assert [drawn.count(q) / 6000 for q in ("Sci", "Pit", "Cube")] == pytest.approx([1 / 3] * 3,
                                                                                    abs=0.03)
    again = [b for a, b in itertools.pairwise(drawn) if a == "Pit"]
    assert again.count("Pit") / len(again) == pytest.approx(1 / 3, abs=0.04)


@assumes(quests_partly_ported=True)
def test_the_pit_takes_the_first_five_novices_of_the_squad():
    squad = [Human(None), Human("shield"), *(Human(None) for _ in range(6))]
    st = SimpleNamespace(squad=list(squad), finished=False, won=False)
    PitQuest("Pit", {}).call(st, "KillNovices", None)
    left = [any(h is x for x in st.squad) for h in squad]
    assert left == [False, True] + [False] * 4 + [True] * 2


@pytest.mark.needs_data
@assumes(quests_partly_ported=True)
def test_a_quest_companion_eats_and_neither_learns_nor_holds_an_item(run):
    needed = run.feed_cost
    rat = run.make_companion("Rat")
    run.squad.append(rat)
    assert run.feed_cost == needed + 1
    assert not run.can_hold(rat)
    before = [h.experience for h in run.squad]
    enemy = SimpleNamespace(alive=False, spec=SimpleNamespace(exp_reward=4.0))
    team = [SimpleNamespace(alive=True, hp=1.0, max_hp=1.0) for _ in run.squad]
    run._after_fight(team, [enemy], SimpleNamespace(winner=0, seconds=1.0))
    assert [h.experience > x for h, x in zip(run.squad, before)] == [True] * 4 + [False]


@pytest.mark.needs_data
@assumes(quests_partly_ported=True)
def test_the_human_who_becomes_the_zombie_loses_its_item(run):
    run.squad = [Human("broadsword"), Human("shield")]
    make_quest(run.tables, "Sci").call(run, "ReplaceUnit", None)
    zombie = [h for h in run.squad if h.cls == "Zombie"]
    assert len(run.squad) == 2 and len(zombie) == 1
    assert zombie[0].item is None and not run.stash


@pytest.mark.needs_data
@assumes(quests_partly_ported=True)
def test_a_secret_room_sells_nothing(run):
    room = next(r for r in run.rooms.rooms.values() if r.kind == "fight")
    room.kind, run.level = "secret", 7
    run.ensure_stock(room)
    assert (room.offer_mutations, room.stock) == (None, 0)


@pytest.mark.needs_data
@assumes(quests_partly_ported=True)
def test_the_cannon_costs_health_and_no_food(run):
    food, there = run.food.amount, next(r for r in run.rooms.rooms.values() if r.kind == "fight")
    there.cleared = True
    run.quest_flight(there.id, 10.0)
    assert run.room == there.id and run.food.amount == food
    assert [h.hp for h in run.squad] == [0.9] * 4


# ---------------------------------------------------------------- all of them

def test_every_assumption_has_a_test_for_its_value():
    assert COVERED == dataclasses.asdict(DEFAULT)
