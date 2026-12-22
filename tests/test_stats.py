"""How bonuses on one stat combine (sim/mutations.py, sim/battle.py)."""
import itertools

import pytest

from sim.battle import Agent, Buff
from sim.mutations import apply_stat_bonus
from sim.spec import UnitSpec


def unit(**stats):
    base = dict(name="x", cls="x", level=1, health=100.0, damage=20.0, attack_speed=1.0,
                range_world=0.0, armor=2.0, resistance=0.0, speed=80.0, mana=50.0, power=0.0)
    return UnitSpec(**{**base, **stats})


def bonus(stat, value, percentage):
    return {"stat": stat, "bonus": value, "percentage": str(percentage).lower()}


def fighter(*bonuses, **stats):
    spec = unit(**stats)
    for b in bonuses:
        spec = apply_stat_bonus(spec, bonus(*b))
    return Agent(spec=spec, team=0, x=0.0, y=0.0, hp=spec.health)


def buff(*stats):
    return Buff(remaining=5.0, stats=stats)


def test_percentages_multiply_and_flat_goes_in_first_whatever_the_order():
    rows = [("Health", 50, False), ("Health", 20, True), ("Health", -10, True)]
    for order in itertools.permutations(rows):
        assert fighter(*order).spec.health == pytest.approx((100 + 50) * 1.2 * 0.9)


@pytest.mark.parametrize("stat, field", [("AttackSpeed", "attack_speed"),
                                         ("Resistance", "resistance")])
def test_a_flat_bonus_on_these_does_nothing(stat, field):
    spec = apply_stat_bonus(unit(), bonus(stat, 30, False))
    assert getattr(spec, field) == getattr(unit(), field)


def test_a_flat_buff_is_scaled_by_the_permanent_percentage():
    a = fighter(("Armor", 100, True), ("Damage", 50, True), ("Damage", 10, False))
    a.gain_buff(buff(("armor", 3.0, False), ("damage", 5.0, False), ("damage", 10.0, True),
                     ("damage", -20.0, True)))
    assert a.armor == pytest.approx((2 + 3) * 2.0)
    assert a.damage == pytest.approx((20 + 10 + 5) * 1.5 * 1.1 * 0.8)


def test_attack_speed_multiplies_the_aura_and_each_buff():
    a = fighter()
    a.attack_speed_pct = 20.0
    a.gain_buff(buff(("attack_speed", 50.0, True)))
    a.gain_buff(buff(("attack_speed", -40.0, True), ("attack_speed", 30.0, False)))
    assert 1 + a.attack_speed_bonus_pct / 100 == pytest.approx(1.2 * 1.5 * 0.6)


def test_armor_and_resistance_go_below_zero():
    a = fighter(("Resistance", 20, True), ("Resistance", 50, True))
    assert a.resistance == pytest.approx(0.6)
    a.gain_buff(buff(("resistance", -50.0, True), ("armor", -50.0, False)))
    assert a.resistance == pytest.approx(0.6 - 0.4 * 0.5)
    assert a.armor == -48.0
    b = fighter()
    b.gain_buff(buff(("resistance", -50.0, True)))
    assert b.resistance == -0.5
    b.gain_buff(buff(("resistance", 100.0, True)))
    assert b.resistance == 1.0


def test_health_keeps_its_share_and_its_floor():
    a = fighter(("Health", 100, True))
    a.hp = 100.0
    a.gain_buff(buff(("health", 50.0, False)))
    assert (a.max_hp, a.hp) == (300.0, 150.0)
    a.drop_buffs(lambda b: True)
    assert (a.max_hp, a.hp) == (200.0, 100.0)
    a.gain_buff(buff(("health", -500.0, False)))
    assert a.max_hp == 1.0


def test_fury_swipe_is_flat_damage():
    a = fighter(("Damage", 50, True))
    a.fury_per_stack, a.fury_stacks = 12.0, 3
    a.gain_buff(buff(("damage", 10.0, True)))
    assert a.damage == pytest.approx((20 + 36) * 1.5 * 1.1)
    assert a.attack_speed_bonus_pct == 0.0


def test_a_damage_percentage_restarts_the_escalation():
    a = fighter()
    a.fury_mult = 1.21
    a.gain_buff(buff(("damage", 5.0, False), ("armor", 10.0, True)))
    assert a.fury_mult == 1.21
    a.gain_buff(buff(("damage", 10.0, True)))
    assert a.fury_mult == 1.0
    a.fury_mult = 1.1
    a.drop_buffs(lambda b: b.stats[0][2])
    assert a.fury_mult == 1.0
