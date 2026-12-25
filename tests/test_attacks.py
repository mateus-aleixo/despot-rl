"""Animation lengths and projectile flight (sim/attacks.py, sim/battle.py)."""
from types import SimpleNamespace

import pytest

from sim.actions import Action
from sim.assumptions import DEFAULT
from sim.attacks import Attack
from sim.battle import DT_REFLECTED, Battle, Projectile


def lengths(name, cooldown, clips=((0.5, 0.3),), bonus=0.0, variant=0):
    act = Action(name=name, tree_name="", range_world=0.0, cooldown=cooldown,
                 mana_cost=0.0, effect=None, clips=clips, variant=variant)
    unit = SimpleNamespace(attack_speed_bonus_pct=bonus)
    battle = object.__new__(Battle)      # the assumptions are all it reads
    battle.a = DEFAULT
    return tuple(battle.animation(unit, act, second)
                 for second in (False, True))


@pytest.mark.parametrize("args, kwargs, want", [
    (("attack", 2.0), {}, (0.5, 0.3)),                      # they fit in the period
    (("attack", 0.4), {}, (0.25, 0.15)),                    # twice too long: twice as fast
    (("attack", 0.8), {"bonus": 100.0}, (0.25, 0.15)),      # attack speed shortens the period
    (("Clap", 0.8), {"bonus": 100.0}, (0.5, 0.3)),          # but not a skill's cooldown
    (("Panic", 0.0), {}, (0.5, 0.3)),                       # nothing to fit into
    (("attack", 2.0), {"clips": ((0.5, 0.3), (0.7, 0.1)), "variant": 1}, (0.7, 0.1)),
    (("attack", 2.0), {"clips": ()}, (DEFAULT.attack_anim_s, DEFAULT.recovery_anim_s)),
])
def test_animations_fit_the_cooldown(args, kwargs, want):
    assert lengths(*args, **kwargs) == pytest.approx(want)


def test_a_projectile_can_slow_down():
    p = Projectile(0.0, 0.0, None, 1.0, 250.0, 0, end_speed=100.0, ease=0.3)
    assert p.speed_now == 250.0
    p.age = 0.15
    assert 200.0 < p.speed_now < 250.0      # it loses little speed at first
    p.age = 0.3
    assert p.speed_now == pytest.approx(100.0)
    p.age = 5.0
    assert p.speed_now == pytest.approx(100.0)
    assert Projectile(0.0, 0.0, None, 1.0, 500.0, 0, age=5.0).speed_now == 500.0


def test_an_unknown_attack_is_the_assumed_one():
    assert Attack().kind is None and Attack().clips == ()
    assert Attack().speed == DEFAULT.projectile_speed


def _bounce(xs, damage=100.0, struck=None, **shot):
    """Where a shot that has hit the first of the units at `xs` goes on to."""
    units = [SimpleNamespace(x=x, y=0.0, team=1, alive=True) for x in xs]
    battle = object.__new__(Battle)
    battle.agents = [SimpleNamespace(x=xs[0], y=1.0, team=0, alive=True), *units]
    shot = Projectile(xs[0], 0.0, units[0], damage, 300.0, 0, bounces=3, share=0.4, struck=struck,
                      attacker=SimpleNamespace(damage_bonus=[], buffs=[]), **shot)
    return battle, shot, units


def test_a_shot_bounces_to_the_nearest_unit_and_back():
    battle, shot, units = _bounce((0.0, 50.0, 30.0))
    onward = battle._bounce(shot)
    assert onward.target is units[2] and (onward.x, onward.y) == (0.0, 0.0)
    assert onward.damage == pytest.approx(40.0) and onward.bounces == 2
    assert onward.dtype & DT_REFLECTED
    back = battle._bounce(onward)                   # 1 is 20 away from it and 0 is 30
    assert back.target is units[1] and back.damage == pytest.approx(16.0)


def test_a_chain_hits_each_unit_once_and_a_bounce_skips_the_fallen():
    battle, shot, units = _bounce((0.0, 10.0, 90.0), struck=[], age=1.0, ray=1.0)
    first = battle._bounce(shot)
    second = battle._bounce(first)
    assert [first.target, second.target] == units[1:]
    assert first.age == pytest.approx(0.75)         # the ray's next hop is a quarter as long
    assert battle._bounce(second) is None           # nobody is left
    battle, shot, units = _bounce((0.0, 10.0, 90.0))
    units[1].alive = False
    assert battle._bounce(shot).target is units[2]


def test_a_bounce_stops_under_one_damage():
    battle, shot, _ = _bounce((0.0, 10.0), damage=2.4)
    assert battle._bounce(shot) is None
