"""Animation lengths and projectile flight (sim/attacks.py, sim/battle.py)."""
from types import SimpleNamespace

import pytest

from sim.actions import Action
from sim.assumptions import DEFAULT
from sim.attacks import Attack
from sim.battle import Battle, Projectile


def lengths(name, cooldown, clips=((0.5, 0.3),), bonus=0.0, variant=0):
    act = Action(name=name, tree_name="", range_world=0.0, cooldown=cooldown,
                 mana_cost=0.0, effect=None, clips=clips, variant=variant)
    unit = SimpleNamespace(attack_speed_bonus_pct=bonus)
    return tuple(Battle.animation(SimpleNamespace(a=DEFAULT), unit, act, second)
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
