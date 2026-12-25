"""A unit that comes out pushes away those it touches, and the egg of a
SpiderSummoner."""
from types import SimpleNamespace

import pytest
from test_assumptions import fight, fighter

from sim.battle import LANDING_PUSH, Egg


def test_it_pushes_its_own_side_first_and_then_the_other():
    new = fighter(1, 200.0)
    foe, friend = fighter(0, 210.0), fighter(1, 195.0)
    b = fight(foe, friend, new)
    order = []
    b.push = lambda o, *_: order.append(o)
    b.push_away(new)
    assert order == [friend, foe]


@pytest.mark.parametrize("gap, pushed", [(15.9, True), (16.1, False)])
def test_the_two_bodies_have_to_touch(gap, pushed):
    new, foe = fighter(1, 200.0), fighter(0, 200.0 + gap)
    fight(new, foe).push_away(new)
    assert (foe.knockback == (1.0, 0.0, *LANDING_PUSH)) == pushed == (foe.knockback is not None)


def test_the_dead_and_the_unit_in_a_plants_mouth_stay_where_they_are():
    new, dead, eaten = fighter(1, 200.0), fighter(0, 205.0), fighter(0, 195.0)
    b = fight(new, dead, eaten, fighter(0, 300.0))
    dead.hp, eaten.swallowed = 0.0, True
    b.push_away(new)
    assert dead.knockback is None and eaten.knockback is None


def test_a_leech_is_pushed_though_nothing_else_moves_it():
    new, leech = fighter(1, 200.0), fighter(1, 210.0)
    leech.inert = leech.temporary = True
    b = fight(new, leech, fighter(0, 400.0))
    b.push_away(new)
    while leech.knockback is not None:
        b.step()
    assert leech.x == pytest.approx(210.0 + 17.04) and leech.y == new.y


def test_two_on_one_point_part_in_a_random_direction():
    new, foe = fighter(1, 200.0), fighter(0, 200.0)
    b = fight(new, foe)
    draws = iter((0.25, 0.75))
    b.rng = SimpleNamespace(random=lambda: next(draws))
    b.push_away(new)
    # The centre moves by half less a random number, up and to the right here.
    assert foe.knockback[:2] == pytest.approx((-(0.5 ** 0.5), 0.5 ** 0.5))


def test_an_egg_in_the_air_keeps_its_side_in_the_fight():
    mother, foe = fighter(1, 300.0), fighter(0, 200.0)
    b = fight(mother, foe)
    params = {"damage": 10.0, "radius": 5.0, "class": "none", "level": 1}
    b.eggs = [Egg(3, mother, 100.0, foe.y, SimpleNamespace(params=params))]
    mother.hp = 0.0
    b.summon = lambda *a, **kw: None
    assert b.run().winner == 0 and b.tick_count == 3 and foe.hp == 100.0
