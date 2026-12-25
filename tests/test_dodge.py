"""What a Dodge avoids, when it can, and the jump back that follows; and which
damage a Reflection gives back."""
import pytest
from test_assumptions import fight, fighter

from sim.actions import CLASS_SKILL, dodge_action
from sim.battle import (DT_CANT_BE_EVADED, DT_MAGICAL, DT_PHYSICAL, DT_REFLECTED,
                        DT_SECONDARY, JUMP_BACK_ACCEL, JUMP_BACK_SPEED)


def dodger(cooldown=4.0, **stats):
    """A unit that can dodge, the enemy that hits it and one that stands nearer."""
    one = fighter(0, 100.0, **stats)
    one.actions.insert(0, dodge_action({"cooldown": cooldown}, priority=CLASS_SKILL))
    far, near = fighter(1, 200.0), fighter(1, 130.0)
    return fight(one, far, near), one, far, near


@pytest.mark.parametrize("dtype, avoided", [
    (DT_PHYSICAL, True), (DT_PHYSICAL | DT_REFLECTED, True), (DT_PHYSICAL | DT_SECONDARY, False),
    (DT_PHYSICAL | DT_CANT_BE_EVADED, False), (DT_MAGICAL, False)])
def test_a_dodge_avoids_a_physical_blow_and_nothing_else(dtype, avoided):
    b, one, far, _ = dodger()
    assert b.hit(1, one, 30.0, magical=dtype == DT_MAGICAL, attacker=far, dtype=dtype) != avoided
    assert (one.hp == 100.0) == avoided and one.actions[0].struck == avoided


def test_it_avoids_every_blow_until_the_unit_jumps_and_only_then_has_to_wait():
    b, one, far, near = dodger()
    assert not b.hit(1, one, 30.0, attacker=far) and not b.hit(1, one, 30.0, attacker=near)
    dodge = one.actions[0]
    assert dodge.cooldown_left == 0.0 and dodge.ready(dodge, one, b)
    b.jump_back(one, dodge)
    assert (dodge.struck, dodge.cooldown_left) == (False, 4.0)
    # From the nearest enemy, which did not have to be the one that struck last.
    assert dodge.aim is near
    assert one.knockback == (-1.0, 0.0, JUMP_BACK_SPEED, JUMP_BACK_ACCEL)
    one.knockback = None
    assert b.hit(1, one, 30.0, attacker=far) and one.hp == 70.0
    assert not dodge.ready(dodge, one, b)


@pytest.mark.parametrize("held", ["stun", "silence", "panic", "push", "spawn", "mana"])
def test_a_unit_that_cannot_act_or_cast_does_not_dodge(held):
    b, one, far, _ = dodger()
    if held == "push":
        b.push(one, 0.0, one.y, 70.0, -150.0)
    elif held == "spawn":
        one.spawning = True
    elif held == "mana":
        one.actions[0].mana_cost = one.mana + 1.0
    else:
        one.apply_status(held, 1.0)
    assert b.hit(1, one, 30.0, attacker=far) and one.hp == 70.0


def test_an_evasion_in_a_push_does_not_jump():
    a, foe = fighter(0, 100.0), fighter(1, 130.0)
    b = fight(a, foe)
    a.evasions = [(100.0, 100.0, True)]
    b.push(a, 0.0, a.y, 70.0, -150.0)
    pushed = a.knockback
    assert not b.hit(1, a, 30.0, attacker=foe) and a.knockback == pushed
    a.knockback = None
    assert not b.hit(1, a, 30.0, attacker=foe) and a.knockback[2] == JUMP_BACK_SPEED


# ---------------------------------------------------------------- Reflection

@pytest.mark.parametrize("dtype, given", [
    (DT_PHYSICAL, 10.0), (DT_PHYSICAL | DT_REFLECTED, 10.0), (DT_PHYSICAL | DT_SECONDARY, 0.0),
    (DT_MAGICAL, 0.0)])
def test_a_reflection_gives_back_what_a_physical_blow_took(dtype, given):
    # The target's armour lowers what is given back and the attacker's does not.
    a, foe = fighter(0, 100.0, armor=10.0), fighter(1, 130.0, armor=5.0)
    b = fight(a, foe)
    a.reflect_pct = 50.0
    b.hit(1, a, 30.0, magical=dtype == DT_MAGICAL, attacker=foe, dtype=dtype)
    assert foe.hp == 100.0 - given


def test_what_is_given_back_is_shared_by_a_link_and_kills():
    a, foe, other = fighter(0, 100.0), fighter(1, 130.0), fighter(1, 150.0)
    b = fight(a, foe, other)
    a.reflect_pct = 100.0
    b.link_units([foe, other], 60.0, 50.0)
    b.hit(1, a, 40.0, attacker=foe)
    assert (foe.hp, other.hp) == (80.0, 80.0)
