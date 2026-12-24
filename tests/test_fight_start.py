"""What a unit has as a fight starts: all its mana, and which of its skills are ready."""
import pytest
from test_assumptions import DOWN, die, fallen, fight, fighter

from sim.actions import Action
from sim.assumptions import DEFAULT
from sim.battle import FIGHT_DELAY, escalation_ticks


def skilled(team, x=100.0, cooldown=8.0, **stats):
    """A unit with its attack and one skill."""
    one = fighter(team, x, **stats)
    one.actions = [Action("skill", "", 0.0, cooldown, 0.0), Action("attack", "", 0.0, 1.0, 0.0)]
    return one


def waits(one):
    return [action.cooldown_left for action in one.actions]


def test_a_unit_starts_with_all_its_mana_unless_told_otherwise():
    full, spent = fighter(0, 100.0, mana=60.0), fighter(1, 300.0, mana=60.0)
    spent.mana = 5.0
    fight(full, spent)
    assert (full.mana, spent.mana) == (60.0, 5.0)


@pytest.mark.parametrize("magical", [False, True])
def test_damage_brings_no_mana(magical):
    a, foe = fighter(0, 100.0), fighter(1, 120.0)
    b = fight(a, foe)
    a.mana = foe.mana = 7.0
    b.hit(0, foe, 30.0, magical=magical, attacker=a)
    assert foe.hp < 100.0 and (a.mana, foe.mana) == (7.0, 7.0)


def test_the_player_starts_with_its_skills_ready_and_the_enemy_waits():
    ours, theirs = skilled(0), skilled(1, 300.0)
    theirs.dodge_cooldown = theirs.unit_dodge_cooldown = 4.0
    ours.dodge_cooldown = 4.0
    fight(ours, theirs)
    assert waits(ours) == [0.0, 0.0] and waits(theirs) == [8.0, 0.0]
    assert ours.dodge_ready_in == 0.0
    assert theirs.dodge_ready_in == theirs.unit_dodge_ready_in == 4.0


def test_cooldowns_stand_still_while_a_unit_is_down():
    b, one = fallen()
    skill = Action("skill", "", 0.0, 8.0, 0.0)
    skill.cooldown_left = 5.0
    one.actions.append(skill)
    die(b, one, DOWN - 1)
    assert one.reviving and skill.cooldown_left == 5.0


def beats(b, one, steps):
    got = []
    for _ in range(steps):
        was = one.mana
        b.step()
        if one.mana > was:
            got.append(b.tick_count)
    return got


def test_regeneration_goes_by_the_clock_of_the_fight():
    # It starts half a second before the units do, so 10 s of it are 9.5 s of theirs.
    one = fighter(0, 100.0, mana=1000.0)
    one.mana, one.regen = 0.0, ("Mana", 10.0, 5.0)
    b = fight(one, fighter(1, 400.0))
    assert FIGHT_DELAY == 0.5
    assert beats(b, one, 1100) == [475, 975]


def test_regeneration_skips_the_beat_a_unit_is_down_for():
    b, one = fallen()
    one.regen, one.regen_due = ("Mana", 1.0, 1.0), b.regen_from(1.0)
    die(b, one, DOWN - 1)                       # the beats at 25 and 75 pass
    assert one.reviving and one.mana == 0.0     # it kept 60 and the return costs 60
    assert beats(b, one, 70) == [125, 175] and one.mana == 2.0


def test_the_escalation_goes_by_the_same_clock():
    assert escalation_ticks(DEFAULT.tick_hz)[:2] == (120 * 50 - 25, 180 * 50 - 25)
