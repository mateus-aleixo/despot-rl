"""How a level gets its enemy style and a room its units (sim/run.py)."""
import collections
import random
from types import SimpleNamespace

from sim.run import draw_level_styles, fill_pack

# The shipped ranges of `MinStyleID` and `MaxStyleID`.
LEVELS = [{"ID": i + 1, "MinStyleID": lo, "MaxStyleID": hi} for i, (lo, hi) in enumerate(
    [(1, 2), (1, 3), (1, 3), (4, 4), (5, 7), (5, 7), (5, 7), (8, 8), (9, 11), (9, 11),
     (9, 11), (12, 12)])]


def row(power, lo, hi):
    return SimpleNamespace(power=power), lo, hi, "e1"


def test_every_level_gets_its_own_style():
    for seed in range(300):
        styles = draw_level_styles(LEVELS, random.Random(seed))
        assert sorted(styles) == list(range(1, 13))
        assert len(set(styles.values())) == 12
        for level in LEVELS:
            assert level["MinStyleID"] <= styles[level["ID"]] <= level["MaxStyleID"]


def test_the_styles_change_between_runs():
    first = collections.Counter(
        draw_level_styles(LEVELS, random.Random(seed))[1] for seed in range(300))
    assert set(first) == {1, 2} and min(first.values()) > 100


def test_levels_that_cannot_all_have_a_style_do_not_hang():
    two = [{"ID": 1, "MinStyleID": 1, "MaxStyleID": 1},
           {"ID": 2, "MinStyleID": 1, "MaxStyleID": 1}]
    assert len(draw_level_styles(two, random.Random(0))) == 1


def test_rows_fill_in_order_and_the_last_unit_lands_closest():
    units = [row(10, 1, 5), row(3, 1, 4)]
    # 13 to start with, then 23, 33 and 43, which is closer to 40 than 33 is.
    assert fill_pack(units, None, 40) == [4, 1]
    # 43 is further from 36 than 33 is, so the next row goes on from 33.
    assert fill_pack(units, None, 36) == [3, 2]


def test_no_row_passes_its_max_or_its_places():
    units = [row(10, 1, 5), row(3, 1, 4)]
    assert fill_pack(units, None, 1000) == [5, 4]
    assert fill_pack(units, [2, 9], 1000) == [2, 4]
    assert fill_pack([row(10, 4, 5)], [3], 1000) == [3]
    assert fill_pack(units, [0, 9], 20) == [0, 4]


def test_a_pack_above_the_target_keeps_its_minimum():
    assert fill_pack([row(10, 3, 5)], None, 12) == [3]
