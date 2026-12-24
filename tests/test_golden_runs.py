"""Whole recorded runs, played again (`tools/golden_runs.py` says how).

When one of the first two tests fails, the environment changed: the message names
the first decision that shows it. If the change was meant, run
`python tools/golden_runs.py --write`. When only the heuristic's test fails, the
environment is the same and the heuristic chooses otherwise.
"""
import golden_runs
import pytest

SAVED = {name: golden_runs.load(name) for name in golden_runs.FILES}


def named(runs):
    return pytest.mark.parametrize("run", runs, ids=lambda run: run.name)


@pytest.fixture(scope="module")
def replayed():
    """Each run's replay, done once for the tests that ask about it."""
    return {}


def replay(run, tables, replayed, request):
    if run.core:
        request.getfixturevalue("core")
    if run.name not in replayed:
        lines = SAVED["toy" if run.source == "toy" else "game"][run.name]
        replayed[run.name] = golden_runs.replay(run, tables, lines)
    return replayed[run.name]


@pytest.fixture(scope="module")
def game_tables():
    """The real tables by source, each loaded once."""
    from sim.data import load_ruleset
    loaded = {}

    def tables(source):
        if source not in loaded:
            loaded[source] = load_ruleset(strict=True, source=source)
        return loaded[source]
    return tables


# -- the runs ---------------------------------------------------------------

@named(golden_runs.TOY)
def test_the_environment_plays_the_toy_run_as_recorded(run, toy_tables, replayed, request):
    drift = replay(run, toy_tables, replayed, request)
    assert drift.environment is None, drift.environment


@pytest.mark.needs_data
@named(golden_runs.GAME)
def test_the_environment_plays_the_game_run_as_recorded(run, game_tables, replayed, request):
    drift = replay(run, game_tables(run.source), replayed, request)
    assert drift.environment is None, drift.environment


@named([run for run in golden_runs.TOY if not run.stray])
def test_the_heuristic_plays_the_toy_run_as_recorded(run, toy_tables, replayed, request):
    drift = replay(run, toy_tables, replayed, request)
    assert drift.policy is None, drift.policy


@pytest.mark.needs_data
@named([run for run in golden_runs.GAME if not run.stray])
def test_the_heuristic_plays_the_game_run_as_recorded(run, game_tables, replayed, request):
    drift = replay(run, game_tables(run.source), replayed, request)
    assert drift.policy is None, drift.policy


# -- what the recorded runs cover -------------------------------------------

def test_every_run_is_recorded_and_no_other():
    for name, runs in golden_runs.FILES.items():
        assert list(SAVED[name]) == [run.name for run in runs]


def test_the_toy_runs_take_every_kind_of_action(toy_tables):
    env = golden_runs.make_env(next(run for run in golden_runs.TOY if run.grid), toy_tables)
    taken = {line.action.rstrip("0123456789") for lines in SAVED["toy"].values()
             for line in lines[:-1]}
    kinds = {name.rstrip("0123456789") for name in golden_runs.action_names(env)}
    assert kinds == taken


def test_a_run_that_beats_the_last_boss_is_won():
    """It was counted as lost until these runs were recorded: a finished run has
    no legal action, which read as stranded."""
    won = SAVED["toy"]["toy core won"]
    assert won[-1].action == "end: won"
    assert won[-2].reward > 50.0


def test_a_toy_run_ends_as_its_name_says():
    """A change to the fights can turn a recorded loss into a win. The run then
    needs another seed, or no lost run is recorded."""
    named = {name: lines[-1].action for name, lines in SAVED["toy"].items()
             if name.endswith((" won", " lost"))}
    assert named == {name: f"end: {name.split()[-1]}" for name in named}
    assert set(named.values()) == {"end: won", "end: lost"}


# -- whether a change is caught ---------------------------------------------

@pytest.fixture
def first_run(toy_tables, core):
    run = golden_runs.TOY[0]
    return run, SAVED["toy"][run.name]


def test_a_new_price_is_an_environment_change(first_run, toy_tables):
    run, lines = first_run
    toy_tables["Rooms"]["Shops"]["Items"]["HumanCost"] += 0.5
    drift = golden_runs.replay(run, toy_tables, lines)
    assert "after buy_human: what the policy sees" in drift.environment


def test_a_stronger_enemy_is_an_environment_change(first_run, toy_tables):
    run, lines = first_run
    for row in toy_tables["Units"]:
        if row["Class"] in ("Grunt", "Archer", "Brute"):
            row["Damage"] *= 1.05
    assert golden_runs.replay(run, toy_tables, lines).environment


def test_a_new_policy_is_not(first_run, toy_tables, monkeypatch):
    run, lines = first_run
    monkeypatch.setattr(golden_runs, "heuristic", lambda env, obs, mask: int(mask.nonzero()[0][-1]))
    drift = golden_runs.replay(run, toy_tables, lines)
    assert drift.environment is None
    assert "the heuristic takes" in drift.policy


def test_asking_the_heuristic_leaves_the_run_alone(first_run, toy_tables):
    run, lines = first_run
    assert golden_runs.replay(run, toy_tables, lines, ask_policy=False).environment is None


def test_a_line_reads_back_as_it_was_written():
    line = golden_runs.Line("end: won", -12.3456, "0a1b2c3d", 0.98, "level 3 d2 boss, gold 1.0")
    assert golden_runs.Line.parse(line.text()) == line
    bare = golden_runs.Line("buy_item_2", 1.5, "0a1b2c3d", -0.02)
    assert golden_runs.Line.parse(bare.text()) == bare
