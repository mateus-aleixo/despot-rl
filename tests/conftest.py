"""Shared fixtures.

Most of the simulator reads the game's balance tables, which are extracted from
a local copy of the game into data/ and never committed. The suite is split on
that line: everything checkable without the tables runs anywhere, CI included,
and the tests that need them skip when data/ is empty. The tests that need a
whole game and not that one play the made-up one of toy_game.py.
"""
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
# tools/ is a folder of scripts, not a package; the Rijndael tests import from it.
sys.path.insert(0, str(ROOT / "tools"))

# The install's tables, and the server's that the simulator plays with.
HAS_DATA = all((ROOT / "data" / "extracted" / name).exists() for name in (
    "gamedata/metadata.txt", "live/json/EncryptedMainGroup/metadata.json"))


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_data: needs the extracted game tables in data/ (skips without them)")


def pytest_collection_modifyitems(config, items):
    if HAS_DATA:
        return
    skip = pytest.mark.skip(reason="needs the extracted game tables in data/; see the README's Data section")
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def core():
    """The Rust core, or a skip when it has not been built.

    CI sets DESPOT_REQUIRE_CORE so that a missing build fails the run instead,
    and the parity tests cannot pass by not running.
    """
    from sim import fast
    try:
        return fast.load()
    except fast.CoreUnavailable as exc:
        if os.environ.get("DESPOT_REQUIRE_CORE"):
            pytest.fail(str(exc))
        pytest.skip(str(exc))


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory):
    return tmp_path_factory.mktemp("toy") / "game"


@pytest.fixture
def toy_tables(toy_root):
    """The made-up game's tables, with the simulator reading its files."""
    import toy_game
    from sim.data import load_ruleset
    with toy_game.installed(toy_root):
        yield load_ruleset(strict=True, source="install")
