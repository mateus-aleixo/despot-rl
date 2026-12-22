"""Fingerprint the extracted game data, to notice when any of it changes.

    python tools/fingerprint_data.py            # what differs from tests/fingerprints.json
    python tools/fingerprint_data.py --write    # accept the data as it is now

Every number in this project was measured on one copy of the game's tables. If
the extraction starts to read them differently, or the game is updated, the
simulator still runs and the agent trains against another game. So
`tests/fingerprints.json` holds a short hash of every row the simulator reads,
and `tests/test_shipped_tables.py` compares them with the data on disk and names
the rows that changed. The numbers themselves stay out of it, since the game's
data is never committed.

A row counts as changed when a value in it does. The order of its columns does
not matter, and neither does writing 1 as 1.0. The order of the rows does, since
the simulator draws from the tables in that order.

The live tables are kept as what differs from the install's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim import attacks, battle, quests  # noqa: E402
from sim.data import LIVE_METADATA, load_ruleset  # noqa: E402

SAVED = ROOT / "tests" / "fingerprints.json"

# What names a row of each table. Rows with the same name are hashed together.
NAMED_BY = {
    "Units": ("Class", "Level"),
    "Items": ("Name",),
    "ItemShopData": ("Level",),
    "ClassSkills": ("Name", "Level"),
    "Skills": ("ID",),
    "SimpleMutations": ("ID",),
    "MutationUnlockConditions": ("Name",),
    "Dialogs": ("title",),
    "Squads": ("name",),
    "Consumables": ("ID",),
    "Levels": ("ID",),
    "MutationsByLevel": ("Level",),
    "EnemyPacks": ("ID",),
    "LayoutsByPack": ("Pack",),
    "PacksByStyle": ("Pack",),
    "ConsumablesByLevel": ("Level",),
}
ORDER = "(order of the rows)"


def plain(value: Any) -> Any:
    """`value` with whole floats as integers, so that 1.0 and 1 hash alike."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def digest(value: Any) -> str:
    text = json.dumps(plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def of_rows(rows: list[dict], columns: tuple[str, ...]) -> dict[str, str]:
    """One hash per name, and one for the order the names come in."""
    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(" ".join(str(plain(row.get(c))) for c in columns), []).append(row)
    out = {name: digest(group) for name, group in groups.items()}
    out[ORDER] = digest([[row.get(c) for c in columns] for row in rows])
    return out


def of_table(name: str, table: Any) -> dict[str, str]:
    if name in NAMED_BY:
        return of_rows(table, NAMED_BY[name])
    if isinstance(table, dict):
        return {key: digest(value) for key, value in table.items()}
    return {"(all of it)": digest(table)}


def of_folder(folder: pathlib.Path) -> dict[str, str]:
    return {p.stem: digest(json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(folder.glob("*.json"))}


def of_ruleset(source: str) -> dict[str, dict[str, str]]:
    return {name: of_table(name, table)
            for name, table in sorted(load_ruleset(source=source).items())}


def install() -> dict[str, dict[str, str]]:
    """The tables of the install, and the files that go with either ruleset."""
    out = of_ruleset("install")
    for part, entries in json.loads(attacks.ATTACKS.read_text(encoding="utf-8")).items():
        out[f"attacks.json {part}"] = of_table(part, entries)
    out["behaviour trees"] = of_folder(battle.BT_DIR)
    out["quest dialogue trees"] = of_folder(quests.TREES)
    return out


def has_live() -> bool:
    return LIVE_METADATA.exists()


def saved(source: str) -> dict[str, dict[str, str]]:
    """The committed fingerprints of one source, the live ones filled out with
    the rows they share with the install."""
    data = json.loads(SAVED.read_text(encoding="utf-8"))
    if source == "install":
        return data["install"]
    out = {}
    for name in data["tables"]:
        rows = {**data["install"].get(name, {}), **data["live"].get(name, {})}
        out[name] = {key: value for key, value in rows.items() if value is not None}
    return out


def differences(want: dict, have: dict) -> list[str]:
    """One line per row of `have` that is not as in `want`."""
    out = []
    for name in sorted(set(want) | set(have)):
        a, b = want.get(name, {}), have.get(name, {})
        for word, keys in (("changed", [k for k in a if k in b and a[k] != b[k]]),
                           ("gone", [k for k in a if k not in b]),
                           ("new", [k for k in b if k not in a])):
            out += [f"{name}: {key} {word}" for key in keys]
    return out


def write() -> None:
    if not has_live():
        sys.exit("the live tables are not here (tools/decrypt_client_data.py): both are needed")
    base, live = install(), of_ruleset("live")
    changed = {}
    for name, rows in live.items():
        was = base.get(name, {})
        diff = {k: v for k, v in rows.items() if was.get(k) != v}
        diff.update({k: None for k in was if k not in rows})
        if diff:
            changed[name] = diff
    SAVED.write_text(json.dumps({"tables": sorted(live), "install": base, "live": changed},
                                indent=1, ensure_ascii=False) + "\n",
                     encoding="utf-8", newline="\n")
    print(f"{SAVED.relative_to(ROOT)}: {sum(map(len, base.values()))} hashes of the install, "
          f"{sum(map(len, changed.values()))} live ones that differ")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="save the data's fingerprints as they are")
    if ap.parse_args().write:
        write()
        return
    lines = [f"install, {line}" for line in differences(saved("install"), install())]
    if has_live():
        lines += [f"live, {line}" for line in differences(saved("live"), of_ruleset("live"))]
    print("\n".join(lines) or "nothing changed")
    sys.exit(bool(lines))


if __name__ == "__main__":
    main()
