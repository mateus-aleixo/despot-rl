"""Load Despot's Game's balance data the way the game itself does.

The game keeps its tables in layers: a `Common` set, then a per-mode set, then a
per-chip set, then an optional `WithoutFood` variant. Each entry in
`metadata.json` is `LogicalName -> path[?mergeStrategy]`, and later layers merge
onto earlier ones. This module reproduces that resolution so a ruleset here is
the same ruleset the game would build.

Unimplemented merge strategies raise rather than silently returning a
half-merged table: a wrong number here would be invisible and would poison every
downstream calibration.
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
JSON_ROOT = ROOT / "data" / "extracted" / "json"
MAIN = JSON_ROOT / "EncryptedMainGroup"
METADATA = ROOT / "data" / "extracted" / "gamedata" / "metadata.txt"
# The server's copy of the main group, which is what the game plays
# (`tools/decrypt_client_data.py`, notes/reference-sim.md "The live data,
# found"). It carries its own metadata.json; files it does not hold come from
# the install's extraction.
LIVE_MAIN = ROOT / "data" / "extracted" / "live" / "json" / "EncryptedMainGroup"
LIVE_METADATA = LIVE_MAIN / "metadata.json"


class MergeNotImplemented(NotImplementedError):
    """Raised for a merge strategy this loader does not reproduce yet."""


# --------------------------------------------------------------------------
# merge strategies
# --------------------------------------------------------------------------

def _merge_default(base: Any, over: Any) -> Any:
    """Newtonsoft's JObject.Merge: recurse into objects, replace anything else."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _merge_default(out[k], v) if k in out else v
        return out
    return over


def _merge_replace(base: Any, over: Any) -> Any:
    return over


REMOVE_KEY = "__remove"


def _merge_keyed(base: Any, over: Any, key, label: str) -> Any:
    """Overlay two lists of objects by a key function, honouring `__remove`.

    `__remove` appears 134 times across the shipped override files, so it is a
    general part of the merge pipeline, not a quirk of one table.
    """
    if not (isinstance(base, list) and isinstance(over, list)):
        raise MergeNotImplemented(
            f"{label} needs two lists, got {type(base).__name__}/{type(over).__name__}")
    out: dict = {key(row): dict(row) for row in base}
    for row in over:
        k = key(row)
        if row.get(REMOVE_KEY):
            out.pop(k, None)
            continue
        out[k] = _merge_default(out[k], row) if k in out else dict(row)
    return list(out.values())


def _merge_by_id(base: Any, over: Any) -> Any:
    """Both sides are lists of objects with an `ID`; overlay by that key."""
    return _merge_keyed(base, over, lambda r: r.get("ID"), "mergeByID")


def _merge_by_mutation_and_level(base: Any, over: Any) -> Any:
    """Overlay MutationsByLevel rows by (Mutation, Level).

    Verified: the lambda references exactly the string literals "Mutation" and
    "Level" and builds a dictionary keyed by them.
    """
    return _merge_keyed(base, over, lambda r: (r.get("Mutation"), r.get("Level")),
                        "mergeByMutationAndLevel")


# The grid key that mergeGrid pulls out and merges separately, verified from the
# lambda: it takes the "CombinedMutations" property off both sides, Removes it,
# merges what is left normally, then merges that key on its own.
GRID_SPECIAL_KEY = "CombinedMutations"


def _merge_grid(base: Any, over: Any) -> Any:
    if not (isinstance(base, dict) and isinstance(over, dict)):
        raise MergeNotImplemented("mergeGrid needs two objects")
    b_special = base.get(GRID_SPECIAL_KEY)
    o_special = over.get(GRID_SPECIAL_KEY)
    b_rest = {k: v for k, v in base.items() if k != GRID_SPECIAL_KEY}
    o_rest = {k: v for k, v in over.items() if k != GRID_SPECIAL_KEY}

    out = _merge_default(b_rest, o_rest)
    if o_special is None:
        if b_special is not None:
            out[GRID_SPECIAL_KEY] = b_special
    elif b_special is None:
        out[GRID_SPECIAL_KEY] = o_special
    else:
        # CombinedMutations rows carry an ID (10000+), so they key by it.
        out[GRID_SPECIAL_KEY] = _merge_by_id(b_special, o_special)
    return out


MERGERS = {
    None: _merge_default,
    "replace": _merge_replace,
    "mergeByID": _merge_by_id,
    "mergeByMutationAndLevel": _merge_by_mutation_and_level,
    "mergeGrid": _merge_grid,
}

# Strategies the game has that are not reproduced yet. Named explicitly so the
# error says which one, instead of falling through to the default merge.
UNIMPLEMENTED = {"remover", "cloner"}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _read(path: str, root: pathlib.Path = MAIN,
          fallback: pathlib.Path | None = None) -> Any:
    p = root / path
    if not p.exists() and fallback is not None:
        p = fallback / path
    if not p.exists():
        raise FileNotFoundError(f"{p} (did tools/split_gamedata.py run?)")
    if p.suffix.lower() == ".csv":
        return p.read_text(encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def _layers(metadata: dict, mode: str, chip: str, without_food: bool) -> list[dict]:
    """The file maps to apply, in the order the game applies them."""
    modes = metadata["Modes"]
    out = [modes["Common"], modes[mode]]
    chips = modes[mode].get("Chips", {})
    if chip in chips:
        out.append(chips[chip])
        if without_food and "WithoutFood" in chips[chip]:
            out.append(chips[chip]["WithoutFood"])
    elif chip is not None:
        raise KeyError(f"chip {chip!r} not in mode {mode!r}; have {sorted(chips)}")
    return out


def load_ruleset(mode: str = "Default", chip: str = "default", without_food: bool = False,
                 strict: bool = True, source: str = "live") -> dict[str, Any]:
    """Resolve one ruleset into `logical name -> parsed table`.

    With `strict`, a merge strategy this loader does not implement raises. Turn
    it off only to inspect partial data, never to produce numbers.

    `source` picks the data: `"live"` (the default since the batch 2 boundary),
    the server's copy, which is what the game plays with
    (`tools/decrypt_client_data.py`), or `"install"`, the tables extracted from
    the game's install, which every number before the boundary was measured on.
    """
    if source == "live":
        if not LIVE_METADATA.exists():
            raise FileNotFoundError(f"{LIVE_METADATA} (did tools/decrypt_client_data.py run?)")
        metadata = json.loads(LIVE_METADATA.read_text(encoding="utf-8"))
        root, fallback = LIVE_MAIN, MAIN
    elif source == "install":
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        root, fallback = MAIN, None
    else:
        raise ValueError(f"source {source!r}: 'install' or 'live'")
    tables: dict[str, Any] = {}
    for layer in _layers(metadata, mode, chip, without_food):
        for section in ("Files", "CSV"):
            for name, spec in layer.get(section, {}).items():
                path, _, strategy = spec.partition("?")
                strategy = strategy or None
                data = _read(path) if source == "install" else _read(path, root, fallback)
                if name not in tables:
                    tables[name] = data
                    continue
                if strategy in UNIMPLEMENTED:
                    if strict:
                        raise MergeNotImplemented(
                            f"{name}: strategy {strategy!r} for {path} is not implemented")
                    continue
                merger = MERGERS.get(strategy)
                if merger is None:
                    raise MergeNotImplemented(f"{name}: unknown merge strategy {strategy!r}")
                tables[name] = merger(tables[name], data)
    return tables


# --------------------------------------------------------------------------
# room layouts
# --------------------------------------------------------------------------

@dataclass
class RoomLayout:
    """One layout block from RoomLayouts.csv.

    `grid` is row-major, each cell the raw token: '' empty, 'p' player zone,
    'p:N' a numbered player corner, 's' the shop/door marker, 'e1'/'e2' enemy
    zones. `tags` are the trailing header codes (a6, b6, f3, ...).
    """
    id: int | str
    type: int
    tags: list[str]
    grid: list[list[str]] = field(default_factory=list)
    # Blank rows above the first one. They are part of the room.
    top: int = 0
    _places: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def size(self) -> tuple[int, int]:
        return len(self.grid), max((len(r) for r in self.grid), default=0)

    def cells(self, token: str) -> list[tuple[int, int]]:
        return [(r, c) for r, row in enumerate(self.grid)
                for c, v in enumerate(row) if v == token]

    def zone(self, prefix: str) -> list[tuple[int, int]]:
        """Cells whose token is `prefix` or starts with `prefix:`."""
        return [(r, c) for r, row in enumerate(self.grid)
                for c, v in enumerate(row) if v == prefix or v.startswith(prefix + ":")]

    def places(self, zone: str, size: int) -> list[tuple[tuple[int, int], frozenset[int]]]:
        """Where a zone holds units of `size` (`RoomLayouts.CreateZones`): the
        zone cut into `size` x `size` blocks in reading order, each as its top
        left cell and the sub-zones its cells are in. A token `e1.3` is
        sub-zone 3 of `e1`, and a plain `e1` sub-zone 0. Only a block's first
        cell has to be free of earlier blocks, as in the game."""
        key = zone, size
        if key not in self._places:
            subs = {}
            for r, row in enumerate(self.grid):
                for c, v in enumerate(row):
                    for part in v.split(":"):
                        name, _, sub = part.partition(".")
                        if name == zone and (not sub or sub.isdigit()):
                            subs[r, c] = int(sub or 0)
            out, used = [], set()
            for r, c in subs:
                block = [(r + i, c + j) for i in range(size) for j in range(size)]
                if (r, c) not in used and all(b in subs for b in block):
                    used.update(block)
                    out.append(((r, c), frozenset(subs[b] for b in block)))
            self._places[key] = out
        return self._places[key]


# The caches here go by the `id` of what they were built from, which another
# object can take over once that one is gone. So each keeps it next to the result.
_LAYOUT_CACHE: dict[int, tuple[str, list]] = {}


def parse_room_layouts(text: str) -> list[RoomLayout]:
    """Memoised: the CSV is fixed per ruleset and was being re-parsed per fight."""
    key = id(text)
    hit = _LAYOUT_CACHE.get(key)
    if hit is None:
        hit = _LAYOUT_CACHE[key] = text, _parse_room_layouts(text)
    return hit[1]


def _parse_room_layouts(text: str) -> list[RoomLayout]:
    """Split the CSV into layout blocks. A block starts at an `id,N,type,T` row.

    `RoomLayouts.csv` numbers its blocks; `SpecialRoomLayouts.csv` names them
    (`sci-quest`, `sci-quest-extra`, ...), so a name that is not a number is
    kept as the id.
    """
    rows = list(csv.reader(io.StringIO(text)))
    layouts: list[RoomLayout] = []
    current: RoomLayout | None = None
    for row in rows:
        if row and row[0] == "id":
            tags = [c.strip() for c in row[4:] if c.strip()]
            ident = row[1].strip()
            current = RoomLayout(id=int(ident) if ident.lstrip("-").isdigit() else ident,
                                 type=int(row[3] or 0), tags=tags)
            layouts.append(current)
        elif current is not None:
            if row and row[0].startswith("-"):
                current = None          # the line that ends a block
                continue
            if not any(c.strip() for c in row):
                if not current.grid:
                    current.top += 1
                continue
            current.grid.append([c.strip() for c in row])
    return layouts


# --------------------------------------------------------------------------
# convenience views
# --------------------------------------------------------------------------

def units_by_class(tables: dict[str, Any]) -> dict[str, dict[int, dict]]:
    """`Units` keyed as class -> level -> row."""
    out: dict[str, dict[int, dict]] = {}
    for row in tables["Units"]:
        out.setdefault(row["Class"], {})[row["Level"]] = row
    return out


_ITEM_CACHE: dict[int, tuple[list, dict[str, dict]]] = {}


def items_by_name(tables: dict[str, Any]) -> dict[str, dict]:
    """Memoised: the run layer asks for an item's Cost once per shop slot per
    step, and this was rebuilding all 56 rows each time."""
    items = tables["Items"]
    hit = _ITEM_CACHE.get(id(items))
    if hit is None:
        hit = _ITEM_CACHE[id(items)] = items, {row["Name"]: row for row in items}
    return hit[1]


_QUALITY_CACHE: dict[int, tuple[list, dict[int, list[str]]]] = {}


def giveable_items(tables: dict[str, Any]) -> list[str]:
    """Items the game is willing to hand out, in `Items.json` order.

    `M_Item.neverGiven` comes from `Meta.Items[name].NeverGiven`, and it is
    true for exactly six rows: plant-leaf, leaflet, cube-part, comic-book,
    rat-flute and mik-helmet. All six carry 0 Damage, 0 Health and 0 Power, so
    they are worse than an empty hand -- they only exist as quest props.
    """
    props = never_given(tables)
    return [row["Name"] for row in tables["Items"] if row["Name"] not in props]


_PROPS_CACHE: dict[int, tuple[dict, frozenset[str]]] = {}


def never_given(tables: dict[str, Any]) -> frozenset[str]:
    """The quest props, the items `giveable_items` leaves out."""
    meta = tables.get("Meta") or {}
    hit = _PROPS_CACHE.get(id(meta))
    if hit is None:
        hit = _PROPS_CACHE[id(meta)] = meta, frozenset(
            name for name, row in (meta.get("Items") or {}).items()
            if (row or {}).get("NeverGiven"))
    return hit[1]


def items_by_quality(tables: dict[str, Any]) -> dict[int, list[str]]:
    """The shop's draw pools: `Items.Quality` -> item names, sorted.

    `C_ItemShop.Roll` picks a quality from `M_ItemData.templatesByQuality`'s
    keys and then an item from that quality's list, so the two draws are
    separate and this is the second one's pool.
    """
    key = id(tables["Items"])
    hit = _QUALITY_CACHE.get(key)
    if hit is not None:
        return hit[1]
    rows = {row["Name"]: row for row in tables["Items"]}
    out: dict[int, list[str]] = {}
    for name in giveable_items(tables):
        out.setdefault(int(rows[name].get("Quality") or 1), []).append(name)
    for names in out.values():
        names.sort()
    _QUALITY_CACHE[key] = tables["Items"], out
    return out


def skills_by_id(tables: dict[str, Any]) -> dict[int, dict]:
    return {row["ID"]: row for row in tables["Skills"]}


