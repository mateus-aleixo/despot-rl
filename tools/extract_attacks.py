"""Extract how each weapon and class attacks, and how long its animations last.

Writes data/extracted/attacks.json, which `sim/attacks.py` reads:

    weapons, classes   the prefab, the animation folder (`Avatar`) and the
                       attack controller (`DefaultAttack`) from Meta.json
    clips              avatar -> animation name -> its variants, each one
                       [seconds, [event times]]
    projectiles        prefab -> the projectile its attack launches
    shots              every projectile by its name, for the mutations that
                       name one (`projectileAddress`)

The clips and prefabs come from the ripped Unity project, and the projectile a
prefab launches is an Addressables reference, so the installed game's
catalog.json turns its GUID into a path. See "How attacks work" in
notes/reference-sim.md.

Usage: python tools/extract_attacks.py [catalog.json]
"""
import base64
import collections
import json
import pathlib
import re
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim.attacks import ATTACKS
from sim.data import ROOT, load_ruleset

ASSETS = ROOT / "data" / "extracted" / "ripped" / "ExportedProject" / "Assets"
CATALOG = pathlib.Path(r"C:\Program Files (x86)\Steam\steamapps\common\Despot's Game"
                       r"\Despot's Game_Data\StreamingAssets\aa\catalog.json")


def units(tables):
    """Meta.json's weapons and classes, as {name: {prefab, avatar, attack}}."""
    def entry(row, prefab):
        attack = row.get("DefaultAttack") or ""
        number = 1
        if isinstance(attack, dict):
            number = int((attack.get("Parameters") or {}).get("Number") or 1)
            attack = attack["Name"]
        return {"prefab": row.get(prefab), "avatar": row.get("Avatar"),
                "attack": attack, "number": number}
    meta = tables["Meta"]
    return ({k: entry(v, "UnitPrefab") for k, v in sorted(meta["Items"].items())
             if v.get("UnitPrefab")},
            {k: entry(v, "Prefab") for k, v in sorted(meta["Classes"].items())})


def clips(avatars):
    """Every animation of every avatar: `<avatar>-<name>(-R)(-<variant>).anim`."""
    found = collections.defaultdict(lambda: collections.defaultdict(dict))
    split = re.compile(r"^(.+?)(-R)?(?:-(\d+))?$")
    by_length = sorted(avatars, key=len, reverse=True)
    for f in (ASSETS / "Sprites").rglob("*.anim"):
        if "VFX" in f.parts:
            continue
        avatar = next((a for a in by_length if f.stem.startswith(a + "-")), None)
        if avatar is None:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        length = float(re.search(r"m_StopTime: ([0-9.eE+-]+)", text).group(1))
        events = [float(t) for t in re.findall(r"time: ([0-9.eE+-]+)\s+functionName: \w+",
                                               text.partition("m_Events:")[2])]
        name, _, variant = split.match(f.stem[len(avatar) + 1:]).groups()
        variants = found[avatar][name]
        key = int(variant or 0)
        assert key not in variants, f"two clips for {f.stem}"
        variants[key] = [round(length, 4), [round(t, 4) for t in events]]
    return {a: {n: [v[k] for k in sorted(v)] for n, v in sorted(names.items())}
            for a, names in sorted(found.items())}


def catalog_paths(path):
    """Addressables' catalog, as {asset GUID: asset path}."""
    cat = json.loads(path.read_text(encoding="utf-8"))
    ids = cat["m_InternalIds"]
    keys, buckets, entries = (base64.b64decode(cat[k]) for k in (
        "m_KeyDataString", "m_BucketDataString", "m_EntryDataString"))
    out, at = {}, 4
    for _ in range(struct.unpack_from("<i", buckets, 0)[0]):
        key, count = struct.unpack_from("<ii", buckets, at)
        first = struct.unpack_from("<i", buckets, at + 8)[0] if count else -1
        at += 8 + 4 * count
        if count and keys[key] in (0, 1):            # an ASCII or UTF-16 string
            size = struct.unpack_from("<i", keys, key + 1)[0]
            name = keys[key + 5:key + 5 + size].decode(("ascii", "utf-16-le")[keys[key]])
            out[name] = ids[struct.unpack_from("<i", entries, 4 + first * 28)[0]]
    return out


def projectiles(prefabs, paths):
    """prefab -> {name, speed, and for the eased ones `to` and `ease`, for the
    rays `ray`, how long they are held}, and the same by projectile."""
    def field(block, name):
        m = re.search(rf"^\s*{name}: (\S+)$", block, re.MULTILINE)
        return float(m.group(1)) if m else None

    shots, refs = {}, {}
    for f in ASSETS.rglob("*.prefab"):
        text = f.read_text(encoding="utf-8", errors="ignore")
        for block in text.split("--- !u!"):
            if "resetRotationOnFinish" in block:
                shot = {"name": f.stem, "speed": field(block, "speed")}
                if field(block, "easeDuration"):
                    shot.update(speed=field(block, "startSpeed"), to=field(block, "endSpeed"),
                                ease=field(block, "easeDuration"))
                if field(block, "duration"):
                    shot["ray"] = field(block, "duration")
                shots[f.stem.lower()] = shot
            m = re.search(r"projectileReference:\s*\n\s*m_AssetGUID: ?(\S+)", block)
            if m:
                refs[f.stem] = m.group(1)
    return ({p: shots[pathlib.PurePosixPath(paths[refs[p]]).stem.lower()]
             for p in sorted(prefabs) if p in refs}, dict(sorted(shots.items())))


def main():
    catalog = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else CATALOG
    weapons, classes = units(load_ruleset())
    rows = [*weapons.values(), *classes.values()]
    launched, shots = projectiles({r["prefab"] for r in rows}, catalog_paths(catalog))
    out = {
        "weapons": weapons, "classes": classes,
        "clips": clips({r["avatar"] for r in rows if r["avatar"]}),
        "projectiles": launched, "shots": shots,
    }
    ATTACKS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(weapons)} weapons, {len(classes)} classes, {len(out['clips'])} avatars "
          f"with clips, {len(out['projectiles'])} prefabs with a projectile")
    missing = sorted({r["avatar"] for r in rows if r["avatar"]} - set(out["clips"]))
    print("avatars without clips:", ", ".join(missing) or "none")


if __name__ == "__main__":
    main()
