"""How each weapon and class attacks: whether its attack flies, how fast, and
how long the animations of its attack and of its skills last.

The game keeps none of it in the balance tables. `Meta.json` names the prefab,
the animation folder and the attack controller; the clip lengths and the
projectile speeds are in the Unity project. `tools/extract_attacks.py` puts it
all in data/extracted/attacks.json, which is read here. See "How attacks work"
in notes/reference-sim.md.

Without the game's data (the tests that run on a bare checkout) every unit has
the assumed pair of lengths and its Range decides whether its attack flies.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache, lru_cache

from .assumptions import DEFAULT
from .data import METADATA, ROOT

ATTACKS = ROOT / "data" / "extracted" / "attacks.json"

# What an attack does once its first animation is over, matching core/src/lib.rs.
#   HIT     hits the target
#   FLY     launches a projectile at it
#   NEAR    hits a target within NEAR_REACH plus the bodies, else launches
#   SHOVE   hits and pushes the target and its side's units around it
#   BURST   the unit dies as it starts the attack, which does nothing more
HIT, FLY, NEAR, SHOVE, BURST = range(5)

# `DefaultAttack` in Meta.json -> the above. A ray (`Channeling`, `Burn`) hits
# as it ends, and the flames of `ParticleSystem` do not move.
CONTROLLERS = {
    "": HIT, "Default": HIT, "Ranged": FLY, "RangedWithFallback": NEAR, "MultiShot": FLY,
    "Alternating": FLY, "Channeling": HIT, "Burn": HIT, "ParticleSystem": HIT,
    "Knockback": SHOVE, "Burst": BURST,
}

# `C_RangedWithFallbackAttack`'s reach for the blow, and what `C_KnockbackAttack`
# does to the units around its target: centre to centre, without the bodies.
NEAR_REACH = 16.0
SHOVE_RADIUS = 24.0
SHOVE_PUSH = 200.0, -150.0

# The two animations of a skill, where they are not "cast" and "cast-recovery"
# (`IAnimationProvider.animationName` of each controller).
SKILL_CLIPS = {
    "Heal": ("heal", "heal-recovery"),
    "Mage": ("bolt", "bolt-recovery"),
    "Tank": ("taunt", "taunt-recovery"),
    "Bomb": ("attack", "recovery"),
    "Scientist": ("summon", None),
    "Cultist": ("summon-in", "summon-in-recovery"),
    "SkeletonHandToss": ("toss", "toss-recovery"),
    "Toss": ("toss", "toss-recovery"),
    "BlinkAway": ("blink", "blink-recovery"),
    "MushroomBlink": ("blink", "blink-recovery"),
    "Blurp": ("blurp", "blurp-recovery"),
    "Clap": ("clap", "clap-recovery"),
    "DespotClap": ("clap", "clap-recovery"),
    "HealBotDrain": ("refill", "cast-recovery"),
    "SciCast": ("cast-buff", "cast-buff-recovery"),
    "Novicator": ("dissolve", "cast-recovery"),
    "Swoop": ("swoop-in", "swoop-out"),
    "CollectLeeches": ("consume", "consume-recovery"),
    "Devour": ("grab-start", "grab-end"),
    "Dash": ("dash", None),
    "Charge": ("charge-in", "charge-out"),
    "DespotCharge": ("charge", None),
    "Panic": ("fear-taunt", None),
    "Juggernaut": ("fury", "fury-recovery"),
}
# A thrown unit's clips where the game has no prefab: "fly-in" and "fly-out",
# seconds, and when in the second it touches the ground (`flight_clips`).
FLIGHT = 0.0, 0.8235, 0.1765
# `V_TossPoint`: where a thrower holds the unit, from its own place, to the side
# it faces and up. Every human's is the same.
TOSS_HAND, TOSS_HANDS = (10.0, 8.0), {"claw": (34.0, 24.0)}
# A chain lightning's ray, in seconds, and the speed of a ball of fire, where the
# game's data is missing.
LIGHTNING_RAY, FIREBALL_SPEED = 1.0, 250.0
# `DEFAULT_*_ANIMATION_FALLBACK`: what plays when a unit has no such clip.
FALLBACK = {"attack": "cast", "recovery": "cast-recovery",
            "cast": "attack", "cast-recovery": "recovery"}


@dataclass(frozen=True)
class Attack:
    """A weapon's or a class's attack. The default one belongs to units the
    game has no prefab for: its Range decides and the lengths are assumed."""
    kind: int | None = None
    # (first, second) animation, seconds, one pair per variant. Empty: assumed.
    clips: tuple[tuple[float, float], ...] = ()
    # The projectile's speed and, for one that slows down, the speed it ends
    # at and how long it takes to get there.
    speed: float = DEFAULT.projectile_speed
    end_speed: float = 0.0
    ease: float = 0.0
    # Seconds from a ray's start to its hit, part of the first animation; 0 for
    # an attack that is no ray.
    ray: float = 0.0
    avatar: str | None = None


@lru_cache(maxsize=1)
def _extracted() -> dict | None:
    if ATTACKS.exists():
        return json.loads(ATTACKS.read_text(encoding="utf-8"))
    if METADATA.exists():
        raise FileNotFoundError(f"{ATTACKS} is missing; run tools/extract_attacks.py")
    return None


def _variants(avatar: str | None, name: str | None) -> list:
    """The clips an avatar plays for a name: [[seconds, [event times]], ...]."""
    clips = _extracted()["clips"].get(avatar) or {}
    return clips.get(name) or clips.get(FALLBACK.get(name)) or []


def _pairs(first: list, second: list) -> tuple[tuple[float, float], ...]:
    """Each variant with the recovery of the same number. A unit without the
    clip waits for nothing."""
    return tuple((round(a, 4), round(second[min(i, len(second) - 1)], 4) if second else 0.0)
                 for i, a in enumerate(first or [0.0]))


def skill_clips(avatar: str | None, skill: str) -> tuple[tuple[float, float], ...]:
    """The lengths of a skill's two animations on one unit, or () where they
    are assumed."""
    if avatar is None:
        return ()
    first, second = SKILL_CLIPS.get(skill, ("cast", "cast-recovery"))
    start = _variants(avatar, first) or _variants(avatar, "cast")
    end = second and (_variants(avatar, second) or _variants(avatar, "cast-recovery"))
    return _pairs([c[0] for c in start], [c[0] for c in end or []])


def clip_length(avatar: str | None, name: str) -> float:
    """Seconds one clip of a unit lasts, 0 where there is none."""
    clips = _variants(avatar, name) if avatar is not None else []
    return round(clips[0][0], 4) if clips else 0.0


def first_event(avatar: str | None, name: str) -> float:
    """When in a clip its first event comes, 0 where there is none."""
    clips = _variants(avatar, name) if avatar is not None else []
    return round(clips[0][1][0], 4) if clips and clips[0][1] else 0.0


@cache
def flight_clips(avatar: str | None) -> tuple[float, float, float]:
    """What a unit plays when it is thrown: the seconds of "fly-in" and "fly-out",
    0 for a clip it lacks, and when in the second it touches the ground, -1 if no
    event says so. The Zombies' clips are called "knockback-fly-in" and so on."""
    if avatar is None:
        return FLIGHT
    into, out = (_variants(avatar, name) or _variants(avatar, "knockback-" + name)
                 or [[0.0, []]] for name in ("fly-in", "fly-out"))
    events = out[0][1]
    return round(into[0][0], 4), round(out[0][0], 4), round(events[0], 4) if events else -1.0


@cache
def spawn_time(cls: str) -> float:
    """Seconds a summoned unit takes to appear, at a cast speed of 1.

    `V_UnitAnimator.PlaySpawn`: the clip "spawn", which is "resurrection" for a
    Zombie, or "attack" for a unit that has neither; the Rat has no clip at all
    and is there at once. The MegaNovice has three attacks and the game picks
    one at random; the first of them stands for all three here (0.36 s against
    0.29 and 0.40), which spares a random draw.
    """
    data = _extracted()
    row = data and data["classes"].get(cls)
    if not row or not row["avatar"]:
        return DEFAULT.spawn_anim_s
    avatar = row["avatar"]
    clips = (_variants(avatar, "resurrection" if cls == "Zombie" else "spawn")
             or _variants(avatar, "attack"))
    return round(clips[0][0], 4) if clips else 0.0


def lightning_ray() -> float:
    """Seconds the ray of a chain lightning lasts (`mutations`, ChainLightning)."""
    data = _extracted()
    return data["shots"]["chain-lightning"]["ray"] if data else LIGHTNING_RAY


def fireball_speed() -> float:
    """How fast the ball of Fireball (`C_FireballSkill.ProjectileAddress`) flies."""
    data = _extracted()
    return data["shots"]["fireball"]["speed"] if data else FIREBALL_SPEED


def swapped_attack(attack: Attack, controller: str, projectile: str | None) -> Attack:
    """A unit's attack once a mutation gives it another controller and names the
    projectile (`mutations.swap_attack`). The unit plays the clips it has."""
    data = _extracted()
    if data is None or attack.avatar is None:
        return Attack(kind=CONTROLLERS[controller])
    shot = data["shots"][projectile] if projectile else {}
    clips = _pairs([c[0] + shot.get("ray", 0.0) for c in _variants(attack.avatar, "attack")],
                   [c[0] for c in _variants(attack.avatar, "recovery")])
    return Attack(kind=CONTROLLERS[controller], clips=clips, avatar=attack.avatar,
                  speed=shot.get("speed") or DEFAULT.projectile_speed,
                  end_speed=shot.get("to", 0.0), ease=shot.get("ease", 0.0),
                  ray=shot.get("ray", 0.0))


@cache
def plain_clips(attack: Attack) -> tuple[tuple[float, float], ...]:
    """The animations of a unit that strikes a plain blow in place of its attack."""
    return swapped_attack(attack, "", None).clips


@cache
def attack_of(weapon: str | None, cls: str) -> Attack:
    """How a class attacks, or the human holding a weapon with a prefab of its
    own."""
    data = _extracted()
    if data is None:
        return Attack()
    row = data["weapons"].get(weapon) or data["classes"].get(cls)
    if row is None or not row["avatar"]:
        return Attack()
    avatar, controller = row["avatar"], row["attack"]
    kind = CONTROLLERS[controller]
    shot = data["projectiles"].get(row["prefab"]) or {}
    swing, recovery = _variants(avatar, "attack"), _variants(avatar, "recovery")
    first = [c[0] for c in swing]
    second = [c[0] for c in recovery]
    if controller == "MultiShot":
        # The shots leave on the clip's events and only the last one carries
        # the damage, so the attack lands there and the rest is recovery.
        last = [c[1][row["number"] - 1] for c in swing]
        second = [c[0] - at + second[0] for c, at in zip(swing, last)]
        first = last
    elif controller == "Alternating":
        # The attack, then "attack-parts", which plays twice and lands its
        # damage with the last of its events, in the second of the two.
        parts, events = _variants(avatar, "attack-parts")[0]
        second = [parts - events[-1] + second[0]]
        first = [first[0] + parts + events[-1]]
    elif "ray" in shot:
        first = [a + shot["ray"] for a in first]
    return Attack(kind=kind, clips=_pairs(first, second), avatar=avatar,
                  speed=shot.get("speed") or DEFAULT.projectile_speed,
                  end_speed=shot.get("to", 0.0), ease=shot.get("ease", 0.0),
                  ray=shot.get("ray", 0.0))
