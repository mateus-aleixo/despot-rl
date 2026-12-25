"""Gymnasium environment over the run layer.

This is the high level of the hierarchy: the policy decides where to move, what
to buy and which mutation to take. Battles are resolved inside `RunState.apply`,
with unit placement delegated to whatever placement policy is installed (the low
level, see `rl/placement.py`). There is no `feed`: moving feeds the team when
the larder covers it, so food is the price of a room rather than a decision.

The action space is fixed and masked rather than variable-length. A move is a
**direction** -- north, south, east, west -- because the map is generated per
level from that level's own room count (`sim/mapgen.py`), so room ids are not
stable across levels and a per-room action index would mean a different room on
every one of them. A teleport is one action per **portal slot**: the level's
portals in the order they came onto the map, so slot 2 is the same room for the
rest of the level, and the slot the squad stands in is never legal.
`action_mask()` marks which moves are
currently legal, and stepping an illegal action is a no-op with a small penalty
rather than an exception, so a policy that has not learned masking yet still
trains.

The shop is one action per slot for the same reason: slot 3 is always slot 3,
so "the expensive one" is learnable, where a single `buy_item` could only ever
mean "an item". The food shop is one action per pack on the same argument: the
packs are fixed at [7, 2] ... [250, 55], so pack 4 always means the 250-food
one. Who receives the item is not in the action space -- that is a
second choice on top of a choice, the same shape as placement -- so `RunState`
picks, among the humans holding nothing, the one who gains the most Power by
it, and puts it in the stash when there is none. See `best_item_target`. What
waits in the stash is handed to the next human with free hands without an
action; `sell_item_0` sells the dearest item there, `sell_item_1` the next.
"""
from __future__ import annotations

import contextlib

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # the env is usable without gymnasium installed
    gym = None
    spaces = None

from sim.data import load_ruleset
from sim.dialogs import MAX_CHOICES as DIALOG_CHOICES
from sim.dialogs import decision_nodes, pool as dialog_pool
from sim.mapgen import portals_count, secret_room_count
from sim.quests import QUEST_ENUM, decision_nodes as quest_decision_nodes, quest_spec, shortlist
from sim.run import (CONSUMABLE_FAMILIES, CONSUMABLE_SHELF, CONSUMABLE_SLOTS,
                     EXPLORED, MAX_UNIT_LEVEL, UNEXPLORED, UNKNOWN, RunState,
                     consumable_family, squad_names)

# The widest shop is `max(ItemShopData.Quantity)` = 7 slots, at shop level 5.
# Checked against the table in `__init__` rather than trusted.
SHOP_SLOTS = 7

# `Rooms.Shops.Food.Packs` holds five [food, gold] pairs. Also checked in
# `__init__`, for the same reason.
FOOD_PACKS = 5

# A mutation shop shows `MUTATION_SHOP["ShowCount"]` mutations and lets the run
# take `BuyCount` of them. One action per slot, for the same reason the item
# shop has one per slot. Three on a generated level and four in a secret room's
# shop, so four slots; this was ten while the shelf was `m1`'s.
MUTATION_SLOTS = 4

# The items in the stash that can be seen and sold one by one, the dearest
# first. A run of the heuristic held 2.5 on average and 23 at the most; one that
# does not fit shows once a dearer one is sold.
STASH_SLOTS = 8

# Fixed action layout: room moves first, then the non-move actions.
NON_MOVE_ACTIONS = (tuple(f"buy_item_{i}" for i in range(SHOP_SLOTS))
                    + tuple(f"buy_food_{i}" for i in range(FOOD_PACKS))
                    + tuple(f"buy_mutation_{i}" for i in range(MUTATION_SLOTS))
                    + ("reroll", "upgrade_shop", "buy_human",
                       "take_mutation", "sacrifice",
                       "reroll_mutations", "descend")
                    + tuple(f"take_consumable_{i}" for i in range(CONSUMABLE_SHELF))
                    + tuple(f"use_consumable_{i}" for i in range(CONSUMABLE_SLOTS))
                    + tuple(f"sell_consumable_{i}" for i in range(CONSUMABLE_SLOTS))
                    + tuple(f"sell_item_{i}" for i in range(STASH_SLOTS))
                    + tuple(f"choose_{i}" for i in range(DIALOG_CHOICES)))
ROOM_KINDS = ("start", "fight", "boss", "item_shop", "food_shop", "mutation",
              "mutation_shop", "talent_shop", "empty", "quest", "quest_extra")

# The quest names, for the one-hot of the level's quest, and the statuses a
# quest passes through (`QuestStatus` Uninitialized, Accepted, Acquired,
# Finished); anything else reads as none of them.
QUEST_NAMES = tuple(sorted(QUEST_ENUM, key=QUEST_ENUM.get))
QUEST_STATUSES = (0, 1, 4, 8)

# A move is a direction, not a room: (row, col) deltas.
MOVES = (("north", (-1, 0)), ("south", (1, 0)),
         ("west", (0, -1)), ("east", (0, 1)))

# One teleport action per portal on the level. `ChoosePortals` places
# `portalsCount = num / 7 + 1` and then one more in the middle, so a Default
# level holds at most `MaxRooms / 7 + 2`: four at 18 rooms. A secret room is a
# portal of its own on top (level 7, and the SecretRoom quest's level), which
# makes five. Checked against the level rows in `__init__` rather than trusted.
TELEPORT_SLOTS = 5
MOVE_NAMES = tuple(name for name, _ in MOVES) + tuple(
    f"teleport_{i}" for i in range(TELEPORT_SLOTS))

# Player classes, for the squad-composition part of the observation.
PLAYER_CLASSES = ("Warrior", "Tank", "Shooter", "Thrower", "Medic", "Mage",
                  "Monk", "Scientist", "Dodger", "Cultist", "Plant")


class DespotRunEnv(gym.Env if gym is not None else object):
    """One run per episode."""

    metadata = {"render_modes": []}

    def __init__(self, tables: dict | None = None, seed: int = 0,
                 max_steps: int = 1000, placement_policy=None,
                 fast_core: bool = False, shaping: str = "none",
                 step_cost: float = 0.02, gamma: float = 0.99,
                 level_reward: str = "flat",
                 free_mutation_steps: bool = False,
                 blind_shrine: bool = False,
                 blind_shelf: bool = False,
                 squad: str | None = None,
                 blind_squad: bool = False,
                 lights_on: bool = False,
                 dialogs: bool = True,
                 quests: bool = True,
                 long_run_reward: bool | str = False,
                 repeat_teleports: bool = False,
                 boss_distance: bool = False,
                 blind_frontier: bool = False,
                 way_on: bool = False,
                 grid: bool = True):
        self.tables = tables if tables is not None else load_ruleset(strict=True)
        # Only there to end a loop: the longest of 2,400 runs of the heuristic
        # took 915 steps.
        self.max_steps = max_steps
        self.placement_policy = placement_policy
        self.fast_core = fast_core
        self.shaping = shaping
        self.step_cost = step_cost
        # Exempt the two mutation actions from the per-step tax, leaving every
        # other action taxed. Lowering `step_cost` globally does not test "a
        # mutation costs a step now and pays later": it also unbraces the item
        # shop, where the tax turns out to be the only thing that ends a reroll
        # streak (79% of them end broke at `step_cost` 0, against 16% at 0.02).
        # This isolates the mutation step from every other step.
        self.free_mutation_steps = free_mutation_steps
        # Hold the shrine bit at zero while leaving it in the vector, so an arm
        # trained without the information is architecturally identical to one
        # trained with it. Dropping the entry instead would change `obs_dim`,
        # which resizes the first layer and confounds the comparison -- the
        # mistake every observation change in `notes/rl.md` made before this.
        self.blind_shrine = blind_shrine
        # The same control for the described shelf. `mutshelf` grew the
        # observation from 134 to 184 by describing each offer, and the null it
        # measured was taken at 600k, where `buy_mutation` runs at 0-4% and the
        # behaviour under study barely happens. Repeating it needs an arm that
        # differs only in the information: this holds the five description
        # floats per slot at zero -- implemented, fraction, damage, health, the
        # largest other delta -- plus the `passive` bit that was added later,
        # and leaves `present`, the takes left and the shrine bit alone, which
        # is exactly the vector the pre-`mutshelf` agents saw, at 195 dims.
        self.blind_shelf = blind_shelf
        # Which squad a run opens with. `ChipChoice/Squads.json` ships eight and
        # they are worth about a level of spread between them, more than any
        # environment feature measured here, so this is a decision rather than a
        # constant. `squad=None` cycles them by episode seed, which is uniform
        # and reproducible and gives an even split over any block of seeds; a
        # name pins one, which is how a per-squad score is taken.
        self.squads = squad_names(self.tables)
        self.squad = squad
        self.squad_name: str | None = None
        # The same control every other observation feature gets: hold the entry
        # at zero and keep it in the vector, so `obs_dim` and the first layer do
        # not move and the comparison is information-only.
        self.blind_squad = blind_squad
        # The fog ablation, and the same shape as the `blind_*` controls above:
        # information only, `obs_dim` unmoved, so an arm differs from the
        # default in what it knows and in nothing else. It reveals the whole
        # level after every step, which reproduces the observation this env had
        # before the fog landed. `notes/roadmap.md` defers the three-way
        # `to_boss` fork to the batch-1 boundary; this is the control that lets
        # it be run as arms rather than as a code change.
        self.lights_on = lights_on
        # The other two arms of the `to_boss` fork, in the same shape: entries
        # held at zero and kept in the vector. The entries read off the distance
        # to the boss (the found flag, this room's distance, each neighbour's
        # "nearer" bit) are zero unless `boss_distance` is set: the fork's sweep
        # at the batch-1 boundary found them worth nothing (`notes/rl.md`, "The
        # fog fork at 2M"), so the shipped observation is its `noboss` arm and
        # `boss_distance=True` is the old one. `blind_frontier` zeroes the share
        # of the revealed map still unentered.
        self.boss_distance = boss_distance
        self.blind_frontier = blind_frontier
        # Fill each move's "nearer" bit, which stands at zero without
        # `boss_distance`, with whether the move leads nearer a room still to
        # clear (`_way_on`). Everything else the policy is told about the map
        # lies one door away, so between cleared rooms it cannot know which way
        # to walk (`notes/rl.md`, "Where the agents fall behind").
        self.way_on = way_on
        # The level-entry dialogs. Off is a run without them, which exists to
        # measure what they change and for checks of other mechanics.
        self.dialogs = dialogs
        # The quests, likewise: off generates every level without one.
        self.quests = quests
        # A teleport is free, so a policy that always takes its best action could
        # hop between two cleared portals until the step cap. A portal the squad
        # has already stood on since it last did anything else is masked, which
        # takes no room away: any row of teleports is worth its last one. On
        # allows the repeats, as the sweep of 2026-12-23 was trained.
        self.repeat_teleports = repeat_teleports
        self._hopped: set[str] = set()
        # The persistent flag a won level 4 leaves for the next run (see
        # `RunState.long_run_reward`): False never sets it, which is a fresh
        # save and keeps every seed's run independent of the episodes before
        # it; True sets it on every run; "carry" keeps it between episodes the
        # way the game's save does, so an episode that beats level 4 opens the
        # next one with a consumable shop.
        self.long_run_reward = long_run_reward
        self._long_run_flag = False
        # "flat": +10 a level. "rising": +10 x the level reached, so the fifth
        # level is worth five times the first. Levels get exponentially harder
        # (a room is 800 Power at level 1 and 24,600 by level 6) while a flat
        # bonus plus discounting makes the deep ones worth less, not more.
        self.level_reward = level_reward
        self.gamma = gamma
        self._seed = seed
        # `step` asks for the mask twice: once against the pre-action state to
        # check the action, and once afterwards for the info dict. The first of
        # those recomputes exactly what the caller was handed at the end of the
        # previous step, and `legal_actions` is 7.7% of training wall clock
        # (see notes/rust-core.md), so the last mask is kept and invalidated at
        # the two places the state moves: `reset`, and `apply` inside `step`.
        self._mask_cache: np.ndarray | None = None

        # The mutation grid (`sim/grid.py`), on since the batch 2 boundary:
        # every run has it, with one `buy_grid_k` action per cell and the grid's
        # state in the observation. Off drops both.
        self.grid_on = bool(grid)
        probe = RunState.new(self.tables, seed=0, grid=self.grid_on)
        self.grid_cells = (probe.grid.width * probe.grid.height
                           if probe.grid is not None else 0)
        self.non_move_actions = NON_MOVE_ACTIONS + tuple(
            f"buy_grid_{k}" for k in range(self.grid_cells))
        self.n_moves = len(MOVE_NAMES)
        self.move_names = MOVE_NAMES
        self.n_actions = self.n_moves + len(self.non_move_actions)
        # RoomCount makes a level bigger, which can add a portal.
        extra_rooms = 0
        if probe.grid is not None:
            extra_rooms = max((int(v) for n in probe.grid.nodes.values()
                               if n.name == "RoomCount"
                               for v in n.per_level.get("rooms", [])), default=0)
        most = max(portals_count(int(r.get("MaxRooms") or r.get("MinRooms") or 7)
                                 + extra_rooms) + 1
                   + secret_room_count(r, None)
                   + max([int((quest_spec(self.tables, q) or {}).get("SecretRooms") or 0)
                          for q in shortlist(r)] or [0])
                   for r in self.tables["Levels"])
        if most > TELEPORT_SLOTS:
            raise ValueError(f"a level can hold {most} portals, "
                             f"the action space has {TELEPORT_SLOTS}")
        widest = max(r["Quantity"] for r in self.tables["ItemShopData"])
        if widest > SHOP_SLOTS:
            raise ValueError(f"ItemShopData sells up to {widest} slots, "
                             f"the action space has {SHOP_SLOTS}")
        from sim.run import MUTATION_SHOP
        if MUTATION_SHOP["ShowCount"] > MUTATION_SLOTS:
            raise ValueError(f"a mutation shop shows {MUTATION_SHOP['ShowCount']}, "
                             f"the action space has {MUTATION_SLOTS}")
        self.food_sizes, self.food_costs = probe.food_packs
        if len(self.food_sizes) > FOOD_PACKS:
            raise ValueError(f"the food shop sells {len(self.food_sizes)} packs, "
                             f"the action space has {FOOD_PACKS}")
        # `Items.Class` and `Items.Quality`, hoisted out of `_encode`: it runs
        # once per environment step and was rebuilding this table every time.
        self.item_class = {i["Name"]: i["Class"] for i in self.tables["Items"]}
        self.item_quality = {i["Name"]: int(i.get("Quality") or 1)
                             for i in self.tables["Items"]}

        # Every dialog node that shows two or more choices, for the one-hot that
        # says which question is on screen. The player reads the text; this is
        # the same information as a fixed index, and the choice index means the
        # same button every time that node comes up.
        self.dialog_nodes = {key: i for i, key in
                             enumerate(decision_nodes(dialog_pool(self.tables)))}
        # The same for the quest dialogs, whose nodes are NodeCanvas ids.
        self.quest_nodes = {key: i for i, key in enumerate(quest_decision_nodes())}

        self.state: RunState | None = None
        self.steps = 0
        obs_dim = len(self._encode(probe))
        self.obs_dim = obs_dim

        if spaces is not None:
            self.action_space = spaces.Discrete(self.n_actions)
            self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                                shape=(obs_dim,), dtype=np.float32)

    # -- encoding ----------------------------------------------------------
    def _encode(self, st: RunState) -> np.ndarray:
        """The observation, of the level as the fog leaves it or, for the
        `lights_on` arm, of the level with every room revealed."""
        if not self.lights_on:
            return self._encode_view(st)
        with self.lit_view(st):
            return self._encode_view(st)

    def _encode_view(self, st: RunState) -> np.ndarray:
        f = st.food
        # Progression, which the observation had no way to see: how far the
        # squad's levels have come, how strong it is against the room it is
        # standing in, and what the shop is currently offering. Without these
        # the policy cannot tell a level-1 squad from a level-5 one, so it
        # cannot learn when to stop shopping and push.
        levels = [h.level for h in st.squad] or [1]
        toward = [min(1.0, h.experience / st.max_experience(h.level))
                  for h in st.squad if h.level < MAX_UNIT_LEVEL]
        # How strong the squad is for this level and this kind of room. Not
        # `st.room_power`, which is the faithful thing for the sim and the wrong
        # thing here: `CalculatePower` shares the level's Power out by
        # `level_weight`, a sum over **every** room's multiplier, and divides a
        # total scaled by `len(rooms)`. Reading it in the observation hands the
        # policy the size and the shop density of a level it has not walked, by
        # the back door, which is the same leak `len(rooms) / 20` was. The level
        # row's own `PowerPerRoom` against this room's multiplier says the same
        # thing about difficulty and says nothing about the unseen map.
        here_now = st.rooms.rooms[st.room].kind
        room = (float(st.level_row.get("PowerPerRoom") or 0.0)
                * st.room_mult("boss" if here_now == "boss" else "fight"))
        scalars = [
            st.level / 12.0,
            np.log1p(max(0.0, st.gold)) / 6.0,
            np.log1p(max(0.0, f.amount)) / 6.0,
            f.hunger_level / max(1, len(f.damage_penalties) - 1),
            f.moves_left / max(1, max(f.moves)),
            len(st.squad) / 20.0,
            len(st.mutations) / 20.0,
            f.damage_penalty / 100.0,
            self.steps / self.max_steps,
            sum(levels) / len(levels) / MAX_UNIT_LEVEL,
            min(levels) / MAX_UNIT_LEVEL,
            (sum(toward) / len(toward)) if toward else 1.0,
            st.shop_level / max(1, st.max_shop_level),
            np.log1p(st.squad_power()) / 12.0,
            float(np.clip(np.log1p(st.squad_power() / max(1.0, room)) / 4.0, -10.0, 10.0)),
            # The squad's wounds, which carry from fight to fight. The health
            # bars are on screen, so these are fair to show.
            sum(h.hp for h in st.squad) / max(1, len(st.squad)),
            min((h.hp for h in st.squad), default=0.0),
        ]

        # squad composition by class
        counts = dict.fromkeys(PLAYER_CLASSES, 0.0)
        for h in st.squad:
            cls = self.item_class.get(h.item)
            if cls in counts:
                counts[cls] += 1.0
        comp = [counts[c] / 10.0 for c in PLAYER_CLASSES]

        # what is on the shelf: quality and whether it is affordable, per slot
        shelf = np.zeros(2 * SHOP_SLOTS, dtype=np.float32)
        if st.rooms.rooms[st.room].has("item_shop"):
            for i, name in enumerate(st.offer[:SHOP_SLOTS]):
                if name is None:
                    continue
                shelf[2 * i] = self.item_quality.get(name, 1) / 5.0
                shelf[2 * i + 1] = 1.0 if st.gold >= st.slot_cost(i) else 0.0

        # what the food shop is holding: stock and affordability, per pack. The
        # packs are fixed ([7, 2] ... [250, 55]), so the sizes and prices are
        # constants the network can learn; what changes is which are left and
        # which the purse covers.
        larder = np.zeros(2 * FOOD_PACKS, dtype=np.float32)
        if st.rooms.rooms[st.room].kind == "food_shop":
            st.ensure_stock(st.rooms.rooms[st.room])
            held = st.rooms.rooms[st.room].food_stock or []
            for i, count in enumerate(held[:FOOD_PACKS]):
                larder[2 * i] = min(1.0, count / 4.0)
                larder[2 * i + 1] = 1.0 if st.gold >= self.food_costs[i] else 0.0

        # What the mutation shop is showing, slot by slot. Ten presence bits
        # were not enough to choose between ten free mutations: three quarters
        # of the pool is `unimplemented` in this sim and does nothing at all,
        # and a mutation aimed at a class the squad does not field does nothing
        # either, so the two facts a policy needs first are whether the slot is
        # modelled and what share of the squad it touches. `sim.mutations.
        # effect_on` supplies both, and the stat deltas where there are any --
        # which is only `StatBonus`, 32 offers of 1,094.
        #
        # `passive` was added after the shelf was measured against a control
        # that actually strips the hooks: with them inert the shelf is worth
        # +0.00 levels rather than +0.05, so the agent-level passives are the
        # whole +0.13 and the stat deltas below are worth nothing. `implemented`
        # does not stand in for it, because 96 of the 603 modelled offers attach
        # no passive and are exactly the ones measuring at zero.
        per_m = 7
        shelf_m = np.zeros(MUTATION_SLOTS * per_m + 3, dtype=np.float32)
        room_now = st.rooms.rooms[st.room]
        if room_now.kind == "mutation_shop":
            st.ensure_stock(room_now)
            from sim.run import MUTATION_SHOP
            for i, m in enumerate((room_now.offer_mutations or [])[:MUTATION_SLOTS]):
                if m is None:
                    continue
                base = i * per_m
                shelf_m[base] = 1.0
                if self.blind_shelf:
                    continue
                e = st.mutation_effect(m)
                shelf_m[base + 1] = 1.0 if e["implemented"] else 0.0
                shelf_m[base + 2] = e["fraction"]
                shelf_m[base + 3] = float(np.clip(e["damage"], -1.0, 1.0))
                shelf_m[base + 4] = float(np.clip(e["health"], -1.0, 1.0))
                shelf_m[base + 5] = float(np.clip(
                    max((abs(e[s]) for s in ("armor", "attack_speed", "speed",
                                             "range", "resistance")), default=0.0),
                    0.0, 1.0))
                shelf_m[base + 6] = 1.0 if e["passive"] else 0.0
            shelf_m[MUTATION_SLOTS * per_m] = (
                room_now.takes_left / max(1, int(MUTATION_SHOP["BuyCount"])))
            # The rerolls left, which the shop shows on its button.
            shelf_m[MUTATION_SLOTS * per_m + 2] = (
                room_now.rolls_left / max(1, int(MUTATION_SHOP["RollCount"])
                                          + st.extra_altar_rerolls))
        elif room_now.kind == "mutation":
            # The shrine's one free mutation. Without this a stocked shrine and
            # a spent one encode identically and only the action mask separates
            # them, so the logit for `take_mutation` is computed from evidence
            # that cannot distinguish the two cases and the association is
            # unlearnable. That is why every agent took the shop's mutations up
            # to 60% of the time and the free one 0 to 1%, against a heuristic
            # that takes it every time. `ensure_stock` is deterministic here
            # (`stock = 1`, no rng) and `legal_actions` calls it every step
            # anyway, so reading it costs nothing and shifts no random stream.
            st.ensure_stock(room_now)
            shelf_m[MUTATION_SLOTS * per_m + 1] = (
                0.0 if self.blind_shrine
                else 1.0 if (room_now.stock or 0) > 0 else 0.0)

        # The room the squad is standing in, over the kinds. With a per-level
        # map there is no stable per-room index to carry this, and the policy
        # still has to tell a shop from a fight. Several bits can be set, since
        # `RoomType` is a flags enum: the start of every level after the first
        # is an item shop as well.
        here_kind = self._kinds(st.rooms.rooms[st.room])

        # What lies one step away, per direction: whether there is a room there,
        # whether it is cleared, whether it has been walked into at all, whether
        # it is nearer the boss, and what kind it is. This replaced the four
        # per-room vectors, and it is the whole local view the policy gets of a
        # map it has not seen before.
        #
        # The kind of a neighbour is fair to show and this was checked rather
        # than assumed: `V_MinimapRoom.iconsByState` is keyed by state and then
        # by type, and its static constructor builds an `unexplored-` icon for
        # every type it builds an `explored-` one for, nine of each
        # (`unexplored-shop`, `unexplored-food-shop`, `unexplored-altar`,
        # `unexplored-boss`, and so on). A revealed room shows what it is. There
        # is no `unknown-` icon at all, which is the other half of the same
        # statement: an unrevealed room is not drawn.
        #
        # Every door neighbour of the room the squad stands in was revealed by
        # `set_current` on entry, so these are always at least `UNEXPLORED` and
        # reading them leaks nothing. The one exception is a quest's extra
        # room, which the walk-past reveal skips: a door to one shows as a door
        # and nothing more until the quest puts the room on the map.
        #
        # The teleport slots describe the level's portals the same way, and are
        # filled for every portal on the map, not only while the squad stands
        # on one, because the minimap shows them: `V_MinimapRoom` carries a
        # `teleport` image and `teleportsByState` has an `unexplored-teleport`
        # and an `explored-teleport` sprite. The mask says when they are legal.
        # Whether a room is a portal is the fifth bit, for a door neighbour as
        # much as for a slot.
        per = 7 + len(ROOM_KINDS)
        around = np.zeros(self.n_moves * per, dtype=np.float32)
        known = st.rooms.known_to_boss
        far = max(1, max(known.values(), default=1))
        d_here = known.get(st.room, far)
        # The same "nearer" bit toward the quest's rooms, over the revealed
        # map, so the policy can be told where an accepted quest sends it.
        to_quest, to_extra = self._quest_distances(st)
        onward = self._way_on(st) if self.way_on else {}
        for i, rid in enumerate(self._move_targets(st)):
            if rid is None:
                continue
            room = st.rooms.rooms[rid]
            base = i * per
            around[base] = 1.0
            # A door to a room the map does not show: a quest's extra room
            # before the quest reveals it (`NEVER_REVEALED`). The door is
            # there; nothing behind it is.
            if room.state == UNKNOWN:
                continue
            around[base + 1] = 1.0 if room.cleared else 0.0
            # Unexplored means never entered, which is what the minimap shows
            # and what `cleared` cannot say on its own: a room walked into and
            # lost in is explored and uncleared both.
            around[base + 2] = 1.0 if room.state == UNEXPLORED else 0.0
            around[base + 3] = (1.0 if known and self.boss_distance
                                and known.get(rid, far) < d_here else 0.0)
            if onward and onward.get(rid, far + 1) < onward.get(st.room, far + 1):
                around[base + 3] = 1.0
            around[base + 4] = 1.0 if st.rooms.is_portal(rid) else 0.0
            if to_quest:
                around[base + 5] = 1.0 if (to_quest.get(rid, far + 1)
                                           < to_quest.get(st.room, far + 1)) else 0.0
            if to_extra:
                around[base + 6] = 1.0 if (to_extra.get(rid, far + 1)
                                           < to_extra.get(st.room, far + 1)) else 0.0
            around[base + 7:base + per] = self._kinds(room)

        # and where this room sits in the level **as far as it has been seen**.
        # Every one of these used to be computed over `st.rooms.rooms`, the
        # whole generated level, off a BFS built before a single room was
        # entered. That handed the policy the distance to the boss from
        # anywhere, the size of the level and the fraction of it cleared, none
        # of which a player has any way to know. It is the one fidelity gap
        # found here that made the task easier than the game rather than
        # cheaper to exploit, so the whole block is now over the revealed
        # subgraph.
        seen = [st.rooms.rooms[rid] for rid in st.rooms.known()]
        pantries = [r for r in seen if r.kind == "food_shop"]
        boss_found = 1.0 if st.rooms.boss_found() else 0.0
        level_view = [
            # Without the flag a distance of 0 means "standing on the boss" and
            # "no idea where the boss is" at once, and the two want opposite
            # moves.
            boss_found if self.boss_distance else 0.0,
            (d_here / far) if boss_found and self.boss_distance else 0.0,
            sum(1 for r in seen if r.cleared) / max(1, len(seen)),
            len(seen) / 20.0,
            sum(1 for r in pantries
                if r.food_stock is None or any(q > 0 for q in r.food_stock))
            / max(1, len(pantries)),
            # How much of what is on the map is still unentered. This is the
            # frontier the exploration decision is actually made against, and
            # with the level size hidden it is the only sense of "how much is
            # left" the policy has.
            0.0 if self.blind_frontier
            else sum(1 for r in seen if r.state == UNEXPLORED) / max(1, len(seen)),
            # Standing on a portal, which is what makes the teleport slots
            # legal. The `current-teleport` sprite shows it.
            1.0 if st.rooms.is_portal(st.room) else 0.0,
        ]

        # The consumables: what the run carries, with its charges, what the boss
        # room's shop is showing, and what is waiting on the next room or
        # fight. All of it is on screen. `level_won` is the open pipe.
        fams = len(CONSUMABLE_FAMILIES)
        carried = np.zeros(CONSUMABLE_SLOTS * (2 + fams), dtype=np.float32)
        for k, c in enumerate(st.consumables[:CONSUMABLE_SLOTS]):
            base = k * (2 + fams)
            carried[base] = 1.0
            carried[base + 1] = min(1.0, c.charges / 3.0)
            carried[base + 2 + CONSUMABLE_FAMILIES.index(consumable_family(c.row))] = 1.0
        on_shelf = np.zeros(CONSUMABLE_SHELF * (1 + fams), dtype=np.float32)
        if st.consumable_shelf(room_now):
            st.ensure_stock(room_now)
            for i, row in enumerate((room_now.consumable_offer or [])[:CONSUMABLE_SHELF]):
                if row is None:
                    continue
                base = i * (1 + fams)
                on_shelf[base] = 1.0
                on_shelf[base + 1 + CONSUMABLE_FAMILIES.index(consumable_family(row))] = 1.0
        waiting = np.asarray([
            1.0 if st.level_won else 0.0,
            1.0 if st.armed.get("cleaner") else 0.0,
            1.0 if st.armed.get("anti_hunger") else 0.0,
            min(1.0, len(st.armed.get("allies") or []) / 3.0),
            1.0 if room_now.corpses else 0.0,
        ], dtype=np.float32)

        # The dialog on screen, if any: a flag and which decision node it is at.
        talk = np.zeros(1 + len(self.dialog_nodes), dtype=np.float32)
        if st.dialog is not None:
            talk[0] = 1.0
            i = self.dialog_nodes.get((st.dialog.name, st.dialog.path))
            if i is not None:
                talk[1 + i] = 1.0

        # The level's quest: which one, where it stands, how many companions it
        # put in the team, and the quest dialog on screen if there is one.
        quest = np.zeros(1 + len(QUEST_NAMES) + len(QUEST_STATUSES) + 4, dtype=np.float32)
        q = st.quest
        if q is not None:
            quest[0] = 1.0
            if q.name in QUEST_NAMES:
                quest[1 + QUEST_NAMES.index(q.name)] = 1.0
            if q.status in QUEST_STATUSES:
                quest[1 + len(QUEST_NAMES) + QUEST_STATUSES.index(q.status)] = 1.0
            base = 1 + len(QUEST_NAMES) + len(QUEST_STATUSES)
            quest[base] = min(1.0, sum(1 for h in st.squad if h.cls) / 2.0)
            quest[base + 1] = (min(1.0, to_quest.get(st.room, far + 1) / (far + 1))
                               if to_quest else 1.0)
            quest[base + 2] = (min(1.0, to_extra.get(st.room, far + 1) / (far + 1))
                               if to_extra else 1.0)
            quest[base + 3] = (1.0 if any(st.rooms.rooms[r].cleared for r in q.marked(st))
                               else 0.0)
        qtalk = np.zeros(1 + len(self.quest_nodes), dtype=np.float32)
        if st.quest_dialog is not None:
            qtalk[0] = 1.0
            i = self.quest_nodes.get((st.quest_dialog.stem, st.quest_dialog.at))
            if i is not None:
                qtalk[1 + i] = 1.0

        # The stash, dearest first: whether the slot holds an item, what it sells
        # for and its quality. Then how many items there are and what they would
        # all fetch, since the slots may not show every one.
        stash = np.zeros(3 * STASH_SLOTS + 2, dtype=np.float32)
        if st.stash:
            for i, k in enumerate(self._stash_order(st)[:STASH_SLOTS]):
                s = st.stash[k]
                stash[3 * i] = 1.0
                stash[3 * i + 1] = (st.sale_price(s) or 0.0) / 20.0
                stash[3 * i + 2] = self.item_quality.get(s.name, 1) / 5.0
            stash[-2] = len(st.stash) / 20.0
            stash[-1] = np.log1p(sum(st.sale_price(s) or 0.0 for s in st.stash)) / 6.0

        # Which squad this run is playing. The policy has to know: the eight
        # differ in size, in whether they field a frontline and in whether they
        # field anything ranged, and a two-unit squad pays half the food a
        # four-unit one does for the same move.
        who = np.zeros(len(self.squads), dtype=np.float32)
        if not self.blind_squad and self.squad_name in self.squads:
            who[self.squads.index(self.squad_name)] = 1.0

        # The grid, when the run has one: per cell its level as a share of
        # the last, whether it is open, whether the purse covers it now, and
        # the next level's price; then how many levels are bought, which
        # opens the columns.
        grid = np.zeros(4 * self.grid_cells + (1 if self.grid_cells else 0),
                        dtype=np.float32)
        if st.grid is not None and self.grid_cells:
            for k, node in st.grid.nodes.items():
                cost = node.cost
                grid[4 * k] = node.level / max(1, node.max_level)
                grid[4 * k + 1] = 1.0 if node.available else 0.0
                grid[4 * k + 2] = 1.0 if st.grid.can_buy(k, st.gold) else 0.0
                grid[4 * k + 3] = 0.0 if cost is None else min(cost / 100.0, 5.0)
            grid[-1] = st.grid.total_levels / 16.0

        return np.concatenate([
            np.asarray(scalars, dtype=np.float32),
            np.asarray(level_view, dtype=np.float32),
            np.asarray(comp, dtype=np.float32),
            here_kind, shelf, larder, shelf_m, around, who,
            carried, on_shelf, waiting, stash, talk, quest, qtalk, grid,
        ]).astype(np.float32)

    @staticmethod
    def _kinds(room) -> np.ndarray:
        """`room`'s kinds as bits over `ROOM_KINDS`, extras included."""
        out = np.zeros(len(ROOM_KINDS), dtype=np.float32)
        for i, kind in enumerate(ROOM_KINDS):
            if room.has(kind):
                out[i] = 1.0
        return out

    @staticmethod
    def _stash_order(st: RunState) -> list[int]:
        """The stash's indices, what sells for most first, then the oldest."""
        return sorted(range(len(st.stash)),
                      key=lambda k: (-(st.sale_price(st.stash[k]) or 0.0), k))

    @staticmethod
    def _way_on(st: RunState) -> dict[str, int]:
        """Hops over the revealed map from each room to the nearest one still to
        clear. The boss's room counts only when no other is left."""
        rooms = st.rooms
        left = [rid for rid in rooms.known() if not rooms.rooms[rid].cleared]
        out = dict.fromkeys([rid for rid in left if rid != rooms.boss] or left, 0)
        queue = list(out)
        for rid in queue:
            for near in rooms.neighbours(rid):
                if near not in out and rooms.rooms[near].state != UNKNOWN:
                    out[near] = out[rid] + 1
                    queue.append(near)
        return out

    @staticmethod
    def _quest_distances(st: RunState) -> tuple[dict, dict]:
        """Distances over the revealed map to the quest room and to the nearest
        room the quest points at (`Quest.marked`: its extra rooms, or the
        Reaper's hater and the Bot); empty where nothing is on the map."""
        q = st.quest
        if q is None or q.room is None:
            return {}, {}
        to_quest = st.rooms._distances(q.room, known_only=True)
        to_extra: dict = {}
        for rid in q.marked(st):
            for k, d in st.rooms._distances(rid, known_only=True).items():
                if d < to_extra.get(k, 1 << 30):
                    to_extra[k] = d
        return to_quest, to_extra

    def _move_targets(self, st: RunState) -> list:
        """The room each move slot leads to from where the squad stands, or None.

        The four directions, then the teleport slots. A teleport slot indexes
        `RoomMap.revealed_portals`, so it names one room for the rest of the
        level and holds nothing about portals not yet found; it is empty for the
        room the squad stands in. Whether the slot is legal right now (the squad
        has to be standing on a portal) is the mask's business.
        """
        here = st.rooms.rooms[st.room]
        by_pos = {(r.row, r.col): rid for rid, r in st.rooms.rooms.items()}
        near = set(st.rooms.doors(st.room))
        out = []
        for _, delta in MOVES:
            rid = by_pos.get((here.row + delta[0], here.col + delta[1]))
            out.append(rid if rid in near else None)
        slots = st.rooms.revealed_portals()
        for i in range(TELEPORT_SLOTS):
            rid = slots[i] if i < len(slots) else None
            out.append(rid if rid != st.room else None)
        return out

    # -- reward shaping ----------------------------------------------------
    def potential(self, st: RunState) -> float:
        """The shaping potential, or 0 when shaping is off.

        Potential-based shaping (`gamma * phi(s') - phi(s)`) is the form that
        leaves the optimal policy alone: whatever it does to the learning
        signal, it cannot make a worse policy look better over a whole episode.
        That matters here because the reward is the thing under test -- a
        hand-added bonus for, say, buying items would be a way of writing the
        strategy into the reward and then congratulating the agent for finding
        it.

        Two terms, both from the autopsy rather than from taste. Runs end with
        the squad wiped while holding 115 gold and 130 food, so the agent is
        dying rich: the potential rises with **squad power actually bought**
        (`Power` is the game's own strength statistic, and an item is worth
        thousands where a bare human is worth tens, so this ranks item buying
        far above body buying) and with **food banked** up to three feedings,
        after which more larder is not more safety.
        """
        if self.shaping == "none" or st is None:
            return 0.0
        power = st.squad_power()
        food = min(1.0, st.food.amount / (3.0 * st.feed_cost))
        return 3.0 * np.log1p(power / 1000.0) + 1.0 * food

    # -- action plumbing ---------------------------------------------------
    def _is_mutation_action(self, index: int) -> bool:
        """`buy_mutation_*` or `take_mutation`, by index into the fixed layout."""
        if index < self.n_moves:
            return False
        name = self.non_move_actions[index - self.n_moves]
        return name.startswith("buy_mutation_") or name == "take_mutation"

    def _decode(self, index: int):
        if index < self.n_moves:
            # A direction only names a room once you know where you stand, so
            # this decodes against the live state rather than a fixed table.
            target = self._move_targets(self.state)[index] if self.state else None
            return ("move" if index < len(MOVES) else "teleport", target)
        name = self.non_move_actions[index - self.n_moves]
        if name.startswith("buy_item_"):
            # (slot, target); a target of None lets the run layer choose.
            return ("buy_item", (int(name.rsplit("_", 1)[1]), None))
        if name.startswith("buy_food_"):
            return ("buy_food", int(name.rsplit("_", 1)[1]))
        if name.startswith("buy_mutation_"):
            return ("buy_mutation", int(name.rsplit("_", 1)[1]))
        if name.startswith("buy_grid_"):
            return ("buy_grid", int(name.rsplit("_", 1)[1]))
        if name.startswith("sell_item_"):
            slot = int(name.rsplit("_", 1)[1])
            order = self._stash_order(self.state) if self.state else []
            return ("sell_item", order[slot] if slot < len(order) else None)
        for family in ("take_consumable", "use_consumable", "sell_consumable", "choose"):
            if name.startswith(family + "_"):
                return (family, int(name.rsplit("_", 1)[1]))
        return (name, None)

    def _index(self, action) -> int | None:
        """The action's fixed index, or None if it has none."""
        kind, arg = action
        if kind in ("move", "teleport"):
            # A portal room can be a door neighbour too, and then it sits in
            # both halves of the list: a move costs a feeding and a teleport
            # does not, so the kind picks the half.
            targets = self._move_targets(self.state)
            half = (targets[:len(MOVES)] if kind == "move"
                    else targets[len(MOVES):])
            offset = 0 if kind == "move" else len(MOVES)
            return offset + half.index(arg) if arg in half else None
        if kind == "buy_item":
            slot = arg[0] if isinstance(arg, tuple) else int(arg or 0)
            if slot >= SHOP_SLOTS:
                return None
            kind = f"buy_item_{slot}"
        if kind == "buy_food":
            pack = int(arg or 0)
            if pack >= FOOD_PACKS:
                return None
            kind = f"buy_food_{pack}"
        if kind == "buy_mutation":
            slot = int(arg or 0)
            if slot >= MUTATION_SLOTS:
                return None
            kind = f"buy_mutation_{slot}"
        if kind == "sell_item":
            slot = self._stash_order(self.state).index(arg)
            if slot >= STASH_SLOTS:
                return None
            kind = f"sell_item_{slot}"
        if kind in ("take_consumable", "use_consumable", "sell_consumable", "choose",
                    "buy_grid"):
            kind = f"{kind}_{int(arg or 0)}"
            if kind not in self.non_move_actions:
                return None
        return self.n_moves + self.non_move_actions.index(kind)

    def action_mask(self) -> np.ndarray:
        # A copy, not the cached array itself: two calls used to hand back two
        # independent arrays and nothing should start aliasing because this is
        # memoised. The copy is 33 bools; the scan it skips is not.
        if self._mask_cache is not None:
            return self._mask_cache.copy()
        mask = np.zeros(self.n_actions, dtype=bool)
        if self.state is None or self.state.finished:
            return mask
        repeats = []
        for action in self.state.legal_actions():
            i = self._index(action)
            if i is None:
                continue
            if action[0] == "teleport" and action[1] in self._hopped:
                repeats.append(i)
            else:
                mask[i] = True
        if not mask.any():               # never leave a run that goes on without a move
            mask[repeats] = True
        self._mask_cache = mask
        return mask.copy()

    # -- gym API -----------------------------------------------------------
    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._seed = seed
        self.squad_name = (self.squad if self.squad is not None
                           else self.squads[self._seed % len(self.squads)])
        if self.long_run_reward == "carry":
            prev = getattr(self, "state", None)
            flag = self._long_run_flag or bool(prev and prev.long_run_reward_earned)
        else:
            flag = bool(self.long_run_reward)
        self.state = RunState.new(self.tables, seed=self._seed,
                                  squad_name=self.squad_name, dialogs=self.dialogs,
                                  quests=self.quests, long_run_reward=flag,
                                  grid=self.grid_on)
        # `C_Rooms.Generate` clears the flag when it takes it.
        self._long_run_flag = flag and not self.state.long_run_reward_used
        self.state.use_fast_core = self.fast_core
        if self.placement_policy is not None:
            self.state.placement_policy = self.placement_policy
        self._seed += 1
        self.steps = 0
        self._hopped = set()
        self._mask_cache = None
        return self._encode(self.state), {"action_mask": self.action_mask()}

    @staticmethod
    @contextlib.contextmanager
    def lit_view(st: RunState):
        """The level with every room revealed, for as long as the block runs.

        The `lights_on` arm encodes inside it, and a policy that reads the run
        state (the heuristic) can decide inside it. `EXPLORED` rather than
        `UNEXPLORED` so the frontier fraction reads zero and the level looks
        the way the pre-fog env showed it: entirely known. Only the view is
        lit. The states go back afterwards, because since
        `RoomTransition.CheckDirection` a move into an `Unknown` room is
        illegal and the Teleport consumable draws from the `Unknown` rooms, so
        a reveal written into the run (as this arm used to do) changes what
        the arm can do as well as what it knows.
        """
        rooms = st.rooms
        hidden = [r for r in rooms.rooms.values() if r.state == UNKNOWN]
        for room in hidden:
            room.state = EXPLORED
        rooms._refresh_known()
        try:
            yield
        finally:
            for room in hidden:
                room.state = UNKNOWN
            rooms._refresh_known()

    def step(self, action: int):
        st = self.state
        mask = self.action_mask()
        reward = 0.0

        if not mask.any():
            return self._encode(st), 0.0, True, False, {"action_mask": mask}

        if not mask[action]:
            # Illegal: a small penalty and no state change, so the policy learns
            # the mask without the episode dying on a bad index.
            reward -= 0.05
            self.steps += 1
            done = self.steps >= self.max_steps
            return self._encode(st), reward, done, False, {"action_mask": mask,
                                                           "illegal": True}

        level_before = st.level
        squad_before = len(st.squad)
        phi_before = self.potential(st)
        kind, arg = self._decode(action)
        if kind == "teleport" and st.rooms.rooms[arg].cleared and not self.repeat_teleports:
            self._hopped |= {st.room, arg}
        else:
            self._hopped = set()
        result = st.apply((kind, arg))
        self._mask_cache = None          # the state moved; the mask is stale
        self.steps += 1

        if self.level_reward == "rising":
            reward += 10.0 * sum(range(level_before + 1, st.level + 1))
        else:
            reward += 10.0 * (st.level - level_before)      # progress dominates
        if "won" in result:
            reward += 1.0 if result["won"] else -1.0
        if not (self.free_mutation_steps and self._is_mutation_action(action)):
            reward -= self.step_cost                         # mild step cost
        lost = squad_before - len(st.squad)
        if lost > 0:
            reward -= 0.5 * lost

        terminated = st.finished or not st.squad
        if terminated and not st.won:
            reward -= 2.0
        if st.won:
            reward += 50.0
        truncated = self.steps >= self.max_steps

        # gamma * phi(s') - phi(s), with phi = 0 wherever the episode stops.
        # The step cap counts as stopping: the trainer does not bootstrap past a
        # truncation, so leaving the potential standing there would pay an agent
        # to dither until the cap and keep its potential rather than spend it.
        if self.shaping != "none":
            phi_after = 0.0 if (terminated or truncated) else self.potential(st)
            reward += self.gamma * phi_after - phi_before

        info = {"action_mask": self.action_mask(), "level": st.level,
                "squad": len(st.squad), "result": result}
        return self._encode(st), reward, bool(terminated), bool(truncated), info
