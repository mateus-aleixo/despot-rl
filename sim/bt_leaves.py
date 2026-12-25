"""Condition and action leaves for the game's behaviour trees.

The leaves are generic: NC-DefaultAttack, NC-Skill and NC-HealCSkill all drive
the same `BT.DefaultAttack.*` types. What they act on is the action currently
bound by the enclosing `ActionScope`, mirroring how the runtime binds an
`M_Action`. So range, cooldown, mana cost and effect are read off
`ctx.action`, not off the unit.

Every leaf the shipped trees use must be declared here. Leaves for systems this
sim does not model yet are declared explicitly as NOT_MODELLED so they fail
their branch, which is the correct behaviour for a unit not in that state. An
undeclared leaf raises, so a tree quietly doing nothing is not mistaken for a
tree behaving.

The cycle these implement, read off NC-DefaultAttack and NC-Skill:

    gates (mana, cooldown, range) -> StartExecution -> attack animation
    -> AfterAttackAnimation (the effect fires) -> recovery animation
    -> AfterRecoveryAnimation
"""
from __future__ import annotations

from .actions import BLINKS, MANA_TIE, PLACE_REACHED
from .attacks import BURST
from .bt import Status

# A timer with this much left has run out: a twentieth of a tick. Taking 0.02 s
# from 2 s a hundred times does not end at exactly 0, and without this the two
# engines ended some waits a tick apart.
TIMER_END = 1e-3


# `C_DevourSkill`: seconds from the end of its grab to its first bite, and from
# one bite to the next.
BITE_EVERY = 1.0

# Those whose `ReadyToAct` does not ask whether the unit can cast.
UNASKED = "attack", "CollectLeeches", "Dodge", *BLINKS

# `BT.CollectLeeches.NeedsHealing`: a Leech is worth the walk once this share of
# what it gives is missing.
LEECH_NEED = 0.5


def run_down(left: float, dt: float) -> float:
    """A timer after `dt` more seconds, exactly 0 once it has run out."""
    left -= dt
    return left if left > TIMER_END else 0.0


NOT_MODELLED = {
    # a throw, which `Battle.fly_on` runs beside the tree
    "OnFlyKnockback", "AfterKnockbackFlyOutAnimation",
    "AfterKnockbackFlyInAnimation",
    # statuses this sim still does not have
    "IsCatatonic", "SetPanicTarget",
    # shop / out-of-fight flow
    "IsAwaitingItem", "OnAwaitingItem", "ReceiveItem",
    "HasGroundTarget", "WaitUntilVisible", "IsAnimationFinished",
}

_PREFIX_NOT_MODELLED = ("BT.Mage.", "BT.ChannelingAttack.", "BT.AlternatingAttack.")


class UnknownLeaf(NotImplementedError):
    pass


class BTContext:
    """Binds a tree to one agent for one tick. `action` is set by ActionScope."""

    def __init__(self, agent, battle):
        self.agent = agent
        self.battle = battle
        self.dt = battle.dt
        self.guards: dict = agent.guards
        self.action = None

    # -- dispatch ----------------------------------------------------------
    @staticmethod
    def _type_of(spec) -> str:
        if not isinstance(spec, dict):
            return "?"
        return spec.get("$type", "?")

    def eval_condition(self, spec, node) -> bool:
        """Evaluate a condition, honouring NodeCanvas's `_invert`."""
        if not isinstance(spec, dict):
            return True
        name = self._type_of(spec)
        if name == "NodeCanvas.Framework.ConditionList":
            subs = spec.get("conditions", [])
            # checkMode 1 is ANY; the default is ALL.
            results = [self.eval_condition(s, node) for s in subs]
            value = any(results) if spec.get("checkMode") == 1 else all(results)
        else:
            value = self._condition(name, node)
        return (not value) if spec.get("_invert") else value

    def run_action(self, spec, node) -> Status:
        return self._action(self._type_of(spec), node)

    def switch_index(self, raw) -> int:
        """The one shipped Switch is NC-BaseUnit's, on the kind of knockback:
        Fly 0, Push 1, Dodge 2. Every knockback here is a push, the jump back of
        an Evasion or a Dodge included. A throw is no `Agent.knockback`
        (`Battle.fly_on`)."""
        return 1

    def on_interrupt(self, node) -> None:
        """An Interruptor aborted a running branch: the cast is off."""
        if self.action is not None:
            self.action.cancel()

    # -- conditions --------------------------------------------------------
    def _condition(self, name: str, node) -> bool:
        a, b, act = self.agent, self.battle, self.action
        if name in NOT_MODELLED or name.startswith(_PREFIX_NOT_MODELLED):
            return False

        if name == "ShouldDie":
            return a.hp <= 0.0
        if name == "IsStunned":
            return a.has("stun")
        if name == "IsKnockedBack":
            return a.knockback is not None
        if name == "IsPanicked":
            return a.has("panic")
        if name == "IsSpawning":
            return a.spawning
        if name == "IsFight":
            return b.in_fight
        if name == "IsNotFight":
            return not b.in_fight
        if name == "Team2IsDying":
            return not any(o.counts for o in b.agents if o.team == 1)
        if name == "CanFight":
            # A trait test in the game: none of Catatonic, Silent and the rest,
            # with Disabled among them.
            return a.present and a.thrown is None
        if name == "IsMovingWithoutActions":
            return False
        if act is not None and act.retreats:
            # NC-PassiveSkill. It asks for no mana and no cooldown, and a silence or
            # a taunt does not stop it. `IsStillApplicable` asks what `ReadyToAct`
            # just did.
            if name != "BT.DefaultAttack.ReachedTarget":
                b.check_retreat(a)
                return b.may_retreat(a)
            if not b.beside_medic(a, act):
                return False
            b.stop_walking(a)
            return True
        if name in ("ReachedTarget", "BT.DefaultAttack.ReachedTarget",
                    "BT.DefaultAttack.ReadyToAct"):
            if act is not None and act.name == "Tank":
                # `C_TankCSkill.ReadyToAct`. Its tree asks for nothing else:
                # `Battle.group_tanks` has looked at mana and cooldown.
                return a.tank_group != 0
            if act is not None and act.name == "SpiritLink":
                # The same tree, and `Battle.group_links` has looked at the same.
                return a.link_group is not None and not act.broken_off
            # A unit that cannot cast is refused by `IsEnoughMana`, which the
            # attack and CollectLeeches do not ask. A blink and a Dodge asked
            # when they were set off.
            if act is not None and act.name not in UNASKED and a.cant_cast:
                return False
            if act is not None and act.ready is not None:
                return act.ready(act, a, b)
            if act is not None and act.is_self_cast:
                # A grouped cast also needs its partners (`HasUnitsForSubgroup`).
                return act.group <= 1 or len(b.summon_partners(a, act)) >= act.group - 1
            return b.acquire(a, act)
        if name == "BT.DefaultAttack.IsStillApplicable":
            # `C_Action.IsStillApplicable`: while the target can be targeted
            # the swing goes on, wherever it has walked to. When it dies the
            # swing turns to another enemy in range, or is off.
            if act is not None and act.is_self_cast:
                return a.present
            if act is not None and act.still is not None:
                return act.still(act, a, b)
            t = b.target_of(a, act)
            if act is not None and act.heals:
                # `C_HealCSkill.IsStillApplicable` turns to no other ally, and
                # one that is whole by now is still healed.
                return t is not None and t.present
            return (t is not None and t.alive) or b.acquire(a, act)
        if name == "BT.DefaultAttack.IsNotOnCooldown":
            return act is None or act.cooldown_left <= 0.0
        if name == "BT.DefaultAttack.IsEnoughMana":
            # `C_Action.IsEnoughMana` refuses a skill to a unit that cannot cast.
            return act is None or (a.mana >= act.mana_cost - MANA_TIE
                                   and (act.name == "attack" or not a.cant_cast))
        if name == "BT.CollectLeeches.NeedsHealing":
            return a.max_hp - a.hp > LEECH_NEED * float(act.params.get("HealthRestored") or 0.0)
        if name == "BT.Cultist.InProgress":
            if b.in_circle(a, act):
                return True
            act.cancel()
            return False
        if name == "BT.Cultist.ReachedTarget_Summoner":
            if a.circle is None or not b.at_place(a, PLACE_REACHED):
                return False
            a.intent = "stop"
            b.stop_walking(a)
            return True
        if name == "BT.DefaultAttack.IsRunningOut":
            return False
        raise UnknownLeaf(f"condition {name!r}")

    # -- actions -----------------------------------------------------------
    def _action(self, name: str, node) -> Status:
        a, b, act = self.agent, self.battle, self.action
        if name in NOT_MODELLED or name.startswith(_PREFIX_NOT_MODELLED):
            return Status.FAILURE

        if name == "Stunned":
            a.intent = "stop"
            b.stop_walking(a)
            return Status.RUNNING if a.has("stun") else Status.SUCCESS
        if name == "OnPushKnockback":
            a.intent = "stop"
            b.stop_walking(a)
            return Status.RUNNING if a.knockback is not None else Status.SUCCESS
        if name in ("PanicInPlace", "PanicFollowPath"):
            # Not reached: NC-Fear is no part of NC-BaseUnit, and
            # `Battle.flee` runs in its place.
            a.intent = "stop"
            return Status.RUNNING if a.has("panic") else Status.SUCCESS

        # NodeCanvas's own no-op. It was in NOT_MODELLED, so it returned
        # FAILURE, which quietly changed what a skill does when it finishes:
        # NC-Skill's cycle ends on this node, so a failing one made every skill
        # yield its tick to the default attack. `EmptyAction.OnUpdate` sets the
        # node's status to Success, so it succeeds here too, and NC-Skill now
        # ends its cycle the way NC-DefaultAttack does.
        if name == "EmptyAction":
            return Status.SUCCESS

        if name == "Die":
            a.dying = True
            a.intent = "stop"
            return Status.SUCCESS
        if name == "BecomeCorpse":
            a.corpse = True
            return Status.SUCCESS
        if name == "Spawn":
            # The clip has been running since the summon (`Battle.start_spawn`)
            # and `V_UnitAnimator.Play` lets a clip that is already on go on at
            # its speed, so the time left stays as it is.
            a.intent = "stop"
            return Status.SUCCESS
        if name == "EndSpawn":
            # It drops a push that came meanwhile and sets `M_Unit.tick`, for
            # which `C_Unit.Tick` runs the tree once more in the same frame.
            a.spawning = False
            a.knockback = None
            a.tick_again = True
            return Status.SUCCESS

        if name == "WaitForAnimation":
            timer_owner = act if act is not None else a
            if act is None and a.held:
                return Status.RUNNING       # a tower that is held up
            if timer_owner.anim_timer > 0.0:
                timer_owner.anim_timer = run_down(timer_owner.anim_timer, self.dt)
                if act is not None and act.on_wait is not None:
                    act.on_wait(act, a, b)
                return Status.RUNNING
            return Status.SUCCESS

        if name in ("FollowPath", "BT.DefaultAttack.FollowPath", "BT.DefaultAttack.Move"):
            if b.search(a, act):
                a.intent, a.running = "follow", True
                return Status.RUNNING
            # The answer to a search comes a frame later, and until then the
            # leaf runs. It matters to a heal that finds no way, which has the
            # attack below it: every search stops a swing.
            if act.retreats or act.heals and act.lost_at == b.tick_count:
                return Status.RUNNING
            return Status.FAILURE

        if name == "BT.DefaultAttack.StopIfRunning":
            # `M_Unit.isRunning`, set by FollowPath and by nothing else: a unit
            # its neighbours push along is not running.
            if a.running:
                a.intent = "stop"
                b.stop_walking(a)
                return Status.SUCCESS
            return Status.FAILURE

        if name == "BT.DefaultAttack.IsNotOnCooldownContinuous":
            a.intent = "stop"
            return Status.SUCCESS if (act is None or act.cooldown_left <= 0.0) else Status.RUNNING

        if name == "BT.DefaultAttack.StartExecution":
            a.intent = "stop"
            b.stop_walking(a)
            if act.name == "Dodge":
                b.jump_back(a, act)
                return Status.SUCCESS
            if len(act.clips) > 1:
                act.variant = b.rng.choice(range(len(act.clips)))
            act.anim_timer = b.animation(a, act, False)
            act.swinging = True
            if act.name == "SpiritLink":
                act.casting = True
            if act.circles:
                if not a.circle.started:
                    b.start_circle(a.circle)
                    if act.name == "Scientist":
                        # Their tower comes at once, whatever their clip.
                        act.effect(act, a, b)
                return Status.SUCCESS
            # M_Action tracks `elapsedCooldown`, time since the cast started,
            # so the cooldown runs through both animations. A skill's is set
            # only at its commit, the end of this first animation, and counts
            # from here all the same; `Action.cancel` takes it back.
            act.cooldown_left = act.cooldown
            if act.pays_at_start:
                # Despiritualization (349) puts a price on the attack alone.
                toll = a.attack_toll if act.name == "attack" else 0.0
                a.mana = max(0.0, a.mana - act.mana_cost - toll)
            b.casts[act.name] = b.casts.get(act.name, 0) + 1
            if act.on_start is not None:
                act.on_start(act, a, b)
            if act.name == "attack" and a.spec.attack_kind == BURST:
                a.hp = 0.0          # `C_BurstAttack.StartExecution`
            if act.group > 1:
                # The subgroup starts together: each partner pays its mana
                # and starts its cooldown with the caster.
                for o in b.summon_partners(a, act):
                    mine = next(x for x in o.actions if x.name == act.name)
                    mine.cooldown_left = mine.cooldown
                    o.mana = max(0.0, o.mana - mine.mana_cost)
            return Status.SUCCESS

        if name == "BT.DefaultAttack.AfterAttackAnimation":
            if not act.pays_at_start:
                a.mana = max(0.0, a.mana - act.mana_cost)
            act.swinging = False
            if act.effect is not None:
                act.effect(act, a, b)
            # `C_OnSkillCastedSkill` hangs off the skill cast, not the swing,
            # so the default attack does not fire it. A circle's three did as it
            # started (`Battle.start_circle`).
            if a.on_cast and act.name != "attack" and not act.circles:
                from .mutations import fire_on_cast
                fire_on_cast(b, a, act)
            act.anim_timer = b.animation(a, act, True)
            return Status.SUCCESS

        if name == "BT.Charge.OnChannel":
            # A charge moves the unit while its first animation plays, and goes
            # on until it reaches the target (`C_ChargeSkill.OnChanneling`).
            over = act.channel is None or act.channel(act, a, b)
            return Status.SUCCESS if over else Status.RUNNING
        if name == "BT.Charge.AfterChargeInAnimation":
            if act.charge is not None:
                act.charge.clip = "loop"
            return Status.SUCCESS
        if name == "BT.Swoop.AfterRecoveryChannel":
            # `C_SwoopSkill.OnFinishing`, up to the end of the landing clip.
            if not act.flying or act.finish(act, a, b):
                return Status.SUCCESS
            return Status.RUNNING

        if name == "BT.Devour.AfterGrabStartAnimation":
            if act.aim is None:
                return Status.FAILURE
            a.mana = max(0.0, a.mana - act.mana_cost)
            act.swinging = False
            act.holding = True
            b.swallow(a, act.aim)
            if a.on_cast:
                from .mutations import fire_on_cast
                fire_on_cast(b, a, act)
            act.anim_timer = b.animation(a, act, True)
            return Status.SUCCESS
        if name == "BT.Devour.AfterGrabEndAnimation":
            act.anim_timer = BITE_EVERY
            return Status.SUCCESS
        if name == "BT.Devour.OnChannel":
            # `C_DevourSkill.OnChanneling`: a bite a second until the unit in
            # its mouth is dead, by the bite or by something else.
            if act.anim_timer > 0.0:
                act.anim_timer = run_down(act.anim_timer, self.dt)
                return Status.RUNNING
            prey = a.prey
            if prey is None:
                return Status.FAILURE
            if prey.swallowed and prey.hp > 0.0:
                act.effect(act, a, b)
            if prey.swallowed and prey.hp > 0.0:
                act.anim_timer = run_down(BITE_EVERY, self.dt)
                return Status.RUNNING
            a.prey = act.aim = None
            act.holding = False
            act.anim_timer = act.end_clip
            return Status.SUCCESS

        if name == "BT.DefaultAttack.AfterRecoveryAnimation":
            act.swinging = act.casting = act.flying = False
            return Status.SUCCESS

        # The circle of a Cultist or a Scientist. `InProgress` has just seen to
        # it that there is one, or that the unit is past needing it.
        if name.endswith("_Summoner") and a.circle is None:
            return Status.FAILURE
        if name == "BT.Cultist.SetTarget_Summoner":
            act.casting = True
            b.set_out(a)
            return Status.SUCCESS
        if name == "BT.Cultist.FollowPath_Summoner":
            b.walk_to_place(a, act)
            a.intent, a.running = "follow", True
            return Status.RUNNING
        if name == "BT.Cultist.ReadyToAct_Summoner":
            ready = a.circle.summoned or b.circle_ready(a.circle)
            return Status.SUCCESS if ready else Status.RUNNING
        if name == "BT.Cultist.AfterRecoveryAnimation_Summoner":
            act.channelling = True
            return Status.SUCCESS
        if name in ("BT.Cultist.OnChannel", "BT.Scientist.OnChannel"):
            act.channelling = True
            if b.still_channelling(a):
                return Status.RUNNING
            act.channelling = act.swinging = False
            act.anim_timer = act.end_clip
            # A Cultist takes a moment to come round; a Scientist is done.
            act.casting = act.name == "Cultist"
            return Status.SUCCESS

        raise UnknownLeaf(f"action {name!r}")
