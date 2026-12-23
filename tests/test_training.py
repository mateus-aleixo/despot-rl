"""Both trainers run end to end, on a CPU, on the made-up game of toy_game.py.

A few updates each: enough to show that the script still starts, plays, updates
its network and writes a checkpoint that loads, and that `--seed` repeats a run.
Whether an agent learns anything is a question for a real run.
"""
import sys

import pytest
import torch

from rl import train, train_placement
from rl.env import DespotRunEnv
from rl.place_policy import load_placement


@pytest.fixture
def run(toy_tables, monkeypatch, tmp_path, capsys):
    """Runs a trainer's command line and returns the checkpoint it wrote."""
    def go(trainer, out, *options):
        path = tmp_path / out
        argv = [trainer.__name__, "--source", "install", "--out", str(path), *map(str, options)]
        monkeypatch.setattr(sys, "argv", argv)
        trainer.main()
        assert "trained" in capsys.readouterr().out
        return torch.load(path, map_location="cpu", weights_only=True)
    return go


def same(a, b):
    assert a.keys() == b.keys()
    return all(torch.equal(a[k], b[k]) for k in a)


def finite(weights):
    return all(torch.isfinite(w).all() for w in weights.values())


# Two updates of four environments by 32 steps.
PPO = ("--steps", 256, "--envs", 4, "--horizon", 32, "--epochs", 2)


def test_ppo_trains_and_its_checkpoint_plays(run, toy_tables, tmp_path):
    ck = run(train, "ppo.pt", *PPO, "--checkpoint-every", 128)
    env = DespotRunEnv(tables=toy_tables, seed=0)
    assert (ck["obs_dim"], ck["n_actions"]) == (env.obs_dim, env.n_actions)

    first = torch.load(tmp_path / "ppo.128.pt", weights_only=True)["model"]
    assert finite(ck["model"])
    # The second update moved every layer.
    assert not any(torch.equal(first[k], ck["model"][k]) for k in first)

    model = train.ActorCritic(ck["obs_dim"], ck["n_actions"])
    model.load_state_dict(ck["model"])
    level, _ = train.evaluate(model, toy_tables, torch.device("cpu"), episodes=1)
    assert level >= 0


def test_a_ppo_run_repeats_from_its_seed(core, run, monkeypatch):
    # The games played before and after training change no weight and take most
    # of the time.
    monkeypatch.setattr(train, "random_baseline", lambda *a, **k: 0.0)
    monkeypatch.setattr(train, "evaluate", lambda *a, **k: (0.0, 0.0))
    runs = [run(train, f"{i}.pt", *PPO, "--fast-core", "--seed", seed)["model"]
            for i, seed in enumerate((3, 3, 4))]
    assert same(runs[0], runs[1])
    assert not same(runs[0], runs[2])


# Four updates of sixteen episodes, after two epochs of copying the heuristic.
PLACEMENT = ("--episodes", 64, "--envs", 16, "--group", 4, "--scenarios", 12,
             "--eval-scenarios", 4, "--epochs", 2, "--clone-epochs", 2, "--hidden", 16)


def test_placement_trains_and_repeats_from_its_seed(core, run, tmp_path):
    runs = [run(train_placement, f"{i}.pt", *PLACEMENT, "--seed", seed,
                "--cache", tmp_path / f"scenarios{i}.pkl")
            for i, seed in enumerate((3, 3, 4))]
    a, b, c = (r["model"] for r in runs)
    assert finite(a)
    assert same(a, b)
    assert not same(a, c)

    learned = load_placement(str(tmp_path / "0.pt"))
    assert same(learned.net.state_dict(), a)
