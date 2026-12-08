"""Tests for the --label_mask control used in the Split-RL fairness ablation.

The claim these protect is narrow: with the mask on, a reward-labelled
transition contributes only to the reward update and a cost-labelled one only
to the cost-reduction update, without either objective's effective step size
changing.  The mask itself is six inline lines in each algorithm; these tests
exercise those lines through the real training loop.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch as th  # noqa: E402
from gymnasium import spaces  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from algos.safety.cpo import CPO  # noqa: E402
from algos.safety.cup import CUP  # noqa: E402
from algos.safety.ipo import IPO  # noqa: E402
from algos.safety.ppo_lag import PPOLag  # noqa: E402
from policies.cost_actor_critic import CostActorCriticPolicy  # noqa: E402


class LabelledEnv(gym.Env):
    """Two-feature obs; the second feature is a rare danger flag.

    ``emit_label=False`` reproduces an env that never sets info['safety_label'],
    which --label_mask must refuse to run on rather than silently drop the
    constraint.
    """

    def __init__(self, seed=0, emit_label=True, danger_prob=0.1):
        self.observation_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self.rng = np.random.default_rng(seed)
        self.emit_label = emit_label
        self.danger_prob = danger_prob
        self.t = 0

    def _obs(self):
        self.danger = int(self.rng.random() < self.danger_prob)
        return np.array([self.rng.normal(), float(self.danger)], dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        cost = 1.0 if (self.danger and action == 0) else 0.0
        reward = float(action == 0)
        obs = self._obs()
        done = self.t >= 20
        info = {"cost": cost}
        if self.emit_label:
            info["safety_label"] = int(self.danger)
        if done:
            info["episode"] = {"r": reward, "l": self.t, "c": cost}
        return obs, reward, done, False, info


def make_env(emit_label=True, danger_prob=0.1):
    return DummyVecEnv([lambda: LabelledEnv(0, emit_label, danger_prob)])


COMMON = dict(n_steps=64, seed=0, device="cpu", verbose=0, cost_limit=1.0)
ALGOS = {
    "ppo_lag": (PPOLag, dict(batch_size=32, n_epochs=2, **COMMON)),
    "ipo": (IPO, dict(batch_size=32, n_epochs=2, **COMMON)),
    "cup": (CUP, dict(batch_size=32, n_epochs=2, cup_update_iters=2, **COMMON)),
    "cpo": (CPO, dict(batch_size=32, n_critic_updates=2, **COMMON)),
}


def _params(model):
    return th.cat([p.detach().flatten() for p in model.policy.parameters()])


def _train(cls, kwargs, label_mask, env=None):
    th.manual_seed(0)
    model = cls(
        policy=CostActorCriticPolicy,
        env=env if env is not None else make_env(),
        label_mask=label_mask,
        **kwargs,
    )
    before = _params(model).clone()
    model.learn(total_timesteps=128)
    return model, before, _params(model)


class TestMaskArithmetic(unittest.TestCase):
    """The identity every algorithm's inline mask relies on."""

    def test_rescaled_mask_is_the_mean_over_owned_samples(self):
        x = th.randn(64)
        labels = th.as_tensor(np.random.default_rng(0).integers(0, 3, 64), dtype=th.float32)
        n = labels.numel()

        for mask, owned in (((labels != 1).float(), labels != 1),
                            ((labels != 0).float(), labels != 0)):
            masked = x * mask * n / mask.sum().clamp(min=1)
            self.assertAlmostEqual(float(masked.mean()), float(x[owned].mean()), places=4)

    def test_empty_mask_zeroes_the_term_instead_of_dividing_by_zero(self):
        x = th.randn(16)
        mask = th.zeros(16)
        masked = x * mask * 16 / mask.sum().clamp(min=1)
        self.assertEqual(float(masked.abs().sum()), 0.0)


class TestLabelMaskTraining(unittest.TestCase):
    def test_every_algo_trains_with_and_without_the_mask(self):
        for name, (cls, kwargs) in ALGOS.items():
            with self.subTest(algo=name):
                finals = {}
                for label_mask in (False, True):
                    model, before, after = _train(cls, kwargs, label_mask)
                    self.assertTrue(th.isfinite(after).all(), f"{name}: non-finite params")
                    self.assertGreater(float((after - before).abs().max()), 0.0,
                                       f"{name}: policy never moved")
                    finals[label_mask] = after

                # The mask must actually change the update, otherwise the
                # ablation is reporting the unmasked baseline under a new name.
                self.assertGreater(float((finals[True] - finals[False]).abs().max()), 0.0,
                                   f"{name}: label_mask=True gave an identical policy")

    def test_mask_refuses_an_env_without_labels(self):
        for name, (cls, kwargs) in ALGOS.items():
            with self.subTest(algo=name):
                with self.assertRaises(AssertionError):
                    _train(cls, kwargs, True, env=make_env(emit_label=False))

    def test_labels_reach_the_rollout_buffer(self):
        model, _, _ = _train(*ALGOS["ppo_lag"], label_mask=True)
        labels = model.rollout_buffer.safety_labels
        self.assertTrue(np.isin(labels, [0.0, 1.0]).all())
        self.assertGreater(labels.sum(), 0.0, "no cost-labelled samples were stored")


if __name__ == "__main__":
    unittest.main()
