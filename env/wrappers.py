"""Discrete-action version of the environment, used for DQN and (categorical / maskable) PPO."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DiscreteActionWrapper(gym.ActionWrapper):
    """Action k in {0..n-1} -> battery set-point linspace(-1, 1, n)[k].

    n must be odd so that "do nothing" (0.0) is one of the actions.
    """

    def __init__(self, env: gym.Env, n_levels: int = 5):
        super().__init__(env)
        if n_levels % 2 == 0 or n_levels < 3:
            raise ValueError("n_levels must be odd and >= 3")
        self.levels = self.make_levels(n_levels)
        self.action_space = spaces.Discrete(n_levels)

    @staticmethod
    def make_levels(n_levels: int) -> np.ndarray:
        return np.linspace(-1.0, 1.0, n_levels, dtype=np.float32)

    def action(self, act):
        return np.array([self.levels[int(act)]], dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        """Used by MaskablePPO (sb3-contrib): see `valid_level_mask`."""
        return valid_level_mask(self.levels, self.env.unwrapped)


def valid_level_mask(levels: np.ndarray, env, tol: float = 1e-6) -> np.ndarray:
    """True for every set-point that can actually change the battery in the current state.

    At the upper SoC bound every charging level is clipped to zero power, so it is the same action as
    "idle"; likewise for discharging at the lower bound. Masking these duplicates of "idle" is invalid-action
    masking (Huang & Ontanon, FLAIRS 2022). "Idle" itself is never masked, so at least one action is valid.
    """
    mask = np.ones(len(levels), dtype=bool)
    if env.soc >= env.soc_hi - tol:
        mask[levels > 0] = False
    if env.soc <= env.soc_lo + tol:
        mask[levels < 0] = False
    return mask
