"""Residual RL (Silver et al. 2018, "Residual Policy Learning", arXiv:1812.06298; Johannink et al. 2019).

The agent does not choose the battery set-point from scratch. A fixed base controller proposes an action
a_base(s) and the agent learns a correction r(s):

    a = clip(a_base(s) + r(s), -1, 1)

The base controller here is the causal time-of-use rule (baselines/rule_based.py, tuned on validation). It uses
only the previous hour's load/PV, i.e. the same information as the agent, so no extra information is given.
a_base(s) is appended to the observation, so the agent sees what the rule is about to do (Silver et al. do the same).

Why: in v1 the plain agents never learned to store PV surplus (validation diagnosis: SAC charged 0 kWh from PV),
while the rule does exactly that. Starting from the rule, the agent only has to learn a correction.

Training detail that matters (see `prefill_with_base`): the replay buffer is first filled with transitions of the
rule alone. With SB3's default uniformly-random warm-up instead, the critic starts far from the rule: in 11 of the
12 sweep runs with lr <= 1e-3 the best checkpoint stayed within 0.06 pp of the untrained rule (9 of them exactly
the rule) (DAWN, arXiv 2602.10539: "cold start"; data: results/ablation_rsac_warmup.csv).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def combine(base: float, residual, scale: float = 1.0) -> np.ndarray:
    """Final battery set-point = base action + scaled residual, clipped to the action bounds."""
    r = float(np.asarray(residual, dtype=np.float64).reshape(-1)[0])
    return np.array([np.clip(base + scale * r, -1.0, 1.0)], dtype=np.float32)


class ResidualWrapper(gym.Wrapper):
    """Training-time wrapper: the agent's action is a residual on top of `base`, and obs gets a_base appended."""

    def __init__(self, env: gym.Env, base, scale: float = 1.0):
        super().__init__(env)
        self.base, self.scale = base, scale
        low = np.append(env.observation_space.low, -1.0).astype(np.float32)
        high = np.append(env.observation_space.high, 1.0).astype(np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._a_base = 0.0

    def _augment(self, obs, done: bool = False):
        # the base action for the state the agent is about to act in (0 after the last step: never used)
        self._a_base = 0.0 if done else float(self.base.act(obs, self.env.unwrapped)[0])
        return np.append(obs, self._a_base).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if hasattr(self.base, "reset"):
            self.base.reset(self.env.unwrapped)
        return self._augment(obs), info

    def step(self, action):
        a = combine(self._a_base, action, self.scale)
        obs, reward, terminated, truncated, info = self.env.step(a)
        info["base_action"], info["final_action"] = self._a_base, float(a[0])
        return self._augment(obs, terminated or truncated), reward, terminated, truncated, info


def prefill_with_base(model, n_steps: int) -> None:
    """Fill the replay buffer with `n_steps` transitions of the base controller alone (residual = 0).

    Why (DAWN, arXiv 2602.10539, 2026): a residual agent's critic starts with no knowledge of the values around the
    base policy ("cold start"); transitions collected with the base policy anchor it there. Without this, SB3 fills
    the first `learning_starts` steps with uniformly random actions, i.e. rule + random residual in [-1, 1], which is
    data far from the base policy. Silver et al.'s critic-only burn-in is not added: DAWN found it redundant.

    Uses the model's own VecEnv and `replay_buffer.add` exactly like SB3's `_store_transition`: at an episode end the
    VecEnv has already reset, so the true last observation is `info["terminal_observation"]`, and the time-limit flag
    `TimeLimit.truncated` lets the buffer bootstrap through the truncation as in normal training.
    The steps are counted in `model.num_timesteps`, so they are part of the same interaction budget as the agent's.
    """
    env = model.get_env()
    obs = env.reset()
    zero = np.zeros((env.num_envs,) + model.action_space.shape, dtype=np.float32)
    for _ in range(n_steps):
        next_obs, rewards, dones, infos = env.step(zero)
        real_next = next_obs.copy()
        for i, done in enumerate(dones):
            if done:
                real_next[i] = infos[i]["terminal_observation"]
        model.replay_buffer.add(obs, real_next, zero, rewards, dones, infos)
        obs = next_obs
    model.num_timesteps += n_steps


class ResidualPolicy:
    """Evaluation-time equivalent of ResidualWrapper, for `env.evaluation.run_policy` (plain eval env)."""

    def __init__(self, model, base, name: str = "rsac", scale: float = 1.0):
        self.model, self.base, self.name, self.scale = model, base, name, scale

    def reset(self, env):
        if hasattr(self.base, "reset"):
            self.base.reset(env.unwrapped)

    def act(self, obs, env):
        a_base = float(self.base.act(obs, env.unwrapped)[0])
        residual, _ = self.model.predict(np.append(obs, a_base).astype(np.float32), deterministic=True)
        return combine(a_base, residual, self.scale)
