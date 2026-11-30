"""Residual RL wrapper: zero residual must reproduce the base rule, and training / evaluation must agree."""
import json
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from agents.residual import ResidualPolicy, ResidualWrapper, combine, prefill_with_base
from baselines import RuleBased
from env import EnergyEnv, EnvConfig, Tariff, load_data_config, load_houses
from env.evaluation import run_policy

POOL = load_data_config()["pool_houses"]


@pytest.fixture(scope="module")
def setup():
    tariff = Tariff.from_yaml("configs/tariff_jeju.yaml")
    houses = load_houses(POOL[:2], "val", tariff)
    rule = RuleBased(**json.loads(Path("results/rule_based_params.json").read_text()))
    return tariff, houses, rule


class ConstantModel:
    """Stands in for an SB3 model: always predicts the same residual."""

    def __init__(self, value):
        self.value = value

    def predict(self, obs, deterministic=True):
        return np.array([self.value], dtype=np.float32), None


def test_check_env(setup):
    tariff, _, rule = setup
    train = load_houses(POOL[:1], "train", tariff)   # train mode needs full 7-day episodes (validation segments are 7 days)
    check_env(ResidualWrapper(EnergyEnv(train, tariff, EnvConfig(), mode="train"), rule), skip_render_check=True)


def test_combine_clips():
    assert combine(0.8, [0.5])[0] == pytest.approx(1.0)
    assert combine(-0.8, [-0.5])[0] == pytest.approx(-1.0)
    assert combine(0.2, [-0.3])[0] == pytest.approx(-0.1)


def test_zero_residual_is_the_rule(setup):
    tariff, houses, rule = setup
    env = EnergyEnv(houses, tariff, EnvConfig.from_yaml(), mode="eval", house_id=POOL[0])
    rule_cost = run_policy(env, rule)["total_cost"]
    res_cost = run_policy(env, ResidualPolicy(ConstantModel(0.0), rule))["total_cost"]
    assert res_cost == pytest.approx(rule_cost, rel=1e-9)


def test_wrapper_matches_eval_policy(setup):
    """The training wrapper and the evaluation policy apply the same action in the same state."""
    tariff, houses, rule = setup
    cfg = EnvConfig.from_yaml()
    wrapped = ResidualWrapper(EnergyEnv(houses, tariff, cfg, mode="eval", house_id=POOL[0]), rule)
    plain = EnergyEnv(houses, tariff, cfg, mode="eval", house_id=POOL[0])
    policy = ResidualPolicy(ConstantModel(0.3), rule)
    obs_w, _ = wrapped.reset(seed=0, options={"segment": 0})
    obs_p, _ = plain.reset(seed=0, options={"segment": 0})
    for _ in range(48):
        assert obs_w[-1] == pytest.approx(float(rule.act(obs_p, plain)[0]))   # base action is in the observation
        a_eval = policy.act(obs_p, plain)
        obs_w, _, _, _, info = wrapped.step(np.array([0.3], dtype=np.float32))
        obs_p, *_ = plain.step(a_eval)
        assert info["final_action"] == pytest.approx(float(a_eval[0]))
        np.testing.assert_allclose(obs_w[:-1], obs_p)


def test_prefill_stores_base_policy_transitions(setup):
    """Warm-up data: residual 0 (= the rule), correct episode ends, and the steps count towards the budget."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.monitor import Monitor

    tariff, _, rule = setup
    train = load_houses(POOL[:1], "train", tariff)
    env = Monitor(ResidualWrapper(EnergyEnv(train, tariff, EnvConfig.from_yaml(), mode="train"), rule))
    model = SAC("MlpPolicy", env, seed=0, device="cpu", buffer_size=1000, learning_starts=5000)
    horizon = EnvConfig.from_yaml().episode_days * 24       # training episode length (set on reset)
    n = 2 * horizon + 10                                     # crosses two episode ends
    prefill_with_base(model, n)

    buf = model.replay_buffer
    assert buf.pos == n and model.num_timesteps == n
    np.testing.assert_array_equal(buf.actions[:n], 0.0)      # only the rule acted
    ends = np.flatnonzero(buf.dones[:n, 0])
    np.testing.assert_array_equal(ends, [horizon - 1, 2 * horizon - 1])
    assert buf.timeouts[ends, 0].all()                       # time limit -> bootstrapped, as in normal training
    # the stored next state of an episode end is the real last state, not the next episode's first state
    assert not np.allclose(buf.next_observations[ends[0], 0], buf.observations[ends[0] + 1, 0])
    # inside an episode, next state of step t is the state of step t+1
    np.testing.assert_allclose(buf.next_observations[5, 0], buf.observations[6, 0])
