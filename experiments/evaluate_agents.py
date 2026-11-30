"""Evaluate the final RL models (5 seeds per algorithm) ONCE on the test year and compare them with the baselines.

Usage:  python -m experiments.evaluate_agents [--workers 7]
Needs:  runs/final/<algo>_<tag>_s<seed>/best_model.zip (from `run_sweep final`) and results/baselines.csv.
Outputs:
  results/agents_test.csv          one row per (algorithm, seed, group, house): cost, saving %, % of LP saving captured
  results/agents_summary.csv       per algorithm and group: mean over seeds +- 95 % CI (t and bootstrap)
  results/agents_vs_baselines.csv  paired per-house difference (agent seed-mean - baseline), mean +- 95 % CI
  results/agent_trajectories.npz   one test-year trajectory per algorithm (first seen home, first seed)

Statistics. Seeds and homes are two different sources of variation:
  * seed CI  : each seed's saving is averaged over the homes first, then a 95 % CI is taken over the 5 seeds
               (Student-t and percentile bootstrap). This answers "how much does training randomness matter".
  * paired   : for each home, the agent's saving (averaged over seeds) minus a baseline's saving on the SAME home;
               95 % CI over homes. Pairing removes the large home-to-home differences in the bill.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from env.evaluation import mean_ci95, run_policy

FINAL_DIR = Path("runs/final")
OUT = Path("results")
ALGO_ORDER = ["sac", "rsac", "dqn", "mppo", "ppo"]
COMPARE_TO = ["rule_based", "self_consumption_causal", "mpc", "lp_oracle"]


def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95 % CI of the mean (Efron & Tibshirani 1993)."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_run(run_dir: str) -> tuple[list[dict], dict]:
    """Evaluate one trained model on the test year of every home (runs in a worker process)."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import DQN, PPO, SAC

    from agents.policy_adapter import SB3Policy
    from agents.residual import ResidualPolicy
    from baselines import RuleBased
    from env import EnergyEnv, EnvConfig, Tariff, load_data_config, load_houses
    from env.wrappers import DiscreteActionWrapper

    torch.set_num_threads(1)
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text())
    algo = cfg["algo"]
    cls = {"sac": SAC, "rsac": SAC, "dqn": DQN, "ppo": PPO, "mppo": MaskablePPO}[algo]
    model = cls.load(run / "best_model.zip", device="cpu")
    if algo == "rsac":
        # residual SAC: same rule parameters as in training (saved in the run's config), base + residual
        policy = ResidualPolicy(model, RuleBased(**cfg["residual_base"]), name=algo)
    else:
        # discrete agents: index -> set-point, exactly the levels DiscreteActionWrapper used in training
        levels = DiscreteActionWrapper.make_levels(cfg["n_levels"]) if cfg.get("n_levels") else None
        policy = SB3Policy(model, algo, levels, masked=(algo == "mppo"))

    data_cfg = load_data_config()
    tariff = Tariff.from_yaml("configs/tariff_jeju.yaml")
    env_cfg = EnvConfig.from_yaml(**cfg.get("env_overrides", {}))
    groups = {"seen": data_cfg["pool_houses"], "heldout": data_cfg["heldout_houses"]}
    houses = load_houses(groups["seen"] + groups["heldout"], "test", tariff)
    rows, traj = [], {}
    for group, ids in groups.items():
        for i, h in enumerate(ids):
            env = EnergyEnv(houses, tariff, env_cfg, mode="eval", house_id=h)
            record = group == "seen" and i == 0
            r = run_policy(env, policy, record=record)
            rows.append(dict(algo=algo, seed=cfg["seed"], group=group, house=h, total_cost_won=r["total_cost"],
                             nothing_cost_won=r["nothing_cost"], saving_pct=r["saving_pct"]))
            if record:
                traj = {k: v for k, v in r["trajectory"].items()}
                traj["house"] = np.array(h)
    return rows, dict(algo=algo, seed=cfg["seed"], traj=traj)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    runs = sorted(str(p.parent) for p in FINAL_DIR.glob("*/best_model.zip"))
    print(f"evaluating {len(runs)} final models on the test year ...", flush=True)
    rows, trajs = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for run_rows, info in pool.map(evaluate_run, runs):
            rows += run_rows
            print(f"  done {info['algo']} seed {info['seed']}", flush=True)
            if info["traj"] and (info["algo"] not in trajs or info["seed"] < trajs[info["algo"]][0]):
                trajs[info["algo"]] = (info["seed"], info["traj"])
    df = pd.DataFrame(rows)

    # % of the LP oracle's saving that the agent captures, on the same home and test year
    base = pd.read_csv(OUT / "baselines.csv")
    base = base[base.split == "test"]
    lp = base[base.policy == "lp_oracle"].set_index("house")
    lp_saving = lp.nothing_cost_won - lp.total_cost_won
    df["captured_pct"] = 100.0 * (df.nothing_cost_won - df.total_cost_won) / df.house.map(lp_saving)
    df.to_csv(OUT / "agents_test.csv", index=False)

    # (1) seed-level summary: average over homes per seed, then CI over seeds
    summ = []
    for (algo, group), g in df.groupby(["algo", "group"]):
        per_seed = g.groupby("seed")[["saving_pct", "captured_pct"]].mean()
        s_m, s_h = mean_ci95(per_seed.saving_pct)
        b_lo, b_hi = bootstrap_ci(per_seed.saving_pct)
        c_m, c_h = mean_ci95(per_seed.captured_pct)
        summ.append(dict(algo=algo, group=group, n_seeds=len(per_seed), n_houses=g.house.nunique(),
                         saving_pct=s_m, saving_ci95_t=s_h, saving_boot_lo=b_lo, saving_boot_hi=b_hi,
                         seed_min=per_seed.saving_pct.min(), seed_max=per_seed.saving_pct.max(),
                         captured_pct=c_m, captured_ci95_t=c_h))
    summ = pd.DataFrame(summ)
    summ["order"] = summ.algo.map(ALGO_ORDER.index)
    summ = summ.sort_values(["group", "order"], ascending=[False, True]).drop(columns="order")
    summ.to_csv(OUT / "agents_summary.csv", index=False)

    # (2) paired per-home comparison with the baselines (agent averaged over its seeds)
    agent_home = df.groupby(["algo", "group", "house"]).saving_pct.mean().rename("agent").reset_index()
    pairs = []
    for b in COMPARE_TO:
        bh = base[base.policy == b].set_index("house").saving_pct
        for (algo, group), g in agent_home.groupby(["algo", "group"]):
            diff = g.agent.values - g.house.map(bh).values
            m, h = mean_ci95(diff)
            lo, hi = bootstrap_ci(diff)
            pairs.append(dict(algo=algo, group=group, baseline=b, n_houses=len(diff), diff_pp=m, diff_ci95_t=h,
                              diff_boot_lo=lo, diff_boot_hi=hi, agent_better_houses=int((diff > 0).sum())))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / "agents_vs_baselines.csv", index=False)

    np.savez_compressed(OUT / "agent_trajectories.npz",
                        **{f"{a}/{k}": v for a, (_, t) in trajs.items() for k, v in t.items()})
    pd.set_option("display.width", 200)
    print("\nTest year, saving vs do-nothing (mean over seeds, 95 % CI over seeds):")
    print(summ.round(2).to_string(index=False))
    print("\nPaired difference to baselines, percentage points (95 % CI over homes):")
    print(pairs.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
