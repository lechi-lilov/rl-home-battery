"""Where does the gap to the LP oracle come from? A "value of information" decomposition (DIAGNOSTIC ONLY).

Usage:  python -m experiments.value_of_information
Output: results/value_of_information.csv   one row per (split, group, house, policy)

Three controllers that solve the SAME linear program (baselines/lp_optimal.py) with the same physics:
  mpc                   tuned MPC (validation): forecast = average of past days, 48 h horizon, re-plans daily
  mpc_perfect_forecast  identical MPC, but the forecast is the TRUE future load and PV (baselines/mpc.py: MPCPerfect)
  lp_oracle             perfect foresight over the whole evaluation episode at once
mpc -> mpc_perfect_forecast  : value of knowing the future (forecast information)
mpc_perfect_forecast -> lp   : effect of planning only 48 h ahead (finite horizon)

This runs on the test year as well, but it is a baseline diagnostic only: no agent, hyper-parameter or design
choice is made from these numbers. results/baselines.csv is not modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import LPOracle, MPCForecast, MPCPerfect
from baselines.evaluate_baselines import make_envs
from env import EnvConfig, Tariff, load_data_config
from env.evaluation import mean_ci95, run_policy

OUT = Path("results")


def main() -> None:
    data_cfg = load_data_config()
    tariff = Tariff.from_yaml("configs/tariff_jeju.yaml")
    cfg = EnvConfig.from_yaml()
    mpc_params = json.loads((OUT / "mpc_params.json").read_text())
    groups = {"seen": data_cfg["pool_houses"], "heldout": data_cfg["heldout_houses"]}
    policies = [MPCForecast(mpc_params["horizon_hours"], mpc_params["n_days"]),
                MPCPerfect(mpc_params["horizon_hours"]), LPOracle()]

    rows = []
    for split in ("val", "test"):
        envs = make_envs(split, groups["seen"] + groups["heldout"], tariff, cfg)
        for group, ids in groups.items():
            for h in ids:
                res = {p.name: run_policy(envs[h], p) for p in policies}
                lp_saving = res["lp_oracle"]["nothing_cost"] - res["lp_oracle"]["total_cost"]
                # relative tolerance: the LP solver (HiGHS) is exact only to ~1e-9 relative (e.g. 0.0005 won)
                lp_cost = res["lp_oracle"]["total_cost"]
                if lp_cost > res["mpc_perfect_forecast"]["total_cost"] + 1e-6 * abs(lp_cost):
                    raise AssertionError(f"LP oracle worse than a 48 h perfect-forecast MPC (house {h}, {split})")
                for name, r in res.items():
                    rows.append(dict(split=split, group=group, house=h, policy=name,
                                     total_cost_won=r["total_cost"], saving_pct=r["saving_pct"],
                                     captured_pct=100.0 * (r["nothing_cost"] - r["total_cost"]) / lp_saving))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "value_of_information.csv", index=False)

    order = [p.name for p in policies]
    print("saving vs do-nothing, mean +- 95 % CI over homes:")
    for (split, group), g in df.groupby(["split", "group"], sort=False):
        parts = []
        for name in order:
            m, ci = mean_ci95(g[g.policy == name].saving_pct)
            parts.append(f"{name} {m:5.2f}+-{ci:4.2f}")
        print(f"  {split:4s} {group:8s} " + " | ".join(parts))
    print("\ndecomposition of the LP gap (test, mean over homes, percentage points):")
    t = df[df.split == "test"].pivot_table(index=["group", "house"], columns="policy", values="saving_pct")
    for group, g in t.groupby(level="group", sort=False):
        info = np.mean(g.mpc_perfect_forecast - g.mpc)
        horizon = np.mean(g.lp_oracle - g.mpc_perfect_forecast)
        print(f"  {group:8s} forecast information {info:5.2f} pp | finite 48 h horizon {horizon:5.2f} pp")


if __name__ == "__main__":
    main()
