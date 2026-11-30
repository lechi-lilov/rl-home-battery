"""Paired comparison of the agents with the REACTIVE self-consumption baseline (from saved results only).

Usage:  python -m experiments.compare_reactive
Output: results/agents_vs_reactive.csv

The reactive baseline sees the current hour's load and PV, which the agents do not (information advantage), so it
is not one of the main comparisons in experiments/evaluate_agents.py. This script reads results/agents_test.csv
and results/baselines.csv only: nothing is re-run on the test year. Same statistics as evaluate_agents.py.
"""
from __future__ import annotations

import pandas as pd

from env.evaluation import mean_ci95
from experiments.evaluate_agents import bootstrap_ci


def main() -> None:
    agents = pd.read_csv("results/agents_test.csv")
    base = pd.read_csv("results/baselines.csv")
    reactive = base[(base.split == "test") & (base.policy == "self_consumption")].set_index("house").saving_pct
    per_home = agents.groupby(["algo", "group", "house"]).saving_pct.mean().reset_index()   # mean over the 5 seeds
    rows = []
    for (algo, group), g in per_home.groupby(["algo", "group"]):
        diff = g.saving_pct.values - g.house.map(reactive).values
        m, h = mean_ci95(diff)
        lo, hi = bootstrap_ci(diff)
        rows.append(dict(algo=algo, group=group, baseline="self_consumption (reactive)", n_houses=len(diff),
                         diff_pp=m, diff_ci95_t=h, diff_boot_lo=lo, diff_boot_hi=hi,
                         agent_better_houses=int((diff > 0).sum())))
    out = pd.DataFrame(rows)
    out.to_csv("results/agents_vs_reactive.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
