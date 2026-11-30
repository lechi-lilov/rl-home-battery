"""Create the figures used in the README / report from the data and result files.

Usage:  python -m scripts.make_figures   (reads results/ and models/ only; no PyTorch needed)
Colours follow a validated categorical palette (blue, orange, aqua, yellow) on a light surface.
Contrast of aqua/yellow is below 3:1, so every series is also named by a legend AND a direct label.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from env import Tariff, load_data_config
from env.data import DEFAULT_CSV, split_days

OUT = Path("docs/img")
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#898781"
POLICY_STYLE = {   # colour + marker, so identity never relies on colour alone
    "do_nothing": ("Do nothing", GRAY, "o"),
    "self_consumption_causal": ("Self-consumption (causal)", BLUE, "s"),
    "rule_based": ("Rule-based (tuned, causal)", ORANGE, "^"),
    "mpc": ("MPC (7-day forecast, causal)", MAGENTA, "P"),
    "self_consumption": ("Self-consumption (reactive)", YELLOW, "v"),
    "lp_oracle": ("LP oracle (perfect foresight)", AQUA, "D"),
}
BAND_FILL = {"light": "#eef4fb", "mid": "#fbf6ea", "peak": "#fbeeea"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def shade_bands(ax, ymax):
    """Light / mid / peak hour bands of the Jeju residential tariff."""
    for (a, b), key, label in [((0, 8), "light", "light load"), ((8, 16), "mid", "mid load"),
                               ((16, 22), "peak", "peak load"), ((22, 24), "light", None)]:
        ax.axvspan(a, b, color=BAND_FILL[key], zorder=0, lw=0)
        if label:
            ax.text((a + b) / 2, ymax, label, ha="center", va="top", color=INK2, fontsize=9)


# ---------------------------------------------------------------- figure 1: agent-environment loop
def fig_loop():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.3, 4.6)

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=SURFACE, ec=color, lw=2))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(x + 0.2, y + h - 0.65, "\n".join(lines), ha="left", va="top", fontsize=9.2, color=INK2, linespacing=1.5)

    box(0.2, 1.0, 3.3, 3.2, "RL agent", ["SAC, residual SAC  (continuous)", "DQN, MaskablePPO  (11 levels)", "",
                                          "learns a policy  a = π(s)", "from 21 months of training data"], BLUE)
    box(6.5, 1.0, 3.3, 3.2, "Environment", ["home + 10 kWh / 5 kW battery", "90 % round-trip efficiency",
                                            "PV + household load (Ausgrid)", "KEPCO time-of-use tariff", "",
                                            "1 step = 1 hour"], ORANGE)
    # (start, end, label, y): action goes agent -> environment, reward and state come back
    for (x0, x1, txt, y) in [(3.55, 6.45, "action a_t = battery power", 3.45),
                             (6.45, 3.55, "reward r_t = money saved", 2.65),
                             (6.45, 3.55, "next state s_{t+1}", 1.85)]:
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18, color=INK2, lw=1.8))
        ax.text(5.0, y + 0.14, txt, ha="center", va="bottom", color=INK, fontsize=9.6)
    ax.text(0.2, 0.62, "State:   hour & season (sin/cos), weekend, battery charge, tariff price now + next 5 h, "
            "previous-hour load and PV", color=INK2, fontsize=9)
    ax.text(0.2, 0.28, "Reward:  bill without battery − bill with battery (this hour), plus the change in value of the "
            "stored energy (potential-based shaping)", color=INK2, fontsize=9)
    ax.text(0.2, -0.06, "Inverter (v2): battery discharge is capped at the home's current net load, so it never "
            "feeds the grid", color=INK2, fontsize=9)
    ax.set_title("What the agent sees, does and gets", loc="left")
    save(fig, "loop.png")


# ---------------------------------------------------------------- figure 2: tariff
def fig_tariff():
    t = Tariff.from_yaml("configs/tariff_jeju.yaml")
    hours = np.arange(25)
    fig, ax = plt.subplots(figsize=(9, 4))
    ymax = 245
    shade_bands(ax, ymax)
    for month, color, marker, label in [(4, BLUE, "o", "Spring / autumn"), (7, ORANGE, "s", "Summer / winter")]:
        y = np.append(t.table[month], t.table[month][0])
        ax.step(hours, y, where="post", color=color, marker=marker, markevery=4, ms=6, label=label, zorder=3)
    ax.text(24.2, t.table[7][0] + 2, "summer / winter", color=INK, fontsize=9, va="bottom", ha="right")
    ax.text(24.2, t.table[4][0] - 3, "spring / autumn", color=INK, fontsize=9, va="top", ha="right")
    ax.set_xlim(0, 24); ax.set_ylim(100, ymax); ax.set_xticks(range(0, 25, 2))
    ax.set_xlabel("hour of day"); ax.set_ylabel("won / kWh")
    ax.set_title("In summer/winter, evening electricity costs 59 % more than night electricity")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), ncol=2)
    save(fig, "tariff.png")


# ---------------------------------------------------------------- figure 3: data profile
def fig_data():
    cfg = load_data_config()
    df = pd.read_csv(DEFAULT_CSV, parse_dates=["timestamp"])
    train_days = split_days("train", cfg)
    df = df[df.customer.isin(cfg["pool_houses"]) & df.timestamp.dt.normalize().isin(train_days)]
    prof = df.assign(h=df.timestamp.dt.hour).groupby("h")[["load_kw", "pv_kw"]].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ymax = 1.55
    shade_bands(ax, ymax)
    ax.plot(prof.index, prof.load_kw, color=BLUE, marker="o", markevery=3, ms=6, label="Household load", zorder=3)
    ax.plot(prof.index, prof.pv_kw, color=ORANGE, marker="s", markevery=3, ms=6, label="Rooftop PV output", zorder=3)
    ax.text(prof.load_kw.idxmax() + 0.3, prof.load_kw.max() + 0.03, "evening load peak", color=INK, fontsize=9)
    ax.text(prof.pv_kw.idxmax() + 0.5, prof.pv_kw.max() + 0.03, "PV peak at noon", color=INK, fontsize=9)
    ax.set_xlim(0, 23); ax.set_ylim(0, ymax); ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day (local clock time)"); ax.set_ylabel("average power, kW")
    ax.set_title("PV peaks at noon, but the home's load peaks in the evening")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    save(fig, "data_profile.png")


# ---------------------------------------------------------------- figure 4: baseline results
def fig_baselines():
    df = pd.read_csv("results/baselines.csv")
    summ = pd.read_csv("results/baselines_summary.csv")
    order = ["lp_oracle", "self_consumption", "mpc", "rule_based", "self_consumption_causal", "do_nothing"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    n = df[df.split == "test"].groupby("group").house.nunique()
    for ax, group, title in zip(axes, ["seen", "heldout"], [f"{n['seen']} homes used in training",
                                                            f"{n['heldout']} homes never seen in training"]):
        for i, p in enumerate(order):
            label, color, marker = POLICY_STYLE[p]
            d = df[(df.split == "test") & (df.group == group) & (df.policy == p)]
            ax.scatter(d.saving_pct, i + rng.uniform(-0.18, 0.18, len(d)), s=26, color=color, alpha=0.45, marker=marker,
                       zorder=2, edgecolor=SURFACE, linewidth=0.5)
            s = summ[(summ.split == "test") & (summ.group == group) & (summ.policy == p)].iloc[0]
            ax.errorbar(s.saving_pct, i, xerr=s.saving_ci95 if np.isfinite(s.saving_ci95) else 0, fmt=marker, color=color,
                        ms=9, capsize=4, lw=2, zorder=3, mec=SURFACE)
            ax.text(s.saving_pct + (s.saving_ci95 if np.isfinite(s.saving_ci95) else 0) + 1, i + 0.3,
                    f"{s.saving_pct:.1f} %", color=INK, fontsize=9, va="center")
        ax.set_yticks(range(len(order))); ax.set_yticklabels([POLICY_STYLE[p][0] for p in order])
        ax.tick_params(labelleft=(ax is axes[0]))
        ax.set_title(title, fontsize=11); ax.set_xlabel("cost saving vs. no battery use, % (test year)")
        ax.grid(axis="y", visible=False); ax.set_ylim(-0.6, len(order) - 0.4)
    shown = df[(df.split == "test") & df.policy.isin(order)].saving_pct
    axes[0].set_xlim(min(-3.0, shown.min() - 2), shown.max() + 6)   # every home stays inside the plot
    t = summ[(summ.split == "test") & (summ.group == "seen")].set_index("policy")
    best_causal = t.loc[["self_consumption_causal", "rule_based", "mpc"], "saving_pct"].max()
    fig.suptitle(f"Perfect foresight saves {t.loc['lp_oracle', 'saving_pct']:.0f} % of the bill; with only the information "
                 f"the agent has, the best baseline saves {best_causal:.0f} %",
                 x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.03)
    fig.text(0.125, -0.04, "Dots = individual homes, marker + bar = mean ± 95 % CI over homes (Student t). Test year Jul 2012 – Jun 2013. "
             "Causal = uses the previous hour, like the RL agent; reactive = also sees the current hour.", color=INK2, fontsize=9)
    save(fig, "baselines.png")


# ---------------------------------------------------------------- figure 5: three days, battery state of charge
def pick_typical_days(tr, house: int, cfg_export_price: float = 0.0):
    """Selection rule (fixed, not hand-picked): the test day on which the oracle's saving is closest to its
    median daily saving is the MIDDLE day of the 3-day window."""
    df = pd.read_csv(DEFAULT_CSV, parse_dates=["timestamp"])
    g = df[df.customer == house].set_index("timestamp")
    ts = pd.Timestamp("2010-07-01") + pd.to_timedelta(tr["lp_oracle/index"], unit="h")
    net = g.loc[ts, "load_kw"].to_numpy() - g.loc[ts, "pv_kw"].to_numpy()
    price = tr["lp_oracle/price"]
    nothing = price * np.maximum(net, 0) - cfg_export_price * np.maximum(-net, 0)
    lp = price * tr["lp_oracle/grid_import_kwh"] - cfg_export_price * tr["lp_oracle/grid_export_kwh"]
    daily = pd.Series(nothing - lp, index=ts).groupby(ts.normalize()).sum()
    mid = (daily - daily.median()).abs().idxmin()
    first = min(max(mid - pd.Timedelta(days=1), daily.index[0]), daily.index[-3])
    return ts, first



# ================================================================ RL results (read results/ and models/ only)
AGENT_STYLE = {   # fixed order and colour per algorithm in every figure (validated palette; marker = second cue)
    "rsac": ("Residual SAC", BLUE, "o"),
    "sac": ("SAC", ORANGE, "s"),
    "dqn": ("DQN", AQUA, "^"),
    "mppo": ("MaskablePPO", YELLOW, "D"),
}
GROUP_TITLE = {"seen": "10 homes used in training", "heldout": "24 homes never seen in training"}


def ci95(x):
    """Mean and half-width of the 95 % Student-t interval (same as env.evaluation.mean_ci95)."""
    from env.evaluation import mean_ci95
    return mean_ci95(x)


def label_ends(ax, x, ends, min_gap):
    """Direct labels at the right end of lines, nudged apart when they would overlap."""
    placed = []
    for name, y in sorted(ends.items(), key=lambda kv: kv[1]):
        while any(abs(y - q) < min_gap for q in placed):
            y += min_gap
        placed.append(y)
        ax.text(x, y, name, color=INK, fontsize=9, va="center")


# ---------------------------------------------------------------- learning curves (final runs, 5 seeds)
def read_curve(path):
    p = pd.read_csv(path)
    return p.groupby("timesteps", as_index=False).last()   # the training-end evaluation repeats the last step


def fig_learning_curves():
    fin = pd.read_csv("results/final_runs.csv")
    bs = pd.read_csv("results/baselines_summary.csv")
    ref = bs[(bs.split == "val") & (bs.group == "seen")].set_index("policy").saving_pct
    grid = np.arange(50_000, 500_001, 50_000)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ends = {}
    for algo, (label, color, marker) in AGENT_STYLE.items():
        curves = [read_curve(Path("models") / r / "progress.csv") for r in fin[fin.algo == algo].run]
        y = np.array([np.interp(grid, c.timesteps, c.val_saving_pct) for c in curves])
        stats = np.array([ci95(col) for col in y.T])
        ax.fill_between(grid, stats[:, 0] - stats[:, 1], stats[:, 0] + stats[:, 1], color=color, alpha=0.15, lw=0)
        ax.plot(grid, stats[:, 0], color=color, marker=marker, ms=7, label=label, zorder=3)
        ends[label] = stats[-1, 0]
    for p, name in [("rule_based", "rule-based"), ("mpc", "MPC")]:
        ax.axhline(ref[p], color=MUTED, lw=1.2, ls="--", zorder=1)
        ax.text(grid[0], ref[p] + 0.08, name, color=INK2, fontsize=9, va="bottom")
    label_ends(ax, grid[-1] + 8_000, ends, 0.35)
    ax.set_xlim(40_000, 560_000)
    ax.set_xticks(grid[1::2]); ax.set_xticklabels([f"{g // 1000}k" for g in grid[1::2]])
    ax.set_xlabel("environment steps (hours of experience); residual SAC's first 20k are the rule warm-up")
    ax.set_ylabel("validation saving vs. no battery, %")
    ax.set_title("Residual SAC is ahead from the first evaluation; the others end near or below the baselines")
    ax.legend(loc="lower right", ncol=4)
    fig.text(0.125, -0.04, "Line = mean of 5 seeds (100-104), band = 95 % CI over seeds. Validation weeks of the 10 training "
             "homes; validation numbers include an end-of-week stored-energy credit (~1 pp for the rule).",
             color=INK2, fontsize=8.5)
    save(fig, "learning_curves.png")


# ---------------------------------------------------------------- hyper-parameter sweep
def fig_hyperparams():
    s = pd.read_csv("results/sweep_summary.csv")
    sel = pd.read_json("results/selected_configs.json")
    lrs = sorted(s.lr.unique()); gammas = sorted(s.gamma.unique(), reverse=True)
    vmin, vmax = s.mean_best_val.min(), s.mean_best_val.max()
    cmap = plt.get_cmap("Blues")
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
    for ax, algo in zip(axes, AGENT_STYLE):
        d = s[s.algo == algo].set_index(["gamma", "lr"]).mean_best_val
        m = np.full((len(gammas), len(lrs)), np.nan)
        for i, g in enumerate(gammas):
            for j, lr in enumerate(lrs):
                if (g, lr) in d.index:
                    m[i, j] = d[(g, lr)]
        ax.imshow(m, cmap=cmap, vmin=vmin - 1.0, vmax=vmax, aspect="auto")
        for i in range(len(gammas)):
            for j in range(len(lrs)):
                if np.isnan(m[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", color=MUTED, fontsize=9)
                else:
                    dark = (m[i, j] - (vmin - 1.0)) / (vmax - vmin + 1.0) > 0.6
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                            color=SURFACE if dark else INK)
        i, j = gammas.index(sel[algo]["gamma"]), lrs.index(sel[algo]["lr"])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2.2))
        ax.set_xticks(range(len(lrs))); ax.set_xticklabels([f"{lr:g}" for lr in lrs])
        ax.set_yticks(range(len(gammas))); ax.set_yticklabels([f"{g:g}" for g in gammas])
        ax.set_title(AGENT_STYLE[algo][0], fontsize=11); ax.set_xlabel("learning rate"); ax.grid(False)
    axes[0].set_ylabel("discount factor γ")
    fig.suptitle("Every selected setting (boxed) beats all of its neighbours that were tried",
                 x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(0.125, -0.06, "Cell = best validation saving (%), mean of 2 tuning seeds (0, 1). '–' = not run: the grid "
             "(4 lr x 2 γ) was extended only where the best point lay on its edge (γ 0.95 / 0.995 / 0.998).",
             color=INK2, fontsize=8.5)
    save(fig, "hyperparameters.png")


# ---------------------------------------------------------------- test-year results
TEST_ORDER = ["lp_oracle", "self_consumption", "rsac", "dqn", "sac", "mpc", "rule_based", "mppo",
              "self_consumption_causal"]
BASE_NAME = {"lp_oracle": "LP oracle (perfect foresight)", "self_consumption": "Self-consumption (reactive*)",
             "mpc": "MPC (forecast, tuned)", "rule_based": "Rule-based (tuned)",
             "self_consumption_causal": "Self-consumption (causal)"}


def fig_test_results():
    ag = pd.read_csv("results/agents_summary.csv")
    bs = pd.read_csv("results/baselines_summary.csv")
    bs = bs[bs.split == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, sharex=True)
    for ax, group in zip(axes, ["seen", "heldout"]):
        for i, key in enumerate(TEST_ORDER):
            y = len(TEST_ORDER) - 1 - i
            if key in AGENT_STYLE:
                label, color, marker = AGENT_STYLE[key]
                r = ag[(ag.algo == key) & (ag.group == group)].iloc[0]
                ax.errorbar(r.saving_pct, y, xerr=r.saving_ci95_t, fmt=marker, color=color, ms=9, capsize=4,
                            lw=2, mec=SURFACE, zorder=3)
                ax.text(r.saving_pct + r.saving_ci95_t + 0.6, y, f"{r.saving_pct:.1f} %", va="center", fontsize=9)
            else:
                v = bs[(bs.policy == key) & (bs.group == group)].saving_pct.iloc[0]
                ax.plot(v, y, marker="|", ms=16, mew=2.5, color=MUTED, zorder=3)
                ax.text(v + 0.6, y, f"{v:.1f} %", va="center", fontsize=9, color=INK2)
        ax.set_title(GROUP_TITLE[group], fontsize=11)
        ax.set_xlabel("cost saving vs. no battery, % (test year Jul 2012 – Jun 2013)")
        ax.grid(axis="y", visible=False); ax.set_xlim(0, 31)
    axes[0].set_yticks(range(len(TEST_ORDER)))
    axes[0].set_yticklabels([AGENT_STYLE[k][0] if k in AGENT_STYLE else BASE_NAME[k] for k in reversed(TEST_ORDER)])
    r = ag[(ag.algo == "rsac")].set_index("group").captured_pct
    fig.suptitle(f"Residual SAC saves the most of all controllers except the oracle; it captures {r['seen']:.0f} % / "
                 f"{r['heldout']:.0f} % of the oracle's saving", x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.03)
    fig.text(0.125, -0.05, "RL agents: mean of 5 seeds ± 95 % CI over seeds. Grey ticks: baselines (deterministic, mean over "
             "homes). *Reactive self-consumption also sees the current hour's load, which the agents do not.",
             color=INK2, fontsize=8.5)
    save(fig, "test_results.png")


def fig_paired():
    pr = pd.read_csv("results/agents_vs_baselines.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, sharex=True)
    for ax, base, name in zip(axes, ["rule_based", "mpc"], ["rule-based", "MPC"]):
        for i, algo in enumerate(AGENT_STYLE):
            label, color, marker = AGENT_STYLE[algo]
            for dy, group, filled in [(0.15, "seen", True), (-0.15, "heldout", False)]:
                r = pr[(pr.algo == algo) & (pr.baseline == base) & (pr.group == group)].iloc[0]
                y = len(AGENT_STYLE) - 1 - i + dy
                ax.errorbar(r.diff_pp, y, xerr=r.diff_ci95_t, fmt=marker, color=color, ms=8, capsize=3, lw=1.8,
                            mfc=color if filled else SURFACE, mec=color, zorder=3)
                ax.text(5.6, y, f"{r.agent_better_houses}/{r.n_houses}", va="center", fontsize=8.5, color=INK2)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(f"agent − {name}", fontsize=11); ax.set_xlim(-6, 6.6)
        ax.set_xlabel("difference in saving, percentage points (same home, test year)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(AGENT_STYLE)))
    axes[0].set_yticklabels([AGENT_STYLE[a][0] for a in reversed(list(AGENT_STYLE))])
    fig.suptitle("Only residual SAC is clearly better than the rule in both home groups",
                 x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.text(0.125, -0.07, "Filled marker = 10 training homes, open marker = 24 unseen homes; bar = 95 % CI over homes of the "
             "paired difference (agent averaged over its 5 seeds). Right: homes where the agent is better.",
             color=INK2, fontsize=8.5)
    save(fig, "paired_differences.png")


# ---------------------------------------------------------------- what the agent does: three test days
def fig_days():
    tb = np.load("results/baseline_trajectories.npz")
    ta = np.load("results/agent_trajectories.npz")
    house = int(tb["house"])
    assert int(ta["rsac/house"]) == house and np.array_equal(ta["rsac/index"], tb["lp_oracle/index"])
    ts, first = pick_typical_days(tb, house)
    sel = (ts >= first) & (ts < first + pd.Timedelta(days=3))
    x = np.arange(sel.sum())
    df = pd.read_csv(DEFAULT_CSV, parse_dates=["timestamp"])
    g = df[df.customer == house].set_index("timestamp").loc[ts[sel]]
    price = tb["lp_oracle/price"][sel]
    nothing = price * np.maximum(g.load_kw.to_numpy() - g.pv_kw.to_numpy(), 0)   # export price is 0
    series = {"Rule-based": (tb, "rule_based", ORANGE, "^"), "Residual SAC": (ta, "rsac", BLUE, "o"),
              "LP oracle": (tb, "lp_oracle", AQUA, "D")}
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.2, 2]))
    a1.step(x, price, where="post", color=MUTED, lw=1.5); a1.fill_between(x, price, step="post", color=GRID)
    a1.set_ylabel("won/kWh"); a1.set_ylim(100, 240)
    a2.plot(x, g.load_kw.to_numpy(), color=INK2, lw=1.6, label="household load")
    a2.fill_between(x, g.pv_kw.to_numpy(), color="#f6dfa6", lw=0, label="PV output")
    a2.set_ylabel("kW"); a2.legend(loc="upper left", ncol=2)
    saved, ends = {}, {}
    for name, (tr, key, color, marker) in series.items():
        soc = tr[f"{key}/soc_kwh"][sel]
        a3.plot(x, soc, color=color, marker=marker, markevery=6, ms=7, label=name, zorder=3)
        saved[name] = (nothing - price * tr[f"{key}/grid_import_kwh"][sel]).sum()
        ends[name] = soc[-1]
    label_ends(a3, x[-1] + 1.0, ends, 0.6)
    a3.axhline(1.0, color=MUTED, lw=0.8, ls=":"); a3.axhline(9.0, color=MUTED, lw=0.8, ls=":")
    a3.set_ylabel("battery charge, kWh (after the hour)"); a3.set_ylim(0, 10.5)
    a3.set_xticks(range(0, 73, 12)); a3.set_xticklabels([f"{h % 24:02d}:00" for h in range(0, 73, 12)])
    a3.set_xlim(0, 80); a3.legend(loc="upper left", ncol=3)
    last = first + pd.Timedelta(days=2)
    a3.set_xlabel(f"{first:%d %b} – {last:%d %b %Y}, home {house}")
    a1.set_title("Three typical test days: when each controller charges and discharges the battery")
    fig.text(0.125, 0.005, "Bill saved over these 3 days vs. no battery:  " +
             "  ·  ".join(f"{k} {v:,.0f} won" for k, v in saved.items()) +
             ".  Days chosen by a fixed rule (middle day = median oracle day); residual SAC = seed 100.",
             color=INK2, fontsize=8.5)
    save(fig, "example_days.png")


# ---------------------------------------------------------------- design decisions (ablations)
def dumbbell(ax, rows, before_label, after_label, color):
    """rows: list of (name, before, after); grey open marker -> coloured filled marker."""
    for y, (name, a, b) in enumerate(rows):
        ax.plot([a, b], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.plot(a, y, "o", ms=9, mfc=SURFACE, mec=MUTED, mew=2, zorder=3)
        ax.plot(b, y, "o", ms=9, color=color, mec=SURFACE, zorder=3)
        ax.text((a + b) / 2, y + 0.18, f"{a:.1f} → {b:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.plot([], [], "o", mfc=SURFACE, mec=MUTED, mew=2, label=before_label)
    ax.plot([], [], "o", color=color, label=after_label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=1)


def fig_ablations():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.subplots_adjust(wspace=0.45)
    # (a) zero-export inverter: v1 vs v2, test year, training homes
    v1a = pd.read_csv("results/v1/agents_summary.csv").query("group == 'seen'").set_index("algo").saving_pct
    v2a = pd.read_csv("results/agents_summary.csv").query("group == 'seen'").set_index("algo").saving_pct
    b1 = pd.read_csv("results/v1/baselines_summary.csv").query("split == 'test' and group == 'seen'").set_index("policy")
    b2 = pd.read_csv("results/baselines_summary.csv").query("split == 'test' and group == 'seen'").set_index("policy")
    rows = [("Rule-based", b1.saving_pct["rule_based"], b2.saving_pct["rule_based"]),
            ("MPC", b1.saving_pct["mpc"], b2.saving_pct["mpc"])]
    rows += [(AGENT_STYLE[a][0], v1a[a], v2a[a]) for a in ["sac", "dqn", "mppo"]]
    dumbbell(axes[0], rows, "v1: battery may export", "v2: zero-export inverter", BLUE)
    axes[0].set_title("(a) Zero-export inverter (test, training homes)", fontsize=11)
    axes[0].set_xlabel("saving, %"); axes[0].set_xlim(0, 20)
    # (b) residual SAC warm-up, same 8 configurations, validation, mean of 2 tuning seeds
    ab = pd.read_csv("results/ablation_rsac_warmup.csv")
    ab = ab.groupby(["warmup", "lr", "gamma"]).best_val_saving_pct.mean().unstack(0)
    ab = ab.dropna()                                     # only configurations run with both warm-ups
    rnd = [c for c in ab.columns if c.startswith("random")][0]
    rul = [c for c in ab.columns if c.startswith("rule")][0]
    rows = [(f"lr {lr:g}, γ {g:g}", r[rnd], r[rul]) for (lr, g), r in ab.iterrows()]
    dumbbell(axes[1], rows, "random warm-up (SB3 default)", "rule warm-up (20k steps)", BLUE)
    axes[1].axvline(13.409, color=MUTED, lw=1, ls="--")
    axes[1].text(13.33, -0.5, "untrained rule", fontsize=8.5, color=INK2, ha="right")
    axes[1].set_title("(b) Residual SAC replay warm-up (validation)", fontsize=11)
    axes[1].set_xlabel("best validation saving, %"); axes[1].set_xlim(12.5, 19.5)
    # (c) invalid-action masking for PPO (v1, test)
    v1 = pd.read_csv("results/v1/agents_summary.csv").set_index(["algo", "group"]).saving_pct
    rows = [("unseen homes" if gp == "heldout" else "training homes", v1[("ppo", gp)], v1[("mppo", gp)])
            for gp in ["heldout", "seen"]]
    dumbbell(axes[2], rows, "PPO", "MaskablePPO", BLUE)
    axes[2].set_title("(c) Invalid-action masking (v1, test)", fontsize=11)
    axes[2].set_xlabel("saving, %"); axes[2].set_xlim(0, 4)
    fig.suptitle("Three design decisions and what they changed", x=0.125, ha="left", fontsize=12,
                 fontweight="bold", y=1.04)
    fig.text(0.125, -0.2, "(a) environment change, also affects the baselines; LP oracle is identical in v1 and v2. "
             "(b) the 8 grid settings run with both warm-ups, mean of 2 tuning seeds. (c) v1 environment, mean of 5 seeds.",
             color=INK2, fontsize=8.5)
    save(fig, "ablations.png")


# ---------------------------------------------------------------- the gap to the oracle
def fig_value_of_information():
    v = pd.read_csv("results/value_of_information.csv").query("split == 'test'")
    m = v.groupby(["group", "policy"]).saving_pct.mean()
    ag = pd.read_csv("results/agents_summary.csv").set_index(["algo", "group"]).saving_pct
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
    steps = [("MPC, forecast from past days", "mpc", MAGENTA), ("same MPC, true future (48 h)", "mpc_perfect_forecast", AQUA),
             ("LP oracle, whole year", "lp_oracle", AQUA)]
    for ax, group in zip(axes, ["seen", "heldout"]):
        vals = [m[(group, k)] for _, k, _ in steps]
        for y, ((name, _, color), val) in enumerate(zip(steps, vals)):
            ax.barh(2 - y, val, color=color, height=0.55, alpha=0.85 if y else 1.0)
            ax.text(0.5, 2 - y, f"{val:.1f} %", va="center", fontsize=9, color=INK)
        ax.axvline(ag[("rsac", group)], color=BLUE, lw=2, ls="--")
        ax.text(ag[("rsac", group)] + 0.3, 2.45, f"residual SAC {ag[('rsac', group)]:.1f} %", color=INK, fontsize=9)
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels([s[0] for s in steps])
        ax.tick_params(labelleft=(ax is axes[0])); ax.grid(axis="y", visible=False)
        ax.set_title(f"{GROUP_TITLE[group]}\nknowing the future +{vals[1] - vals[0]:.1f} pp · "
                     f"longer horizon +{vals[2] - vals[1]:.2f} pp", fontsize=10)
        ax.set_xlabel("saving vs. no battery, % (test year)"); ax.set_xlim(0, 30); ax.set_ylim(-0.5, 2.9)
    fig.suptitle("The gap to the oracle is the value of knowing future load and PV, not a weakness of the planner",
                 x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.06)
    fig.text(0.125, -0.08, "The three bars solve the same linear program with the same physics; only the information differs. "
             "Diagnostic only: no choice was made from these test numbers.", color=INK2, fontsize=8.5)
    save(fig, "value_of_information.png")


def fig_winners_curse():
    sel = pd.read_json("results/selected_configs.json")
    fin = pd.read_csv("results/final_runs.csv")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for y, algo in enumerate(reversed(list(AGENT_STYLE))):
        label, color, marker = AGENT_STYLE[algo]
        a = sel[algo]["mean_best_val_saving_pct"]
        b, h = ci95(fin[fin.algo == algo].best_val_saving_pct)
        ax.plot([a, b], [y, y], color=GRID, lw=3, zorder=1)
        ax.plot(a, y, marker, ms=9, mfc=SURFACE, mec=color, mew=2, zorder=3)
        ax.errorbar(b, y, xerr=h, fmt=marker, ms=9, color=color, mec=SURFACE, capsize=3, zorder=3)
        ax.text(max(a, b + h) + 0.15, y, f"{a:.2f} → {b:.2f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(AGENT_STYLE))); ax.set_yticklabels([AGENT_STYLE[a][0] for a in reversed(list(AGENT_STYLE))])
    ax.grid(axis="y", visible=False); ax.set_xlabel("best validation saving, %"); ax.set_xlim(12, 18)
    ax.plot([], [], "o", mfc=SURFACE, mec=MUTED, mew=2, label="selected on tuning seeds 0-1 (mean of 2)")
    ax.plot([], [], "o", color=MUTED, label="re-trained on new seeds 100-104 (mean ± 95 % CI)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Selection was slightly optimistic for every algorithm, but the ranking held")
    save(fig, "winners_curse.png")


if __name__ == "__main__":
    for f in (fig_loop, fig_tariff, fig_data, fig_baselines, fig_learning_curves, fig_hyperparams, fig_test_results,
              fig_paired, fig_days, fig_ablations, fig_value_of_information, fig_winners_curse):
        f()
