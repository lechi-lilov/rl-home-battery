# Home Battery Energy Management with Reinforcement Learning

![status](https://img.shields.io/badge/status-results%20final-1baf7a)
![python](https://img.shields.io/badge/python-3.14-blue)
![gymnasium](https://img.shields.io/badge/env-Gymnasium-4c9be8)
![sb3](https://img.shields.io/badge/RL-Stable--Baselines3-2a78d6)
![tests](https://img.shields.io/badge/tests-51-1baf7a)

A household with rooftop solar panels and a battery pays a **time-of-use (TOU) electricity tariff**. Every hour an RL agent decides how much to charge or discharge the battery so that the yearly electricity bill is as low as possible.

**Course project** — Reinforcement Learning · Student: Lilov Lechi (ID 120260317) · [github.com/lechi-lilov](https://github.com/lechi-lilov) · **Report:** [PowerPoint](report/rl_home_battery_report.pptx) / [PDF](report/rl_home_battery_report.pdf)

![Test-year results](docs/img/test_results.png)

**Result in one paragraph.** On a full test year that no model saw during development, **residual SAC** (an RL agent that learns a correction on top of a tuned TOU rule) cuts the electricity bill by **17.7 % ± 0.2** on the 10 training homes and **14.3 % ± 0.2** on 24 homes it never saw (mean of 5 seeds ± 95 % CI). That is **68 % / 64 % of what a controller with perfect knowledge of the future could save**, and the highest saving of all controllers except that oracle. It beats the tuned rule on 10/10 and 22/24 homes. Plain SAC and DQN learned from scratch end up at about the level of the rule, MaskablePPO slightly below it on average. The remaining gap to the oracle is almost entirely the value of knowing future load and PV (measured: +11.9 / +9.1 percentage points), not a weakness of the controller.

---

## Contents

[At a glance](#at-a-glance) · [Environment](#environment-state-action-reward) · [Data](#data) · [Baselines](#baselines) · [RL methods](#rl-methods-and-hyper-parameters) · [Results](#results) · [Design decisions and failures](#design-decisions-and-what-failed) · [Protocol](#evaluation-protocol-and-deviations) · [Limitations](#assumptions-and-limitations) · [Models](#trained-models) · [Reproduce](#reproduce)

## At a glance

| | |
|---|---|
| **Problem** | Minimise a household's electricity cost with a 10 kWh battery under a TOU tariff and rooftop PV |
| **Data** | Real half-hourly load and PV of Australian homes (Ausgrid), real Korean TOU tariff (KEPCO, Jeju) |
| **Environment** | Own Gymnasium environment `EnergyEnv`, 1 step = 1 hour, zero-export inverter (v2) |
| **Algorithms** | SAC and **residual SAC** (continuous power); DQN and MaskablePPO (11 power levels); Stable-Baselines3 / sb3-contrib |
| **Reference points** | Do nothing · PV self-consumption (causal, reactive) · tuned TOU rule · MPC with forecast · LP oracle (perfect foresight) |
| **Evaluation** | One full unseen year (Jul 2012 – Jun 2013); 10 homes used in training + 24 homes never seen; 5 seeds, 95 % CIs, paired tests |

```mermaid
flowchart LR
    A["Ausgrid CSVs<br/>300 homes, 3 years"] --> B["scripts/01_preprocess.py<br/>hourly data, 34 homes"]
    B --> C[("data/processed/<br/>hourly.csv.gz")]
    T["KEPCO TOU tariff<br/>configs/tariff_jeju.yaml"] --> D
    C --> D["EnergyEnv<br/>(Gymnasium)"]
    D --> E["Baselines<br/>self-consumption, rule, MPC, LP oracle"]
    D --> F["RL agents<br/>SAC, residual SAC, DQN, MaskablePPO"]
    E --> G["results/, models/, docs/img/"]
    F --> G
```

## Environment: state, action, reward

![Agent and environment loop](docs/img/loop.png)

| | Design | Why |
|---|---|---|
| **State** (14 numbers) | hour and day-of-year as sin/cos, weekend flag, battery charge, tariff price now and for the next 5 hours, **previous hour's** load and PV | The tariff is a known schedule, so the price look-ahead is legitimate. The current hour's load and PV are *not* given: the decision is taken at the start of the hour, before they are known (checked by a test). Residual SAC also sees the rule's proposed action (+1). |
| **Action** | battery power in [-1, 1] × 5 kW (positive = charge); impossible requests are clipped by the battery limits | Continuous for SAC; DQN and MaskablePPO use 11 levels (1 kW steps); 5 levels (2.5 kW) were too coarse for ~1 kW household loads |
| **Reward** | money saved this hour vs. the same home without a battery, ÷ 100, plus potential-based shaping *F = Φ(s') − Φ(s)*, Φ = value of stored energy | "Savings" removes the large, uncontrollable bill from the reward (lower variance than −cost). Potential-based shaping (Ng et al., 1999) pays the value of stored energy when it is stored, not only at the end of the week. With shaping γ = 1 the rewards of an episode add up **exactly** to the money saved (tested). |
| **Stored-energy value** | average tariff price × discharge efficiency = 154.7 won/kWh | used by the shaping and by the end-of-episode credit, so a policy cannot gain by emptying the battery at the end |
| **Episode** | training: 7 days (168 steps), random home, start day and initial charge; evaluation: every validation week / the whole test year, starting at 50 % | |
| **Inverter (v2)** | battery discharge is capped at the home's **current** net load, so battery energy never goes to the grid | A real hybrid inverter measures the load (CT clamp) and does this in hardware ("zero-export" mode). It is physics, not information: the agent still only observes the previous hour. Why it was introduced: [design decisions](#design-decisions-and-what-failed). |

**Battery** (assumed typical values, [`configs/env.yaml`](configs/env.yaml)): 10 kWh, 5 kW, 95 % one-way efficiency (90 % round trip), usable charge 10 – 90 %. **Export price** 0 won/kWh.

## Data

![Average daily profile of load and PV](docs/img/data_profile.png)

* **Source:** Ausgrid *Solar Home Electricity Data*: 300 homes with rooftop PV, half-hourly, 1 July 2010 – 30 June 2013, licence CC BY 3.0 AU. Load = general consumption + controlled load; PV = gross generation. The two later files carry a row-quality flag and none of the selected homes has an estimated value; the first year has no flag column, but Ausgrid states that it contains complete actual meter data.
* **Selection (rule fixed before looking at any result):** homes with complete data and a daily consumption between the 25th and 75th percentile → 147 candidates. Seed 42 draws **10 training homes** and 4 held-out homes; seed 43 draws **20 more held-out homes** from the rest. The agents never see the **24 held-out homes**; no choice was made on them.
* **Time split:** the test year comes after everything else. Validation is spread over the whole development period, so every season is represented when hyper-parameters are chosen.

| Split | Days | Used for |
|---|---|---|
| Train | Jul 2010 – Jun 2012, except days 8–14 of each month (563 days, ~18.5 months) | learning |
| Validation | days 8–14 of every month, Jul 2010 – Jun 2012 (24 weeks, all seasons) | choosing hyper-parameters and checkpoints, tuning the rule and MPC |
| Test | Jul 2012 – Jun 2013 (one full year) | final numbers only |

* **Preprocessing:** two half-hours are summed to one hour (kWh per hour = mean kW). Each yearly CSV uses a different date format, which is parsed explicitly and fails loudly on any mismatch. Training episodes always lie inside one block of training days and start at least 24 h after the block begins, so neither the episode nor the 24 h look-back of its observations touches a validation day (tested).
* **Where to get it:** Ausgrid removed the data from its website in 2026. We use the archive copy published by P. Haessig ([`scripts/download_data.py`](scripts/download_data.py)). The processed hourly file (5 MB, gzip) is committed, so the download is optional.

**Tariff:** residential TOU tariff of KEPCO (`주택용 계시별`, Jeju), table effective **2023-05-16**; energy charges only (the basic charge does not depend on battery use).

![KEPCO residential time-of-use tariff](docs/img/tariff.png)

## Baselines

| Policy | Idea | Knows |
|---|---|---|
| Do nothing | battery never used | – |
| Self-consumption (causal) | charge with the previous hour's PV surplus, discharge to cover the previous hour's deficit | past hours, **same as the agent** |
| Rule-based | charge in the cheapest hours up to a target, discharge in the most expensive hours, causal self-consumption in between; 4 parameters tuned on validation (grid charging stops once 30 % of the usable charge is exceeded, full charge/discharge power, self-consumption on) | past hours + tariff, **same as the agent** |
| MPC | every midnight: forecast load and PV for the next 48 h as the average of the same hours over the last 7 days, solve the same LP as the oracle, apply 24 h; horizon (24/48 h) and window (1/7/14 days) tuned on validation. The 1-day window is the persistence forecast of Hussain et al. (2026), reported as "MPC (persistence forecast)" | past hours + tariff, **same as the agent** |
| Self-consumption (reactive) | as causal, but with the **current** hour's values, like an inverter measuring in real time | **also the current hour** (information advantage) |
| LP oracle | linear program over each evaluation episode with the exact environment physics (incl. zero-export): a true lower bound on cost | **the whole future** |

The oracle's plan replayed in the environment reproduces the LP cost (tested), so the environment and the optimiser agree on the physics.

![Savings of each baseline](docs/img/baselines.png)

## RL methods and hyper-parameters

| Algorithm | Action | Why it is here |
|---|---|---|
| **SAC** (Haarnoja et al., 2018) | continuous | off-policy and sample-efficient for a 1-D continuous action; maximum-entropy exploration |
| **Residual SAC** (Silver et al., 2018) | continuous correction *r*, final action clip(a_rule + r) | starts **as** the tuned rule (last actor layer initialised to zero) and only has to learn what the rule gets wrong |
| **DQN** (Mnih et al., 2015) | 11 levels | value-based reference on the discretised action |
| **MaskablePPO** (Huang & Ontañón, 2022) | 11 levels, invalid levels masked | on-policy reference; plain PPO failed (see below). At the SoC limits, charging/discharging levels are identical to "idle" and are masked (the mask uses only the SoC, no extra information) |

**Residual SAC warm-up.** Before learning, the replay buffer gets 20 000 transitions of the rule alone (residual = 0), counted inside the 500 k step budget. Without it, SB3 fills the buffer with uniformly random actions, the critic starts far from the rule ("cold start", DAWN, 2026) and training mostly failed to improve on the rule (ablation below). See [`agents/residual.py`](agents/residual.py).

**Fixed hyper-parameters** ([`configs/algos.yaml`](configs/algos.yaml)), same network for all: 2 × 64 hidden units.

| | SAC / residual SAC | DQN | MaskablePPO |
|---|---|---|---|
| buffer / rollout | 200 k buffer, batch 256, τ 0.005, 1 update per step | 200 k buffer, batch 64, target update 2000, train every 4 steps, ε 1 → 0.05 over 20 % | n_steps 2048, batch 64, 10 epochs, GAE λ 0.95, clip 0.2 |
| random warm-up | 5000 steps (SAC); rule warm-up 20 000 (residual SAC) | 5000 steps | – |
| training budget | 500 000 environment steps (~57 years of hourly data) for every algorithm | | |

**Tuned hyper-parameters** (validation only, seeds 0 and 1): learning rate {1e-4, 3e-4, 1e-3, 3e-3} × γ {0.97, 0.99}, each run keeping its best validation checkpoint. The first grid lay inside the RL Baselines3 Zoo search ranges (lr 1e-5 – 2e-3, γ 0.97 – 0.9999); the grid was then **extended when the best point lay on its edge** (Google Tuning Playbook), on purpose also beyond those ranges: lr 3e-3 was added for all algorithms; γ 0.995 (SAC, residual SAC, DQN) / 0.95 (MaskablePPO), and one last step γ 0.998 for SAC, fixed before seeing its result.

| Selected (validation, mean of 2 tuning seeds) | lr | γ | validation saving |
|---|---|---|---|
| Residual SAC | 1e-3 | 0.99 | 16.99 % |
| SAC | 1e-3 | 0.995 | 14.50 % |
| DQN | 1e-3 | 0.99 | 14.35 % |
| MaskablePPO | 1e-3 | 0.97 | 13.26 % |

![Hyper-parameter sweep](docs/img/hyperparameters.png)

Every selected setting beats all of its tried neighbours, so no optimum sits on the edge of the searched space. DQN is flat in γ (0.97 – 0.995 within 0.1 pp); SAC becomes unstable at γ 0.998 (seeds 12.6 vs 14.5 %), as expected when γ → 1 (François-Lavet et al., 2015).

## Results

All test numbers come from **one** run of [`experiments/evaluate_agents.py`](experiments/evaluate_agents.py) on the final models (5 new seeds 100–104 per algorithm). Agents: mean of the 5 seeds ± 95 % Student-t CI over seeds (percentile bootstrap in the CSV). Baselines are deterministic: mean over homes.

| Test year, saving vs. no battery | 10 training homes | 24 unseen homes | share of oracle saving (training / unseen) |
|---|---|---|---|
| LP oracle (perfect foresight) | 26.2 % | 23.0 % | 100 % / 100 % |
| **Residual SAC** | **17.7 % ± 0.2** | **14.3 % ± 0.2** | **68 % / 64 %** |
| Self-consumption, reactive (sees current hour) | 17.0 % | 14.1 % | 63 % / 52 % |
| DQN | 15.1 % ± 0.5 | 12.1 % ± 0.3 | 57 % / 53 % |
| SAC | 14.2 % ± 0.7 | 12.2 % ± 0.5 | 55 % / 58 % |
| MPC (7-day forecast) | 14.2 % | 13.8 % | 54 % / 60 % |
| Rule-based (tuned) | 14.1 % | 12.4 % | 54 % / 54 % |
| MPC (persistence forecast) | 13.6 % | 13.0 % | 52 % / 58 % |
| MaskablePPO | 12.6 % ± 0.6 | 11.0 % ± 0.2 | 49 % / 53 % |
| Self-consumption, causal | 10.5 % | 9.3 % | 39 % / 33 % |

Raw: [`results/agents_summary.csv`](results/agents_summary.csv), [`results/baselines_summary.csv`](results/baselines_summary.csv). "Share of oracle saving" is computed per home and then averaged.

**Is it better than a baseline?** Paired per home (agent averaged over its seeds, same home and year), 95 % CI over homes:

| Residual SAC minus … | 10 training homes | 24 unseen homes |
|---|---|---|
| Rule-based | **+3.7 pp [2.1, 5.3]**, better on 10/10 | **+1.9 pp [1.3, 2.6]**, better on 22/24 |
| MPC | **+3.5 pp [2.4, 4.7]**, 10/10 | +0.5 pp [−1.0, 2.0], 16/24 (not significant) |
| Self-consumption, causal | **+7.2 pp [5.5, 8.9]**, 10/10 | **+5.0 pp [2.6, 7.4]**, 21/24 |
| Self-consumption, reactive | +0.7 pp [−1.7, 3.1], 6/10 | +0.3 pp [−3.2, 3.7], 17/24 (not significant) |

![Paired differences](docs/img/paired_differences.png)

Plain SAC and DQN are not significantly different from the rule. MaskablePPO is lower on average (−1.4 / −1.3 pp), but its 95 % t-intervals also include zero. All agent comparisons: [`results/agents_vs_baselines.csv`](results/agents_vs_baselines.csv), [`results/agents_vs_reactive.csv`](results/agents_vs_reactive.csv).

**Why plain RL only matches the rule, and what helped.** Learning from scratch ending close to a well-tuned rule is a recurring finding in battery control, not specific to this project. Sage et al. (2025) report that plain SAC "fails to learn a useful policy" for battery dispatch. The 2021 CityLearn Challenge scores controllers by the ratio of six metrics (ramping, load factor, average and maximum peak, consumption, emissions) to those of a simple hour-of-day rule; below 1 beats the rule. Three of the top four entries scored worse than the rule (1.070 – 1.130; winner 0.944), and in the winners' own runs (10 runs, one climate zone) SAC, A2C, DDPG, DQN, PPO and TD3 all scored 1.09 – 1.20 (Khattar & Jin, 2022). On real hardware, Ruddick et al. (2024) found simple rules, MPC and a decision tree within 0.6 % of each other, while RL still in training cost 25.5 % more. The remedy in the literature is to give RL the rule's knowledge. Sage et al. put rule demonstrations in the replay buffer, and the learned policy beat the demonstrator. Residual SAC does the same in two ways: it learns a correction **on top of** the rule, and its buffer starts with 20 k rule transitions. That is the configuration that beats the rule significantly here.

**Why the reactive baseline is not beaten significantly.** It measures the **current** hour's load and PV; the agents decide at the start of the hour from the previous hour only (see [state](#environment-state-action-reward)). With less information, residual SAC still matches it (+0.7 / +0.3 pp, not significant). Giving the agent the current measurement would change the problem (a new environment, re-tuning of every algorithm and a new test evaluation). That was not done here, because the test year has already been looked at, and re-using it for a redesigned method risks over-fitting to the test set (Dwork et al., 2015). It is listed as future work.

**Learning curves** (validation, final runs). Residual SAC starts at the rule's level (it *is* the rule after the warm-up) and improves steadily; DQN and SAC climb to about the rule/MPC level; MaskablePPO stays below.

![Learning curves](docs/img/learning_curves.png)

**What the agent learned.** On three typical test days (chosen by a fixed rule), residual SAC fills the battery with cheap night energy like the oracle does and spends it through the day and evening peak; the rule charges for one night hour at full power (to ~5.7 kWh: its 30 % target is checked only once per hour) and is empty by mid-afternoon, before the evening peak. Over these three days residual SAC saves 1 201 won, the rule 468 won and the oracle 1 440 won.

![Three typical test days](docs/img/example_days.png)

**Why not 26 %? The gap is information.** The same MPC code with the **true** future instead of a forecast reaches 26.1 % / 22.9 %, i.e. the oracle. Knowing the future is worth **+11.9 / +9.1 pp**; planning only 48 h ahead costs just 0.09 / 0.06 pp ([`experiments/value_of_information.py`](experiments/value_of_information.py); a baseline diagnostic, no choice was made from it). This matches the literature: a residential scheduler with real forecasts saved 1–10 % where perfect forecasts would save 7–23 % (Bean & Khan, 2018).

![Value of information](docs/img/value_of_information.png)

**Generalisation.** On unseen homes the saving drops (17.7 → 14.3 %), but so does the oracle's (26.2 → 23.0 %): both groups are evaluated on the **same** test year, so this is a property of the homes, not of time. In share of the oracle saving the loss is 68 → 64 %.

**Selection bias check.** Re-training the selected settings on new seeds gave slightly lower validation scores than the tuning seeds (residual SAC 16.99 → 16.74, SAC 14.50 → 14.20, DQN 14.35 → 14.19, MaskablePPO 13.26 → 12.54), the expected "winner's curse" (Eimer et al., 2023). All reported test numbers come from the new seeds; the ranking did not change.

![Winner's curse](docs/img/winners_curse.png)

## Design decisions and what failed

![Ablations](docs/img/ablations.png)

1. **v1 → v2: zero-export inverter.** In the first version (v1) the battery could discharge into the grid for nothing (export price 0). Every RL agent lost to the simple rules on the test year (10 training homes: SAC 5.1 %, DQN 4.4 %, MaskablePPO 2.4 %, PPO 0.2 % vs. rule 7.3 %; also on the unseen homes). A validation diagnosis showed why: discharging in the morning risked giving stored energy away (it is worth ≈155 won/kWh), so the agents kept the battery full and could not store the free midday PV surplus (SAC stored 0 kWh of PV). Real hybrid inverters prevent battery export in hardware, so v2 models that. With the same algorithms, test savings rose to 12.6 – 15.1 % (panel a). The LP oracle is identical in v1 and v2, so v2 removes a waste that the optimum never had. v1 results are kept in [`results/v1/`](results/v1/).
2. **Plain PPO (Schulman et al., 2017) failed** (v1: 0.2 %). Its best policy charged to the limit and held ("buy-and-hold"); a Gaussian policy on a bounded action got stuck at the bound (Chou et al., 2017), and more entropy did not fix it. A categorical policy over 11 levels (Tang & Agrawal, 2020) plus **invalid-action masking** gave MaskablePPO (panel c: 0.2 → 2.4 % in v1). It is still the weakest agent in v2.
3. **Residual SAC needs a rule warm-up.** With SB3's random warm-up, 11 of the 12 runs with lr ≤ 1e-3 never got more than 0.06 pp above the untrained rule; with 20 k rule transitions in the buffer every configuration learned (panel b: e.g. 13.4 → 16.8 %).
4. **Reward variants (pilots, v1).** "−cost" as reward and shaping with γ < 1 both failed in pilots: the uncontrollable bill buried the battery's effect, and γ < 1 shaping charged stored energy (1 − γ)Φ per hour (~37 won/kWh/day), so agents emptied the battery at a loss. Hence "savings" + shaping with γ = 1.

## Evaluation protocol and deviations

The protocol fixed before RL training:

1. Every choice (hyper-parameters, checkpoint, design) is made on validation weeks; the test year is evaluated once, for the final models.
2. Same grid, network and 500 k step budget for every algorithm.
3. 5 new seeds per final configuration; seed-level CI (average over homes per seed, then CI over seeds) and paired per-home comparisons with the baselines.

**Deviations, reported honestly:**

* **The test year was looked at once before v2.** v1 was evaluated on the test year; the v2 inverter change came after (motivated by a validation diagnosis and the physics of real inverters, and applied to all agents and baselines alike). The v2 test numbers are therefore not a first look at the test year. Mitigations: the change is a physical model correction that also lifts the baselines, the LP oracle is unchanged, and all v2 choices (hyper-parameters, warm-up, checkpoints) were made on validation only.
* **Residual SAC's warm-up was added after its first sweep** (validation results only), based on the literature (DAWN, 2026). The first sweep is kept as an ablation.
* **Tuning budget is not exactly equal** because of the edge extensions: SAC 10 configurations, residual SAC 9 (+8 with the old warm-up), DQN 9, MaskablePPO 9. The same extension rule was applied to every algorithm.

## Assumptions and limitations

* **Hourly resolution.** Data are aggregated from 30 to 60 minutes and the battery power is fixed for an hour. Coarse evaluation can overstate controllers' savings and even change their ranking (Pinter et al., 2025); how large this effect is here was not measured.
* **Information-limited agent.** The agent sees only the previous hour; a real inverter also reacts within the hour (that is why the reactive baseline is strong).
* **Validation numbers are optimistic.** Each 7-day validation episode ends with a credit for stored energy; it adds 1.1 pp to the rule's validation saving (4.2 pp to the oracle's). On the test year (one episode) it is < 0.1 pp, so the test results are unaffected.
* **Shaping vs. discount.** With shaping γ = 1 and agent γ < 1, the agent's own discounted return contains a small bonus (1 − γ)Φ per hour for stored energy (~37 won/kWh/day at γ 0.99), which slightly favours a full battery. Ng et al.'s policy-invariance guarantee needs the shaping γ to equal the agent's γ, so it does not strictly apply here; what is guaranteed is that the episode rewards sum to the money saved. Evaluation uses real money.
* **Statistics.** Intervals follow the advice to report uncertainty over seeds rather than point estimates (Agarwal et al., 2021). Only 2 seeds per configuration during tuning; 5 seeds make the percentile bootstrap coarse; several paired comparisons are reported without multiplicity correction (the main claims have intervals far from zero).
* **Mixed geography.** Australian load and PV, Korean tariff (seasons reversed); the tariff acts as a price signal. Ausgrid's 300 homes are not a representative sample.
* **Fixed assumptions, not varied:** battery size and efficiency, export price 0, no battery degradation cost, tariff of 2023 (Jeju). No sensitivity study was run.
* **Clock time.** Timestamps follow local daylight-saving time; days with a clock change are slightly shifted.

**Future work:** weather and load forecasts as inputs (this is where the remaining gap is), the current hour's measured load and PV as an input (the information the reactive baseline has), evaluated on a fresh test period, half-hourly evaluation, battery and price sensitivity, degradation cost.

## Trained models

The 20 final models are in [`models/`](models/) (4.3 MB, one folder per run: `best_model.zip` = the evaluated checkpoint, `config.json` with every setting, `progress.csv` = validation learning curve). They come with the repository: `git clone`, or *Code → Download ZIP* on GitHub; each file can also be downloaded on its own from its GitHub file page. Loading follows [`experiments/evaluate_agents.py`](experiments/evaluate_agents.py) (`evaluate_run`):

```python
from stable_baselines3 import SAC
from agents.residual import ResidualPolicy
from baselines import RuleBased
import json
run = "models/rsac_lr0.001_g0.99_s100"
cfg = json.load(open(f"{run}/config.json"))
policy = ResidualPolicy(SAC.load(f"{run}/best_model.zip", device="cpu"), RuleBased(**cfg["residual_base"]))
# action = policy.act(obs, env) for an EnergyEnv in eval mode; see env/evaluation.py: run_policy
```

## Reproduce

```bash
git clone https://github.com/lechi-lilov/rl-home-battery.git
cd rl-home-battery
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # exact versions; all results were computed on CPU

python -m pytest -q                              # 51 tests (environment, splits, reward, baselines, LP vs. env, residual RL); also pass on Google Colab (Python 3.13)
python -m baselines.evaluate_baselines           # baselines on validation + test (~10 min)
python -m experiments.run_sweep sweep --workers 7   # 74 tuning runs (~6 h on 7 parallel CPU workers)
python -m experiments.run_sweep select           # picks the configurations -> results/selected_configs.json
python -m experiments.run_sweep final --workers 7   # 20 final runs, seeds 100-104 (~2.5 h)
python -m experiments.evaluate_agents            # the single test-year evaluation (~5 min)
python -m experiments.value_of_information       # gap decomposition (~5 min)
python -m experiments.compare_reactive           # paired comparison with the reactive baseline (from saved CSVs)
python -m scripts.collect_artifacts              # copies models and curves out of runs/
python -m scripts.make_figures                   # rebuilds docs/img/*.png from results/ and models/
```

The residual-SAC warm-up ablation used the same sweep with `--base-warmup 0` (SB3's default random warm-up), e.g. `python -m agents.train --algo rsac --lr 1e-4 --gamma 0.97 --seed 0 --steps 500000 --eval-every 50000 --base-warmup 0`. Per-run time on one CPU core: SAC ~49 min, residual SAC ~52 min, MaskablePPO ~10 min, DQN ~7 min. All random choices use fixed seeds; the final runs record the code version in `config.json` (`6e7f59a-dirty`, i.e. uncommitted changes on top of commit 6e7f59a; that code is in the commit that added `models/`, and after training the environment and training code changed only in comments; the other later changes are evaluation and diagnostic scripts, tests, figures and documentation).

Optional, to rebuild the processed data from the raw files: `python scripts/download_data.py` (57 MB), then `python scripts/01_preprocess.py`.

## Repository layout

```
env/            EnergyEnv (zero-export option), tariff, data loading and splits, evaluation, discrete/masking wrapper
baselines/      do_nothing, self_consumption (causal + reactive), rule_based, mpc (+ perfect-forecast diagnostic), lp_optimal
agents/         train.py (all algorithms, validation checkpointing), residual.py (residual RL + warm-up), policy_adapter.py
experiments/    run_sweep (sweep / select / final), evaluate_agents, value_of_information, compare_reactive
configs/        env.yaml, algos.yaml, tariff_jeju.yaml, data.yaml (homes, splits)
scripts/        download_data, 00_explore_ausgrid (optional: per-home coverage summary), 01_preprocess, collect_artifacts, make_figures
tests/          test_env.py, test_baselines.py, test_residual.py
models/         20 final models (5 seeds x 4 algorithms)
results/        all tables (CSV/JSON), trajectories, learning curves; results/v1 = first environment version
docs/img/       figures
report/         slide report (.pptx + .pdf), build_deck.js that builds it (npm install && node build_deck.js), defense_notes.md
data/processed/ hourly.csv.gz (34 homes x 3 years)
```

## References

* Data: Ausgrid, *Solar Home Electricity Data* (CC BY 3.0 AU); E. L. Ratnam et al., "Residential load and rooftop PV generation: an Australian distribution network dataset", *Int. J. Sustainable Energy*, 2017; archive copy by P. Haessig, 2026. Tariff: KEPCO tariff table, effective 2023-05-16.
* T. Haarnoja et al., "Soft Actor-Critic", ICML 2018 · V. Mnih et al., "Human-level control through deep RL", Nature 2015 · J. Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
* T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling, "Residual Policy Learning", arXiv:1812.06298, 2018 · "What Makes Value Learning Efficient in Residual Reinforcement Learning?" (DAWN), arXiv:2602.10539, 2026.
* S. Huang, S. Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022 · Y. Tang, S. Agrawal, "Discretizing Continuous Action Space for On-Policy Optimization", AAAI 2020 · P.-W. Chou et al., "Improving Stochastic Policy Gradients in Continuous Control with Deep RL using the Beta Distribution", ICML 2017.
* A. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations", ICML 1999.
* H. M. Hussain et al., "Comparative Evaluation of MILP, MPC, and Reinforcement Learning for Commercial Battery Dispatch Under Time-of-Use Tariffs", arXiv:2609.14776, 2026.
* T. Eimer, M. Lindauer, R. Raileanu, "Hyperparameters in Reinforcement Learning and How To Tune Them", ICML 2023 · Google, *Deep Learning Tuning Playbook* · R. Agarwal et al., "Deep RL at the Edge of the Statistical Precipice", NeurIPS 2021 · V. François-Lavet, R. Fonteneau, D. Ernst, "How to Discount Deep RL", NIPS DRL Workshop 2015.
* R. Bean, H. Khan, "Using solar and load predictions in battery scheduling at the residential level", arXiv:1810.11178, 2018 · Pinter et al., "Averaging favors MPC: How typical evaluation setups overstate MPC performance for residential battery scheduling", arXiv:2510.25373, 2025.
* M. Sage, M. Staniszewski, Y. F. Zhao, "Economic Battery Storage Dispatch with Deep Reinforcement Learning from Rule-Based Demonstrations", arXiv:2504.04326, 2025 · V. Khattar, M. Jin, "Winning the CityLearn Challenge: Adaptive Optimization with Evolutionary Search under Trajectory-based Guidance", arXiv:2212.01939, 2022 · J. Ruddick et al., "Real-world validation of safe reinforcement learning, model predictive control and decision tree-based home energy management systems", *Energy and AI*, 2024 (arXiv:2408.07435).
* C. Dwork, V. Feldman, M. Hardt, T. Pitassi, O. Reingold, A. Roth, "Generalization in Adaptive Data Analysis and Holdout Reuse", NeurIPS 2015 (arXiv:1506.02629).
* Tools: Gymnasium, Stable-Baselines3, sb3-contrib, PyTorch, SciPy (HiGHS), pandas, matplotlib.
