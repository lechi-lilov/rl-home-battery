# Defense notes — Home battery energy management with RL

Study sheet for questions about the project (there is no oral presentation; grading is from the slides and GitHub). Every number is from `results/` (same as README and slides); every
code reference points to the line that does it. If a question is not here, answer from the README section named.

---

## 1. The 60-second version

> A home with rooftop PV and a 10 kWh battery pays KEPCO's time-of-use tariff. I built my own Gymnasium
> environment on real Ausgrid household data: every hour the agent picks a battery power, the reward is the money
> saved versus the same home without a battery. I compared SAC, DQN, MaskablePPO and residual SAC against
> five baselines and a perfect-foresight LP oracle, tuned only on validation weeks, with 5 seeds and paired tests
> on one unseen test year. Plain RL ends at the level of a tuned rule; residual SAC — RL that learns a correction
> on top of the rule — saves 17.7 % / 14.3 % (training / never-seen homes), significantly more than the rule,
> and 68 % / 64 % of what the oracle saves. The remaining gap is the value of knowing the future: the same MPC
> with the true future reaches the oracle.

## 2. Pipeline in one picture

```
data/processed/hourly.csv.gz ──► env/data.py (splits, HouseData) ──► env/energy_env.py (EnergyEnv)
configs/tariff_jeju.yaml ─────► env/tariff.py (price per hour) ──┘        │
                                                                          ├─► baselines/*  (rule, MPC, LP, ...)
                                                                          │     └─ baselines/evaluate_baselines.py
                                                                          └─► agents/train.py (SB3 + residual)
                                                                                └─ experiments/run_sweep.py
                                                                                     sweep → select → final
                                          env/evaluation.py: run_policy() evaluates EVERY policy the same way
experiments/evaluate_agents.py (test year, once) · value_of_information.py · compare_reactive.py
scripts/collect_artifacts.py → models/, results/curves · scripts/make_figures.py → docs/img
```

## 3. Module walk-through (what to say about each file)

### `env/data.py` — data and splits
* `split_days`: train = development period minus days 8–14 of every month; validation = those days; test = Jul
  2012 – Jun 2013.
* `days_to_segments`: consecutive days → `[start, end)` hour ranges. Validation = 24 one-week segments, test =
  1 segment (the whole year).
* The full 3-year series is kept so that "previous hour" works at a segment start — it only looks **back**.

### `env/energy_env.py` — the MDP (most important file)
* **Action** (`step`, line ~175): `a ∈ [-1, 1]` × `p_max = 5 kW`. Positive = charge.
* **Physics** (lines 178–188):
  * charge: AC power `p` puts `0.95 p` into the cells, clipped so SoC ≤ 90 %;
  * discharge: cells lose `p / 0.95`, clipped so SoC ≥ 10 %;
  * **zero-export (v2)**: discharge ≤ `max(load − pv, 0)` of the **current** hour (line 186). This is the
    inverter hardware, not an observation.
* **Energy balance** (line 191): `net = load − pv + p_batt`; import = `max(net, 0)`, export = `max(−net, 0)`.
* **Reward** (lines 200–211): `(cost_without_battery − cost) / 100 + (Φ(s′) − Φ(s)) / 100`, with
  `Φ = 154.7 won/kWh × stored kWh`.
* **Terminal credit** (line 218): the value of energy left at the end vs. the start. It is always reported, and
  added to the reward only when shaping is off (with shaping it has already been paid step by step).
* **Episode end** = `truncated` (time limit), never `terminated`: the real problem has no end. SB3 then
  bootstraps through the time limit.
* **Observation** (`_obs`, line 243), 14 numbers:
  * hour and day-of-year as sin/cos (so 23 h and 0 h are close);
  * weekend flag;
  * SoC fraction;
  * price now + next 5 h ÷ max price;
  * **previous** hour's load and PV ÷ 5 kW.
* **Training starts** (`_train_starts`): midnights at least 24 h inside a training block. An episode and its
  look-back can never touch validation days.

### `env/wrappers.py` — discrete actions and masking
* `DiscreteActionWrapper`: index k → `linspace(-1, 1, 11)[k]` (1 kW steps; 0 = idle is included because n is odd).
* `valid_level_mask`: at the SoC bounds, charging or discharging levels behave exactly like idle → masked. Idle
  is never masked.

### `env/evaluation.py` — one evaluator for everything
* `run_policy`: every segment starts at 50 % SoC.
  * `total_cost = paid − terminal credit`;
  * `saving % = (cost without battery − total) / cost without battery`.
* The same function evaluates the baselines, the LP and the agents → identical footing.
* `mean_ci95`: Student-t, `t(0.975, n−1) · s / √n`.

### `baselines/`
| File | Policy | Information |
|---|---|---|
| `do_nothing.py` | battery idle | – |
| `self_consumption.py` | follow last hour's (causal) or this hour's (reactive) surplus/deficit | past / current hour |
| `rule_based.py` | cheapest hours (day min price): charge `charge_frac` while SoC < `soc_target`; peak hours (day max): discharge ≤ last hour's load; otherwise causal self-consumption | past + tariff |
| `mpc.py` | every 24 h: forecast = mean of same hour over last `n_days`, solve the LP over `H` h, apply 24 h | past + tariff |
| `lp_optimal.py` | LP over the whole episode with true load/PV | whole future |

* **Rule tuning** (`tune`): 6 × 4 × 6 × 2 = 288 combinations on validation. Chosen: `soc_target 0.3`,
  `charge_frac 1.0`, `discharge_frac 1.0`, `mid_selfcons True`.
  * Because the rule decides hourly at full power, it overshoots the 30 % target to ~5.7 kWh.
* **MPC tuning**: H ∈ {24, 48} × n_days ∈ {1, 7, 14}. Chosen: H 48, 7 days. `n_days = 1` is the persistence
  variant (Hussain et al.).
* **LP** (`solve_lp`), solved with SciPy HiGHS:
  * variables: charge `pc`, discharge `pd`, import `g`, export `e`, `soc` (T+1);
  * constraints: battery dynamics and energy balance; zero-export is the bound `pd ≤ max(load − pv, 0)`;
  * `EPS = 1e-4` won/kWh is a tie-breaker so the plan never charges and discharges in the same hour;
  * the objective subtracts the terminal value, the same as the environment.

### `agents/train.py` — training
* Builds the training env:
  * `EnergyEnv(train)`;
  * `DiscreteActionWrapper` for DQN and MaskablePPO;
  * `ResidualWrapper` for residual SAC;
  * `Monitor`.
* Hyper-parameters come from `configs/algos.yaml`; the sweep overrides only `lr` and `γ`.
* Residual SAC:
  * `model.actor.mu.weight/bias = 0` (line 186) → mean residual 0 → the untrained agent **is** the rule.
    Exploration noise (log σ) is still active.
  * `prefill_with_base(model, 20 000)`: rule-only transitions go into the replay buffer and count towards the
    500 k steps.
  * Then `learn(500 000 − 20 000, reset_num_timesteps=False)`.
* `ValidationCallback`: every 50 k steps, mean validation saving over the 10 training homes. The best one is saved
  as `best_model.zip` (checkpoint selection on validation only).

### `agents/residual.py`
* `combine`: `clip(base + r, −1, 1)`.
* `ResidualWrapper`: appends the rule's action to the observation (15 numbers) and adds the residual.
* `ResidualPolicy`: the same at evaluation time (tested to match the wrapper).
* `prefill_with_base`: mirrors SB3's own `_store_transition`. At an episode end it stores the true last
  observation (`terminal_observation`).

### `agents/policy_adapter.py`
* `SB3Policy`: `model.predict(deterministic=True)`. Maps the discrete index to a set-point; MaskablePPO gets the
  same mask as in training.

### `experiments/`
* `run_sweep.py`:
  * `sweep`: 4 algorithms × lr {1e-4, 3e-4, 1e-3, 3e-3} × γ {0.97, 0.99} × seeds {0, 1}, plus γ-edge runs = 74 runs;
  * `select`: highest mean validation per algorithm → `results/selected_configs.json`;
  * `final`: the selected setting × seeds 100–104 → 20 runs.
* `evaluate_agents.py`: the **one** test-year evaluation.
  * Seed CI: average over homes per seed, then t-CI and bootstrap over 5 seeds.
  * Paired: per home, the agent (mean of its seeds) minus the baseline, then CI over homes.
* `value_of_information.py`: MPC, MPC with the true future (`MPCPerfect`) and LP → decomposes the gap.
* `compare_reactive.py`: paired comparison with the reactive baseline, computed from the saved CSVs only.

### `tests/` (51 tests)
* **No leakage:** `test_observation_uses_only_past_load_and_pv`, `test_train_episodes_never_touch_validation_or_test_days`,
  `test_causal_baselines_ignore_the_current_hour`, `test_mpc_first_day_does_not_depend_on_the_future`.
* **Physics:** `test_round_trip_efficiency`, `test_soc_always_inside_bounds_and_energy_balance`,
  `test_zero_export_battery_never_feeds_the_grid`.
* **Reward:** `test_episode_rewards_add_up_to_the_money_metric`, `test_potential_shaping_with_gamma_one_equals_terminal_credit`.
* **Oracle:** `test_lp_plan_replayed_in_env_matches_lp_objective`, `test_nobody_beats_the_oracle`.
* **Residual:** `test_zero_residual_is_the_rule`, `test_wrapper_matches_eval_policy`, `test_prefill_stores_base_policy_transitions`.
* **Gymnasium API:** `test_check_env_*` (`gymnasium.utils.env_checker.check_env`).

## 4. Numbers to know by heart

| | |
|---|---|
| Homes | 10 training + 24 never seen (from 147 candidates of 300) |
| Split | train 563 days · validation 24 weeks (days 8–14 of every month) · test Jul 2012 – Jun 2013 |
| Battery | 10 kWh, 5 kW, 95 % each way (90 % round trip), SoC 10–90 % |
| Tariff (Jeju, 2023-05-16) | light 22–08 h, mid 08–16 h, peak 16–22 h; 125.8 / 153.8 / 172.4 (spring, autumn) and 138.7 / 184.7 / 220.5 won/kWh |
| Budget | 500 k steps per run (≈ 57 years of hours); evaluation every 50 k |
| Tuning | 74 runs, 2 seeds each; selected lr 1e-3 for all; γ 0.99 (rSAC, DQN), 0.995 (SAC), 0.97 (MaskablePPO) |
| Test saving, training / unseen homes | residual SAC 17.7 / 14.3 · DQN 15.1 / 12.1 · SAC 14.2 / 12.2 · MaskablePPO 12.6 / 11.0 · rule 14.1 / 12.4 · MPC 14.2 / 13.8 · reactive self-cons. 17.0 / 14.1 · LP 26.2 / 23.0 |
| Residual SAC vs. rule | +3.7 pp [2.1, 5.3] (10/10 homes) · +1.9 pp [1.3, 2.6] (22/24) |
| Residual SAC vs. MPC | +3.5 pp [2.4, 4.7] · +0.5 pp [−1.0, 2.0] (n.s.) |
| Share of oracle | 68 % / 64 % |
| Value of information | perfect forecast +11.9 / +9.1 pp; 48 h horizon costs 0.09 / 0.06 pp |
| Winner's curse (validation) | 16.99 → 16.74 · 14.50 → 14.20 · 14.35 → 14.19 · 13.26 → 12.54 |

## 5. Likely questions and answers

### Problem and data
**Why this problem?**
* It is a real sequential decision: energy stored now is used hours later.
* There is a clear objective (money), real data, and a computable optimum (LP), so the RL result can be judged
  against an upper bound.

**Australian homes with a Korean tariff — is that valid?**
* Ausgrid is public (CC BY), real, has load **and** PV of the same homes, and is documented in a peer-reviewed
  paper (Ratnam et al., 2017).
* The tariff is used as a real price signal.
* Seasons are reversed, which I state as a limitation.

**Why hourly, not half-hourly?**
* It is the tariff's resolution and keeps episodes short.
* Coarse evaluation can overstate savings (Pinter et al., 2025). This is a stated limitation.

**Why a time split, and not random days?**
* The test year must come after the training data, as in deployment, so nothing from the "future" is used.
* Validation is spread over all months so tuning sees every season.

### MDP design
**Why doesn't the agent see the current hour's load and PV?**
* The decision is taken at the start of the hour, before they are measured.
* Giving them would be information from the future. A test checks it.

**Then isn't zero-export cheating — it uses the current load?**
* No. It is what the inverter hardware does within the hour (a CT clamp measures the load). The agent never
  observes it.
* The LP and all baselines have the same physics.

**Why "savings" and not −cost?**
* The bill depends mostly on the household, not on the battery.
* With −cost, that large uncontrollable part dominates the return and its variance. In pilots the signal was
  buried.
* Savings subtracts the no-battery bill, which the agent cannot influence, so the optimal policy is the same.

**What does the shaping do, and does it change the optimal policy?**
* Φ = value of stored energy. With shaping γ = 1, the per-episode sum of the shaping terms telescopes to the
  terminal credit, so the episode return equals the money metric exactly (tested). Rewards come earlier
  (when energy is stored).
* Ng et al.'s invariance guarantee needs the shaping γ equal to the agent's γ. Here the agent uses γ < 1, so
  in its discounted return stored energy gets a small bonus (1 − γ)Φ per hour, about 37 won/kWh per day at
  γ 0.99.
* I documented this trade-off. The pilot with shaping γ < 1 was worse: the agent emptied the battery at a loss.

**Why the terminal credit?**
* Without it, a policy could empty the battery at the end of each episode and look better.
* With it, energy left over is valued at 154.7 won/kWh, the same in the env, the evaluation and the LP.

**Why 11 discrete levels?**
* 5 levels (2.5 kW steps) were too coarse for ~1 kW household loads (pilot: 0.5 % vs 5.0 % saving).
* 11 levels give 1 kW steps and still a small action set for DQN.

**Why is the episode truncated and not terminated?**
* The task continues after the 7 days. Marking it as truncated lets SB3 bootstrap the value instead of treating
  the end as a terminal state with value 0.

### Algorithms
**Why these algorithms?**
* SAC: continuous action, off-policy, sample-efficient, entropy for exploration.
* DQN: the standard value-based method for a discretised action.
* MaskablePPO: the on-policy reference.
* Residual SAC: puts the domain rule into RL.
* Together they cover value-based / actor-critic and on- / off-policy.

**Why did plain PPO fail?**
* The Gaussian policy on a bounded action got stuck at the bound (buy-and-hold, 0.2 %); more entropy did not help.
* Fix: a categorical policy over 11 levels (Tang & Agrawal, 2020) plus masking of levels that equal idle at the
  SoC bounds (Huang & Ontañón, 2022).

**What is residual RL and why does it work here?**
* Final action = clip(rule + r). The last actor layer is initialised to 0, so the untrained agent is exactly the
  rule (tested).
* It only has to learn corrections, for example charging more at night and keeping energy for the evening peak.

**Why the 20 k rule warm-up?**
* By default SB3 fills the buffer with uniformly random actions. The critic then learns values far from the rule
  ("cold start", DAWN 2026).
* With the random warm-up, 11 of 12 runs (lr ≤ 1e-3) stayed within 0.06 pp of the rule. With rule transitions,
  every setting improved, for example 13.4 → 16.8 % on validation.
* The 20 k steps count inside the 500 k budget, so the comparison stays fair.

**Which parts did you implement yourself?**
* Myself: the environment, data pipeline and splits, all baselines including the LP oracle and MPC, the residual
  wrapper and the warm-up, the action masking, the evaluation and statistics, the sweep and selection, and the
  figures.
* Libraries: the RL algorithms (Stable-Baselines3, sb3-contrib), as allowed.

### Experiments and statistics
**How were hyper-parameters chosen?**
* A grid over lr and γ, 2 seeds, validation only.
* Edge rule (Google Tuning Playbook): when the best value lay on the grid edge, the grid was extended (lr 3e-3;
  γ 0.995 / 0.95 / 0.998). All selected values are now interior.
* The final numbers use 5 **new** seeds, to avoid the selection bias of reusing the tuning seeds.

**What do the confidence intervals mean?**
* Seed CI: 95 % Student-t over the 5 seed means (df 4), showing training randomness.
* Paired CI: over homes (df 9 or 23) of the per-home difference to a baseline. Pairing removes the large
  home-to-home differences in the bill.
* A bootstrap is in the CSVs as a check.

**Is residual SAC really better than the rule?**
* Yes. The paired CIs exclude 0 on both groups: +3.7 [2.1, 5.3] and +1.9 [1.3, 2.6].
* It is better on 32 of 34 homes.

**Why are the savings lower on unseen homes?**
* The oracle's saving also drops (26.2 → 23.0 %). Both groups use the same test year, so it is the homes,
  not the time.
* As a share of the oracle saving the drop is only 68 → 64 %.

**Why are validation numbers called optimistic?**
* There are 24 short validation episodes, each ending with a terminal credit (+1.1 pp for the rule, +4.2 pp for
  the LP). The test year is one episode (< 0.1 pp).
* That is why every comparison in the report uses the test numbers.

**What is the "winner's curse"?**
* Choosing the best of many configurations on noisy validation picks one that was partly lucky.
* Retraining with new seeds gave slightly lower validation scores for all four algorithms (Eimer et al., 2023).
  The ranking held.

### Results and interpretation
**Why is the oracle so far ahead (26 % vs 18 %)?**
* It knows the future load and PV.
* The same MPC code given the true future reaches 26.1 %, i.e. the oracle. With a forecast it gets 14.2 %.
* So the gap is information (+11.9 pp), not the optimiser or the controller. The literature agrees: Bean & Khan
  (2018) report 1–10 % with real forecasts vs 7–23 % with perfect ones.

**Why do plain SAC and DQN only match the rule?**
* This is a common finding:
  * Sage et al. (2025): plain SAC "fails to learn a useful policy";
  * CityLearn 2021: 3 of the top 4 entries were worse than an hour-of-day rule;
  * Ruddick et al. (2024): on real homes, RL that was still in training cost 25.5 % more than the other methods.
* The rule already encodes the main structure of the tariff, and learning that from scratch under noisy
  household loads is hard.

**Why didn't you beat the reactive self-consumption baseline significantly?**
* It sees the current hour, which the agent does not; it is a stronger reference, not a fair competitor.
* Residual SAC still matches it (+0.7 / +0.3 pp, n.s.).
* Giving the agent that input would be a new problem, and re-testing a redesigned method on the same test year
  risks overfitting to it (Dwork et al., 2015). Future work, on a fresh test period.

**What did the agent learn?** (slide "three test days")
* It charges with cheap night energy, like the oracle, and spends it through the day and the evening peak.
* The rule charges one night hour and is empty before the peak.
* Over 3 days: oracle 1,440 won, residual SAC 1,201, rule 468.

**What failed?**
* v1 let the battery export for nothing. Agents kept it full and stored no PV (SAC stored 0 kWh of PV), and all
  lost to the rules → v2 zero-export.
* Plain PPO (0.2 %).
* Residual SAC without the rule warm-up.
* −cost reward and shaping with γ < 1.
* All are kept as ablations in the report.

### Honesty / protocol
**Did you look at the test set more than once?**
* The v1 environment was evaluated on the test year once. After that, the zero-export change was made,
  motivated by a validation diagnosis and real inverter behaviour.
* So the v2 test numbers are not a first look. This is stated as a protocol deviation.
* All v2 choices were made on validation, and the v2 agents were evaluated once.

**Is the tuning fair across algorithms?**
* Same grid, network (2 × 64), steps and evaluation for all.
* Because of the edge extensions, SAC got 10 settings and the others 9. Stated as a deviation.

**Did you use AI tools?**
* Yes, AI coding assistance was used, which the course allows. I checked and can explain every part of the code
  (this document).

## 6. Things not to claim
* Do **not** say RL "beats everything". Say: residual SAC beats every baseline that has the same information,
  significantly beats the rule, and is better than MPC on training homes only (n.s. on unseen homes).
* Do **not** say the shaping is policy-invariant — see above.
* Do **not** say the reactive baseline is beaten (n.s.).
* Do **not** say battery size, price or degradation were studied — they were fixed assumptions.
* The rule's `soc_target 0.3` does **not** mean it stops at 30 %: hourly full-power charging overshoots to ~5.7 kWh.

## 7. Live demo (if asked), no GPU needed
```bash
python -m pytest -q                         # 51 tests
python -m baselines.evaluate_baselines      # baselines on validation + test (~10 min)
python -m scripts.make_figures              # rebuilds all figures from results/
```
Loading a trained model: README → "Trained models".
