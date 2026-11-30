"""Copy the small, reportable artefacts out of runs/ (which is git-ignored) into the repository.

Usage:  python -m scripts.collect_artifacts
Writes:
  models/<run>/                     the 20 final models: best_model.zip (the evaluated checkpoint), config.json,
                                    progress.csv (validation learning curve), summary.json
  results/curves/sweep/<run>.csv    validation learning curve of every sweep run
  results/final_runs.csv            best validation saving of every final run (seeds 100-104)
  results/ablation_rsac_warmup.csv  residual SAC sweep with the SB3 default random warm-up vs. the rule warm-up
No training and no evaluation is run; files are only copied or summarised.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

RUNS = Path("runs")
MODELS = Path("models")
CURVES = Path("results/curves/sweep")
MODEL_FILES = ("best_model.zip", "config.json", "progress.csv", "summary.json")


def run_dirs(parent: Path) -> list[Path]:
    """Finished runs only (summary.json is written at the very end of training)."""
    return sorted(p.parent for p in parent.glob("*/summary.json"))


def describe(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    curve = pd.read_csv(run / "progress.csv")
    return dict(run=run.name, algo=cfg["algo"], lr=cfg["hyperparameters"]["learning_rate"],
                gamma=cfg["hyperparameters"]["gamma"], seed=cfg["seed"],
                best_val_saving_pct=curve.val_saving_pct.max(), final_val_saving_pct=curve.val_saving_pct.iloc[-1])


def main() -> None:
    final = run_dirs(RUNS / "final")
    for run in final:
        out = MODELS / run.name
        out.mkdir(parents=True, exist_ok=True)
        for name in MODEL_FILES:
            shutil.copy2(run / name, out / name)
    pd.DataFrame([describe(r) for r in final]).to_csv("results/final_runs.csv", index=False)

    CURVES.mkdir(parents=True, exist_ok=True)
    sweep = run_dirs(RUNS / "sweep")
    for run in sweep:
        shutil.copy2(run / "progress.csv", CURVES / f"{run.name}.csv")

    # the random warm-up runs predate the --base-warmup flag, so their config has no base_warmup_steps field
    rows = [dict(describe(r), warmup="random (SB3 default, learning_starts=5000)")
            for r in run_dirs(RUNS / "ablation_rsac_random_warmup")]
    rows += [dict(describe(r), warmup="rule (20k base-policy transitions)")
             for r in sweep if json.loads((r / "config.json").read_text())["algo"] == "rsac"]
    pd.DataFrame(rows).to_csv("results/ablation_rsac_warmup.csv", index=False)

    print(f"models: {len(final)} runs -> {MODELS}/ | sweep curves: {len(sweep)} -> {CURVES}/ | "
          f"ablation rows: {len(rows)}")


if __name__ == "__main__":
    main()
