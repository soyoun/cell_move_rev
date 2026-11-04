"""Sensitivity analyses.

    python sensitivity.py fty      # FTY720 efficacy x start time, trained control policies
    python sensitivity.py params   # retrain under altered parameters, evaluate each

fty:    no retraining; the drug is applied to the policies in runs/control.
params: each variant gets its own policies (5 seeds), because the learned
        behaviour is optimised for its environment. Textbook and random baselines
        are re-evaluated under the same variant.
Outputs results/sensitivity_fty.csv and results/sensitivity_params.csv
(one row per episode).
"""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

import evaluate
from lymphrl.env import load_config
from run_all import keep_awake
from train import train

FTY_EFFICACY = [0.5, 0.8, 0.95, 0.99]
FTY_START = [None, 4, 8, 16]  # None = before infection; otherwise steps (6 h) after onset

# variant name -> {config section: {key: value}}
PARAM_VARIANTS = {
    "baseline": {},
    "p_dLN_0.05": {"population": {"p_hev_to_dLN": 0.05}},
    "p_dLN_0.20": {"population": {"p_hev_to_dLN": 0.20}},
    "fold_1000": {"expansion": {"fold": 1000}},
    "fold_16000": {"expansion": {"fold": 16000}},
    "kill_credit_0": {"reward": {"kill_credit": 0.0}},
    "kill_credit_0.5": {"reward": {"kill_credit": 0.5}},
    "kill_credit_2": {"reward": {"kill_credit": 2.0}},
    "gamma_0.95": {"ppo": {"gamma": 0.95}},
    "gamma_0.995": {"ppo": {"gamma": 0.995}},
    "no_systemic_signal": {"observation": {"global_features": []}},
}
PARAM_SEEDS = 5
PARAM_TIMESTEPS = 15_000_000  # learning curves plateau by ~10M
EPISODES = 100


def with_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for section, values in overrides.items():
        cfg[section].update(values)
    return cfg


# ------------------------------------------------------------------- FTY720
def _fty_seed(model_path, config):
    from sb3_contrib import MaskablePPO
    from lymphrl.policies import ppo_policy

    base = load_config(config)
    model = MaskablePPO.load(model_path, device="cpu")
    seed = int(Path(model_path).parent.name.split("_")[1])
    rows = []
    for eff in FTY_EFFICACY:
        for start in FTY_START:
            cfg = with_overrides(base, {"fty720": {"efficacy": eff, "start_after_onset_steps": start}})
            for scen in evaluate.SCENARIOS:
                if scen == "control" and (eff, start) != (FTY_EFFICACY[0], FTY_START[0]):
                    continue  # control does not depend on drug settings; evaluate once
                for r in evaluate.evaluate_policy(cfg, ppo_policy(model), scen, EPISODES):
                    rows.append(dict(r, seed=seed, scenario=scen, efficacy=eff,
                                     start_day=None if start is None else start * 6 / 24))
    return rows


def run_fty(runs, config, workers):
    models = sorted(Path(runs, "control").glob("seed_*/model.zip"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = pool.map(_fty_seed, models, [config] * len(models))
    df = pd.DataFrame([r for part in parts for r in part])
    df.to_csv("results/sensitivity_fty.csv", index=False)
    return df


# ------------------------------------------------------------- parameters
def _train_job(args):
    variant, seed, cfg_path, out = args
    return train("control", seed, cfg_path, PARAM_TIMESTEPS, out)


def _eval_variant(args):
    variant, run_dir, cfg_path = args
    df = evaluate.main(run_dir, f"{run_dir}/metrics.csv", cfg_path, EPISODES)
    df["variant"] = variant
    return df


def run_params(config, workers, out_root="runs_sensitivity"):
    base = load_config(config)
    jobs, evals = [], []
    for name, overrides in PARAM_VARIANTS.items():
        run_dir = Path(out_root) / name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = run_dir / "config.yaml"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(with_overrides(base, overrides), f, sort_keys=False)
        evals.append((name, str(run_dir), str(cfg_path)))
        for s in range(PARAM_SEEDS):
            if not (run_dir / "control" / f"seed_{s}" / "model.zip").exists():
                jobs.append((name, s, str(cfg_path), str(run_dir)))

    print(f"{len(jobs)} training runs to do, {workers} at a time", flush=True)
    keep_awake(True)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for path in pool.map(_train_job, jobs):
                print("done", path, flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            df = pd.concat(pool.map(_eval_variant, evals), ignore_index=True)
    finally:
        keep_awake(False)
    df.to_csv("results/sensitivity_params.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", choices=["fty", "params"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    Path("results").mkdir(exist_ok=True)
    if a.analysis == "fty":
        run_fty(a.runs, a.config, a.workers)
    else:
        run_params(a.config, a.workers)
