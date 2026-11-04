"""Evaluate trained policies and baselines; write one row per episode.

    python evaluate.py --runs runs --out results/metrics.csv

Every trained seed is evaluated under control and FTY720 scenarios on infected
episodes; the textbook and random baselines are evaluated on the same episode
seeds. Training seed is the experimental unit for statistics.
"""

import argparse
from pathlib import Path

import pandas as pd
from sb3_contrib import MaskablePPO

from lymphrl.env import LymphSim, load_config
from lymphrl.metrics import episode_metrics, rollout
from lymphrl.policies import ppo_policy, random_policy, textbook_policy

SCENARIOS = {"control": {}, "fty720": {"fty720": True}}
EVAL_SEED_OFFSET = 100_000  # keeps evaluation episodes disjoint from training


def evaluate_policy(cfg, policy, scenario, episodes, sim_kwargs=None):
    kw = dict(SCENARIOS[scenario], **(sim_kwargs or {}))
    sim = LymphSim(cfg, infection=True, **kw)
    rows = []
    for ep in range(episodes):
        m = episode_metrics(rollout(sim, policy, seed=EVAL_SEED_OFFSET + ep))
        m["episode"] = ep
        rows.append(m)
    return rows


def main(runs, out, config, episodes):
    cfg = load_config(config)
    episodes = episodes or cfg["evaluation"]["episodes"]
    det = cfg["evaluation"]["deterministic"]
    rows = []

    for model_path in sorted(Path(runs).glob("*/seed_*/model.zip")):
        condition, seed = model_path.parent.parent.name, int(model_path.parent.name.split("_")[1])
        model = MaskablePPO.load(model_path, device="cpu")
        sim_kwargs = {"expansion": False} if condition == "no_expansion" else {}
        for scenario in SCENARIOS:
            for r in evaluate_policy(cfg, ppo_policy(model, det), scenario, episodes, sim_kwargs):
                rows.append(dict(r, policy=f"ppo_{condition}", seed=seed, scenario=scenario))

    for name, pol in [("textbook", textbook_policy), ("random", random_policy)]:
        for scenario in SCENARIOS:
            for r in evaluate_policy(cfg, pol, scenario, episodes):
                rows.append(dict(r, policy=name, seed=-1, scenario=scenario))

    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/metrics.csv")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--episodes", type=int, default=None)
    a = ap.parse_args()
    df = main(a.runs, a.out, a.config, a.episodes)
    pd.set_option("display.width", 250)
    print(df.groupby(["policy", "scenario"]).mean(numeric_only=True).drop(columns=["episode", "seed"]).round(2).T)
