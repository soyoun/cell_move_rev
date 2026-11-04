"""Collect per-timestep population read-outs for the time-course figure panels.

    python -m figures.timecourses     (from the model/ directory)

Writes results/timecourses.csv: one row per (policy, scenario, seed, step since
infection onset), averaged over evaluation episodes.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import EVAL_SEED_OFFSET
from lymphrl.env import BLOOD, EFFECTOR, CM, EM, TISSUE, LymphSim, load_config
from lymphrl.metrics import rollout
from sensitivity import with_overrides

CONFIG = "config.yaml"
EPISODES_PPO = 50       # per trained seed
EPISODES_BASELINE = 200
STEPS_AFTER_ONSET = 72  # 18 days, available for every onset time

SCENARIOS = {
    "control": ({}, {}),
    "fty720_before": ({"fty720": True}, {"fty720": {"efficacy": 0.95, "start_after_onset_steps": None}}),
    "fty720_day2": ({"fty720": True}, {"fty720": {"efficacy": 0.95, "start_after_onset_steps": 8}}),
}


def _episode_series(ep):
    s, onset = ep["size"], ep["onset"]
    sl = slice(onset, onset + STEPS_AFTER_ONSET)
    phen, loc, size = ep["phen"][sl], ep["loc"][sl], s[sl]
    eff = phen == EFFECTOR
    return {
        "antigen": ep["antigen"][sl],
        "cells": size.sum(axis=1),
        "effector": np.where(eff, size, 0).sum(axis=1),
        "effector_tissue": np.where(eff & (loc == TISSUE), size, 0).sum(axis=1),
        "memory": np.where((phen == CM) | (phen == EM), size, 0).sum(axis=1),
        "blood": np.where(loc == BLOOD, size, 0).sum(axis=1),
    }


def _job(args):
    policy_name, model_path, seed, scenario, expansion = args
    from sb3_contrib import MaskablePPO
    from lymphrl.policies import ppo_policy, random_policy, textbook_policy

    sim_kw, overrides = SCENARIOS[scenario]
    cfg = with_overrides(load_config(CONFIG), overrides)
    sim = LymphSim(cfg, infection=True, expansion=expansion, **sim_kw)
    if model_path:
        policy, n = ppo_policy(MaskablePPO.load(model_path, device="cpu")), EPISODES_PPO
    else:
        policy, n = {"textbook": textbook_policy, "random": random_policy}[policy_name], EPISODES_BASELINE

    acc = None
    for ep in range(n):
        series = _episode_series(rollout(sim, policy, seed=EVAL_SEED_OFFSET + ep))
        acc = series if acc is None else {k: acc[k] + v for k, v in series.items()}
    out = pd.DataFrame({k: v / n for k, v in acc.items()})
    out["day"] = np.arange(STEPS_AFTER_ONSET) * cfg["time"]["dt_hours"] / 24
    out["policy"], out["scenario"], out["seed"] = policy_name, scenario, seed
    return out


def main(workers=10):
    jobs = []
    for condition, expansion in [("control", True), ("no_expansion", False)]:
        for path in sorted(Path("runs", condition).glob("seed_*/model.zip")):
            seed = int(path.parent.name.split("_")[1])
            scenarios = SCENARIOS if condition == "control" else ["control"]
            jobs += [(f"ppo_{condition}", str(path), seed, s, expansion) for s in scenarios]
    jobs += [(b, None, -1, "control", True) for b in ("textbook", "random")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        df = pd.concat(pool.map(_job, jobs), ignore_index=True)
    df.to_csv("results/timecourses.csv", index=False)
    return df


if __name__ == "__main__":
    main()
