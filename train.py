"""Train one shared PPO policy for one condition and seed.

    python train.py --condition control --seed 0
    python train.py --condition no_expansion --seed 0 --timesteps 500000

Outputs runs/<condition>/seed_<seed>/{model.zip, monitor.csv, config.yaml}.
"""

import argparse
import shutil
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecMonitor

from lymphrl.env import load_config
from lymphrl.vec_env import CloneVecEnv

# condition name -> LymphSim keyword arguments
CONDITIONS = {
    "control": {},
    "no_expansion": {"expansion": False},
    "fty720": {"fty720": True},
}


def train(condition, seed, config="config.yaml", timesteps=None, out="runs"):
    cfg = load_config(config)
    p = cfg["ppo"]
    run_dir = Path(out) / condition / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config, run_dir / "config.yaml")

    torch.set_num_threads(1)
    env = VecMonitor(CloneVecEnv(cfg, seed=seed, **CONDITIONS[condition]),
                     filename=str(run_dir / "monitor.csv"))
    model = MaskablePPO(
        "MlpPolicy", env, seed=seed, verbose=0,
        n_steps=p["n_steps"], batch_size=p["batch_size"], n_epochs=p["n_epochs"],
        learning_rate=p["learning_rate"], gamma=p["gamma"], gae_lambda=p["gae_lambda"],
        clip_range=p["clip_range"], ent_coef=p["ent_coef"],
        policy_kwargs={"net_arch": p["net_arch"]},
    )
    model.learn(total_timesteps=timesteps or p["total_timesteps"])
    model.save(run_dir / "model.zip")
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=CONDITIONS, default="control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    print(train(a.condition, a.seed, a.config, a.timesteps, a.out))
