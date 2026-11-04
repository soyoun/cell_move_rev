"""Record one clone's complete trajectory under a trained policy (Supplementary Table 2).

    python trace_cell.py --seed 0

Picks, from evaluation episodes, the first clone that starts outside the
draining LN, is primed, reaches tissue and becomes a memory cell, and writes
every timestep to results/example_trajectory.csv.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO

from evaluate import EVAL_SEED_OFFSET
from lymphrl.env import (ACTION_NAMES, COMPARTMENT_NAMES, CM, EM, NAIVE, NDLN, PHENOTYPE_NAMES,
                         TISSUE, LymphSim, load_config)


def trace_episode(sim, model, ep_seed):
    obs = sim.reset(seed=ep_seed)
    rows, done = [], False
    while not done:
        masks = sim.action_masks()
        with torch.no_grad():
            dist = model.policy.get_distribution(torch.as_tensor(obs), action_masks=masks)
        probs = dist.distribution.probs.numpy()
        act, _ = model.predict(obs, deterministic=False, action_masks=masks)
        before = dict(t=sim.t, loc=sim.loc.copy(), phen=sim.phen.copy(), size=sim.size.copy(),
                      stim=sim.stim.copy(), antigen=sim.antigen, obs=obs.copy(), masks=masks,
                      probs=probs, act=act)
        obs, rew, done, info = sim.step(act)
        rows.append((before, sim.loc.copy(), sim.phen.copy(), sim.size.copy(), sim.stim.copy(), rew))
    return rows


def clone_table(rows, i, dt):
    out = []
    for b, loc, phen, size, stim, rew in rows:
        out.append({
            "step": b["t"], "day": b["t"] * dt / 24,
            "compartment": COMPARTMENT_NAMES[b["loc"][i]], "phenotype": PHENOTYPE_NAMES[b["phen"][i]],
            "tissue_antigen": round(b["antigen"], 3),
            "obs_local_signal": round(float(b["obs"][i, 7]), 3),
            "obs_inflammation": round(float(b["obs"][i, 12]), 3),
            "permitted": "/".join(a for a, ok in zip(ACTION_NAMES, b["masks"][i]) if ok),
            "p_LN": round(float(b["probs"][i, 0]), 3), "p_Blood": round(float(b["probs"][i, 1]), 3),
            "p_Tissue": round(float(b["probs"][i, 2]), 3),
            "action": ACTION_NAMES[int(b["act"][i])],
            "next_compartment": COMPARTMENT_NAMES[loc[i]], "next_phenotype": PHENOTYPE_NAMES[phen[i]],
            "clone_size": round(float(size[i]), 1), "cum_stimulation": round(float(stim[i]), 2),
            "reward": round(float(rew[i]), 4),
        })
    return pd.DataFrame(out)


def main(seed, max_episodes=50):
    cfg = load_config("config.yaml")
    model = MaskablePPO.load(f"runs/control/seed_{seed}/model.zip", device="cpu")
    sim = LymphSim(cfg, infection=True)
    for ep in range(max_episodes):
        rows = trace_episode(sim, model, EVAL_SEED_OFFSET + ep)
        start_loc = rows[0][0]["loc"]
        locs = np.array([r[1] for r in rows])
        final_phen = rows[-1][2]
        ok = ((start_loc == NDLN) & (locs == TISSUE).any(axis=0) & np.isin(final_phen, [CM, EM]))
        if ok.any():
            i = int(np.argmax(ok))
            df = clone_table(rows, i, cfg["time"]["dt_hours"])
            df.insert(0, "episode_seed", EVAL_SEED_OFFSET + ep)
            df.insert(1, "clone", i)
            df.to_csv("results/example_trajectory.csv", index=False)
            return df
    raise RuntimeError("no clone met the criteria")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    df = main(ap.parse_args().seed)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    print(df.drop(columns=["episode_seed"]).to_string(index=False))
