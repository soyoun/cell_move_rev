"""Episode rollouts and the quantitative read-outs compared with experimental data."""

import numpy as np

from .env import LymphSim, DLN, NDLN, BLOOD, TISSUE, NAIVE, EFFECTOR, CM, EM


def rollout(sim, policy, seed=None):
    """Run one episode; return per-step arrays of shape (T, n_clones) plus globals."""
    obs = sim.reset(seed=seed)
    rec = {k: [] for k in ("loc", "phen", "size", "stim", "reward")}
    antigen, presentation = [], []
    done = False
    while not done:
        act = policy(obs, sim)
        obs, rew, done, info = sim.step(act)
        rec["loc"].append(sim.loc.copy())
        rec["phen"].append(sim.phen.copy())
        rec["size"].append(sim.size.copy())
        rec["stim"].append(sim.stim.copy())
        rec["reward"].append(rew)
        antigen.append(info["antigen"])
        presentation.append(sim.presentation)
    out = {k: np.array(v) for k, v in rec.items()}
    out["antigen"] = np.array(antigen)
    out["presentation"] = np.array(presentation)
    out["inflammation_threshold"] = sim.cfg["infection"]["inflammation_threshold"]
    out["infected"] = sim.infected
    out["onset"] = sim.onset
    out["cleared_step"] = sim.cleared_step
    out["dt_hours"] = sim.cfg["time"]["dt_hours"]
    return out


def _run_lengths(mask):
    """Lengths of completed runs of True in each column (runs touching the end are censored)."""
    lengths = []
    T, n = mask.shape
    for j in range(n):
        run = 0
        for t in range(T):
            if mask[t, j]:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
    return lengths


def episode_metrics(ep):
    dt = ep["dt_hours"]
    loc, phen, size = ep["loc"], ep["phen"], ep["size"]
    in_ln = loc <= NDLN
    m = {"infected": ep["infected"]}

    naive_ln = _run_lengths(in_ln & (phen == NAIVE))
    m["naive_ln_dwell_h"] = np.mean(naive_ln) * dt if naive_ln else np.nan
    blood = _run_lengths(loc == BLOOD)
    m["blood_dwell_h"] = np.mean(blood) * dt if blood else np.nan
    m["naive_in_tissue_frac"] = float(np.mean(loc[phen == NAIVE] == TISSUE)) if (phen == NAIVE).any() else 0.0

    # mean number of cells of each phenotype in blood (compare with blood counts under FTY720)
    # and the share of each phenotype's cells that is in blood (redistribution, independent of
    # how many cells of that phenotype were generated)
    for p, name in [(NAIVE, "naive"), (EFFECTOR, "effector"), (CM, "cm"), (EM, "em")]:
        in_blood = np.where((phen == p) & (loc == BLOOD), size, 0.0).sum()
        total = np.where(phen == p, size, 0.0).sum()
        m[f"blood_{name}"] = float(in_blood / len(loc))
        m[f"bloodfrac_{name}"] = float(in_blood / total) if total > 0 else np.nan

    if not ep["infected"]:
        return m

    # search strategy: per-step probability that a naive cell leaves its LN, by situation
    prev_loc, prev_phen, nxt = loc[:-1], phen[:-1], loc[1:]
    infl = (ep["antigen"][:-1] > ep["inflammation_threshold"])[:, None]
    presenting = (ep["presentation"][:-1] > ep["inflammation_threshold"])[:, None]
    naive_ln = (prev_phen == NAIVE) & (prev_loc <= NDLN)
    for name, cond in [("leave_ln_no_antigen", infl & naive_ln & ~((prev_loc == DLN) & presenting)),
                       ("leave_ln_antigen", naive_ln & (prev_loc == DLN) & presenting)]:
        m[name] = float((nxt[cond] == BLOOD).mean()) if cond.any() else np.nan

    onset = ep["onset"]
    eff = phen == EFFECTOR
    m["primed_frac"] = float(np.mean((phen != NAIVE).any(axis=0)))

    eff_tissue = (eff & (loc == TISSUE)).any(axis=1)
    first = np.argmax(eff_tissue) if eff_tissue.any() else None
    m["time_to_tissue_h"] = (first - onset) * dt if first is not None else np.nan

    eff_cells = np.where(eff, size, 0.0).sum(axis=1)
    n_primed = max((phen != NAIVE).any(axis=0).sum(), 1)
    m["burst_size"] = float(eff_cells.max() / n_primed)
    m["peak_day"] = float((np.argmax(eff_cells) - onset) * dt / 24)
    # effector localisation while infection is active (behaviour afterwards is not reward-shaped)
    active = (ep["antigen"] > 0)[:, None] & eff
    denom = max(np.where(active, size, 0).sum(), 1e-9)
    m["eff_tissue_frac"] = float(np.where(active & (loc == TISSUE), size, 0).sum() / denom)
    m["eff_ln_frac"] = float(np.where(active & (loc <= NDLN), size, 0).sum() / denom)
    m["eff_blood_frac"] = float(np.where(active & (loc == BLOOD), size, 0).sum() / denom)

    c = ep["cleared_step"]
    m["cleared"] = c is not None
    m["clearance_day"] = (c - onset) * dt / 24 if c is not None else np.nan
    m["antigen_auc"] = float(ep["antigen"].sum() * dt / 24)

    final_phen, final_size = phen[-1], size[-1]
    cm = final_size[final_phen == CM].sum()
    em = final_size[final_phen == EM].sum()
    m["memory_cells"] = float(cm + em)
    m["cm_frac"] = float(cm / (cm + em)) if cm + em > 0 else np.nan
    m["return"] = float(ep["reward"].sum())
    return m
