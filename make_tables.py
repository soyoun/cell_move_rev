"""Write Supplementary Table 1 (all parameters) from config.yaml.

    python make_tables.py --out ../revision/supplementary_table1_parameters.md

Values are read from the configuration used for every run, so the table cannot
drift from the code. Descriptions and rationale are maintained here.
"""

import argparse

from lymphrl.env import load_config

PHENO = ["naive", "effector", "CM", "EM"]

# (section, key) -> (symbol / name, description, rationale or source)
ROWS = [
    ("Time", None, None),
    (("time", "dt_hours"), "Timestep (h)", "About one division time of an activated CD8⁺ T cell [ref]; blood transit (minutes) is not resolved"),
    (("time", "episode_days"), "Episode length (days)", "Covers priming, expansion, contraction and early memory"),
    ("Population", None, None),
    (("population", "n_clones"), "Antigen-specific precursor clones (agents)", "Order of magnitude of naive precursor frequency for one epitope [ref]; each clone is one super-individual"),
    (("population", "init_fraction_dLN"), "Probability a clone starts in the draining LN", "Draining LN as a small share of total lymphoid tissue"),
    (("population", "p_hev_to_dLN"), "Share of blood→LN entries that reach the draining LN", "As above; varied 0.05–0.20 in sensitivity analysis"),
    ("Infection", None, None),
    (("infection", "p_infection"), "Share of training episodes with infection", "Remaining episodes are homeostatic; evaluation uses infected episodes"),
    (("infection", "onset_steps"), "Infection onset (steps, uniform)", "Onset days 0–3, unknown to the cells"),
    (("infection", "initial_load"), "Initial antigen load A₀ (a.u.)", "Normalisation"),
    (("infection", "growth_rate"), "Pathogen growth rate r (per step)", "Logistic growth, ~4-fold per day"),
    (("infection", "carrying_capacity"), "Carrying capacity K (a.u.)", "Normalisation of burden"),
    (("infection", "kill_rate"), "Killing rate k (per effector cell per step)", "Mass action; calibrated so that textbook trafficking clears infection in ~7 days"),
    (("infection", "inflammation_threshold"), "Inflammation / clearance threshold (a.u.)", "Below this, inflammation resolves and infection counts as cleared"),
    (("infection", "presentation_tau_steps"), "Antigen presentation delay τ (steps)", "Dendritic-cell transport from tissue to draining LN, ~1 day [ref]"),
    ("Priming", None, None),
    (("priming", "p_max"), "Maximal priming probability per step", "Naive cell in the draining LN at saturating presentation"),
    (("priming", "half_saturation"), "Presentation giving half-maximal priming", ""),
    ("Expansion and contraction", None, None),
    (("expansion", "fold"), "Burst size (fold)", "Clonal expansion of 10³–10⁴-fold in acute infection [ref]; varied 1000–16000"),
    (("expansion", "window_steps"), "Programmed expansion window (steps)", "5 days; expansion continues after brief antigen exposure [ref]"),
    (("contraction", "memory_fraction"), "Surviving fraction after contraction", "~90–95% of effectors die [ref]"),
    (("contraction", "steps"), "Contraction duration (steps)", "3 days, starting after the expansion window once infection has resolved"),
    ("Memory fate", None, None),
    (("memory", "s_half"), "Midpoint of P(CM) vs cumulative stimulation", "Strong or prolonged stimulation favours effector/EM fates [ref]"),
    (("memory", "s_scale"), "Slope scale of P(CM)", ""),
    (("memory", "stim_ln"), "Stimulation per step in draining LN (× presentation)", "Effector-phase clones only"),
    (("memory", "stim_tissue"), "Stimulation per step in tissue (× A/(A+1))", "Effector-phase clones only"),
    ("Migration (per-step success probability of an attempted move; 0 = impossible, masked)", None, None),
    (("migration", "egress"), "LN → blood (efferent lymph, S1PR1)", "All phenotypes [ref]"),
    (("migration", "hev_entry"), "Blood → LN (HEV; CCR7, CD62L)", "Naive and CM only [ref]"),
    (("migration", "tissue_entry_inflamed"), "Blood → inflamed tissue", "Effector and EM; CM at lower rate; never naive [ref]"),
    (("migration", "tissue_entry_resting"), "Blood → non-inflamed tissue", "Effector and EM surveillance"),
    (("migration", "afferent_exit"), "Tissue → draining LN (afferent lymph)", "All phenotypes found in tissue"),
    ("Observation", None, None),
    (("observation", "global_features"), "Systemic signal added to local observation", "Circulating inflammation; without it learning failed in 3 of 5 seeds (Supplementary Fig. 1)"),
    ("FTY720", None, None),
    (("fty720", "efficacy"), "Reduction of LN egress probability", "Varied 0.5–0.99 in Fig. 3"),
    (("fty720", "start_after_onset_steps"), "Start (steps after onset; null = before infection)", "Varied: before, +1, +2, +4 days"),
    ("Reward", None, None),
    (("reward", "burden_cost"), "Weight of shared pathogen burden (−A/K per step)", "Cost of infection over time, paid by every clone"),
    (("reward", "kill_credit"), "Weight of the clone's own killing (+killed/K)", "Individual credit; 0 still learns (Supplementary Fig. 1)"),
    ("Policy optimisation (Maskable PPO)", None, None),
    (("ppo", "total_timesteps"), "Training agent-steps per seed", "Learning curves plateau by ~10 million"),
    (("ppo", "n_steps"), "Rollout length per agent", "2 episodes; 5376 transitions per update"),
    (("ppo", "batch_size"), "Minibatch size", ""),
    (("ppo", "n_epochs"), "Epochs per update", "Stable-Baselines3 default"),
    (("ppo", "learning_rate"), "Learning rate (Adam)", "Stable-Baselines3 default"),
    (("ppo", "gamma"), "Discount factor γ", "Effective horizon 1/(1−γ) = 100 steps (25 days); 0.95 fails (Supplementary Fig. 1)"),
    (("ppo", "gae_lambda"), "GAE λ", "Default"),
    (("ppo", "clip_range"), "Clipping ε", "Default"),
    (("ppo", "ent_coef"), "Entropy coefficient", ""),
    (("ppo", "net_arch"), "Hidden layers (policy and value networks, separate)", "tanh activations"),
    ("Evaluation", None, None),
    (("evaluation", "episodes"), "Evaluation episodes per seed and condition", "Seeds disjoint from training"),
    (("evaluation", "deterministic"), "Deterministic actions at evaluation", "Actions are sampled from the policy"),
]


def fmt(value):
    if isinstance(value, list) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        return "; ".join(f"{p} {v:g}" for p, v in zip(PHENO, value))
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    if value is None:
        return "null"
    return str(value)


def main(out):
    cfg = load_config("config.yaml")
    lines = ["# Supplementary Table 1. Model and training parameters", "",
             "Generated by `model/make_tables.py` from `model/config.yaml`. "
             "[ref] marks statements that need a citation.", "",
             "| Parameter | Value | Rationale / source |", "|---|---|---|"]
    for key, name, why in ROWS:
        if name is None:
            lines.append(f"| **{key}** | | |")
            continue
        section, k = key
        lines.append(f"| {name} | {fmt(cfg[section][k])} | {why} |")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../revision/supplementary_table1_parameters.md")
    main(ap.parse_args().out)
