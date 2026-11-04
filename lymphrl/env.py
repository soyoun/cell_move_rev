"""Lymphocyte trafficking simulator.

Each agent is one antigen-specific clone (a super-individual): it carries a
clone size, a phenotype and a cumulative antigen-stimulation history, and its
members are assumed to traffic together. All clones share one policy.

Compartments: draining LN (dLN), non-draining lymphoid organs (ndLN), blood,
peripheral tissue. The agent only perceives "LN", "blood" or "tissue"; the two
LNs are distinguishable only through local antigen presentation.

Allowed routes (enforced by action masks; see action_masks()):
    LN     -> blood   efferent lymph, S1PR1-dependent egress
    blood  -> LN      HEV entry (lands in dLN with p_hev_to_dLN, else ndLN)
    blood  -> tissue  extravasation through (inflamed) endothelium
    tissue -> dLN     afferent lymph
Blood is a transit compartment: "stay" is not offered there, so a clone remains
in blood only when its exit attempt fails.
"""

import numpy as np
import yaml

# compartments
DLN, NDLN, BLOOD, TISSUE = 0, 1, 2, 3
COMPARTMENT_NAMES = ["dLN", "ndLN", "Blood", "Tissue"]

# phenotypes
NAIVE, EFFECTOR, CM, EM = 0, 1, 2, 3
PHENOTYPE_NAMES = ["Naive", "Effector", "CM", "EM"]

# actions: target compartment type; choosing the current one means stay
A_LN, A_BLOOD, A_TISSUE = 0, 1, 2
N_ACTIONS = 3
ACTION_NAMES = ["LN", "Blood", "Tissue"]

OBS_DIM = 12   # what a cell can sense in its own compartment
# optional systemic signals, selected by name in config observation.global_features
GLOBAL_FEATURES = ("inflammation", "presentation", "time")


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def loc_type(loc):
    """Map compartment to the action/observation location type (LN, blood, tissue)."""
    return np.where(loc <= NDLN, A_LN, np.where(loc == BLOOD, A_BLOOD, A_TISSUE))


class LymphSim:
    """Vectorised simulator of n_clones agents sharing one infection.

    Options that define experimental conditions:
        fty720       reduce LN egress (from fty720.start_after_onset_steps; null = whole episode)
        expansion    False reproduces the original no-expansion model
        infection    True / False forces an infected / homeostatic episode
    """

    def __init__(self, cfg, fty720=False, expansion=True, infection=None, seed=None):
        self.cfg = cfg
        self.fty720 = fty720
        self.expansion = expansion
        self.force_infection = infection
        self.rng = np.random.default_rng(seed)

        self.n = cfg["population"]["n_clones"]
        self.global_features = list(cfg.get("observation", {}).get("global_features", []))
        assert set(self.global_features) <= set(GLOBAL_FEATURES), self.global_features
        self.obs_dim = OBS_DIM + len(self.global_features)
        self.T = int(cfg["time"]["episode_days"] * 24 / cfg["time"]["dt_hours"])

        mig = cfg["migration"]
        self.p_egress = np.array(mig["egress"], dtype=float)
        self.p_hev = np.array(mig["hev_entry"], dtype=float)
        self.p_tissue_infl = np.array(mig["tissue_entry_inflamed"], dtype=float)
        self.p_tissue_rest = np.array(mig["tissue_entry_resting"], dtype=float)
        self.p_afferent = np.array(mig["afferent_exit"], dtype=float)

        ex = cfg["expansion"]
        self.growth_factor = ex["fold"] ** (1.0 / ex["window_steps"])
        ct = cfg["contraction"]
        self.contraction_factor = ct["memory_fraction"] ** (1.0 / ct["steps"])

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg, n = self.cfg, self.n

        self.loc = np.where(
            self.rng.random(n) < cfg["population"]["init_fraction_dLN"], DLN, NDLN
        )
        self.phen = np.full(n, NAIVE)
        self.size = np.ones(n)
        self.stim = np.zeros(n)
        self.dwell = np.zeros(n, dtype=int)
        self.t_primed = np.full(n, -1)
        self.contracting = np.zeros(n, dtype=int)

        inf = cfg["infection"]
        if self.force_infection is None:
            self.infected = bool(self.rng.random() < inf["p_infection"])
        else:
            self.infected = bool(self.force_infection)
        lo, hi = inf["onset_steps"]
        self.onset = int(self.rng.integers(lo, hi + 1))
        self.antigen = 0.0
        self.presentation = 0.0
        self.cleared_step = None
        delay = cfg["fty720"]["start_after_onset_steps"]
        self.fty_start = 0 if delay is None else self.onset + delay
        self.t = 0
        return self.observe()

    # ------------------------------------------------------------ observation
    def observe(self):
        n = self.n
        obs = np.zeros((n, self.obs_dim), dtype=np.float32)
        lt = loc_type(self.loc)
        obs[np.arange(n), lt] = 1.0
        obs[np.arange(n), 3 + self.phen] = 1.0

        inflamed = self.antigen > self.cfg["infection"]["inflammation_threshold"]
        local = np.zeros(n)
        local[self.loc == DLN] = self.presentation
        local[self.loc == BLOOD] = float(inflamed)
        local[self.loc == TISSUE] = self.antigen / (self.antigen + 1.0)
        obs[:, 7] = local

        obs[:, 8] = np.minimum(self.dwell / 8.0, 1.0)
        since = np.where(self.t_primed >= 0, self.t - self.t_primed, 0)
        obs[:, 9] = np.minimum(since / self.cfg["expansion"]["window_steps"], 2.0) / 2.0
        obs[:, 10] = np.tanh(self.stim / self.cfg["memory"]["s_half"])
        obs[:, 11] = np.log10(self.size) / 4.0
        systemic = {
            "inflammation": np.log10(1.0 + self.antigen) / 2.0,  # circulating inflammatory signal
            "presentation": self.presentation,                     # antigen presented in the draining LN
            "time": self.t / self.T,                               # episode clock (diagnostic only)
        }
        for j, name in enumerate(self.global_features):
            obs[:, OBS_DIM + j] = systemic[name]
        return obs

    # ------------------------------------------------------------ action masks
    def action_masks(self):
        """(n_clones, 3) boolean: anatomically possible moves for each clone's phenotype."""
        inflamed = self.antigen > self.cfg["infection"]["inflammation_threshold"]
        p_tissue = (self.p_tissue_infl if inflamed else self.p_tissue_rest)[self.phen]
        lt = loc_type(self.loc)
        m = np.zeros((self.n, N_ACTIONS), dtype=bool)
        ln, bl, ti = lt == A_LN, lt == A_BLOOD, lt == A_TISSUE
        m[ln, A_LN] = True
        m[ln, A_BLOOD] = self.p_egress[self.phen[ln]] > 0
        m[bl, A_LN] = self.p_hev[self.phen[bl]] > 0
        m[bl, A_TISSUE] = p_tissue[bl] > 0
        m[ti, A_TISSUE] = True
        m[ti, A_LN] = self.p_afferent[self.phen[ti]] > 0
        return m

    # -------------------------------------------------------------------- step
    def step(self, actions):
        cfg = self.cfg
        actions = np.asarray(actions, dtype=int).reshape(self.n)
        r = self.rng.random(self.n)
        ph = self.phen
        prev_loc = self.loc.copy()
        inflamed = self.antigen > cfg["infection"]["inflammation_threshold"]

        # 1. migration ---------------------------------------------------------
        p_egress = self.p_egress[ph].copy()
        if self.fty720 and self.t >= self.fty_start:
            p_egress *= 1.0 - cfg["fty720"]["efficacy"]
        p_tissue = (self.p_tissue_infl if inflamed else self.p_tissue_rest)[ph]

        in_ln = self.loc <= NDLN
        new_loc = self.loc.copy()

        go = in_ln & (actions == A_BLOOD) & (r < p_egress)
        new_loc[go] = BLOOD

        hev = (self.loc == BLOOD) & (actions == A_LN) & (r < self.p_hev[ph])
        to_dln = self.rng.random(self.n) < cfg["population"]["p_hev_to_dLN"]
        new_loc[hev & to_dln] = DLN
        new_loc[hev & ~to_dln] = NDLN

        ext = (self.loc == BLOOD) & (actions == A_TISSUE) & (r < p_tissue)
        new_loc[ext] = TISSUE

        aff = (self.loc == TISSUE) & (actions == A_LN) & (r < self.p_afferent[ph])
        new_loc[aff] = DLN

        self.loc = new_loc
        moved = self.loc != prev_loc
        self.dwell = np.where(moved, 0, self.dwell + 1)

        # 2. antigen dynamics and killing --------------------------------------
        inf = cfg["infection"]
        kill = np.zeros(self.n)
        if self.infected and self.t == self.onset and self.cleared_step is None:
            self.antigen = inf["initial_load"]
        if self.antigen > 0:
            a = self.antigen
            a += inf["growth_rate"] * a * (1.0 - a / inf["carrying_capacity"])
            killers = np.where((self.phen == EFFECTOR) & (self.loc == TISSUE), self.size, 0.0)
            total_kill = min(a, inf["kill_rate"] * killers.sum() * a)
            if total_kill > 0:
                kill = total_kill * killers / killers.sum()
            a -= total_kill
            if a < inf["inflammation_threshold"]:
                a = 0.0
                self.cleared_step = self.t
            self.antigen = a
        target = self.antigen / (self.antigen + 1.0)
        self.presentation += (target - self.presentation) / inf["presentation_tau_steps"]

        # 3. priming -----------------------------------------------------------
        pr = cfg["priming"]
        p_prime = pr["p_max"] * self.presentation / (self.presentation + pr["half_saturation"])
        primed = (self.phen == NAIVE) & (self.loc == DLN) & (self.rng.random(self.n) < p_prime)
        self.phen = np.where(primed, EFFECTOR, self.phen)
        self.t_primed = np.where(primed, self.t, self.t_primed)

        # 4. cumulative antigen stimulation ------------------------------------
        mem = cfg["memory"]
        responding = (self.phen == EFFECTOR)
        self.stim += np.where(responding & (self.loc == DLN), mem["stim_ln"] * self.presentation, 0.0)
        self.stim += np.where(responding & (self.loc == TISSUE), mem["stim_tissue"] * target, 0.0)

        # 5. expansion and contraction -----------------------------------------
        since = self.t - self.t_primed
        eff = self.phen == EFFECTOR
        if self.expansion:
            growing = eff & (since < cfg["expansion"]["window_steps"])
            self.size = np.where(growing, self.size * self.growth_factor, self.size)
            post = eff & (since >= cfg["expansion"]["window_steps"]) & (self.antigen <= inf["inflammation_threshold"])
        else:
            post = eff & (self.antigen <= inf["inflammation_threshold"]) & (since > 0)
        self.size = np.where(post, np.maximum(self.size * self.contraction_factor, 1.0), self.size)
        self.contracting = np.where(post, self.contracting + 1, self.contracting)

        done_contracting = post & (self.contracting >= cfg["contraction"]["steps"])
        if done_contracting.any():
            p_cm = 1.0 / (1.0 + np.exp((self.stim - mem["s_half"]) / mem["s_scale"]))
            to_cm = self.rng.random(self.n) < p_cm
            self.phen = np.where(done_contracting & to_cm, CM, self.phen)
            self.phen = np.where(done_contracting & ~to_cm, EM, self.phen)

        # 6. reward: shared pathogen burden + credit for the clone's own killing ---
        rw, K = cfg["reward"], inf["carrying_capacity"]
        reward = -rw["burden_cost"] * self.antigen / K + rw["kill_credit"] * kill / K

        self.t += 1
        done = self.t >= self.T
        info = {
            "antigen": self.antigen,
            "moved": moved,
            "prev_loc": prev_loc,
            "primed": primed,
            "kill": kill,
        }
        return self.observe(), reward.astype(np.float32), done, info
