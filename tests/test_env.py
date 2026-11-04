"""Checks that the simulator enforces the assumptions stated in the Methods."""

from pathlib import Path

import numpy as np
import pytest

from lymphrl.env import (
    A_BLOOD, A_LN, A_TISSUE, BLOOD, CM, DLN, EFFECTOR, EM, NAIVE, NDLN, TISSUE,
    LymphSim, load_config,
)
from lymphrl.policies import random_policy

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@pytest.fixture
def cfg():
    return load_config(CONFIG)


def run(sim, policy, seed):
    obs = sim.reset(seed=seed)
    done = False
    while not done:
        prev = sim.loc.copy()
        obs, _, done, info = sim.step(policy(obs, sim))
        yield prev, sim


def test_only_anatomical_routes(cfg):
    allowed = {(DLN, BLOOD), (NDLN, BLOOD), (BLOOD, DLN), (BLOOD, NDLN), (BLOOD, TISSUE), (TISSUE, DLN)}
    sim = LymphSim(cfg, infection=True)
    for seed in range(20):
        for prev, s in run(sim, random_policy, seed):
            moved = prev != s.loc
            for a, b in zip(prev[moved], s.loc[moved]):
                assert (a, b) in allowed, (a, b)


def test_naive_cells_never_enter_tissue(cfg):
    sim = LymphSim(cfg, infection=True)
    for seed in range(20):
        for _, s in run(sim, random_policy, seed):
            assert not ((s.phen == NAIVE) & (s.loc == TISSUE)).any()


def test_blood_offers_no_stay_action(cfg):
    sim = LymphSim(cfg, infection=True)
    sim.reset(seed=0)
    sim.loc[:] = BLOOD
    for phen in (NAIVE, EFFECTOR, CM, EM):
        sim.phen[:] = phen
        m = sim.action_masks()
        assert not m[:, A_BLOOD].any()
        assert m.any(axis=1).all(), "every clone needs at least one valid action"


def test_ln_to_tissue_is_masked(cfg):
    sim = LymphSim(cfg, infection=True)
    sim.reset(seed=0)
    for phen in (NAIVE, EFFECTOR, CM, EM):
        sim.phen[:] = phen
        sim.loc[:] = DLN
        assert not sim.action_masks()[:, A_TISSUE].any()


def test_fty720_reduces_egress_by_efficacy(cfg):
    leave = {}
    for fty in (False, True):
        sim = LymphSim(cfg, fty720=fty, infection=False)
        sim.reset(seed=0)
        n_left = 0
        for _ in range(2000):
            sim.loc[:] = NDLN
            sim.t = 0
            sim.step(np.full(sim.n, A_BLOOD))
            n_left += (sim.loc == BLOOD).sum()
        leave[fty] = n_left / (2000 * sim.n)
    expected = 1 - cfg["fty720"]["efficacy"]
    assert leave[True] / leave[False] == pytest.approx(expected, abs=0.02)


def test_expansion_reaches_configured_fold(cfg):
    sim = LymphSim(cfg, infection=False)
    sim.reset(seed=0)
    sim.phen[:] = EFFECTOR
    sim.t_primed[:] = 0
    sim.antigen = 50.0  # keep inflamed so no contraction starts
    for _ in range(cfg["expansion"]["window_steps"]):
        sim.step(np.full(sim.n, A_LN))
        sim.antigen = 50.0
    assert sim.size[0] == pytest.approx(cfg["expansion"]["fold"], rel=1e-6)


def test_memory_fate_ignores_location(cfg):
    """CM/EM choice depends only on cumulative stimulation, not on compartment."""
    frac_cm = {}
    for loc in (DLN, TISSUE):
        sim = LymphSim(cfg, infection=False, seed=1)
        cm = total = 0
        for rep in range(200):
            sim.reset(seed=rep)
            sim.loc[:] = loc
            sim.phen[:] = EFFECTOR
            sim.t_primed[:] = -cfg["expansion"]["window_steps"]
            sim.stim[:] = cfg["memory"]["s_half"]
            sim.contracting[:] = cfg["contraction"]["steps"] - 1
            sim.step(np.full(sim.n, A_LN if loc == DLN else A_TISSUE))
            cm += (sim.phen == CM).sum()
            total += ((sim.phen == CM) | (sim.phen == EM)).sum()
        frac_cm[loc] = cm / total
    assert frac_cm[DLN] == pytest.approx(0.5, abs=0.05)
    assert frac_cm[TISSUE] == pytest.approx(0.5, abs=0.05)


def test_episode_length_matches_time_scale(cfg):
    sim = LymphSim(cfg)
    assert sim.T == cfg["time"]["episode_days"] * 24 // cfg["time"]["dt_hours"]
