"""Comparison policies. Each maps (obs, sim) -> actions for all clones and
respects the same action masks as the learned policy."""

import numpy as np

from .env import A_LN, A_BLOOD, A_TISSUE, NAIVE, EFFECTOR, CM, EM, loc_type


def random_policy(obs, sim):
    """Uniform choice among anatomically possible moves."""
    masks = sim.action_masks()
    u = sim.rng.random(masks.shape) * masks
    return u.argmax(axis=1)


def textbook_policy(obs, sim, naive_dwell=3):
    """Hand-written rules encoding the textbook trafficking scheme.

    Naive / CM: recirculate LN -> blood -> LN, leaving an LN after naive_dwell steps.
    Effector / EM: leave LN, enter tissue from blood, stay in tissue.
    """
    lt = loc_type(sim.loc)
    act = np.empty(sim.n, dtype=int)
    recirc = (sim.phen == NAIVE) | (sim.phen == CM)
    in_ln = recirc & (lt == A_LN)
    act[in_ln] = np.where(sim.dwell[in_ln] >= naive_dwell, A_BLOOD, A_LN)
    act[recirc & (lt != A_LN)] = A_LN
    homing = (sim.phen == EFFECTOR) | (sim.phen == EM)
    act[homing & (lt == A_LN)] = A_BLOOD
    act[homing & (lt != A_LN)] = A_TISSUE
    masks = sim.action_masks()
    bad = ~masks[np.arange(sim.n), act]
    act[bad] = masks[bad].argmax(axis=1)
    return act


def ppo_policy(model, deterministic=False):
    def act(obs, sim):
        a, _ = model.predict(obs, deterministic=deterministic, action_masks=sim.action_masks())
        return a
    return act
