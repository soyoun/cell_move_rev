"""Stable-Baselines3 adapter: each clone of one LymphSim is one VecEnv slot.

This gives parameter sharing with decentralised execution: a single PPO policy
acts on each clone's own observation and receives that clone's reward.
Per-clone action masks are exposed through env_method("action_masks").
"""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from .env import LymphSim, N_ACTIONS


class CloneVecEnv(VecEnv):
    def __init__(self, cfg, seed=0, **sim_kwargs):
        self.sim = LymphSim(cfg, seed=seed, **sim_kwargs)
        obs_space = spaces.Box(low=-1.0, high=2.0, shape=(self.sim.obs_dim,), dtype=np.float32)
        super().__init__(self.sim.n, obs_space, spaces.Discrete(N_ACTIONS))
        self._actions = None
        self._ep_seed = seed

    def reset(self):
        return self.sim.reset(seed=self._ep_seed)

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, rewards, done, _ = self.sim.step(self._actions)
        dones = np.full(self.num_envs, done)
        infos = [{} for _ in range(self.num_envs)]
        if done:
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = obs[i]
            obs = self.sim.reset()
        return obs, rewards, dones, infos

    def action_masks(self):
        return self.sim.action_masks()

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":  # one row per clone, used by MaskablePPO
            masks = self.sim.action_masks()
            return [masks[i] for i in self._get_indices(indices)]
        return [getattr(self, method_name)(*args, **kwargs)] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))
