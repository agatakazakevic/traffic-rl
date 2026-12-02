"""Frame stacking: give a memoryless agent the last k observations instead of one.

A cheap, fixed-length alternative to an LSTM. With k=6 and 5 s decisions the agent
sees the last 30 s of readings. The stacked vector is the k observations side by
side, oldest first; at the start of an episode the first observation is repeated.

Kept in its own file so that adding it does not change the fingerprint of results
for agents that do not use it (scripts/evaluate.py).
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        self.k = k
        box = env.observation_space
        self.observation_space = spaces.Box(low=np.tile(box.low, k), high=np.tile(box.high, k), dtype=box.dtype)
        self._frames: deque = deque(maxlen=k)

    def _stacked(self) -> np.ndarray:
        return np.concatenate(list(self._frames)).astype(self.observation_space.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frames.clear()
        self._frames.extend([obs] * self.k)
        return self._stacked(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(obs)
        return self._stacked(), reward, terminated, truncated, info
