"""Two fixes for the RL agents, tested as the "ppo_stack_fix" agent in the sweep.

Why: with short sensors (25-50 m) the trained agents lost to a simple actuated
light that uses the same detectors (scripts/actuated.py). Two likely causes:

1. The training reward does not match what we evaluate. sumo-rl's
   "diff-waiting-time" ignores cars that cannot even enter the road (in the
   surge at 25-50 m that is over half of plain PPO's backlog), and a car's waiting
   time resets whenever it moves a little. BacklogReward replaces it with the
   evaluation metric itself:
       reward = -(stopped cars + cars waiting to enter) / BACKLOG_SCALE
   given every decision step (5 s), so maximising the return = minimising the
   average backlog over the episode.

2. The actuated light knows how long the current green has lasted; the agents only
   see a "minimum green has passed" flag. GreenClock appends that time, divided by
   max_green (so 0..1), as one extra observation number.

Kept in its own file so that adding it does not change the fingerprint of results
for agents that do not use it (scripts/evaluate.py).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

BACKLOG_SCALE = 100.0  # backlog is ~20-300 cars; keeps rewards around -0.2..-3 per step


class GreenClock(gym.Wrapper):
    """Append (time the current green has lasted) / max_green to the observation."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        box = env.observation_space
        self.observation_space = spaces.Box(low=np.append(box.low, 0.0).astype(box.dtype),
                                            high=np.append(box.high, 1.0).astype(box.dtype), dtype=box.dtype)

    def _clock(self) -> float:
        base = self.env.unwrapped
        ts = base.traffic_signals[base.ts_ids[0]]
        green_time = ts.time_since_last_phase_change - ts.yellow_time  # same clock as the max-green rule
        return float(np.clip(green_time / ts.max_green, 0.0, 1.0))

    def _with_clock(self, obs) -> np.ndarray:
        return np.append(obs, self._clock()).astype(self.observation_space.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._with_clock(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._with_clock(obs), reward, terminated, truncated, info


class BacklogReward(gym.Wrapper):
    """Replace the reward by minus the backlog (stopped cars + cars waiting to enter)."""

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        stopped = info.get("system_total_stopped", 0)
        pending = len(self.env.unwrapped.sumo.simulation.getPendingVehicles())
        reward = -(stopped + pending) / BACKLOG_SCALE
        info = dict(info)
        info["backlog"] = stopped + pending
        return obs, reward, terminated, truncated, info
