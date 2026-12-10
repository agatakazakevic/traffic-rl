"""Limit how often the agent can switch the light (tested as the "ppo_stack_mg15" agent).

Why: under heavy traffic the RL agents switch the light far too often. Every switch
costs 3 s of yellow in which nobody moves, and in the surge up to ~30% of the time
was spent in yellow. MinGreen forces every green to last at least `seconds` (15 s
for ppo_stack_mg15 instead of the environment's 5 s): a request to switch earlier
is replaced by "keep the current green". The agent still decides every 5 s.

Kept in its own file so that adding it does not change the fingerprint of results
for agents that do not use it (scripts/evaluate.py).
"""
from __future__ import annotations

import gymnasium as gym


class MinGreen(gym.Wrapper):
    def __init__(self, env: gym.Env, seconds: int):
        super().__init__(env)
        self.seconds = seconds
        self.overridden = 0  # how many switch requests were blocked in the current episode

    def reset(self, **kwargs):
        self.overridden = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        base = self.env.unwrapped
        ts = base.traffic_signals[base.ts_ids[0]]
        green_time = ts.time_since_last_phase_change - ts.yellow_time  # same clock as the max-green rule
        if int(action) != ts.green_phase and green_time < self.seconds:
            action = ts.green_phase  # too early to switch: keep the current green
            self.overridden += 1
        return self.env.step(action)
