"""Flickering sensors: detectors drop out for short periods, in training AND in testing.

Why: memory can only help when (1) the present reading is ambiguous, (2) the recent
past resolves it, (3) the right action differs, and (4) the agent has met the
situation in training. The held-out sensor failure breaks (4) and lasts 15 min, far
longer than a 30 s memory. Short, frequent dropouts meet all four conditions:
a dead detector reads "empty" (looks like a really empty lane), a few seconds ago
the queue was visible, and an agent that believes the lane is empty stops serving it.

Every episode, dropouts start at random times (on average one every MEAN_GAP_S s);
each one blanks all detectors of one random approach for 10-30 s (occupancy and
queue read 0, like the sensor failure). The schedule follows the scenario's seed,
so every controller meets the same dropouts in the same test episode.

Kept in its own file so that adding it does not change the fingerprint of results
for agents that do not use it (scripts/evaluate.py).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .scenarios import APPROACHES

MEAN_GAP_S = 60          # average time between the starts of two dropouts
DURATION_S = (10, 30)    # each dropout lasts a random time in this range


def dropout_schedule(seed: int, horizon: int) -> list[tuple[int, int, str]]:
    """[(start, end, approach)] for one episode, fixed by the scenario seed."""
    rng = np.random.default_rng([seed, 4242])  # independent of SUMO's use of the seed
    out, t = [], 0.0
    while True:
        t += rng.exponential(MEAN_GAP_S)
        if t >= horizon:
            return out
        d = int(rng.integers(DURATION_S[0], DURATION_S[1] + 1))
        out.append((int(t), int(t) + d, str(rng.choice(APPROACHES))))


class SensorDropouts(gym.Wrapper):
    """Blanks the detectors of the approaches that are dropped out. Wrap the environment directly.

    `enabled` can be set to False to play the same agent without dropouts.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.enabled = True
        self.schedule: list[tuple[int, int, str]] = []
        self._idx: dict[str, np.ndarray] = {}
        self.dark_steps = 0  # decisions taken with at least one approach dark (for checking)

    def _indices(self, approach: str) -> np.ndarray:
        if approach not in self._idx:
            base = self.env.unwrapped
            ts = base.traffic_signals[base.ts_ids[0]]
            offset, n = ts.num_green_phases + 1, len(ts.lanes)  # after the phase one-hot and the min-green flag
            lanes = [i for i, lane in enumerate(ts.lanes) if lane.startswith(f"{approach}_t_")]
            self._idx[approach] = np.array([offset + i for i in lanes] + [offset + n + i for i in lanes])
        return self._idx[approach]

    def _blank(self, obs, t: float):
        if not self.enabled:
            return obs
        dark = [a for (b, e, a) in self.schedule if b <= t < e]
        if not dark:
            return obs
        self.dark_steps += 1
        obs = np.array(obs, copy=True)
        for a in dark:
            obs[self._indices(a)] = 0.0  # a dead detector reports an empty lane
        return obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        sc = self.env.scenario
        self.schedule = dropout_schedule(sc.seed, sc.horizon)
        self.dark_steps = 0
        return self._blank(obs, 0.0), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._blank(obs, self.env.sumo.simulation.getTime()), reward, terminated, truncated, info
