"""Sensor-based actuated controller: the conventional baseline for the sensing sweep.

How real "actuated" signals work, simplified to our 5 s decision steps:
  * a green lasts at least `min_green` seconds;
  * it is extended while the detectors of the lanes it serves still report traffic;
  * it ends when they stop reporting traffic ("gap-out") or when max_green (60 s)
    is reached ("max-out");
  * the next green goes to the next phase in the usual order (NS through, NS left,
    EW through, EW left) whose detectors report a car; phases without cars are
    skipped; if no other phase has a car, the current green stays.

Two versions of "still reporting traffic" (`extend_on`):
  * "presence": any car in the detector zone (occupancy > 0). Classic presence
    detection; works with short detectors, but a long zone is almost never empty,
    so the green always runs to max-out.
  * "queue": any *stopped* car in the detector zone. Ends the green once the visible
    queue has started moving; good with long detectors, but with short ones the
    zone clears within seconds while the real queue is still long, so it switches
    far too often unless `min_green` is longer.

Which version and which min_green work best depends on the detector range, so
scripts/tune_actuated.py picks them per range on the VALIDATION episodes (never the
test episodes) and saves the choice in runs/sweep/actuated_tuning.json. The
baseline therefore gets its best version for each range, which makes the
comparison with the RL agents conservative.

It reads the SAME observation as the RL agents, so it sees exactly what they see:
the same detector range and the same dead detectors in the sensor-failure test.
It uses no learning and no memory; how long the current green has lasted comes
from the signal's own clock, as in a real signal cabinet.
"""
from __future__ import annotations

import json
import os

import numpy as np

EXTEND_OPTIONS = ("presence", "queue")
MIN_GREEN_OPTIONS = (5, 10, 15)


class ActuatedController:
    """Drop-in replacement for a trained model in scripts/evaluate.py: has .predict()."""

    def __init__(self, env, extend_on: str = "presence", min_green: int | None = None):
        if extend_on not in EXTEND_OPTIONS:
            raise ValueError(f"extend_on must be one of {EXTEND_OPTIONS}")
        base = env.unwrapped
        self.base = base
        ts = base.traffic_signals[base.ts_ids[0]]
        self.extend_on = extend_on
        self.n_phases = ts.num_green_phases
        self.n_lanes = len(ts.lanes)
        self.occ_offset = self.n_phases + 1  # observation: [phase one-hot, min-green flag, occupancy..., halting...]
        self.min_green = max(ts.min_green, min_green or 0)  # never below the environment's own minimum
        self.max_green, self.delta = ts.max_green, ts.delta_time
        self.phase_lanes = None  # read from SUMO on the first decision: the simulation only exists after reset()

    @staticmethod
    def _phase_lanes(ts) -> list[np.ndarray]:
        """For each green phase, the indices (in observation order) of the incoming lanes it gives green to."""
        links = ts.sumo.trafficlight.getControlledLinks(ts.id)  # one entry per signal index
        lane_index = {lane: i for i, lane in enumerate(ts.lanes)}
        out = []
        for phase in ts.green_phases:
            served = set()
            for sig, char in enumerate(phase.state):
                if char in "Gg" and sig < len(links) and links[sig]:
                    served.add(lane_index[links[sig][0][0]])
            out.append(np.array(sorted(served), dtype=int))
        return out

    def _detectors(self, obs) -> tuple[list[bool], list[bool]]:
        """(keep-green signal, has-a-waiting-car signal) per phase, from the observation."""
        if self.phase_lanes is None:
            self.phase_lanes = self._phase_lanes(self.base.traffic_signals[self.base.ts_ids[0]])
        obs = np.asarray(obs)
        occ = obs[self.occ_offset:self.occ_offset + self.n_lanes]
        halt = obs[self.occ_offset + self.n_lanes:self.occ_offset + 2 * self.n_lanes]
        ext_src = occ if self.extend_on == "presence" else halt
        extend = [bool((ext_src[lanes] > 0).any()) for lanes in self.phase_lanes]
        call = [bool(((occ[lanes] > 0) | (halt[lanes] > 0)).any()) for lanes in self.phase_lanes]
        return extend, call

    def act(self, obs) -> int:
        ts = self.base.traffic_signals[self.base.ts_ids[0]]
        current = ts.green_phase
        green_time = ts.time_since_last_phase_change - ts.yellow_time  # same clock as the max-green rule
        if green_time < self.min_green:
            return current
        extend, call = self._detectors(obs)
        if extend[current] and green_time + self.delta <= self.max_green:
            return current  # cars still being served
        for k in range(1, self.n_phases):  # gap-out or max-out: next phase in order with a waiting car
            nxt = (current + k) % self.n_phases
            if call[nxt]:
                return nxt
        if green_time + self.delta > self.max_green:
            return (current + 1) % self.n_phases  # max-out with nobody else waiting: must still switch
        return current  # nobody waiting elsewhere: rest in green

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        """Same signature as a Stable-Baselines3 model, so run_suite() can use it unchanged."""
        return self.act(obs), None


def tuning_path(sweep_dir: str) -> str:
    return os.path.join(sweep_dir, "actuated_tuning.json")


def load_tuned(sweep_dir: str, sensing: str) -> dict:
    """The settings tune_actuated.py chose for this detector range."""
    path = tuning_path(sweep_dir)
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run  python scripts/tune_actuated.py  first")
    with open(path) as f:
        chosen = json.load(f)["chosen"]
    if sensing not in chosen:
        raise SystemExit(f"no tuned actuated settings for sensing {sensing!r}; rerun scripts/tune_actuated.py")
    return chosen[sensing]
