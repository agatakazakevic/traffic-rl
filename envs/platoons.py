"""Platoon arrivals: cars come in waves, as they do downstream of another traffic light.

Why: with random (Poisson) arrivals the past says almost nothing about the next car,
so memory has little to work with once over-switching is fixed (min green 15 s).
Here traffic on each axis arrives in waves with a fixed rhythm:

    every PERIOD s (90), cars arrive during a window of ON_S s (40) and none in between;
    North-South waves and East-West waves alternate (EW starts half a period after NS);
    the timing of the first wave (offset) is random in every episode.

The average demand is the same as in the Poisson scenario (the rate inside a window is
PERIOD / ON_S times higher). A 25 m detector sees a wave only ~2 s before it reaches
the stop line, so a controller can only anticipate the next wave by remembering when
the previous one came, i.e. with memory of at least one period (90 s).

Kept in its own file so that adding it does not change the fingerprint of results
for agents that do not use it (scripts/evaluate.py).

Usage:
    import envs.platoons  # makes the environment write platoon route files for PlatoonScenario
    env.reset(options={"scenario": PlatoonScenario(vc=0.7, offset_ns=30)})
    PlatoonArrivals(env)  # training: every sampled scenario gets platoon arrivals
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from . import traffic_env as te
from .scenarios import APPROACHES, MOVES, TURN_SPLIT, Scenario, demand_segments, sample_scenario

PERIOD = 90  # s between the starts of two waves on the same axis
ON_S = 40    # s that a wave lasts


@dataclass
class PlatoonScenario(Scenario):
    period: int = PERIOD
    on_s: int = ON_S
    offset_ns: int = 0  # second (0..period-1) at which the first North-South wave starts

    def offset(self, approach: str) -> int:
        """North-South waves start at offset_ns, East-West waves half a period later."""
        return self.offset_ns if approach in ("n", "s") else (self.offset_ns + self.period // 2) % self.period

    def windows(self, approach: str, begin: int, end: int) -> list[tuple[int, int]]:
        """The [start, stop) seconds in [begin, end) during which cars arrive on this approach."""
        out, start = [], self.offset(approach) - self.period
        while start < end:
            b, e = max(start, begin), min(start + self.on_s, end)
            if e > b:
                out.append((b, e))
            start += self.period
        return out


def write_platoon_route_file(sc: PlatoonScenario, path: str) -> str:
    """Like scenarios.write_route_file, but cars only depart inside the waves."""
    lines = ["<routes>",
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" maxSpeed="13.9"/>']
    for a, dests in MOVES.items():
        for name, dest in zip(("r", "s", "l"), dests):
            lines.append(f'  <route id="{a}_{name}" edges="{a}_t {dest}"/>')
    flows = []
    for k, (b, e, vph) in enumerate(demand_segments(sc)):
        for a in APPROACHES:
            for w, (wb, we) in enumerate(sc.windows(a, b, e)):
                for name, frac in zip(("r", "s", "l"), TURN_SPLIT):
                    p = vph[a] * frac / 3600.0 * sc.period / sc.on_s  # same average demand
                    if p <= 0:
                        continue
                    n = math.ceil(p)  # SUMO allows at most 1 car per second per flow: split if needed
                    for j in range(n):
                        flows.append((wb, f'  <flow id="f{k}_{a}_{name}_{w}_{j}" type="car" route="{a}_{name}" '
                                          f'begin="{wb}" end="{we}" probability="{p / n:.5f}" '
                                          f'departLane="best" departSpeed="max"/>'))
    flows.sort(key=lambda f: f[0])  # SUMO wants departures in time order
    lines += [f for _, f in flows]
    lines.append("</routes>")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


# The environment writes its route file with traffic_env.write_route_file. Make it write
# platoon arrivals for a PlatoonScenario; every other scenario is written as before.
if not getattr(te.write_route_file, "_platoon_aware", False):
    _poisson_writer = te.write_route_file

    def _write_route_file(sc, path):
        if isinstance(sc, PlatoonScenario):
            return write_platoon_route_file(sc, path)
        return _poisson_writer(sc, path)

    _write_route_file._platoon_aware = True
    te.write_route_file = _write_route_file


def to_platoon(sc: Scenario, offset_ns: int, **kw) -> PlatoonScenario:
    return PlatoonScenario(**sc.to_dict(), offset_ns=offset_ns, **kw)


class PlatoonArrivals(gym.Wrapper):
    """Training: every randomly drawn scenario gets platoon arrivals with a random offset.

    Must wrap the AdaptiveTrafficEnv directly. A scenario passed in reset(options=...)
    is used as it is.
    """

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        base = self.env
        if "scenario" not in options and base.fixed_scenario is None:
            if seed is not None:
                base.rng = np.random.default_rng(seed)
                seed = None
            sc = sample_scenario(base.rng, split=base.split, horizon=base.horizon, vc_range=base.vc_range)
            options["scenario"] = to_platoon(sc, offset_ns=int(base.rng.integers(0, PERIOD)))
        return self.env.reset(seed=seed, options=options)


def platoon_suite(seeds=(100, 101, 102, 103, 104), horizon: int = 3600) -> dict[str, list[PlatoonScenario]]:
    """Test scenarios with platoon arrivals: same traffic as scenarios.eval_suite, waves instead
    of random arrivals. The offset of the waves differs per seed (but is the same for every
    controller), so no controller can rely on a fixed timing."""
    from .scenarios import eval_suite

    suite = eval_suite(seeds=seeds, horizon=horizon)
    cases = {"platoon": "none_ns50", "platoon_surge": "surge",
             "platoon_ns65": "none_ns65", "platoon_sensor_failure": "sensor_failure"}
    return {name: [to_platoon(sc, offset_ns=(sc.seed * 37) % PERIOD) for sc in suite[src]]
            for name, src in cases.items()}
