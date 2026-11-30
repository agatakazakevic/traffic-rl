"""Episode metrics computed from AdaptiveTrafficEnv's `info["history"]`.

Recovery time (proposed definition -- agree on it as a team before the main
experiments):
  baseline  = mean queue (stopped vehicles) in the `baseline_window` seconds
              before the disruption starts
  recovered = first time after the disruption *starts* at which the queue,
              smoothed over `smooth` seconds, is back within
              (1 + tol) * baseline + slack and stays there for `hold` seconds
  recovery_time = recovered - disrupt_time   (None if it never recovers)
For surges and lane closures the demand/capacity returns to normal at
`disrupt_end`, so their recovery includes clearing the extra queue.

Reaction time (proposed definition, same caveat): how long after the disruption
starts the controller *visibly changes what it does with the lights*. Two habits
are tracked over a trailing `window`:
  split     = share of green time given to each of the 4 green phases
  switching = how often it changes green phase (switches per decision step)
Each is compared with the `baseline_window` seconds before the disruption:
  split change     = total variation distance (0 = same split, 1 = disjoint)
  switching change = relative change in the switching rate (0.3 = 30% more/less)
The controller has reacted at the first time after the start at which either
change exceeds its threshold and stays above it for `hold` seconds. Each
threshold is the larger of a minimum (`min_split`, `min_switch`) and `margin` x
the biggest change already seen *before* the disruption, so an agent that always
fluctuates must move clearly beyond its usual noise.
  reaction_time = reacted - disrupt_time  (None if no reaction before the
              disruption ends; fixed-time control never reacts)
Read it with care: the trailing window must fill with the new behaviour first, so
there is a detection lag, typically a few minutes. It is NOT a constant offset: it
depends on how big the change is and how noisy the controller was before. On
synthetic random controllers (default settings): 5-11% false alarms when nothing
changed, 77-91% of clear changes caught (median 250-285 s for an instant change),
but only about 26-38% of mild ones. These settings were chosen on overlapping
random seeds, so expect somewhat worse on real agents.
Fast is not always good: under a sensor failure the ideal is to keep serving the
blind approach, so there a quick reaction means the controller was misled.
"""
from __future__ import annotations

from typing import Optional
import numpy as np


def _series(history: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    t = np.array([h["t"] for h in history], dtype=float)
    v = np.array([h[key] for h in history], dtype=float)
    return t, v


def recovery_time(
    history: list[dict],
    disrupt_time: float,
    key: str = "stopped",
    baseline_window: float = 600,
    smooth: float = 120,
    tol: float = 0.2,
    slack: float = 2.0,
    hold: float = 300,
) -> Optional[float]:
    t, v = _series(history, key)
    if len(t) < 2:
        return None
    dt = float(np.median(np.diff(t)))
    pre = v[(t >= disrupt_time - baseline_window) & (t < disrupt_time)]
    if len(pre) == 0:
        return None
    threshold = (1 + tol) * pre.mean() + slack

    k = max(1, int(round(smooth / dt)))
    smoothed = np.convolve(v, np.ones(k) / k, mode="same")
    hold_steps = max(1, int(round(hold / dt)))

    after = np.where(t >= disrupt_time)[0]
    ok = smoothed <= threshold
    for i in after:
        j = min(len(ok), i + hold_steps)
        if j - i == hold_steps and ok[i:j].all():
            return float(t[i] - disrupt_time)
    return None


def _habits(phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step: green phase 0-3 (-1 during yellow/unknown) and whether it just switched.

    `phase` indexes traffic_env.PHASE_STATES: even = green, odd = yellow. RL agents
    are sampled every 5 s and their 3 s yellow falls between samples, so switches
    are counted from changes of the green phase, not from yellow samples.
    """
    green = np.where((phase >= 0) & (phase % 2 == 0), phase // 2, -1)
    switched = np.zeros(len(phase), dtype=bool)
    last = -1
    for i, g in enumerate(green):
        if g >= 0:
            switched[i] = last >= 0 and g != last
            last = g
    return green, switched


def _split(green: np.ndarray) -> np.ndarray:
    g = green[green >= 0]
    return np.bincount(g, minlength=4)[:4] / max(1, len(g))


def reaction_time(
    history: list[dict],
    disrupt_time: float,
    disrupt_end: Optional[float] = None,
    baseline_window: float = 1200,
    window: float = 300,
    min_split: float = 0.15,
    min_switch: float = 0.3,
    margin: float = 1.5,
    hold: float = 120,
) -> Optional[float]:
    t, phase = _series(history, "phase")
    if len(t) < 2:
        return None
    green, switched = _habits(phase.astype(int))
    dt = float(np.median(np.diff(t)))
    k = max(1, int(round(window / dt)))
    hold_steps = max(1, int(round(hold / dt)))
    end = disrupt_end if disrupt_end is not None else t[-1] + dt

    pre = (t >= disrupt_time - baseline_window) & (t < disrupt_time)
    if pre.sum() < k:
        return None
    base_split = _split(green[pre])
    base_rate = max(switched[pre].mean(), 1e-6)

    def change(i: int) -> tuple[float, float]:  # trailing window ending at step i
        w = slice(max(0, i - k + 1), i + 1)
        split = 0.5 * float(np.abs(_split(green[w]) - base_split).sum())
        rate = abs(float(switched[w].mean()) - base_rate) / base_rate
        return split, rate

    pre_idx = np.where(pre)[0]
    noise = [change(i) for i in pre_idx if i - k + 1 >= pre_idx[0]]
    thr_split = max([min_split] + [margin * n[0] for n in noise])
    thr_rate = max([min_switch] + [margin * n[1] for n in noise])

    after = np.where((t >= disrupt_time) & (t < end))[0]
    above = {}
    for i in after:
        split, rate = change(i)
        above[i] = split > thr_split or rate > thr_rate
    for i in after:
        if all(above.get(j, False) for j in range(i, i + hold_steps)):
            return float(t[i] - disrupt_time)
    return None


def summarize(history: list[dict], scenario: dict) -> dict:
    """Headline numbers for one episode."""
    t, stopped = _series(history, "stopped")
    _, wait = _series(history, "mean_waiting_time")
    _, pending = _series(history, "pending")
    td = scenario["disrupt_time"]
    out = {
        "disruption": scenario["disruption"],
        "vc": round(scenario["vc"], 3),
        "mean_queue": float(stopped.mean()),
        # misleading under congestion: SUMO resets a car's waiting time whenever it moves
        "mean_wait_s": float(wait.mean()),
        "mean_pending": float(pending.mean()),                # cars waiting to enter the network
        "mean_backlog": float((stopped + pending).mean()),    # stopped + waiting to enter
        "max_pending": int(pending.max()),
        "throughput": int(history[-1]["arrived"]),
        "teleports": int(history[-1]["teleports"]),
        "forced_switches": int(history[-1]["forced"]),
        "queue_before": float(stopped[(t >= td - 600) & (t < td)].mean()) if (t < td).any() else float("nan"),
        "queue_after": float(stopped[t >= td].mean()) if (t >= td).any() else float("nan"),
    }
    disrupted = scenario["disruption"] != "none"
    end = None
    if scenario["disruption"] in ("surge", "lane_closure", "sensor_failure"):
        end = min(scenario["horizon"], td + scenario["disrupt_duration"])
    out["recovery_s"] = recovery_time(history, td) if disrupted else None
    out["reaction_s"] = reaction_time(history, td, end) if disrupted else None
    return out
