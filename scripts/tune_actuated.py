"""Pick the best actuated-baseline settings for each detector range.

Tries every combination of `extend_on` (presence / queue) and `min_green`
(5 / 10 / 15 s) from scripts/actuated.py on the VALIDATION episodes
(envs.scenarios.validation_suite(): surge, flip and undisrupted traffic, seeds
200-202, never used for the final test), and keeps the one with the lowest mean
backlog for each range. Run once before scripts/evaluate.py:

    export LIBSUMO_AS_TRACI=1
    python scripts/tune_actuated.py --jobs 5      # ~5-15 min

Writes runs/sweep/actuated_tuning.json (all scores + the chosen settings).
Giving the baseline its best version per range keeps the comparison with the
RL agents conservative: if the agents still win, the win is not an artefact of a
badly set baseline.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sweep_config as cfg  # noqa: E402
from actuated import EXTEND_OPTIONS, MIN_GREEN_OPTIONS, tuning_path  # noqa: E402


def score_range(sensing: str, val_seeds: list[int]) -> tuple[str, list[dict]]:
    """Mean validation backlog of every setting, for one detector range (one process)."""
    from actuated import ActuatedController
    from envs.metrics import summarize
    from envs.scenarios import validation_suite

    env = cfg.make_agent_env("actuated", horizon=cfg.HORIZON, sensing_range=cfg.sensing_range(sensing))
    env.reset()
    suite = validation_suite(seeds=tuple(val_seeds), horizon=cfg.HORIZON)
    out = []
    for extend_on, min_green in itertools.product(EXTEND_OPTIONS, MIN_GREEN_OPTIONS):
        ctrl = ActuatedController(env, extend_on=extend_on, min_green=min_green)
        per_case = {}
        for case, scenarios in suite.items():
            vals = []
            for sc in scenarios:
                obs, info = env.reset(options={"scenario": sc})
                done = False
                while not done:
                    obs, _, term, trunc, info = env.step(ctrl.act(obs))
                    done = term or trunc
                vals.append(summarize(info["history"], info["scenario"])["mean_backlog"])
            per_case[case] = float(np.mean(vals))
        out.append({"extend_on": extend_on, "min_green": min_green,
                    "mean_backlog": float(np.mean(list(per_case.values()))), "per_case": per_case})
    env.close()
    return sensing, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensing", nargs="+", default=cfg.SENSING)
    ap.add_argument("--val-seeds", type=int, nargs="+", default=[200, 201, 202])
    ap.add_argument("--jobs", type=int, default=1, help="detector ranges to tune in parallel (one core each)")
    a = ap.parse_args()

    scores = {}
    # a fresh process per range: libsumo allows only one simulation per process
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = [pool.submit(score_range, s, a.val_seeds) for s in a.sensing]
        for fut in as_completed(futures):
            sensing, out = fut.result()
            scores[sensing] = out
            best = min(out, key=lambda r: r["mean_backlog"])
            print(f"{sensing:>5s}: best = {best['extend_on']}, min_green {best['min_green']} s "
                  f"(validation backlog {best['mean_backlog']:.1f})", flush=True)

    chosen = {s: {k: min(out, key=lambda r: r["mean_backlog"])[k] for k in ("extend_on", "min_green")}
              for s, out in scores.items()}
    os.makedirs(cfg.SWEEP_DIR, exist_ok=True)
    with open(tuning_path(cfg.SWEEP_DIR), "w") as f:
        json.dump({"val_seeds": a.val_seeds, "chosen": chosen, "scores": scores}, f, indent=1)
    print(f"\nsaved {tuning_path(cfg.SWEEP_DIR)}")
    print("\nall settings (mean validation backlog, lower is better):")
    for s in sorted(scores, key=lambda x: float("inf") if x == "full" else float(x)):
        row = "  ".join(f"{r['extend_on'][:4]}/{r['min_green']:>2d}s {r['mean_backlog']:6.1f}" for r in scores[s])
        print(f"  {s:>5s}  {row}")


if __name__ == "__main__":
    main()
