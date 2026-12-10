"""How often does each controller switch the light, and how much time is lost to yellow?

Replays the test episodes (same scenarios and seeds as evaluate.py) for chosen
controllers and counts, second by second, when the signal shows yellow:
    yellow %        share of the hour the signal is yellow (nobody moves on those approaches)
    switches/h      number of green-to-green changes per hour (each costs a 3 s yellow)
    mean green s    average length of a green phase
    backlog         mean backlog, as in evaluate.py, for reference

Usage (from the repo root, after evaluate.py has been run once):
    export LIBSUMO_AS_TRACI=1
    python scripts/switching.py --sensing 25 50 --jobs 8
    python scripts/switching.py --sensing 25 --algos ppo_stack ppo_stack_mg15 --cases surge
Baselines (fixed-time and actuated at the same ranges) are always included.
Writes runs/sweep/switching.csv and prints a table.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sweep_config as cfg  # noqa: E402


def measure(name: str, cases: list[str], seeds: list[int]) -> list[dict]:
    """Replay the test episodes of one controller and count yellow seconds and switches."""
    import torch

    import evaluate as ev
    from envs.metrics import summarize
    from envs.scenarios import eval_suite

    torch.set_num_threads(1)
    meta = ev.read_meta(name)
    env = ev.make_eval_env(meta)
    if name == "fixed_time":
        model = None
    elif meta["algo"] == "actuated":
        from actuated import ActuatedController, load_tuned
        model = ActuatedController(env, **load_tuned(cfg.SWEEP_DIR, meta["sensing"]))
    else:
        model = cfg.algo_class(meta["algo"]).load(ev.model_path(name), device="cpu")

    base = env.unwrapped
    count = {"yellow_s": 0, "switches": 0, "seconds": 0, "was_yellow": False}
    inner_step = base._sumo_step

    def counting_step():  # called once per simulated second, whatever controls the light
        inner_step()
        state = base.sumo.trafficlight.getRedYellowGreenState(base.ts_ids[0])
        yellow = "y" in state
        count["seconds"] += 1
        count["yellow_s"] += yellow
        count["switches"] += yellow and not count["was_yellow"]  # a new yellow = one switch
        count["was_yellow"] = yellow

    base._sumo_step = counting_step

    suite = eval_suite(seeds=tuple(seeds), horizon=cfg.HORIZON)
    rows = []
    for case in cases:
        for sc in suite[case]:
            count.update(yellow_s=0, switches=0, seconds=0, was_yellow=False)
            obs, info = env.reset(options={"scenario": sc})
            state, start, done = None, True, False
            while not done:
                if model is None:
                    action = None
                else:
                    action, state = model.predict(obs, state=state, episode_start=np.array([start]),
                                                  deterministic=True)
                    start = False
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
            hours = count["seconds"] / 3600
            green_s = count["seconds"] - count["yellow_s"]
            rows.append({
                "controller": name, "algo": meta["algo"], "sensing": meta["sensing"], "train_seed": meta["seed"],
                "case": case, "eval_seed": sc.seed,
                "yellow_pct": 100 * count["yellow_s"] / max(1, count["seconds"]),
                "switches_per_h": count["switches"] / max(hours, 1e-9),
                "mean_green_s": green_s / max(1, count["switches"]),
                "backlog": summarize(info["history"], info["scenario"])["mean_backlog"],
            })
    env.close()
    return rows


def controllers(sensing: list[str], algos: list[str] | None) -> list[str]:
    names = ["fixed_time"] + [f"actuated_{s}" for s in sensing]
    for path in sorted(glob.glob(os.path.join(cfg.MODEL_DIR, "*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m.get("sensing") in sensing and (algos is None or m.get("algo") in algos) \
                and os.path.exists(path[:-5] + ".zip"):
            names.append(m["name"])
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensing", nargs="+", default=["25", "50"])
    ap.add_argument("--algos", nargs="+", default=None, help="default: every trained agent found")
    ap.add_argument("--cases", nargs="+", default=["none_ns50", "surge"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104], help="test seeds")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()

    names = controllers(a.sensing, a.algos)
    print(f"{len(names)} controllers, cases {', '.join(a.cases)}, {len(a.seeds)} episodes each, {a.jobs} at a time")
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = {pool.submit(measure, n, a.cases, a.seeds): n for n in names}
        for fut in as_completed(futures):
            rows += fut.result()
            print(f"  done {futures[fut]}", flush=True)

    out = os.path.join(cfg.SWEEP_DIR, "switching.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import evaluate as ev
    order = ev.ALGO_ORDER
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["case"], r["algo"], r["sensing"]), []).append(r)

    def mean_std(rs, key):  # mean over training seeds of each seed's mean over test episodes
        by_seed: dict = {}
        for r in rs:
            by_seed.setdefault(r["train_seed"], []).append(r[key])
        vals = [np.mean(v) for v in by_seed.values()]
        return np.mean(vals), (np.std(vals, ddof=1) if len(vals) > 1 else None), len(vals)

    for case in a.cases:
        print(f"\n{case}")
        print(f"  {'controller':15s} {'sensing':>7s} {'seeds':>5s} {'yellow %':>12s} {'switches/h':>13s} "
              f"{'mean green s':>13s} {'backlog':>9s}")
        keys = sorted((k for k in groups if k[0] == case),
                      key=lambda k: (order.get(k[1], 99), ev.sensing_key(k[2]) if k[2] != "-" else -1))
        for k in keys:
            rs = groups[k]
            y, ys, n = mean_std(rs, "yellow_pct")
            sw, sws, _ = mean_std(rs, "switches_per_h")
            g, _, _ = mean_std(rs, "mean_green_s")
            b, _, _ = mean_std(rs, "backlog")
            fmt = lambda m, s: f"{m:5.1f} ± {s:4.1f}" if s is not None else f"{m:5.1f}       "  # noqa: E731
            print(f"  {k[1]:15s} {k[2]:>7s} {n:>5d} {fmt(y, ys):>12s} {fmt(sw, sws):>13s} {g:13.1f} {b:9.1f}")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
