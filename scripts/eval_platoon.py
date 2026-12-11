"""Does memory matter when cars arrive in waves (platoons)?

Plays the platoon test episodes (envs/platoons.py: platoon_suite) with fixed-time,
actuated and the trained agents, and prints the mean backlog per case:
    platoon                 waves, balanced traffic (like none_ns50)
    platoon_surge           waves + surge (like surge)
    platoon_ns65            waves, 65% of traffic North-South (control for the sensor failure)
    platoon_sensor_failure  waves + the North detectors read 0 for 15 min

Agents: by default the four agents trained on platoons (all with min green 15 s):
    ppo_mg15_plt (no memory), ppo_stack_mg15_plt (30 s), ppo_stack_2min_mg15_plt (2 min),
    rppo_mg15_plt (LSTM)
plus the same agents trained on random arrivals (ppo_mg15, ppo_stack_mg15, rppo_mg15),
to see whether training on waves matters.

Usage (from the repo root, after training the *_plt agents):
    export LIBSUMO_AS_TRACI=1
    python scripts/eval_platoon.py --sensing 25 50 --jobs 16
Results are cached in runs/sweep/eval_platoon/ (redone when a model or envs/ changes);
writes runs/sweep/platoon_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sweep_config as cfg  # noqa: E402

OUT_DIR = os.path.join(cfg.SWEEP_DIR, "eval_platoon")
PLATOON_FILE = os.path.join(cfg.ROOT, "envs", "platoons.py")
DEFAULT_ALGOS = ["ppo_mg15_plt", "ppo_stack_mg15_plt", "ppo_stack_2min_mg15_plt", "rppo_mg15_plt",
                 "ppo_mg15", "ppo_stack_mg15", "rppo_mg15"]
CASES = ["platoon", "platoon_surge", "platoon_ns65", "platoon_sensor_failure"]


def fingerprint(name: str) -> str:
    import evaluate as ev
    h = hashlib.sha256(ev.test_fingerprint(name).encode())
    with open(PLATOON_FILE, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def evaluate_one(name: str, seeds: list[int]) -> str:
    import torch

    import envs.platoons as pl  # also makes the environment write platoon route files
    import evaluate as ev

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
    rows = [{"controller": name, "algo": meta["algo"], "sensing": meta["sensing"], "train_seed": meta["seed"], **r}
            for r in ev.run_suite(env, model, pl.platoon_suite(seeds=tuple(seeds), horizon=cfg.HORIZON))]
    env.close()
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
        json.dump({"eval_seeds": seeds, "fingerprint": fingerprint(name), "rows": rows}, f, indent=1)
    return name


def controllers(sensing: list[str], algos: list[str]) -> list[str]:
    names = ["fixed_time"] + [f"actuated_{s}" for s in sensing]
    for path in sorted(glob.glob(os.path.join(cfg.MODEL_DIR, "*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m.get("sensing") in sensing and m.get("algo") in algos and os.path.exists(path[:-5] + ".zip"):
            names.append(m["name"])
    return names


def needs_run(name: str, seeds: list[int]) -> bool:
    path = os.path.join(OUT_DIR, name + ".json")
    if not os.path.exists(path):
        return True
    with open(path) as f:
        cached = json.load(f)
    return cached["eval_seeds"] != seeds or cached.get("fingerprint") != fingerprint(name)


def report(names: list[str], algos: list[str]) -> None:
    import evaluate as ev

    rows = []
    for n in names:
        with open(os.path.join(OUT_DIR, n + ".json")) as f:
            rows += json.load(f)["rows"]
    out = os.path.join(cfg.SWEEP_DIR, "platoon_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # per controller (= one training seed): mean over the test episodes; then mean +- std over seeds
    per_ctrl: dict[tuple, list[float]] = {}
    for r in rows:
        per_ctrl.setdefault((r["disruption"], r["algo"], r["sensing"], r["controller"]), []).append(r["mean_backlog"])
    groups: dict[tuple, list[float]] = {}
    for (case, algo, sensing, _), vals in per_ctrl.items():
        groups.setdefault((algo, sensing), {}).setdefault(case, []).append(float(np.mean(vals)))

    order = {a: i for i, a in enumerate(["fixed_time", "actuated"] + algos)}
    keys = sorted(groups, key=lambda k: (k[1] != "-", ev.sensing_key(k[1]) if k[1] != "-" else 0, order.get(k[0], 99)))
    print("\nmean backlog with platoon arrivals (lower is better); agents: mean +- std over training seeds")
    print("  sensor failure cost = platoon_sensor_failure - platoon_ns65\n")
    head = f"  {'controller':<25}{'sensing':>7}{'seeds':>6}" + "".join(f"{c.replace('platoon_', '') if c != 'platoon' else 'none':>18}" for c in CASES) + f"{'failure cost':>15}"
    print(head)
    last = None
    for algo, sensing in keys:
        if last is not None and sensing != last:
            print()
        last = sensing
        g = groups[(algo, sensing)]
        n = len(g.get("platoon", []))
        cells = ""
        for c in CASES:
            v = g.get(c, [])
            cells += f"{np.mean(v):10.1f} ± {np.std(v):5.1f}" if len(v) > 1 else (f"{np.mean(v):10.1f}        " if v else f"{'-':>18}")
        cost = [f - c for f, c in zip(g.get("platoon_sensor_failure", []), g.get("platoon_ns65", []))]
        cells += f"{np.mean(cost):9.1f} ± {np.std(cost):4.1f}" if len(cost) > 1 else (f"{np.mean(cost):9.1f}       " if cost else "")
        print(f"  {algo:<25}{sensing:>7}{n:>6}{cells}")
    print(f"\nsaved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensing", nargs="+", default=["25", "50"])
    ap.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104], help="test seeds")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    names = controllers(a.sensing, a.algos)
    if not a.report_only:
        todo = [n for n in names if needs_run(n, a.seeds)]
        print(f"{len(names)} controllers, {len(todo)} to evaluate, {a.jobs} at a time")
        # a fresh process per controller: libsumo allows only one simulation per process
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            futures = [pool.submit(evaluate_one, n, a.seeds) for n in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                print(f"  [{k}/{len(todo)}] {fut.result()}", flush=True)
    report([n for n in names if os.path.exists(os.path.join(OUT_DIR, n + ".json"))], a.algos)


if __name__ == "__main__":
    main()
