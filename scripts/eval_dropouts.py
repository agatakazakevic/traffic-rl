"""Does memory help when sensors flicker (short dropouts, envs/dropouts.py)?

Plays the test episodes of none_ns50 and surge (5 test seeds) twice per controller:
with clean sensors and with flickering sensors (same dropouts for every controller),
and prints the backlog and the extra backlog the dropouts cause, per training seed.

Agents: the three trained with dropouts (min green 15 s):
    ppo_mg15_drop (no memory), ppo_stack_mg15_drop (30 s), rppo_mg15_drop (LSTM)
and the same agents trained with clean sensors (ppo_mg15, ppo_stack_mg15, rppo_mg15).
Fixed-time ignores the sensors; actuated reads the same detectors as the agents.

Usage (from the repo root, after training the *_drop agents):
    export LIBSUMO_AS_TRACI=1
    python scripts/eval_dropouts.py --sensing 25 --jobs 24
Results are cached in runs/sweep/eval_dropouts/; writes runs/sweep/dropout_results.csv.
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

OUT_DIR = os.path.join(cfg.SWEEP_DIR, "eval_dropouts")
DROPOUT_FILE = os.path.join(cfg.ROOT, "envs", "dropouts.py")
DEFAULT_ALGOS = ["ppo_mg15_drop", "ppo_stack_mg15_drop", "rppo_mg15_drop", "ppo_mg15", "ppo_stack_mg15", "rppo_mg15"]
CASES = ["none_ns50", "surge"]


def fingerprint(name: str) -> str:
    import evaluate as ev
    h = hashlib.sha256(ev.test_fingerprint(name).encode())
    with open(DROPOUT_FILE, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def evaluate_one(name: str, seeds: list[int]) -> str:
    import torch

    import evaluate as ev
    from envs.dropouts import SensorDropouts
    from envs.metrics import summarize
    from envs.scenarios import eval_suite

    torch.set_num_threads(1)
    meta = ev.read_meta(name)
    fixed = meta["algo"] == "fixed_time"
    env = cfg.make_agent_env(meta["algo"], dropouts=True, horizon=cfg.HORIZON, fixed_ts=fixed,
                             sensing_range=None if fixed else cfg.sensing_range(meta["sensing"]))
    drop = env
    while not isinstance(drop, SensorDropouts):
        drop = drop.env
    if fixed:
        model = None
    elif meta["algo"] == "actuated":
        from actuated import ActuatedController, load_tuned
        model = ActuatedController(env, **load_tuned(cfg.SWEEP_DIR, meta["sensing"]))
    else:
        model = cfg.algo_class(meta["algo"]).load(ev.model_path(name), device="cpu")

    suite = eval_suite(seeds=tuple(seeds), horizon=cfg.HORIZON)
    rows = []
    for sensors in ("clean", "dropouts"):
        drop.enabled = sensors == "dropouts"
        for case in CASES:
            for sc in suite[case]:
                obs, info = env.reset(options={"scenario": sc})
                state, start, done, steps = None, True, False, 0
                while not done:
                    if model is None:
                        action = None
                    else:
                        action, state = model.predict(obs, state=state, episode_start=np.array([start]),
                                                      deterministic=True)
                        start = False
                    obs, _, term, trunc, info = env.step(action)
                    done, steps = term or trunc, steps + 1
                s = summarize(info["history"], info["scenario"])
                rows.append({"controller": name, "algo": meta["algo"], "sensing": meta["sensing"],
                             "train_seed": meta["seed"], "sensors": sensors, "case": case, "eval_seed": sc.seed,
                             "mean_backlog": s["mean_backlog"], "dark_share": drop.dark_steps / max(1, steps)})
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


def report(names: list[str], algos: list[str], collapse: float) -> None:
    import evaluate as ev

    rows = []
    for n in names:
        with open(os.path.join(OUT_DIR, n + ".json")) as f:
            rows += json.load(f)["rows"]
    out = os.path.join(cfg.SWEEP_DIR, "dropout_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    dark = [r["dark_share"] for r in rows if r["sensors"] == "dropouts" and r["algo"] != "fixed_time"]
    print(f"\nflickering sensors: at least one approach dark at {100 * np.mean(dark):.0f}% of decisions")

    per = {}  # (case, algo, sensing, controller, sensors) -> backlogs over test episodes
    for r in rows:
        per.setdefault((r["case"], r["algo"], r["sensing"], r["controller"], r["sensors"]), []).append(r["mean_backlog"])
    order = {a: i for i, a in enumerate(["fixed_time", "actuated"] + algos)}
    for case in CASES:
        print(f"\n{case}: mean backlog with clean sensors and with flickering sensors; extra = flickering - clean")
        print(f"  {'controller':<22}{'sensing':>7}{'seeds':>6}{'clean':>16}{'flickering':>16}"
              f"{'extra median':>14}{'collapsed':>11}   extra per training seed")
        groups = {}
        for (c, algo, sensing, ctrl, sensors), v in per.items():
            if c == case:
                groups.setdefault((algo, sensing), {}).setdefault(ctrl, {})[sensors] = float(np.mean(v))
        keys = sorted(groups, key=lambda k: (k[1] != "-", ev.sensing_key(k[1]) if k[1] != "-" else 0, order.get(k[0], 99)))
        last = None
        for algo, sensing in keys:
            if last is not None and sensing != last:
                print()
            last = sensing
            ctrls = sorted(groups[(algo, sensing)].items(), key=lambda kv: kv[0])
            clean = [v["clean"] for _, v in ctrls]
            flick = [v["dropouts"] for _, v in ctrls]
            extra = [f - c for f, c in zip(flick, clean)]

            def cell(x):
                return f"{np.mean(x):9.1f} ± {np.std(x):4.1f}" if len(x) > 1 else f"{np.mean(x):9.1f}       "
            seeds = "  ".join(f"s{c.rsplit('_s', 1)[1]}:{e:5.1f}" for (c, _), e in zip(ctrls, extra)) if len(ctrls) > 1 else ""
            print(f"  {algo:<22}{sensing:>7}{len(ctrls):>6}{cell(clean)}{cell(flick)}{np.median(extra):14.1f}"
                  f"{sum(e > collapse for e in extra):>7}/{len(extra):<3}   {seeds}")
    print(f"\ncollapsed = extra backlog above {collapse:g}. saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensing", nargs="+", default=["25"])
    ap.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104], help="test seeds")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--collapse", type=float, default=50)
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
    report([n for n in names if os.path.exists(os.path.join(OUT_DIR, n + ".json"))], a.algos, a.collapse)


if __name__ == "__main__":
    main()
