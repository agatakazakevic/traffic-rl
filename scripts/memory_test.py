"""Do the trained agents actually use their memory?

Plays the test episodes twice with each trained memory agent:
    normal      the agent sees what it was trained with
    no past     its memory is removed at test time:
                  frame-stack agents (ppo_stack*): every older reading is replaced by the current one,
                    so the agent sees "nothing has changed for 30 s" (inputs stay realistic);
                  LSTM agents (rppo*): the LSTM state is reset before every decision.
If the backlog does not change, the agent does not use its memory. If it gets worse, it does.

Usage (from the repo root):
    export LIBSUMO_AS_TRACI=1
    python scripts/memory_test.py --sensing 25 50 --jobs 24
Results are cached in runs/sweep/memory_test/; writes runs/sweep/memory_test.csv.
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

OUT_DIR = os.path.join(cfg.SWEEP_DIR, "memory_test")
DEFAULT_ALGOS = ["ppo_stack", "ppo_stack_mg15", "rppo", "rppo_mg15"]
CASES = ["none_ns50", "surge", "none_ns65", "lane_closure", "sensor_failure"]


def play(env, model, sc, mode, k, recurrent):
    from envs.metrics import summarize

    obs, info = env.reset(options={"scenario": sc})
    state, start, done = None, True, False
    while not done:
        o = obs
        if mode == "no_past":
            if k > 1:  # replace every older reading with the current one
                d = o.shape[-1] // k
                o = np.tile(o[-d:], k)
            if recurrent:  # forget the LSTM state before every decision
                state, start = None, True
        action, state = model.predict(o, state=state, episode_start=np.array([start]), deterministic=True)
        start = False
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    return summarize(info["history"], info["scenario"])["mean_backlog"]


def test_one(name: str, seeds: list[int]) -> str:
    import torch

    import evaluate as ev
    from envs.scenarios import eval_suite

    torch.set_num_threads(1)
    meta = ev.read_meta(name)
    env = ev.make_eval_env(meta)
    model = cfg.algo_class(meta["algo"]).load(ev.model_path(name), device="cpu")
    k = int(meta.get("frame_stack") or cfg.frame_stack(meta["algo"]) or 1)
    recurrent = cfg.base_algo(meta["algo"]) == "rppo"
    suite = eval_suite(seeds=tuple(seeds), horizon=cfg.HORIZON)
    rows = []
    for mode in ("normal", "no_past"):
        for case in CASES:
            for sc in suite[case]:
                rows.append({"controller": name, "algo": meta["algo"], "sensing": meta["sensing"], "train_seed": meta["seed"],
                             "mode": mode, "case": case, "eval_seed": sc.seed,
                             "mean_backlog": play(env, model, sc, mode, k, recurrent)})
    env.close()
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
        json.dump({"eval_seeds": seeds, "fingerprint": ev.test_fingerprint(name), "rows": rows}, f, indent=1)
    return name


def controllers(sensing, algos):
    names = []
    for path in sorted(glob.glob(os.path.join(cfg.MODEL_DIR, "*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m.get("sensing") in sensing and m.get("algo") in algos and os.path.exists(path[:-5] + ".zip"):
            names.append(m["name"])
    return names


def needs_run(name, seeds):
    import evaluate as ev
    path = os.path.join(OUT_DIR, name + ".json")
    if not os.path.exists(path):
        return True
    with open(path) as f:
        c = json.load(f)
    return c["eval_seeds"] != seeds or c.get("fingerprint") != ev.test_fingerprint(name)


def report(names, algos):
    rows = []
    for n in names:
        with open(os.path.join(OUT_DIR, n + ".json")) as f:
            rows += json.load(f)["rows"]
    out = os.path.join(cfg.SWEEP_DIR, "memory_test.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per = {}
    for r in rows:
        per.setdefault((r["case"], r["algo"], r["sensing"], r["controller"], r["mode"]), []).append(r["mean_backlog"])
    for case in CASES:
        print(f"\n{case}: mean backlog with the memory as trained, and with the memory removed at test time")
        print(f"  {'agent':<18}{'sensing':>8}{'seeds':>6}{'normal':>16}{'memory removed':>18}{'change (median)':>17}   change per training seed")
        keys = sorted({(a, s) for (c, a, s, _, _) in per if c == case}, key=lambda k: (int(k[1]) if k[1].isdigit() else 999, algos.index(k[0]) if k[0] in algos else 99))
        for algo, sensing in keys:
            ctrls = sorted({ctl for (c, a, s, ctl, m) in per if c == case and a == algo and s == sensing})
            norm = [np.mean(per[(case, algo, sensing, c, "normal")]) for c in ctrls]
            gone = [np.mean(per[(case, algo, sensing, c, "no_past")]) for c in ctrls]
            diff = [g - n for g, n in zip(gone, norm)]
            cell = lambda x: f"{np.mean(x):9.1f} ± {np.std(x):4.1f}" if len(x) > 1 else f"{np.mean(x):9.1f}       "
            seeds = "  ".join(f"s{c.rsplit('_s', 1)[1]}:{d:+6.1f}" for c, d in zip(ctrls, diff))
            print(f"  {algo:<18}{sensing:>8}{len(ctrls):>6}{cell(norm):>16}{cell(gone):>18}{np.median(diff):+17.1f}   {seeds}")
    print("\nchange = memory removed - normal (positive: more cars waiting without memory, i.e. the agent uses its memory)")
    print(f"saved {out}")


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
        print(f"{len(names)} agents, {len(todo)} to test, {a.jobs} at a time")
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            futs = [pool.submit(test_one, n, a.seeds) for n in todo]
            for i, f in enumerate(as_completed(futs), 1):
                print(f"  [{i}/{len(todo)}] {f.result()}", flush=True)
    report([n for n in names if os.path.exists(os.path.join(OUT_DIR, n + ".json"))], a.algos)


if __name__ == "__main__":
    main()
