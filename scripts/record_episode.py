"""Record one test episode, second by second, for the video.

Replays a test scenario with chosen controllers and saves what is needed to draw the
intersection: the road geometry once, then for every simulated second in [start, end)
the signal state, every car's position and heading, the queue, the waiting cars and the
running yellow time.

Usage (from the repo root):
    export LIBSUMO_AS_TRACI=1
    python scripts/record_episode.py
    python scripts/record_episode.py --models ppo_stack_25_s0 ppo_stack_mg15_25_s0 --case surge --seed 100
Writes runs/sweep/video_<case>_<seed>.json.gz (a few MB); send that file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sweep_config as cfg  # noqa: E402


def record(name: str, case: str, seed: int, start: int, end: int) -> dict:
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
    sc = [s for s in eval_suite(seeds=(seed,), horizon=cfg.HORIZON)[case] if s.seed == seed][0]
    frames, geo, ids = [], {}, {}
    run = {"yellow_s": 0, "switches": 0, "was_yellow": False}
    inner_step = base._sumo_step

    def recording_step():  # once per simulated second, whatever controls the light
        inner_step()
        sumo = base.sumo
        tls = base.ts_ids[0]
        state = sumo.trafficlight.getRedYellowGreenState(tls)
        yellow = "y" in state
        run["yellow_s"] += yellow
        run["switches"] += yellow and not run["was_yellow"]
        run["was_yellow"] = yellow
        t = int(round(sumo.simulation.getTime()))
        if not geo:
            lanes = [l for l in sumo.lane.getIDList()]
            geo["lanes"] = {l: [[round(x, 1), round(y, 1)] for x, y in sumo.lane.getShape(l)] for l in lanes}
            geo["lane_width"] = {l: sumo.lane.getWidth(l) for l in lanes}
            jid = sumo.trafficlight.getControlledJunctions(tls)[0] if hasattr(sumo.trafficlight, "getControlledJunctions") else tls
            geo["junction"] = [[round(x, 1), round(y, 1)] for x, y in sumo.junction.getShape(jid)]
            geo["center"] = list(sumo.junction.getPosition(jid))
            geo["links"] = [[list(l) for l in links] for links in sumo.trafficlight.getControlledLinks(tls)]
            geo["incoming"] = list(base.traffic_signals[tls].lanes)
        if start <= t < end:
            cars = []
            for v in sumo.vehicle.getIDList():
                x, y = sumo.vehicle.getPosition(v)
                cars.append([ids.setdefault(v, len(ids)), round(x, 1), round(y, 1), round(sumo.vehicle.getAngle(v)),
                             int(sumo.vehicle.getSpeed(v) < 0.1)])
            queue = sum(sumo.lane.getLastStepHaltingNumber(l) for l in geo["incoming"])
            frames.append({"t": t, "state": state, "cars": cars, "queue": queue,
                           "pending": len(sumo.simulation.getPendingVehicles()),
                           "yellow_s": run["yellow_s"], "switches": run["switches"]})

    base._sumo_step = recording_step
    obs, info = env.reset(options={"scenario": sc})
    state, first, done = None, True, False
    while not done:
        if model is None:
            action = None
        else:
            action, state = model.predict(obs, state=state, episode_start=np.array([first]), deterministic=True)
            first = False
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    env.close()
    return {"name": name, "algo": meta["algo"], "sensing": meta.get("sensing"), "case": case, "seed": seed,
            "disrupt_time": sc.disrupt_time, "episode_backlog": summarize(info["history"], info["scenario"])["mean_backlog"],
            "yellow_pct_episode": 100 * run["yellow_s"] / cfg.HORIZON, "geometry": geo, "frames": frames}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["ppo_stack_25_s0", "ppo_stack_mg15_25_s0", "fixed_time"])
    ap.add_argument("--case", default="surge")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--start", type=int, default=1140, help="first second to record (the surge starts at 1200)")
    ap.add_argument("--end", type=int, default=1620, help="first second not recorded")
    a = ap.parse_args()

    out = {}
    with ProcessPoolExecutor(max_workers=len(a.models), mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = {pool.submit(record, n, a.case, a.seed, a.start, a.end): n for n in a.models}
        for fut in as_completed(futures):
            r = fut.result()
            out[r["name"]] = r
            print(f"  {r['name']}: backlog {r['episode_backlog']:.1f}, yellow {r['yellow_pct_episode']:.1f}% "
                  f"of the hour, {len(r['frames'])} seconds recorded", flush=True)
    path = os.path.join(cfg.SWEEP_DIR, f"video_{a.case}_{a.seed}.json.gz")
    with gzip.open(path, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
