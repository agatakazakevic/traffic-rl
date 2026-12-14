"""Train finished agents further, to see whether they were still improving at 1M steps.

Takes an existing model (e.g. rppo_25_s5, trained for 1M steps) and keeps training it,
saving the result as a new agent "<algo>_long" (e.g. rppo_long_25_s5). The original is
not touched. The original's checkpoints are copied over, so `evaluate.py --progress`
shows one learning curve from 100k steps to the new total.

    export LIBSUMO_AS_TRACI=1
    python scripts/continue_train.py --algo rppo --sensing 25 50 --seeds 5 6 --to-steps 3000000 --jobs 8
    python scripts/continue_train.py --algo ppo --sensing 100 150 full --seeds 5 6 --to-steps 3000000 --jobs 8
Then evaluate as usual:  python scripts/evaluate.py --jobs 24 ;  python scripts/evaluate.py --progress --jobs 24
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sweep_config as cfg  # noqa: E402


def continue_one(algo: str, sensing: str, seed: int, to_steps: int) -> str:
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)
    src = cfg.run_name(algo, sensing, seed)
    src_base = os.path.join(cfg.MODEL_DIR, src)
    with open(src_base + ".json") as f:
        meta = json.load(f)
    done_steps = int(meta["steps"])
    if to_steps <= done_steps:
        raise SystemExit(f"{src} already has {done_steps} steps")
    new_algo = algo + "_long"
    name = cfg.run_name(new_algo, sensing, seed)
    base = os.path.join(cfg.MODEL_DIR, name)
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    # one learning curve: the original's checkpoints, then the original's final model as a checkpoint
    for steps, path in cfg.checkpoints(src).items():
        shutil.copy(path, os.path.join(cfg.CHECKPOINT_DIR, f"{name}_{steps}.zip"))
    shutil.copy(src_base + ".zip", os.path.join(cfg.CHECKPOINT_DIR, f"{name}_{done_steps}.zip"))

    class SaveCheckpoints(BaseCallback):
        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n % cfg.CHECKPOINT_EVERY == 0 and n < to_steps:
                self.model.save(os.path.join(cfg.CHECKPOINT_DIR, f"{name}_{n}.zip"))
            return True

    # a different scenario stream than the first 1M steps, same kind of traffic
    env = Monitor(cfg.make_agent_env(algo, split="train", seed=seed + 1000, horizon=cfg.HORIZON,
                                     sensing_range=cfg.sensing_range(sensing)), filename=base)
    model = cfg.algo_class(algo).load(src_base + ".zip", env=env, device="cpu")
    t0 = time.time()
    model.learn(total_timesteps=to_steps - done_steps, reset_num_timesteps=False, callback=SaveCheckpoints())
    env.close()
    meta.update({"name": name, "algo": new_algo, "steps": to_steps, "continued_from": src,
                 "continued_steps": to_steps - done_steps, "train_minutes_continued": round((time.time() - t0) / 60, 1),
                 "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **cfg.provenance()})
    model.save(base + ".zip.tmp")
    with open(base + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(base + ".zip.tmp", base + ".zip")
    return f"{name}: {done_steps} -> {to_steps} steps in {meta['train_minutes_continued']} min"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", nargs="+", required=True)
    ap.add_argument("--sensing", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--to-steps", type=int, default=3_000_000)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    jobs = [(al, s, sd) for al in a.algo for s in a.sensing for sd in a.seeds
            if os.path.exists(os.path.join(cfg.MODEL_DIR, cfg.run_name(al, s, sd) + ".zip"))]
    missing = len(a.algo) * len(a.sensing) * len(a.seeds) - len(jobs)
    print(f"{len(jobs)} models to train further to {a.to_steps:,} steps" + (f" ({missing} not found, skipped)" if missing else ""))
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        futs = [pool.submit(continue_one, al, s, sd, a.to_steps) for al, s, sd in jobs]
        for f in as_completed(futs):
            print(f"[{time.strftime('%H:%M')}] {f.result()}", flush=True)


if __name__ == "__main__":
    main()
