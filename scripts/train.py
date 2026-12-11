"""Train agents for the sensing-range sweep. One job = one (algorithm, sensing, seed).

Split the work across laptops by SEED: everyone runs every algorithm and sensing
range, but for their own seeds. Then any difference between laptops affects all
conditions equally instead of being mistaken for an effect of memory or sensing.

    export LIBSUMO_AS_TRACI=1
    python scripts/train.py --seeds 0 1 2 --jobs 8      # laptop A: all conditions, seeds 0-2
    python scripts/train.py --seeds 3 4 --jobs 8        # laptop B: all conditions, seeds 3-4
    python scripts/train.py --sensing 50 --algo rppo --seeds 0   # a single job
    python scripts/train.py --seeds 0 --dry-run         # list the jobs without running them

--jobs: how many trainings run at once, one CPU core each. Use at most the number
of *physical* cores (8 on a Ryzen 9 5900HX) and leave one free if you use the laptop.

Each job writes to runs/sweep/models/:
    <algo>_<sensing>_s<seed>.zip          the trained model
    <algo>_<sensing>_s<seed>.json         settings, training time, git commit, package versions
    <algo>_<sensing>_s<seed>.monitor.csv  reward per training episode (only reflects how congested
                                          the episode ENDED; judge training length with
                                          evaluate.py --progress instead)
    <algo>_<sensing>_s<seed>.log          console output
    checkpoints/<algo>_<sensing>_s<seed>_<steps>.zip   the model every 100k steps
Finished jobs are skipped, so an interrupted sweep can simply be restarted. If a
model exists but was trained for a different --steps, nothing runs until you pass
--overwrite (retrain it) or set SWEEP_DIR to another folder. An unfinished
job starts over from zero. To share results, send the whole runs/sweep/models/ folder.

Commit your code before a real sweep: the .json records the git commit, and
evaluate.py warns when models come from different commits or package versions.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sweep_config as cfg  # noqa: E402


def train_one(algo: str, sensing: str, seed: int, steps: int) -> None:
    """Train one model in this process (libsumo allows one simulation per process)."""
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)  # one core per job; parallel jobs would otherwise fight over cores
    name = cfg.run_name(algo, sensing, seed)
    base = os.path.join(cfg.MODEL_DIR, name)
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    for path in cfg.checkpoints(name).values():  # left over from an earlier run of this same job
        os.remove(path)

    class SaveCheckpoints(BaseCallback):
        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n % cfg.CHECKPOINT_EVERY == 0 and n < steps:  # the final model is saved separately
                self.model.save(os.path.join(cfg.CHECKPOINT_DIR, f"{name}_{n}.zip"))
            return True

    env = Monitor(
        cfg.make_agent_env(algo, split="train", seed=seed, horizon=cfg.HORIZON,
                           sensing_range=cfg.sensing_range(sensing)),
        filename=base,  # -> <name>.monitor.csv
    )
    base_algo = cfg.base_algo(algo)
    kwargs = dict(policy_kwargs=dict(lstm_hidden_size=cfg.LSTM_HIDDEN)) if base_algo == "rppo" else {}
    policy = "MlpLstmPolicy" if base_algo == "rppo" else "MlpPolicy"
    model = cfg.algo_class(algo)(policy, env, seed=seed, verbose=0, **cfg.HYPERPARAMS, **kwargs)

    meta = {"name": name, "algo": algo, "sensing": sensing, "seed": seed, "steps": steps,
            "horizon": cfg.HORIZON, "hyperparams": cfg.HYPERPARAMS,
            "lstm_hidden": cfg.LSTM_HIDDEN if base_algo == "rppo" else None,
            "frame_stack": cfg.frame_stack(algo),
            "min_green": cfg.VARIANT_MIN_GREEN.get(algo, 5),
            "reward": "backlog" if algo == "ppo_stack_fix" else "diff-waiting-time",
            "green_clock": algo == "ppo_stack_fix",
            "arrivals": "platoon" if algo in cfg.PLATOON_ALGOS else "poisson",
            "sensor_dropouts": algo in cfg.DROPOUT_ALGOS, **cfg.provenance()}
    t0 = time.time()
    print(f"training {name} for {steps} steps", flush=True)
    model.learn(total_timesteps=steps, callback=SaveCheckpoints())
    meta["train_minutes"] = round((time.time() - t0) / 60, 1)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    env.close()

    model.save(base + ".zip.tmp")  # SB3 appends nothing when the name ends in .tmp
    with open(base + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(base + ".zip.tmp", base + ".zip")  # last: only a complete model counts as finished
    print(f"done {name} in {meta['train_minutes']} min", flush=True)


def trained_steps(job: tuple[str, str, int]):
    """Steps an existing model was trained for; None if there is no finished model."""
    base = os.path.join(cfg.MODEL_DIR, cfg.run_name(*job))
    if not os.path.exists(base + ".zip"):
        return None
    try:
        with open(base + ".json") as f:
            return json.load(f)["steps"]
    except (OSError, ValueError, KeyError):
        return "unknown"


def run_many(jobs: list[tuple[str, str, int]], steps: int, parallel: int) -> None:
    """Run each job as its own subprocess, `parallel` at a time."""
    os.makedirs(cfg.MODEL_DIR, exist_ok=True)
    pending = list(jobs)
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    failed, t_start = [], time.time()
    try:
        while pending or running:
            while pending and len(running) < parallel:
                algo, sensing, seed = pending.pop(0)
                name = cfg.run_name(algo, sensing, seed)
                log = open(os.path.join(cfg.MODEL_DIR, name + ".log"), "w")
                cmd = [sys.executable, os.path.abspath(__file__), "--algo", algo, "--sensing", sensing,
                       "--seeds", str(seed), "--steps", str(steps), "--single"]
                running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), time.time())
                print(f"[{time.strftime('%H:%M')}] started  {name}  ({len(pending)} waiting)", flush=True)
            time.sleep(5)
            for name, (proc, t0) in list(running.items()):
                if proc.poll() is None:
                    continue
                del running[name]
                mins = (time.time() - t0) / 60
                if proc.returncode == 0:
                    print(f"[{time.strftime('%H:%M')}] finished {name} in {mins:.0f} min", flush=True)
                else:
                    failed.append(name)
                    print(f"[{time.strftime('%H:%M')}] FAILED   {name} (see runs/sweep/models/{name}.log)", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted: stopping running jobs (finished models are kept)")
        for proc, _ in running.values():
            proc.terminate()
        raise SystemExit(1)
    print(f"\nall done in {(time.time() - t_start) / 3600:.1f} h; {len(jobs) - len(failed)} ok, {len(failed)} failed")
    if failed:
        print("failed:", " ".join(failed))
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="training seeds to run on this laptop")
    ap.add_argument("--sensing", nargs="+", default=cfg.SENSING, help=f"default: {' '.join(cfg.SENSING)}")
    ap.add_argument("--algo", nargs="+", default=cfg.ALGOS, choices=cfg.ALL_ALGOS,
                    help=f"default: {' '.join(cfg.ALGOS)}; extra: {' '.join(cfg.VARIANTS)}")
    ap.add_argument("--steps", type=int, default=cfg.DEFAULT_STEPS)
    ap.add_argument("--jobs", type=int, default=1, help="trainings to run in parallel (one core each)")
    ap.add_argument("--overwrite", action="store_true",
                    help="retrain existing models that were trained for a different --steps")
    ap.add_argument("--dry-run", action="store_true", help="only list the jobs")
    ap.add_argument("--single", action="store_true", help=argparse.SUPPRESS)  # internal: run one job here
    a = ap.parse_args()

    if a.single:
        train_one(a.algo[0], a.sensing[0], a.seeds[0], a.steps)
        return

    # RecurrentPPO first: it takes ~2x longer, so starting it early finishes the sweep sooner
    jobs = [(algo, s, seed) for algo in sorted(a.algo, reverse=True) for seed in a.seeds for s in a.sensing]
    existing = {j: trained_steps(j) for j in jobs}
    done = [j for j in jobs if existing[j] == a.steps]
    todo = [j for j in jobs if j not in done]
    mismatch = [j for j in todo if existing[j] is not None]
    if mismatch and not a.overwrite:
        for j in mismatch:
            print(f"   {cfg.run_name(*j)}: already trained for {existing[j]} steps, you asked for {a.steps}")
        raise SystemExit("Pass --overwrite to retrain these, or set SWEEP_DIR to another folder.")
    print(f"{len(jobs)} jobs: {len(done)} already finished, {len(todo)} to run, {a.jobs} at a time, "
          f"{a.steps} steps each")
    if a.dry_run or not todo:
        for j in todo:
            print("  ", cfg.run_name(*j))
        return
    prov = cfg.provenance()
    if prov["git_dirty"]:
        print("WARNING: uncommitted code changes; the runs will record the last commit, not your exact code.")
    run_many(todo, a.steps, a.jobs)


if __name__ == "__main__":
    main()
