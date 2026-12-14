"""Shared settings for the sensing-range sweep: train.py, evaluate.py, probe_memory.py.

Change these only by agreement: every laptop must train with the same values,
or the runs are not comparable.
"""
from __future__ import annotations

import glob
import os
import platform
import subprocess
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# set SWEEP_DIR to keep a trial sweep separate from the real one
SWEEP_DIR = os.environ.get("SWEEP_DIR", os.path.join(ROOT, "runs", "sweep"))
MODEL_DIR = os.path.join(SWEEP_DIR, "models")  # <name>.zip, <name>.json, <name>.monitor.csv, <name>.log
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")  # <name>_<steps>.zip
EVAL_DIR = os.path.join(SWEEP_DIR, "eval")
PROGRESS_DIR = os.path.join(SWEEP_DIR, "progress")
PROBE_DIR = os.path.join(SWEEP_DIR, "probe")

SENSING = ["25", "50", "100", "150", "full"]  # detector range in metres, or the whole lane
ALGOS = ["ppo", "rppo", "ppo_stack"]          # rppo = RecurrentPPO (LSTM memory); ppo_stack = PPO + last
                                              # FRAME_STACK observations (fixed-length memory)
HORIZON = 3600                                # one simulated hour per episode
DEFAULT_STEPS = 1_000_000                     # 300k was too short (seed 0, surge)
CHECKPOINT_EVERY = 100_000                    # steps; used to see where performance levels off

HYPERPARAMS = dict(learning_rate=3e-4, n_steps=1024, batch_size=256, gamma=0.99, ent_coef=0.01)
FRAME_STACK = 6   # ppo_stack sees the last 6 decisions = 30 s of readings

# Extra agents, not part of the default sweep (train them with --algo <name>).
# "ppo_stack_fix" = ppo_stack + the two fixes in envs/reward_fix.py: a reward equal to
# minus the backlog (incl. cars waiting to enter) and the green-time clock as input.
# "ppo_stack_2min" / "ppo_stack_5min" = ppo_stack with a longer memory: the last 24 / 60
# decisions (2 / 5 minutes) instead of 6 (30 s).
# "ppo_stack_mg15" = ppo_stack whose greens last at least 15 s (envs/switch_limits.py),
# against over-switching.
VARIANTS = {"ppo_stack_fix": "ppo_stack", "ppo_stack_2min": "ppo_stack",
            "ppo_stack_5min": "ppo_stack", "ppo_stack_mg15": "ppo_stack",
            "ppo_mg15": "ppo", "rppo_mg15": "rppo",
            "ppo_mg15_plt": "ppo", "ppo_stack_mg15_plt": "ppo_stack",
            "ppo_stack_2min_mg15_plt": "ppo_stack", "rppo_mg15_plt": "rppo",
            "ppo_mg15_drop": "ppo", "ppo_stack_mg15_drop": "ppo_stack", "rppo_mg15_drop": "rppo",
            # "*_long": the same agent trained further (scripts/continue_train.py)
            "ppo_long": "ppo", "ppo_stack_long": "ppo_stack", "rppo_long": "rppo"}  # agent -> the agent it is built on
VARIANT_FRAME_STACK = {"ppo_stack_2min": 24, "ppo_stack_5min": 60, "ppo_stack_2min_mg15_plt": 24}
VARIANT_MIN_GREEN = {"ppo_stack_mg15": 15, "ppo_mg15": 15, "rppo_mg15": 15,
                     "ppo_mg15_plt": 15, "ppo_stack_mg15_plt": 15, "ppo_stack_2min_mg15_plt": 15, "rppo_mg15_plt": 15,
                     "ppo_mg15_drop": 15, "ppo_stack_mg15_drop": 15, "rppo_mg15_drop": 15}
# "*_plt" agents are trained on platoon arrivals (cars come in waves, envs/platoons.py)
PLATOON_ALGOS = {"ppo_mg15_plt", "ppo_stack_mg15_plt", "ppo_stack_2min_mg15_plt", "rppo_mg15_plt"}
# "*_drop" agents are trained with flickering sensors (short detector dropouts, envs/dropouts.py)
DROPOUT_ALGOS = {"ppo_mg15_drop", "ppo_stack_mg15_drop", "rppo_mg15_drop"}
ALL_ALGOS = ALGOS + list(VARIANTS)
LSTM_HIDDEN = 64  # small LSTM: ~4x cheaper than the default 256, plenty for a 29-number input

TRACKED_PACKAGES = ["eclipse-sumo", "libsumo", "sumo-rl", "stable-baselines3", "sb3-contrib",
                    "gymnasium", "numpy", "torch"]


def sensing_range(sensing: str):
    """'full' -> None (whole lane), '50' -> 50.0 (stop-line detector range in m)."""
    return None if sensing == "full" else float(sensing)


def run_name(algo: str, sensing: str, seed: int) -> str:
    return f"{algo}_{sensing}_s{seed}"


def checkpoints(name: str) -> dict[int, str]:
    """{steps: path} of a run's intermediate checkpoints, in order."""
    found = {}
    for path in glob.glob(os.path.join(CHECKPOINT_DIR, name + "_*.zip")):
        steps = os.path.basename(path)[len(name) + 1:-4]
        if steps.isdigit():
            found[int(steps)] = path
    return dict(sorted(found.items()))


def base_algo(algo: str) -> str:
    """ppo_stack_fix -> ppo_stack; the default agents map to themselves."""
    return VARIANTS.get(algo, algo)


def frame_stack(algo: str):
    """How many observations a frame-stacked agent sees; None for the others."""
    if base_algo(algo) != "ppo_stack":
        return None
    return VARIANT_FRAME_STACK.get(algo, FRAME_STACK)


def make_agent_env(algo: str, dropouts: bool | None = None, **env_kwargs):
    """The environment an agent of this kind sees: frame-stacked for ppo_stack(_fix),
    with the backlog reward and green-time clock for ppo_stack_fix."""
    from envs.traffic_env import make_env

    env = make_env(**env_kwargs)
    if algo in PLATOON_ALGOS:
        from envs.platoons import PlatoonArrivals
        env = PlatoonArrivals(env)  # must wrap the environment directly
    if (algo in DROPOUT_ALGOS) if dropouts is None else dropouts:  # dropouts=True: also for other agents
        from envs.dropouts import SensorDropouts
        env = SensorDropouts(env)  # must wrap the environment directly
    if algo in VARIANT_MIN_GREEN:
        from envs.switch_limits import MinGreen
        env = MinGreen(env, VARIANT_MIN_GREEN[algo])
    if algo == "ppo_stack_fix":
        from envs.reward_fix import BacklogReward, GreenClock
        env = BacklogReward(GreenClock(env))
    if base_algo(algo) == "ppo_stack":
        from envs.frame_stack import FrameStack
        env = FrameStack(env, frame_stack(algo))
    return env


def algo_class(algo: str):
    algo = base_algo(algo)
    if algo in ("ppo", "ppo_stack"):
        from stable_baselines3 import PPO
        return PPO
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    raise ValueError(f"unknown algo {algo!r}, expected one of {ALGOS}")


def provenance() -> dict:
    """What produced a run: code version, package versions, machine. Saved next to every model."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg).split("+")[0]  # "2.15.0+cpu" (Linux) == "2.15.0"
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,  # True = uncommitted code changes
        "versions": versions,
        "machine": platform.node(),
        "python": platform.python_version(),
    }
