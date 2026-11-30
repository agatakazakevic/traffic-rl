"""Look inside the memory: does the LSTM know how long the queues it cannot see are?

With stop-line detectors, a lane reads "full" (1.0) as soon as the queue reaches
past the detector; 7 stopped cars and 30 look the same. If the RecurrentPPO agent
has learned to keep track of hidden queues, the true queue length should be
readable from its memory (the LSTM state), but not from the current detector
readings alone.

Method (a "linear probe"): drive the trained RecurrentPPO agent through traffic
and record, every 5 s, what the agent knew and the TRUE number of stopped cars on
each of the 12 lanes (the simulator knows it, the agent does not). Then fit a
linear regression from each kind of knowledge to the true queues, and measure the
error on held-out episodes. Compared:

  detector at face value   reading x detector capacity, no fitting (what the sensor says)
  current readings         the 29 observation numbers now (what a memoryless agent has)
  last 30 s of readings    the last 6 observations (a cheap, fixed-length memory)
  untrained memory         the LSTM state of an UNTRAINED network fed the same inputs
                           (control: a random network's state also mixes past inputs;
                           the trained one must beat it for training to deserve credit)
  trained memory           the agent's LSTM state

The headline number is the error on "hidden" samples: lanes whose detector reads
full, i.e. where the queue reaches past what the agent can see.

    export LIBSUMO_AS_TRACI=1
    python scripts/probe_memory.py --seed 0 --jobs 5     # all sensing ranges, rppo models of seed 0
    python scripts/probe_memory.py --sensing 50 --seed 0

Needs the trained RecurrentPPO models (scripts/train.py). Writes runs/sweep/probe/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sweep_config as cfg  # noqa: E402

STACK = 6                         # "last 30 s" = 6 decisions of 5 s
VEHICLE_SPACE_M = 7.5             # same as envs/observations.py
FEATURES = ["detector at face value", "current readings", "last 30 s of readings",
            "untrained memory", "trained memory"]


def collect(sensing: str, seed: int, episodes: int) -> dict:
    """Run the trained agent; return per-step observations, LSTM states and true queues."""
    import torch
    from sb3_contrib import RecurrentPPO

    from envs.scenarios import sample_scenario
    from envs.traffic_env import make_env

    torch.set_num_threads(1)
    name = cfg.run_name("rppo", sensing, seed)
    path = os.path.join(cfg.MODEL_DIR, name + ".zip")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: train it first with scripts/train.py")
    model = RecurrentPPO.load(path, device="cpu")
    env = make_env(horizon=cfg.HORIZON, sensing_range=cfg.sensing_range(sensing))
    # same architecture, random weights, never trained: the control
    untrained = RecurrentPPO("MlpLstmPolicy", env, seed=12345, device="cpu",
                             policy_kwargs=dict(lstm_hidden_size=cfg.LSTM_HIDDEN))

    rng = np.random.default_rng(10_000 + seed)  # training-like traffic, but episodes never used in training
    data = {"episode": [], "obs": [], "trained": [], "untrained": [], "queue": []}
    for ep in range(episodes):
        obs, info = env.reset(options={"scenario": sample_scenario(rng, split="train", horizon=cfg.HORIZON)})
        ts = env.unwrapped.traffic_signals[env.unwrapped.ts_ids[0]]
        s_tr = s_un = None
        start, done = True, False
        while not done:
            true_queue = [env.sumo.lane.getLastStepHaltingNumber(lane) for lane in ts.lanes]
            action, s_tr = model.predict(obs, state=s_tr, episode_start=np.array([start]), deterministic=True)
            _, s_un = untrained.predict(obs, state=s_un, episode_start=np.array([start]), deterministic=True)
            data["episode"].append(ep)
            data["obs"].append(np.array(obs, dtype=np.float32))
            data["trained"].append(np.concatenate([s_tr[0].ravel(), s_tr[1].ravel()]))   # hidden + cell state
            data["untrained"].append(np.concatenate([s_un[0].ravel(), s_un[1].ravel()]))
            data["queue"].append(true_queue)
            start = False
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
    lane_length = float(np.mean(list(ts.lanes_length.values())))
    n_phase = ts.num_green_phases
    env.close()
    out = {k: np.array(v) for k, v in data.items()}
    out["n_phase"], out["lane_length"] = n_phase, lane_length
    return out


def stacked(obs: np.ndarray, episode: np.ndarray, k: int) -> np.ndarray:
    """Concatenate each observation with the k-1 before it (repeating the first at episode start)."""
    idx = np.arange(len(obs))
    starts = np.r_[0, np.where(np.diff(episode) != 0)[0] + 1]
    first = starts[np.searchsorted(starts, idx, side="right") - 1]  # first step of each sample's episode
    # never reach back into the previous episode
    return np.concatenate([obs[np.maximum(idx - lag, first)] for lag in range(k)], axis=1)


def ridge_fit_predict(Xtr, Ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (Ytr - ym))
    return B @ W + ym


def probe(sensing: str, seed: int, episodes: int) -> dict:
    d = collect(sensing, seed, episodes)
    ep, obs, Y = d["episode"], d["obs"], d["queue"].astype(float)
    n_lanes = Y.shape[1]
    q0 = d["n_phase"] + 1 + n_lanes                       # start of the per-lane "queue" readings
    reading = obs[:, q0:q0 + n_lanes]
    rng_m = d["lane_length"] if sensing == "full" else float(sensing)
    capacity = max(1.0, rng_m / VEHICLE_SPACE_M)          # cars that fit in the sensed zone
    hidden = reading >= 0.999                             # detector full: queue may reach past it

    feats = {
        "current readings": obs,
        "last 30 s of readings": stacked(obs, ep, STACK),
        "untrained memory": d["untrained"],
        "trained memory": d["trained"],
    }
    # split by episode (neighbouring steps are near-identical, so a random split would leak)
    test_eps = set(range(episodes - max(1, episodes // 4), episodes))
    te = np.isin(ep, list(test_eps))
    tr = ~te
    val_eps = set(sorted(set(ep[tr]))[-max(1, len(set(ep[tr])) // 4):])
    va = np.isin(ep, list(val_eps)) & tr
    fit = tr & ~va

    res = {"sensing": sensing, "seed": seed, "episodes": episodes, "test_samples": int(te.sum()) * n_lanes,
           "hidden_share_pct": float(100 * hidden[te].mean()),
           "mean_true_queue_hidden": float(Y[te][hidden[te]].mean()) if hidden[te].any() else None,
           "mae_all": {}, "mae_hidden": {}}

    def score(name, pred):
        err = np.abs(pred - Y[te])
        res["mae_all"][name] = float(err.mean())
        res["mae_hidden"][name] = float(err[hidden[te]].mean()) if hidden[te].any() else None

    score("detector at face value", reading[te] * capacity)
    for name, X in feats.items():
        alphas = [0.1, 1, 10, 100, 1000]
        val_err = [np.abs(ridge_fit_predict(X[fit], Y[fit], X[va], a) - Y[va]).mean() for a in alphas]
        best = alphas[int(np.argmin(val_err))]
        score(name, ridge_fit_predict(X[tr], Y[tr], X[te], best))
    return res


def plot(results: list[dict], seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = sorted(results, key=lambda r: float("inf") if r["sensing"] == "full" else float(r["sensing"]))
    colors = ["#bab0ac", "#9ecae9", "#4c78a8", "#d6c0a6", "#f58518"]
    fig, ax = plt.subplots(figsize=(1.9 * len(results) + 2, 3.8))
    w = 0.16
    x = np.arange(len(results))
    for k, (name, c) in enumerate(zip(FEATURES, colors)):
        vals = [r["mae_hidden"][name] if r["mae_hidden"][name] is not None else np.nan for r in results]
        ax.bar(x + (k - 2) * w, vals, w, label=name, color=c)
    ax.set_xticks(x, [f"{r['sensing']} m\n({r['hidden_share_pct']:.2f}% hidden)" if r["sensing"] != "full"
                      else "full lane" for r in results])
    ax.set_ylabel("error in true queue (cars)")
    ax.set_title("How well can the true queue be read from what the agent knows?\n"
                 "lanes whose detector reads full; lower = knows more (held-out episodes)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(cfg.PROBE_DIR, f"probe_s{seed}.png")
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensing", nargs="+", default=cfg.SENSING)
    ap.add_argument("--seed", type=int, default=0, help="training seed of the rppo models to probe")
    ap.add_argument("--episodes", type=int, default=16, help="episodes to record (a quarter is held out)")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()

    os.makedirs(cfg.PROBE_DIR, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        results = list(pool.map(probe, a.sensing, [a.seed] * len(a.sensing), [a.episodes] * len(a.sensing)))
    with open(os.path.join(cfg.PROBE_DIR, f"probe_s{a.seed}.json"), "w") as f:
        json.dump(results, f, indent=1)

    for r in results:
        print(f"\nsensing {r['sensing']}: detector reads full on {r['hidden_share_pct']:.0f}% of lane-steps"
              + (f" (true queue there: {r['mean_true_queue_hidden']:.1f} cars on average)"
                 if r["mean_true_queue_hidden"] is not None else ""))
        print(f"  {'knowledge':24s} {'error, all lanes':>16s} {'error, hidden':>14s}   (cars, held-out episodes)")
        for name in FEATURES:
            h = r["mae_hidden"][name]
            print(f"  {name:24s} {r['mae_all'][name]:16.2f} {('-' if h is None else f'{h:.2f}'):>14s}")
    plot(results, a.seed)


if __name__ == "__main__":
    main()
