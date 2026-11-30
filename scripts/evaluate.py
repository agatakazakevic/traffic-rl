"""Evaluate every trained sweep model, plus fixed-time, on the same test scenarios.

Run this on ONE laptop after collecting everyone's runs/sweep/models/ files, so
every model faces exactly the same test:

    export LIBSUMO_AS_TRACI=1
    python scripts/evaluate.py --jobs 8           # evaluate everything not yet evaluated
    python scripts/evaluate.py --report-only      # just redo the tables and plots

Test scenarios: envs.scenarios.eval_suite(), i.e. surge and flip (seen in training)
and lane closure and sensor failure (never seen), 5 traffic seeds each.

Writes to runs/sweep/:
    eval/<model>.json      per-episode results of one model (cached; redone when the model,
                           the code in envs/ or the test seeds change; --force to redo all)
    results.csv            one row per (controller, test episode)
    summary.csv            averaged per (disruption, algo, sensing)
    sweep.png              mean queue vs sensing range, per disruption
    learning_curves.png    training reward per sensing range (did training converge?)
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

METRICS = ["mean_queue", "mean_wait_s", "throughput", "recovery_s", "reaction_s", "forced_switches",
           "max_pending", "teleports", "queue_before", "queue_after"]


def fingerprint(name: str) -> str:
    """Changes when the model file, the environment/metrics code or the network changes."""
    files = sorted(glob.glob(os.path.join(cfg.ROOT, "envs", "*.py")))
    files += [os.path.join(cfg.ROOT, "nets", "single-4way", "intersection.net.xml"),
              os.path.abspath(__file__), os.path.join(cfg.ROOT, "scripts", "sweep_config.py")]
    if name != "fixed_time":
        files.append(os.path.join(cfg.MODEL_DIR, name + ".zip"))
    h = hashlib.sha256()
    for path in files:
        if os.path.exists(path):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def evaluate_one(name: str, eval_seeds: list[int]) -> str:
    """Evaluate one model (or 'fixed_time') on the whole eval suite; write eval/<name>.json."""
    import torch

    from envs.metrics import summarize
    from envs.scenarios import eval_suite
    from envs.traffic_env import make_env

    torch.set_num_threads(1)
    fp = fingerprint(name)
    if name == "fixed_time":
        meta, model = {"algo": "fixed_time", "sensing": "-", "seed": None}, None
    else:
        with open(os.path.join(cfg.MODEL_DIR, name + ".json")) as f:
            meta = json.load(f)
        model = cfg.algo_class(meta["algo"]).load(os.path.join(cfg.MODEL_DIR, name + ".zip"), device="cpu")

    env = make_env(horizon=cfg.HORIZON, fixed_ts=model is None,
                   sensing_range=None if model is None else cfg.sensing_range(meta["sensing"]))
    rows = []
    for disruption, scenarios in eval_suite(seeds=tuple(eval_seeds), horizon=cfg.HORIZON).items():
        for sc in scenarios:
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
            s = summarize(info["history"], info["scenario"])
            rows.append({"controller": name, "algo": meta["algo"], "sensing": meta["sensing"],
                         "train_seed": meta["seed"], "disruption": disruption, "eval_seed": sc.seed,
                         **{m: s[m] for m in METRICS}})
    env.close()
    os.makedirs(cfg.EVAL_DIR, exist_ok=True)
    with open(os.path.join(cfg.EVAL_DIR, name + ".json"), "w") as f:
        json.dump({"eval_seeds": eval_seeds, "fingerprint": fp, "rows": rows}, f, indent=1)
    return name


def check_provenance(metas: list[dict]) -> None:
    """Warn if models were trained with different code or package versions."""
    commits = {m.get("git_commit") for m in metas}
    dirty = [m["name"] for m in metas if m.get("git_dirty")]
    versions = {json.dumps(m.get("versions"), sort_keys=True) for m in metas}
    steps = {m.get("steps") for m in metas}
    if len(commits) > 1:
        print(f"WARNING: models come from {len(commits)} different git commits: {sorted(map(str, commits))}")
    if dirty:
        print(f"WARNING: {len(dirty)} models were trained with uncommitted code changes, e.g. {dirty[0]}")
    if len(versions) > 1:
        print("WARNING: models were trained with different package versions:")
        for v in versions:
            print("   ", v)
    if len(steps) > 1:
        print(f"WARNING: models were trained for different numbers of steps: {sorted(steps)}")


def sensing_key(s: str) -> float:
    return float("inf") if s == "full" else float(s)


def report() -> None:
    rows = []
    for path in sorted(glob.glob(os.path.join(cfg.EVAL_DIR, "*.json"))):
        with open(path) as f:
            cached = json.load(f)
        name = os.path.basename(path)[:-5]
        if cached.get("fingerprint") != fingerprint(name):
            print(f"WARNING: results for {name} are out of date; rerun without --report-only")
        rows += cached["rows"]
    if not rows:
        raise SystemExit("no evaluation results yet")

    with open(os.path.join(cfg.SWEEP_DIR, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # average over test episodes per trained model first, then mean +- std over training seeds
    disruptions = list(dict.fromkeys(r["disruption"] for r in rows))
    groups: dict[tuple, dict] = {}
    for r in rows:
        g = groups.setdefault((r["disruption"], r["algo"], r["sensing"]), {})
        g.setdefault(r["train_seed"], []).append(r)

    summary = []
    for (dis, algo, sensing), by_seed in groups.items():
        per_seed = {m: [np.mean([r[m] for r in rs]) for rs in by_seed.values()]
                    for m in ("mean_queue", "mean_wait_s", "throughput")}
        eps = [r for rs in by_seed.values() for r in rs]
        rec = [r["recovery_s"] for r in eps if r["recovery_s"] is not None]
        rea = [r["reaction_s"] for r in eps if r["reaction_s"] is not None]
        summary.append({
            "disruption": dis, "algo": algo, "sensing": sensing, "train_seeds": len(by_seed), "episodes": len(eps),
            "queue_mean": np.mean(per_seed["mean_queue"]), "queue_std": np.std(per_seed["mean_queue"]),
            "wait_mean": np.mean(per_seed["mean_wait_s"]), "wait_std": np.std(per_seed["mean_wait_s"]),
            "throughput": np.mean(per_seed["throughput"]),
            "recovered_pct": 100 * len(rec) / len(eps), "recovery_median_s": np.median(rec) if rec else None,
            "reacted_pct": 100 * len(rea) / len(eps), "reaction_median_s": np.median(rea) if rea else None,
        })
    order = {"fixed_time": 0, "ppo": 1, "rppo": 2}
    summary.sort(key=lambda s: (disruptions.index(s["disruption"]), order.get(s["algo"], 9),
                                sensing_key(s["sensing"]) if s["sensing"] != "-" else -1))
    with open(os.path.join(cfg.SWEEP_DIR, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    for dis in disruptions:
        print(f"\n{dis}")
        print(f"  {'controller':10s} {'sensing':>7s} {'seeds':>5s} {'queue':>13s} {'wait (s)':>13s} "
              f"{'recovered':>9s} {'median':>6s} {'reacted':>7s} {'median':>6s}")
        for s in summary:
            if s["disruption"] != dis:
                continue
            print(f"  {s['algo']:10s} {s['sensing']:>7s} {s['train_seeds']:>5d} "
                  f"{s['queue_mean']:6.1f} ± {s['queue_std']:4.1f} {s['wait_mean']:6.1f} ± {s['wait_std']:4.1f} "
                  f"{s['recovered_pct']:8.0f}% {fmt(s['recovery_median_s'], '5.0f')}s "
                  f"{s['reacted_pct']:6.0f}% {fmt(s['reaction_median_s'], '5.0f')}s")
    print("\n± = std over training seeds. recovered / reacted = share of test episodes where it happened;"
          "\nmedian = over those episodes only. Reaction times include a variable detection lag (envs/metrics.py).")

    plot_sweep(summary, disruptions)
    plot_learning_curves()


def plot_sweep(summary: list[dict], disruptions: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"ppo": "#4c78a8", "rppo": "#f58518"}
    labels = {"ppo": "PPO (no memory)", "rppo": "RecurrentPPO (memory)"}
    fig, axes = plt.subplots(1, len(disruptions), figsize=(4.2 * len(disruptions), 3.8), squeeze=False)
    for ax, dis in zip(axes[0], disruptions):
        rows = [s for s in summary if s["disruption"] == dis]
        sens = sorted({s["sensing"] for s in rows if s["algo"] != "fixed_time"}, key=sensing_key)
        x = np.arange(len(sens))
        for algo in ("ppo", "rppo"):
            pts = {s["sensing"]: s for s in rows if s["algo"] == algo}
            xs = [i for i, se in enumerate(sens) if se in pts]
            if xs:
                ax.errorbar(xs, [pts[sens[i]]["queue_mean"] for i in xs], yerr=[pts[sens[i]]["queue_std"] for i in xs],
                            marker="o", capsize=3, color=colors[algo], label=labels[algo])
        fixed = [s for s in rows if s["algo"] == "fixed_time"]
        if fixed:
            ax.axhline(fixed[0]["queue_mean"], ls="--", color="#9aa0a6", label="fixed-time")
        ax.set_xticks(x, [f"{s} m" if s != "full" else "full lane" for s in sens])
        unseen = dis in ("lane_closure", "sensor_failure")
        ax.set_title(dis.replace("_", " ") + (" (unseen)" if unseen else ""))
        ax.set_xlabel("what the controller can see")
    axes[0][0].set_ylabel("mean queue (stopped vehicles)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Does memory make up for limited sensing? (lower is better, bars = std over training seeds)")
    fig.tight_layout()
    path = os.path.join(cfg.SWEEP_DIR, "sweep.png")
    fig.savefig(path, dpi=130)
    print(f"\nsaved {path}")


def plot_learning_curves() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = glob.glob(os.path.join(cfg.MODEL_DIR, "*.monitor.csv"))
    if not files:
        return
    curves: dict[tuple, list] = {}
    for f in files:
        algo, sensing, _ = os.path.basename(f).replace(".monitor.csv", "").rsplit("_", 2)
        data = np.genfromtxt(f, delimiter=",", skip_header=2)  # columns: reward, length, time
        if data.ndim == 1 and data.size:
            data = data[None, :]
        if data.size:
            curves.setdefault((algo, sensing), []).append((np.cumsum(data[:, 1]), data[:, 0]))
    sens = sorted({s for _, s in curves}, key=sensing_key)
    fig, axes = plt.subplots(1, len(sens), figsize=(3.6 * len(sens), 3.2), sharey=True, squeeze=False)
    colors = {"ppo": "#4c78a8", "rppo": "#f58518"}
    for ax, s in zip(axes[0], sens):
        for algo in ("ppo", "rppo"):
            for k, (steps, reward) in enumerate(curves.get((algo, s), [])):
                kk = min(10, len(reward))
                smooth = np.convolve(reward, np.ones(kk) / kk, mode="valid")
                ax.plot(steps[kk - 1:], smooth, color=colors[algo], alpha=0.7, lw=1,
                        label=algo if k == 0 else None)
        ax.set_title(f"{s} m" if s != "full" else "full lane")
        from matplotlib.ticker import FuncFormatter, MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value / 1000:.0f}k"))
        ax.set_xlabel("training steps")
    axes[0][0].set_ylabel("episode reward (higher is better)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Training episode rewards (10-episode moving average; one line per seed)")
    fig.tight_layout()
    path = os.path.join(cfg.SWEEP_DIR, "learning_curves.png")
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1, help="models to evaluate in parallel (one core each)")
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    ap.add_argument("--force", action="store_true", help="re-evaluate models that already have results")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    if not a.report_only:
        metas = []
        for p in sorted(glob.glob(os.path.join(cfg.MODEL_DIR, "*.json"))):
            if os.path.exists(p[:-5] + ".zip"):
                with open(p) as f:
                    metas.append(json.load(f))
        if not metas:
            print(f"no trained models in {cfg.MODEL_DIR}; evaluating fixed-time only")
        if metas:
            check_provenance(metas)

        def needs_eval(name):
            path = os.path.join(cfg.EVAL_DIR, name + ".json")
            if a.force or not os.path.exists(path):
                return True
            with open(path) as f:
                cached = json.load(f)
            return cached["eval_seeds"] != a.eval_seeds or cached.get("fingerprint") != fingerprint(name)

        todo = [n for n in ["fixed_time"] + [m["name"] for m in metas] if needs_eval(n)]
        print(f"{len(metas)} trained models found; evaluating {len(todo)} controllers "
              f"({len(a.eval_seeds)} test episodes per disruption), {a.jobs} at a time")
        # a fresh process per model: libsumo allows only one simulation per process
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            futures = [pool.submit(evaluate_one, n, a.eval_seeds) for n in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                print(f"  [{k}/{len(todo)}] {fut.result()}", flush=True)
    report()


if __name__ == "__main__":
    main()
