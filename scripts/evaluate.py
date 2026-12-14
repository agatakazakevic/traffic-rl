"""Evaluate every trained sweep model, plus fixed-time, on the same test scenarios.

Run this on ONE laptop after collecting everyone's runs/sweep/models/ files, so
every model faces exactly the same test:

    export LIBSUMO_AS_TRACI=1
    python scripts/evaluate.py --jobs 8           # evaluate everything not yet evaluated
    python scripts/evaluate.py --report-only      # just redo the tables and plots
    python scripts/evaluate.py --progress --jobs 8   # was training long enough?

Controllers: every trained model, plus two baselines without learning: "fixed_time"
(one timing plan, ignores the sensors) and "actuated_<range>" (scripts/actuated.py: extends
the green while the detectors see traffic, with the same detector range as the agents;
settings tuned per range by scripts/tune_actuated.py, which must be run first).

Test scenarios: envs.scenarios.eval_suite(), i.e. surge and flip (seen in training),
lane closure and sensor failure (never seen), and undisrupted controls, 5 traffic
seeds each. The headline number is the BACKLOG: stopped cars plus cars waiting to
enter the network. The queue alone stops growing once the road is full.

--progress evaluates the checkpoints saved during training on separate validation
episodes (envs.scenarios.validation_suite()) and plots backlog against training steps.

Writes to runs/sweep/:
    eval/<model>.json      per-episode results of one model (cached; redone when the model,
                           the code in envs/ or the test seeds change; --force to redo all)
    results.csv            one row per (controller, test episode)
    summary.csv            averaged per (disruption, algo, sensing)
    sweep.png              mean backlog vs sensing range, per disruption
    progress/<model>.json, progress.csv, progress.png   (--progress)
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

ACTUATED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "actuated.py")
BASELINES = ["fixed_time"] + [f"actuated_{s}" for s in cfg.SENSING]


ALGO_ORDER = {"fixed_time": 0, "actuated": 1, "ppo": 2, "ppo_stack": 3, "ppo_stack_2min": 4,
              "ppo_stack_5min": 5, "ppo_stack_fix": 6, "rppo": 7,
              "ppo_mg15": 8, "ppo_stack_mg15": 9, "rppo_mg15": 10,
              "ppo_mg15_plt": 11, "ppo_stack_mg15_plt": 12, "ppo_stack_2min_mg15_plt": 13, "rppo_mg15_plt": 14,
              "ppo_mg15_drop": 15, "ppo_stack_mg15_drop": 16, "rppo_mg15_drop": 17,
              "ppo_long": 18, "ppo_stack_long": 19, "rppo_long": 20}
ALGO_COLORS = {"ppo": "#4c78a8", "rppo": "#f58518", "ppo_stack": "#54a24b", "actuated": "#6b6b6b",
               "ppo_stack_fix": "#b279a2", "ppo_stack_2min": "#2e8b57", "ppo_stack_5min": "#1b5e3b",
               "ppo_stack_mg15": "#e45756", "ppo_mg15": "#9ecae9", "rppo_mg15": "#ffbf79",
               "ppo_mg15_plt": "#4c78a8", "ppo_stack_mg15_plt": "#54a24b",
               "ppo_stack_2min_mg15_plt": "#1b5e3b", "rppo_mg15_plt": "#f58518",
               "ppo_mg15_drop": "#4c78a8", "ppo_stack_mg15_drop": "#54a24b", "rppo_mg15_drop": "#f58518",
               "ppo_long": "#1f3b5c", "ppo_stack_long": "#24572a", "rppo_long": "#a34f0b"}
ALGO_LABELS = {"ppo": "PPO (no memory)", "ppo_stack": "PPO + last 30 s", "rppo": "RecurrentPPO (memory)",
               "actuated": "actuated (no learning)", "ppo_stack_fix": "PPO + last 30 s, backlog reward + clock",
               "ppo_stack_2min": "PPO + last 2 min", "ppo_stack_5min": "PPO + last 5 min",
               "ppo_stack_mg15": "PPO + last 30 s, min green 15 s",
               "ppo_mg15": "PPO (no memory), min green 15 s", "rppo_mg15": "RecurrentPPO, min green 15 s",
               "ppo_mg15_plt": "PPO (no memory), platoons", "ppo_stack_mg15_plt": "PPO + last 30 s, platoons",
               "ppo_stack_2min_mg15_plt": "PPO + last 2 min, platoons", "rppo_mg15_plt": "RecurrentPPO, platoons",
               "ppo_mg15_drop": "PPO (no memory), flickering sensors", "ppo_stack_mg15_drop": "PPO + last 30 s, flickering sensors",
               "rppo_mg15_drop": "RecurrentPPO, flickering sensors",
               "ppo_long": "PPO (no memory), trained longer", "ppo_stack_long": "PPO + last 30 s, trained longer",
               "rppo_long": "RecurrentPPO, trained longer"}


def is_baseline(name: str) -> bool:
    return name in BASELINES


METRICS = ["mean_backlog", "mean_queue", "mean_pending", "throughput", "teleports", "recovery_s", "reaction_s", "forced_switches"]


def fingerprint(*model_paths: str) -> str:
    """Changes when a model file, the environment/metrics code or the network changes.

    envs/frame_stack.py only counts for frame-stacked models and envs/reward_fix.py only
    for ppo_stack_fix models, so adding them left the results of the other agents valid.
    """
    optional = {os.path.join(cfg.ROOT, "envs", "frame_stack.py"): lambda n: n.startswith("ppo_stack_"),
                os.path.join(cfg.ROOT, "envs", "reward_fix.py"): lambda n: n.startswith("ppo_stack_fix_"),
                os.path.join(cfg.ROOT, "envs", "switch_limits.py"): lambda n: "mg15_" in n,
                os.path.join(cfg.ROOT, "envs", "platoons.py"): lambda n: "_plt_" in n,
                os.path.join(cfg.ROOT, "envs", "dropouts.py"): lambda n: "_drop_" in n}
    names = [os.path.basename(p) for p in model_paths]
    used = {f for f, uses in optional.items() if any(uses(n) for n in names)}
    files = sorted(f for f in glob.glob(os.path.join(cfg.ROOT, "envs", "*.py")) if f not in optional or f in used)
    files += [os.path.join(cfg.ROOT, "nets", "single-4way", "intersection.net.xml"), *model_paths]
    h = hashlib.sha256()
    for path in files:
        if os.path.exists(path):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def model_path(name: str) -> str:
    return os.path.join(cfg.MODEL_DIR, name + ".zip")


def test_fingerprint(name: str) -> str:
    if name == "fixed_time":
        return fingerprint()
    if name.startswith("actuated_"):
        # redone when the controller code or its tuned settings change
        from actuated import tuning_path
        return fingerprint(ACTUATED_FILE, tuning_path(cfg.SWEEP_DIR))
    return fingerprint(model_path(name))


def read_meta(name: str) -> dict:
    if name == "fixed_time":
        return {"algo": "fixed_time", "sensing": "-", "seed": None}
    if name.startswith("actuated_"):
        return {"algo": "actuated", "sensing": name[len("actuated_"):], "seed": None}
    with open(os.path.join(cfg.MODEL_DIR, name + ".json")) as f:
        return json.load(f)


def run_suite(env, model, suite: dict) -> list[dict]:
    """Play every scenario of a suite with one controller (model=None: fixed-time)."""
    from envs.metrics import summarize

    rows = []
    for case, scenarios in suite.items():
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
            rows.append({"disruption": case, "eval_seed": sc.seed, **{m: s[m] for m in METRICS}})
    return rows


def make_eval_env(meta: dict):
    fixed = meta["algo"] == "fixed_time"
    return cfg.make_agent_env(meta["algo"], horizon=cfg.HORIZON, fixed_ts=fixed,
                              sensing_range=None if fixed else cfg.sensing_range(meta["sensing"]))


def evaluate_one(name: str, eval_seeds: list[int]) -> str:
    """Evaluate one model (or 'fixed_time') on the whole test suite; write eval/<name>.json."""
    import torch

    from envs.scenarios import eval_suite

    torch.set_num_threads(1)
    fp, meta = test_fingerprint(name), read_meta(name)
    env = make_eval_env(meta)
    if name == "fixed_time":
        model = None
    elif meta["algo"] == "actuated":
        from actuated import ActuatedController, load_tuned
        model = ActuatedController(env, **load_tuned(cfg.SWEEP_DIR, meta["sensing"]))
    else:
        model = cfg.algo_class(meta["algo"]).load(model_path(name), device="cpu")
    rows = [{"controller": name, "algo": meta["algo"], "sensing": meta["sensing"], "train_seed": meta["seed"], **r}
            for r in run_suite(env, model, eval_suite(seeds=tuple(eval_seeds), horizon=cfg.HORIZON))]
    env.close()
    os.makedirs(cfg.EVAL_DIR, exist_ok=True)
    with open(os.path.join(cfg.EVAL_DIR, name + ".json"), "w") as f:
        json.dump({"eval_seeds": eval_seeds, "fingerprint": fp, "rows": rows}, f, indent=1)
    return name


def progress_files(name: str) -> dict[int, str]:
    """{training steps: model file}: all checkpoints plus the final model."""
    if is_baseline(name):
        return {}
    return {**cfg.checkpoints(name), read_meta(name)["steps"]: model_path(name)}


def progress_one(name: str, val_seeds: list[int]) -> str:
    """Evaluate all checkpoints of one run on the validation suite; write progress/<name>.json."""
    import torch

    from envs.scenarios import validation_suite

    torch.set_num_threads(1)
    meta, files = read_meta(name), progress_files(name)
    fp = fingerprint(*files.values())
    suite = validation_suite(seeds=tuple(val_seeds), horizon=cfg.HORIZON)
    env = make_eval_env(meta)
    base = {"controller": name, "algo": meta["algo"], "sensing": meta["sensing"], "train_seed": meta["seed"]}
    if name == "fixed_time":
        rows = [{**base, "steps": 0, **r} for r in run_suite(env, None, suite)]
    else:
        rows = []
        for steps, path in files.items():
            model = cfg.algo_class(meta["algo"]).load(path, device="cpu")
            rows += [{**base, "steps": steps, **r} for r in run_suite(env, model, suite)]
    env.close()
    os.makedirs(cfg.PROGRESS_DIR, exist_ok=True)
    with open(os.path.join(cfg.PROGRESS_DIR, name + ".json"), "w") as f:
        json.dump({"eval_seeds": val_seeds, "fingerprint": fp, "rows": rows}, f, indent=1)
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
        if not is_baseline(name) and not os.path.exists(model_path(name)):
            print(f"WARNING: ignoring results for {name}: its model is no longer in {cfg.MODEL_DIR}")
            continue
        if cached.get("fingerprint") != test_fingerprint(name):
            raise SystemExit(f"results for {name} are out of date; rerun without --report-only")
        rows += cached["rows"]
    if not rows:
        raise SystemExit("no evaluation results yet")

    with open(os.path.join(cfg.SWEEP_DIR, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    from envs.scenarios import EVAL_CONTROLS

    backlog = {(r["controller"], r["disruption"], r["eval_seed"]): r["mean_backlog"] for r in rows}

    def std(values):  # sample std over training seeds; undefined for a single seed
        return float(np.std(values, ddof=1)) if len(values) > 1 else None

    # average over test episodes per trained model first, then mean +- std over training seeds
    disruptions = list(dict.fromkeys(r["disruption"] for r in rows))
    groups: dict[tuple, dict] = {}
    for r in rows:
        g = groups.setdefault((r["disruption"], r["algo"], r["sensing"]), {})
        g.setdefault(r["train_seed"], []).append(r)

    summary = []
    for (dis, algo, sensing), by_seed in groups.items():
        per_seed = {m: [np.mean([r[m] for r in rs]) for rs in by_seed.values()]
                    for m in ("mean_backlog", "mean_queue", "mean_pending", "throughput", "forced_switches", "teleports")}
        eps = [r for rs in by_seed.values() for r in rs]
        rec = [r["recovery_s"] for r in eps if r["recovery_s"] is not None]
        rea = [r["reaction_s"] for r in eps if r["reaction_s"] is not None]
        ctrl = EVAL_CONTROLS.get(dis)  # same controller, same traffic seed, no disruption
        extra = [r["mean_backlog"] - backlog[(r["controller"], ctrl, r["eval_seed"])] for r in eps] if ctrl else []
        summary.append({
            "disruption": dis, "algo": algo, "sensing": sensing, "train_seeds": len(by_seed), "episodes": len(eps),
            "backlog_mean": np.mean(per_seed["mean_backlog"]), "backlog_std": std(per_seed["mean_backlog"]),
            "backlog_vs_no_disruption": np.mean(extra) if extra else None,
            "queue_mean": np.mean(per_seed["mean_queue"]), "pending_mean": np.mean(per_seed["mean_pending"]),
            "throughput": np.mean(per_seed["throughput"]), "forced_switches": np.mean(per_seed["forced_switches"]),
            "teleports": np.mean(per_seed["teleports"]),
            "recovered_pct": 100 * len(rec) / len(eps), "recovery_median_s": np.median(rec) if rec else None,
            "reacted_pct": 100 * len(rea) / len(eps), "reaction_median_s": np.median(rea) if rea else None,
        })
    order = ALGO_ORDER
    summary.sort(key=lambda s: (disruptions.index(s["disruption"]), order.get(s["algo"], 9),
                                sensing_key(s["sensing"]) if s["sensing"] != "-" else -1))
    with open(os.path.join(cfg.SWEEP_DIR, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    for dis in disruptions:
        print(f"\n{dis}" + (f"  (control: {EVAL_CONTROLS[dis]})" if dis in EVAL_CONTROLS else "  (control, no disruption)"))
        print(f"  {'controller':15s} {'sensing':>7s} {'seeds':>5s} {'backlog':>14s} {'vs ctrl':>8s} {'queue':>6s} "
              f"{'pending':>7s} {'served':>6s} {'recovered':>9s} {'median':>6s} {'reacted':>7s} {'median':>6s}")
        for s in summary:
            if s["disruption"] != dis:
                continue
            print(f"  {s['algo']:15s} {s['sensing']:>7s} {s['train_seeds']:>5d} "
                  f"{s['backlog_mean']:7.1f} ± {fmt(s['backlog_std'], '4.1f'):>4s} "
                  f"{fmt(s['backlog_vs_no_disruption'], '+8.1f'):>8s} {s['queue_mean']:6.1f} {s['pending_mean']:7.1f} "
                  f"{s['throughput']:6.0f} "
                  f"{s['recovered_pct']:8.0f}% {fmt(s['recovery_median_s'], '5.0f'):>5s}s "
                  f"{s['reacted_pct']:6.0f}% {fmt(s['reaction_median_s'], '5.0f'):>5s}s")
    print("\nbacklog = queue (stopped cars) + pending (cars waiting to enter). vs ctrl = extra backlog compared with the"
          "\nsame controller and traffic without the disruption. ± = sample std over training seeds (- = one seed)."
          "\nrecovered / reacted = share of test episodes where it happened; median = over those only. Recovery time"
          "\nlooks at the queue only. Reaction times include a variable detection lag (envs/metrics.py).")

    plot_sweep(summary, [d for d in disruptions if d in EVAL_CONTROLS])


def plot_sweep(summary: list[dict], disruptions: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, labels = ALGO_COLORS, ALGO_LABELS
    fig, axes = plt.subplots(1, len(disruptions), figsize=(4.2 * len(disruptions), 3.8), squeeze=False)
    for ax, dis in zip(axes[0], disruptions):
        rows = [s for s in summary if s["disruption"] == dis]
        sens = sorted({s["sensing"] for s in rows if s["algo"] != "fixed_time"}, key=sensing_key)
        x = np.arange(len(sens))
        for algo in [a for a in ALGO_ORDER if a != "fixed_time" and any(s["algo"] == a for s in rows)]:
            pts = {s["sensing"]: s for s in rows if s["algo"] == algo}
            xs = [i for i, se in enumerate(sens) if se in pts]
            if xs:
                ax.errorbar(xs, [pts[sens[i]]["backlog_mean"] for i in xs],
                            yerr=[pts[sens[i]]["backlog_std"] or 0 for i in xs],
                            marker="s" if algo == "actuated" else "o", ls=":" if algo == "actuated" else "-",
                            capsize=3, color=colors[algo], label=labels[algo])
        fixed = [s for s in rows if s["algo"] == "fixed_time"]
        if fixed:
            ax.axhline(fixed[0]["backlog_mean"], ls="--", color="#9aa0a6", label="fixed-time")
        ax.set_xticks(x, [f"{s} m" if s != "full" else "full lane" for s in sens])
        unseen = dis in ("lane_closure", "sensor_failure")
        ax.set_title(dis.replace("_", " ") + (" (unseen)" if unseen else ""))
        ax.set_xlabel("what the controller can see")
    axes[0][0].set_ylabel("mean backlog (stopped + waiting to enter)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Does memory make up for limited sensing? (lower is better, bars = std over training seeds)")
    fig.tight_layout()
    path = os.path.join(cfg.SWEEP_DIR, "sweep.png")
    fig.savefig(path, dpi=130)
    print(f"\nsaved {path}")


def progress_report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for path in sorted(glob.glob(os.path.join(cfg.PROGRESS_DIR, "*.json"))):
        name = os.path.basename(path)[:-5]
        if not is_baseline(name) and not os.path.exists(model_path(name)):
            continue
        with open(path) as f:
            cached = json.load(f)
        if cached["fingerprint"] != fingerprint(*progress_files(name).values()):
            raise SystemExit(f"progress results for {name} are out of date; rerun without --report-only")
        rows += cached["rows"]
    if not rows:
        raise SystemExit("no progress results yet")
    with open(os.path.join(cfg.SWEEP_DIR, "progress.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # mean over validation episodes per (case, algo, sensing, training seed, steps)
    acc: dict[tuple, list] = {}
    for r in rows:
        acc.setdefault((r["disruption"], r["algo"], r["sensing"], r["train_seed"], r["steps"]), []).append(
            r["mean_backlog"])
    val = {k: float(np.mean(v)) for k, v in acc.items()}
    cases = list(dict.fromkeys(r["disruption"] for r in rows))
    sens = sorted({k[2] for k in val if k[1] != "fixed_time"}, key=sensing_key)
    fixed = {c: val[(c, "fixed_time", "-", None, 0)] for c in cases if (c, "fixed_time", "-", None, 0) in val}
    if not sens:
        raise SystemExit("no trained models to report on")

    colors = ALGO_COLORS
    fig, axes = plt.subplots(len(cases), len(sens), figsize=(3.4 * len(sens), 2.9 * len(cases)),
                             sharex=True, sharey="row", squeeze=False)
    for i, case in enumerate(cases):
        print(f"\n{case}: validation backlog by training steps, mean over training seeds"
              + (f" (fixed-time {fixed[case]:.1f})" if case in fixed else ""))
        for j, s in enumerate(sens):
            ax = axes[i][j]
            for algo in [a for a in ALGO_ORDER if a not in ("fixed_time", "actuated")]:
                by_steps: dict[int, list] = {}
                for seed in sorted({k[3] for k in val if k[:3] == (case, algo, s)}):
                    pts = sorted((k[4], v) for k, v in val.items() if k[:4] == (case, algo, s, seed))
                    ax.plot(*zip(*pts), color=colors[algo], alpha=0.3, lw=1)
                    for st, v in pts:
                        by_steps.setdefault(st, []).append(v)
                if by_steps:
                    xs = sorted(by_steps)
                    ys = [np.mean(by_steps[x]) for x in xs]
                    ax.plot(xs, ys, color=colors[algo], marker="o", ms=3, label=algo)
                    print(f"  {algo:5s}{s:>5s}  " + "  ".join(f"{x / 1000:g}k:{y:.0f}" for x, y in zip(xs, ys)))
            if case in fixed:
                ax.axhline(fixed[case], ls="--", color="#9aa0a6", label="fixed-time")
            if i == 0:
                ax.set_title(f"{s} m" if s != "full" else "full lane")
            if i == len(cases) - 1:
                ax.set_xlabel("training steps")
        axes[i][0].set_ylabel(f"{case}: mean backlog")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Was training long enough? Backlog on validation episodes (lower is better; thin = one training seed)")
    fig.tight_layout()
    path = os.path.join(cfg.SWEEP_DIR, "progress.png")
    fig.savefig(path, dpi=130)
    print(f"\nsaved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1, help="models to evaluate in parallel (one core each)")
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    ap.add_argument("--force", action="store_true", help="re-evaluate models that already have results")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--progress", action="store_true", help="evaluate training checkpoints on validation episodes")
    ap.add_argument("--val-seeds", type=int, nargs="+", default=[200, 201, 202])
    a = ap.parse_args()
    if set(a.val_seeds) & set(a.eval_seeds):
        raise SystemExit("--val-seeds and --eval-seeds must not overlap")

    if not a.report_only:
        metas = []
        for p in sorted(glob.glob(os.path.join(cfg.MODEL_DIR, "*.zip"))):
            name = os.path.basename(p)[:-4]
            if not os.path.exists(p[:-4] + ".json"):
                print(f"WARNING: ignoring {name}: its .json is missing")
                continue
            metas.append(read_meta(name))
        if metas:
            check_provenance(metas)
        else:
            print(f"no trained models in {cfg.MODEL_DIR}; evaluating fixed-time only")

        work, out_dir, seeds = ((progress_one, cfg.PROGRESS_DIR, a.val_seeds) if a.progress
                                else (evaluate_one, cfg.EVAL_DIR, a.eval_seeds))

        def needs_run(name):
            path = os.path.join(out_dir, name + ".json")
            if a.force or not os.path.exists(path):
                return True
            with open(path) as f:
                cached = json.load(f)
            fp = fingerprint(*progress_files(name).values()) if a.progress else test_fingerprint(name)
            return cached["eval_seeds"] != seeds or cached.get("fingerprint") != fp

        baselines = ["fixed_time"] if a.progress else BASELINES  # actuated has no checkpoints to track
        todo = [n for n in baselines + [m["name"] for m in metas] if needs_run(n)]
        print(f"{len(metas)} trained models found; evaluating {len(todo)} controllers "
              f"({len(seeds)} episodes per case{', every checkpoint' if a.progress else ''}), {a.jobs} at a time")
        # a fresh process per model: libsumo allows only one simulation per process
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            futures = [pool.submit(work, n, seeds) for n in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                print(f"  [{k}/{len(todo)}] {fut.result()}", flush=True)
    progress_report() if a.progress else report()


if __name__ == "__main__":
    main()
