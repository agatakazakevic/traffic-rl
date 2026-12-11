"""Extra backlog caused by a disruption, per training seed (25 m by default).

    python scripts/per_seed.py            # random arrivals (results.csv) and waves (platoon_results.csv)
    python scripts/per_seed.py --sensing 50
Shows every seed, so you can see whether an average is driven by one collapsed seed.
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP = os.environ.get("SWEEP_DIR", os.path.join(ROOT, "runs", "sweep"))
SETS = [("random arrivals", "results.csv", [("sensor_failure", "none_ns65"), ("lane_closure", "none_ns65")]),
        ("waves (platoons)", "platoon_results.csv", [("platoon_sensor_failure", "platoon_ns65")])]
ALGOS = ["ppo", "ppo_stack", "rppo", "ppo_mg15", "ppo_stack_mg15", "rppo_mg15",
         "ppo_mg15_plt", "ppo_stack_mg15_plt", "rppo_mg15_plt"]

ap = argparse.ArgumentParser()
ap.add_argument("--sensing", default="25")
ap.add_argument("--collapse", type=float, default=50, help="extra backlog above which a seed counts as collapsed")
a = ap.parse_args()

for title, fname, pairs in SETS:
    path = os.path.join(SWEEP, fname)
    if not os.path.exists(path):
        continue
    eps = defaultdict(list)  # (algo, seed, case) -> backlogs over test episodes
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["sensing"] == a.sensing and r["algo"] in ALGOS:
                eps[(r["algo"], r["train_seed"], r["disruption"])].append(float(r["mean_backlog"]))
    for case, ctrl in pairs:
        print(f"\n{title}: {case} - {ctrl}  (extra backlog per training seed, {a.sensing} m)")
        for algo in ALGOS:
            seeds = sorted({s for (al, s, c) in eps if al == algo and c == case}, key=int)
            costs = [np.mean(eps[(algo, s, case)]) - np.mean(eps[(algo, s, ctrl)])
                     for s in seeds if (algo, s, ctrl) in eps]
            if not costs:
                continue
            n_bad = sum(c > a.collapse for c in costs)
            print(f"  {algo:<20} median {np.median(costs):6.1f}   collapsed {n_bad}/{len(costs)}   "
                  + "  ".join(f"s{s}:{c:6.1f}" for s, c in zip(seeds, costs)))
