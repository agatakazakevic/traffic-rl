# Trained traffic controllers for seeds 3 and 4

This directory shares 20 completed policies and their evaluation results. Models were trained from clean commit `bb77e8d`, with 300,000 requested environment steps each, using the exact package versions in their metadata JSON files. PPO rounds training up to a rollout boundary, so the saved policy can contain slightly more steps.

These are preliminary results from two training seeds. Teammates' seeds 0, 1, and 2 are not included. Each algorithm has models for sensing ranges 25, 50, 100, 150 metres and full-lane sensing. All paths below are relative to the repository root.

## Files

- `models/<algorithm>_<sensing>_s<seed>.zip`: SB3 checkpoint, including policy weights and optimizer state.
- `models/<name>.json`: training settings, source commit, package versions, runtime and machine.
- `models/<name>.monitor.csv`: per-episode training rewards and lengths.
- `eval/`: 21 controller evaluations, with 20 test episodes each (420 total).
- `results.csv`, `summary.csv`, `audit.csv`: raw metrics, algorithm summaries and simulation-artifact checks.
- `sweep.png`, `learning_curves.png`: performance and training plots.
- `probe/`: queue-decoding probes for both seeds; these use separate training-distribution episodes, not the disruption evaluation episodes.
- `RESULTS.md`: findings and limitations; `manifest.json`: file hashes and provenance.

## Set up and combine team models

Use Python 3.12 and install the repository's pinned requirements in a virtual environment. On Linux, follow the README's CPU-only PyTorch instructions first.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export LIBSUMO_AS_TRACI=1
mkdir -p runs/sweep/models
cp trained_models/seeds_3_4/models/* runs/sweep/models/
# Add the matching files for seeds 0, 1 and 2 here when available.
python scripts/evaluate.py --jobs 8
python scripts/probe_memory.py --seed 3 --jobs 5
python scripts/probe_memory.py --seed 4 --jobs 5
```

To regenerate this bundle's evaluation directly, without copying the models, use:

```bash
LIBSUMO_AS_TRACI=1 SWEEP_DIR=trained_models/seeds_3_4 .venv/bin/python scripts/evaluate.py --jobs 8
```

## Load a recurrent controller

Keep the LSTM state between decisions, and reset it at the start of each new episode. The weights stay fixed during evaluation. The detector range must match the model.

```python
import numpy as np
from sb3_contrib import RecurrentPPO
from envs.traffic_env import make_env

model = RecurrentPPO.load(
    'trained_models/seeds_3_4/models/rppo_50_s3.zip', device='cpu'
)
env = make_env(split='test', seed=100, sensing_range=50)
obs, info = env.reset()
state, episode_start, done = None, True, False
while not done:
    action, state = model.predict(
        obs, state=state,
        episode_start=np.array([episode_start]), deterministic=True
    )
    obs, reward, terminated, truncated, info = env.step(action)
    episode_start = False
    done = terminated or truncated
env.close()
```

For PPO use `PPO.load(...)`; it does not need recurrent state. Set `LIBSUMO_AS_TRACI=1` before starting Python. For plots-only regeneration use `--report-only` after the initial evaluation.
