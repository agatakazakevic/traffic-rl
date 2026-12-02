# Learning to Adapt: RL Traffic Signal Control under Sudden Disruptions

The environment for our CS.30707 project: one four-way intersection in SUMO. Every episode has random traffic plus one sudden disruption.

## Setup
> **Linux users:** on Linux, `pip` installs the CUDA build of PyTorch by default (PyTorch is a dependency of `stable-baselines3`), which pulls in several GB of NVIDIA libraries. This project trains fine on CPU, so install the CPU-only build of torch **before** `requirements.txt`, as shown below. Windows and macOS wheels from PyPI are already CPU-only, so skip that line there.

```bash
python3 -m venv .venv && source .venv/bin/activate   # isolated env (Windows: .venv\Scripts\activate)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # Linux only: CPU-only torch, avoids ~5 GB of CUDA libs
pip install -r requirements.txt  # exact versions: every laptop in a sweep must match
export LIBSUMO_AS_TRACI=1        # ~10x faster simulation (Windows: set LIBSUMO_AS_TRACI=1)
python scripts/check_env.py      # sanity checks + results/check_env.png (~3 min)
python scripts/smoke_train.py    # confirms PPO and RecurrentPPO train
python scripts/watch.py          # watch an episode in the SUMO GUI (see --help for options)
```
`SUMO_HOME` is set automatically from the pip-installed `eclipse-sumo`.


## Watching an episode (SUMO GUI)
`scripts/watch.py` plays one episode in SUMO's viewer, so you can see the cars, the signals and the disruption. It works on any OS with a display; on WSL2 it needs WSLg. Details of all options and requirements are in the file itself.

```bash
python scripts/watch.py                                     # traffic surge, fixed-time control
python scripts/watch.py --disruption lane_closure --vc 0.8  # lane closure in heavy traffic
python scripts/watch.py --policy random                     # random phases (an untrained agent)
python scripts/watch.py --model runs/ppo.zip                # a trained PPO / RecurrentPPO model
python scripts/watch.py --model runs/sweep/models/rppo_50_s0.zip --sensing 50 --disruption sensor_failure
```
`--sensing` must match what the model was trained with (`full` by default).

## Using the environment
```python
from envs.traffic_env import make_env
from envs.scenarios import Scenario
from envs.metrics import summarize

env = make_env(split="train", seed=0)   # new random scenario every reset
obs, info = env.reset()                 # info["scenario"] describes the episode

# evaluation on one fixed scenario
obs, info = env.reset(options={"scenario": Scenario(vc=0.6, disruption="lane_closure", disrupt_time=1200)})
...
# at the end of an episode (truncated=True): info["history"] has per-step metrics
print(summarize(info["history"], info["scenario"]))

fixed_time = make_env(fixed_ts=True)    # fixed-time baseline: pass action=None to step()
```
With libsumo, only **one simulation per process** is allowed. For parallel training, use `SubprocVecEnv` (each env runs in its own process).

## The intersection (`nets/single-4way`)
- 4 approaches, each 250 m long with 3 lanes: lane 0 is right + straight, lane 1 is straight, lane 2 is left.
- 4 signal phases: N-S through, N-S protected left, E-W through, E-W protected left. Each has a 3 s yellow. The default fixed-time plan uses a 92 s cycle.
- Agent: picks the next green phase every 5 s, with a minimum green of 5 s and a maximum of 60 s. sumo-rl ignores `max_green`, so `envs/traffic_env.py` enforces it: if holding the current green one more step would exceed 60 s, the light moves to the next phase in the fixed-time order (57–60 s of green in practice). The agent doesn't observe how long the green has lasted. `forced_switches` in the metrics counts how often this happens. Models trained before this was enforced need retraining.
- Observation (29 dims): one-hot of the current phase, a min-green flag, and occupancy and queue for each of the 12 incoming lanes. Two sensing modes with the same layout (`envs/observations.py`):
  - `make_env(sensing_range=None)` (default) gives **full-lane** sensing: the whole lane (~240 m) is visible. This is sumo-rl's default.
  - `make_env(sensing_range=50)` gives **stop-line detectors**: only vehicles within 50 m of the stop line are visible, as with real loop detectors. Long queues look the same as short ones once they pass the detector, so the controller has to infer them over time.
- Reward: `diff-waiting-time` by default. Change it with `make_env(reward_fn=...)`.

## Pilot: does memory help? (`scripts/pilot_memory.py`)
This trains PPO (no memory) and RecurrentPPO (LSTM memory) for one sensing mode. It then evaluates both, plus fixed-time, on surge, flip and the unseen lane closure (v/c 0.7, 3 seeds each). Run one sensing mode per terminal:
```bash
python scripts/pilot_memory.py --sensing full --steps 150000   # ~1 h on a laptop core
python scripts/pilot_memory.py --sensing 50   --steps 150000
python scripts/pilot_memory.py --plot                           # -> runs/pilot/pilot.png
```
It's a single-seed pilot to check the direction, not the final experiment.

## Main experiment: sensing-range sweep
The question: **how much can memory make up for limited sensing, and what does the agent learn to infer?** PPO (no memory), PPO with frame stacking (the last 30 s of readings, `ppo_stack`) and RecurrentPPO (LSTM memory) are trained with stop-line detectors of 25, 50, 100 and 150 m, and with full-lane sensing. Frame stacking tests whether a short, fixed window of past readings is enough, or whether an LSTM is needed. Settings shared by all scripts are in `scripts/sweep_config.py`; change them only by team agreement.

### 1. Train, split across laptops by seed
Each laptop runs **every** algorithm and sensing range, for its **own seeds**. Don't split by algorithm: if one laptop trained all the PPO agents and another all the RecurrentPPO ones, any difference between laptops would look like an effect of memory.
```bash
export LIBSUMO_AS_TRACI=1
python scripts/train.py --seeds 0 1 2 --jobs 8 --steps 1000000   # laptop A (Ulugbek is doing this seeds)
python scripts/train.py --seeds 3 4   --jobs 8 --steps 1000000   # laptop B
python scripts/train.py --seeds 0 --dry-run                     # list jobs without running
```
- `--jobs` is how many trainings run at once, one core each. Use at most the number of *physical* cores.
- On a Ryzen 9 5900HX with 8 jobs running, 300k steps took about 18–24 min for PPO and about 40 min for RecurrentPPO. Scaled up, 1M steps is roughly 7 h for three seeds and 4–5 h for two.
- Why 1M: with seed 0, going from 300k to 600k steps still cut the surge backlog by 12–26% with full-lane sensing and by 42% for RecurrentPPO at 50 m (one seed). The model is saved every 100k steps, to see where performance levels off.
- Finished jobs are skipped, so an interrupted sweep can simply be restarted. Unfinished jobs start over from zero. To train existing models for a different number of steps, add `--overwrite`.
- Before the sweep, everyone installs from the pinned `requirements.txt` and checks out the **same commit**. Each model's `.json` records the commit, package versions and machine. `evaluate.py` warns if they differ.
- Don't judge training length by the rewards in `.monitor.csv`. `diff-waiting-time` adds up to minus the final waiting time, so it only shows how congested each episode ended. Use `evaluate.py --progress` (below).
- Afterwards, send the whole `runs/sweep/models/` folder, including `checkpoints/`. `runs/` is not in git.

### 2. Evaluate everything on one laptop
Collect all models into `runs/sweep/models/`, then:
```bash
python scripts/evaluate.py --progress --jobs 8   # 1st: was training long enough? (checkpoints, validation episodes)
python scripts/evaluate.py --jobs 8        # 2nd: final test, fixed-time + every model, 7 cases x 5 episodes
python scripts/evaluate.py --report-only   # redo tables and plots from cached results
```
This writes `runs/sweep/results.csv` (one row per test episode), `summary.csv` and `sweep.png` (mean backlog vs. sensing range per disruption). The test scenarios are `envs.scenarios.eval_suite()`, so every controller faces identical traffic. They include undisrupted controls with the matching direction split, so the table shows how much each disruption costs (`vs ctrl`).

`--progress` writes `progress.csv` and `progress.png`. It uses separate validation episodes with only surge and flip (`validation_suite()`), so the final test plays no part in choosing the training length.

Compare controllers by **backlog**: stopped cars plus cars waiting to enter. The queue alone stops growing once the road is full, which can make a worse controller look as good.

### 3. Look inside the memory
```bash
python scripts/probe_memory.py --seed 0 --jobs 5   # probes the rppo models of training seed 0
```
This drives the trained RecurrentPPO agent through traffic and records its LSTM state together with the *true* queue on every lane, which the simulator knows but the agent doesn't. It then fits a linear regression ("probe") to see how well the true queue can be read from:
- the current detector readings (what a memoryless agent has)
- the last 30 s of readings
- an **untrained** LSTM fed the same inputs (the control)
- the trained LSTM

The key number is the error on lanes whose detector reads *full*, where the queue reaches past what the agent can see. If the trained memory clearly beats the other three there, the agent has learned to estimate queues it cannot see. Output: `runs/sweep/probe/probe_s<seed>.json` and `.png`.

To try any of these scripts without touching the real sweep, set `SWEEP_DIR=/some/other/folder`.

## Traffic assumptions (`envs/scenarios.py`)
- **Arrivals:** vehicles arrive at random. Each flow has a fixed per-second departure probability, which is roughly Poisson.
- **Turning split:** 15% right, 70% straight, 15% left.
- **Congestion:** set by a nominal v/c ratio, relative to one approach's fixed-time capacity of about 1300 veh/h. Levels: light 0.30, moderate 0.55, heavy 0.80, oversaturated 1.05.
- **Direction split:** `ns_share` is the share of traffic on the N-S axis.

| Disruption | What happens | Split |
|---|---|---|
| `none` | constant demand | train |
| `surge` | demand × 1.4–1.9 for 12–21 min, then back | train |
| `flip` | heavy direction switches (e.g. 75/25 N-S → 25/75) | train |
| `lane_closure` | straight lane 1 of one approach closed for 12–21 min (TraCI) | **test only** |
| `sensor_failure` | all detectors on one approach read 0 ("empty") for 12–21 min; traffic itself is unchanged | **test only** |

Random scenarios: v/c is drawn from 0.3–0.9, and the disruption starts 15–36 min into a 60 min episode.

A sensor failure only changes what the controller *sees*, so fixed-time control, which ignores sensors, is unaffected. A controller that trusts its readings will think the blind approach is empty and starve it. One with memory might keep serving it based on what it saw before the failure.

## Metrics (`envs/metrics.py`)
The per-step history includes:
- stopped vehicles (a proxy for queue length) and waiting time
- mean speed
- pending insertions (cars that can't enter the network)
- cumulative throughput and teleports
- the active phase, read from the lights shown: 0/2/4/6 are the four greens, odd numbers are yellow. Before this fix it came from SUMO's phase index, which stays 0 for RL agents.

`summarize()` returns:
- **mean backlog:** stopped cars plus cars waiting to enter the network, and its two parts (`mean_queue`, `mean_pending`)
- mean wait (`mean_wait_s`): misleading under congestion, because SUMO resets a car's waiting time whenever it moves
- throughput
- queue before vs. after the disruption
- **recovery time:** how long until queues are back to their pre-disruption level (cars waiting to enter aren't counted)
- **reaction time:** how long until the controller visibly changes what it does with the lights. That means either how it splits green time across the four phases, or how often it switches. Fixed-time never reacts. Under a sensor failure, a fast reaction usually means the controller was misled.

Both definitions are proposals: agree on them as a team before running the main experiments. Read reaction time with care. It includes a detection lag, typically a few minutes, because the measurement window has to fill with the new behaviour first. The lag varies between controllers. In synthetic tests it gave 5–11% false alarms, caught 77–91% of clear changes and only about 26–38% of mild ones. Details are in `envs/metrics.py`.

## Results of `check_env.py` (fixed-time, our machine)
- Queues stay bounded up to v/c 0.80 and keep growing at 1.05, so the capacity calibration is reasonable.
- A surge clearly shows up in the queue (about 21 → 65 stopped vehicles) and clears roughly 18 min after it starts.
- A lane closure at v/c 0.55 has only a mild effect. Use higher v/c to make it bite.
- A flip barely affects fixed-time control, which is symmetric. It's meant to hurt *adaptive* controllers that have learned to favour one direction.
- Speed with libsumo is about 270–300 agent steps/s on one core, so 1M steps take about 1 h.
