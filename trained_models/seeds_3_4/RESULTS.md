# Preliminary results from training seeds 3 and 4

Twenty models finished successfully: PPO and RecurrentPPO, five sensing ranges, two independent training seeds, 300,000 requested steps each. Every policy and the fixed-time baseline was evaluated on the same four disruption types and traffic seeds 100-104. That is 420 one-hour simulated episodes. Lane closure and sensor failure were absent from policy training; surge and direction flip were represented during training.

## Main comparison at 50 metres

Lower mean queue is better. Queue is the episode mean number of stopped vehicles in the network. Throughput counts completed trips in the one-hour episode. Learned-policy numbers average two training seeds and five traffic seeds per disruption. The fixed-time baseline has five traffic seeds and no training randomness.

| Disruption | PPO queue | Recurrent PPO queue | Queue reduction | PPO throughput | Recurrent throughput |
|---|---:|---:|---:|---:|---:|
| surge | 93.34 | 85.62 | 8.3% | 3653.3 | 3956.7 |
| flip | 24.10 | 17.92 | 25.7% | 3546.3 | 3574.8 |
| lane closure | 30.72 | 26.32 | 14.3% | 3440.0 | 3499.9 |
| sensor failure | 29.53 | 21.19 | 28.3% | 3528.5 | 3557.4 |

Recurrent PPO has lower mean queues than PPO in all four tested disruptions at 50 metres. Its throughput is also higher in these comparisons. These results do not establish statistical significance or universal superiority: only two training seeds are available and the networks have different parameter counts (12,485 for PPO versus 65,605 for RecurrentPPO, including value networks).

The fixed-time controller is a meaningful counterexample. During the surge its mean queue is 61.02 and throughput is 4,104.8; the 50-metre recurrent controller has a mean queue of 85.62 and throughput of 3,956.7. Memory improves on the PPO baseline here but does not beat the classical fixed-time plan. At full sensing in the direction-flip test, recurrent PPO also has a slightly higher mean queue than PPO (17.48 versus 16.78).

## What the memory probe supports

A ridge-regression probe predicts the true per-lane queues from detector readings, recent readings, untrained LSTM state or trained LSTM state. Entire episodes are held out, and regularization is selected on separate validation episodes. These are decodability results, not proof that the policy uses an explicit traffic model or that memory causes its control advantage. The probe's six-observation stack covers the current observation and the preceding 25 seconds at 5-second intervals; it is labelled 'last 30 s' by the original script.

At 25 metres, trained memory has the lowest hidden-queue MAE among the tested representations in both seeds:

| Training seed | Current readings | Recent readings | Untrained memory | Trained memory |
|---|---:|---:|---:|---:|
| 3 | 3.49 | 3.28 | 3.18 | 3.03 |
| 4 | 6.12 | 5.62 | 5.04 | 4.04 |

Errors are numbers of stopped cars per lane on held-out samples where the queue detector is saturated. At 50 metres, trained memory is slightly better than the untrained control for seed 3 (2.16 versus 2.23), but slightly worse for seed 4 (5.58 versus 5.49). At 100/150 metres the advantage is inconsistent, and some saturated subsets are very small. Full-lane sensing has no saturated hidden samples in these probe episodes. Each sensing model creates its own trajectories, and seeds 3 and 4 use different probe scenarios, so compare representations within a row rather than treating probe scores as a controlled comparison of sensing ranges.

## Metric and simulator audit

The extended evaluator retains pending insertions, teleports, and before/after disruption queues. See `audit.csv` for all conditions and `results.csv` for individual episodes. SUMO teleports are not ordinary completed-road travel and mean waiting time only averages the current stationary-wait counters of vehicles present in the simulation; it is not average full-trip delay and excludes insertion delay. Use queue, throughput, pending cars and teleports together.

At 50 metres under a surge, PPO averages 3.8 teleports per episode and reaches up to 409 pending insertions; recurrent PPO averages zero teleports and reaches up to 298 pending insertions. Fixed-time averages zero teleports with a maximum of 31 pending insertions. This reinforces the need to show the fixed-time comparison rather than reporting only recurrent-versus-PPO improvements. Pending maxima are peaks, not accumulated delays.

Recovery time uses a controller-specific pre-disruption queue threshold and can report zero when traffic has not yet exceeded it. It is not a clean measure of time to identify an incident or clear queues after the incident ends. Reaction time is a window-based heuristic with variable detection lag; it should not be interpreted as exact adaptation latency. The one-hour episode mean also includes 20 minutes before the disruption, so post-disruption queues in the raw CSV should accompany claims about adaptation.

The reward curves are noisy because episodes contain different traffic scenarios. A visually flat curve does not establish convergence; no claim that 300,000 steps is optimal is justified.

## Scope still needed for the final study

- Combine teammates' seeds 0-2 and rerun the shared evaluation before treating these as final results.
- Add the max-pressure baseline promised in the proposal; this bundle evaluates fixed-time, PPO and RecurrentPPO only.
- A short-history policy baseline, capacity-matched policy, or memory-reset diagnostic would strengthen claims specifically about memory. The probe already compares representations, but it does not replace a policy-control ablation.
- Use these measured findings for the report and presentation. This note is not the final course report, slides, quiz or video.

A defensible presentation question is: 'Can learned memory compensate for short traffic sensors, and where does it stop helping?' At 25 metres, both probe seeds support improved hidden-queue decodability; the control results and longer-range probes show why that should not be generalized to every scenario.
