# E01 observed results

## Execution record

- Run ID: `e01-e981a1ebe1b8` (versioned full JSON profile with episode traces).
- Profile: 10,000 training episodes per seed, five seeds (11, 23, 37, 41, 53), 2,000 evaluation episodes per group and seed.
- Runtime: Windows, Python 3.12.10, PyTorch 2.12.1+cpu, NumPy 2.3.4, CPU device.
- Detected hardware: NVIDIA GeForce RTX 3050 with 6 GB reported VRAM; installed PyTorch wheel was CPU-only. An official CUDA 13.0 wheel was attempted but its 1.9 GB download was stopped before installation. GPU execution therefore remains unverified on this run.
- Configuration: four stimuli, four symbols, 32 hidden units, Adam learning rate 0.01, batch size 128, REINFORCE with 0.05 exponential moving baseline.
- The database records the source SHA-256 digest alongside code and dependency versions, seeds, platform, device, and complete configuration.
- The completed trace-enabled run contains 20 aggregate records and 40,000 held-out episode records. The report and SQLite database are generated under `results/` and ignored by Git.

## Summary

| Group | Per-seed accuracy | Mean | Sample SD | 95% t interval |
|---|---|---:|---:|---:|
| No communication | 0.250, 0.248, 0.254, 0.252, 0.243 | 0.249 | 0.004 | [0.244, 0.255] |
| Random communication | 0.262, 0.265, 0.255, 0.261, 0.252 | 0.259 | 0.005 | [0.253, 0.266] |
| Learned communication | 0.740, 0.733, 0.513, 0.738, 0.734 | 0.692 | 0.100 | [0.568, 0.816] |
| Predefined protocol | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000 | 0.000 | [1.000, 1.000] |

The learned-group shuffled-message accuracies on the same evaluation draws were 0.248, 0.247, 0.250, 0.255, and 0.246 (mean 0.249). This paired intervention removes the observed learned-group advantage. Mean plug-in stimulus/message mutual information was 1.294 bits for the learned group and approximately 0.004 bits for the random group. The predefined reference was approximately 1.999 bits.

## Interpretation

For this four-way, short-horizon task and this training setup, the multi-seed learned group was above the 25% uninformed reference, while shuffling its messages returned performance to chance. These observations support the narrow E01 hypothesis that useful message content can be acquired from shared reward without predefined message meanings. They do not establish language, compositionality, generalization, or communication in a richer environment.

Seed 37 reached only 0.513 while the other seeds reached roughly 0.73–0.74. This spread is substantial, and the 95% interval is descriptive with only five seeds. The plug-in mutual-information estimator is finite-sample biased. The learned protocol used only part of the available channel in several seeds; this is acceptable for task performance but does not imply efficient coding.

The controls are frozen random receiver policies. Their equal episode budget is not an equal optimizer-update budget: no task-driven update is meaningful for the constant or independent random channel, and the predefined group is an ideal hand-coded reference. Thus this is a protocol-information control, not a compute-matched architecture benchmark.

## Resource observations

- The learned sender and receiver together had 584 trainable parameters.
- Mean measured training time was about 0.7 seconds per seed on CPU for 10,000 episodes.
- Batched evaluation latency averaged about 4.5 microseconds per episode in this local run; this is a small-task measurement and should not be generalized to other hardware or batch sizes.
- CPU peak memory was not reported because a portable process peak measurement was not available in the selected standard-library-only runtime. CUDA peak allocator memory was unavailable because the installed wheel was CPU-only.

## Follow-up

Before adding social environments, repeat E01 with a predeclared larger seed count and a focused learning-rate/baseline sensitivity study. Keep the message-shuffle intervention and held-out evaluation fixed. Investigate the weak seed and message occupancy, and add explicit checkpoint-evaluation records to the SQLite run history if comparison of checkpoint revisions becomes a regular workflow.
