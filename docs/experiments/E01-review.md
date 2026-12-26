# E01 predeclared review

## Analysis plan

Before execution, retain the original E01 protocol and source unchanged. Re-run the versioned full config with a separate SQLite database and checkpoint directory. Then run 20 additional independent seeds using the same architecture, learning rate, baseline rate, 10,000 episodes per seed and 2,000 evaluation episodes per group. Report per-group mean and sample standard deviation. Inspect random communication against the 25% uninformed reference and verify receiver inputs in source remain only channel messages. No hyperparameters were changed based on outcomes.

## Execution and results

Original full config reproduction: run `e01-607331b5a195`, 5 seeds, completed on CPU and stored under ignored `results/e01-reproduction.sqlite3`.

The 20-seed follow-up used config `configs/e01-review-20-seeds.json`, run `e01-bdf345bf4fcb`, and was stored separately under ignored `results/e01-review-20.sqlite3`.

| Group | n | Accuracy mean | Sample SD |
|---|---:|---:|---:|
| No communication | 20 | 0.25145 | 0.01070 |
| Random communication | 20 | 0.24755 | 0.00853 |
| Learned communication | 20 | 0.82308 | 0.14111 |
| Predefined protocol | 20 | 1.00000 | 0.00000 |

The random-channel mean is 0.245 percentage points below 25%, so the previous small positive deviation is consistent with finite sampling rather than evidence of leakage. The learned group remains variable across seeds. Source review confirms the receiver receives the channel symbol encoding only; environment stimulus is not passed to the receiver policy. No-communication and random controls use frozen randomly initialized receivers, as documented in the original methodology; this remains an information control, not a compute-matched optimizer comparison.
