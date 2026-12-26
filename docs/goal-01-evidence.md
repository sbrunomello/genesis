# Goal 01 evidence recovery

Recovered on 2026-12-26 from the existing local workspace. The archive preserves the source files and their SHA-256 digests in each run manifest. These copies are generated evidence under ignored `results/`, not Git-tracked data.

| Experiment/run | Recovered artifacts | Verified metadata and limits |
|---|---|---|
| Early E01 smoke `e01-dce14c48f28e` | `config-smoke.sqlite3` | Database records one seed (11), 8 episodes, CPU, Python 3.12.10, PyTorch 2.12.1+cpu, created 2026-12-26 01:23:07 UTC. This is a smoke run, not the final E01 result. |
| Local E01 database `e01-e9f913c5c076` | `e01.sqlite3`, `e01-report.html` | Database records seeds 11, 23, 37; 2,000 episodes and 500 evaluation episodes; CPU; created 01:08:43 UTC. The report file was present, but its exact DB association is not embedded in the HTML and is therefore not asserted. |
| E01 reproduction `e01-607331b5a195` | `e01-reproduction.sqlite3`, five checkpoints | Database records seeds 11, 23, 37, 41, 53; 10,000 episodes and 2,000 evaluation episodes; CPU; created 01:38:21 UTC. The record has source SHA-256 `ac9e4dc2daf961a981853e1929d1ba42b5b6a2314e11811109ca0117f96f6a61`, but no verified Git commit. |
| E01 review `e01-bdf345bf4fcb` | `e01-review-20.sqlite3`, twenty checkpoints, review config | Database records the twenty configured seeds, 10,000 episodes and 2,000 evaluation episodes; CPU; created 01:39:01 UTC. Its source SHA-256 matches the reproduction record; no verified Git commit is stored. |

The existing narrative and review are in [`E01-results.md`](experiments/E01-results.md) and [`E01-review.md`](experiments/E01-review.md). Some prose has a run-ID inconsistency: `E01-results.md` names `e01-e981a1ebe1b8`, which is not present in the recovered SQLite files. The recovery does not relabel another run as that ID. The recovered report HTML is a real report artifact, but no historical screenshot was found. No agent dialogue transcript was found in the available artifacts.

The recovered evidence is linked from `results/evidence/goal-01/` using the manifests. Its archive-time commit is the recovery commit context only; the historical experiment commit remains `unknown` unless another source proves it. Future evidence should capture commit and dirty-worktree state at experiment time.

## Narrative and possible media leads

Verified progression: the initial Goal 01 implementation produced a smoke run, a local run, a five-seed reproduction, then a predeclared twenty-seed review. The recovered review documents random communication near the 25% uninformed baseline and learned communication with higher average accuracy but substantial seed variation. Potential article/video material: the low-performing seed 37, the message-shuffle causal intervention, and the change from five to twenty seeds. Treat those as leads; retain the caveats and use the archived run data when preparing any publication.
