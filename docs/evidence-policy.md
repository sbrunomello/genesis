# Scientific evidence and project history

GENESIS uses evidence that can be traced to an observed run. The policy is defined in the root `AGENTS.md` and applies to each experiment and goal.

## Storage layout

Heavy generated material stays under ignored `results/`. Archive each run in:

```text
results/evidence/goal-<NN>/<experiment>/<run-id>/
```

Keep policy, schemas, and concise indexes in Git. A run folder may contain raw databases, structured logs, exact configs, checkpoints, genuine screenshots, and plot exports, plus a `manifest.json` with hashes and provenance. Use `scripts/archive_experiment.py` to copy selected artifacts and write that manifest:

```powershell
python scripts/archive_experiment.py `
  --goal 02 --experiment e02-lm --run-id e02-lm-20261226T030000Z --seed 17 `
  --artifact results/e02-training-result.json `
  --artifact results/e02-training.jsonl `
  --artifact results/e02-evaluation.json `
  --notes "Observed outcome and deviations from the hypothesis"
```

The script records UTC archive time, current commit, whether the worktree was dirty, file sizes and SHA-256 hashes. It refuses to overwrite an existing run folder. Supply the exact seed (or `not applicable`), and select the artifacts actually produced. The manifest records archive time; experiment time should come from the original run log when available.

To keep an independent copy outside the repository, copy the generated evidence tree to a new destination. The tool verifies source and copied bytes before publishing the destination, then `verify` checks every copied file against the backup manifest:

```powershell
.\.venv\Scripts\python.exe scripts/backup_evidence.py copy results/evidence/goal-03 E:\genesis-evidence-backup\goal-03
.\.venv\Scripts\python.exe scripts/backup_evidence.py verify E:\genesis-evidence-backup\goal-03
```

Choose a mounted external or organization-approved backup location. The command refuses an existing destination and overlapping source/destination trees. The backup manifest records paths relative to the evidence tree, byte counts and SHA-256 digests; `verify` detects missing, truncated, or modified files.

For historical backfills, leave `--experiment-commit unknown` unless the run record proves its commit. Use `--experiment-worktree-dirty unknown` when the original state is not recorded. The archive commit describes the later recovery operation, not the historical experiment.

Maintain a chronological narrative in `docs/research/research-log.md`, with dated hypotheses, decisions, failures, and results. Include direct links from the narrative to evidence folders when useful. Preserve a source transcript or a factual summary for relevant agent dialogue; never recreate missing exchanges.

## Visual evidence

Capture the actual application or report view when available, retaining the original capture and noting its capture time and source. Do not present a screenshot captured later as if it were captured during the experiment. Export plots with their input data and plotting settings; use vector output when practical or raster output at 300 DPI or higher. When the project has no suitable chart/report or screenshot facility, record that the evidence was unavailable rather than creating a substitute.

## Editorial notes

The research log may flag unusual outcomes, failures, or visible demonstrations as possible subjects for future articles or documentary videos. Keep these editorial leads separate from results and interpretations. A narrative summary must distinguish verified events, uncertain historical details, and present-day reconstruction.

## Goal 01 evidence recovery

The backfill index is in [`goal-01-evidence.md`](goal-01-evidence.md). Recovered files live under ignored `results/evidence/goal-01/`; old logs did not consistently retain the commit, seed association, or screenshot for each artifact. The backfill marks these gaps explicitly.
