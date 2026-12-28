# Genesis

Genesis is a local research platform for controlled artificial-life experiments. The [project charter](docs/project/charter.md) is the canonical scientific identity. Goal 01 contains E01, a short referential communication task. Goal 02 adds an experimental language model trained from random initialization, a tiny original starter corpus, a tokenizer, and persistent private individual memories. Goal 03 adds bounded continual-learning and collective-knowledge experiments, a resumable graph world with individual tabular-learning agents, and a read-only local event viewer. Goal 04 is under development; its predeclared research protocol is in [E04](docs/experiments/E04.md).

## Quick start

Python 3.12 is the supported reference environment. PyTorch and NumPy are pinned; CUDA is optional.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock-cpu.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m genesis.cli env
.\.venv\Scripts\python.exe -m genesis.cli run --config configs/e01-quick.json
.\.venv\Scripts\python.exe -m genesis.cli run --profile quick
.\.venv\Scripts\python.exe -m genesis.cli report
```

Use `.\.venv\Scripts\genesis.exe` after installation if preferred. The checked-in JSON configurations make all profile values and seeds versionable. The quick profile runs 2,000 training episodes for each of three seeds; `--profile full` uses 10,000 episodes and five seeds. Run `--device cpu` for the reference path or `--device cuda` when the installed PyTorch wheel exposes CUDA. `--episodes` and `--seeds` override profile values. Results go to SQLite under `results/`.

For the pinned CUDA 13.0 wheel, install the alternate lock instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock-cuda.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

The CUDA wheel requires a compatible NVIDIA driver. The default PyPI wheel remains a valid CPU path.

## Commands

```powershell
.\.venv\Scripts\python.exe -m genesis.cli env
.\.venv\Scripts\python.exe -m genesis.cli run --profile quick --device cpu
.\.venv\Scripts\python.exe -m genesis.cli run --profile full --device auto
.\.venv\Scripts\python.exe -m genesis.cli evaluate results/checkpoints/e01-seed-11.pt --episodes 2000 --device cpu
.\.venv\Scripts\python.exe -m genesis.cli list
.\.venv\Scripts\python.exe -m genesis.cli report --output results/e01-report.html
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe
```

## Goal 02: Genesis LM and memory

The bundled starter texts were authored for this experiment and are marked CC0-1.0. They are a pipeline fixture, not a broad language dataset. Generated datasets, tokenizer files, checkpoints, metrics and individual databases live in ignored `results/`.

```powershell
.\.venv\Scripts\python.exe -m genesis.cli prepare-data
# For researcher-curated inputs, use JSONL with complete provenance:
# .\.venv\Scripts\python.exe -m genesis.cli prepare-data --input corpus.jsonl --output results/datasets/imported
# A separate experimental knowledge JSONL can be imported with --knowledge-input.
.\.venv\Scripts\python.exe -m genesis.cli train-tokenizer --vocab-size 320
.\.venv\Scripts\python.exe -m genesis.cli lm-inspect --profile smoke --vocab-size 320
.\.venv\Scripts\python.exe -m genesis.cli lm-inspect --profile research --vocab-size 320 --device cuda
.\.venv\Scripts\python.exe -m genesis.cli lm-train --profile research --checkpoint results/checkpoints/genesis-lm-research.pt --log results/e02-research-training.jsonl --steps 100 --batch-size 8 --seed 17 --device cuda
.\.venv\Scripts\python.exe -m genesis.cli lm-train --profile development --steps 100 --batch-size 8 --seed 17 --device cpu
.\.venv\Scripts\python.exe -m genesis.cli lm-evaluate results/checkpoints/genesis-lm.pt
.\.venv\Scripts\python.exe -m genesis.cli lm-report --training-log results/e02-training.jsonl
.\.venv\Scripts\python.exe -m genesis.cli lm-train --checkpoint results/checkpoints/genesis-lm-cuda.pt --log results/e02-training-cuda.jsonl --steps 100 --batch-size 8 --seed 17 --device cuda
.\.venv\Scripts\python.exe -m genesis.cli lm-evaluate results/checkpoints/genesis-lm-cuda.pt --device cuda
.\.venv\Scripts\python.exe -m genesis.cli e02-memory --seed 29
.\.venv\Scripts\python.exe -m genesis.cli lm-generate results/checkpoints/genesis-lm.pt --prompt "A triangle has" --tokens 20
.\.venv\Scripts\python.exe -m genesis.cli individual create --name Ada
.\.venv\Scripts\python.exe -m genesis.cli individual list
.\.venv\Scripts\python.exe -m genesis.cli individual remember --id <UUID> --text "Observed a blue stone" --source controlled-world:1
.\.venv\Scripts\python.exe -m genesis.cli individual recall --id <UUID> --text blue
.\.venv\Scripts\python.exe -m genesis.cli chat --id <UUID>
```

Use `lm-train --resume` to continue the optimizer/checkpoint state. The `--device cuda` option fails clearly when CUDA is unavailable. See [Genesis LM architecture](docs/architecture/genesis-lm.md), [E02 protocol](docs/experiments/E02.md), and the [dataset card](docs/datasets/starter.md).

## Goal 03: cognitive evolution experiments

E03A compares a frozen baseline, sequential neural updates, bounded replay, exact external memory, and a hybrid lookup/fallback on procedural relation tasks. E03B runs learned silent/autonomous policies plus fixed-reference, paired message-content, and oracle controls through SharedWorld. The old standalone E03B remains available as `e03b-legacy`. The tasks and rewards are explicit; these experiments do not establish emergence. Each run writes JSON results and a hashed manifest under ignored `results/evidence/goal-03/`.

```powershell
.\.venv\Scripts\python.exe -m genesis.e03_cli e03a --seed 17 --phases 4 --facts-per-phase 8 --updates-per-phase 80
.\.venv\Scripts\python.exe -m genesis.e03_cli e03b --seed 29 --condition learned_autonomous --steps 24
.\.venv\Scripts\python.exe -m genesis.e03_cli e03b --seed 29 --condition content_randomized --steps 24
.\.venv\Scripts\python.exe -m genesis.e03_cli e03b-legacy --seed 29 --agents 4 --condition useful --steps 4 --persist results/e03b-view.json
.\.venv\Scripts\python.exe -m genesis.e03_cli e03a --seed 17 --replay-capacity 12
.\.venv\Scripts\python.exe -m genesis.e03_cli world --seed 29 --agents 4 --steps 10 --output results/world.json
.\.venv\Scripts\python.exe -m genesis.e03_cli resume results/world.json --steps 10 --output results/world-resumed.json
.\.venv\Scripts\python.exe -m genesis.e03_cli view results/world-resumed.json
.\.venv\Scripts\python.exe -m genesis.e03_cli live --seed 29 --agents 4 --max-steps 100 --snapshot results/live-world.json
.\.venv\Scripts\python.exe scripts/benchmark_shared_world.py --seeds 11 23 37 --steps 100
.\.venv\Scripts\python.exe scripts/backup_evidence.py copy results/evidence/goal-03 E:\genesis-evidence-backup\goal-03
.\.venv\Scripts\python.exe scripts/backup_evidence.py verify E:\genesis-evidence-backup\goal-03
```

The viewer requires a desktop session and Tk support. E03A, E03B, and SharedWorld remain headless without it. Snapshot resume retains the original run ID and rejects hash mismatch or overwrite. Methods, controls, and limitations are documented in [E03](docs/experiments/E03.md).

## Goal 04: digital evolution (in development)

The current experimental primitives define a bounded versioned genome over existing Q-learning parameters, stable named seeds, exact inheritance when mutation is disabled, mutation records, independent offspring cognition, and a lifecycle ledger with explicit birth/death energy accounting. These primitives do not yet constitute an integrated dynamic `SharedWorld` mode, and no E04 research result is claimed. The [E04 protocol](docs/experiments/E04.md) defines the planned conditions and stop rules.

Experiment artifacts are archived under `results/evidence/goal-<NN>/<experiment>/<run-id>/` with `scripts/archive_experiment.py`. Training summary JSON, periodic training/validation JSONL, test evaluation and vector plots are saved in `results/`; `lm-report` renders an HTML report. See the [evidence policy](docs/evidence-policy.md) and [Goal 01 recovery index](docs/goal-01-evidence.md).

## E01 model and task

The world samples `x ∈ {0,1,2,3}` uniformly. The sender observes `one_hot(x)` and samples a symbol `m ∈ {0,1,2,3}` from `πθ(m|x)`. The receiver observes only `one_hot(m)` and samples answer `a ∈ {0,1,2,3}` from `πφ(a|m)`. Reward is `r = 1[a=x]`. The policy-gradient loss for a minibatch is `L = -mean((r-b)(log πθ(m|x) + log πφ(a|m)))`, where `b` is an exponential moving reward baseline. Adam updates each policy independently. No stimulus label or correctness target enters either network.

Groups are no communication (constant channel input), random communication (uniform random messages), learned communication (the two policies above), and predefined protocol (the ideal reference `m=x, a=m`). The learned group is evaluated again after independently shuffling its messages across episodes. This tests whether the learned receiver depends on the sender's stimulus-conditioned message. Randomized finite samples and independent evaluation policies mean control estimates vary by seed.

`mutual_information_bits` is the plug-in estimate `Σ p(x,m) log₂[p(x,m)/(p(x)p(m))]`; it is upward biased for finite samples. The association table is stimulus by message. No claims about compositional language are made: E01 is a one-symbol referential task.

## Reproducibility

Each run stores the full config, seed list, Python/platform/PyTorch/NumPy versions, device and GPU name when applicable. Python, NumPy, and PyTorch RNGs are seeded. A dedicated CPU generator drives environment sampling and categorical action selection on both CPU and CUDA. This supports repeatability on the same stack; exact equality across hardware, OS and library versions is not promised. Each seed is an independent initialization and training run. Evaluation uses inference mode and never performs optimizer updates.

## Project shape

`world` owns stimulus sampling and observation encoding; `neural` owns policies; `experiment` owns learning and evaluation; `telemetry` owns SQLite; `report` produces a static local HTML analysis; `cli` composes those pieces. Memory, evolution, social worlds, and live visualization remain roadmap items, not empty packages.

See [architecture](docs/architecture/overview.md), [methodology](docs/research/methodology.md), [E01 protocol](docs/experiments/E01.md), [glossary](docs/research/glossary.md), [decisions](docs/adr/0001-e01-foundation.md), and [roadmap](docs/research/roadmap.md). The measured findings and limitations are recorded after execution in [E01 results](docs/experiments/E01-results.md).
