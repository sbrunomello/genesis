# Genesis

Genesis is a local research platform for controlled artificial-life experiments. Version 0.1 implements E01, a short cooperative referential task that tests whether two independently initialized policies can learn a discrete communication protocol from shared reward.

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

## E01 model and task

The world samples `x ∈ {0,1,2,3}` uniformly. The sender observes `one_hot(x)` and samples a symbol `m ∈ {0,1,2,3}` from `πθ(m|x)`. The receiver observes only `one_hot(m)` and samples answer `a ∈ {0,1,2,3}` from `πφ(a|m)`. Reward is `r = 1[a=x]`. The policy-gradient loss for a minibatch is `L = -mean((r-b)(log πθ(m|x) + log πφ(a|m)))`, where `b` is an exponential moving reward baseline. Adam updates each policy independently. No stimulus label or correctness target enters either network.

Groups are no communication (constant channel input), random communication (uniform random messages), learned communication (the two policies above), and predefined protocol (the ideal reference `m=x, a=m`). The learned group is evaluated again after independently shuffling its messages across episodes. This tests whether the learned receiver depends on the sender's stimulus-conditioned message. Randomized finite samples and independent evaluation policies mean control estimates vary by seed.

`mutual_information_bits` is the plug-in estimate `Σ p(x,m) log₂[p(x,m)/(p(x)p(m))]`; it is upward biased for finite samples. The association table is stimulus by message. No claims about compositional language are made: E01 is a one-symbol referential task.

## Reproducibility

Each run stores the full config, seed list, Python/platform/PyTorch/NumPy versions, device and GPU name when applicable. Python, NumPy, and PyTorch RNGs are seeded. A dedicated CPU generator drives environment sampling and categorical action selection on both CPU and CUDA. This supports repeatability on the same stack; exact equality across hardware, OS and library versions is not promised. Each seed is an independent initialization and training run. Evaluation uses inference mode and never performs optimizer updates.

## Project shape

`world` owns stimulus sampling and observation encoding; `neural` owns policies; `experiment` owns learning and evaluation; `telemetry` owns SQLite; `report` produces a static local HTML analysis; `cli` composes those pieces. Memory, evolution, social worlds, and live visualization remain roadmap items, not empty packages.

See [architecture](docs/architecture/overview.md), [methodology](docs/research/methodology.md), [E01 protocol](docs/experiments/E01.md), [glossary](docs/research/glossary.md), [decisions](docs/adr/0001-e01-foundation.md), and [roadmap](docs/research/roadmap.md). The measured findings and limitations are recorded after execution in [E01 results](docs/experiments/E01-results.md).
