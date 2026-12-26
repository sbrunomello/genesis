# Research log

## 2026-12-26 — Goal 02 validation

Hypothesis: a small randomly initialized causal model may improve held-out next-token prediction on the selected project-authored corpus; no factual capability is assumed. Decision: preserve a deterministic document-level train/validation/test split and compare against random and smoothed unigram baselines. Discovery: the model's held-out loss improved from random initialization, but the unigram baseline remained better. CUDA was unavailable in the primary CPU PyTorch 2.12.1 environment, so an isolated environment with the pinned CUDA 13 wheel was used to run a second actual RTX 3050 experiment.

The final CPU run processed 51,200 tokens in 3.68 seconds, and the CUDA run processed the same token count in 2.71 seconds. CUDA allocator peak was 22,016,000 bytes. The evaluation ran in inference mode on the untouched 239-token test split. The CPU/CUDA trained losses were 6.143/6.081; both were worse than the unigram loss 4.495. Both devices scored 0/3 expected terms in held-out factual probes, and generated output was malformed. These are failures for useful generation, not evidence of factual competence. The evaluation now exports an SVG vector plot directly from measured loss values.

E02-Memory confirmed persistence and owner isolation for two synthetic facts after the SQLite store was reopened. Each owner retrieved its own fact and each fact was inserted into its own prompt. The model answered 0/2 correctly with memory and 0/2 without it. No historical agent-transcript file was available for Goal 01; the current experiment's observed outputs are preserved in run JSON rather than reconstructed dialogue.

Goal 01 evidence backfill recovered four real SQLite runs, the available HTML report, configurations, and checkpoints under `results/evidence/goal-01/`. Historical commit identity and screenshots were unavailable; these gaps are recorded instead of inferred. The report HTML could not be opened for screenshot capture in the available browser environment, so no screenshot was created. A potential article/video narrative is the progression from a five-seed E01 run to a predeclared twenty-seed review, including the weak seed and message-shuffle intervention; this remains an editorial lead, not a new scientific claim.

The separate 20-seed E01 review placed random communication at 24.755% mean accuracy, close to the 25% uninformed reference. Learned communication averaged 82.308% with 14.111 percentage points sample standard deviation. No hyperparameters were adjusted in this review.
