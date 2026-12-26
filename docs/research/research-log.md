# Research log

## Goal 02 initial run

The corpus is project-authored and small by design. The experiment tests engineering and records whether held-out token loss changes; no improvement or factual capability is assumed in advance. CUDA was not available through the current CPU-only PyTorch 2.12.1 environment. Results and generated checkpoints are kept outside Git under `results/`.

The completed run processed 51,200 tokens in 4.09 seconds on CPU. The language model improved over random initialization on held-out next-token loss but lost to a smoothed unigram baseline and answered 0/4 held-out factual probes with the expected term. Its generated strings were not readable. E02-Memory confirmed persistence and owner isolation for two separate synthetic facts after reopening SQLite; it did not demonstrate that the model could reliably use the facts.

The separate 20-seed E01 review placed random communication at 24.755% mean accuracy, close to the 25% uninformed reference. Learned communication averaged 82.308% with 14.111 percentage points sample standard deviation. No hyperparameters were adjusted in this review.
