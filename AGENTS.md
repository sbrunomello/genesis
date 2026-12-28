# Development instructions

- Use Python 3.12+, PyTorch for all neural tensor, gradient, and optimizer code, and English for identifiers and documentation.
- Keep the simulation independent from model architecture. Receiver inputs must be derived exclusively from authorized channel messages.
- Use explicit, validated configuration and pass RNG state at boundaries. Record seed, configuration, software versions and device for every experiment.
- Evaluation must use inference mode and must not update parameters. Keep controls and causal interventions explicit in saved results.
- Add focused deterministic unit tests for behavioral contracts. Mark short end-to-end tests as integration tests. Do not assert stochastic convergence in unit tests.
- Run `python -m pytest`, `ruff check .`, and `mypy` before proposing changes. Format with `ruff format`.
- Avoid adding a dependency where the standard library already meets the need. Do not add empty roadmap modules or claim emergent behavior from a predefined protocol.
- Results and checkpoints are generated artifacts and should stay out of Git.
- Keep Goal 02 data sources and generated corpus manifests traceable; project-authored starter data is CC0-1.0 and must not be represented as an external corpus.
- Genesis LM inference must run with inference mode and must not mutate the shared base model. Individual memories remain owner-scoped in SQLite; memory retrieval does not constitute neural learning.
- Preserve the E01 channel boundary: receivers may only observe authorized channel messages.
- Treat [`docs/project/charter.md`](docs/project/charter.md) as the canonical statement of project purpose and scientific principles; consult it when changing research design instead of duplicating it here.
- Keep simulation inputs architecture-independent. Policy observations contain only the agent's local sensors, owner-scoped current/historical memory, and messages delivered through an authorized channel.
- Record semantic evidence with observation time, receipt time, source and validity; stale indirect evidence must not replace a newer direct observation.
- Model communication as a selected, bounded, costly action with explicit recipient authorization and logged delivery. Keep autonomous communication separate from predefined and content-intervention controls.
- World actions must be validated, resource amounts and energy must remain nonnegative, and event replay must derive temporal views only from events at or before the selected step.

## Scientific evidence and project history

- For every experiment and completed goal, keep a chronological record of hypotheses, decisions, discoveries, failures, and results. Record events close to when they happen; distinguish observation from interpretation.
- Preserve real logs, validated configurations, metrics, and checkpoints with unique run IDs. Associate each item with its goal, experiment, seed (or explicit `not applicable`), UTC date, and exact Git commit. If historical commit identity cannot be verified, record `unknown` and retain available source hashes instead of guessing.
- Capture genuine screenshots of relevant interfaces, reports, plots, and experiments when those views are available. Record capture time and source. Never fabricate screenshots, results, dialogue, or agent behavior; state when an artifact was unavailable.
- Export scientific plots at publication resolution (at least 300 DPI for raster output; prefer vector output when suitable), and retain the plotting inputs and settings needed to reproduce them.
- Record relevant agent dialogue and observed behavior using dated excerpts or summaries with links to the source transcript when available. Do not reconstruct missing dialogue.
- Keep a concise narrative of project evolution and flag observed events that may support future technical articles or documentary videos. Label possible story leads as editorial suggestions, separate from scientific claims.
- Organize evidence chronologically under `results/evidence/goal-<NN>/<experiment>/<run-id>/`. Keep large files, screenshots, reports, raw logs, and checkpoints out of Git. Track only lightweight policy, schemas, indexes, and reproducibility instructions in Git.
- Automate evidence collection where it fits the experiment workflow. At minimum, create a manifest with hashes, run identity, seed, UTC creation time, Git commit, dirty-worktree status, configuration, software/device metadata, and artifact paths. Do not let evidence work displace implementation or focused validation.
