# Development instructions

- Use Python 3.12+, PyTorch for all neural tensor, gradient, and optimizer code, and English for identifiers and documentation.
- Keep the simulation independent from model architecture. Receiver inputs must be derived exclusively from authorized channel messages.
- Use explicit, validated configuration and pass RNG state at boundaries. Record seed, configuration, software versions and device for every experiment.
- Evaluation must use inference mode and must not update parameters. Keep controls and causal interventions explicit in saved results.
- Add focused deterministic unit tests for behavioral contracts. Mark short end-to-end tests as integration tests. Do not assert stochastic convergence in unit tests.
- Run `python -m pytest`, `ruff check .`, and `mypy` before proposing changes. Format with `ruff format`.
- Avoid adding a dependency where the standard library already meets the need. Do not add empty roadmap modules or claim emergent behavior from a predefined protocol.
- Results and checkpoints are generated artifacts and should stay out of Git.
