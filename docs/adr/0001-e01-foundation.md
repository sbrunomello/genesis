# ADR 0001: Minimal E01 foundation

**Status:** Accepted.

Use a local Python modular monolith, PyTorch policies, standard-library CLI and SQLite, with post-run static HTML. This keeps the first experiment reproducible and independently runnable without a server or distributed stack. Use one shared moving-baseline REINFORCE objective because each episode has a single terminal reward and the action sequence is short. Use independent categorical MLPs to make message semantics learnable rather than encoded.

The finite-state symbols are sampled through a dedicated CPU RNG even when tensor inference runs on CUDA. This preserves a common action-sampling path and reduces cross-device RNG differences, without claiming full cross-platform determinism. NumPy is retained for contingency aggregation and mutual information; no dataframe or plotting dependency is needed for the initial report.
