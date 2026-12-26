# Experimental methodology

Every run records a unique run identifier, full configuration, seeds, software and platform versions, device, neural architecture, parameter count, training duration, evaluation accuracy, message counts, stimulus-message contingency table, plug-in mutual information, and causal shuffle accuracy. Seeds independently initialize both policies and environment sampling.

Goal 03 runs record task-specific fields. E03A stores phase acquisition/retention accuracy and matched neural update counts; exact external lookup is reported as structured-memory behavior, not a neural model. E03B records its intervention, authorized messages, agent actions, and outcomes. The oracle is a privileged reference. See [E03](../experiments/E03.md) and the [canonical project charter](../project/charter.md).

The primary dependent variable is held-out stochastic-policy task accuracy. The independent variable is channel condition (no channel, random channel, learned channel, predefined protocol). The ideal predefined protocol is a positive reference, not evidence of learning. The chance reference for an uninformed answer is 0.25. The causal analysis shuffles the learned sender's evaluation messages and measures the same receiver's accuracy.

Training and evaluation use disjoint episode draws. No optimizer is called during evaluation. Seeds are the replicate unit. Report mean, sample standard deviation, and a 95% Student-t interval across seeds; with three to five seeds this interval is descriptive and has substantial uncertainty. Do not interpret an individual seed as evidence. The mutual-information estimate uses the evaluation contingency table and has finite-sample bias.

Same-stack seeds are controlled for Python, NumPy, PyTorch, and environment RNGs. Cross-device and cross-version deterministic equivalence is not claimed. CUDA timing includes synchronization for the measured evaluation boundary where available. CPU memory is omitted because portable process-level peak-memory measurement is not reliable with the standard library alone; CUDA peak allocator memory is available on CUDA runs.
