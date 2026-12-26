# Architecture overview

Genesis v0.1 is a modular monolith with in-process boundaries. `world.py` samples uniform stimuli and exposes one-hot encoding. It does not import PyTorch model classes. `neural.py` contains two independent policy modules. `experiment.py` orchestrates REINFORCE, group conditions, evaluation, and metrics. `telemetry.py` persists immutable run configuration plus per-group/per-seed JSON observations in SQLite. `report.py` reads records and emits a self-contained HTML file. `cli.py` is the composition root.

The receiver boundary is the channel symbol tensor only. It has no reference to environment state. The transmitter and receiver use separate modules and optimizers. Training and evaluation are distinct code paths; evaluation uses `torch.inference_mode()` and argmax for receiver reporting. The learned sender still samples a message during evaluation, reflecting its policy distribution.

SQLite is sufficient for the present scale and avoids redundant event stores. Large episode-level telemetry and Parquet are deferred until measured volume warrants them. Visualization is generated after training; headless execution has no browser or server dependency. CUDA can accelerate tensor work, but CPU is the reference because this model is small and launch/synchronization overhead may dominate.

Known v0.1 boundary: controls are evaluated with independently initialized frozen receiver models; the no-communication and random-channel receiver cannot obtain stimulus information. Only the learned pair is optimized. Training budget metadata records equal episode count, while optimizer updates are applicable only to the learned condition. This makes the learned-versus-control inference contrast useful but not a compute-matched neural-training comparison.
