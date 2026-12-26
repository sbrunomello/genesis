# Cognition, body, and environment boundary

Goal 03 keeps the policy input and action request separate from graph-world state. `WorldObservation` and `AgentAction` live in `world_contracts.py`, which has no dependency on the graph implementation. `SharedWorld` passes each policy a local observation and action consequences. It retains a transition until the environment has applied the next scheduled environmental updates and authorized message deliveries, then supplies the actual next decision observation to learning. The policy never receives the complete resource map. The default `TabularQPolicy` owns an individual's Q table and bounded experience history; its state encoder uses local resource cues and energy, excluding graph node names. A policy factory can inject a different implementation without changing the environment engine.

Snapshot format version 4 stores each policy's tagged document, pending transition, pending messages, RNG states, memory and individual body state. Readers migrate format versions 2 and 3. Historical format 2 lacks per-agent policy RNG states, so loading preserves state and identity but does not claim exact continuation parity. The current resume registry reconstructs `tabular_q`; injected experimental policy types can run in memory but need an explicit serializer before they can be resumed. Action proposals are structurally validated before resolution; environmental failures are recorded as outcomes. A valid round resolves all action consequences before the discrete clock advances.

This is a first functional contract, not a completed physical-body abstraction. The graph adapter maps relative movement actions to ring neighbors. A different simulated or physical body would need its own adapter to map sensors and actuator commands to these contracts; it would not receive access to the graph's resource state.

## Future Embodiment Runtime integration

An eventual adapter could connect to Embodiment Runtime without importing map-specific cognition into a rover or manipulator policy:

- A rover adapter could convert range, odometry and resource sensor messages into timestamped local observations, then map abstract movement requests into bounded velocity or waypoint commands.
- A manipulator adapter could convert camera/tactile readings and joint state into local affordance observations, then map an action request into a calibrated motion primitive.
- Both adapters would return measured consequences and timestamps so delayed, failed or partial actions remain visible to the learner and event log.

Before physical execution, adapters would need unit and frame conversion, calibration, sensor-noise models, latency handling, actuator saturation, collision limits and a separate safety supervisor. Sim-to-real transfer is an empirical question; no transfer result is claimed and this goal does not control physical hardware.
