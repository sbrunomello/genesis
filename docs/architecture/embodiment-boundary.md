# Cognition, body, and environment boundary

Goal 03 keeps the policy input and action request separate from graph-world state. `WorldObservation` is produced for one agent and contains its current local sensor output, adjacent actuator choices, energy and locally visible resources. `SharedWorld` does not pass its complete resource map to a policy. The Q-state encoder uses only local resource cues and energy; it excludes graph node names. `AgentAction` is an actuator request such as `move-left`, `move-right`, `collect`, `wait`, or `communicate`. The world adapter validates and resolves requests, records consequences, advances discrete time, and returns reward feedback to the individual learner.

This is a first functional contract, not a completed physical-body abstraction. The graph adapter maps relative movement actions to ring neighbors. A different simulated or physical body would need its own adapter to map sensors and actuator commands to these contracts; it would not receive access to the graph's resource state.

## Future Embodiment Runtime integration

An eventual adapter could connect to Embodiment Runtime without importing map-specific cognition into a rover or manipulator policy:

- A rover adapter could convert range, odometry and resource sensor messages into timestamped local observations, then map abstract movement requests into bounded velocity or waypoint commands.
- A manipulator adapter could convert camera/tactile readings and joint state into local affordance observations, then map an action request into a calibrated motion primitive.
- Both adapters would return measured consequences and timestamps so delayed, failed or partial actions remain visible to the learner and event log.

Before physical execution, adapters would need unit and frame conversion, calibration, sensor-noise models, latency handling, actuator saturation, collision limits and a separate safety supervisor. Sim-to-real transfer is an empirical question; no transfer result is claimed and this goal does not control physical hardware.
