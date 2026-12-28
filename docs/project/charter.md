# GENESIS project charter

## Purpose

GENESIS investigates whether small, resource-bounded artificial agents can learn over time, retain useful knowledge, and improve collective performance through controlled information exchange. The project studies mechanisms and outcomes; it does not assume that human-like traits or social structures will emerge.

## Scientific principles

The permanent research pillars are continual learning, knowledge retention, collective intelligence, efficient communication, owner-scoped and controlled shared memory, cultural and generational evolution, computational efficiency, embodied intelligence, and transfer between virtual and physical environments.

The researcher defines environmental rules, not desired social behavior. Emotions, personalities, friendship, leadership, professions, hierarchy, religion, organizations, and mandatory cooperation are not programmed as agent traits. Hand-coded policies are allowed only as identified controls or references. Protocols are labeled predefined; messages alone are not evidence of learning or emergence.

Every result distinguishes programmed behavior, learned behavior, observed behavior, interpretation, and untested hypotheses. Negative and inconclusive results are retained. A memory lookup is external retrieval, not neural learning. Inference is isolated from training, and agents observe only authorized channel messages and their own environment observations.

## Architecture and change control

GENESIS remains a local modular monolith. Cognition, memory, communication, body interfaces, and environments have explicit boundaries. Genesis LM is one experimental model and optional language interface, not the required decision center. The environment owns its state and resolves simultaneous actions; agents receive observations through a defined interface.

The Goal 03 graph-world baseline keeps one tabular action-value policy per individual and updates it from local sensor state and recorded action consequences. That is an explicit learned mechanism with a hand-specified reward function, not evidence of social emergence. Environment snapshots preserve learning state and execution identity so a resumed run can be compared with an uninterrupted trajectory.

This charter is the canonical statement of scientific identity. `AGENTS.md` is the canonical development policy. Architecture, methodology, and roadmap documents link to this charter rather than duplicate its normative text. A significant change to the scientific direction requires a documented rationale and explicit project decision before implementation.

## Roadmap

- Goal 01: communication and learning foundations.
- Goal 02: internal language-model, data, and individual-memory foundations.
- Goal 03: continual learning, collective knowledge acquisition, persistent shared world, and scientific visualization.
- Goal 04: bounded digital generations, inheritance, mutation, selection, lineages, and multigenerational cultural transmission.
- Goal 05: neural and computational efficiency comparisons.
- Long term: embodied intelligence and carefully evaluated sim-to-real transfer.

Future roadmap items are not claims about current capabilities. Physical hardware control is outside the scope of this charter's Goal 03 work.
