# DEVELOPMENT ROADMAP
## Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

### 1. Purpose

This document defines the nine-phase development roadmap for the project.

The project must be developed sequentially, with each phase building on the verified implementation of previous phases.

Each phase has:
- Development objective.
- Main implementation tasks.
- Expected deliverables.
- Dependencies.
- Completion criteria.

Detailed implementation requirements are maintained separately in the corresponding phase instruction documents.

### 2. Development Rules

1. Follow the phases in the specified order.
2. Read PROJECT_OVERVIEW.md and DEVELOPMENT_RULES.md before implementing a phase.
3. Read only the relevant phase instruction document for the current implementation task.
4. Inspect existing code before creating or modifying files.
5. Reuse working components from completed phases.
6. Do not implement future-phase functionality prematurely.
7. Test each phase independently.
8. Fix relevant test failures before proceeding.
9. Update IMPLEMENTATION_STATUS.md after every completed phase.
10. Wait for explicit user approval before starting the next phase.

---

### 3. Phase Overview

| Phase | Name | Main Deliverable |
|---|---|---|
| 1 | City Map and Road Network | Working city graph and routing algorithms |
| 2 | Taxi and Passenger Simulation | Functional taxi fleet and passenger lifecycle |
| 3 | Dynamic Traffic Simulation | Traffic-aware taxi simulation |
| 4 | RL Environment | Tested RL-compatible fleet environment |
| 5 | Q-Learning | Trained tabular Q-Learning agent |
| 6 | DQN | Trained Deep Q-Network agent |
| 7 | Streamlit Application | Interactive training and simulation interface |
| 8 | Inference and Evaluation | Model inference and algorithm comparison |
| 9 | Testing and Documentation | Integrated, tested and documented project |

---

### 4. Detailed Phase Roadmap

## PHASE 01 — CITY MAP AND ROAD NETWORK

**Objective:**

Develop the simulated urban city map as a connected graph and implement the shortest-path routing algorithms.

**Main tasks:**

- Create the 10 × 10 grid city.
- Generate 100 intersections.
- Establish valid road connections.
- Assign road distances and base travel times.
- Create 16 fleet management zones.
- Implement graph connectivity checks.
- Implement Dijkstra's algorithm.
- Implement A* search.
- Test routing using known graph examples.

**Expected deliverables:**

- City graph module.
- Road network representation.
- Zone mapping.
- Dijkstra implementation.
- A* implementation.
- Unit tests.

**Dependencies:** None.

**Completion criteria:**

- City contains 100 valid intersections.
- Road network is connected under the default configuration.
- Zone mapping covers all intersections.
- Both routing algorithms return valid shortest paths for tested cases.
- Unreachable routes are handled correctly.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_01_CITY_MAP.md

---

## PHASE 02 — TAXI AND PASSENGER SIMULATION

**Objective:**

Develop the basic fleet simulation with 10 taxis and continuously generated passenger requests.

**Main tasks:**

- Implement the Taxi entity.
- Implement the PassengerRequest entity.
- Initialize 10 taxis.
- Generate passenger requests using a Poisson arrival process.
- Implement taxi availability and assignment.
- Implement passenger pickup.
- Implement passenger transportation.
- Implement trip completion.
- Track passenger waiting time.
- Track taxi distance and trip statistics.
- Implement request cancellation or unserved-request handling where appropriate.

**Expected deliverables:**

- Taxi management module.
- Passenger request module.
- Request generator.
- Basic fleet simulation.
- Taxi assignment logic.
- Simulation lifecycle tests.

**Dependencies:**

- Phase 01: City map and routing.

**Completion criteria:**

- Ten taxis operate on the city network.
- Requests are generated continuously.
- Taxis can receive assignments and complete passenger trips.
- Request lifecycle transitions are valid.
- Taxi statuses are updated correctly.
- Waiting time and distance metrics are recorded.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_02_TAXI_SIMULATION.md

---

## PHASE 03 — DYNAMIC TRAFFIC SIMULATION

**Objective:**

Introduce changing traffic conditions into the city network and integrate them with taxi movement and route calculations.

**Main tasks:**

- Implement traffic management.
- Define low, medium and high traffic conditions.
- Assign traffic multipliers to roads.
- Update traffic over simulation time.
- Calculate current road travel times.
- Integrate traffic with Dijkstra and A* routing.
- Ensure taxi movement remains consistent when traffic changes.
- Record traffic-related simulation data.

**Expected deliverables:**

- Traffic manager.
- Dynamic road travel-time calculation.
- Traffic-aware routing integration.
- Updated taxi movement logic.
- Traffic simulation tests.

**Dependencies:**

- Phase 01: City map and routing.
- Phase 02: Taxi and passenger simulation.

**Completion criteria:**

- Traffic conditions change during simulation.
- Road travel times respond to traffic changes.
- Taxi travel time reflects current road conditions.
- Taxi movement remains logically consistent.
- Existing taxi and passenger functionality continues working.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_03_DYNAMIC_TRAFFIC.md

---

## PHASE 04 — REINFORCEMENT LEARNING ENVIRONMENT

**Objective:**

Convert the fleet simulation into an RL-compatible environment that supports fleet-level dispatching and repositioning decisions.

**Main tasks:**

- Define the environment interface.
- Implement environment reset and step operations.
- Design the RL observation.
- Implement Q-Learning state discretisation support.
- Define the 18-action fleet action space.
- Implement dispatch decision handling.
- Implement taxi repositioning.
- Implement action masking.
- Implement the reward function.
- Implement episode termination.
- Record reward components and environment metrics.

**Expected deliverables:**

- Fleet RL environment.
- State encoder.
- Action definitions.
- Action masking.
- Reward calculation.
- Environment tests.

**Dependencies:**

- Phase 01: City map and routing.
- Phase 02: Taxi and passenger simulation.
- Phase 03: Dynamic traffic simulation.

**Completion criteria:**

- Environment supports reset and step.
- Observation contains required fleet and demand information.
- All 18 actions have documented behaviour.
- Invalid actions are handled safely.
- Reward components are calculated from actual simulation events.
- Environment produces valid transitions.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_04_RL_ENVIRONMENT.md

---

## PHASE 05 — Q-LEARNING IMPLEMENTATION

**Objective:**

Implement and train a tabular Q-Learning agent using the fleet RL environment.

**Main tasks:**

- Implement the Q-table.
- Implement state discretisation.
- Implement epsilon-greedy action selection.
- Implement the Q-learning update equation.
- Integrate action masking.
- Implement episode-based training.
- Record training rewards and metrics.
- Implement epsilon decay.
- Save trained Q-tables.
- Load saved models.
- Support inference without training.

**Expected deliverables:**

- Q-Learning agent.
- Training module.
- Metrics logger.
- Model persistence.
- Q-Learning tests.

**Dependencies:**

- Phase 04: RL environment.

**Completion criteria:**

- Agent interacts correctly with the environment.
- Q-values update using the correct equation.
- Invalid actions are not selected.
- Training metrics are recorded.
- Q-table saving and loading work.
- Inference does not modify the trained Q-table.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_05_Q_LEARNING.md

---

## PHASE 06 — DEEP Q-NETWORK IMPLEMENTATION

**Objective:**

Implement and train a DQN agent using PyTorch and the fleet RL environment.

**Main tasks:**

- Implement the neural network.
- Define numerical observation representation.
- Implement the replay buffer.
- Implement online and target networks.
- Implement epsilon-greedy action selection.
- Implement minibatch training.
- Implement target Q-value calculation.
- Integrate action masking.
- Record training loss and reward.
- Save and load model checkpoints.
- Support inference without training.

**Expected deliverables:**

- DQN agent.
- Neural network architecture.
- Replay buffer.
- Training module.
- Model checkpoint management.
- DQN tests.

**Dependencies:**

- Phase 04: RL environment.

**Completion criteria:**

- DQN interacts correctly with the environment.
- Experience replay operates correctly.
- Target network updates work.
- Invalid actions are masked during selection and target calculation.
- Training loss is recorded.
- Model saving and loading work.
- Inference does not modify model parameters.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_06_DQN.md

---

## PHASE 07 — STREAMLIT APPLICATION AND VISUALIZATION

**Objective:**

Develop the interactive application for monitoring the fleet, visualizing simulations and managing RL training.

**Main tasks:**

- Create the Streamlit application structure.
- Develop the overview dashboard.
- Develop the RL training centre.
- Develop the live fleet simulation visualization.
- Display the city grid.
- Display taxi positions and routes.
- Display passenger requests.
- Display dynamic traffic.
- Display training metrics.
- Integrate actual simulation data with visualization.
- Implement application state management.

**Expected deliverables:**

- Streamlit application.
- Overview dashboard.
- Training interface.
- Live simulation interface.
- Interactive charts.
- Application navigation.

**Dependencies:**

- Phase 01: City map and routing.
- Phase 02: Taxi and passenger simulation.
- Phase 03: Dynamic traffic.
- Phase 04: RL environment.
- Phase 05: Q-Learning.
- Phase 06: DQN.

**Completion criteria:**

- Application starts successfully.
- Main pages are accessible.
- Simulation visualization displays actual environment state.
- Training charts display recorded training metrics.
- Taxi movement is synchronized with simulation transitions.
- Existing simulation and training functionality remains operational.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_07_STREAMLIT_UI.md

---

## PHASE 08 — MODEL INFERENCE AND EXPERIMENTAL EVALUATION

**Objective:**

Develop the final model inference workflow and evaluate the RL approaches against conventional dispatching strategies.

**Main tasks:**

- Implement trained-model selection.
- Load saved Q-Learning models.
- Load saved DQN models.
- Execute inference in new scenarios.
- Ensure inference does not perform training.
- Implement Random Dispatch baseline.
- Implement Nearest Available Taxi baseline.
- Define evaluation scenarios.
- Run multiple evaluation seeds.
- Evaluate trained algorithms on unseen scenarios.
- Record performance metrics.
- Compare algorithm results.
- Generate charts and summary reports.
- Export results as CSV.

**Expected deliverables:**

- Inference manager.
- Baseline implementations.
- Evaluation framework.
- Comparison reports.
- Evaluation charts.
- CSV export.

**Dependencies:**

- Phase 05: Q-Learning.
- Phase 06: DQN.
- Phase 07: Streamlit application.
- Earlier simulation and environment phases.

**Completion criteria:**

- Trained models can be loaded and executed.
- Inference does not update model parameters.
- Both baseline methods operate correctly.
- All algorithms are evaluated under comparable conditions.
- Multiple seeds are supported.
- Evaluation metrics are recorded correctly.
- Results can be compared and exported.
- Relevant tests pass.

**Detailed instruction file:**

phase_prompts/PHASE_08_INFERENCE_EVALUATION.md

---

## PHASE 09 — TESTING, INTEGRATION AND DOCUMENTATION

**Objective:**

Perform final integration, system testing, defect correction and project documentation.

**Main tasks:**

- Review the complete project architecture.
- Run all unit tests.
- Run integration tests.
- Test the complete simulation workflow.
- Test Q-Learning training.
- Test DQN training.
- Test model persistence.
- Test inference.
- Test baseline evaluation.
- Verify result generation and CSV export.
- Check application stability.
- Fix identified defects.
- Verify reproducibility.
- Update README.md.
- Prepare technical documentation.
- Prepare final project demonstration.

**Expected deliverables:**

- Fully integrated application.
- Complete automated test suite.
- Updated project documentation.
- Final experiment results.
- Known limitations report.
- Demonstration-ready project.

**Dependencies:**

- All previous phases.

**Completion criteria:**

- All critical application workflows operate correctly.
- Critical test failures are resolved.
- Training and inference are separated.
- Simulation behaviour is consistent.
- Results are reproducible under documented conditions.
- Documentation reflects the actual implementation.
- Known limitations are clearly reported.

**Detailed instruction file:**

phase_prompts/PHASE_09_TESTING_DOCUMENTATION.md

---

### 5. Phase Dependency Summary

The required development dependency sequence is:

Phase 01 → Phase 02 → Phase 03 → Phase 04

After Phase 04, the RL algorithm implementations can be developed independently:

Phase 04 → Phase 05 (Q-Learning)

Phase 04 → Phase 06 (DQN)

Once both RL implementations are complete:

Phases 01–06 → Phase 07 (Application)

Phase 07 and trained models → Phase 08 (Inference and Evaluation)

All previous phases → Phase 09 (Final Integration)

Although some phases could technically be developed in parallel, sequential development is preferred for this project to simplify integration and debugging.

---

### 6. Completion and Approval Process

At the end of every phase, OpenCode must:

1. Summarize implemented functionality.
2. List created and modified files.
3. Run relevant automated tests.
4. Report actual test results.
5. Identify known limitations.
6. Update IMPLEMENTATION_STATUS.md.
7. Confirm whether the phase acceptance criteria have been satisfied.

A phase must not be marked complete when critical requirements remain unimplemented or relevant tests are failing.

The user must explicitly approve moving to the next phase.

---

### 7. Project-Wide Completion Goal

At the end of Phase 09, the project should provide a complete simulation-based intelligent taxi fleet management system with:

- A 10 × 10 urban road network.
- Ten simulated taxis.
- Continuous passenger requests.
- Dynamic traffic.
- Dijkstra and A* routing.
- Q-Learning fleet management.
- DQN fleet management.
- Conventional dispatching baselines.
- Interactive Streamlit visualization.
- Actual model inference.
- Reproducible experimental evaluation.
- Performance comparison and CSV reporting.
- Automated tests and technical documentation.

The final research outcome must be based on measured experimental results, not assumed algorithm superiority.