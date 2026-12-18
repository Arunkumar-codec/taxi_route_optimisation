# DEVELOPMENT RULES
## Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

### 1. Purpose

This document defines the mandatory software development standards for the entire project.

All development phases must follow these rules to maintain:

- Consistent software architecture.
- Clean and maintainable code.
- Reusable modules.
- Reliable simulation behaviour.
- Correct Reinforcement Learning implementation.
- Reproducible experimental results.
- Proper testing and documentation.

These rules apply to all source code, modules, tests and application components.

---

### 2. Development Workflow

The project must be implemented sequentially according to the nine-phase roadmap.

For every phase:

1. Read PROJECT_OVERVIEW.md.
2. Read this DEVELOPMENT_RULES.md.
3. Read the instruction document for the current phase.
4. Inspect the existing project structure and implementation.
5. Identify dependencies on completed phases.
6. Implement only the current phase.
7. Write or update relevant tests.
8. Run the tests.
9. Fix implementation errors and test failures.
10. Update IMPLEMENTATION_STATUS.md.
11. Provide a completion report.

Do not automatically start the next phase.

Wait for explicit user approval before proceeding.

---

### 3. Architecture and Code Organization

Follow a modular, layered architecture.

Each module must have a clearly defined responsibility.

Separate:

- Simulation logic.
- Routing logic.
- Reinforcement Learning algorithms.
- Training operations.
- Evaluation operations.
- Visualization.
- User interface.

The simulation engine must not depend on Streamlit.

The RL agents must interact with the simulation through a clearly defined environment interface.

The visualization layer must receive data from the actual simulation and must not independently invent simulation states.

Avoid implementing the entire application in app.py.

Use app.py only as the main application entry point and navigation coordinator.

Do not create unnecessary abstractions or excessive numbers of files.

---

### 4. Python Coding Standards

Follow PEP 8 Python coding conventions.

Mandatory practices:

- Use descriptive variable and function names.
- Use snake_case for functions and variables.
- Use PascalCase for classes.
- Use uppercase names for constants.
- Keep functions focused on one responsibility.
- Avoid unnecessarily long functions.
- Avoid duplicated code.
- Use meaningful comments where logic is not self-explanatory.
- Use docstrings for public classes and functions.
- Add type hints to important functions and interfaces.
- Prefer explicit logic over unnecessarily complicated shortcuts.

Example:

Correct:

    def calculate_travel_time(distance: float, speed: float) -> float:
        return distance / speed

Avoid:

    def calc(d, s):
        return d / s

Use dataclasses or other suitable structured representations for simulation entities where appropriate.

---

### 5. Configuration Management

Do not hardcode important simulation parameters throughout the source code.

Centralize configurable parameters in config.py or appropriate configuration classes.

Examples:

- Grid dimensions.
- Number of taxis.
- Number of zones.
- Simulation duration.
- Passenger request arrival rate.
- Traffic multipliers.
- Reward coefficients.
- RL hyperparameters.
- Training episode count.
- Evaluation random seeds.

Provide sensible default values consistent with PROJECT_OVERVIEW.md.

Allow parameters to be changed without modifying core simulation logic.

Validate configuration values before starting a simulation or training session.

Avoid creating multiple conflicting sources of configuration.

---

### 6. Data Management

Use clearly defined data structures for:

- City intersections.
- Road connections.
- Taxis.
- Passenger requests.
- Traffic conditions.
- Simulation observations.
- Training metrics.
- Evaluation results.

Use unique IDs for taxis, passenger requests and other entities where necessary.

Maintain consistent data types and naming conventions.

Avoid passing loosely structured dictionaries between every module when a dedicated class or dataclass would provide better clarity.

Use Pandas for structured result processing and CSV export.

Do not use CSV files as the primary mechanism for communication between active simulation components.

---

### 7. Simulation Correctness

Simulation behaviour must be logically consistent.

Mandatory rules:

1. Taxi locations must correspond to valid city intersections.
2. Taxi movement must follow valid road connections.
3. A taxi cannot serve multiple passenger requests simultaneously.
4. An unavailable taxi cannot receive another assignment.
5. A passenger request must follow its defined lifecycle.
6. A completed request must not be completed again.
7. Passenger waiting time must be calculated consistently.
8. Empty distance must be recorded separately from passenger-carrying distance.
9. Traffic changes must affect travel-time calculations consistently.
10. Taxi movement and simulation time must remain synchronized.

Use deterministic random seeds when reproducibility is required.

Do not modify simulation state directly from visualization components.

All state changes must pass through the simulation engine.

---

### 8. Routing Implementation Rules

Dijkstra and A* must be implemented as independent routing components.

Both algorithms must:

- Work with the city graph.
- Use current road travel costs.
- Return valid routes when paths exist.
- Handle unreachable destinations.
- Calculate route travel costs consistently.

For A*, use a suitable admissible heuristic for the selected cost metric.

Do not assume geometric distance is automatically an admissible travel-time heuristic when road weights vary.

Test both algorithms against known graph examples and compare their results on equivalent inputs.

The RL agents must use these routing components through the simulation environment rather than independently implementing shortest-path algorithms.

---

### 9. Reinforcement Learning Implementation Rules

#### 9.1 General

The Q-Learning and DQN implementations must use the same underlying fleet simulation environment.

They must follow the agreed fleet-level decision-making responsibilities.

Do not mix environment logic with agent-specific learning logic.

The environment must expose a consistent interface for reset, observation, action execution, reward calculation and termination.

#### 9.2 Q-Learning

The Q-Learning implementation must:

- Maintain a Q-table.
- Use a documented state discretisation strategy.
- Implement epsilon-greedy action selection.
- Implement the standard Q-learning update equation.
- Support configurable hyperparameters.
- Save and load Q-tables.
- Record episode metrics.

Avoid creating an unnecessarily large state space without justification.

#### 9.3 DQN

The DQN implementation must:

- Use PyTorch.
- Separate the online and target networks.
- Implement an experience replay buffer.
- Use minibatch learning.
- Apply action masking correctly.
- Calculate target values consistently.
- Record training loss.
- Support checkpoint saving and loading.

Use appropriate device selection, supporting CPU and CUDA where available.

Handle model loading safely and validate model compatibility with the current observation and action dimensions.

#### 9.4 Action Masking

Invalid actions must not be selected.

Apply action masks during action selection.

For DQN, also apply valid-action masking when calculating next-state target values.

Handle states in which no meaningful dispatch or reposition action is available without producing invalid Q-value calculations.

#### 9.5 Reward Calculation

Reward must be derived from actual simulation events.

Record individual reward components separately.

Avoid accidentally counting the same passenger waiting time or distance multiple times.

Keep reward coefficients configurable and document their intended effect.

Do not tune evaluation results by changing reward calculations after observing test performance without documenting the change.

---

### 10. Training and Inference Separation

Training and inference must be separate operations.

Training may:

- Update Q-table values.
- Update neural network parameters.
- Update target networks.
- Update exploration parameters.
- Store training metrics.

Inference must:

- Load an existing trained model.
- Select actions using the trained policy.
- Execute actions in a new simulation.
- Record performance metrics.
- Preserve the loaded model parameters.

Inference must not silently start training or update model weights.

Evaluation must use models and scenarios with documented configurations.

---

### 11. Baseline Algorithm Rules

Implement Random Dispatch and Nearest Available Taxi independently of the RL agents.

All algorithms must use the same underlying simulation rules.

The baselines must not receive information unavailable to the RL methods in a way that unfairly biases the comparison.

Use the same scenario definitions, request streams, traffic conditions and initial fleet positions wherever practical.

Document any unavoidable differences.

Do not artificially weaken baseline algorithms to improve RL results.

---

### 12. Visualization Rules

Use Streamlit and Plotly for the application interface and charts.

All visualizations must be driven by real application data.

Mandatory rules:

- Do not use fake taxi positions.
- Do not use prerecorded movement animations.
- Do not fabricate passenger requests.
- Do not generate artificial training metrics for display.
- Do not display invented rewards or performance values.
- Do not show a model as trained unless its training process actually completed.
- Do not show an inference result unless the loaded policy actually executed.

The live simulation must visualize actual environment transitions.

Training charts must use recorded training metrics.

Evaluation charts must use actual evaluation results.

Keep rendering logic separate from simulation logic.

Avoid unnecessarily rerunning expensive simulations whenever Streamlit refreshes or reruns the application.

Use appropriate Streamlit state management and background execution strategies where required.

---

### 13. Model and Result Persistence

Save trained models and experiment results in organized directories.

Suggested structure:

    models/
        q_learning/
        dqn/

    results/
        training/
        evaluation/
        simulation_logs/

Each saved model should have associated metadata where practical:

- Algorithm name.
- Model version.
- Training configuration.
- Training episode count.
- Random seed.
- Observation dimensions or state representation.
- Action space information.
- Training date and relevant metrics.

Evaluation results should record:

- Algorithm.
- Scenario.
- Random seed.
- Configuration.
- Performance metrics.
- Model version.

Do not overwrite existing important models or results without explicit intention.

Use descriptive filenames.

---

### 14. Error Handling and Logging

Handle expected errors explicitly.

Examples:

- Invalid taxi ID.
- Invalid request ID.
- Invalid graph location.
- Unreachable destination.
- Invalid RL action.
- Missing model file.
- Incompatible model checkpoint.
- Invalid training configuration.
- Empty evaluation results.

Use Python logging rather than relying exclusively on print statements.

Provide meaningful error messages.

Do not silently ignore unexpected exceptions.

Avoid broad exception handling unless the error is logged and handled appropriately.

The application should not crash without a useful explanation when a recoverable user error occurs.

---

### 15. Testing Requirements

Use Pytest.

Write unit tests for individual components and integration tests for interactions between modules.

Testing must include:

- Normal operation.
- Boundary conditions.
- Invalid inputs.
- Empty states.
- Unreachable routes.
- Repeated operations.
- Simulation lifecycle transitions.
- Model saving and loading.
- Action masking.
- Training and inference separation.

Important simulation and RL logic must have automated tests.

Do not consider a phase complete merely because its source files have been created.

A phase is complete only when its acceptance criteria and relevant tests pass.

Do not claim tests passed unless they were actually executed.

---

### 16. Dependency Management

Maintain a requirements.txt file.

Use only libraries needed by the project.

Do not install unnecessary dependencies.

When adding a new dependency:

1. Explain why it is needed.
2. Add it to requirements.txt.
3. Use a compatible version or version range.
4. Avoid breaking existing functionality.

Do not replace an existing library or framework without a clear technical reason.

---

### 17. Performance and Resource Management

The simulation should be efficient enough to support repeated training and evaluation.

Avoid:

- Recalculating unchanged data unnecessarily.
- Repeatedly rebuilding the city graph.
- Excessive copying of large state objects.
- Unnecessary Streamlit reruns.
- Inefficient replay-buffer operations.
- Excessive chart rendering during training.

Keep simulation execution separate from visualization rendering.

Use profiling or measurement before making major performance optimizations.

Do not sacrifice simulation correctness for speed.

---

### 18. Documentation Standards

Maintain:

- README.md.
- PROJECT_OVERVIEW.md.
- DEVELOPMENT_RULES.md.
- ROADMAP.md.
- IMPLEMENTATION_STATUS.md.
- Phase-specific development documents.

Document important public interfaces and non-obvious implementation decisions.

Update documentation whenever a significant architectural decision or interface changes.

Do not create unnecessary documentation that duplicates existing files.

---

### 19. Git and Existing Code Protection

If the project uses Git:

- Preserve existing commits and branches.
- Do not force-push.
- Do not delete existing work without permission.
- Do not overwrite user-created files unnecessarily.
- Prefer small, logical changes.
- Keep generated models and large results out of version control where appropriate.

Before modifying important existing components, inspect how they are used elsewhere.

Preserve working implementations unless a change is necessary and justified.

---

### 20. Phase Completion Requirements

Every phase must finish with a completion report containing:

1. Phase number and name.
2. Summary of completed functionality.
3. Files created.
4. Files modified.
5. Important implementation decisions.
6. Tests executed.
7. Test results.
8. Known limitations.
9. Remaining issues.
10. Confirmation against acceptance criteria.

Update IMPLEMENTATION_STATUS.md with the actual implementation state.

If a requirement cannot be completed, explain why instead of claiming completion.

Do not proceed to the next phase without explicit user approval.

---

### 21. Final Development Principle

The main priority is to develop a correct, modular, reproducible and academically defensible research prototype.

Prioritize:

1. Correct functionality.
2. Simulation accuracy.
3. RL implementation correctness.
4. Testability.
5. Reproducibility.
6. Maintainability.
7. Performance.
8. User interface quality.

Do not prioritize visual appearance over functional correctness.

Do not add features outside the agreed project scope without approval.

Always build on verified earlier phases rather than recreating the project from scratch.