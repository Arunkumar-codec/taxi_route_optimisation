# PHASE DEVELOPMENT GUIDE
## Project: Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

## 1. Development Instructions

Develop this project phase by phase using the requirements below.

**Follow these rules throughout development:**
- Implement only the features listed in the current phase.
- Do not add unnecessary features or functionalities.
- Do not overengineer or introduce unnecessary abstractions.
- Reuse existing code wherever possible.
- Keep the implementation simple and understandable.
- Do not start the next phase until the current phase is completed and approved.
- Test the current phase before marking it complete.
- Update the project status after each phase.
- Do not implement future-phase features early.

## 2. Project Configuration

Use the following agreed configuration:

| Item | Requirement |
|---|---|
| City network | 10 × 10 grid (100 intersections) |
| Zones | 16 |
| Taxi fleet | 10 taxis |
| RL algorithms | Q-Learning and DQN |
| Traffic | Dynamic traffic conditions |
| Passenger requests | Continuous stochastic requests |
| Routing | Dijkstra and A* |
| Baselines | Random and nearest available taxi |
| Programming language | Python |
| Main libraries | NumPy, Pandas, NetworkX, PyTorch |
| Interface | Streamlit |
| Charts | Plotly |
| Data storage | CSV |
| Testing | Pytest |

## 3. Development Phases

### Phase 1: City Map and Routing

Develop the basic city network.

Required:
- Create a 10 × 10 grid containing 100 intersections.
- Divide the city into 16 zones.
- Connect intersections with roads.
- Implement Dijkstra and A* for shortest-path calculation.
- Calculate route distance and estimated travel time.

**Completion:** The city network and both routing algorithms work correctly.

### Phase 2: Taxi Fleet and Passenger Simulation

Develop the basic taxi and passenger simulation.

Required:
- Create 10 taxis with initial positions.
- Generate continuous passenger requests.
- Assign available taxis to passenger requests.
- Simulate taxi movement to pickup and destination.
- Update taxi and passenger statuses.
- Track waiting time, journey time and completed trips.

Taxi statuses:
- Idle
- To pickup
- Occupied

Passenger request lifecycle:
- Waiting
- Assigned
- Pickup reached
- Completed

**Completion:** Taxis can receive assignments, pick up passengers and complete journeys.

### Phase 3: Dynamic Traffic Simulation

Introduce changing traffic conditions.

Required:
- Implement low, medium and high traffic conditions.
- Allow road travel times to change during simulation.
- Make routing use current road travel times.
- Track traffic conditions during simulation.

Use the following initial traffic multipliers:

| Traffic condition | Travel-time multiplier |
|---|---:|
| Low | 1.0 |
| Medium | 1.5 |
| High | 2.0 |

Use:

`Travel Time = Base Travel Time × Traffic Multiplier`

These values are simulation assumptions.

**Completion:** Traffic changes affect travel times and taxi journeys.

### Phase 4: Reinforcement Learning Environment

Create the environment required by both RL algorithms.

Required:
- Define the environment state.
- Implement the 18 discrete actions.
- Implement action masking for infeasible actions.
- Define the reward function.
- Implement environment reset and step operations.
- Return the next state, reward and episode termination status.

Action design:

| Action | Description |
|---|---|
| 0 | Dispatch the best feasible taxi-request pair |
| 1–16 | Reposition an eligible idle taxi toward one of the 16 zones |
| 17 | Wait |

For dispatch, use a deterministic helper to select the best feasible taxi-request pair using current estimated travel time and waiting time.

For repositioning, select an eligible idle taxi using a consistent documented rule.

The RL agent decides when to dispatch, where to reposition, or whether to wait. The helper handles the specific taxi-request selection.

Include reward components for:
- Passenger waiting time.
- Empty taxi distance.
- Operating cost.
- Successful passenger trips.
- Unserved or cancelled requests, where applicable.

Avoid counting the same waiting time repeatedly.

**Completion:** The environment works independently and supports all 18 actions.

### Phase 5: Q-Learning Implementation

Implement the Q-Learning agent.

Required:
- Create a compact discretised state representation.
- Implement the Q-table.
- Implement action selection using epsilon-greedy.
- Implement Q-value updates.
- Apply action masking.
- Train the agent using the environment.
- Record training rewards and performance metrics.
- Save and load the trained model.
- Support inference using the saved model.

**Completion:** Q-Learning can train, save, load and make decisions.

### Phase 6: Deep Q-Network Implementation

Implement the DQN agent.

Required:
- Create a neural network that outputs 18 action values.
- Implement experience replay.
- Implement a target network.
- Implement epsilon-greedy action selection.
- Apply action masking.
- Implement DQN training.
- Record training rewards, loss and performance metrics.
- Save and load the trained model.
- Support inference using the saved model.

**Completion:** DQN can train, save, load and make decisions.

### Phase 7: Streamlit Application

Develop the project interface with these five sections.

**1. Overview Dashboard**
- Total taxis and their statuses.
- Passenger request statistics.
- Completed trips.
- Average waiting time.
- Taxi utilisation.
- Empty distance and operating cost.

**2. RL Training Centre**
- Select Q-Learning or DQN.
- Configure necessary training parameters.
- Start training.
- Display actual training rewards and performance metrics.
- Display epsilon and DQN loss where applicable.

**3. Live Fleet Simulation**
- Display the 10 × 10 city grid.
- Show taxi and passenger locations.
- Show taxi routes and traffic conditions.
- Display actual taxi movements and decisions.

**4. Trained Model Inference**
- Select a saved Q-Learning or DQN model.
- Load the model.
- Run it on a new simulation scenario.
- Display its decisions and performance.
- Do not retrain or update model parameters during inference.

**5. Evaluation and Reports**
- Compare all four approaches.
- Display performance comparison charts.
- Allow results to be exported as CSV.

All visualisations must use actual simulation and training data. Do not use fake or prerecorded results.

**Completion:** All five application sections work with the implemented project components.

### Phase 8: Evaluation and Comparison

Evaluate the following four approaches:

1. Random baseline.
2. Nearest available taxi baseline.
3. Q-Learning.
4. DQN.

Required evaluation metrics:
- Average passenger waiting time.
- Average journey time.
- Completed passenger trips.
- Unserved requests.
- Empty taxi distance.
- Taxi utilisation.
- Operating cost.
- Total reward.

Evaluation requirements:
- Use the same test scenarios for all approaches.
- Run multiple random seeds.
- Include unseen scenarios for evaluation.
- Record actual results.
- Generate comparison tables and charts.
- Export evaluation results to CSV.

Do not assume that RL will outperform the baselines. Report the actual experimental findings.

**Completion:** All four approaches can be evaluated and compared using consistent scenarios and metrics.

### Phase 9: Final Integration and Testing

Complete the project.

Required:
- Integrate all implemented components.
- Fix identified bugs.
- Run necessary tests.
- Verify training and model loading.
- Verify live simulation and inference.
- Verify evaluation and CSV export.
- Update the README with setup and execution instructions.
- Prepare the final project demonstration.

**Completion:** The complete project runs correctly and is ready for academic demonstration.

## 4. Important Project Boundaries

Keep the project within the agreed simulation scope.

Do not implement:
- Real GPS tracking.
- Real passenger booking integrations.
- Google Maps integration.
- Live external traffic APIs.
- Real-world taxi deployment.
- Autonomous vehicle control.
- Unnecessary additional algorithms or features.

Dijkstra and A* are used for individual taxi route calculation. Q-Learning and DQN are used for fleet-level dispatch and repositioning decisions.

The project is a simulation-based academic research prototype.

## 5. Expected Project Structure

Use this structure as a guide. Create only the files needed for the current phase.

```text
Taxi_Fleet_Optimization/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── environment/
├── routing/
├── agents/
├── training/
├── evaluation/
├── visualization/
├── application/
├── models/
├── results/
└── tests/
```

## 6. Phase Completion Rule

After completing each phase:

1. Test the implemented functionality.
2. Fix any errors related to the current phase.
3. Summarise what was implemented.
4. List the tests performed and their results.
5. Update the development status.
6. Stop and wait for approval before starting the next phase.

**Start with Phase 1 only. Do not implement other phases until approval is given.**