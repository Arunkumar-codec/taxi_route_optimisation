# PROJECT OVERVIEW
## Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

## 1. Project Introduction

This project develops a simulation-based intelligent taxi fleet management system using Reinforcement Learning.

The system simulates a city containing 10 taxis, continuous passenger requests and dynamic traffic conditions. It uses Q-Learning and Deep Q-Network (DQN) to make fleet-level dispatching and repositioning decisions.

The project evaluates both RL algorithms against Random and Nearest Available Taxi baseline approaches.

## 2. Main Purpose

The main purpose is to investigate how Reinforcement Learning can improve taxi fleet management in a dynamic urban environment.

The system focuses on:
- Taxi dispatch decisions.
- Idle taxi repositioning.
- Passenger waiting time.
- Fleet utilisation.
- Empty taxi distance.
- Operating cost.

Dijkstra and A* are used for individual taxi route calculations, while RL handles fleet-level decisions.

## 3. Project Configuration

| Component | Configuration |
|---|---|
| City network | 10 × 10 grid |
| Intersections | 100 |
| Zones | 16 |
| Taxi fleet | 10 taxis |
| Passenger demand | Continuous stochastic requests |
| Traffic | Dynamic low, medium and high |
| Routing | Dijkstra and A* |
| RL algorithms | Q-Learning and DQN |
| Baselines | Random and Nearest Available Taxi |
| Simulation | Discrete time steps |
| Interface | Streamlit |

## 4. System Architecture

The project consists of the following main components:

1. **City and Routing:** Manages the grid network, zones, roads and shortest-path calculations.
2. **Taxi and Passenger Simulation:** Manages taxis, passenger requests, assignments, pickups and completed trips.
3. **Traffic Simulation:** Controls changing road travel times.
4. **RL Environment:** Defines states, actions, rewards and simulation transitions.
5. **RL Agents:** Implements Q-Learning and DQN.
6. **Training and Inference:** Handles agent training, model saving, loading and inference.
7. **Evaluation:** Compares RL agents with baseline approaches.
8. **Streamlit Application:** Provides dashboards, training, simulation, inference and reports.

## 5. Technology Stack

- Python
- NumPy
- Pandas
- NetworkX
- PyTorch
- Streamlit
- Plotly
- Pytest

Use only the technologies necessary for the agreed project functionality.

## 6. Main Application Sections

The Streamlit application will contain:

1. Overview Dashboard.
2. RL Training Centre.
3. Live Fleet Simulation.
4. Trained Model Inference.
5. Evaluation and Reports.

All displayed simulation movements, training metrics and evaluation results must come from actual system operations.

## 7. Research and Evaluation

The project compares four approaches:

- Random.
- Nearest Available Taxi.
- Q-Learning.
- DQN.

Performance is evaluated using passenger waiting time, journey time, completed trips, unserved requests, empty distance, taxi utilisation, operating cost and total reward.

Experiments should use consistent scenarios, multiple random seeds and unseen evaluation scenarios.

All conclusions must be based on actual experimental results.

## 8. Project Scope

This is an academic simulation-based research prototype.

The project does not include:
- Real GPS tracking.
- Real passenger booking integration.
- Google Maps integration.
- Live external traffic APIs.
- Real-world taxi deployment.
- Autonomous driving.

Avoid adding features outside the agreed project scope.

## 9. Development Documentation

Use the following documents as the project development reference:

| Document | Purpose |
|---|---|
| `PROJECT_OVERVIEW.md` | General project introduction and architecture |
| `MASTER_REQUIREMENT.md` | Complete agreed project requirements |
| `PROJECT_ROADMAP.md` | Development sequence and dependencies |
| `PHASE_DEVELOPMENT_GUIDE.md` | Phase-wise implementation instructions |

## 10. Instructions for OpenCode

Before development:

1. Read all four project documentation files.
2. Understand the agreed project scope and architecture.
3. Start with Phase 1 only.
4. Implement only the required features for the current phase.
5. Avoid unnecessary functionality and overengineering.
6. Test completed functionality.
7. Update development status.
8. Wait for approval before proceeding to the next phase.

**Important:** These documents define the project scope. Do not independently expand or change the agreed requirements.