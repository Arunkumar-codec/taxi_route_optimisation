# IMPLEMENTATION STATUS

## Project: Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

Last updated: 2026-11-25 (after Phase 9)

| Phase | Name | Status | Notes |
|---|---|---|---|
| 1 | City Map and Road Network | **Completed (approved)** | 10 x 10 grid, 16 zones, Dijkstra and A* routing |
| 2 | Taxi and Passenger Simulation | **Completed (approved)** | 10 taxis, Poisson requests, assignment, movement, lifecycle tracking |
| 3 | Dynamic Traffic Simulation | **Completed (approved)** | Low/medium/high road conditions, traffic-aware routing and movement, condition tracking |
| 4 | RL Environment | **Completed (approved)** | 35-dim observation, 18 fleet actions, action masking, documented reward |
| 5 | Q-Learning | **Completed (approved)** | Tabular agent with masking, decay, metrics, persistence, inference |
| 6 | DQN | **Completed (approved)** | PyTorch MLP 35-64-64-18, replay, target network, masking, metrics, checkpoints, inference |
| 6A | Reward Function Refinement | **Completed (approved)** | Incremental waiting penalty, cancellation review, utilisation metrics, both agents retrained; 207 tests passing |
| 7 | Streamlit Application | **Completed (approved)** | Five-section app: overview, training, live simulation, saved-model inference, evaluation with CSV export; 231 tests passing |
| 8 | Inference and Evaluation | **Completed (approved)** | 60-episode comparison of Random, Nearest Taxi, Q-Learning and DQN (original/refined) on 10 unseen seeds; CSVs and report generated; 238 tests passing |
| 9 | Testing and Documentation | **Completed (awaiting approval)** | Final integration, end-to-end app verification, model integrity, README and status documentation; 238 tests passing |

---

## Phase 1 — City Map and Road Network

### Implemented functionality

- 10 x 10 grid city with 100 intersections (`routing/city_map.py`).
- 180 undirected road segments connecting horizontally/vertically adjacent
  intersections (no diagonal roads).
- Each road has a distance (`distance_km`, 1.0 km per block) and a base
  travel time (`base_travel_time_min`, 2.0 min per block at 30 km/h).
- Division of the city into 16 fleet management zones (4 x 4 zone bands,
  split points at 2.5, 5.0 and 7.5 on each axis).
- Connectivity check (`CityMap.is_connected`).
- Dijkstra's algorithm (`routing/algorithms.py`, `dijkstra_route`).
- A* search (`a_star_route`) with an admissible Manhattan-distance heuristic
  based on the minimum per-segment cost (falls back to a zero heuristic for
  graphs without grid coordinates).
- Route distance and estimated travel time calculation for both cost
  metrics (`distance_km`, `base_travel_time_min`) via `RouteResult` and the
  `find_route` dispatcher.
- Unreachable destinations return `None`; invalid node ids or cost
  attributes raise `ValueError`.
- Centralised configuration in `config.py` with validation.

### Files created

| File | Purpose |
|---|---|
| `config.py` | Central simulation configuration (grid size, zones, block distance, speed) and validation |
| `routing/__init__.py` | Routing package marker |
| `routing/city_map.py` | City graph construction: intersections, roads, zones, connectivity |
| `routing/algorithms.py` | Dijkstra and A* shortest-path routing with `RouteResult` |
| `requirements.txt` | Phase 1 dependencies (networkx, numpy, pytest) |
| `tests/__init__.py` | Tests package marker |
| `tests/test_city_map.py` | Unit tests for the grid, roads, connectivity and zones |
| `tests/test_routing.py` | Unit tests for Dijkstra, A*, known graph examples and error handling |
| `IMPLEMENTATION_STATUS.md` | This development status file |

### Files modified

None (workspace had no prior code). Existing documentation files were left untouched.

### Test results

`python -m pytest tests/ -v` — **34 passed, 0 failed**.

Coverage includes: intersection/road counts, coordinates, invalid inputs,
connectivity, zone coverage, optimal costs verified against NetworkX
reference results, Dijkstra/A* agreement on uniform and non-uniform
weights, a hand-built weighted graph with a known optimum, unreachable
destinations, invalid inputs, and route validity (paths follow real roads;
route distance equals path length).

### Known limitations / issues

- NumPy's compiled DLL and the `langsmith` pytest plugin are blocked on this
  machine by a Windows Application Control policy. NumPy is not required by
  the Phase 1 implementation (tests use the standard `random` module), and
  tests are run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. This may need
  resolving before later phases (PyTorch, NumPy-based data handling).
- `pip` is blocked by the same policy; `python -m pip` is used instead.
- Zone bands are unequal in size (9, 6, 4 intersections) because 10 does not
  divide evenly into 4 bands; this is a documented simulation assumption.
- Traffic conditions are Phase 3 scope; routing currently uses base travel
  times only.

### Acceptance criteria

| Criterion | Status |
|---|---|
| City contains 100 valid intersections | Met |
| Road network is connected under the default configuration | Met |
| Zone mapping covers all intersections (16 zones) | Met |
| Both routing algorithms return valid shortest paths for tested cases | Met |
| Unreachable routes are handled correctly | Met |
| Relevant tests pass | Met (34/34) |

---

## Phase 2 — Taxi and Passenger Simulation

### Implemented functionality

- `Taxi` entity with statuses Idle / To pickup / Occupied, current
  intersection, remaining route, per-road-segment progress and per-taxi
  statistics (completed trips, total/empty/occupied distance).
- `PassengerRequest` entity with lifecycle Waiting -> Assigned ->
  Pickup reached -> Completed (or Waiting -> Cancelled), assigned taxi,
  pickup and completion timestamps, waiting time and journey time.
- 10 taxis created at distinct, evenly spaced initial intersections
  (documented rule; custom positions supported).
- Continuous passenger requests generated as a Poisson arrival process
  (Knuth sampler on the standard library `random`, since NumPy is blocked
  on this machine); pickup and destination sampled uniformly at random and
  always distinct.
- Assignment of idle taxis to waiting requests: FIFO over requests, nearest
  idle taxi by estimated Dijkstra travel time to the pickup point; a taxi
  already at the pickup point boards the passenger immediately.
- Discrete time-step movement along Dijkstra routes with exact event
  times for pickup and trip completion; distance recorded fractionally and
  separately for empty (to pickup) and occupied (with passenger) driving.
- Unassigned requests waiting longer than `MAX_WAIT_TIME_MIN` are
  cancelled (unserved-request handling).
- Aggregated `FleetSummary` metrics: totals, completions, cancellations,
  pending requests, average waiting time, average journey time and fleet
  distance breakdowns.
- All parameters centralised in `config.py` with validation; simulation
  runs are reproducible under a fixed random seed.

### Files created

| File | Purpose |
|---|---|
| `simulation/__init__.py` | Simulation package marker |
| `simulation/entities.py` | `Taxi`, `PassengerRequest`, status enums |
| `simulation/fleet_simulator.py` | `FleetSimulator`: request generation, assignment, movement, lifecycle events, metrics |
| `tests/test_simulation.py` | Phase 2 unit tests (30 tests) |

### Files modified

| File | Change |
|---|---|
| `config.py` | Added Phase 2 parameters (`NUM_TAXIS`, `REQUEST_ARRIVAL_RATE_PER_MIN`, `MAX_WAIT_TIME_MIN`, `SIMULATION_TIME_STEP_MIN`) and `validate_simulation_config()` |
| `IMPLEMENTATION_STATUS.md` | Updated with Phase 2 status |

Phase 1 routing code (`routing/`) was not modified.

### Test results

`python -m pytest tests/ -v` — **64 passed, 0 failed** (34 Phase 1 + 30 Phase 2).

Phase 2 coverage: fleet creation and validation, request generation
(validity, unique sequential ids, seed reproducibility), assignment rules
(idle/busy, nearest-taxi selection, immediate boarding), full trip
lifecycle with exact expected arrival times, separate empty/occupied
distance recording, invariants over a 60-minute run (valid taxi positions,
status-route consistency), request cancellation behaviour, and summary
metric consistency and reproducibility.

A 240-minute smoke run (rate 0.5/min, seed 42) produced actual results:
132 requests, 78 completed, 37 cancelled, 17 pending; average waiting time
25.08 min, average journey time 13.67 min; fleet distance 1111.0 km
(557.0 empty, 554.0 occupied); all 10 taxis active with 7-10 trips each.

### Known limitations / issues

- The default arrival rate (0.5/min) exceeds the service capacity of 10
  taxis with base travel times, so many requests cancel after 20 minutes.
  This is realistic capacity saturation, not a defect; the rate is a
  configurable parameter. Phase 3 (traffic) and Phase 4 (RL) may revisit
  scenario parameters.
- The environment issue from Phase 1 remains: Windows Application Control
  policy blocks NumPy's DLL and the `langsmith` pytest plugin, so tests run
  with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and the Poisson generator uses
  the standard library `random` module instead of NumPy.
- Assignment currently uses Dijkstra on base travel times only; dynamic
  traffic-aware routing is Phase 3 scope.

### Acceptance criteria

| Criterion | Status |
|---|---|
| Ten taxis operate on the city network | Met |
| Requests are generated continuously | Met (Poisson process) |
| Taxis can receive assignments and complete passenger trips | Met |
| Request lifecycle transitions are valid | Met (tested) |
| Taxi statuses are updated correctly | Met (tested) |
| Waiting time and distance metrics are recorded | Met (tested) |
| Relevant tests pass | Met (64/64) |

---

## Phase 3 — Dynamic Traffic Simulation

### Implemented functionality

- Traffic conditions low / medium / high with the agreed travel-time
  multipliers 1.0 / 1.5 / 2.0:
  `Travel Time = Base Travel Time x Traffic Multiplier`.
- `TrafficManager` (`simulation/traffic.py`):
  - Holds a condition for every road (undirected keys).
  - Re-samples all road conditions at fixed simulation-time intervals
    (default 15 min) from the configured condition distribution
    (low 0.6 / medium 0.3 / high 0.1 — documented simulation assumption).
  - Writes the resulting traffic-adjusted time to the
    `current_travel_time_min` edge attribute of the city graph.
  - Records `TrafficSnapshot` history (time + per-condition road counts)
    to track traffic during the simulation.
  - Provides `set_road_condition` / `set_all_road_conditions` for
    scenario setup and `current_travel_time(u, v)` access.
- Routing integration: Dijkstra and A* accept `current_travel_time_min`
  as a cost attribute (validated by presence on edges); `RouteResult`
  reports the traffic-adjusted travel time when that metric is used.
  Phase 1 metrics (`distance_km`, `base_travel_time_min`) unchanged.
- Fleet simulator integration:
  - `enable_traffic` flag (default True); traffic disabled reproduces
    Phase 2 base-time behaviour exactly.
  - Taxi routing (assignment, pickup, destination) uses current travel
    times when traffic is enabled.
  - Movement uses the current travel time of each road segment; a taxi
    commits a segment's travel time when it enters it, so traffic changes
    mid-segment keep movement logically consistent (documented rule).
  - Each simulation step calls `TrafficManager.maybe_update`.
- Traffic parameters centralised in `config.py` with validation.

### Files created

| File | Purpose |
|---|---|
| `simulation/traffic.py` | `TrafficManager`, `TrafficCondition`, `TrafficSnapshot`, multipliers |
| `tests/test_traffic.py` | Phase 3 tests (23 tests) |

### Files modified

| File | Change |
|---|---|
| `config.py` | Added `TRAFFIC_MULTIPLIERS`, `ROAD_CONDITION_PROBABILITIES`, `TRAFFIC_UPDATE_INTERVAL_MIN` and `validate_traffic_config()` |
| `routing/algorithms.py` | Cost-attribute validation now supports `current_travel_time_min` (presence-checked); `RouteResult` travel time follows the metric used |
| `simulation/entities.py` | `Taxi.edge_time_min` committed segment time; `reset_route` clears it |
| `simulation/fleet_simulator.py` | Traffic integration: `enable_traffic`, `TrafficManager`, current-time routing and movement, per-step traffic updates |
| `tests/test_simulation.py` | Test helper disables traffic to keep Phase 2 deterministic semantics |
| `IMPLEMENTATION_STATUS.md` | Updated with Phase 3 status |

### Test results

`python -m pytest tests/ -v` — **87 passed, 0 failed** (34 Phase 1 +
30 Phase 2 + 23 Phase 3). All Phase 1 and Phase 2 tests pass unchanged.

Phase 3 coverage: agreed multiplier values, per-road conditions and
travel-time application, forced conditions, undirected road keys,
invalid configuration, Dijkstra/A* on traffic-adjusted times, A* = Dijkstra
optimal cost under random traffic, route avoidance of congested roads,
error when the traffic attribute is absent, condition resampling over
time, snapshot history bookkeeping, and integration tests proving that
traffic changes affect actual taxi journeys:

- All roads HIGH: pickup at t=5 and journey 4 min (vs t=3 / 2 min base);
  distances unchanged (traffic affects time, not distance).
- Mid-segment congestion: taxi keeps its committed 2-min segment time
  (pickup still at t=3, not delayed).
- Assignment reversal: with equal base distances, the taxi whose road is
  less congested (3.0 min vs 4.0 min) is selected under traffic.
- 60-minute traffic-enabled run: valid positions, status-route
  consistency, `current_travel_time_min` on all 180 roads, and
  seed-reproducibility of full runs.

Actual smoke comparison (240 min, rate 0.5/min, seed 42):
traffic ON: 68 completed, 46 cancelled, avg waiting 28.34 min, avg
journey 15.57 min, 938.7 km; traffic OFF: 78 completed, 37 cancelled,
avg waiting 25.08 min, avg journey 13.67 min, 1111.0 km — traffic
lengthens journeys and increases unserved demand, as expected.

### Known limitations / issues

- Road conditions are re-sampled independently per road at each update
  from a fixed distribution; there is no spatial or temporal correlation
  between neighbouring roads (documented simplification).
- Taxis do not re-route mid-journey when traffic changes after their route
  was calculated; the route is fixed at assignment/pickup and each segment
  commits its travel time on entry. Re-routing is out of Phase 3 scope.
- Taxis planned for later phases inherit the `enable_traffic` default
  (True); the Phase 2 test helper disables traffic for deterministic
  base-time assertions.
- Environment issues from earlier phases remain (Application Control
  policy blocks NumPy's DLL and the `langsmith` pytest plugin; tests run
  with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`).

### Acceptance criteria

| Criterion | Status |
|---|---|
| Traffic conditions change during simulation | Met (interval resampling, tested) |
| Road travel times respond to traffic changes | Met (multipliers applied to graph edges) |
| Taxi travel time reflects current road conditions | Met (routing + movement integration, tested) |
| Taxi movement remains logically consistent | Met (committed segment times, tested) |
| Existing taxi and passenger functionality continues working | Met (all Phase 2 tests pass) |
| Relevant tests pass | Met (87/87) |

---

## Phase 4 — Reinforcement Learning Environment

### Implemented functionality

- `TaxiFleetEnv` (`environment/taxi_env.py`) wraps `FleetSimulator` with an
  RL interface: `reset()` -> (state, info), `step(action)` ->
  (next_state, reward, terminated, info). Automatic assignment is disabled
  in the environment so dispatch decisions belong to the agent.
- Compact state representation (35 floats in [0, 1]):
  - idle taxis per zone (16 values, capped at 3, normalised);
  - waiting requests per pickup zone (16 values, capped, normalised);
  - busy fraction of the fleet;
  - urgency (longest current wait relative to the max wait time);
  - episode progress.
  `discretise_state()` provides a compact 5-tuple discrete state for
  tabular Q-Learning support (documented bucketing).
- The agreed 18 discrete actions (`environment/actions.py`):
  - Action 0: dispatch the best feasible taxi-request pair via a
    deterministic helper (longest-waiting request first, then lowest
    estimated travel time to the pickup point; ties by request/taxi id).
  - Actions 1-16: reposition the nearest eligible idle taxi toward the
    zone centroid of zone (action - 1); the taxi drives without a
    passenger (REPOSITIONING status) and becomes idle on arrival.
  - Action 17: wait.
- Action masking (`action_mask()`): dispatch requires a waiting request
  and an idle taxi; reposition actions require an idle taxi; wait is
  always feasible. Masked actions executed via `step()` are safe no-ops
  flagged in `info["invalid_action"]`; out-of-range actions raise
  `ValueError`; stepping after termination raises `RuntimeError`.
- Reward function from actual simulation events (weights in
  `config.REWARD_WEIGHTS`): trip completion reward, passenger waiting-time
  penalty (counted exactly once per request at its pickup event),
  empty-distance penalty, operating-cost penalty (per km driven) and
  cancellation penalty. Components are reported separately in `info` and
  accumulated per episode.
- New `REPOSITIONING` taxi status (idle -> repositioning -> idle); its
  driving counts as empty distance. `CityMap.zone_centroid()` added for
  repositioning targets. `FleetSimulator.auto_assign` flag added (default
  True preserves Phases 2/3 behaviour).

### Files created

| File | Purpose |
|---|---|
| `environment/__init__.py` | Environment package marker |
| `environment/actions.py` | 18-action definitions and helpers |
| `environment/taxi_env.py` | `TaxiFleetEnv`: observation, actions, masking, reward |
| `tests/test_rl_env.py` | Phase 4 tests (34 tests) |

### Files modified

| File | Change |
|---|---|
| `config.py` | Added RL parameters (`RL_EPISODE_DURATION_MIN`, `RL_DECISION_INTERVAL_MIN`, `STATE_COUNT_CAP`, `REWARD_WEIGHTS`) and `validate_rl_config()` |
| `routing/city_map.py` | Added `zone_centroid()` helper |
| `simulation/entities.py` | Added `REPOSITIONING` taxi status |
| `simulation/fleet_simulator.py` | Added `auto_assign` flag and public `assign_taxi_to_request()`; repositioning arrival handling |
| `tests/test_city_map.py` | Added zone-centroid tests |
| `tests/test_simulation.py` | Status-route consistency test covers `REPOSITIONING` |
| `IMPLEMENTATION_STATUS.md` | Updated with Phase 4 status |

No Phase 1-3 functional behaviour was changed (all existing tests pass).

### Test results

`python -m pytest tests/ -q` — **121 passed, 0 failed** (34 Phase 1 +
30 Phase 2 + 23 Phase 3 + 34 Phase 4).

Phase 4 coverage: action constants/helpers, reset/state shape and value
ranges, per-zone supply/demand features, urgency/progress/busy features,
discrete-state stability, constructor validation, action-mask correctness
(fresh env, demand+supply, all-busy), wait semantics, masked-action safety,
out-of-range and post-termination errors, dispatch selection (nearest
taxi, longest-waiting request), auto-assignment disabled, repositioning
(to centroid, nearest-taxi rule, infeasible case), exact reward components
of a controlled trip (verifying waiting time is counted exactly once),
cancellation penalties, wait-only zero-reward episodes, episode
termination length, and seed reproducibility.

A real 60-decision episode (rate 0.5/min, traffic on, seed 42): 16
dispatches, 15 repositions, 29 waits; 30 requests generated, 6 trips
completed, 1 cancelled; episode reward -279.12 from real events
(components: 6 trips, 212.0 waiting minutes, 130.0 empty km, 196.25 km
driven, 1 cancellation).

### Known limitations / issues

- State discretisation provided for Q-Learning is a documented default
  bucketing; Phase 5 may refine it, since any per-zone count-based tuple
  grows quickly.
- Repositioning routes are computed once when the action executes and are
  not re-routed mid-journey; each road segment commits its travel time on
  entry (consistent with Phase 3).
- The dispatch helper follows the documented FCFS-with-nearest-taxi rule;
  alternative pair-scoring schemes would be a design change requiring
  approval.
- The environment returns plain Python lists/floats (no NumPy/Torch) so it
  stays dependency-light and testable on this machine; agents convert
  states as needed.
- Environment issues from earlier phases remain (Application Control
  policy blocks NumPy's DLL and the `langsmith` pytest plugin; tests run
  with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`).

### Acceptance criteria

| Criterion | Status |
|---|---|
| Environment supports reset and step | Met |
| Observation contains required fleet and demand information | Met (tested) |
| All 18 actions have documented behaviour | Met (tested) |
| Invalid actions are handled safely | Met (tested) |
| Reward components are calculated from actual simulation events | Met (tested) |
| Environment produces valid transitions | Met (tested) |
| Relevant tests pass | Met (121/121) |

---

## Phase 5 — Q-Learning Implementation

### Implemented functionality

- `QLearningAgent` (`agents/q_learning_agent.py`):
  - Compact dict-based Q-table: discretised state tuple -> list of 18
    Q-values, created lazily.
  - Epsilon-greedy selection restricted to masked-feasible actions, with
    seeded random tie-breaking; per-episode multiplicative epsilon decay
    with a floor.
  - Standard Q-learning update with masked next-state bootstrap and
    terminal handling (target = immediate reward).
  - JSON model persistence with metadata (hyperparameters, seed,
    episode count, metrics) and dimension/format validation on load.
  - Inference mode never creates rows or modifies the Q-table.
- Discretised state for Q-Learning: `TaxiFleetEnv.discretise_state()`
  (idle bucket, waiting bucket, hottest-demand zone, busy bucket, urgency
  bucket) — validated as hashable tuples of non-negative ints with a
  consistent length.
- Training module (`training/q_learning_trainer.py`):
  - `train_q_learning(env, num_episodes, agent, seed)` runs full episodes,
    records per-episode metrics (reward, steps, completed trips,
    cancellations, average waiting/journey times, epsilon).
  - `TrainingResult` provides reward history, average reward and moving
    average helpers plus a plain-dict summary.
  - `run_inference_episode(env, agent)` runs one greedy episode without
    any learning updates.
  - `save_training_result(result, path)` persists model + metrics.

### Files created

| File | Purpose |
|---|---|
| `agents/__init__.py`, `agents/q_learning_agent.py` | Q-Learning agent, persistence |
| `training/__init__.py`, `training/q_learning_trainer.py` | Training loop, metrics, inference, result saving |
| `tests/test_q_learning.py` | Phase 5 tests (28 tests) |
| `models/q_learning/q_learning_seed123_ep60.json` | Actual trained demonstration model |

### Files modified

| File | Change |
|---|---|
| `config.py` | Added Q-Learning hyperparameters (`Q_LEARNING_RATE`, `Q_DISCOUNT_FACTOR`, `Q_EPSILON_START/MIN/DECAY`, `TRAINING_MOVING_AVERAGE_WINDOW`) and `validate_q_learning_config()` |
| `IMPLEMENTATION_STATUS.md` | Updated with Phase 5 status |

The environment (`environment/`), routing and simulation code were reused
unchanged.

### Test results

`python -m pytest tests/ -q` — **149 passed, 0 failed** (34 Phase 1 +
30 Phase 2 + 23 Phase 3 + 34 Phase 4 + 28 Phase 5).

Phase 5 coverage: state validation (tuple type, non-negative components,
length consistency), mask-respecting exploration/exploitation, custom
epsilon, seeded tie-breaking, empty-mask errors, numeric Q-updates
(non-terminal, terminal, masked bootstrap), epsilon decay and floor,
save/load roundtrip, rejection of wrong action counts / inconsistent
state lengths / missing hyperparameters / wrong algorithm, untrained-save
error, discretised-state compatibility, short training run shape,
moving-average maths, reproducibility across identical seeds, compact
Q-table, inference leaves the Q-table exactly unchanged, deterministic
inference, and summary output.

Actual training run (60 episodes, 240-min episodes, rate 0.5/min, traffic
on, env seed 123, agent seed 123):

- Final epsilon 0.740 (from 1.0); Q-table 987 states after 14,400
  decisions.
- Average episode reward: first 10 episodes -1831.00, last 10
  -1786.01; best episode -1337.00; reward history shows no clear upward
  trend in this short run.
- Last episode fleet metrics: 13 completed trips, 81 cancellations,
  avg waiting 27.92 min, avg journey 18.46 min over 240 decisions.
- Saved model (173 KB JSON) reloaded successfully; greedy inference on a
  fresh episode produced reward -1331.50, 15 trips, 91 cancellations,
  with the loaded Q-table verified byte-for-byte unchanged.

### Known limitations / issues

- Performance did not visibly improve within the 60-episode demonstration
  (rewards stay around -1700 to -1800); the run is too short and the
  scenario demand (0.5/min with traffic) saturates the fleet, so most of
  the reward comes from unavoidable cancellation penalties. Longer
  training and scenario tuning are evaluation-phase concerns; no
  improvement is claimed.
- The default discretisation buckets can merge distinct situations
  (e.g. hot-zone argmax loses distribution detail); Phase 5 keeps the
  documented simple scheme, refinements would need approval.
- Models are saved as JSON (stdlib) rather than a binary format; the
  demonstrated table is ~173 KB, acceptable but larger tables would grow
  linearly with visited states.
- Environment issues from earlier phases remain (Application Control
  policy blocks NumPy's DLL and the `langsmith` pytest plugin; tests run
  with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`). PyTorch/DQN dependencies are
  intentionally not added yet.

### Acceptance criteria

| Criterion | Status |
|---|---|
| Agent interacts correctly with the environment | Met |
| Q-values update using the correct equation | Met (unit-tested numerically) |
| Invalid actions are not selected | Met (masking tested for selection and bootstrap) |
| Training metrics are recorded | Met (per-episode metrics + moving average) |
| Q-table saving and loading work | Met (roundtrip and validation tested) |
| Inference does not modify the trained Q-table | Met (verified exactly) |
| Relevant tests pass | Met (149/149) |

---

## Phase 6 — Deep Q-Network (DQN) Implementation

### Implemented functionality

- `agents/dqn_agent.py`:
  - `QNetwork`: fully connected network 35 -> 64 -> 64 -> 18 with ReLU
    activations, producing one Q-value per fleet action.
  - `ReplayBuffer`: fixed-capacity ring buffer of transitions stored as
    plain Python lists/floats/bools (no NumPy), with seeded sampling.
  - `DQNAgent`: online and target networks, Adam optimiser, masked
    epsilon-greedy selection, Huber-loss minibatch updates, periodic hard
    target-network synchronisation, epsilon decay, checkpoint
    persistence and greedy inference.
  - Action masking is applied during exploration, exploitation and
    next-state bootstrapping (infeasible Q-values are replaced by `-inf`
    before the maximum). Terminal transitions use the immediate reward
    only.
  - Checkpoints (`.pt`) store algorithm/version, observation and action
    dimensions, hidden-layer sizes, full hyperparameters, epsilon,
    gradient-step count, seed, JSON-compatible training metadata, and
    both network state dicts. Loading validates all dimensions and
    rejects unreadable or incompatible files with `ValueError`.
  - Inference runs under `torch.no_grad()`, never stores transitions,
    steps the optimiser or changes epsilon.
- `training/dqn_trainer.py`:
  - `train_dqn` runs full episodes on the existing `TaxiFleetEnv` using
    the continuous 35-feature observation and stores one transition plus
    one minibatch update per decision step (once the replay buffer is
    warm).
  - `DQNEpisodeMetrics` records reward, steps, completed trips,
    cancellations, average waiting/journey times, epsilon, mean loss and
    gradient steps.
  - `DQNTrainingResult` exposes reward/loss histories, average reward,
    average loss, moving-average rewards and a plain-dict summary.
  - `run_dqn_inference_episode` performs greedy evaluation without any
    learning updates; `save_dqn_training_result` persists the model plus
    metrics.

### Files created

| File | Purpose |
|---|---|
| `agents/dqn_agent.py` | Q-network, replay buffer, DQN agent, checkpoints |
| `training/dqn_trainer.py` | Training loop, metrics, inference, result saving |
| `tests/test_dqn.py` | Phase 6 tests (48 tests) |
| `models/dqn/dqn_seed123_ep60.pt` | Actual trained demonstration checkpoint (71,649 bytes) |

### Files modified

| File | Change |
|---|---|
| `config.py` | Added DQN hyperparameters (`DQN_LEARNING_RATE`, `DQN_DISCOUNT_FACTOR`, `DQN_EPSILON_START/MIN/DECAY`, `DQN_BATCH_SIZE`, `DQN_REPLAY_CAPACITY`, `DQN_TARGET_UPDATE_FREQUENCY`, `DQN_HIDDEN_SIZES`, `DQN_DEVICE`) and `validate_dqn_config()` |
| `requirements.txt` | Added `torch>=2.0` (Phase 6 dependency) |
| `IMPLEMENTATION_STATUS.md` | Updated with Phase 6 status |

The environment, routing, simulation, Q-Learning agent and saved
Q-Learning model were left unchanged.

### Test results

`~/.venvs/taxi/bin/python -m pytest tests/ -q` — **197 passed, 0 failed**
in 4.12 s (34 Phase 1 + 30 Phase 2 + 23 Phase 3 + 34 Phase 4 + 28
Phase 5 + 48 Phase 6). Executed in WSL2 Debian with Python 3.12.16 and
torch 2.15.0+cpu on CPU.

Phase 6 coverage: network input/output dimensions, custom hidden sizes,
forward/backward passes and gradient flow, invalid dimensions; replay
buffer capacity, eviction, input copying, sampling bounds and seeded
reproducibility, clear; masking during exploration, exploitation and
Q-value inspection; transition validation; batch warmup; parameter
updates; target network unchanged before the update frequency and exact
synchronisation at it; terminal targets using the immediate reward;
masked next-state targets; mixed terminal batches; all-masked errors;
epsilon decay and floor; hyperparameter validation; checkpoint roundtrip
(weights, epsilon, step count, metadata); rejection of wrong state size,
wrong action count, unknown algorithm, garbage files, missing weights
and missing hyperparameters; deterministic greedy reload; inference
leaving parameters, target network, epsilon and replay buffer unchanged;
short training metrics and expected gradient-step count; full
two-episode reproducibility (rewards, losses and final weights);
mismatched environment/agent sizes; invalid episode count.

### Actual training run

60 episodes, 240 simulated minutes each, arrival rate 0.5 requests/min,
traffic enabled, environment seed 123, agent seed 123, CPU.

- Network parameters 7,634; 14,337 gradient steps; 76 s wall time;
  final epsilon 0.740; checkpoint 71,649 bytes.
- Episode reward: first 10 average -1829.18, last 10 average -1205.91,
  best -892.75, worst -1981.75; 10-episode moving average ends at
  -1205.9.
- Per-episode mean loss: first five 3.321, 2.111, 2.492, 2.318, 2.504;
  last five 4.949, 4.966, 4.915, 4.943, 5.000; average 3.924.
- Last training episode: 3 completed trips, 92 cancellations, average
  waiting 18.0 min, average journey 8.0 min over 240 decisions.
- Checkpoint reloaded in a **fresh process** (metadata: 60 episodes,
  average reward -1518.55, average loss 3.924). Greedy inference over
  240 decisions produced reward -421.50, 0 completed trips and 84
  cancellations; chosen actions were wait 206 times and reposition
  toward zone 4 (action 5) 34 times, with no dispatches. The loaded
  network parameters were verified bit-identical after inference.

### Known limitations / issues

- **Reward hacking observed (important):** the trained greedy policy
  learned to idle and never dispatch. Under the agreed reward, avoiding
  trips also avoids empty-distance, operating-cost and pickup-waiting
  penalties, while each cancelled request costs only 5; idling therefore
  scores better (-421.50/-535 range) than serving passengers (around
  -1800 in the Phase 5-style runs). This is a demonstrated misalignment
  in the Phase 4 reward design, not a DQN defect. The reward function was
  **not** changed because Phase 6 rules require approval; a reviewed
  adjustment (for example a larger cancellation penalty or a per-interval
  unserved-request penalty) should be considered in a later approved
  phase.
- Mean loss rises roughly from 2.5 to 5.0 as Q-target magnitudes grow
  with accumulated rewards. Loss values are not directly comparable
  across training progress, and no convergence or superiority claim is
  made from this short run.
- 60 episodes is a brief demonstration; no performance claim beyond the
  measured numbers.
- Checkpoints store the networks and configuration but not the optimiser
  or replay-buffer state, so an interrupted training run cannot be
  resumed exactly.
- PyTorch cannot run under the Windows interpreter on this machine
  (Smart App Control blocks its unsigned DLLs). All DQN work runs in
  WSL2 Debian (`/home/Arun888425/.venvs/taxi/bin/python`). The DQN test
  module uses `pytest.importorskip("torch")`, so the non-PyTorch suite
  still runs on Windows.
- NumPy is not installed in the WSL virtual environment; PyTorch works
  without it (harmless warning) and no project code uses NumPy.

### Acceptance criteria

| Criterion | Status |
|---|---|
| Network accepts the 35-dimensional state and outputs 18 action values | Met (dimensions tested) |
| Experience replay operates correctly | Met (capacity, eviction, sampling tested) |
| Target network updates work | Met (frequency and exact-copy tested) |
| Invalid actions masked during selection and target calculation | Met (tested) |
| Training reward and loss recorded | Met (per-episode reward/loss, moving average) |
| Model saving and loading work | Met (roundtrip and fresh-process reload tested) |
| Inference does not modify model parameters | Met (verified bit-identical) |
| Relevant tests pass | Met (197/197) |

---

## Phase 6A — Reward Function Refinement and Retraining

### Original reward problem

The Phase 4 reward charged a request's waiting time only once, at its
pickup event (tracked with `_counted_pickups`), and charged nothing for a
request that was never picked up. An agent could therefore avoid every
waiting, empty-distance and operating-cost penalty by never dispatching:
each ignored request then cost only the 5-point cancellation penalty. The
Phase 6 DQN found exactly this loophole (0 dispatches, 206 waits, 84
cancellations, reward -421.50 under the old reward). That is reward
hacking, not useful fleet management.

### Old and revised reward

Old formula (per decision interval):

    reward = +10.0 * trips_completed
             - 0.5 * waiting_minutes_at_pickup
             - 1.0 * empty_km
             - 0.5 * total_km
             - 5.0 * cancellations

Revised formula (per decision interval):

    reward = +10.0 * trips_completed
             - 0.5 * newly_accumulated_waiting_minutes
             - 1.0 * empty_km
             - 0.5 * total_km
             - 5.0 * cancellations

`newly_accumulated_waiting_minutes` sums, over every request not yet picked
up (waiting or assigned), the waiting minutes elapsed since the previous
interval. All weights are unchanged and remain centralised in
`config.REWARD_WEIGHTS`; only the waiting accounting changed. The
cancellation weight was reviewed and retained at 5.0: with incremental
waiting, a cancelled request now costs up to `20 min * 0.5 + 5 = 15`,
already above the `+10` trip reward, so a larger penalty would be
redundant and would over-weight a single event.

### Double-counting prevention

`TaxiFleetEnv` keeps `_waiting_minutes_counted`, a per-request cumulative
total of waiting minutes already charged. In each interval, for every
request:

    elapsed  = (pickup_time if picked up else interval_end) - request_time
    charge   = max(0.0, elapsed - already_counted)
    counted  = max(already_counted, elapsed)

A picked-up request freezes at `pickup_time`, so later intervals add zero.
A cancelled request accrues only in the interval in which the cancellation
is first observed and is then skipped via `_counted_cancellations`, which
also guarantees the 5-point penalty is applied once. Completed trips and
cancellations each have their own counted sets, and distances are deltas
of the fleet's recorded counters. Tests verify that waiting minutes summed
across intervals equal the request's actual waiting time exactly.

### Files created

| File | Purpose |
|---|---|
| `tests/test_reward_refinement.py` | 10 Phase 6A reward tests |
| `models/q_learning/q_learning_refined_seed123.json` | Retrained Q-Learning checkpoint (171,968 bytes) |
| `models/dqn/dqn_refined_seed123.pt` | Retrained DQN checkpoint (72,407 bytes) |

### Files modified

| File | Change |
|---|---|
| `environment/taxi_env.py` | Incremental waiting penalty, per-request cumulative accounting, revised docstrings |
| `config.py` | Revised reward-weight documentation; weights unchanged (trip 10.0, waiting 0.5, empty 1.0, operating 0.5, cancellation 5.0) |
| `simulation/fleet_simulator.py` | Added `FleetSummary.fleet_utilisation` property (occupied km / total km) |
| `training/q_learning_trainer.py` | Records `fleet_utilisation` in training/inference metrics and saved metadata |
| `training/dqn_trainer.py` | Records `fleet_utilisation` in episode metrics |
| `tests/test_rl_env.py` | Two Phase 4 reward tests updated to incremental waiting semantics |
| `IMPLEMENTATION_STATUS.md` | Phase 6A status and results |

Unchanged: the 35-feature DQN observation, the Q-Learning discretisation,
the 18 actions and masking, routing, traffic behaviour, and both original
checkpoints.

### Test results

`~/.venvs/taxi/bin/python -m pytest tests/ -q` — **207 passed, 0 failed**
in 4.85 s (WSL2 Debian, Python 3.12.16).

Per module: `test_city_map.py` 18, `test_routing.py` 18,
`test_simulation.py` 30, `test_traffic.py` 23, `test_rl_env.py` 32,
`test_q_learning.py` 28, `test_dqn.py` 48, `test_reward_refinement.py` 10.

Phase 6A coverage: waiting accrual per interval; assigned requests
accruing until pickup and then stopping; no double counting across
intervals; cancellation charged once with accrual stopping afterwards;
exact trip reward; empty-distance and operating-cost penalties; reward
matching the configured weights; identical-seed reproducibility; and a
wait-only versus dispatch-and-serve comparison (wait-only -15.0 versus
serve +7.0, a 22-point gap against idling). The last test verifies reward
incentive alignment only; it does not claim that either RL agent learns an
optimal policy.

### Revised Q-Learning training run

60 episodes, 240 simulated minutes each, 0.5 requests/min, traffic on,
environment seed 123, agent seed 123.

- Final epsilon 0.740; 964 Q-table states; 14,400 decisions; 6.1 s.
- Episode reward: first 10 average -2954.01, last 10 average -2812.39;
  best -2393.75, worst -3362.25.
- Last 10 episodes: 11.6 trips, 98.6 cancellations, 26.26 min average
  waiting (completed trips only), utilisation 0.090.

The absolute reward is lower than Phase 5 because the revised reward
charges all waiting minutes, including those of requests that eventually
cancel.

### Revised DQN training run

Same 60-episode configuration; 14,337 gradient steps; 31.5 s; final
epsilon 0.740.

- Episode reward: first 10 average -2902.11, last 10 average -2247.36;
  best -1920.13, worst -3236.00. The 10-episode moving average falls from
  -2902.11 to -2247.36 (not monotonic).
- Last 10 episodes: 10.8 trips, 100.0 cancellations, 24.24 min average
  waiting, utilisation 0.143.
- Mean Huber loss: first five 4.015, 1.670, 2.184, 1.892, 2.231; last five
  6.119, 6.082, 6.236, 6.076, 6.080; average 4.482. Loss grows with the
  magnitude of accumulated Q-targets and is not evidence of convergence.

### Greedy inference comparison (fresh seeds 201, 202, 203)

All four checkpoints were evaluated with greedy policies on the same three
fresh 240-minute scenarios (720 decisions each) under the revised reward.

| Checkpoint | Mean reward | Trips / ep | Cancellations / ep | Avg wait (min) | Utilisation | Total km | Empty km |
|---|---|---|---|---|---|---|---|
| Original Q-Learning | -2399.21 | 17.33 | 99.33 | 25.13 | 0.164 | 605.92 | 494.42 |
| Refined Q-Learning | -2597.17 | 11.00 | 105.33 | 31.10 | 0.108 | 653.44 | 580.44 |
| Original DQN | -1813.00 | 0.00 | 117.33 | n/a | 0.000 | 1.00 | 1.00 |
| Refined DQN | -1801.83 | 1.33 | 116.00 | 7.50* | 0.468 | 17.67 | 9.33 |

`*` Based on only 4 completed trips across the three episodes, so this
average is a tiny sample and is not comparable with the Q-Learning values.

Action totals over 720 decisions:

- Original Q-Learning: 54 dispatches, 155 waits, 511 repositions.
- Refined Q-Learning: 37 dispatches, 170 waits, 513 repositions.
- Original DQN: 0 dispatches, 568 waits, 152 repositions toward zone 4.
- Refined DQN: 4 dispatches, 657 waits, 59 repositions toward zone 5.

Interpretation, limited to the measured results:

- The original DQN policy is behaviourally unchanged (still no
  dispatches), but under the revised reward its idling now scores
  -1813.00 instead of the old -421.50. Idling is no longer cheap.
- The refined DQN improves its own training reward (-2902.11 to
  -2247.36) and dispatches for the first time (4 dispatches, 0 to 1.33
  trips/episode). It is still a poor policy: 657 waits out of 720
  decisions, so no useful-policy or near-optimality claim is made.
- The refined Q-Learning checkpoint performs slightly worse than the
  original Q-Learning checkpoint on these fresh seeds (11.00 versus
  17.33 trips, -2597.17 versus -2399.21 reward, 0.108 versus 0.164
  utilisation). No Q-Learning improvement is claimed from this short run.
- Every model still leaves most requests unserved (99.33-117.33
  cancellations from roughly 120 requests per episode), so scenario
  saturation remains the dominant issue and belongs to the evaluation
  phase.

### Checkpoint integrity

The original checkpoints were hashed before and after training and
evaluation and were not modified:

| Checkpoint | SHA-256 |
|---|---|
| `models/q_learning/q_learning_seed123_ep60.json` | `99549AFFCA8A16AF13119EA1B9D474D67E903FB4BC51A8789958695E1CE77B37` |
| `models/dqn/dqn_seed123_ep60.pt` | `1677B70DCCB83BBE869DCF48AD30CC471B2B1F0362214E6FC82434BB81B7AD6B` |

Hashes of the new refined files:
`q_learning_refined_seed123.json` —
`5843FFED6DD6908B265F2B12C76EC5D180301D9B3406FFB848F12C14764FBA23`;
`dqn_refined_seed123.pt` —
`68FE816D88476CFFBF6B1CF1BC0FC04FC8EBDD7FEDF304EC4EE2475EFAF013CB`.

Inference immutability was re-checked: the Q-table was byte-identical
before and after greedy inference, and the DQN online and target
parameters were bit-identical.

### Known limitations

- 60 episodes is a short demonstration; neither agent converges, and no
  optimality or superiority claim is made.
- Refined Q-Learning did not improve on the original checkpoint in the
  fresh-scenario comparison; the revised reward did not translate into a
  better greedy tabular policy within this budget.
- Refined DQN still waits on almost every decision. Its four dispatches
  show that the incentive change reached the learned values, but the
  policy is not useful yet.
- Fleet utilisation is occupied km divided by total km and is 0 when the
  fleet does not drive, so a near-zero-distance policy can display a high
  or zero value from a tiny sample.
- Q-Learning and DQN wall times differ (6.1 s versus 31.5 s) although the
  episode and seed configuration is identical.

### Acceptance criteria

| Criterion | Status |
|---|---|
| Incremental waiting penalty for not-yet-picked-up requests | Met |
| Waiting or assigned requests accrue until pickup | Met (tested) |
| No waiting minute or cancellation counted twice | Met (tested) |
| Cancellation penalty reviewed and calibrated | Met (retained at 5.0 with documented rationale) |
| Trip, empty-distance and operating-cost components retained | Met (tested) |
| Weights centralised in `config.py` | Met |
| Waiting cannot earn an attractive reward while requests wait | Met (wait-only -15.0 versus serve +7.0) |
| Both agents retrained with comparable seeds/configurations | Met (60 episodes, seed 123) |
| Trips, cancellations, waiting and utilisation recorded | Met (training and inference) |
| DQN loss recorded | Met |
| Original checkpoints preserved | Met (SHA-256 unchanged) |
| Complete suite passes in WSL2 | Met (207/207) |

---

## Phase 7 — Streamlit Application

### Application structure

The interface is a single Streamlit entry point with UI-independent support
modules, so all application logic is testable without a browser:

```text
app.py                          five-section Streamlit UI and sidebar
application/__init__.py         package marker
application/simulation_runner.py scenario config, baselines, episode runner,
                                checkpoint metadata, aggregation, CSV export
application/rendering.py        pure-SVG city grid, routes, requests, traffic
tests/test_application.py       24 Phase 7 tests
requirements.txt                streamlit>=1.30 added
```

Design decisions:

- `application/simulation_runner.py` contains no Streamlit, pandas or
  plotting imports. It builds `TaxiFleetEnv` through the existing
  `Scenario.make_env()`, reuses the existing 18 actions and reward
  components, and reads metrics from `FleetSimulator.summary()`.
- **Random** samples uniformly from the currently feasible actions with a
  seeded `random.Random`. **Nearest Taxi** executes the existing
  `DISPATCH_ACTION` when feasible and otherwise `WAIT_ACTION`; it does not
  add a new dispatch rule.
- Q-Learning and DQN inference load the saved checkpoints through the
  existing `QLearningAgent.load` / `DQNAgent.load` and call the existing
  greedy `select_action(..., training=False)`. No trainer, optimiser or
  reward code runs during inference.
- The live view advances the same environment object stored in
  `st.session_state`; every visual is generated from its current state.
  Taxi markers interpolate `edge_progress_min / edge_time_min` along the
  current road edge, dashed lines are the taxis' actual remaining
  `route_nodes`, road colours are the `TrafficManager`'s current
  conditions, and request markers are the actual waiting/assigned
  requests.
- Charts use only `st.line_chart` / `st.bar_chart` / `st.dataframe`, so no
  plotting dependency was added. `width="stretch"` matches the installed
  Streamlit 1.67 API.
- In-app training constructs a fresh agent and calls the existing
  `train_q_learning` / `train_dqn`. It is ephemeral: no checkpoint is saved
  or overwritten.

### The five sections

1. **Overview Dashboard** — runs an actual Nearest Taxi scenario and shows
   total taxis, passenger requests, completed trips, waiting/pending and
   cancelled requests, average waiting time, fleet utilisation, empty and
   total distance, operating cost (total km × configured cost weight),
   episode reward, taxi status counts and road-condition counts. Scenario
   seed, demand rate, traffic and duration are configurable.
2. **RL Training** — selects Q-Learning or DQN, configures episodes, seed,
   demand, duration, traffic, and the algorithm's learning parameters
   (learning rate, discount, epsilon start/min/decay, plus batch size,
   replay capacity and target-update frequency for DQN). Displays the
   actual per-episode reward, 10-episode moving average, trips,
   cancellations, waiting/journey times, utilisation, epsilon, DQN mean
   Huber loss and gradient steps, with reward/loss charts and a results
   table.
3. **Live Fleet Simulation** — renders the 10 × 10 grid and its 16 zones,
   the current traffic colour of every road, taxi positions along their
   current edges, remaining routes, waiting/assigned requests and a legend.
   Step, run-10 and animated play-20 controls advance real environment
   transitions; tables show every taxi, recent requests, traffic counts
   and the latest decisions with their actual rewards.
4. **Trained Model Inference** — selects Q-Learning or DQN and the
   original or refined checkpoint, shows checkpoint metadata (episodes,
   Q-table size or network architecture, hyperparameters, file size), and
   runs one fresh greedy episode with configurable seed/demand/traffic/
   duration. Displays reward, trips, cancellations, waiting/journey,
   utilisation, empty distance, action distribution, the decision log, and
   a success check confirming the loaded parameters were unchanged.
5. **Evaluation and Reports** — runs Random, Nearest Taxi, Q-Learning and
   DQN on identical seeds (up to five) with selectable original/refined
   checkpoints. Shows an aggregate table plus charts for trips/
   cancellations/pending, waiting/journey, utilisation/empty distance and
   reward/operating cost, a per-episode table, and two CSV downloads
   (aggregate and per-episode).

Known limitations are shown in the sidebar and in the inference and
evaluation sections: the checkpoints are 60-episode demonstrations, the
refined Q-Learning checkpoint underperformed the original on fresh seeds,
both DQN policies still wait on most decisions, cancellations are high
because 0.5 requests/min saturates the fleet, average waiting/journey
times cover completed trips only, and utilisation is occupied km divided
by total km.

### Files created

| File | Purpose |
|---|---|
| `app.py` | Streamlit entry point with the five required sections and sidebar |
| `application/__init__.py` | Application support package marker |
| `application/simulation_runner.py` | Scenarios, baseline policies, episode runner, checkpoint metadata, aggregation and CSV |
| `application/rendering.py` | Actual-state SVG city/taxi/request/traffic rendering and legend |
| `tests/test_application.py` | 24 tests: support logic, rendering, checkpoint loading and AppTest smoke |

### Files modified

| File | Change |
|---|---|
| `requirements.txt` | Added `streamlit>=1.30` (Phase 7 dependency) |
| `IMPLEMENTATION_STATUS.md` | Phase 7 status, structure, tests and results |

No simulation, environment, agent, trainer, routing or traffic code was
changed, and no model file was written.

### Dependencies added

`streamlit 1.67.0` was installed into the verified WSL2 virtual
environment, which also brought `pandas 3.1.1`, `numpy 2.5.5`,
`altair 6.3.0` and their transitive dependencies. Earlier WSL work used
PyTorch without NumPy; NumPy is now present as a Streamlit dependency but
project code still does not import it.

### Test results

`~/.venvs/taxi/bin/python -m pytest tests/ -q` — **231 passed, 0 failed**
in 5.12 s (WSL2 Debian, Python 3.12.16). This is the previous 207 tests
plus 24 Phase 7 tests.

Phase 7 coverage:

- Scenario construction propagates seed, demand rate, traffic flag,
  duration and decision interval to the existing environment.
- Nearest Taxi waits without demand and dispatches with demand; Random
  actions are feasible, seeded and reproducible; unknown policies raise.
- An actual Nearest Taxi episode reports 20 decisions for a 20-minute
  scenario, request totals equal completed + cancelled + pending,
  utilisation stays in [0, 1], and taxi status keys cover all four
  statuses.
- Random episodes are exactly reproducible.
- Q-Learning and DQN application episodes match the existing
  `run_inference_episode` / `run_dqn_inference_episode` results
  (reward, trips, cancellations) and report `model_unchanged=True`.
- All four checkpoint paths exist, are distinct and resolve to the
  expected original/refined filenames; Q and DQN metadata matches the
  saved 60-episode runs.
- Aggregation computes per-policy means in the canonical order; CSV
  output contains the metric fields and excludes the long decision log.
- Live stepping advances one minute per action, stops at the episode
  limit, rejects model policies, and produces correct taxi/request rows.
- SVG output contains the grid, taxi routes, request markers and the
  expected status colours, and changes after a real environment
  transition.
- `AppTest` executes `app.py` headlessly and switches through all five
  sections with no exception.

An additional interactive `AppTest` pass confirmed: a two-episode
Q-Learning training run, a live "Step 1 min" transition, a greedy
Q-Learning inference submission (model-unchanged success message), and a
full evaluation run (3 seeds × 4 policies) with two dataframes and two
download buttons, all without exceptions. The Streamlit server also
started headlessly on port 8599 (`Uvicorn server started`, local URL
served).

### Checkpoint-load verification

All four checkpoints were hashed before and after Phase 7 inference work:

| Checkpoint | SHA-256 before/after | Metadata observed |
|---|---|---|
| `models/q_learning/q_learning_seed123_ep60.json` | `99549AFFCA8A16AF13119EA1B9D474D67E903FB4BC51A8789958695E1CE77B37` (unchanged) | 60 episodes, 987 states |
| `models/q_learning/q_learning_refined_seed123.json` | `5843FFED6DD6908B265F2B12C76EC5D180301D9B3406FFB848F12C14764FBA23` (unchanged) | 60 episodes, 964 states |
| `models/dqn/dqn_seed123_ep60.pt` | `1677B70DCCB83BBE869DCF48AD30CC471B2B1F0362214E6FC82434BB81B7AD6B` (unchanged) | 60 episodes, 64-64 network |
| `models/dqn/dqn_refined_seed123.pt` | `68FE816D88476CFFBF6B1CF1BC0FC04FC8EBDD7FEDF304EC4EE2475EFAF013CB` (unchanged) | 60 episodes, 64-64 network |

A fresh verification episode (seed 401, 30 min) loaded every checkpoint and
reported `model_unchanged=True`; Q-table and network parameter signatures
were identical before and after inference. File hashes were identical
before and after the whole run, so neither original nor refined
checkpoints were modified.

### Known limitations / issues

- The app intentionally supports only Random and Nearest Taxi in the live
  section; trained-model rollouts belong to the inference section, which
  keeps state free of learning agents.
- In-app training is ephemeral and short by default (10 episodes); it does
  not save checkpoints, so it cannot overwrite the preserved models.
- The evaluation form caps the seed list at five to keep the interactive
  run responsive; this is a UI limit, not a simulation limit.
- Taxi rendering interpolates only along the committed current edge; it
  does not redraw mid-segment traffic re-routing (the simulation does not
  re-route mid-journey either).
- Streamlit adds pandas/numpy/altair to the environment. No project module
  imports them except `app.py` for table/chart display.
- The honest model limitations listed above remain in force; the app
  repeats the measured Phase 5/6A results and claims no improvement or
  optimality.

### Acceptance criteria

| Criterion | Status |
|---|---|
| Exactly five required sections exist | Met |
| Overview shows taxis, requests, trips, waiting/cancelled, average wait and utilisation | Met |
| Training selects Q-Learning/DQN, configures parameters and displays actual metrics plus DQN loss | Met |
| Live simulation shows the 10 × 10 grid, taxis, requests, routes, traffic and real statistics | Met |
| Animations reflect actual environment transitions | Met (edge interpolation, real remaining routes) |
| Inference loads original/refined checkpoints and runs a fresh greedy scenario | Met |
| Inference never retrains or modifies parameters | Met (verified unchanged, hashes preserved) |
| Evaluation compares all four policies with metrics, charts and CSV export | Met |
| Existing implementations reused; no new algorithms/features/reward/state/action/routing/traffic changes | Met |
| Phase 1-6A functionality preserved | Met (all previous tests pass) |
| Original and refined checkpoints preserved | Met (four SHA-256 hashes unchanged) |
| Complete suite passes in WSL2 | Met (231/231) |

---

## Phase 8 — Evaluation and Comparison

### Experimental setup

The evaluation reuses the Phase 7 application support
(`application.simulation_runner`) and therefore the same environment,
actions, reward and checkpoint loaders as the Streamlit "Evaluation and
Reports" section. No simulation, environment, agent, trainer, routing or
traffic code was changed.

| Item | Setting |
|---|---|
| City / fleet | 10 × 10 grid, 16 zones, 10 taxis |
| State / actions | 35 features, 18 actions (unchanged) |
| Demand | 0.5 requests/min (saturating) |
| Episode duration | 240 simulated minutes |
| Decision interval | 1 minute (240 decisions/episode) |
| Maximum request wait | 20 minutes |
| Traffic | Enabled (Phase 3 conditions) |
| Evaluation seeds | 501–510 (10 unseen seeds; training used 123) |
| Policies | Random, Nearest Taxi, Q-Learning, DQN |
| Checkpoints | Original and refined Q-Learning/DQN (four files) |
| Episodes | 60 (10 seeds × 6 configurations) |
| Inference mode | Greedy, no learning updates |

Every configuration saw exactly the same scenario for a given seed.
Random uses a seed-derived RNG; Nearest Taxi and the greedy models are
deterministic. Model parameters were signature-checked before and after
each episode (`model_unchanged=True` for all 40 model episodes).

The interactive equivalent is the Streamlit "5. Evaluation and Reports"
section: selecting "Original" reproduces the first four configurations,
and selecting "Refined" reproduces the last four (the baselines repeat
identically for the same seeds). That section also renders the comparison
charts and exports the same aggregate/per-episode CSV formats.

### Aggregate results (means over 10 seeds)

| Configuration | Trips | Cancelled | Pending | Avg wait (min) | Avg journey (min) | Utilisation | Empty km | Total km | Reward | Operating cost |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 10.50 | 97.40 | 9.70 | 27.50 | 16.61 | 0.08 | 795.65 | 869.33 | -2781.22 | 434.67 |
| Nearest Taxi | 70.00 | 30.70 | 16.90 | 26.62 | 15.91 | 0.51 | 471.48 | 959.58 | -1796.82 | 479.79 |
| Q-Learning (original) | 17.80 | 89.20 | 10.60 | 27.85 | 15.01 | 0.16 | 601.06 | 720.62 | -2435.27 | 360.31 |
| Q-Learning (refined) | 9.90 | 97.20 | 10.50 | 25.83 | 15.30 | 0.10 | 621.60 | 688.78 | -2516.39 | 344.39 |
| DQN (original) | 0.00 | 108.50 | 9.10 | n/a | n/a | 0.00 | 1.40 | 1.40 | -1671.55 | 0.70 |
| DQN (refined) | 0.70 | 107.80 | 9.10 | 13.00 | 14.40 | 0.29 | 3.50 | 8.40 | -1664.55 | 4.20 |

Standard deviations (population) are in `REPORT.md`: completed-trip SD was
3.17 (Random), 2.19 (Nearest), 7.28 (Q original), 4.28 (Q refined), 0.00
(DQN original) and 0.78 (DQN refined).

### Per-episode results (completed trips by seed)

| Seed | Random | Nearest Taxi | Q orig. | Q refined | DQN orig. | DQN refined |
|---|---|---|---|---|---|---|
| 501 | 14 | 73 | 29 | 7 | 0 | 0 |
| 502 | 14 | 68 | 23 | 9 | 0 | 0 |
| 503 | 10 | 68 | 16 | 9 | 0 | 1 |
| 504 | 4 | 72 | 5 | 7 | 0 | 1 |
| 505 | 11 | 71 | 9 | 10 | 0 | 2 |
| 506 | 7 | 71 | 19 | 3 | 0 | 0 |
| 507 | 14 | 71 | 27 | 13 | 0 | 1 |
| 508 | 11 | 66 | 22 | 20 | 0 | 0 |
| 509 | 8 | 72 | 14 | 12 | 0 | 0 |
| 510 | 12 | 68 | 14 | 9 | 0 | 2 |

The complete per-episode record (all metrics, every seed and
configuration) is in `results/phase8_evaluation/per_episode.csv` and in
Section 3 of `results/phase8_evaluation/REPORT.md`. Aggregate results are
also exported to `results/phase8_evaluation/aggregate.csv`.

### Observations from the measured results

- **Nearest Taxi led on service in this scenario.** It completed 70.0
  trips per episode on average versus 17.8 (Q original), 10.5 (Random),
  9.9 (Q refined) and 0.7/0.0 (DQN), and had the fewest cancellations
  (30.7 vs 89.2–108.5). It led on completed trips in all 10 individual
  seeds (66–73 trips versus at most 29 for any other configuration).
- **Q-Learning (original) was the stronger of the two tabular
  checkpoints.** It averaged 17.8 trips versus 9.9 for the refined
  checkpoint and was above it on 8 of 10 seeds. This repeats the Phase 6A
  finding; the refined checkpoint is not shown to be an improvement.
- **The DQN policies barely served passengers.** Original DQN completed
  no trips in any seed; refined DQN completed 7 trips in total across 10
  episodes (0–2 per episode). Their near-zero distance and utilisation
  figures come from almost never driving.
- **Reward does not rank service quality.** DQN had the least negative
  mean reward (-1664.55 to -1671.55) while completing almost no trips,
  because idling avoids empty-distance, operating-cost and waiting
  penalties. Nearest Taxi served far more passengers but scored
  -1796.82 because it drove more total distance (959.58 km). Reward must
  therefore be read together with trips, cancellations and distance; it
  is not used here as a standalone superiority measure.
- **Waiting times are similar across active policies** (25.8–27.9 min)
  because they are averaged over completed trips only. Refined DQN's
  13.0 min is based on 7 trips in total and is not comparable.
- **Distance trade-off:** Nearest Taxi had the highest total distance
  (959.58 km) and operating cost (479.79) because it served many more
  trips, while its empty distance (471.48 km) was lower than Random
  (795.65 km), Q original (601.06 km) and Q refined (621.60 km).
- Under this saturated-demand scenario, no RL policy outperformed the
  Nearest Taxi baseline on completed trips or cancellations. No general
  or statistically significant superiority claim is made for any policy;
  the numbers describe these 10 seeds and this single scenario.

### Files created

| File | Purpose |
|---|---|
| `evaluation/__init__.py` | Phase 8 evaluation package marker |
| `evaluation/phase8_evaluation.py` | Reproducible 6-configuration evaluator, aggregation, CSV and report generation, checkpoint hashing |
| `tests/test_phase8_evaluation.py` | 7 tests: configuration coverage, identical scenarios, aggregation, CSV/report outputs |
| `results/phase8_evaluation/aggregate.csv` | Mean metrics per configuration |
| `results/phase8_evaluation/per_episode.csv` | All metrics for all 60 episodes |
| `results/phase8_evaluation/metadata.json` | Seeds, scenario, configurations and checkpoint hashes |
| `results/phase8_evaluation/REPORT.md` | Full evaluation report with aggregate and per-episode tables |

### Files modified

| File | Change |
|---|---|
| `IMPLEMENTATION_STATUS.md` | Phase 8 status, setup, results, observations and limitations |

No existing checkpoint, simulation, environment, agent, trainer, routing,
traffic or Phase 7 application file was modified.

### Test results

`~/.venvs/taxi/bin/python -m pytest tests/ -q` — **238 passed, 0 failed**
in 6.88 s (WSL2 Debian, Python 3.12.16): the previous 231 tests plus 7
Phase 8 tests.

Phase 8 coverage: all four policies are present; both original and
refined Q-Learning/DQN checkpoints are configured; checkpoints exist and
are distinct; the default scenario matches the training/evaluation
configuration; every configuration sees the same seeds and the same
number of decisions; model episodes report unchanged parameters;
aggregation preserves the declared configuration order and contains every
required metric plus standard deviations; the evaluator writes aggregate
CSV, per-episode CSV, metadata and a report; and per-episode rows match
the underlying results.

The full experiment was run twice and produced identical aggregate
numbers, confirming reproducibility for fixed seeds.

### Checkpoint integrity

SHA-256 before and after the 60-episode evaluation:

| Checkpoint | SHA-256 | Status |
|---|---|---|
| `models/q_learning/q_learning_seed123_ep60.json` | `99549AFFCA8A16AF13119EA1B9D474D67E903FB4BC51A8789958695E1CE77B37` | Unchanged |
| `models/q_learning/q_learning_refined_seed123.json` | `5843FFED6DD6908B265F2B12C76EC5D180301D9B3406FFB848F12C14764FBA23` | Unchanged |
| `models/dqn/dqn_seed123_ep60.pt` | `1677B70DCCB83BBE869DCF48AD30CC471B2B1F0362214E6FC82434BB81B7AD6B` | Unchanged |
| `models/dqn/dqn_refined_seed123.pt` | `68FE816D88476CFFBF6B1CF1BC0FC04FC8EBDD7FEDF304EC4EE2475EFAF013CB` | Unchanged |

The evaluator raises an error if any hash changes during a run; none did.

### Known limitations

- Ten seeds of one scenario provide descriptive comparisons only. There
  is no confidence-interval or significance test, and no sensitivity
  analysis over demand, traffic, duration or fleet size.
- All checkpoints are 60-episode demonstration models and none is
  converged. They were trained with seed 123 and may not generalise.
- Refined Q-Learning is worse than the original on these seeds, and DQN
  still waits on nearly every decision.
- The 0.5 requests/min scenario saturates the fleet, so cancellations
  dominate. Reward magnitudes mainly reflect exposure to unserved demand
  and avoidable driving costs, not policy quality.
- Average waiting and journey times cover completed trips only; policies
  with few trips can show misleadingly low values or no value at all.
- Utilisation is occupied km / total km; a near-idle policy can show 0.00
  or a high value from a tiny distance sample.
- Only greedy inference is evaluated; exploration behaviour is not part
  of this comparison.

### Acceptance criteria

| Criterion | Status |
|---|---|
| Random, Nearest Taxi, Q-Learning and DQN evaluated | Met (6 configurations) |
| Identical scenarios and seeds for every policy | Met |
| Original and refined Q-Learning/DQN checkpoints evaluated | Met (4 checkpoints) |
| Existing evaluation functionality reused | Met (`run_episode`, `Scenario`, checkpoint metadata) |
| Trips, waiting, cancellations, utilisation, empty/total distance and reward reported | Met |
| Aggregate and per-episode results included | Met (tables, CSVs and report) |
| Setup, results, observations and limitations documented | Met (this section and `REPORT.md`) |
| No unsupported algorithm-superiority claim | Met (differences reported as measured, with limitations) |
| No simulation, environment, agent, trainer, routing or traffic changes | Met |
| Checkpoints unchanged | Met (four SHA-256 hashes identical) |
| Complete suite passes in WSL2 | Met (238/238) |

---

## Phase 9 — Final Integration and Verification

### Final project structure

```text
taxi_route_optimisation/
├── app.py                     Streamlit entry point (five sections)
├── config.py                  Central validated configuration
├── routing/                   city_map.py, algorithms.py
├── simulation/                entities.py, fleet_simulator.py, traffic.py
├── environment/               actions.py, taxi_env.py
├── agents/                    q_learning_agent.py, dqn_agent.py
├── training/                  q_learning_trainer.py, dqn_trainer.py
├── application/               simulation_runner.py, rendering.py
├── evaluation/                phase8_evaluation.py
├── models/q_learning/         original and refined JSON checkpoints
├── models/dqn/                original and refined PyTorch checkpoints
├── results/phase8_evaluation/ aggregate.csv, per_episode.csv,
│                              metadata.json, REPORT.md
├── tests/                     238 tests across 10 modules
├── README.md                  setup, execution, results, limitations
├── IMPLEMENTATION_STATUS.md   phase status and measured results
├── requirements.txt
└── project documentation (PROJECT_OVERVIEW, ROADMAP,
    PHASE_DEVELOPMENT_GUIDE, DEVELOPMENT_RULES)
```

### Integration verification

- All 16 project modules imported successfully, including `config`,
  routing, simulation, traffic, environment, both agents, both trainers,
  application support/rendering, the Phase 8 evaluator and `app`.
- All six configuration validators passed:
  `validate_config`, `validate_simulation_config`,
  `validate_traffic_config`, `validate_rl_config`,
  `validate_q_learning_config`, `validate_dqn_config`.
- Structural consistency confirmed: 100 intersections, 180 roads,
  16 zones, connected graph, 10 taxis, 35-feature state and 18 actions.
- Checkpoint metadata was readable for all four models; the original
  Q-table contains 987 states and the DQN network has 7,634 parameters.
- All four checkpoints loaded independently and completed a 20-decision
  greedy episode with `model_unchanged=True`.
- Phase 8 artifacts were present and readable: `aggregate.csv` (6
  configuration rows), `per_episode.csv` (60 episode rows),
  `metadata.json` and `REPORT.md`.
- The Streamlit server started headlessly on port 8601 and
  `http://localhost:8601/_stcore/health` returned HTTP 200 with body
  `ok`.

### End-to-end application verification

The five sections were executed through Streamlit `AppTest` with the real
application script:

| Section | Verification result |
|---|---|
| 1. Overview Dashboard | Rendered 14 metrics with no exception |
| 2. RL Training | Trained 2 Q-Learning episodes; last reward -2976.25; 2 charts rendered; run stored in session state |
| 3. Live Fleet Simulation | "Step 1 min" advanced to simulation time 1.0 min, generated 1 request and refreshed the SVG city view |
| 4. Trained Model Inference | Original Q-Learning: 240 decisions, reward -2537.75, unchanged; refined Q-Learning: 240 decisions, reward -2588.50, unchanged |
| 5. Evaluation and Reports | 2 seeds × 4 policies = 8 episodes, 4 aggregate rows, 2 CSV download buttons, all model episodes unchanged |

The DQN checkpoints were additionally loaded and evaluated in the
integration script and in the Phase 8 experiment; no DQN exception
occurred. Evaluation results and CSV exports remain available in
`results/phase8_evaluation/`.

### Test results

```
~/.venvs/taxi/bin/python -m pytest tests/ -q
238 passed in 6.84 s
```

Modules: `test_city_map.py` 18, `test_routing.py` 18,
`test_simulation.py` 30, `test_traffic.py` 23, `test_rl_env.py` 32,
`test_q_learning.py` 28, `test_dqn.py` 48,
`test_reward_refinement.py` 10, `test_application.py` 24,
`test_phase8_evaluation.py` 7.

### Model integrity

No training was run in Phase 9, and no checkpoint was written. Each file
was hashed before and after the integration and application checks; all
four are unchanged:

| Checkpoint | SHA-256 | Status |
|---|---|---|
| `models/q_learning/q_learning_seed123_ep60.json` | `99549AFFCA8A16AF13119EA1B9D474D67E903FB4BC51A8789958695E1CE77B37` | Unchanged |
| `models/q_learning/q_learning_refined_seed123.json` | `5843FFED6DD6908B265F2B12C76EC5D180301D9B3406FFB848F12C14764FBA23` | Unchanged |
| `models/dqn/dqn_seed123_ep60.pt` | `1677B70DCCB83BBE869DCF48AD30CC471B2B1F0362214E6FC82434BB81B7AD6B` | Unchanged |
| `models/dqn/dqn_refined_seed123.pt` | `68FE816D88476CFFBF6B1CF1BC0FC04FC8EBDD7FEDF304EC4EE2475EFAF013CB` | Unchanged |

### Environment verified

| Component | Version |
|---|---|
| OS | WSL2 Debian |
| Python | 3.12.16 |
| networkx | 3.7 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| pytest | 9.2.0 |
| streamlit | 1.67.0 |
| torch | 2.15.0+cpu (CUDA not available) |

### Installation and execution

```bash
cd /path/to/taxi_route_optimisation
python3 -m venv ~/.venvs/taxi
source ~/.venvs/taxi/bin/activate
python -m ensurepip --upgrade          # only if pip is absent
python -m pip install -r requirements.txt

python -m pytest tests/ -q             # 238 passed
streamlit run app.py                   # five-section interface

# Reproduction of the Phase 8 comparison:
PYTHONPATH=. ~/.venvs/taxi/bin/python -m evaluation.phase8_evaluation
```

### Documentation finalised

- **`README.md` was missing and has been created.** It documents the
  project purpose, structure, environment and dependencies, installation,
  Streamlit usage, tests, evaluation reproduction, measured results,
  checkpoint hashes, metric definitions, documentation map and
  limitations.
- `IMPLEMENTATION_STATUS.md` now records Phase 9 verification and marks
  Phases 7 and 8 approved, Phase 9 awaiting approval.
- `results/phase8_evaluation/REPORT.md` remains the detailed evaluation
  record; its measured values and CSV files were not modified in Phase 9.
- Existing project documents (`PROJECT_OVERVIEW.md`,
  `PHASE_DEVELOPMENT_GUIDE.md`, `ROADMAP.md`, `DEVELOPMENT_RULES.md`) were
  reviewed for consistency and left unchanged; they still describe the
  agreed scope accurately.
- `requirements.txt` was already complete; no dependencies were added in
  Phase 9.

### Known limitations and remaining issues

- No functional or integration defects were found in this verification.
- The four checkpoints are 60-episode demonstration models and are not
  converged.
- In the Phase 8 evaluation, Nearest Taxi completed 70.0 trips per episode
  versus 17.8 (Q original), 10.5 (Random) and 9.9 (Q refined); the DQN
  policies served 0.0 and 0.7. No RL policy improved on the baseline on
  trips or cancellations.
- Refined Q-Learning performed below the original checkpoint; both DQN
  policies wait on most decisions.
- Evaluation covers 10 seeds of one saturated scenario; results are
  descriptive with no significance testing or sensitivity analysis.
- Waiting and journey averages cover completed trips only; utilisation can
  be distorted by very small driven distances.
- In-app training is ephemeral and intentionally does not save checkpoints;
  the saved models are the reviewed Phase 5/6A artifacts.
- PyTorch is CPU-only and may not load under Windows Smart App Control;
  WSL2/Linux is the verified runtime.
- Streamlit prints a harmless usage-statistics notice and WSL file-watcher
  notice at startup.

### Acceptance criteria

| Criterion | Status |
|---|---|
| All modules work together and import cleanly | Met (16 modules) |
| Configuration is consistent and validated | Met (all validators pass) |
| Application starts and the five sections work | Met (AppTest + HTTP 200) |
| Training, inference and evaluation workflows verified | Met |
| Evaluation results and CSV exports accessible | Met |
| All four checkpoints load correctly | Met (all unchanged) |
| Four checkpoint SHA-256 hashes preserved | Met |
| Complete test suite passes | Met (238/238) |
| README and status documentation finalised | Met |
| Results reported honestly without RL superiority claim | Met |
| No new features, algorithms, reward/state/action/simulation changes | Met |
| No dependencies added in Phase 9 | Met |
