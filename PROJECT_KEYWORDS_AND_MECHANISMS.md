# Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

## Keywords, Mechanisms and Implementation Report

This is the single technical reference for the project. It explains:

- every important keyword used in the code, documentation and demonstration;
- what the keyword means;
- why the project uses it;
- how the mechanism works;
- exactly which file, class or function implements it;
- the parameters and measured results that were actually obtained.

The report describes the implementation as it exists. It does not introduce new
features, algorithms, metrics or results, and it does not claim that
reinforcement learning outperforms the Nearest Taxi baseline. The project is a
simulation-based academic prototype; it does not use real taxi data.

**Evidence basis:** source code in the project root, the preserved checkpoints
in `models/`, the measured Phase 8 outputs in
`results/phase8_evaluation/`, and the 238-test suite. All numerical results
quoted here are taken from those files.

---

## 1. The project in one page

### 1.1 Problem being solved

A fleet of 10 taxis operates on a 10 × 10 city grid with 16 management zones.
Passenger requests arrive randomly. Each road has a traffic condition that
changes over time. At every simulated minute the fleet controller chooses one
of 18 actions:

- dispatch the best feasible taxi to a waiting passenger;
- reposition an idle taxi toward one of the 16 zones;
- wait.

The project compares two reinforcement-learning agents (tabular Q-Learning and
a Deep Q-Network) with two non-learning baselines (Random and Nearest Taxi) on
identical scenarios.

### 1.2 End-to-end pipeline

```text
config.py
   |
   v
routing/city_map.py  --->  NetworkX grid graph, zones, centroids
   |
   v
simulation/traffic.py ---> per-road low/medium/high conditions
   |
   v
simulation/fleet_simulator.py ---> requests, taxis, assignment, movement, metrics
   |
   v
environment/taxi_env.py ---> 35-feature state, 18 actions, masking, reward
   |
   +----------------------+----------------------+
   |                                             |
   v                                             v
agents/q_learning_agent.py                 agents/dqn_agent.py
training/q_learning_trainer.py             training/dqn_trainer.py
   |                                             |
   +----------------------+----------------------+
                          |
                          v
application/simulation_runner.py ---> scenarios, baselines, inference, CSV
application/rendering.py         ---> live SVG city view
app.py                           ---> five-section Streamlit interface
evaluation/phase8_evaluation.py  ---> reproducible 60-episode comparison
```

### 1.3 Module map

| Module | Responsibility |
|---|---|
| `config.py` | Central parameters and validators |
| `routing/city_map.py` | Grid graph, intersections, roads, zones, centroids |
| `routing/algorithms.py` | Dijkstra and A* shortest paths |
| `simulation/entities.py` | `Taxi`, `PassengerRequest`, status enums |
| `simulation/fleet_simulator.py` | Request generation, assignment, movement, summary |
| `simulation/traffic.py` | Traffic conditions, multipliers, resampling |
| `environment/actions.py` | Action ids and action descriptions |
| `environment/taxi_env.py` | RL interface, state, masking, reward accounting |
| `agents/q_learning_agent.py` | Tabular Q-Learning, epsilon-greedy, JSON persistence |
| `agents/dqn_agent.py` | Q-network, replay buffer, target network, PyTorch checkpoints |
| `training/q_learning_trainer.py` | Q-Learning training/inference loops and metrics |
| `training/dqn_trainer.py` | DQN training/inference loops and metrics |
| `application/simulation_runner.py` | UI-independent scenarios, baselines, inference, aggregation, CSV |
| `application/rendering.py` | SVG rendering of the live simulation |
| `app.py` | Streamlit five-section application |
| `evaluation/phase8_evaluation.py` | Phase 8 comparison experiment and report generation |
| `tests/` | 238 automated tests |

### 1.4 Design principles visible in the implementation

1. **Central configuration.** Important values live in `config.py` and are
   validated before use.
2. **Reuse, not duplication.** The Streamlit app, the Phase 8 evaluator and the
   trainers all use the same environment and simulator.
3. **Reproducibility.** Seeds control demand, traffic, exploration and network
   initialisation.
4. **Safe inference.** Loading and running a model never trains it or writes to
   its checkpoint.
5. **Honest reporting.** The measured results are reported as they are, including
   cases where RL does not beat the baseline.

---

## 2. Keyword glossary

The tables below give the meaning, project purpose and implementation location
of each term. Mechanisms are explained in detail in Section 3.

### 2.1 General reinforcement-learning and software terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Reinforcement learning (RL) | Learning a policy by interacting with an environment and maximising cumulative reward | Used to learn dispatch/reposition decisions instead of hand-coding every rule | `environment/taxi_env.py`, `agents/`, `training/` |
| Agent | The decision-making component | Selects one of the 18 fleet actions from the current state | `QLearningAgent`, `DQNAgent` |
| Environment | The world the agent interacts with | Wraps the taxi simulation behind `reset`, `step`, `state`, `action_mask` | `TaxiFleetEnv` |
| Policy | A rule mapping states to actions | The learned greedy policy is what is evaluated; epsilon-greedy is used during training | `select_action(..., training=...)` |
| Episode | One complete simulation run | A fixed 240-minute horizon gives every policy the same amount of time | `TaxiFleetEnv.reset` to termination |
| Decision step | One action followed by one decision interval | The controller acts once per simulated minute | `TaxiFleetEnv.step`, `RL_DECISION_INTERVAL_MIN = 1.0` |
| State / observation | The information the agent sees | A compact 35-float summary of fleet supply, demand, busyness, urgency and time | `TaxiFleetEnv._compute_state` |
| Action | A choice the agent can make | The 18-action fleet interface | `environment/actions.py` |
| Reward | A scalar feedback signal for one interval | Encodes the business objective: serve passengers, avoid delay, avoid wasted driving and cancellations | `TaxiFleetEnv._compute_reward` |
| Return | Discounted sum of future rewards | The quantity Q-values estimate | Q-Learning and DQN target formulas |
| Terminal state | The end of an episode | At 240 minutes no further action is possible | `TaxiFleetEnv.step` termination check |
| Exploration | Trying actions that are not currently believed to be best | Helps discover better dispatch/reposition behaviour | Epsilon-greedy selection |
| Exploitation | Choosing the action with the highest estimated value | Used for greedy inference and for the non-random part of training | `select_action` |
| Baseline | A simple non-learning policy used for comparison | Random and Nearest Taxi provide reference performance | `application/simulation_runner.py` |
| Inference | Running a trained model without learning | Measures the saved policy and verifies it is unchanged | `run_episode`, `run_inference_episode`, `run_dqn_inference_episode` |
| Checkpoint | A saved model file | Preserves trained Q-tables and DQN networks for later evaluation | `models/` |
| Seed | Starting value for a pseudo-random generator | Makes demand, traffic, exploration and initialisation reproducible | `random.Random(seed)`, `torch.manual_seed(seed)` |
| RNG | Pseudo-random number generator | Produces reproducible random streams | Python `random`, PyTorch generator |
| Hyperparameter | A setting chosen before training | Controls learning rate, discount, exploration, batch size, etc. | `config.py` |
| Configuration validation | Checking parameters before use | Fails early with a clear error instead of producing an invalid simulation | `validate_config`, `validate_simulation_config`, `validate_traffic_config`, `validate_rl_config`, `validate_q_learning_config`, `validate_dqn_config` |
| Reproducibility | Obtaining the same result from the same inputs | Required for fair comparison and for re-running the demonstration | Seeded environment, agents and evaluation |

### 2.2 City, graph and routing terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Grid city | A city represented as a square lattice of intersections | Simple, connected and easy to visualise | `CityMap._build_graph` |
| Intersection / node | One point in the road network | A taxi or passenger is always at an intersection | `Intersection`, graph nodes |
| Road / edge | A connection between adjacent intersections | Defines where taxis can drive | `Road`, graph edges |
| Graph | A set of nodes and edges | Natural representation for routing | `networkx.Graph` |
| Undirected graph | A road can be travelled in both directions | One road serves both directions | `nx.Graph` |
| Adjacency | Two intersections directly connected by a road | Used by shortest-path search | Graph neighbours |
| Block distance | Length of one road segment | Converts graph hops into kilometres | `BLOCK_DISTANCE_KM = 1.0` |
| Base travel time | Travel time on a road with no traffic delay | Reference time before applying traffic | `base_travel_time_min` |
| Speed | Assumed taxi speed | Converts distance to base time: 1 km at 30 km/h = 2 min | `DEFAULT_SPEED_KMH = 30.0` |
| Zone | A group of intersections used for fleet management | Reduces the state and action space to a manageable size | 16 zones in `CityMap` |
| Zone band | A rectangular region of the grid assigned to a zone | Creates a 4 × 4 zone layout | `CityMap._zone_id` |
| Zone centroid | The central intersection of a zone | Target point for repositioning actions | `CityMap.zone_centroid` |
| Connectivity | Every intersection can reach every other intersection | Guarantees that a route exists when a taxi and request exist | `CityMap.is_connected` |
| Dijkstra | Shortest-path algorithm for non-negative edge costs | Used for routing and assignment estimates | `dijkstra_route` |
| A* | Shortest-path algorithm with a heuristic | Faster search while preserving optimal cost | `a_star_route` |
| Cost attribute | The edge value being minimised | Allows routing by distance, base time or traffic-adjusted time | `distance_km`, `base_travel_time_min`, `current_travel_time_min` |
| Shortest path | The minimum-cost route between two nodes | Used for pickup, destination and repositioning routes | `_shortest_path_nodes` |
| Route | The ordered list of intersections a taxi will visit | Drives taxi movement and SVG route drawing | `RouteResult.path`, `Taxi.route_nodes` |
| Heuristic | An estimate of remaining cost | Guides A* toward the goal | `heuristic` inside `_shortest_path_nodes` |
| Manhattan distance | `abs(row1-row2) + abs(col1-col2)` on a grid | Admissible lower bound on the number of blocks to the goal | A* heuristic |
| Admissible heuristic | A heuristic that never overestimates the true remaining cost | Guarantees A* returns an optimal route | Manhattan blocks × minimum segment cost |
| Traffic-aware routing | Routing with current traffic times | A congested road should be avoided when a faster route exists | `CURRENT_TRAVEL_TIME_ATTRIBUTE` |

### 2.3 Simulation and fleet terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Discrete-time simulation | Time advances in fixed steps | Makes the RL decision interval well-defined | `SIMULATION_TIME_STEP_MIN = 1.0` |
| Simulation clock | Current simulated time in minutes | Tracks episode progress, waiting and traffic updates | `FleetSimulator.current_time` |
| Time step | Length of one simulation advance | One minute in this project | `FleetSimulator.step` |
| Poisson process | Random event process with a mean rate | Standard model for independent passenger arrivals | `_sample_poisson` |
| Arrival rate (lambda) | Mean requests per minute | Controls demand level; 0.5/min is the agreed scenario | `REQUEST_ARRIVAL_RATE_PER_MIN = 0.5` |
| Passenger request | One trip from a pickup to a destination | Unit of demand | `PassengerRequest` |
| Pickup node | Intersection where the passenger waits | Used for assignment and waiting-time measurement | `request.pickup_node` |
| Destination node | Intersection the passenger wants | Used for the occupied journey | `request.destination_node` |
| Waiting time | Request creation to pickup | Service-quality metric | `PassengerRequest.waiting_time_min` |
| Journey time | Pickup to destination | Service-duration metric | `PassengerRequest.journey_time_min` |
| Request lifecycle | Waiting → Assigned → Pickup reached → Completed, or Waiting → Cancelled | Tracks every request exactly once | `RequestStatus` |
| Assignment | Matching an idle taxi to a waiting request | Starts the pickup journey | `_assign_taxi_to_request` |
| FIFO assignment | Oldest waiting request is considered first | Fair queue discipline in the simulator | `_assign_requests` |
| Nearest idle taxi | Idle taxi with the lowest estimated travel time to the pickup | Quick, interpretable dispatch rule | `_assign_requests`, `_best_dispatch_pair` |
| Maximum wait | Time after which an unassigned request is cancelled | Models passenger patience | `MAX_WAIT_TIME_MIN = 20.0` |
| Cancellation | Request removed before pickup | Penalised in the reward and counted as a service failure | `_cancel_expired_requests` |
| Taxi status | Idle, To Pickup, Occupied or Repositioning | Drives movement, availability and display | `TaxiStatus` |
| Idle taxi | Available for a new assignment | Only idle taxis can be dispatched or repositioned | `Taxi.is_available` |
| To Pickup | Taxi is driving empty to its assigned passenger | Empty-distance phase | `TaxiStatus.TO_PICKUP` |
| Occupied | Taxi is carrying a passenger | Occupied-distance phase | `TaxiStatus.OCCUPIED` |
| Repositioning | Idle taxi is moving empty toward a zone | Allows proactive fleet rebalancing | `TaxiStatus.REPOSITIONING` |
| Remaining route | `route_nodes`, the nodes still to visit | Movement and rendering use it | `Taxi.route_nodes` |
| Edge progress | Minutes already spent on the current road segment | Allows fractional movement within a minute | `Taxi.edge_progress_min` |
| Committed edge time | Travel time fixed when the taxi enters a road | Prevents a mid-edge traffic change from altering an in-progress traversal | `Taxi.edge_time_min` |
| Initial position | Where each taxi starts | Deterministic evenly spaced placement | `_create_taxis` |
| Auto-assignment | Simulator assigns requests without the RL agent | Disabled in the RL environment so the agent controls dispatch | `auto_assign=False` in `TaxiFleetEnv.reset` |
| Fleet summary | Aggregated end-of-episode statistics | Supplies every reported metric | `FleetSimulator.summary` |
| Pending request | Not completed and not cancelled | Captures still-waiting, assigned or pickup-reached requests | `FleetSummary.pending_requests` |
| Fleet utilisation | Occupied km divided by total km | Measures how much driving actually carried passengers | `FleetSummary.fleet_utilisation` |
| Operating cost | Total km multiplied by the operating-cost weight (0.5) | Continuous cost proxy for fuel and maintenance | `_summary_metrics` |
| Saturated demand | Demand exceeds fleet capacity | Explains the high cancellation counts in the evaluation | Scenario with 0.5 requests/min |

### 2.4 Traffic terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Traffic condition | Low, medium or high road state | Makes travel times dynamic | `TrafficCondition` |
| Traffic multiplier | Factor applied to base travel time | Low 1.0, medium 1.5, high 2.0 | `TRAFFIC_MULTIPLIERS` |
| Condition probability | Probability of sampling each condition | Low 0.6, medium 0.3, high 0.1 | `ROAD_CONDITION_PROBABILITIES` |
| Update interval | How often roads are resampled | Every 15 simulated minutes | `TRAFFIC_UPDATE_INTERVAL_MIN = 15.0` |
| Resampling | Drawing a new condition for every road | Keeps traffic changing during an episode | `_resample_all_roads` |
| Traffic snapshot | Condition counts recorded at an update | Preserves traffic history | `TrafficSnapshot` |
| `current_travel_time_min` | Traffic-adjusted edge time written onto the graph | Used as the routing cost when traffic is enabled | `_apply_conditions` |
| Traffic enabled / disabled | Whether the traffic manager is active | Supports controlled comparison and displays `n/a`/off states | `enable_traffic` |

### 2.5 RL-environment terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Observation vector | The 35 numbers returned by the environment | Input to the DQN; source for Q-Learning discretisation | `_compute_state` |
| Feature | One component of the observation | Summarises one aspect of fleet state | State layout in Section 3.8 |
| Normalisation | Scaling values into a bounded range | Keeps DQN inputs stable and comparable | Counts divided by `STATE_COUNT_CAP` |
| Count cap | Maximum count represented per zone | Prevents large raw counts and bounds the state | `STATE_COUNT_CAP = 3` |
| Busy ratio | Share of taxis that are not idle | Summarises fleet availability | `busy / num_taxis` |
| Urgency | Longest waiting time divided by maximum wait | Signals that requests are close to cancellation | `min(urgency, 1.0)` |
| Episode progress | Simulation time divided by episode duration | Tells the agent how much time remains | `min(progress, 1.0)` |
| Discretisation | Converting the continuous observation to a small tuple | Makes a tabular Q-table feasible | `discretise_state` |
| Bucket | A coarse range of a continuous value | Reduces the state space | Busy and urgency buckets 0–3 |
| Hot zone | Zone with the most waiting requests | Compact demand-location signal | `hot_zone` |
| State-action space | Set of possible discrete states and actions | Defines the Q-table keys | 5-tuple state × 18 actions |
| Action space | The 18 available fleet actions | Defines what the agent can do | `NUM_ACTIONS = 18` |
| Dispatch | Assign the best feasible taxi to a waiting request | Primary service action | `DISPATCH_ACTION = 0` |
| Reposition | Move an idle taxi toward a zone centroid | Proactive rebalancing | Actions 1–16 |
| Wait | Advance time without dispatching or repositioning | Lets a request arrive or a taxi finish | `WAIT_ACTION = 17` |
| Action mask | Boolean feasibility flag per action | Prevents invalid choices and informs bootstrapping | `action_mask` |
| Feasible action | An action allowed by the current mask | Only feasible actions are selected or used in max operations | `feasible_actions` |
| Invalid action no-op | A masked action executed safely as a wait | Keeps `step` robust if called directly | `_execute_action` returns `False` |
| Reward component | One separately tracked part of the reward | Makes the reward auditable | `info["reward_components"]` |
| Reward weight | Scale applied to a reward component | Balances service against delay and cost | `REWARD_WEIGHTS` |
| Incremental waiting penalty | Charge only newly elapsed waiting minutes each interval | Prevents ignoring requests from being free and avoids double counting | `_waiting_minutes_counted` |
| Empty-distance penalty | Penalty per km without a passenger | Discourages wasteful driving | `empty_km` |
| Operating-cost penalty | Penalty per km driven, occupied or empty | Models fuel/maintenance | `total_km` |
| Cancellation penalty | One-time penalty for a cancelled request | Makes lost demand costly | `cancellations` |
| Reward hacking | Exploiting a reward loophole without solving the task | The old reward let an agent idle to avoid penalties; Phase 6A fixed it | Reward-refinement mechanism |
| `info` dictionary | Extra step information | Exposes invalid-action flags, reward components and episode totals | `TaxiFleetEnv.step` |

### 2.6 Q-Learning terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Q-Learning | Off-policy tabular temporal-difference control | Interpretable baseline RL algorithm | `QLearningAgent` |
| Q-table | Dictionary mapping discrete states to 18 action values | Stores what the agent has learned | `QLearningAgent.q_table` |
| Q-value | Estimated return from taking an action in a state | Used to choose actions and form targets | Row of 18 floats |
| Temporal-difference (TD) target | Immediate reward plus discounted next-state value | The value the current Q-value is moved toward | `learn` |
| Bellman equation | Recursive relationship between state values | Foundation of the Q update | `target = r + gamma * max Q(s', a')` |
| Learning rate (alpha) | Fraction of the TD error applied per update | Controls how quickly Q-values change | `Q_LEARNING_RATE = 0.1` |
| Discount factor (gamma) | Weight of future rewards | Balances immediate versus long-term service | `Q_DISCOUNT_FACTOR = 0.95` |
| Epsilon-greedy | Explore randomly with probability epsilon, otherwise exploit | Balances learning and performance | `select_action` |
| Epsilon decay | Multiplicative reduction of epsilon after each episode | Shifts from exploration to exploitation | `0.995` per episode |
| Epsilon floor | Minimum exploration rate | Keeps some exploration late in training | `0.05` |
| Greedy policy | Always choose the best feasible action | Used for inference and evaluation | `training=False` |
| Terminal update | Use only the immediate reward when the episode ends | There is no valid next state after termination | `target = reward` |
| Masked bootstrap | Exclude infeasible next actions from the max | Prevents learning values for impossible actions | `feasible_actions(next_mask)` |
| JSON checkpoint | Human-readable saved Q-table | Easy to inspect, validate and preserve | `save`, `load` |
| State-length validation | Ensure all saved states have the same tuple length | Prevents loading an incompatible table | `state_length` checks |

### 2.7 DQN terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Deep Q-Network (DQN) | Q-Learning with a neural network as the Q-function | Handles the continuous 35-feature observation without hand-made buckets | `DQNAgent` |
| Function approximation | Using a parameterised model instead of a table | Generalises across similar observations | `QNetwork` |
| Q-network | Neural network mapping observation to 18 Q-values | Produces action values for selection and training | `QNetwork.forward` |
| MLP | Multi-layer perceptron | Simple feed-forward architecture suitable for a 35-float input | `nn.Sequential` |
| Hidden layer | Intermediate fully connected layer | Learns nonlinear combinations of state features | Two layers of 64 units |
| ReLU | Rectified linear activation | Standard nonlinearity; cheap and stable | `nn.ReLU` |
| Online network | The network being trained | Produces current Q-values | `online_network` |
| Target network | A delayed copy of the online network | Stabilises the bootstrapped target | `target_network` |
| Hard target update | Copying online weights into the target network | Simple, deterministic synchronisation | Every 500 gradient steps |
| Replay buffer | Fixed-capacity store of past transitions | Breaks correlation between consecutive samples | `ReplayBuffer`, capacity 20,000 |
| Mini-batch | Small random sample used for one gradient step | Efficient and less noisy than one-sample updates | `DQN_BATCH_SIZE = 64` |
| Adam | Adaptive gradient optimiser | Robust default for small networks | `torch.optim.Adam`, lr 1e-3 |
| Huber loss / Smooth L1 | Loss that is quadratic for small errors and linear for large ones | Limits the effect of large TD errors | `nn.functional.smooth_l1_loss` |
| DQN target | Reward plus discounted target-network value of the best feasible next action | Stabilised Bellman target | `_compute_targets` |
| CPU device | Execution on the processor | No GPU is required or used | `DQN_DEVICE = "cpu"` |
| PyTorch checkpoint | Serialised network weights and metadata | Preserves trained models | `torch.save`, `torch.load` |
| `weights_only=True` | Safer PyTorch loading mode | Reduces checkpoint-loading risk | `DQNAgent.load` |

### 2.8 Training and inference terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Trainer | Loop that runs episodes and updates the agent | Separates training logic from the agent and UI | `train_q_learning`, `train_dqn` |
| Episode metrics | Per-episode reward, steps, trips, cancellations, waits, utilisation, epsilon | Provides the evidence used in charts and reports | `EpisodeMetrics`, `DQNEpisodeMetrics` |
| Moving average | Average of the last N episode rewards | Smooths noisy learning curves | `moving_average` |
| Mean loss | Average Huber loss in a DQN episode | Monitors optimisation, not policy quality | `mean_loss` |
| Train steps | Number of gradient updates performed | Records DQN optimisation activity | `agent.train_steps` |
| Inference episode | One greedy episode with no learning | Measures a saved policy on a fresh scenario | `run_inference_episode`, `run_dqn_inference_episode` |
| Model unchanged | Verification that parameters were identical before and after inference | Guarantees evaluation did not train the checkpoint | `model_unchanged` |
| Signature | Snapshot of Q-table or network parameters | Used for the unchanged comparison | `_q_table_signature`, `_dqn_signature` |
| Parameter immutability | No weight or Q-value updates during inference | Keeps reported results honest | Greedy calls and signature checks |

### 2.9 Evaluation terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Scenario | Seed plus arrival rate, traffic flag, duration, decision interval and maximum wait | Ensures every policy faces the same conditions | `Scenario` |
| Identical seeds | Every policy uses the same seed for a given episode | Makes the comparison fair | `evaluate`, `app.render_evaluation` |
| Configuration | A policy plus a specific checkpoint variant | Separates Q original/refined and DQN original/refined | `EvaluationConfig` |
| Aggregate | Mean metric per configuration | Summarises the experiment | `aggregate`, `aggregate_results` |
| Per-episode result | One row for one configuration and seed | Shows variability and supports auditing | `EpisodeResult`, `per_episode_rows` |
| Mean | Arithmetic average | Central value of a metric across seeds | `_mean`, `aggregate_results` |
| Standard deviation | Spread around the mean | Shows run-to-run variability | `_pstdev` |
| CSV | Comma-separated values export | Portable results for reports and spreadsheets | `results_csv`, `aggregate_csv`, `write_csv` |
| Report | Markdown summary of the experiment | Human-readable record of setup, tables and limitations | `build_report` |
| SHA-256 | Cryptographic file hash | Detects any checkpoint change | `sha256_file` |
| No significance test | No statistical claim beyond the measured seeds | Prevents overstating small-sample differences | Evaluation limitations |
| Reward vs service quality | Reward is not the same as trips or cancellations | Prevents ranking a policy highly just because it idles | Results interpretation |

### 2.10 Streamlit and presentation terms

| Keyword | Meaning | Why used in this project | Implemented in |
|---|---|---|---|
| Streamlit | Python web-app framework | Provides an interactive demonstration without a separate frontend | `app.py` |
| Section | One top-level application page | Organises the five required workflows | `SECTIONS` |
| Session state | Per-user persistent state across reruns | Keeps simulation, training and evaluation results alive | `st.session_state` |
| Cache | Reuse of expensive results | Avoids rerunning the overview simulation unnecessarily | `@st.cache_data` |
| Widget | Interactive control | Seed, sliders, checkboxes, buttons and selectors | `st.number_input`, `st.slider`, etc. |
| Columns | Side-by-side layout containers | Groups controls and headline values | `st.columns` |
| Progress and status | Run progress and live placeholders | Shows long-running steps and updates the canvas in place | `st.progress`, `st.empty`, `st.spinner` |
| Dataframe | Interactive table | Displays metrics, taxis, requests and per-episode results | `st.dataframe` |
| Chart | Line, bar or tabbed visualisation | Shows rewards, trips, losses and comparisons | `st.line_chart`, `st.bar_chart`, `st.tabs` |
| Tabs | Grouped views | Separates evaluation chart families | `st.tabs` |
| Expander | Collapsible section | Hides detailed tables and metadata by default | `st.expander` |
| Download button | Browser download control | Exports aggregate and per-episode CSV files | `st.download_button` |
| SVG | Scalable Vector Graphics | Draws the live city, roads, taxis and requests | `render_city_svg` |
| Interpolation | Fractional position along a road | Shows taxis between intersections | `_taxi_xy` |
| AppTest | Streamlit's headless testing API | Verifies the five sections without a browser | `streamlit.testing.v1.AppTest` |
| Headless server | Streamlit without launching a browser | Supports automated health checks | `--server.headless true` |

### 2.11 Internal data-field names

These are the names that appear in result objects, tables, CSV files and model
metadata. They are listed because the readable per-episode table deliberately
replaces some raw field names with presentation headings.

| Field / name | Meaning | Where it appears |
|---|---|---|
| `policy` | Policy name (`Random`, `Nearest Taxi`, `Q-Learning`, `DQN`) | `EpisodeResult`, app aggregate table, CSV |
| `configuration` | Specific evaluated policy/checkpoint combination | Phase 8 aggregate and per-episode CSV |
| `seed` | Scenario seed used for the episode | Result objects, tables, CSV |
| `steps` / `Decisions` | Number of environment decisions in the episode | Result objects, per-episode table |
| `total_reward` | Sum of interval rewards | Result objects, tables, CSV |
| `total_requests` | Requests generated in the episode | Result objects, tables, CSV |
| `completed_trips` | Requests completed | Result objects, tables, CSV |
| `cancelled_requests` | Requests cancelled | Result objects, tables, CSV |
| `pending_requests` | Requests neither completed nor cancelled | Result objects, tables, CSV |
| `average_waiting_time_min` | Mean request-to-pickup time over completed trips | Result objects, tables, CSV |
| `average_journey_time_min` | Mean pickup-to-destination time over completed trips | Result objects, tables, CSV |
| `fleet_total_distance_km` | All distance driven | Result objects, tables, CSV |
| `fleet_empty_distance_km` | Distance driven without a passenger | Result objects, tables, CSV |
| `fleet_occupied_distance_km` | Distance driven with a passenger | Result objects, per-episode table |
| `fleet_utilisation` | Occupied km divided by total km | Result objects, tables, CSV |
| `operating_cost` | Total km × 0.5 | Result objects, tables, CSV |
| `action_counts` | Count of each of the 18 actions | `EpisodeResult`, inference action chart |
| `decisions` | Human-readable decision log | `EpisodeResult`, inference decision log |
| `taxi_status_counts` | Raw dictionary of taxi counts by status | `EpisodeResult`; flattened for the readable table |
| `idle_taxis` | Number of idle taxis | Readable per-episode table |
| `to_pickup_taxis` | Number of taxis driving to pickup | Readable per-episode table |
| `occupied_taxis` | Number of taxis carrying a passenger | Readable per-episode table |
| `repositioning_taxis` | Number of taxis repositioning | Readable per-episode table |
| `traffic_counts` | Raw dictionary of traffic enabled flag and road counts | `EpisodeResult`; flattened for the readable table |
| `traffic_enabled` | `Enabled` or `Disabled` | Readable per-episode table |
| `low_roads` | Number of low-condition roads | Readable per-episode table |
| `medium_roads` | Number of medium-condition roads | Readable per-episode table |
| `high_roads` | Number of high-condition roads | Readable per-episode table |
| `checkpoint` | Checkpoint file name, or `n/a` for baselines | Result objects, per-episode table |
| `variant` | `Original` or `Refined`, or `n/a` for baselines | Result objects, per-episode table |
| `epsilon` | Loaded model epsilon; not used by greedy inference | Result objects, per-episode table |
| `model_unchanged` | Whether parameters were identical before and after inference | Result objects, per-episode table |
| `train_steps` | DQN gradient updates | DQN metrics, checkpoint metadata |
| `mean_loss` | Mean Huber loss in a DQN episode | DQN metrics, training table |
| `q_table` | Saved state-to-Q-values mapping | Q-Learning JSON checkpoint |
| `state_length` | Number of integers in a Q-Learning state tuple | Q-Learning JSON checkpoint |
| `format_version` | Saved-model format version | Both checkpoint types |
| `online_state_dict` | DQN online-network weights | PyTorch checkpoint |
| `target_state_dict` | DQN target-network weights | PyTorch checkpoint |
| `hyperparameters` | Saved learning settings | Both checkpoint types |
| `metadata` | Training metrics and episode count | Both checkpoint types |
| `aggregate.csv` | Mean results per configuration | Phase 8 output directory |
| `per_episode.csv` | One row per configuration and seed | Phase 8 output directory |
| `metadata.json` | Seeds, scenario, configurations and hashes | Phase 8 output directory |
| `REPORT.md` | Human-readable Phase 8 report | Phase 8 output directory |

---

## 3. How each mechanism works

### 3.1 City construction

**Why.** The project needs a connected, understandable road network that supports
routing, zones and visualisation.

**How it works.**

- A node id is `row * GRID_SIZE + col`. With a 10 × 10 grid there are 100 nodes.
- Roads are added only to the east and south neighbours, which avoids duplicate
  undirected edges. This gives 180 roads.
- Every road has `distance_km = 1.0` and
  `base_travel_time_min = 1.0 / 30.0 * 60.0 = 2.0` minutes.
- A zone id is computed as:

```text
zone_size = grid_size / zones_per_side = 10 / 4 = 2.5
zone_col  = min(int(col / 2.5), 3)
zone_row  = min(int(row / 2.5), 3)
zone_id   = zone_row * 4 + zone_col
```

The resulting bands are 3, 2, 3 and 2 intersections wide on each axis. This is
documented because 10 does not divide evenly by 4.

- The zone centroid is the intersection nearest the middle of the zone band:

```text
center_row = min(int(zone_row * 2.5 + 1.25), 9)
center_col = min(int(zone_col * 2.5 + 1.25), 9)
centroid   = center_row * 10 + center_col
```

**Implemented by:** `routing/city_map.py`: `CityMap._build_graph`,
`CityMap._zone_id`, `CityMap.zone_centroid`, `Intersection`, `Road`.

### 3.2 Routing with Dijkstra and A*

**Why.** Every dispatch, pickup, trip and repositioning decision needs a route.
Two algorithms are provided: Dijkstra for a general shortest path and A* for a
heuristic-guided search that still returns an optimal route on this grid.

**How it works.**

Both algorithms share `_shortest_path_nodes`:

1. Validate the start node, goal node and cost attribute.
2. Return `[start]` if start equals goal.
3. Compute `min_segment_cost` across all edges for the chosen cost attribute.
4. Use a priority queue (`heapq`) with `(priority, node, cost_so_far)`.
5. For each neighbour, compute `new_cost = cost_so_far + edge[cost_attribute]`.
6. Keep the best known cost and predecessor for each node.
7. For A*, the priority includes:

```text
heuristic(node) = Manhattan_blocks(node, goal) * min_segment_cost
priority        = new_cost + heuristic(neighbour)
```

For Dijkstra, the priority is just `new_cost`, which is equivalent to a zero
heuristic.

8. Reconstruct the path backwards through predecessors.
9. `RouteResult` reports the path, total distance and total travel time.

**Cost attributes.**

- `distance_km`: minimise kilometres.
- `base_travel_time_min`: minimise base minutes (no traffic).
- `current_travel_time_min`: minimise traffic-adjusted minutes.

When traffic is enabled, the simulator's `routing_cost_attribute` is
`current_travel_time_min`; otherwise it is `base_travel_time_min`.

**Why the heuristic is admissible.** On a grid, any route from a node to the
goal must cross at least the Manhattan number of blocks. Each block costs at
least `min_segment_cost`, so the product never overestimates the true remaining
cost. Therefore A* returns the same optimal cost as Dijkstra.

**Implemented by:** `routing/algorithms.py`: `dijkstra_route`, `a_star_route`,
`find_route`, `_shortest_path_nodes`, `_route_result_from_path`,
`RouteResult`.

### 3.3 Dynamic traffic

**Why.** Real travel times vary. The project needs a changing environment so
that routing and dispatch can respond to congestion.

**How it works.**

- Each road stores a condition: `low`, `medium` or `high`.
- Conditions are sampled independently from:

```text
P(low) = 0.6, P(medium) = 0.3, P(high) = 0.1
```

- Travel time is:

```text
current_travel_time = base_travel_time × multiplier
low:    2.0 min × 1.0 = 2.0 min per block
medium: 2.0 min × 1.5 = 3.0 min per block
high:   2.0 min × 2.0 = 4.0 min per block
```

- Initial conditions are sampled when `TrafficManager` is constructed.
- `maybe_update(current_time)` resamples all roads when the next update time is
  reached. The interval is 15 simulated minutes.
- After resampling, the manager records a `TrafficSnapshot` with low/medium/high
  road counts.
- `_apply_conditions` writes `current_travel_time_min` to each graph edge, so
  Dijkstra and A* can route around congestion.
- When a taxi enters a road, it commits that road's current travel time in
  `Taxi.edge_time_min`. A later traffic update does not change the taxi's
  in-progress traversal.

**Implemented by:** `simulation/traffic.py`: `TrafficCondition`,
`TrafficManager._sample_condition`, `_resample_all_roads`, `_apply_conditions`,
`maybe_update`, `condition_counts`; edge attribute
`CURRENT_TRAVEL_TIME_ATTRIBUTE = "current_travel_time_min"`.

### 3.4 Passenger demand generation

**Why.** The fleet needs stochastic demand to learn and to be evaluated under
uncertainty.

**How it works.**

- In each one-minute step, the simulator samples a Poisson count with mean:

```text
mean = arrival_rate_per_min × time_step_min
     = 0.5 × 1.0 = 0.5 requests per minute
```

- `_sample_poisson` uses Knuth's algorithm with a uniform random generator; no
  NumPy is needed.
- For each generated request, two distinct intersections are sampled without
  replacement: one pickup and one destination.
- Each request receives an id and the current simulation time as
  `request_time`.
- With 0.5 requests/min over 240 minutes, the expected demand is about 120
  requests per episode. The measured evaluation episodes average about 117.6
  requests.

**Why this model.** A Poisson process is a standard, simple model for
independent arrivals. Seeding it makes demand reproducible.

**Implemented by:** `simulation/fleet_simulator.py`:
`FleetSimulator._generate_requests`, `_sample_poisson`;
`simulation/entities.py`: `PassengerRequest`.

### 3.5 Taxi lifecycle and movement

**Why.** Taxis must move realistically, serve passengers, reposition and record
the distance and time metrics used by the project.

**How it works.**

A taxi has one of four statuses:

```text
Idle -> To Pickup -> Occupied -> Idle
Idle -> Repositioning -> Idle
```

- `Idle`: available for dispatch or repositioning.
- `To Pickup`: driving empty to the assigned passenger.
- `Occupied`: carrying the passenger to the destination.
- `Repositioning`: driving empty toward a zone centroid; not available until it
  arrives.

Movement is fractional:

1. If the taxi is entering a new road, it commits that road's current travel
   time to `edge_time_min`.
2. The remaining time on the road is
   `needed = edge_time_min - edge_progress_min`.
3. The taxi travels `min(remaining_step_time, needed)` minutes.
4. Distance is recorded proportionally:
   `distance = edge_distance_km × traversed / edge_time_min`.
5. Distance is added to `total_distance_km` and to either
   `occupied_distance_km` or `empty_distance_km`.
6. If the road is completed, the taxi moves to the next node and removes it
   from `route_nodes`.
7. If the route becomes empty:
   - `TO_PICKUP` triggers pickup: the passenger boards, and the taxi routes to
     the destination;
   - `OCCUPIED` triggers trip completion: the request becomes `COMPLETED` and
     the taxi becomes idle;
   - `REPOSITIONING` makes the taxi idle at the target.
8. Pickup and completion events use their exact event time inside the minute, so
   waiting and journey times are not rounded to whole minutes.

Initial positions are deterministic:

```text
stride = 100 // 10 = 10
positions = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
```

**Why committed edge time.** If traffic changed halfway through a road, the
taxi's progress would become inconsistent. Committing the edge time keeps
movement logical and reproducible.

**Implemented by:** `simulation/entities.py`: `Taxi`, `TaxiStatus`;
`simulation/fleet_simulator.py`: `_create_taxis`, `_move_taxi`,
`_handle_pickup_reached`, `_handle_trip_completed`.

### 3.6 Assignment and the two baselines

#### Simulator assignment (auto mode)

When `auto_assign=True`, the simulator processes waiting requests in arrival
order (FIFO). For each request it chooses the idle taxi with the lowest
estimated travel time to the pickup and assigns it. This mode is used when the
simulator is run directly, but the RL environment disables it.

#### RL dispatch helper

The dispatch action uses a documented deterministic rule:

1. Consider only `WAITING` requests.
2. Sort them by longest waiting time first; break ties by lowest request id.
3. For each candidate request, find the idle taxi with the lowest estimated
   travel time to the pickup; break ties by lowest taxi id.
4. Assign the first feasible pair.

This is one dispatch per decision, not a batch assignment.

#### Random baseline

Random samples uniformly from the feasible actions returned by
`env.action_mask()`. It can dispatch, reposition or wait, but never chooses an
infeasible action.

#### Nearest Taxi baseline

Nearest Taxi chooses `DISPATCH_ACTION` whenever dispatch is feasible; otherwise
it chooses `WAIT_ACTION`. It never repositions. The dispatch itself uses the
same deterministic "longest-waiting request, nearest idle taxi" helper.

**Why these baselines.** They are simple, reproducible and easy to explain.
Nearest Taxi is a strong heuristic in this saturated scenario, so it is a
meaningful reference rather than a deliberately weak one.

**Implemented by:** `simulation/fleet_simulator.py`: `_assign_requests`,
`_assign_taxi_to_request`, `assign_taxi_to_request`;
`environment/taxi_env.py`: `_best_dispatch_pair`;
`application/simulation_runner.py`: `baseline_action`.

### 3.7 Episodes, decisions and termination

**Why.** Every policy must be measured over the same horizon and decision
cadence.

**How it works.**

- `TaxiFleetEnv.reset()` creates a fresh `FleetSimulator`.
- The environment seed is `base_seed + episode_index` when no explicit seed is
  passed. This gives each training episode a different but reproducible
  scenario.
- `auto_assign=False` so the agent controls dispatch.
- The environment resets reward counters and computes the initial state.
- `TaxiFleetEnv.step(action)`:
  1. records the interval start and fleet distances;
  2. executes the action (or a safe no-op if infeasible);
  3. advances the simulator by one minute;
  4. computes the reward from actual events and distance deltas;
  5. computes the next state;
  6. marks termination when `current_time >= 240 - 1e-9`;
  7. returns `(state, reward, terminated, info)`.
- An episode therefore has 240 decisions. 60 training episodes contain 14,400
  decisions.
- Calling `step` after termination raises `RuntimeError`.

**Why 240 minutes.** It is long enough to produce meaningful demand and service
behaviour while remaining fast enough for interactive training and 60-episode
evaluation.

**Implemented by:** `environment/taxi_env.py`: `reset`, `step`,
`state_size`, `_reset_episode_state`.

### 3.8 The 35-feature state

**Why.** The agent needs a compact, bounded summary of fleet supply, demand,
busyness, urgency and time. A 35-float vector is small enough for a tabular
discretisation and rich enough for a DQN.

**How it works.** The observation has this exact layout:

| Index range | Feature | Value |
|---|---|---|
| 0–15 | Idle taxis per zone | `min(count, 3) / 3` |
| 16–31 | Waiting requests per pickup zone | `min(count, 3) / 3` |
| 32 | Busy ratio | `busy_taxis / num_taxis` |
| 33 | Urgency | `min(longest_wait / max_wait, 1.0)` |
| 34 | Episode progress | `min(current_time / episode_duration, 1.0)` |

Definitions:

- A taxi contributes to `idle_counts` only when its status is `IDLE`.
- Any non-idle taxi contributes to `busy`.
- A request contributes to `waiting_counts` only when its status is `WAITING`.
  Assigned requests are not counted as waiting demand.
- `urgency` uses the longest-waiting request; it is 0 when no request waits.
- All features are in `[0, 1]`.

`state_size = 2 × NUM_ZONES + 3 = 35`.

**What is lost.** Zone-level aggregation hides exact intersections and caps
counts above 3. This is an intentional trade-off for a compact state.

**Implemented by:** `environment/taxi_env.py`: `_compute_state`,
`state_size`, `state`; constants `STATE_COUNT_CAP = 3`.

### 3.9 Q-Learning state discretisation

**Why.** A tabular Q-table cannot use 35 continuous floats directly. The
discretisation reduces the observation to a small, repeatable tuple.

**How it works.** `discretise_state()` returns:

```text
(
  idle_total,      # 0..6
  waiting_total,   # 0..6
  hot_zone,        # 0..15, or 16 when no demand
  busy_bucket,     # 0..3
  urgency_bucket   # 0..3
)
```

Exact rules:

```text
idle_total    = min(round(sum(idle_features) * 3), 6)
waiting_total = min(round(sum(waiting_features) * 3), 6)
hot_zone      = argmax(waiting_features) if any > 0 else 16
busy_bucket   = min(int(busy_ratio * 4), 3)
urgency_bucket= min(int(urgency * 4), 3)
```

The theoretical tuple space is `7 × 7 × 17 × 4 × 4 = 13,328` states, but only
visited states are created. The original Q-Learning checkpoint contains 987
visited states; the refined checkpoint contains 964.

**Why it works.** The tuple captures fleet availability, demand volume,
demand location, busyness and urgency while staying small enough for fast
tabular updates.

**Implemented by:** `environment/taxi_env.py`: `discretise_state`;
`agents/q_learning_agent.py`: `QLearningAgent`.

### 3.10 Actions and action masking

**Why.** The fleet controller needs a small, meaningful action set. Masking
prevents the agent from choosing actions that cannot work.

**Action space (18 actions).**

| Action id | Meaning |
|---|---|
| `0` | Dispatch the best feasible taxi-request pair |
| `1`–`16` | Reposition an eligible idle taxi toward zone `action - 1` |
| `17` | Wait |

**Dispatch.** Uses the deterministic helper described in Section 3.6.

**Reposition.** Selects the idle taxi with the lowest estimated travel time to
the target zone's centroid. The taxi becomes `REPOSITIONING` and drives there
empty. If the taxi is already at the centroid, the action is a safe no-op. If
no taxi is idle, the action is infeasible.

**Wait.** Advances the simulation by one decision interval without dispatching
or repositioning.

**Masking rules.**

```text
Action 0 feasible  <=> at least one idle taxi AND at least one waiting request
Actions 1..16      <=> at least one idle taxi
Action 17          <=> always feasible
```

Because the city is connected, a route exists whenever an idle taxi and a
waiting request exist.

**What happens if a masked action is executed directly?** `_execute_action`
returns `False`, the action becomes a no-op wait, the simulation still advances,
and `info["invalid_action"]` is `True`. The agents themselves only select
feasible actions, so this is a safety path for direct environment use.

**Why wait is always feasible.** It guarantees that the mask is never empty and
that the bootstrap maximum is always well-defined.

**Implemented by:** `environment/actions.py`: `DISPATCH_ACTION`,
`REPOSITION_ACTION_START`, `WAIT_ACTION`, `NUM_ACTIONS`, `action_to_zone`,
`describe_action`; `environment/taxi_env.py`: `action_mask`,
`_execute_action`, `_execute_reposition`, `_select_reposition_taxi`.

### 3.11 Reward design

**Why.** The reward defines what the agent is asked to optimise. It must value
completed trips, discourage passenger delay and wasteful driving, and penalise
cancellations.

**Formula (per decision interval).**

```text
reward = +10.0 × trips_completed_in_interval
         − 0.5  × newly_accumulated_waiting_minutes
         − 1.0  × empty_km_in_interval
         − 0.5  × total_km_in_interval
         − 5.0  × cancellations_in_interval
```

| Component | Weight | Trigger | Purpose |
|---|---:|---|---|
| Trip completion | +10.0 | A request reaches `COMPLETED` | Reward service |
| Waiting time | −0.5 per minute | New waiting minutes for any request not yet picked up | Discourage delay |
| Empty distance | −1.0 per km | Distance driven without a passenger | Discourage aimless driving |
| Operating cost | −0.5 per km | All distance driven | Model fuel/maintenance |
| Cancellation | −5.0 per event | A waiting request is cancelled | Penalise lost demand |

**Incremental waiting accounting.** This is the Phase 6A refinement. For every
request in every interval:

```text
elapsed = (pickup_time if picked up else interval_end) − request_time
charge  = max(0.0, elapsed − already_counted)
counted = max(already_counted, elapsed)
```

- A waiting or assigned request accumulates new minutes each interval.
- A picked-up request freezes at `pickup_time`; later intervals add zero.
- A cancelled request accumulates only until the cancellation is first observed,
  then is skipped via `_counted_cancellations`.
- Completed trips and cancellations each have their own counted sets, so the
  +10 trip reward and −5 cancellation penalty are applied once.
- Distances are deltas of the fleet's recorded counters, so they are also
  attributed to exactly one interval.

**Why this refinement was necessary.** Under the old reward, waiting time was
charged only at pickup, so ignored requests cost only the cancellation penalty.
The Phase 6 DQN learned to idle: 0 dispatches, 206 waits and 84 cancellations
with a reward of −421.50. That is reward hacking, not fleet management. The
incremental charge makes ignoring requests expensive.

**Why the cancellation weight stayed at 5.0.** With incremental waiting, a
cancelled request already costs up to `20 × 0.5 = 10` in waiting plus `5` for
the cancellation, about 15, which already exceeds the +10 trip reward.

**Reward components.** `info["reward_components"]` reports trips, waiting
minutes, empty km, total km and cancellations separately. `info["episode_reward"]`
and `info["episode_components"]` accumulate them over the episode.

**What the reward does not mean.** A less negative reward does not imply better
service. A policy that idles avoids distance and waiting penalties, so reward
must always be read together with trips, cancellations and utilisation.

**Implemented by:** `environment/taxi_env.py`: `_compute_reward`,
`_waiting_minutes_counted`, `_counted_completions`, `_counted_cancellations`,
`_episode_components`; `config.REWARD_WEIGHTS`.

### 3.12 Q-Learning update

**Why.** Tabular Q-Learning is the interpretable RL baseline: every state-action
value can be inspected, and the algorithm is dependency-free.

**How it works.**

The Q-table is a dictionary:

```text
state tuple -> list of 18 Q-values
```

Rows are created lazily. During inference, an unseen state uses a temporary
all-zero row and does not modify the table.

**Update rule.**

```text
Q(s, a) <- Q(s, a) + alpha × (target − Q(s, a))

target = r                                  if terminated
target = r + gamma × max_{a' feasible} Q(s', a')   otherwise
```

Hyperparameters:

```text
alpha = 0.1
gamma = 0.95
epsilon start = 1.0
epsilon decay = 0.995 per episode
epsilon minimum = 0.05
```

After 60 episodes:

```text
epsilon = max(0.05, 1.0 × 0.995^60) ≈ 0.7403
```

**Action selection.** With probability epsilon, choose uniformly from feasible
actions. Otherwise choose the feasible action with the highest Q-value. Ties
are broken randomly using the agent's seeded generator. During inference
(`training=False`) selection is purely greedy.

**Masked bootstrap.** The next-state maximum considers only feasible next
actions, so the agent never learns a value for an impossible action.

**Why the terminal case uses only the reward.** There is no valid next state
after termination, so bootstrapping would be incorrect.

**Persistence.** `save` writes a JSON payload with algorithm name, format
version, action count, state length, hyperparameters, training episodes, seed,
metadata and the Q-table. `load` validates the algorithm, format version, action
count, required hyperparameters, state length and row width. The saved
`hyperparameters.epsilon_start` stores the epsilon at save time (0.7403 for the
60-episode checkpoints).

**Implemented by:** `agents/q_learning_agent.py`: `QLearningAgent`,
`select_action`, `learn`, `decay_epsilon`, `save`, `load`,
`feasible_actions`; `training/q_learning_trainer.py`.

### 3.13 DQN update

**Why.** The DQN replaces the Q-table with a neural network, so it can use the
continuous 35-feature observation without hand-designed buckets.

**Network architecture.**

```text
35 inputs -> Linear(35, 64) -> ReLU
          -> Linear(64, 64) -> ReLU
          -> Linear(64, 18) -> 18 Q-values
```

Parameter count:

```text
(35×64 + 64) + (64×64 + 64) + (64×18 + 18)
= 2,304 + 4,160 + 1,170
= 7,634 parameters
```

**Main components.**

- `online_network`: trained by the optimiser.
- `target_network`: a frozen copy used to compute stable targets.
- `ReplayBuffer`: a `deque(maxlen=20,000)` of
  `(state, action, reward, next_state, terminated, next_mask)`.
- `Adam` optimiser with learning rate `1e-3`.
- Batch size `64`.
- Target network hard-synchronised every `500` gradient steps.
- Device `cpu`.

**Training step.**

1. Wait until the replay buffer has at least 64 transitions.
2. Sample a random mini-batch with the seeded Python RNG.
3. Compute online Q-values and select the Q-value of each taken action.
4. Compute the target:

```text
next_q = target_network(next_state)
next_q[infeasible] = -inf
max_next_q = max(next_q)
target = reward                                  if terminal
target = reward + gamma × max_next_q             otherwise
```

5. Compute the Huber loss:

```text
L = smooth_l1_loss(Q_online(s, a), target)
```

6. Backpropagate, clip nothing explicitly, and step Adam.
7. Increment `train_steps`; if divisible by 500, copy online weights into the
   target network.

**Action selection.** Masked epsilon-greedy during training; greedy during
inference. Exploration samples uniformly from feasible actions. Exploitation
masks infeasible Q-values to `-inf` and picks the highest; ties go to the lowest
action id so inference is deterministic.

**Why the target network.** Bootstrapping from the same network that is being
updated can be unstable. A delayed target network reduces oscillation.

**Why replay.** Consecutive simulation transitions are correlated. Random
mini-batches break that correlation and improve sample efficiency.

**Why Huber loss.** Large TD errors can dominate training; Huber limits their
influence while remaining smooth near zero.

**Checkpoint contents.** Algorithm, format version, state size, action count,
hidden sizes, hyperparameters, epsilon, train steps, seed, metadata, and both
online and target state dictionaries. The replay buffer and optimiser state are
not persisted; checkpoints are for inference and for starting new runs.

**Implemented by:** `agents/dqn_agent.py`: `QNetwork`, `ReplayBuffer`,
`DQNAgent.__init__`, `select_action`, `remember`, `train_step`,
`_compute_targets`, `update_target_network`, `save`, `load`;
`training/dqn_trainer.py`.

### 3.14 Exploration schedule

**Why.** Early training should explore; later training should exploit what has
been learned.

**How it works.**

- Both agents start at epsilon 1.0.
- After every episode, `epsilon = max(0.05, epsilon × 0.995)`.
- At 60 episodes, epsilon is about 0.7403, so the demonstration checkpoints are
  still exploring substantially. This is one reason they are not converged.
- During evaluation, `training=False` disables exploration entirely; epsilon is
  recorded as metadata but does not affect the greedy action.

**Implemented by:** `QLearningAgent.decay_epsilon`, `DQNAgent.decay_epsilon`,
`select_action(..., training=...)`.

### 3.15 Training loops

#### Q-Learning trainer

For each episode:

1. `env.reset()`.
2. Convert the state with `env.discretise_state()`.
3. Get the action mask.
4. Select an epsilon-greedy action.
5. `env.step(action)`.
6. Convert the next state (unless terminal).
7. `agent.learn(...)`.
8. Accumulate reward and step count.
9. After the episode, decay epsilon and record metrics:
   reward, steps, completed trips, cancellations, average waiting time,
   average journey time, epsilon and fleet utilisation.

`TrainingResult` provides `average_reward`, `moving_average` and
`summary_dict`. The default moving-average window is 20; the app charts use a
10-episode window.

#### DQN trainer

For each episode:

1. `env.reset()` returns the 35-float state.
2. Select a masked epsilon-greedy action.
3. `env.step(action)`.
4. Store the transition with `remember`.
5. Attempt one gradient update with `train_step` (no update until the buffer
   has 64 samples).
6. Accumulate reward, steps and losses.
7. After the episode, decay epsilon and record metrics including mean Huber
   loss and the number of gradient steps.

**Why these loops.** They keep the agent, environment and metric collection
separate, and they use the actual simulator summary rather than synthetic
values.

**Implemented by:** `training/q_learning_trainer.py`:
`train_q_learning`, `run_inference_episode`, `EpisodeMetrics`,
`TrainingResult`; `training/dqn_trainer.py`: `train_dqn`,
`run_dqn_inference_episode`, `DQNEpisodeMetrics`, `DQNTrainingResult`.

### 3.16 Inference and model immutability

**Why.** Evaluation must measure the saved policy, not a policy that continues
to learn.

**How it works.**

`run_episode(policy, scenario, checkpoint, variant)`:

1. Builds the environment from the scenario and resets it.
2. Loads the selected checkpoint.
3. Takes a signature of the model:
   - Q-Learning: sorted Q-table rows;
   - DQN: cloned online-network state dictionary.
4. Runs the episode with `select_action(..., training=False)`.
5. Takes the signature again and sets `model_unchanged`.
6. Returns actual metrics, decision descriptions, action counts, taxi-status
   counts, traffic counts, checkpoint name and epsilon.

No `learn`, `remember`, `train_step` or epsilon decay is called. Inference also
does not save any file.

**Q-Learning inference.** Unknown states use an all-zero row; ties are broken
randomly with the seeded RNG.

**DQN inference.** Q-values are computed under `torch.no_grad()`; ties go to
the lowest action id.

**Why verify.** If a parameter changed during inference, the reported result
would not describe the saved model. The check makes that failure visible.

**Implemented by:** `application/simulation_runner.py`: `run_episode`,
`_q_table_signature`, `_dqn_signature`, `_dqn_unchanged`;
`training/q_learning_trainer.py`: `run_inference_episode`;
`training/dqn_trainer.py`: `run_dqn_inference_episode`.

### 3.17 Checkpoints and integrity

**Why.** The trained models are evidence. They must be preserved exactly and
must load into the same environment.

**Q-Learning checkpoint.**

- Format: JSON.
- Contents: algorithm, format version, action count, state length,
  hyperparameters, training episodes, seed, metadata, Q-table.
- Original: 173,235 bytes, 987 states.
- Refined: 171,968 bytes, 964 states.

**DQN checkpoint.**

- Format: PyTorch serialised dictionary.
- Contents: architecture, hyperparameters, epsilon, train steps, seed,
  metadata, online and target state dictionaries.
- Original: 71,649 bytes.
- Refined: 72,407 bytes.
- Both have 7,634 parameters and 14,337 gradient steps.

**Checkpoint metadata actually stored in the files.**

| Checkpoint | Training episodes | Size / model | Final epsilon | Other stored results |
|---|---:|---|---:|---|
| Q-Learning original | 60 | 987 Q-table states | 0.7403 | 60 episode metric records |
| Q-Learning refined | 60 | 964 Q-table states | 0.7403 | 60 episode metric records |
| DQN original | 60 | 7,634 parameters | 0.7403 | 14,337 gradient steps; mean Huber loss 3.9238 |
| DQN refined | 60 | 7,634 parameters | 0.7403 | 14,337 gradient steps; mean Huber loss 4.4818 |

The DQN losses are stored training metadata. Loss values are not directly
comparable between the original and refined runs because the reward scale
changed in Phase 6A, and a lower or higher loss is not by itself evidence of a
better policy.

**Measured SHA-256 hashes.**

| Checkpoint | SHA-256 |
|---|---|
| `models/q_learning/q_learning_seed123_ep60.json` | `99549AFFCA8A16AF13119EA1B9D474D67E903FB4BC51A8789958695E1CE77B37` |
| `models/q_learning/q_learning_refined_seed123.json` | `5843FFED6DD6908B265F2B12C76EC5D180301D9B3406FFB848F12C14764FBA23` |
| `models/dqn/dqn_seed123_ep60.pt` | `1677B70DCCB83BBE869DCF48AD30CC471B2B1F0362214E6FC82434BB81B7AD6B` |
| `models/dqn/dqn_refined_seed123.pt` | `68FE816D88476CFFBF6B1CF1BC0FC04FC8EBDD7FEDF304EC4EE2475EFAF013CB` |

**Integrity procedure.** The Phase 8 evaluator hashes every checkpoint before
and after the run and raises `RuntimeError` if any hash changes. The Phase 9
integration check also hashes the files before and after loading and inference.
All four hashes remained unchanged.

**Original versus refined.** Original checkpoints were trained in Phases 5 and 6
before the reward refinement. Refined checkpoints were retrained in Phase 6A
with the incremental waiting penalty. Both variants are evaluated under the
current environment so the comparison is consistent.

**Implemented by:** `QLearningAgent.save/load`, `DQNAgent.save/load`,
`checkpoint_path`, `checkpoint_info`, `sha256_file`,
`checkpoint_hashes`.

### 3.18 Evaluation design

**Why.** A single episode is noisy. A fair comparison needs identical scenarios,
multiple seeds and a clear separation between policy and checkpoint.

**Phase 8 experiment.**

- Seeds: `501, 502, 503, 504, 505, 506, 507, 508, 509, 510` (10 unseen seeds;
  training used seed 123).
- Episodes: 240 simulated minutes, 1-minute decisions.
- Demand: 0.5 requests/min.
- Maximum wait: 20 minutes.
- Traffic: enabled.
- Configurations: Random, Nearest Taxi, Q-Learning original, Q-Learning refined,
  DQN original, DQN refined.
- Total episodes: 10 seeds × 6 configurations = 60.
- Policy: greedy inference for every model; no learning.

Every configuration sees the same seed and scenario parameters. The random
stream starts identically, but the simulation diverges after the first different
action, which is expected.

**Outputs.**

- `aggregate.csv`: mean metrics per configuration.
- `per_episode.csv`: every metric for all 60 episodes.
- `metadata.json`: seeds, scenario, configurations, checkpoint hashes and episode
  count.
- `REPORT.md`: setup, aggregate table, standard deviations, per-episode table,
  integrity, reproducibility, observations and limitations.

**Streamlit evaluation.** The app runs the same `Scenario` and `run_episode`
code for 1–5 seeds and four policies, with selectable Q-Learning and DQN
variants. The default is seeds 201, 202 and 203, producing 12 episodes.

**Why the same code path.** Using `run_episode` in both the app and the Phase 8
script means the interactive demonstration and the saved experiment cannot
silently diverge.

**Implemented by:** `evaluation/phase8_evaluation.py`: `evaluate`, `aggregate`,
`per_episode_rows`, `build_report`, `run`, `main`;
`application/simulation_runner.py`: `Scenario`, `run_episode`;
`app.render_evaluation`.

### 3.19 Metrics: definitions and interpretation

| Metric | Definition | Interpretation |
|---|---|---|
| Total requests | All requests generated in the episode | Demand volume |
| Completed trips | Requests that reached `COMPLETED` | Service delivered |
| Cancelled requests | Waiting requests cancelled at the maximum wait | Lost demand |
| Pending requests | Not completed and not cancelled | Still waiting, assigned or pickup reached |
| Average waiting time | Mean request-to-pickup time over completed trips | Service delay; excludes cancelled requests |
| Average journey time | Mean pickup-to-destination time over completed trips | Trip duration |
| Total distance | Sum of all taxi distance | Fleet activity |
| Empty distance | Distance driven without a passenger | Wasted travel |
| Occupied distance | Distance driven with a passenger | Productive travel |
| Fleet utilisation | `occupied_km / total_km`; 0 if total is 0 | Share of driving that served passengers |
| Operating cost | `total_km × 0.5` | Continuous cost proxy, not currency |
| Total reward | Sum of interval rewards | Objective value, not a service-quality ranking |

**Important caveats.**

- Waiting and journey averages cover completed trips only. A policy with very
  few trips can show a low or undefined average.
- Utilisation can be high on a tiny distance sample. Read it with total and
  empty distance.
- Cancelled requests have no waiting-time value because
  `PassengerRequest.waiting_time_min` returns `None` when the status is
  `CANCELLED`.
- Reward is shaped to discourage idling, but it still does not rank policies by
  trips or cancellations. The DQN’s least-negative reward comes from driving very
  little, not from serving passengers.

**Implemented by:** `simulation/fleet_simulator.py`: `FleetSummary`,
`summary`; `application/simulation_runner.py`: `_summary_metrics`,
`aggregate_results`.

### 3.20 Streamlit application

**Why.** The project needs a demonstrable interface that shows the actual
simulation, training, saved models and comparison results.

**Architecture.**

- `app.py` contains the five sections and all Streamlit UI code.
- `application/simulation_runner.py` contains UI-independent logic: scenarios,
  baselines, inference, live stepping, aggregation and CSV generation.
- `application/rendering.py` builds the SVG city view.
- This separation keeps the domain logic testable without Streamlit.

**The five sections.**

1. **Overview Dashboard**
   - Runs an actual Nearest Taxi simulation.
   - Default: seed 42, 0.5 requests/min, traffic on, 120 minutes.
   - Uses `@st.cache_data` so the same settings do not rerun unnecessarily.
   - Shows taxis, requests, trips, cancellations, waiting/pending, average wait,
     utilisation, empty distance, total distance, operating cost and reward.
   - Shows taxi status at scenario end and traffic condition counts.

2. **RL Training**
   - Trains Q-Learning or DQN with configurable episodes, seed, demand, duration,
     traffic and learning parameters.
   - Calls the real trainers.
   - Shows first/last 10-episode average reward, best episode, final epsilon,
     wall time, Q-table states or gradient steps/parameters.
   - Charts episode reward with a 10-episode moving average, trips and
     cancellations, and DQN Huber loss.
   - In-app training is ephemeral; it never saves or overwrites a checkpoint.

3. **Live Fleet Simulation**
   - Keeps an environment in `st.session_state`.
   - Supports the Random and Nearest Taxi baselines.
   - “Step 1 min”, “Run 10 min” and “Play 20 min” advance actual environment
     transitions.
   - The SVG shows roads coloured by traffic, taxi positions interpolated along
     the current edge, remaining routes, waiting/assigned requests and zone
     labels.
   - Tables show taxis, recent requests, traffic counts and recent decisions.

4. **Trained Model Inference**
   - Selects Q-Learning or DQN and original or refined checkpoint.
   - Shows checkpoint metadata read from the file.
   - Runs one greedy episode on a fresh scenario (default seed 301, 240 minutes).
   - Shows reward, trips, cancellations, wait, journey, utilisation, empty
     distance and decisions.
   - Shows the action distribution and decision log.
   - Reports whether model parameters were unchanged.
   - Shows known limitations instead of claiming improvement.

5. **Evaluation and Reports**
   - Accepts 1–5 comma-separated seeds.
   - Compares Random, Nearest Taxi, Q-Learning and DQN with selected variants.
   - Shows an aggregate table, four chart tabs, model-integrity status and two
     CSV download buttons.
   - The per-episode table flattens taxi status and traffic dictionaries into
     readable columns.

**Session state keys.** `live_env`, `live_rng`, `live_events`, `live_params`,
`training_run`, `inference_run`, `evaluation_run`.

**Implemented by:** `app.py`: `render_overview`, `render_training`,
`render_live_simulation`, `render_inference`, `render_evaluation`,
`_start_live`, `_render_live_canvas`, `_render_live_tables`.

### 3.21 Readable per-episode table

**Why.** Raw JSON strings such as
`{"idle":2,"to_pickup":0,"occupied":0,"repositioning":8}` and
`{"enabled":true,"low":99,"medium":61,"high":20}` are hard to read in a
demonstration.

**How it works.**

- `episode_as_dict(result)` supplies the stored values.
- The presentation layer removes `taxi_status_counts` and `traffic_counts` from
  the row and adds:
  - `idle_taxis`, `to_pickup_taxis`, `occupied_taxis`,
    `repositioning_taxis`;
  - `traffic_enabled` as `Enabled` or `Disabled`;
  - `low_roads`, `medium_roads`, `high_roads`.
- Missing values display as `n/a`.
- Baselines show `n/a` for checkpoint, variant, epsilon and model-unchanged.
- `model_unchanged` displays as `Yes`, `No` or `n/a`.
- Epsilon is rendered as text in this table to avoid a mixed string/float Arrow
  serialization error. The stored value and CSV remain unchanged.
- The table has 27 columns and uses `st.dataframe(..., width="stretch")`, which
  keeps it horizontally scrollable.
- All existing metrics remain: seed, decisions, reward, requests, trips,
  cancellations, pending, waits, journey, distances, utilisation, operating
  cost, checkpoint metadata, epsilon and integrity.
- The CSV generators are untouched. The per-episode CSV schema is still the
  existing metric schema and does not include the display-only status/traffic
  split.

**Implemented by:** `app.py`: `_display_or_na`, `render_evaluation`; the
flattening block inside the “Per-episode results” expander.

### 3.22 SVG live rendering

**Why.** A table of numbers does not show what the fleet is doing. The SVG gives
an immediate visual explanation for the demonstration.

**How it works.**

- The city grid, roads and intersection dots are drawn from the actual graph.
- Each road is coloured by its current traffic condition.
- Each taxi is drawn at an interpolated position:

```text
fraction = clamp(edge_progress_min / edge_time_min, 0, 1)
x = x0 + (x1 − x0) × fraction
y = y0 + (y1 − y0) × fraction
```

- Remaining routes are drawn as dashed polylines.
- Waiting requests are filled red circles; assigned requests are outlined cyan
  circles.
- Taxis are coloured by status and labelled with their id.
- Tooltips contain real taxi/request details.
- The HTML legend matches the SVG colours.

No positions or events are invented; everything comes from the live environment
state.

**Implemented by:** `application/rendering.py`: `render_city_svg`, `_taxi_xy`,
`_node_xy`, `legend_html`, `TAXI_COLORS`, `TRAFFIC_COLORS`,
`REQUEST_COLORS`.

### 3.23 Reproducibility and seeds

**Why.** Without controlled randomness, two policies could face different demand
or traffic, and the comparison would be meaningless.

**How it works.**

- The environment seed controls request generation and traffic sampling.
- Training episodes use `base_seed + episode_index`, so seed 123 with 60
  episodes covers scenario seeds 123–182.
- The Q-Learning agent has its own seeded RNG for exploration and tie-breaking.
- The DQN seeds both the Python RNG (exploration and replay sampling) and
  PyTorch’s global generator (weight initialisation).
- The Random baseline has its own `random.Random(scenario.seed)`.
- In evaluation, every policy uses the same scenario seed.
- CPU training is deterministic for identical seeds, environments and
  configuration. No GPU is used.

**Separate streams.** The simulator’s demand RNG and the traffic manager’s RNG
are separate `random.Random(seed)` objects. They start from the same seed but
produce independent streams, so traffic and demand do not consume each other’s
random numbers.

**Implemented by:** `TaxiFleetEnv.reset`, `FleetSimulator.__init__`,
`TrafficManager.__init__`, `QLearningAgent.__init__`, `DQNAgent.__init__`,
`Scenario`, `run_episode`.

### 3.24 Testing and verification

**Why.** The project needs evidence that all modules work together and that the
preserved models are intact.

**Automated suite.** `pytest` runs 238 tests:

| Module | Tests |
|---|---:|
| `test_city_map.py` | 18 |
| `test_routing.py` | 18 |
| `test_simulation.py` | 30 |
| `test_traffic.py` | 23 |
| `test_rl_env.py` | 32 |
| `test_q_learning.py` | 28 |
| `test_dqn.py` | 48 |
| `test_reward_refinement.py` | 10 |
| `test_application.py` | 24 |
| `test_phase8_evaluation.py` | 7 |
| **Total** | **238** |

**Coverage areas.**

- City construction, zones, connectivity, centroids.
- Dijkstra/A* optimality, unreachable routes, traffic-aware costs.
- Request generation, assignment, movement, pickup/completion, cancellation.
- Traffic sampling, multipliers, updates, counts.
- State shape and bounds, action masking, reward components, incremental waiting,
  double-counting prevention, terminal behaviour.
- Q-table updates, masking, epsilon, persistence, inference immutability.
- DQN network shape, replay, target updates, Huber loss, masking, checkpoint
  compatibility, inference immutability.
- Application scenarios, baselines, CSV generation, rendering, AppTest smoke
  coverage.
- Phase 8 evaluator rows, aggregates, hashes and report.

**Integration verification.** The Phase 9 checks confirmed:

- 16 project modules import successfully;
- all six configuration validators pass;
- 100 nodes, 180 roads, 16 zones and a connected graph;
- 10 taxis, 35-feature state, 18 actions;
- all four checkpoints load and run a 20-decision greedy episode with unchanged
  parameters;
- the five Streamlit sections execute through `AppTest`;
- the real server starts headlessly and `/_stcore/health` returns HTTP 200 with
  `ok`;
- all four checkpoint hashes are unchanged.

**Implemented by:** `tests/`, `evaluation/phase8_evaluation.py`, and the manual
integration scripts used in Phase 9.

---

## 4. Parameter reference

### 4.1 City and routing

| Parameter | Value | Meaning |
|---|---:|---|
| `GRID_SIZE` | 10 | 10 × 10 intersections |
| `NUM_ZONES` | 16 | 4 × 4 management zones |
| `BLOCK_DISTANCE_KM` | 1.0 | Length of one road |
| `DEFAULT_SPEED_KMH` | 30.0 | Base speed |
| Base travel time | 2.0 min | 1 km at 30 km/h |
| Nodes | 100 | Intersections |
| Edges | 180 | Roads |
| Zone band widths | 3, 2, 3, 2 | Because 10/4 is not integral |

### 4.2 Simulation

| Parameter | Value | Meaning |
|---|---:|---|
| `NUM_TAXIS` | 10 | Fleet size |
| `REQUEST_ARRIVAL_RATE_PER_MIN` | 0.5 | Poisson mean requests/min |
| `MAX_WAIT_TIME_MIN` | 20.0 | Cancellation threshold |
| `SIMULATION_TIME_STEP_MIN` | 1.0 | Simulation step |
| Initial taxi nodes | 0, 10, …, 90 | Even spacing |
| Expected requests per 240 min | ~120 | 0.5 × 240 |

### 4.3 Traffic

| Parameter | Value |
|---|---:|
| Low multiplier | 1.0 |
| Medium multiplier | 1.5 |
| High multiplier | 2.0 |
| P(low) | 0.6 |
| P(medium) | 0.3 |
| P(high) | 0.1 |
| Update interval | 15 min |
| Low road time per block | 2.0 min |
| Medium road time per block | 3.0 min |
| High road time per block | 4.0 min |

### 4.4 RL environment

| Parameter | Value |
|---|---:|
| `RL_EPISODE_DURATION_MIN` | 240.0 |
| `RL_DECISION_INTERVAL_MIN` | 1.0 |
| `STATE_COUNT_CAP` | 3 |
| State size | 35 |
| Actions | 18 |
| Dispatch action | 0 |
| Reposition actions | 1–16 |
| Wait action | 17 |
| Decisions per episode | 240 |

### 4.5 Reward weights

| Component | Weight |
|---|---:|
| Trip completion | +10.0 |
| Waiting time | −0.5 per minute |
| Empty distance | −1.0 per km |
| Operating cost | −0.5 per km |
| Cancellation | −5.0 per event |

### 4.6 Q-Learning

| Parameter | Value |
|---|---:|
| `Q_LEARNING_RATE` | 0.1 |
| `Q_DISCOUNT_FACTOR` | 0.95 |
| `Q_EPSILON_START` | 1.0 |
| `Q_EPSILON_DECAY` | 0.995 per episode |
| `Q_EPSILON_MIN` | 0.05 |
| State length | 5 integers |
| Actions per state | 18 |
| Original checkpoint states | 987 |
| Refined checkpoint states | 964 |
| Epsilon after 60 episodes | 0.7403 |

### 4.7 DQN

| Parameter | Value |
|---|---:|
| `DQN_LEARNING_RATE` | 1e-3 |
| `DQN_DISCOUNT_FACTOR` | 0.95 |
| `DQN_EPSILON_START` | 1.0 |
| `DQN_EPSILON_DECAY` | 0.995 per episode |
| `DQN_EPSILON_MIN` | 0.05 |
| `DQN_BATCH_SIZE` | 64 |
| `DQN_REPLAY_CAPACITY` | 20,000 |
| `DQN_TARGET_UPDATE_FREQUENCY` | 500 gradient steps |
| `DQN_HIDDEN_SIZES` | (64, 64) |
| `DQN_DEVICE` | cpu |
| Network parameters | 7,634 |
| Train steps per 60-episode run | 14,337 |
| Epsilon after 60 episodes | 0.7403 |

### 4.8 Training and evaluation

| Parameter | Value |
|---|---:|
| Training episodes (saved checkpoints) | 60 |
| Training seed | 123 |
| Episode duration | 240 min |
| Training demand | 0.5 requests/min |
| Training traffic | enabled |
| Phase 8 seeds | 501–510 |
| Phase 8 configurations | 6 |
| Phase 8 episodes | 60 |
| App evaluation default seeds | 201, 202, 203 |
| App evaluation default episodes | 12 |
| App inference default seed | 301 |
| Moving-average window in config | 20 |
| Moving-average window in app charts | 10 |

---

## 5. Measured results

### 5.1 Phase 8 aggregate results (10 seeds, 60 episodes)

| Configuration | Episodes | Trips | Cancelled | Pending | Avg wait (min) | Avg journey (min) | Utilisation | Empty km | Total km | Reward | Operating cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 10 | 10.50 | 97.40 | 9.70 | 27.50 | 16.61 | 0.08 | 795.65 | 869.33 | −2781.22 | 434.67 |
| Nearest Taxi | 10 | 70.00 | 30.70 | 16.90 | 26.62 | 15.91 | 0.51 | 471.48 | 959.58 | −1796.82 | 479.79 |
| Q-Learning (original) | 10 | 17.80 | 89.20 | 10.60 | 27.85 | 15.01 | 0.16 | 601.06 | 720.62 | −2435.27 | 360.31 |
| Q-Learning (refined) | 10 | 9.90 | 97.20 | 10.50 | 25.83 | 15.30 | 0.10 | 621.60 | 688.78 | −2516.39 | 344.39 |
| DQN (original) | 10 | 0.00 | 108.50 | 9.10 | n/a | n/a | 0.00 | 1.40 | 1.40 | −1671.55 | 0.70 |
| DQN (refined) | 10 | 0.70 | 107.80 | 9.10 | 13.00 | 14.40 | 0.29 | 3.50 | 8.40 | −1664.55 | 4.20 |

The DQN refined average wait of 13.00 minutes is based on only 7 completed trips
across all 10 seeds, so it is a very small sample and is not comparable with the
Q-Learning or Nearest Taxi averages.

Standard deviations:

| Configuration | Reward SD | Trips SD | Cancelled SD | Avg wait SD | Utilisation SD |
|---|---:|---:|---:|---:|---:|
| Random | 102.08 | 3.17 | 9.05 | 1.92 | 0.03 |
| Nearest Taxi | 126.94 | 2.19 | 6.63 | 1.29 | 0.02 |
| Q-Learning (original) | 106.03 | 7.28 | 11.86 | 2.04 | 0.06 |
| Q-Learning (refined) | 148.99 | 4.28 | 10.85 | 3.25 | 0.03 |
| DQN (original) | 105.13 | 0.00 | 7.53 | n/a | 0.00 |
| DQN (refined) | 106.57 | 0.78 | 7.61 | 5.01 | 0.29 |

### 5.2 What the results show

- **Nearest Taxi is the strongest measured policy** in this scenario: 70.00
  trips per episode, 30.70 cancellations and 0.51 utilisation.
- **Random** completed 10.50 trips and cancelled 97.40.
- **Q-Learning original** completed 17.80 trips and cancelled 89.20.
- **Q-Learning refined** completed 9.90 trips and cancelled 97.20, below the
  original checkpoint on these seeds.
- **DQN original** completed 0.00 trips and cancelled 108.50.
- **DQN refined** completed 0.70 trips and cancelled 107.80.
- **The DQN has the least negative reward** because it drives very little; it is
  not a good service policy. Reward alone must not be used to rank policies.
- **No RL policy outperformed the Nearest Taxi baseline** on trips or
  cancellations in this evaluation.
- The differences are descriptive for these 10 seeds. No confidence intervals
  or significance tests were performed.

### 5.3 Phase 6A fresh-scenario comparison (context)

The Phase 6A comparison on seeds 201–203 gave a similar picture:

| Checkpoint | Mean reward | Trips/episode | Cancellations/episode | Utilisation |
|---|---:|---:|---:|---:|
| Original Q-Learning | −2399.21 | 17.33 | 99.33 | 0.164 |
| Refined Q-Learning | −2597.17 | 11.00 | 105.33 | 0.108 |
| Original DQN | −1813.00 | 0.00 | 117.33 | 0.000 |
| Refined DQN | −1801.83 | 1.33 | 116.00 | 0.468 |

The refined Q-Learning checkpoint did not improve on the original. In 720
decisions, the original DQN made 0 dispatches and 568 waits; the refined DQN
made 4 dispatches and 657 waits. The refined DQN dispatched for the first time
but still waited on most decisions. This is reported as measured, not as an
improvement claim.

---

## 6. Feature-to-implementation map

| Feature | What was used to make it work | How it works |
|---|---|---|
| City map | `networkx.Graph`, `CityMap`, `Intersection`, `Road` | Builds 100 nodes and 180 roads, assigns zones and centroids |
| Routing | `heapq`, Dijkstra, A*, Manhattan heuristic | Finds optimal routes by distance or time |
| Traffic | `random.Random`, edge attributes, `TrafficManager` | Resamples road conditions every 15 min and writes current travel times |
| Passenger simulation | `random.Random`, Knuth Poisson sampler, `PassengerRequest` | Generates requests, tracks lifecycle and waiting/journey times |
| Taxi simulation | `Taxi`, status enum, route list, edge progress | Moves taxis fractionally, fires pickup/completion events, records distance |
| Assignment | FIFO queue + nearest-idle rule; deterministic dispatch helper | Matches waiting requests to idle taxis |
| RL environment | `TaxiFleetEnv`, 35-float state, 18 actions, masks, reward | Provides `reset`/`step` and event-based reward |
| Q-Learning | Python dict Q-table, epsilon-greedy, JSON | Updates Q-values from TD targets and persists them |
| DQN | PyTorch `nn.Sequential`, Adam, replay `deque`, target network | Learns Q-values from mini-batches with Huber loss |
| Training | `train_q_learning`, `train_dqn` | Runs episodes, updates agents, records metrics |
| Inference | `run_episode`, greedy `select_action`, signatures | Evaluates saved models without changing them |
| Evaluation | `Scenario`, `run_episode`, `aggregate`, `csv`, `hashlib` | Runs identical episodes, aggregates, exports and verifies |
| Streamlit UI | Streamlit, pandas, Altair charts, session state, cache | Five interactive sections with controls, tables and charts |
| Live view | Hand-written SVG, interpolation | Draws roads, traffic, routes, requests and taxis from real state |
| CSV export | `csv`, `io.StringIO` | Produces summary and per-episode CSV text |
| Integrity | SHA-256, model signatures | Detects any checkpoint or parameter change |
| Tests | pytest, `AppTest` | Verifies modules, workflows, results and app behaviour |

---

## 7. How to install, run and verify

### 7.1 Requirements

- Linux or WSL2 (verified: WSL2 Debian, Python 3.12.16).
- Python 3.10+ with `venv`.
- `networkx>=3.0`, `numpy>=1.24`, `pytest>=8.0`.
- `torch>=2.0` (CPU is sufficient; no GPU is used).
- `streamlit>=1.30` (installs pandas and Altair).

Verified versions: networkx 3.7, numpy 2.5.5, pandas 3.1.1, pytest 9.2.0,
streamlit 1.67.0, torch 2.15.0+cpu.

### 7.2 Installation

```bash
cd /path/to/taxi_route_optimisation

python3 -m venv ~/.venvs/taxi
source ~/.venvs/taxi/bin/activate

# Only if the virtual environment has no pip:
python -m ensurepip --upgrade

python -m pip install -r requirements.txt
```

For a CPU-only PyTorch wheel:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 7.3 Run the application

```bash
cd /mnt/c/Arunakumara/Machine_Learning/taxi_route_optimisation
~/.venvs/taxi/bin/python -m streamlit run app.py
```

Open `http://localhost:8501`. Press `Ctrl+C` to stop.

If Streamlit does not print a URL, add `--server.headless true`.

From PowerShell, a single command is:

```powershell
wsl -d Debian -- bash -c "cd /mnt/c/Arunakumara/Machine_Learning/taxi_route_optimisation && ~/.venvs/taxi/bin/python -m streamlit run app.py"
```

### 7.4 Run the tests

```bash
cd /mnt/c/Arunakumara/Machine_Learning/taxi_route_optimisation
~/.venvs/taxi/bin/python -m pytest tests/ -q
```

Expected result:

```text
238 passed
```

### 7.5 Reproduce the Phase 8 evaluation

```bash
cd /mnt/c/Arunakumara/Machine_Learning/taxi_route_optimisation
PYTHONPATH=. ~/.venvs/taxi/bin/python -m evaluation.phase8_evaluation
```

This writes `aggregate.csv`, `per_episode.csv`, `metadata.json` and `REPORT.md`
into `results/phase8_evaluation/`.

### 7.6 Verify checkpoint integrity

```bash
sha256sum models/q_learning/*.json models/dqn/*.pt
```

The hashes must match the four values in Section 3.17.

---

## 8. Known limitations

- All four checkpoints are 60-episode demonstration runs and are not converged.
- The epsilon is still about 0.740 at the end of training, so exploration
  remains high in the saved Q-Learning and DQN agents.
- Phase 8 uses 10 seeds of one saturated scenario. The results are descriptive;
  there are no confidence intervals or significance tests.
- Demand of 0.5 requests/min exceeds fleet capacity, so cancellations dominate
  and reward magnitude largely reflects exposure to unserved demand.
- Nearest Taxi is the strongest measured policy on completed trips and
  cancellations in this scenario. Neither RL checkpoint improves on it.
- Refined Q-Learning performed below the original checkpoint on the evaluation
  seeds.
- Both DQN checkpoints wait on most decisions and serve almost nobody.
- Waiting and journey averages cover completed trips only; policies with very
  few trips can show misleadingly low or undefined values.
- Utilisation can be high or zero on a tiny distance sample; read it with total
  and empty distance.
- Traffic conditions are independently resampled per road with no spatial
  correlation; taxis do not re-route mid-journey.
- Zone bands are unequal in size because 10 does not divide evenly into 4.
- The state aggregates taxis and requests by zone and caps counts at 3, so exact
  positions and large queues are not represented.
- The in-app training run is ephemeral and intentionally does not save or
  overwrite checkpoints.
- The DQN uses CPU-only PyTorch; no GPU tuning was done.
- PyTorch may not load under Windows Smart App Control because of unsigned DLL
  blocking. WSL2/Linux is the verified runtime.
- Streamlit prints harmless usage-statistics and WSL file-watcher notices at
  startup.

---

## 9. Quick keyword index

| Keyword | Section |
|---|---|
| Action masking | 2.5, 3.10 |
| Action space | 2.5, 3.10 |
| Adam | 2.7, 3.13 |
| A* | 2.2, 3.2 |
| Baseline | 2.1, 3.6 |
| Bellman equation | 2.6, 3.12 |
| Checkpoint | 2.1, 3.17 |
| City grid | 2.2, 3.1 |
| Cancellation | 2.3, 3.4, 3.11 |
| Dijkstra | 2.2, 3.2 |
| DQN | 2.7, 3.13 |
| Episode | 2.1, 3.7 |
| Epsilon-greedy | 2.6, 2.7, 3.14 |
| Evaluation | 2.9, 3.18 |
| Fleet utilisation | 2.3, 3.19 |
| Graph | 2.2, 3.1 |
| Huber loss | 2.7, 3.13 |
| Inference | 2.1, 3.16 |
| JSON checkpoint | 2.6, 3.17 |
| Manhattan distance | 2.2, 3.2 |
| Model unchanged | 2.8, 3.16 |
| Poisson process | 2.3, 3.4 |
| Q-Learning | 2.6, 3.12 |
| Q-table | 2.6, 3.12 |
| Replay buffer | 2.7, 3.13 |
| Reward | 2.1, 2.5, 3.11 |
| Seed | 2.1, 3.23 |
| SHA-256 | 2.9, 3.17 |
| State | 2.1, 2.5, 3.8 |
| Streamlit | 2.10, 3.20 |
| Target network | 2.7, 3.13 |
| Taxi status | 2.3, 3.5 |
| Traffic | 2.4, 3.3 |
| Zone | 2.2, 3.1 |

---

## 10. Scope statement

This report documents the existing implementation and the measured results. It
does not claim real-world optimality, production readiness or RL superiority
over classical dispatch heuristics. The strongest measured policy in the Phase 8
scenario was Nearest Taxi. Any further work should be evaluated on new,
pre-declared scenarios before drawing stronger conclusions.
