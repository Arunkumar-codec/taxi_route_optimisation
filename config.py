"""Central configuration for the Intelligent Taxi Fleet Management project.

All important simulation parameters are centralised here so they can be
changed without modifying core simulation logic (see DEVELOPMENT_RULES.md,
Section 5).
"""

# --- Phase 1: City network configuration ---

# The city is a GRID_SIZE x GRID_SIZE grid of intersections.
GRID_SIZE: int = 10

# Number of fleet management zones (must be a perfect square; the grid is
# divided into sqrt(NUM_ZONES) x sqrt(NUM_ZONES) zone bands).
NUM_ZONES: int = 16

# Distance of one road segment between two adjacent intersections (km).
BLOCK_DISTANCE_KM: float = 1.0

# Default taxi speed used to convert distance into base travel time (km/h).
DEFAULT_SPEED_KMH: float = 30.0


# --- Phase 2: Taxi fleet and passenger simulation ---

# Size of the taxi fleet.
NUM_TAXIS: int = 10

# Passenger requests arrive as a Poisson process with this mean rate
# (requests per simulation minute). Documented simulation assumption.
REQUEST_ARRIVAL_RATE_PER_MIN: float = 0.5

# A waiting (unassigned) passenger request is cancelled after this many
# simulation minutes. Documented simulation assumption.
MAX_WAIT_TIME_MIN: float = 20.0

# Discrete simulation time-step length in minutes.
SIMULATION_TIME_STEP_MIN: float = 1.0


# --- Phase 3: Dynamic traffic simulation ---

# Travel-time multiplier per traffic condition.
# Travel Time = Base Travel Time x Traffic Multiplier.
TRAFFIC_MULTIPLIERS: dict[str, float] = {
    "low": 1.0,
    "medium": 1.5,
    "high": 2.0,
}

# Probability distribution used when a road re-samples its traffic
# condition at each traffic update. Documented simulation assumption.
ROAD_CONDITION_PROBABILITIES: dict[str, float] = {
    "low": 0.6,
    "medium": 0.3,
    "high": 0.1,
}

# How often (simulation minutes) roads re-sample their traffic condition.
TRAFFIC_UPDATE_INTERVAL_MIN: float = 15.0


# --- Phase 4: Reinforcement Learning environment ---

# Simulated minutes per RL episode.
RL_EPISODE_DURATION_MIN: float = 240.0

# Simulated minutes advanced per RL decision (one action per decision).
RL_DECISION_INTERVAL_MIN: float = 1.0

# Per-zone supply/demand counts are capped at this value in the observation
# (keeps the state bounded and normalised to [0, 1]).
STATE_COUNT_CAP: int = 3

# Reward weights (documented in environment/taxi_env.py):
# - trip_completion: reward per successfully completed passenger trip.
# - waiting_time: penalty per newly accumulated passenger waiting minute,
#   charged every decision interval for requests that have not yet reached
#   pickup (waiting or assigned). Ignoring requests therefore accrues cost
#   instead of being free.
# - empty_distance: penalty per km driven without a passenger on board.
# - operating_cost: penalty per km driven (occupied or empty), modelling
#   fuel/maintenance cost.
# - cancellation: penalty per passenger request cancelled while waiting,
#   charged once in addition to the waiting minutes it already accrued.
#   Retained at 5.0 after review: with the incremental waiting penalty a
#   cancelled request now costs about 15 (up to 20 waiting minutes at 0.5
#   plus 5), already outweighing a completed-trip reward of 10.
REWARD_WEIGHTS: dict[str, float] = {
    "trip_completion": 10.0,
    "waiting_time": 0.5,
    "empty_distance": 1.0,
    "operating_cost": 0.5,
    "cancellation": 5.0,
}


def validate_rl_config() -> None:
    """Validate the Phase 4 RL environment parameters."""
    if RL_EPISODE_DURATION_MIN <= 0:
        raise ValueError(
            f"RL_EPISODE_DURATION_MIN must be positive, got "
            f"{RL_EPISODE_DURATION_MIN}"
        )
    if RL_DECISION_INTERVAL_MIN <= 0:
        raise ValueError(
            f"RL_DECISION_INTERVAL_MIN must be positive, got "
            f"{RL_DECISION_INTERVAL_MIN}"
        )
    if STATE_COUNT_CAP < 1:
        raise ValueError(
            f"STATE_COUNT_CAP must be at least 1, got {STATE_COUNT_CAP}"
        )
    expected_components = (
        "trip_completion",
        "waiting_time",
        "empty_distance",
        "operating_cost",
        "cancellation",
    )
    if set(REWARD_WEIGHTS) != set(expected_components):
        raise ValueError(
            f"REWARD_WEIGHTS must define exactly {expected_components}"
        )
    for name, weight in REWARD_WEIGHTS.items():
        if weight < 0:
            raise ValueError(
                f"Reward weight '{name}' must be non-negative, got {weight}"
            )


# --- Phase 5: Q-Learning ---

# Learning rate for the Q-value update.
Q_LEARNING_RATE: float = 0.1

# Discount factor (gamma) for future rewards.
Q_DISCOUNT_FACTOR: float = 0.95

# Exploration: initial epsilon, per-episode multiplicative decay and floor.
Q_EPSILON_START: float = 1.0
Q_EPSILON_DECAY: float = 0.995
Q_EPSILON_MIN: float = 0.05

# Window used for the reward moving average in training metrics.
TRAINING_MOVING_AVERAGE_WINDOW: int = 20


def validate_q_learning_config() -> None:
    """Validate the Phase 5 Q-Learning hyperparameters."""
    if Q_LEARNING_RATE <= 0 or Q_LEARNING_RATE > 1:
        raise ValueError(
            f"Q_LEARNING_RATE must be in (0, 1], got {Q_LEARNING_RATE}"
        )
    if not 0 <= Q_DISCOUNT_FACTOR <= 1:
        raise ValueError(
            f"Q_DISCOUNT_FACTOR must be in [0, 1], got {Q_DISCOUNT_FACTOR}"
        )
    if not 0 <= Q_EPSILON_START <= 1:
        raise ValueError(
            f"Q_EPSILON_START must be in [0, 1], got {Q_EPSILON_START}"
        )
    if not 0 <= Q_EPSILON_MIN <= 1:
        raise ValueError(
            f"Q_EPSILON_MIN must be in [0, 1], got {Q_EPSILON_MIN}"
        )
    if Q_EPSILON_MIN > Q_EPSILON_START:
        raise ValueError(
            "Q_EPSILON_MIN must not exceed Q_EPSILON_START"
        )
    if not 0 < Q_EPSILON_DECAY <= 1:
        raise ValueError(
            f"Q_EPSILON_DECAY must be in (0, 1], got {Q_EPSILON_DECAY}"
        )
    if TRAINING_MOVING_AVERAGE_WINDOW < 1:
        raise ValueError(
            "TRAINING_MOVING_AVERAGE_WINDOW must be at least 1, got "
            f"{TRAINING_MOVING_AVERAGE_WINDOW}"
        )


# --- Phase 6: Deep Q-Network (DQN) ---

# Learning rate for the Adam optimiser.
DQN_LEARNING_RATE: float = 1e-3

# Discount factor (gamma) for future rewards.
DQN_DISCOUNT_FACTOR: float = 0.95

# Exploration: initial epsilon, per-episode multiplicative decay and floor.
DQN_EPSILON_START: float = 1.0
DQN_EPSILON_DECAY: float = 0.995
DQN_EPSILON_MIN: float = 0.05

# Number of transitions sampled per gradient update.
DQN_BATCH_SIZE: int = 64

# Maximum number of transitions kept in the replay buffer.
DQN_REPLAY_CAPACITY: int = 20_000

# Number of gradient updates between hard target-network synchronisations.
DQN_TARGET_UPDATE_FREQUENCY: int = 500

# Hidden layer sizes of the fully connected Q-network.
DQN_HIDDEN_SIZES: tuple[int, ...] = (64, 64)

# Execution device. The project runs on CPU; a CUDA device may be passed
# explicitly when one is available.
DQN_DEVICE: str = "cpu"


def validate_dqn_config() -> None:
    """Validate the Phase 6 DQN hyperparameters."""
    if DQN_LEARNING_RATE <= 0:
        raise ValueError(
            f"DQN_LEARNING_RATE must be positive, got {DQN_LEARNING_RATE}"
        )
    if not 0 <= DQN_DISCOUNT_FACTOR <= 1:
        raise ValueError(
            f"DQN_DISCOUNT_FACTOR must be in [0, 1], got "
            f"{DQN_DISCOUNT_FACTOR}"
        )
    if not 0 <= DQN_EPSILON_START <= 1:
        raise ValueError(
            f"DQN_EPSILON_START must be in [0, 1], got {DQN_EPSILON_START}"
        )
    if not 0 <= DQN_EPSILON_MIN <= 1:
        raise ValueError(
            f"DQN_EPSILON_MIN must be in [0, 1], got {DQN_EPSILON_MIN}"
        )
    if DQN_EPSILON_MIN > DQN_EPSILON_START:
        raise ValueError("DQN_EPSILON_MIN must not exceed DQN_EPSILON_START")
    if not 0 < DQN_EPSILON_DECAY <= 1:
        raise ValueError(
            f"DQN_EPSILON_DECAY must be in (0, 1], got {DQN_EPSILON_DECAY}"
        )
    if DQN_BATCH_SIZE < 1:
        raise ValueError(
            f"DQN_BATCH_SIZE must be at least 1, got {DQN_BATCH_SIZE}"
        )
    if DQN_REPLAY_CAPACITY < DQN_BATCH_SIZE:
        raise ValueError(
            "DQN_REPLAY_CAPACITY must be at least DQN_BATCH_SIZE, got "
            f"{DQN_REPLAY_CAPACITY}"
        )
    if DQN_TARGET_UPDATE_FREQUENCY < 1:
        raise ValueError(
            "DQN_TARGET_UPDATE_FREQUENCY must be at least 1, got "
            f"{DQN_TARGET_UPDATE_FREQUENCY}"
        )
    if not DQN_HIDDEN_SIZES or any(size < 1 for size in DQN_HIDDEN_SIZES):
        raise ValueError(
            "DQN_HIDDEN_SIZES must be a non-empty sequence of positive "
            f"integers, got {DQN_HIDDEN_SIZES}"
        )


def validate_config() -> None:
    """Validate the configuration values before the network is built."""
    if GRID_SIZE < 2:
        raise ValueError(f"GRID_SIZE must be at least 2, got {GRID_SIZE}")
    if NUM_ZONES < 1:
        raise ValueError(f"NUM_ZONES must be positive, got {NUM_ZONES}")
    zones_per_side = int(NUM_ZONES ** 0.5)
    if zones_per_side * zones_per_side != NUM_ZONES:
        raise ValueError(
            f"NUM_ZONES must be a perfect square, got {NUM_ZONES}"
        )
    if BLOCK_DISTANCE_KM <= 0:
        raise ValueError(
            f"BLOCK_DISTANCE_KM must be positive, got {BLOCK_DISTANCE_KM}"
        )
    if DEFAULT_SPEED_KMH <= 0:
        raise ValueError(
            f"DEFAULT_SPEED_KMH must be positive, got {DEFAULT_SPEED_KMH}"
        )


def validate_simulation_config() -> None:
    """Validate the Phase 2 simulation parameters."""
    if NUM_TAXIS < 1:
        raise ValueError(f"NUM_TAXIS must be at least 1, got {NUM_TAXIS}")
    if REQUEST_ARRIVAL_RATE_PER_MIN < 0:
        raise ValueError(
            "REQUEST_ARRIVAL_RATE_PER_MIN must be non-negative, got "
            f"{REQUEST_ARRIVAL_RATE_PER_MIN}"
        )
    if MAX_WAIT_TIME_MIN <= 0:
        raise ValueError(
            f"MAX_WAIT_TIME_MIN must be positive, got {MAX_WAIT_TIME_MIN}"
        )
    if SIMULATION_TIME_STEP_MIN <= 0:
        raise ValueError(
            f"SIMULATION_TIME_STEP_MIN must be positive, got "
            f"{SIMULATION_TIME_STEP_MIN}"
        )


def validate_traffic_config() -> None:
    """Validate the Phase 3 traffic parameters."""
    expected_conditions = ("low", "medium", "high")
    if set(TRAFFIC_MULTIPLIERS) != set(expected_conditions):
        raise ValueError(
            "TRAFFIC_MULTIPLIERS must define exactly low, medium and high"
        )
    for condition, multiplier in TRAFFIC_MULTIPLIERS.items():
        if multiplier <= 0:
            raise ValueError(
                f"Traffic multiplier for '{condition}' must be positive, "
                f"got {multiplier}"
            )
    if set(ROAD_CONDITION_PROBABILITIES) != set(expected_conditions):
        raise ValueError(
            "ROAD_CONDITION_PROBABILITIES must define exactly low, medium "
            "and high"
        )
    total_probability = sum(ROAD_CONDITION_PROBABILITIES.values())
    if total_probability <= 0 or not abs(total_probability - 1.0) < 1e-9:
        raise ValueError(
            "ROAD_CONDITION_PROBABILITIES must sum to 1.0, got "
            f"{total_probability}"
        )
    if TRAFFIC_UPDATE_INTERVAL_MIN <= 0:
        raise ValueError(
            "TRAFFIC_UPDATE_INTERVAL_MIN must be positive, got "
            f"{TRAFFIC_UPDATE_INTERVAL_MIN}"
        )
