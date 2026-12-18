"""Tabular Q-Learning agent.

A compact dict-based Q-table maps discretised environment states (tuples of
ints from ``TaxiFleetEnv.discretise_state()``) to one Q-value per fleet
action. Action masking is applied during both exploration and exploitation,
and masked actions are also excluded when bootstrapping next-state values in
the Q-update (terminal states use the immediate reward only).

The agent is deliberately dependency-free (standard library only). Model
persistence uses JSON with embedded metadata and dimension validation so a
saved Q-table cannot be silently loaded into an incompatible environment.
"""

import json
import random

import config
from config import (
    Q_DISCOUNT_FACTOR,
    Q_EPSILON_DECAY,
    Q_EPSILON_MIN,
    Q_EPSILON_START,
    Q_LEARNING_RATE,
)

from environment.actions import NUM_ACTIONS

# Key used inside saved model files.
MODEL_FORMAT_VERSION = 1


class QLearningAgent:
    """Epsilon-greedy tabular Q-Learning agent with action masking."""

    def __init__(
        self,
        learning_rate: float = Q_LEARNING_RATE,
        discount_factor: float = Q_DISCOUNT_FACTOR,
        epsilon_start: float = Q_EPSILON_START,
        epsilon_min: float = Q_EPSILON_MIN,
        epsilon_decay: float = Q_EPSILON_DECAY,
        seed: int | None = None,
    ) -> None:
        config.validate_q_learning_config()
        if not 0 <= epsilon_start <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon values must be in [0, 1]")
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.seed = seed
        # state tuple -> list of Q-values (one per action), created lazily.
        self.q_table: dict[tuple[int, ...], list[float]] = {}
        self.state_length: int | None = None

    # ------------------------------------------------------------------
    # Q-table access
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_state(state: tuple[int, ...]) -> tuple[int, ...]:
        """Ensure a state is a hashable tuple of non-negative integers."""
        if not isinstance(state, tuple):
            raise ValueError(f"State must be a tuple, got {type(state).__name__}")
        if not all(isinstance(part, int) and part >= 0 for part in state):
            raise ValueError(
                "State must contain non-negative integers, "
                f"got {state!r}"
            )
        return state

    def _get_row(
        self, state: tuple[int, ...], create: bool = True
    ) -> list[float] | None:
        """Return the Q-value row for a state.

        Rows are created lazily. With ``create=False`` (inference) an
        unknown state yields a shared all-zeros row so that inference never
        modifies the Q-table.
        """
        state = self._validate_state(state)
        if self.state_length is None:
            if not create:
                # Untrained agent at inference: nothing to validate against.
                return None
            self.state_length = len(state)
        elif len(state) != self.state_length:
            raise ValueError(
                f"Inconsistent state length: expected {self.state_length}, "
                f"got {len(state)}"
            )
        row = self.q_table.get(state)
        if row is None and create:
            row = [0.0] * NUM_ACTIONS
            self.q_table[state] = row
        return row

    @staticmethod
    def feasible_actions(mask: list[bool]) -> list[int]:
        """Action ids allowed by the mask."""
        if len(mask) != NUM_ACTIONS:
            raise ValueError(
                f"Mask must have {NUM_ACTIONS} entries, got {len(mask)}"
            )
        return [action for action, allowed in enumerate(mask) if allowed]

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(
        self,
        state: tuple[int, ...],
        mask: list[bool],
        training: bool = True,
        epsilon: float | None = None,
    ) -> int:
        """Epsilon-greedy action selection restricted to feasible actions.

        With ``training=False`` the selection is purely greedy (inference).
        Ties between equally valued actions are broken randomly using the
        agent's seeded generator.
        """
        feasible = self.feasible_actions(mask)
        if not feasible:
            raise ValueError("No feasible actions available (empty mask)")
        row = self._get_row(state, create=training)
        if row is None:
            # Inference on an unseen state: every action has value zero.
            row = [0.0] * NUM_ACTIONS
        if training:
            current_epsilon = self.epsilon if epsilon is None else epsilon
            if self.rng.random() < current_epsilon:
                return self.rng.choice(feasible)
        best_value = max(row[action] for action in feasible)
        best_actions = [
            action for action in feasible if row[action] == best_value
        ]
        return self.rng.choice(best_actions)

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def learn(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        terminated: bool,
        next_mask: list[bool],
    ) -> None:
        """Apply the standard Q-learning update.

            Q(s,a) <- Q(s,a) + alpha * (target - Q(s,a))
            target   = r                      if terminated
            target   = r + gamma * max_a' Q(s',a')   otherwise (masked)
        """
        row = self._get_row(state)
        if terminated:
            target = reward
        else:
            next_row = self._get_row(next_state)
            feasible = self.feasible_actions(next_mask)
            best_next = max(next_row[action_] for action_ in feasible)
            target = reward + self.discount_factor * best_next
        row[action] += self.learning_rate * (target - row[action])

    def decay_epsilon(self) -> None:
        """Per-episode multiplicative epsilon decay towards the floor."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str, metadata: dict | None = None) -> None:
        """Save the Q-table and metadata as a validated JSON file."""
        if self.state_length is None:
            raise ValueError("Cannot save an untrained (empty) Q-table")
        payload = {
            "algorithm": "q_learning",
            "format_version": MODEL_FORMAT_VERSION,
            "num_actions": NUM_ACTIONS,
            "state_length": self.state_length,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "discount_factor": self.discount_factor,
                "epsilon_start": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            "training_episodes": (
                metadata or {}
            ).get("training_episodes"),
            "seed": self.seed,
            "metadata": metadata or {},
            "q_table": {
                "|".join(str(part) for part in state): values
                for state, values in self.q_table.items()
            },
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    @classmethod
    def load(cls, path: str, seed: int | None = None) -> "QLearningAgent":
        """Load a saved Q-table, validating dimensions and compatibility.

        Raises ``ValueError`` on unknown format versions, mismatched action
        counts or inconsistent state lengths.
        """
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("algorithm") != "q_learning":
            raise ValueError(
                f"Not a Q-Learning model: {payload.get('algorithm')!r}"
            )
        if payload.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported model format version: "
                f"{payload.get('format_version')!r}"
            )
        num_actions = payload["num_actions"]
        if num_actions != NUM_ACTIONS:
            raise ValueError(
                f"Model has {num_actions} actions but the environment "
                f"requires {NUM_ACTIONS}"
            )
        params = payload["hyperparameters"]
        required_params = (
            "learning_rate",
            "discount_factor",
            "epsilon_start",
            "epsilon_min",
            "epsilon_decay",
        )
        if any(name not in params for name in required_params):
            raise ValueError(
                f"Saved model is missing hyperparameters: {required_params}"
            )
        agent = cls(
            learning_rate=params["learning_rate"],
            discount_factor=params["discount_factor"],
            epsilon_start=params["epsilon_start"],
            epsilon_min=params["epsilon_min"],
            epsilon_decay=params["epsilon_decay"],
            seed=seed,
        )
        state_length = payload["state_length"]
        table: dict[tuple[int, ...], list[float]] = {}
        for key, values in payload["q_table"].items():
            state = tuple(int(part) for part in key.split("|"))
            if len(state) != state_length:
                raise ValueError(
                    f"Saved state {key!r} does not match state length "
                    f"{state_length}"
                )
            if len(values) != num_actions:
                raise ValueError(
                    f"Saved state {key!r} has {len(values)} Q-values, "
                    f"expected {num_actions}"
                )
            table[state] = [float(value) for value in values]
        agent.q_table = table
        agent.state_length = state_length
        return agent


def default_model_path(seed: int | None, episodes: int) -> str:
    """Descriptive default path for a trained Q-Learning model."""
    seed_label = seed if seed is not None else "random"
    return f"models/q_learning/q_learning_seed{seed_label}_ep{episodes}.json"
