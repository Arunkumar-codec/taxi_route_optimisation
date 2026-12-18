"""Deep Q-Network (DQN) agent implemented with PyTorch.

Components required by Phase 6:

* ``QNetwork`` -- fully connected network mapping the environment's
  ``state_size`` float observation (35 features) to one Q-value per fleet
  action (18 actions).
* ``ReplayBuffer`` -- fixed-capacity ring buffer of transitions stored as
  plain Python objects (state, action, reward, next state, terminal flag
  and next-state action mask). No NumPy is required.
* ``DQNAgent`` -- online and target networks, masked epsilon-greedy action
  selection, Huber-loss minibatch updates, periodic hard target-network
  synchronisation, checkpoint persistence and greedy inference.

Action masking
--------------
Infeasible actions are never selected during exploration or exploitation,
and their Q-values are replaced by ``-inf`` before the next-state maximum
so masked actions cannot contribute to the bootstrap target. Every
environment mask keeps the wait action feasible, so the masked maximum is
always finite. Terminal transitions use the immediate reward only.

Reproducibility
---------------
Construction seeds the Python generator used for exploration and replay
sampling and PyTorch's global generator used for weight initialisation.
CPU training is deterministic for identical seeds, environments and
configuration.

Persistence
-----------
Checkpoints store both networks, the architecture, the full training
configuration and JSON-compatible metadata. Loading validates the
observation/action dimensions and reports incompatible files as
``ValueError``. The replay buffer and optimiser state are not persisted;
checkpoints are intended for inference and for starting new training runs.
"""

import math
import pickle
import random
from collections import deque

import torch
from torch import nn

import config
from config import (
    DQN_BATCH_SIZE,
    DQN_DEVICE,
    DQN_DISCOUNT_FACTOR,
    DQN_EPSILON_DECAY,
    DQN_EPSILON_MIN,
    DQN_EPSILON_START,
    DQN_HIDDEN_SIZES,
    DQN_LEARNING_RATE,
    DQN_REPLAY_CAPACITY,
    DQN_TARGET_UPDATE_FREQUENCY,
)

from environment.actions import NUM_ACTIONS

# Version of the saved checkpoint format.
MODEL_FORMAT_VERSION = 1

# Observation length produced by TaxiFleetEnv (2 * zones + 3).
DEFAULT_STATE_SIZE: int = 2 * config.NUM_ZONES + 3

# Transition layout used by the replay buffer.
Transition = tuple[list[float], int, float, list[float], bool, list[bool]]


class QNetwork(nn.Module):
    """Fully connected Q-network: observation -> one value per action."""

    def __init__(
        self,
        state_size: int = DEFAULT_STATE_SIZE,
        num_actions: int = NUM_ACTIONS,
        hidden_sizes: tuple[int, ...] = DQN_HIDDEN_SIZES,
    ) -> None:
        super().__init__()
        if state_size < 1:
            raise ValueError(f"state_size must be positive, got {state_size}")
        if num_actions < 1:
            raise ValueError(
                f"num_actions must be positive, got {num_actions}"
            )
        hidden_sizes = tuple(int(size) for size in hidden_sizes)
        if not hidden_sizes or any(size < 1 for size in hidden_sizes):
            raise ValueError(
                "hidden_sizes must be a non-empty sequence of positive "
                f"integers, got {hidden_sizes}"
            )

        layers: list[nn.Module] = []
        previous = state_size
        for size in hidden_sizes:
            layers.append(nn.Linear(previous, size))
            layers.append(nn.ReLU())
            previous = size
        layers.append(nn.Linear(previous, num_actions))
        self.network = nn.Sequential(*layers)
        self.state_size = state_size
        self.num_actions = num_actions

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Map a batch of observations to a batch of action values."""
        return self.network(observations)


class ReplayBuffer:
    """Fixed-capacity ring buffer of DQN transitions."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self._transitions: deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._transitions)

    def is_ready(self, batch_size: int) -> bool:
        """True when at least ``batch_size`` transitions are stored."""
        return len(self._transitions) >= batch_size

    def push(
        self,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float],
        terminated: bool,
        next_mask: list[bool],
    ) -> None:
        """Store one transition (inputs are copied, not aliased)."""
        self._transitions.append(
            (
                [float(value) for value in state],
                int(action),
                float(reward),
                [float(value) for value in next_state],
                bool(terminated),
                [bool(allowed) for allowed in next_mask],
            )
        )

    def sample(
        self, batch_size: int, rng: random.Random
    ) -> list[Transition]:
        """Sample ``batch_size`` transitions using the supplied generator."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if batch_size > len(self._transitions):
            raise ValueError(
                f"Cannot sample {batch_size} transitions from a buffer "
                f"holding {len(self._transitions)}"
            )
        return rng.sample(list(self._transitions), batch_size)

    def clear(self) -> None:
        """Discard all stored transitions."""
        self._transitions.clear()


class DQNAgent:
    """Masked epsilon-greedy DQN agent with replay and a target network."""

    def __init__(
        self,
        state_size: int = DEFAULT_STATE_SIZE,
        learning_rate: float = DQN_LEARNING_RATE,
        discount_factor: float = DQN_DISCOUNT_FACTOR,
        epsilon_start: float = DQN_EPSILON_START,
        epsilon_min: float = DQN_EPSILON_MIN,
        epsilon_decay: float = DQN_EPSILON_DECAY,
        batch_size: int = DQN_BATCH_SIZE,
        replay_capacity: int = DQN_REPLAY_CAPACITY,
        target_update_frequency: int = DQN_TARGET_UPDATE_FREQUENCY,
        hidden_sizes: tuple[int, ...] = DQN_HIDDEN_SIZES,
        device: str = DQN_DEVICE,
        seed: int | None = None,
    ) -> None:
        config.validate_dqn_config()
        hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self._validate_hyperparameters(
            state_size=state_size,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            batch_size=batch_size,
            replay_capacity=replay_capacity,
            target_update_frequency=target_update_frequency,
            hidden_sizes=hidden_sizes,
        )

        self.state_size = int(state_size)
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon_start = float(epsilon_start)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.target_update_frequency = int(target_update_frequency)
        self.hidden_sizes = hidden_sizes
        self.seed = seed

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")

        self.rng = random.Random(seed)
        if seed is not None:
            torch.manual_seed(seed)

        self.online_network = QNetwork(
            state_size=self.state_size,
            num_actions=NUM_ACTIONS,
            hidden_sizes=self.hidden_sizes,
        ).to(self.device)
        self.target_network = QNetwork(
            state_size=self.state_size,
            num_actions=NUM_ACTIONS,
            hidden_sizes=self.hidden_sizes,
        ).to(self.device)
        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )
        self.target_network.eval()
        for parameter in self.target_network.parameters():
            parameter.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=self.learning_rate
        )
        self.replay_buffer = ReplayBuffer(replay_capacity)
        self.train_steps = 0

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_hyperparameters(
        *,
        state_size: int,
        learning_rate: float,
        discount_factor: float,
        epsilon_start: float,
        epsilon_min: float,
        epsilon_decay: float,
        batch_size: int,
        replay_capacity: int,
        target_update_frequency: int,
        hidden_sizes: tuple[int, ...],
    ) -> None:
        if state_size < 1:
            raise ValueError(f"state_size must be positive, got {state_size}")
        if learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {learning_rate}"
            )
        if not 0 <= discount_factor <= 1:
            raise ValueError(
                f"discount_factor must be in [0, 1], got {discount_factor}"
            )
        if not 0 <= epsilon_start <= 1:
            raise ValueError(
                f"epsilon_start must be in [0, 1], got {epsilon_start}"
            )
        if not 0 <= epsilon_min <= 1:
            raise ValueError(
                f"epsilon_min must be in [0, 1], got {epsilon_min}"
            )
        if epsilon_min > epsilon_start:
            raise ValueError("epsilon_min must not exceed epsilon_start")
        if not 0 < epsilon_decay <= 1:
            raise ValueError(
                f"epsilon_decay must be in (0, 1], got {epsilon_decay}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if replay_capacity < batch_size:
            raise ValueError(
                "replay_capacity must be at least batch_size, got "
                f"{replay_capacity}"
            )
        if target_update_frequency < 1:
            raise ValueError(
                "target_update_frequency must be at least 1, got "
                f"{target_update_frequency}"
            )
        if not hidden_sizes or any(size < 1 for size in hidden_sizes):
            raise ValueError(
                "hidden_sizes must be a non-empty sequence of positive "
                f"integers, got {hidden_sizes}"
            )

    def _validate_state(self, state: list[float]) -> list[float]:
        if not isinstance(state, (list, tuple)):
            raise ValueError(
                f"State must be a list or tuple, got {type(state).__name__}"
            )
        if len(state) != self.state_size:
            raise ValueError(
                f"State must have {self.state_size} features, "
                f"got {len(state)}"
            )
        values = [float(value) for value in state]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("State features must be finite numbers")
        return values

    @staticmethod
    def _feasible_actions(mask: list[bool]) -> list[int]:
        if len(mask) != NUM_ACTIONS:
            raise ValueError(
                f"Mask must have {NUM_ACTIONS} entries, got {len(mask)}"
            )
        feasible = [
            action for action, allowed in enumerate(mask) if allowed
        ]
        if not feasible:
            raise ValueError("No feasible actions available (empty mask)")
        return feasible

    def _state_tensor(self, states: list[list[float]]) -> torch.Tensor:
        return torch.tensor(states, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------
    # Action selection and Q-values
    # ------------------------------------------------------------------

    def q_values(
        self, state: list[float], mask: list[bool] | None = None
    ) -> list[float]:
        """Q-values of the online network for one observation.

        With a mask, infeasible actions are returned as ``-inf`` so they
        cannot be selected by an argmax.
        """
        state = self._validate_state(state)
        with torch.no_grad():
            outputs = self.online_network(
                self._state_tensor([state])
            ).squeeze(0)
            if mask is not None:
                self._feasible_actions(mask)
                mask_tensor = torch.tensor(
                    mask, dtype=torch.bool, device=self.device
                )
                outputs = outputs.masked_fill(~mask_tensor, float("-inf"))
            return [float(value) for value in outputs.tolist()]

    def select_action(
        self,
        state: list[float],
        mask: list[bool],
        training: bool = True,
        epsilon: float | None = None,
    ) -> int:
        """Masked epsilon-greedy selection (greedy when ``training=False``).

        Exploration draws uniformly from feasible actions using the seeded
        generator. Exploitation picks the highest masked Q-value; ties are
        resolved to the lowest action id so inference is deterministic.
        """
        feasible = self._feasible_actions(mask)
        if training:
            current_epsilon = self.epsilon if epsilon is None else epsilon
            if not 0 <= current_epsilon <= 1:
                raise ValueError(
                    f"epsilon must be in [0, 1], got {current_epsilon}"
                )
            if self.rng.random() < current_epsilon:
                return self.rng.choice(feasible)

        values = self.q_values(state, mask)
        best_value = max(values[action] for action in feasible)
        for action in feasible:
            if values[action] == best_value:
                return action
        raise RuntimeError("unreachable: no feasible best action")

    # ------------------------------------------------------------------
    # Replay and learning
    # ------------------------------------------------------------------

    def remember(
        self,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float],
        terminated: bool,
        next_mask: list[bool],
    ) -> None:
        """Validate and store one environment transition."""
        if not isinstance(action, int) or isinstance(action, bool):
            raise ValueError(f"Action must be an integer, got {action!r}")
        if not 0 <= action < NUM_ACTIONS:
            raise ValueError(
                f"Action must be in [0, {NUM_ACTIONS - 1}], got {action}"
            )
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError(f"Reward must be finite, got {reward}")
        self._validate_state(state)
        self._validate_state(next_state)
        self._feasible_actions(next_mask)
        self.replay_buffer.push(
            state, action, reward, next_state, terminated, next_mask
        )

    def _compute_targets(
        self,
        next_states: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        next_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Masked DQN targets: r, or r + gamma * max feasible Q(s', .)."""
        with torch.no_grad():
            next_q = self.target_network(next_states)
            if bool((~next_masks).all(dim=1).any()):
                raise ValueError(
                    "Next-state mask has no feasible action for at least "
                    "one transition"
                )
            next_q = next_q.masked_fill(~next_masks, float("-inf"))
            max_next_q = next_q.max(dim=1).values
            max_next_q = torch.where(
                dones, torch.zeros_like(max_next_q), max_next_q
            )
            return rewards + self.discount_factor * max_next_q

    def train_step(self) -> float | None:
        """Sample a minibatch and apply one gradient update.

        Returns the Huber loss as a float, or ``None`` while the replay
        buffer holds fewer transitions than ``batch_size``.
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None

        batch = self.replay_buffer.sample(self.batch_size, self.rng)
        states = self._state_tensor([transition[0] for transition in batch])
        actions = torch.tensor(
            [transition[1] for transition in batch],
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.tensor(
            [transition[2] for transition in batch],
            dtype=torch.float32,
            device=self.device,
        )
        next_states = self._state_tensor(
            [transition[3] for transition in batch]
        )
        dones = torch.tensor(
            [transition[4] for transition in batch],
            dtype=torch.bool,
            device=self.device,
        )
        next_masks = torch.tensor(
            [transition[5] for transition in batch],
            dtype=torch.bool,
            device=self.device,
        )

        self.online_network.train()
        q_values = self.online_network(states)
        selected_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self._compute_targets(
            next_states, rewards, dones, next_masks
        )
        loss = nn.functional.smooth_l1_loss(selected_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_frequency == 0:
            self.update_target_network()
        return float(loss.item())

    def update_target_network(self) -> None:
        """Hard-copy the online network weights into the target network."""
        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

    def decay_epsilon(self) -> None:
        """Per-episode multiplicative epsilon decay towards the floor."""
        self.epsilon = max(
            self.epsilon_min, self.epsilon * self.epsilon_decay
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str, metadata: dict | None = None) -> None:
        """Save both networks and the full training configuration."""
        payload = {
            "algorithm": "dqn",
            "format_version": MODEL_FORMAT_VERSION,
            "state_size": self.state_size,
            "num_actions": NUM_ACTIONS,
            "hidden_sizes": list(self.hidden_sizes),
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "discount_factor": self.discount_factor,
                "epsilon_start": self.epsilon_start,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
                "batch_size": self.batch_size,
                "replay_capacity": self.replay_buffer.capacity,
                "target_update_frequency": self.target_update_frequency,
            },
            "epsilon": self.epsilon,
            "train_steps": self.train_steps,
            "seed": self.seed,
            "metadata": metadata or {},
            "online_state_dict": self.online_network.state_dict(),
            "target_state_dict": self.target_network.state_dict(),
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str,
        state_size: int = DEFAULT_STATE_SIZE,
        num_actions: int = NUM_ACTIONS,
        device: str = DQN_DEVICE,
        seed: int | None = None,
    ) -> "DQNAgent":
        """Load a checkpoint and validate it against the environment.

        Raises ``ValueError`` for unreadable files, unknown formats,
        mismatched observation/action dimensions or incompatible weights.
        """
        try:
            payload = torch.load(
                path,
                map_location=torch.device(device),
                weights_only=True,
            )
        except (RuntimeError, ValueError, EOFError, IndexError,
                pickle.UnpicklingError, AttributeError, TypeError) as exc:
            raise ValueError(
                f"Could not read DQN checkpoint {path!r}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError("DQN checkpoint must contain a dict payload")
        if payload.get("algorithm") != "dqn":
            raise ValueError(
                f"Not a DQN model: {payload.get('algorithm')!r}"
            )
        if payload.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError(
                "Unsupported model format version: "
                f"{payload.get('format_version')!r}"
            )
        if payload.get("state_size") != state_size:
            raise ValueError(
                f"Model expects {payload.get('state_size')} state features "
                f"but the environment provides {state_size}"
            )
        if payload.get("num_actions") != num_actions:
            raise ValueError(
                f"Model has {payload.get('num_actions')} actions but the "
                f"environment requires {num_actions}"
            )

        raw_hidden = payload.get("hidden_sizes")
        if not isinstance(raw_hidden, (list, tuple)) or not raw_hidden:
            raise ValueError("Model checkpoint has no valid hidden_sizes")
        hidden_sizes = tuple(int(size) for size in raw_hidden)

        params = payload.get("hyperparameters")
        if not isinstance(params, dict):
            raise ValueError("Model checkpoint has no hyperparameters")
        required = (
            "learning_rate",
            "discount_factor",
            "epsilon_start",
            "epsilon_min",
            "epsilon_decay",
            "batch_size",
            "replay_capacity",
            "target_update_frequency",
        )
        missing = [name for name in required if name not in params]
        if missing:
            raise ValueError(
                f"Model checkpoint is missing hyperparameters: {missing}"
            )

        agent = cls(
            state_size=state_size,
            learning_rate=params["learning_rate"],
            discount_factor=params["discount_factor"],
            epsilon_start=params["epsilon_start"],
            epsilon_min=params["epsilon_min"],
            epsilon_decay=params["epsilon_decay"],
            batch_size=params["batch_size"],
            replay_capacity=params["replay_capacity"],
            target_update_frequency=params["target_update_frequency"],
            hidden_sizes=hidden_sizes,
            device=device,
            seed=seed,
        )

        online_state = payload.get("online_state_dict")
        if not isinstance(online_state, dict):
            raise ValueError("Model checkpoint has no online network weights")
        try:
            agent.online_network.load_state_dict(online_state)
        except RuntimeError as exc:
            raise ValueError(
                f"Incompatible online network weights: {exc}"
            ) from exc

        target_state = payload.get("target_state_dict", online_state)
        if not isinstance(target_state, dict):
            raise ValueError("Model checkpoint has no target network weights")
        try:
            agent.target_network.load_state_dict(target_state)
        except RuntimeError as exc:
            raise ValueError(
                f"Incompatible target network weights: {exc}"
            ) from exc
        agent.target_network.eval()

        epsilon = payload.get("epsilon", agent.epsilon_min)
        if not isinstance(epsilon, (int, float)) or not (
            0 <= float(epsilon) <= 1
        ):
            raise ValueError(
                f"Model checkpoint has an invalid epsilon: {epsilon!r}"
            )
        agent.epsilon = float(epsilon)

        train_steps = payload.get("train_steps", 0)
        if not isinstance(train_steps, int) or train_steps < 0:
            raise ValueError(
                f"Model checkpoint has invalid train_steps: {train_steps!r}"
            )
        agent.train_steps = train_steps
        return agent


def default_model_path(seed: int | None, episodes: int) -> str:
    """Descriptive default path for a trained DQN checkpoint."""
    seed_label = seed if seed is not None else "random"
    return f"models/dqn/dqn_seed{seed_label}_ep{episodes}.pt"
