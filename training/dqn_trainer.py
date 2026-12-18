"""DQN training, metrics and inference.

Trains a :class:`~agents.dqn_agent.DQNAgent` on the existing
:class:`~environment.taxi_env.TaxiFleetEnv`:

- one agent action per environment decision interval;
- state = the continuous 35-float observation returned by ``env.reset`` /
  ``env.step`` (no discretisation);
- masked epsilon-greedy selection during training, pure greedy inference;
- one replay transition stored per environment step and one minibatch
  gradient update attempted per step (once the replay buffer is warm);
- per-episode reward, mean Huber loss, epsilon and fleet metrics
  (completed trips, cancellations, average waiting/journey times);
- reward history, average reward and moving-average helpers;
- reproducible episodes when the environment and agent are seeded.

Inference never stores transitions, calls ``train_step`` or changes
epsilon, so model parameters, the target network, epsilon and the replay
buffer are left untouched.
"""

from dataclasses import asdict, dataclass, field

from config import TRAINING_MOVING_AVERAGE_WINDOW

from agents.dqn_agent import DQNAgent
from environment.taxi_env import TaxiFleetEnv


@dataclass
class DQNEpisodeMetrics:
    """Metrics recorded for one training/inference episode."""

    episode: int
    total_reward: float
    steps: int
    completed_trips: int
    cancelled_requests: int
    average_waiting_time_min: float | None
    average_journey_time_min: float | None
    epsilon: float
    mean_loss: float | None
    train_steps: int
    fleet_utilisation: float = 0.0


@dataclass
class DQNTrainingResult:
    """Outcome of a DQN training run."""

    agent: DQNAgent
    episodes: list[DQNEpisodeMetrics] = field(default_factory=list)
    final_epsilon: float = 0.0

    @property
    def rewards(self) -> list[float]:
        return [episode.total_reward for episode in self.episodes]

    @property
    def losses(self) -> list[float]:
        return [
            episode.mean_loss
            for episode in self.episodes
            if episode.mean_loss is not None
        ]

    def average_reward(self, last_n: int | None = None) -> float | None:
        """Mean episode reward over the run or its last ``last_n``
        episodes."""
        rewards = self.rewards if last_n is None else self.rewards[-last_n:]
        if not rewards:
            return None
        return sum(rewards) / len(rewards)

    def average_loss(self, last_n: int | None = None) -> float | None:
        """Mean per-episode loss over the run or its last ``last_n``
        episodes that recorded a loss."""
        losses = self.losses if last_n is None else self.losses[-last_n:]
        if not losses:
            return None
        return sum(losses) / len(losses)

    def moving_average(
        self, window: int = TRAINING_MOVING_AVERAGE_WINDOW
    ) -> list[float]:
        """Moving average of episode rewards with the given window size."""
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        rewards = self.rewards
        averages = []
        for index in range(len(rewards)):
            start = max(0, index - window + 1)
            window_values = rewards[start : index + 1]
            averages.append(sum(window_values) / len(window_values))
        return averages

    def summary_dict(self) -> dict:
        """Plain-dict summary of the run (for reporting/persistence)."""
        return {
            "episodes": [asdict(episode) for episode in self.episodes],
            "final_epsilon": self.final_epsilon,
            "average_reward": self.average_reward(),
            "average_loss": self.average_loss(),
            "train_steps": self.agent.train_steps,
            "hyperparameters": {
                "learning_rate": self.agent.learning_rate,
                "discount_factor": self.agent.discount_factor,
                "epsilon_start": self.agent.epsilon_start,
                "epsilon_min": self.agent.epsilon_min,
                "epsilon_decay": self.agent.epsilon_decay,
                "batch_size": self.agent.batch_size,
                "replay_capacity": self.agent.replay_buffer.capacity,
                "target_update_frequency": (
                    self.agent.target_update_frequency
                ),
                "hidden_sizes": list(self.agent.hidden_sizes),
                "device": str(self.agent.device),
            },
        }


def _episode_metrics(
    episode: int,
    env: TaxiFleetEnv,
    total_reward: float,
    steps: int,
    epsilon: float,
    losses: list[float],
    train_steps: int,
) -> DQNEpisodeMetrics:
    """Build episode metrics from the simulator's actual summary."""
    summary = env.simulator.summary()
    return DQNEpisodeMetrics(
        episode=episode,
        total_reward=total_reward,
        steps=steps,
        completed_trips=summary.completed_trips,
        cancelled_requests=summary.cancelled_requests,
        average_waiting_time_min=summary.average_waiting_time_min,
        average_journey_time_min=summary.average_journey_time_min,
        epsilon=epsilon,
        mean_loss=sum(losses) / len(losses) if losses else None,
        train_steps=train_steps,
        fleet_utilisation=summary.fleet_utilisation,
    )


def train_dqn(
    env: TaxiFleetEnv,
    num_episodes: int,
    agent: DQNAgent | None = None,
    seed: int | None = None,
) -> DQNTrainingResult:
    """Train a DQN agent on the environment.

    Episodes use the environment's own seeded reset scheme, so the same
    environment seed reproduces the same episode streams.
    """
    if num_episodes < 1:
        raise ValueError(
            f"num_episodes must be at least 1, got {num_episodes}"
        )
    trained_agent = agent or DQNAgent(state_size=env.state_size, seed=seed)
    if trained_agent.state_size != env.state_size:
        raise ValueError(
            f"Agent expects {trained_agent.state_size} state features but "
            f"the environment provides {env.state_size}"
        )
    result = DQNTrainingResult(agent=trained_agent)

    for episode_index in range(num_episodes):
        state, _ = env.reset()
        mask = env.action_mask()
        terminated = False
        total_reward = 0.0
        steps = 0
        episode_losses: list[float] = []
        episode_epsilon = trained_agent.epsilon
        start_train_steps = trained_agent.train_steps

        while not terminated:
            action = trained_agent.select_action(
                state, mask, training=True
            )
            next_state, reward, terminated, _ = env.step(action)
            next_mask = env.action_mask()
            trained_agent.remember(
                state, action, reward, next_state, terminated, next_mask
            )
            loss = trained_agent.train_step()
            if loss is not None:
                episode_losses.append(loss)
            total_reward += reward
            steps += 1
            state = next_state
            mask = next_mask

        trained_agent.decay_epsilon()
        result.episodes.append(
            _episode_metrics(
                episode=episode_index,
                env=env,
                total_reward=total_reward,
                steps=steps,
                epsilon=episode_epsilon,
                losses=episode_losses,
                train_steps=trained_agent.train_steps - start_train_steps,
            )
        )

    result.final_epsilon = trained_agent.epsilon
    return result


def run_dqn_inference_episode(
    env: TaxiFleetEnv, agent: DQNAgent
) -> DQNEpisodeMetrics:
    """Run one greedy episode with a trained agent (no learning updates).

    The agent's parameters, target network, epsilon and replay buffer are
    never modified; only greedy actions are used.
    """
    if agent.state_size != env.state_size:
        raise ValueError(
            f"Agent expects {agent.state_size} state features but the "
            f"environment provides {env.state_size}"
        )
    state, _ = env.reset()
    mask = env.action_mask()
    terminated = False
    total_reward = 0.0
    steps = 0
    while not terminated:
        action = agent.select_action(state, mask, training=False)
        state, reward, terminated, _ = env.step(action)
        mask = env.action_mask()
        total_reward += reward
        steps += 1
    return _episode_metrics(
        episode=-1,
        env=env,
        total_reward=total_reward,
        steps=steps,
        epsilon=agent.epsilon,
        losses=[],
        train_steps=0,
    )


def save_dqn_training_result(
    result: DQNTrainingResult, path: str
) -> None:
    """Persist the trained agent plus training metrics to a checkpoint."""
    result.agent.save(
        path,
        metadata={
            "training_episodes": len(result.episodes),
            "average_reward": result.average_reward(),
            "average_loss": result.average_loss(),
            "metrics": [asdict(episode) for episode in result.episodes],
        },
    )
