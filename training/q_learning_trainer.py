"""Q-Learning training, metrics and inference.

Trains a :class:`~agents.q_learning_agent.QLearningAgent` on the existing
:class:`~environment.taxi_env.TaxiFleetEnv`:

- one agent action per environment decision interval;
- state = ``env.discretise_state()`` (compact discrete tuple);
- masked epsilon-greedy selection during training, pure greedy at
  inference;
- per-episode reward and fleet metrics (completed trips, cancellations,
  average waiting/journey times) recorded with the episode's epsilon;
- average reward and moving-average helpers over the episode history;
- reproducible episodes when the environment is seeded.

Inference never modifies the Q-table: it only calls the greedy policy.
"""

from dataclasses import asdict, dataclass, field

from config import TRAINING_MOVING_AVERAGE_WINDOW

from agents.q_learning_agent import QLearningAgent
from environment.taxi_env import TaxiFleetEnv


@dataclass
class EpisodeMetrics:
    """Metrics recorded for one training/inference episode."""

    episode: int
    total_reward: float
    steps: int
    completed_trips: int
    cancelled_requests: int
    average_waiting_time_min: float | None
    average_journey_time_min: float | None
    epsilon: float
    fleet_utilisation: float = 0.0


@dataclass
class TrainingResult:
    """Outcome of a Q-Learning training run."""

    agent: QLearningAgent
    episodes: list[EpisodeMetrics] = field(default_factory=list)
    final_epsilon: float = 0.0

    @property
    def rewards(self) -> list[float]:
        return [episode.total_reward for episode in self.episodes]

    def average_reward(self, last_n: int | None = None) -> float | None:
        """Mean episode reward over the whole run or its last ``last_n``
        episodes."""
        rewards = self.rewards if last_n is None else self.rewards[-last_n:]
        if not rewards:
            return None
        return sum(rewards) / len(rewards)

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
            "q_table_states": len(self.agent.q_table),
            "hyperparameters": {
                "learning_rate": self.agent.learning_rate,
                "discount_factor": self.agent.discount_factor,
                "epsilon_start": self.agent.epsilon,
                "epsilon_min": self.agent.epsilon_min,
                "epsilon_decay": self.agent.epsilon_decay,
            },
        }


def train_q_learning(
    env: TaxiFleetEnv,
    num_episodes: int,
    agent: QLearningAgent | None = None,
    seed: int | None = None,
) -> TrainingResult:
    """Train a Q-Learning agent on the environment.

    Episodes use the environment's own seeded reset scheme, so the same
    environment seed reproduces the same episode streams.
    """
    if num_episodes < 1:
        raise ValueError(
            f"num_episodes must be at least 1, got {num_episodes}"
        )
    trained_agent = agent or QLearningAgent(seed=seed)
    result = TrainingResult(agent=trained_agent)

    for episode_index in range(num_episodes):
        _, _ = env.reset()
        state = env.discretise_state()
        mask = env.action_mask()
        terminated = False
        total_reward = 0.0
        steps = 0
        episode_epsilon = trained_agent.epsilon
        while not terminated:
            action = trained_agent.select_action(state, mask, training=True)
            next_state, reward, terminated, _ = env.step(action)
            next_state_discrete = (
                None if terminated else env.discretise_state()
            )
            next_mask = env.action_mask()
            trained_agent.learn(
                state,
                action,
                reward,
                next_state_discrete,  # ignored by learn() when terminated
                terminated,
                next_mask,
            )
            total_reward += reward
            steps += 1
            if not terminated:
                state = next_state_discrete
            mask = next_mask
        trained_agent.decay_epsilon()
        simulator = env.simulator
        summary = simulator.summary()
        completed = [
            r
            for r in simulator.requests
            if r.status.value == "completed"
        ]
        waiting_times = [
            r.waiting_time_min
            for r in completed
            if r.waiting_time_min is not None
        ]
        journey_times = [
            r.journey_time_min
            for r in completed
            if r.journey_time_min is not None
        ]
        result.episodes.append(
            EpisodeMetrics(
                episode=episode_index,
                total_reward=total_reward,
                steps=steps,
                completed_trips=summary.completed_trips,
                cancelled_requests=summary.cancelled_requests,
                average_waiting_time_min=(
                    sum(waiting_times) / len(waiting_times)
                    if waiting_times
                    else None
                ),
                average_journey_time_min=(
                    sum(journey_times) / len(journey_times)
                    if journey_times
                    else None
                ),
                epsilon=episode_epsilon,
                fleet_utilisation=summary.fleet_utilisation,
            )
        )
    result.final_epsilon = trained_agent.epsilon
    return result


def run_inference_episode(
    env: TaxiFleetEnv, agent: QLearningAgent
) -> EpisodeMetrics:
    """Run one greedy episode with a trained agent (no learning updates).

    The agent's Q-table is never modified; only greedy actions are used.
    """
    env.reset()
    state = env.discretise_state()
    mask = env.action_mask()
    terminated = False
    total_reward = 0.0
    steps = 0
    while not terminated:
        action = agent.select_action(state, mask, training=False)
        _, reward, terminated, _ = env.step(action)
        mask = env.action_mask()
        if not terminated:
            state = env.discretise_state()
        total_reward += reward
        steps += 1
    simulator = env.simulator
    summary = simulator.summary()
    completed = [
        r for r in simulator.requests if r.status.value == "completed"
    ]
    waiting_times = [
        r.waiting_time_min for r in completed if r.waiting_time_min is not None
    ]
    journey_times = [
        r.journey_time_min for r in completed if r.journey_time_min is not None
    ]
    return EpisodeMetrics(
        episode=-1,
        total_reward=total_reward,
        steps=steps,
        completed_trips=summary.completed_trips,
        cancelled_requests=summary.cancelled_requests,
        average_waiting_time_min=(
            sum(waiting_times) / len(waiting_times) if waiting_times else None
        ),
        average_journey_time_min=(
            sum(journey_times) / len(journey_times) if journey_times else None
        ),
        epsilon=agent.epsilon,
        fleet_utilisation=summary.fleet_utilisation,
    )


def save_training_result(result: TrainingResult, path: str) -> None:
    """Persist the trained agent plus training metrics to JSON."""
    result.agent.save(
        path,
        metadata={
            "training_episodes": len(result.episodes),
            "metrics": [
                {
                    "episode": m.episode,
                    "total_reward": m.total_reward,
                    "steps": m.steps,
                    "completed_trips": m.completed_trips,
                    "cancelled_requests": m.cancelled_requests,
                    "average_waiting_time_min": m.average_waiting_time_min,
                    "average_journey_time_min": m.average_journey_time_min,
                    "epsilon": m.epsilon,
                    "fleet_utilisation": m.fleet_utilisation,
                }
                for m in result.episodes
            ],
            "average_reward": result.average_reward(),
        },
    )
