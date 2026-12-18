"""Tests for Phase 5: Q-Learning agent, training and inference."""

import json

import pytest

from agents.q_learning_agent import (
    QLearningAgent,
    default_model_path,
)
from config import NUM_ZONES
from environment.actions import NUM_ACTIONS
from environment.taxi_env import TaxiFleetEnv


def make_env(**kwargs) -> TaxiFleetEnv:
    """Small deterministic environment for fast training tests."""
    kwargs.setdefault("arrival_rate_per_min", 0.5)
    kwargs.setdefault("enable_traffic", False)
    kwargs.setdefault("seed", 42)
    kwargs.setdefault("episode_duration_min", 30.0)
    return TaxiFleetEnv(**kwargs)


@pytest.fixture
def env() -> TaxiFleetEnv:
    return make_env()


class TestQTableAndSelection:
    def test_initial_table_is_empty(self) -> None:
        agent = QLearningAgent(seed=1)
        assert agent.q_table == {}
        assert len(agent._get_row((1, 2, 3))) == NUM_ACTIONS
        assert all(value == 0.0 for value in agent._get_row((1, 2, 3)))

    def test_state_validation(self) -> None:
        agent = QLearningAgent(seed=1)
        with pytest.raises(ValueError):
            agent._get_row([1, 2, 3])  # not a tuple
        with pytest.raises(ValueError):
            agent._get_row((1, -1))  # negative component
        agent._get_row((1, 2))
        with pytest.raises(ValueError):
            agent._get_row((1, 2, 3))  # inconsistent length

    def test_masked_selection_never_picks_infeasible(self) -> None:
        agent = QLearningAgent(seed=2, epsilon_start=1.0)
        state = (0, 1, 2, 0, 0)
        mask = [False] * NUM_ACTIONS
        mask[0] = True
        mask[17] = True
        picked = {agent.select_action(state, mask, training=True) for _ in range(200)}
        assert picked <= {0, 17}

    def test_exploitation_picks_argmax_within_mask(self) -> None:
        agent = QLearningAgent(seed=3)
        state = (1, 1, 1, 1, 1)
        row = agent._get_row(state)
        row[3] = 5.0
        row[9] = 7.0
        mask = [True] * NUM_ACTIONS
        mask[9] = False  # best value masked out
        picks = {agent.select_action(state, mask, training=False) for _ in range(50)}
        assert picks == {3}

    def test_exploration_respects_custom_epsilon(self) -> None:
        agent = QLearningAgent(seed=4)
        state = (2, 2, 2, 2, 2)
        row = agent._get_row(state)
        row[0] = 10.0
        mask = [True] * NUM_ACTIONS
        # With epsilon=0 the greedy action must always win.
        picks = [
            agent.select_action(state, mask, training=True, epsilon=0.0)
            for _ in range(50)
        ]
        assert set(picks) == {0}

    def test_tie_breaking_is_seeded(self) -> None:
        agent_a = QLearningAgent(seed=5)
        agent_b = QLearningAgent(seed=5)
        state = (3, 3, 3, 3, 3)
        mask = [True] * NUM_ACTIONS
        seq_a = [agent_a.select_action(state, mask, training=False) for _ in range(10)]
        seq_b = [agent_b.select_action(state, mask, training=False) for _ in range(10)]
        assert seq_a == seq_b

    def test_empty_mask_raises(self) -> None:
        agent = QLearningAgent(seed=1)
        with pytest.raises(ValueError):
            agent.select_action((1,), [False] * NUM_ACTIONS)

    def test_bad_mask_length_raises(self) -> None:
        agent = QLearningAgent(seed=1)
        with pytest.raises(ValueError):
            agent.select_action((1,), [True])


class TestQLearningUpdate:
    def test_update_non_terminal(self) -> None:
        agent = QLearningAgent(
            learning_rate=0.5, discount_factor=0.9, seed=1
        )
        state = (1, 1, 1, 1, 1)
        next_state = (2, 2, 2, 2, 2)
        agent._get_row(next_state)[5] = 4.0  # only feasible next action value
        mask = [False] * NUM_ACTIONS
        mask[5] = True
        agent.learn(state, 3, reward=2.0, next_state=next_state,
                    terminated=False, next_mask=mask)
        expected = 0.5 * (2.0 + 0.9 * 4.0 - 0.0)
        assert agent._get_row(state)[3] == pytest.approx(expected)

    def test_update_terminal_uses_immediate_reward(self) -> None:
        agent = QLearningAgent(
            learning_rate=0.5, discount_factor=0.9, seed=1
        )
        state = (1, 1, 1, 1, 1)
        next_state = (2, 2, 2, 2, 2)
        agent._get_row(next_state)[5] = 100.0  # must be ignored when terminal
        agent.learn(state, 0, reward=7.0, next_state=next_state,
                    terminated=True, next_mask=[True] * NUM_ACTIONS)
        assert agent._get_row(state)[0] == pytest.approx(0.5 * 7.0)

    def test_update_masks_next_state_actions(self) -> None:
        agent = QLearningAgent(
            learning_rate=1.0, discount_factor=1.0, seed=1
        )
        state = (1, 1, 1, 1, 1)
        next_state = (2, 2, 2, 2, 2)
        row = agent._get_row(next_state)
        row[2] = 50.0
        row[6] = 1.0
        next_mask = [True] * NUM_ACTIONS
        next_mask[2] = False  # high value masked; target uses action 6
        agent.learn(state, 4, reward=0.0, next_state=next_state,
                    terminated=False, next_mask=next_mask)
        assert agent._get_row(state)[4] == pytest.approx(1.0)

    def test_epsilon_decay_and_floor(self) -> None:
        agent = QLearningAgent(
            epsilon_start=0.5, epsilon_decay=0.5, epsilon_min=0.2, seed=1
        )
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.25)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.2)  # floor


class TestPersistence:
    def test_save_load_roundtrip(self, tmp_path) -> None:
        agent = QLearningAgent(seed=9)
        agent._get_row((1, 2, 3, 4, 5))[3] = 1.5
        agent._get_row((5, 4, 3, 2, 1))[7] = -2.25
        path = tmp_path / "model.json"
        agent.save(path, metadata={"training_episodes": 3})
        loaded = QLearningAgent.load(path, seed=10)
        assert loaded.q_table == agent.q_table
        assert loaded.state_length == 5
        assert loaded.learning_rate == agent.learning_rate
        assert loaded.discount_factor == agent.discount_factor
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["algorithm"] == "q_learning"
        assert data["metadata"]["training_episodes"] == 3
        assert data["num_actions"] == NUM_ACTIONS

    def test_save_untrained_raises(self, tmp_path) -> None:
        agent = QLearningAgent(seed=1)
        with pytest.raises(ValueError):
            agent.save(tmp_path / "empty.json")

    def test_load_rejects_wrong_action_count(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({
            "algorithm": "q_learning",
            "format_version": 1,
            "num_actions": 5,
            "state_length": 2,
            "hyperparameters": {},
            "q_table": {"1|2": [0.0] * 5},
        }), encoding="utf-8")
        with pytest.raises(ValueError):
            QLearningAgent.load(path)

    def test_load_rejects_inconsistent_state_lengths(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({
            "algorithm": "q_learning",
            "format_version": 1,
            "num_actions": NUM_ACTIONS,
            "state_length": 3,
            "hyperparameters": {},
            "q_table": {"1|2": [0.0] * NUM_ACTIONS},
        }), encoding="utf-8")
        with pytest.raises(ValueError):
            QLearningAgent.load(path)

    def test_load_rejects_unknown_algorithm(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"algorithm": "dqn"}), encoding="utf-8")
        with pytest.raises(ValueError):
            QLearningAgent.load(path)

    def test_default_model_path(self) -> None:
        assert default_model_path(7, 100).endswith(
            "models/q_learning/q_learning_seed7_ep100.json"
        )
        assert "random" in default_model_path(None, 5)


class TestDiscretisedStateCompatibility:
    def test_discrete_state_fits_q_table(self, env: TaxiFleetEnv) -> None:
        env.reset()
        discrete = env.discretise_state()
        assert isinstance(discrete, tuple)
        assert len(discrete) == 5
        agent = QLearningAgent(seed=1)
        row = agent._get_row(discrete)
        assert len(row) == NUM_ACTIONS

    def test_discrete_state_components_meaningful(self, env: TaxiFleetEnv) -> None:
        env.reset()
        discrete = env.discretise_state()
        idle_total, waiting_total, hot_zone, busy_bucket, urgency_bucket = discrete
        assert 0 <= idle_total <= 10
        assert waiting_total == 0  # no requests at reset
        assert hot_zone == NUM_ZONES  # no demand anywhere
        assert busy_bucket == 0
        assert urgency_bucket == 0


class TestTraining:
    def test_short_training_run(self, env: TaxiFleetEnv) -> None:
        from training.q_learning_trainer import train_q_learning

        result = train_q_learning(env, num_episodes=3, seed=11)
        assert len(result.episodes) == 3
        assert result.episodes[0].steps == 30  # episode duration / interval
        assert all(isinstance(m.total_reward, float) for m in result.episodes)
        assert result.final_epsilon == pytest.approx(
            max(0.05, 1.0 * 0.995**3)
        )
        assert len(result.rewards) == 3
        assert result.average_reward() is not None
        assert len(result.moving_average(window=2)) == 3

    def test_moving_average_values(self) -> None:
        from training.q_learning_trainer import TrainingResult

        result = TrainingResult(agent=QLearningAgent(seed=1))
        result.episodes = [
            type("M", (), {"total_reward": r})() for r in [1.0, 2.0, 3.0, 4.0]
        ]
        averages = result.moving_average(window=2)
        assert averages == pytest.approx([1.0, 1.5, 2.5, 3.5])

    def test_training_reproducible(self) -> None:
        from training.q_learning_trainer import train_q_learning

        env_a = make_env(seed=5)
        env_b = make_env(seed=5)
        result_a = train_q_learning(env_a, num_episodes=2, seed=123)
        result_b = train_q_learning(env_b, num_episodes=2, seed=123)
        assert result_a.rewards == pytest.approx(result_b.rewards)
        assert result_a.episodes[0].completed_trips == (
            result_b.episodes[0].completed_trips
        )

    def test_q_table_stays_compact(self, env: TaxiFleetEnv) -> None:
        from training.q_learning_trainer import train_q_learning

        result = train_q_learning(env, num_episodes=2, seed=3)
        assert len(result.agent.q_table) < 200

    def test_invalid_episode_count(self, env: TaxiFleetEnv) -> None:
        from training.q_learning_trainer import train_q_learning

        with pytest.raises(ValueError):
            train_q_learning(env, num_episodes=0)


class TestInference:
    def test_saved_model_infers_without_updates(self, env: TaxiFleetEnv, tmp_path) -> None:
        from training.q_learning_trainer import (
            run_inference_episode,
            save_training_result,
            train_q_learning,
        )

        result = train_q_learning(env, num_episodes=2, seed=21)
        path = tmp_path / "model.json"
        save_training_result(result, str(path))

        agent_before = QLearningAgent.load(path)
        snapshot = {
            state: list(values) for state, values in agent_before.q_table.items()
        }
        inference_metrics = run_inference_episode(env, agent_before)
        assert len(agent_before.q_table) == len(snapshot)
        for state, values in snapshot.items():
            assert agent_before.q_table[state] == values

        assert inference_metrics.steps > 0
        assert isinstance(inference_metrics.total_reward, float)

    def test_inference_is_deterministic_for_fixed_policy(self) -> None:
        from training.q_learning_trainer import run_inference_episode

        # Same environment seed and same agent seed -> identical episodes.
        env_a = make_env(seed=42)
        env_b = make_env(seed=42)
        metrics_a = run_inference_episode(env_a, QLearningAgent(seed=31))
        metrics_b = run_inference_episode(env_b, QLearningAgent(seed=31))
        assert metrics_a.total_reward == pytest.approx(metrics_b.total_reward)
        assert metrics_a.steps == metrics_b.steps

    def test_training_result_summary_dict(self, env: TaxiFleetEnv) -> None:
        from training.q_learning_trainer import train_q_learning

        result = train_q_learning(env, num_episodes=1, seed=8)
        summary = result.summary_dict()
        assert summary["episodes"][0]["episode"] == 0
        assert summary["q_table_states"] == len(result.agent.q_table)
