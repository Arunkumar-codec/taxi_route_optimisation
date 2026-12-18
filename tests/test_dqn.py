"""Tests for Phase 6: DQN network, replay, agent, training and inference."""

import math
import random

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for DQN tests")

from agents.dqn_agent import (  # noqa: E402
    DEFAULT_STATE_SIZE,
    DQNAgent,
    QNetwork,
    ReplayBuffer,
    default_model_path,
)
from config import NUM_ZONES  # noqa: E402
from environment.actions import NUM_ACTIONS  # noqa: E402
from environment.taxi_env import TaxiFleetEnv  # noqa: E402

STATE_SIZE = 2 * NUM_ZONES + 3  # 35


def make_env(**kwargs) -> TaxiFleetEnv:
    """Small deterministic environment for fast training tests."""
    kwargs.setdefault("arrival_rate_per_min", 0.5)
    kwargs.setdefault("enable_traffic", False)
    kwargs.setdefault("seed", 42)
    kwargs.setdefault("episode_duration_min", 30.0)
    return TaxiFleetEnv(**kwargs)


def make_agent(**kwargs) -> DQNAgent:
    """Small fast DQN agent for tests."""
    kwargs.setdefault("state_size", STATE_SIZE)
    kwargs.setdefault("seed", 7)
    kwargs.setdefault("batch_size", 8)
    kwargs.setdefault("replay_capacity", 200)
    kwargs.setdefault("target_update_frequency", 2)
    return DQNAgent(**kwargs)


def zero_state() -> list[float]:
    return [0.0] * STATE_SIZE


def full_mask() -> list[bool]:
    return [True] * NUM_ACTIONS


def fill_buffer(agent: DQNAgent, count: int) -> None:
    """Push ``count`` finite dummy transitions into the replay buffer."""
    for index in range(count):
        value = (index % 5) / 4.0
        state = [value] * STATE_SIZE
        agent.remember(
            state,
            index % NUM_ACTIONS,
            float(index % 3),
            state,
            False,
            full_mask(),
        )


def snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().clone()
        for name, tensor in module.state_dict().items()
    }


def assert_same_weights(
    module: torch.nn.Module, reference: dict[str, torch.Tensor]
) -> None:
    current = module.state_dict()
    assert set(current) == set(reference)
    for name, tensor in current.items():
        assert torch.equal(tensor, reference[name]), name


def set_target_values(agent: DQNAgent, values: list[float]) -> None:
    """Force the target network to output exactly ``values``."""
    assert len(values) == NUM_ACTIONS
    with torch.no_grad():
        for parameter in agent.target_network.parameters():
            parameter.zero_()
        agent.target_network.network[-1].bias.copy_(
            torch.tensor(values, dtype=torch.float32)
        )


@pytest.fixture
def env() -> TaxiFleetEnv:
    return make_env()


class TestNetwork:
    def test_output_dimensions(self) -> None:
        network = QNetwork(state_size=STATE_SIZE, num_actions=NUM_ACTIONS)
        output = network(torch.zeros(5, STATE_SIZE))
        assert tuple(output.shape) == (5, NUM_ACTIONS)

    def test_default_dimensions_match_environment(self, env: TaxiFleetEnv) -> None:
        assert DEFAULT_STATE_SIZE == env.state_size == STATE_SIZE
        network = QNetwork()
        assert tuple(network(torch.zeros(1, STATE_SIZE)).shape) == (
            1,
            NUM_ACTIONS,
        )

    def test_custom_hidden_sizes(self) -> None:
        network = QNetwork(
            state_size=4, num_actions=3, hidden_sizes=(8, 5)
        )
        assert network.network[0].in_features == 4
        assert network.network[0].out_features == 8
        assert network.network[2].in_features == 8
        assert network.network[2].out_features == 5
        assert network.network[-1].out_features == 3
        assert tuple(network(torch.zeros(2, 4)).shape) == (2, 3)

    def test_invalid_dimensions_raise(self) -> None:
        with pytest.raises(ValueError):
            QNetwork(state_size=0)
        with pytest.raises(ValueError):
            QNetwork(num_actions=0)
        with pytest.raises(ValueError):
            QNetwork(state_size=4, hidden_sizes=())
        with pytest.raises(ValueError):
            QNetwork(state_size=4, hidden_sizes=(8, 0))

    def test_forward_and_backward_pass(self) -> None:
        network = QNetwork(state_size=STATE_SIZE, num_actions=NUM_ACTIONS)
        loss = network(torch.randn(3, STATE_SIZE)).pow(2).mean()
        loss.backward()
        assert all(
            parameter.grad is not None
            for parameter in network.parameters()
        )
        assert any(
            float(parameter.grad.abs().sum()) > 0
            for parameter in network.parameters()
        )

    def test_wrong_input_size_raises(self) -> None:
        network = QNetwork(state_size=STATE_SIZE, num_actions=NUM_ACTIONS)
        with pytest.raises(RuntimeError):
            network(torch.zeros(2, STATE_SIZE - 1))


class TestReplayBuffer:
    def test_invalid_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            ReplayBuffer(0)

    def test_push_and_length(self) -> None:
        buffer = ReplayBuffer(3)
        assert len(buffer) == 0
        fill_buffer_for_buffer(buffer, 2)
        assert len(buffer) == 2
        assert buffer.is_ready(2)
        assert not buffer.is_ready(3)

    def test_capacity_evicts_oldest(self) -> None:
        buffer = ReplayBuffer(3)
        fill_buffer_for_buffer(buffer, 5)
        assert len(buffer) == 3
        # Rewards of the five pushes were 0, 1, 2, 0, 1 -> keep last three.
        sampled = buffer.sample(3, random.Random(0))
        assert sorted(transition[2] for transition in sampled) == [
            0.0,
            1.0,
            2.0,
        ]

    def test_push_copies_inputs(self) -> None:
        buffer = ReplayBuffer(2)
        state = zero_state()
        mask = full_mask()
        buffer.push(state, 0, 1.0, state, False, mask)
        state[0] = 1.0
        mask[0] = False
        stored = buffer.sample(1, random.Random(0))[0]
        assert stored[0][0] == 0.0
        assert stored[3][0] == 0.0
        assert stored[5][0] is True

    def test_sample_size_and_reproducibility(self) -> None:
        buffer = ReplayBuffer(10)
        fill_buffer_for_buffer(buffer, 10)
        first = buffer.sample(4, random.Random(3))
        second = buffer.sample(4, random.Random(3))
        assert first == second
        assert len(first) == 4

    def test_sample_too_many_raises(self) -> None:
        buffer = ReplayBuffer(5)
        fill_buffer_for_buffer(buffer, 2)
        with pytest.raises(ValueError):
            buffer.sample(3, random.Random(0))
        with pytest.raises(ValueError):
            buffer.sample(0, random.Random(0))

    def test_clear(self) -> None:
        buffer = ReplayBuffer(5)
        fill_buffer_for_buffer(buffer, 3)
        buffer.clear()
        assert len(buffer) == 0


def fill_buffer_for_buffer(buffer: ReplayBuffer, count: int) -> None:
    for index in range(count):
        buffer.push(
            zero_state(),
            index % NUM_ACTIONS,
            float(index % 3),
            zero_state(),
            False,
            full_mask(),
        )


class TestActionSelection:
    def test_exploration_only_picks_feasible(self) -> None:
        agent = make_agent(epsilon_start=1.0)
        mask = [False] * NUM_ACTIONS
        mask[0] = True
        mask[17] = True
        picks = {
            agent.select_action(zero_state(), mask, training=True)
            for _ in range(200)
        }
        assert picks <= {0, 17}

    def test_greedy_respects_mask(self) -> None:
        agent = make_agent()
        with torch.no_grad():
            last_layer = agent.online_network.network[-1]
            last_layer.weight.zero_()
            last_layer.bias.zero_()
            last_layer.bias[9] = 100.0  # infeasible best action
            last_layer.bias[3] = 1.0
        mask = [False] * NUM_ACTIONS
        mask[3] = True
        mask[9] = False  # infeasible action has the highest Q-value
        mask[17] = True
        assert agent.select_action(zero_state(), mask, training=False) == 3

    def test_greedy_is_deterministic(self) -> None:
        agent = make_agent()
        mask = full_mask()
        picks = {
            agent.select_action(zero_state(), mask, training=False)
            for _ in range(20)
        }
        assert len(picks) == 1

    def test_q_values_masks_infeasible(self) -> None:
        agent = make_agent()
        mask = [False] * NUM_ACTIONS
        mask[4] = True
        values = agent.q_values(zero_state(), mask)
        assert values[4] != float("-inf")
        assert all(
            values[action] == float("-inf")
            for action in range(NUM_ACTIONS)
            if action != 4
        )

    def test_empty_and_wrong_length_masks_raise(self) -> None:
        agent = make_agent()
        with pytest.raises(ValueError):
            agent.select_action(
                zero_state(), [False] * NUM_ACTIONS, training=False
            )
        with pytest.raises(ValueError):
            agent.select_action(zero_state(), [True] * 5, training=False)

    def test_invalid_states_raise(self) -> None:
        agent = make_agent()
        with pytest.raises(ValueError):
            agent.select_action(
                [0.0] * (STATE_SIZE - 1), full_mask(), training=False
            )
        with pytest.raises(ValueError):
            agent.select_action(
                [float("nan")] * STATE_SIZE, full_mask(), training=False
            )
        with pytest.raises(ValueError):
            agent.select_action("not a state", full_mask(), training=False)

    def test_custom_epsilon_zero_is_greedy(self) -> None:
        agent = make_agent(epsilon_start=1.0)
        with torch.no_grad():
            agent.online_network.network[-1].weight.zero_()
            agent.online_network.network[-1].bias.zero_()
            agent.online_network.network[-1].bias[6] = 5.0
        picks = {
            agent.select_action(
                zero_state(), full_mask(), training=True, epsilon=0.0
            )
            for _ in range(20)
        }
        assert picks == {6}


class TestRemember:
    def test_remember_stores_copies(self) -> None:
        agent = make_agent()
        state = zero_state()
        agent.remember(state, 3, 1.0, state, False, full_mask())
        state[0] = 5.0
        stored = agent.replay_buffer.sample(1, random.Random(0))[0]
        assert stored[0][0] == 0.0
        assert stored[1] == 3

    def test_invalid_transitions_raise(self) -> None:
        agent = make_agent()
        with pytest.raises(ValueError):
            agent.remember(zero_state(), NUM_ACTIONS, 0.0, zero_state(),
                           False, full_mask())
        with pytest.raises(ValueError):
            agent.remember(zero_state(), True, 0.0, zero_state(),
                           False, full_mask())
        with pytest.raises(ValueError):
            agent.remember(zero_state(), 0, float("nan"), zero_state(),
                           False, full_mask())
        with pytest.raises(ValueError):
            agent.remember(zero_state(), 0, 0.0, [0.0] * 3, False,
                           full_mask())
        with pytest.raises(ValueError):
            agent.remember(zero_state(), 0, 0.0, zero_state(), False,
                           [True] * 3)
        with pytest.raises(ValueError):
            agent.remember(zero_state(), 0, 0.0, zero_state(), False,
                           [False] * NUM_ACTIONS)


class TestLearning:
    def test_train_step_waits_for_batch(self) -> None:
        agent = make_agent(batch_size=8)
        fill_buffer(agent, 7)
        assert agent.train_step() is None
        assert agent.train_steps == 0
        fill_buffer(agent, 1)
        loss = agent.train_step()
        assert loss is not None and math.isfinite(loss)
        assert agent.train_steps == 1

    def test_train_step_changes_online_weights(self) -> None:
        agent = make_agent()
        fill_buffer(agent, 16)
        before = snapshot(agent.online_network)
        agent.train_step()
        after = agent.online_network.state_dict()
        assert any(
            not torch.equal(after[name], reference)
            for name, reference in before.items()
        )

    def test_target_network_unchanged_before_frequency(self) -> None:
        agent = make_agent(target_update_frequency=10)
        fill_buffer(agent, 16)
        before = snapshot(agent.target_network)
        agent.train_step()
        assert_same_weights(agent.target_network, before)

    def test_target_network_syncs_at_frequency(self) -> None:
        agent = make_agent(target_update_frequency=2)
        fill_buffer(agent, 16)
        agent.train_step()
        assert agent.train_steps == 1
        agent.train_step()
        assert agent.train_steps == 2
        assert_same_weights(
            agent.target_network, snapshot(agent.online_network)
        )

    def test_terminal_target_uses_reward_only(self) -> None:
        agent = make_agent(discount_factor=0.5)
        set_target_values(agent, [10.0] * NUM_ACTIONS)
        targets = agent._compute_targets(
            torch.zeros(2, STATE_SIZE),
            torch.tensor([1.0, -2.0]),
            torch.tensor([True, True]),
            torch.ones(2, NUM_ACTIONS, dtype=torch.bool),
        )
        assert torch.allclose(targets, torch.tensor([1.0, -2.0]))

    def test_masked_next_action_is_ignored(self) -> None:
        agent = make_agent(discount_factor=0.5)
        values = [0.0] * NUM_ACTIONS
        values[0] = 100.0  # highest, but masked out
        values[1] = 2.0
        set_target_values(agent, values)
        next_masks = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool)
        next_masks[0, 1] = True
        targets = agent._compute_targets(
            torch.zeros(1, STATE_SIZE),
            torch.tensor([3.0]),
            torch.tensor([False]),
            next_masks,
        )
        assert targets[0].item() == pytest.approx(3.0 + 0.5 * 2.0)

    def test_mixed_terminal_batch_targets(self) -> None:
        agent = make_agent(discount_factor=0.5)
        values = [0.0] * NUM_ACTIONS
        values[0] = 4.0
        set_target_values(agent, values)
        next_masks = torch.zeros(2, NUM_ACTIONS, dtype=torch.bool)
        next_masks[:, 0] = True
        targets = agent._compute_targets(
            torch.zeros(2, STATE_SIZE),
            torch.tensor([1.0, 1.0]),
            torch.tensor([False, True]),
            next_masks,
        )
        assert targets[0].item() == pytest.approx(1.0 + 0.5 * 4.0)
        assert targets[1].item() == pytest.approx(1.0)

    def test_all_masked_next_state_raises(self) -> None:
        agent = make_agent()
        with pytest.raises(ValueError):
            agent._compute_targets(
                torch.zeros(1, STATE_SIZE),
                torch.tensor([0.0]),
                torch.tensor([False]),
                torch.zeros(1, NUM_ACTIONS, dtype=torch.bool),
            )

    def test_epsilon_decay_and_floor(self) -> None:
        agent = make_agent(
            epsilon_start=0.4, epsilon_decay=0.5, epsilon_min=0.1
        )
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.2)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.1)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.1)

    def test_invalid_hyperparameters_raise(self) -> None:
        with pytest.raises(ValueError):
            make_agent(state_size=0)
        with pytest.raises(ValueError):
            make_agent(learning_rate=0.0)
        with pytest.raises(ValueError):
            make_agent(discount_factor=1.5)
        with pytest.raises(ValueError):
            make_agent(epsilon_start=1.5)
        with pytest.raises(ValueError):
            make_agent(epsilon_start=0.1, epsilon_min=0.2)
        with pytest.raises(ValueError):
            make_agent(epsilon_decay=0.0)
        with pytest.raises(ValueError):
            make_agent(batch_size=0)
        with pytest.raises(ValueError):
            make_agent(batch_size=10, replay_capacity=5)
        with pytest.raises(ValueError):
            make_agent(target_update_frequency=0)
        with pytest.raises(ValueError):
            make_agent(hidden_sizes=())


class TestPersistence:
    def test_save_load_roundtrip(self, tmp_path) -> None:
        agent = make_agent(seed=5)
        fill_buffer(agent, 16)
        agent.train_step()
        agent.train_step()
        path = tmp_path / "dqn.pt"
        agent.save(path, metadata={"training_episodes": 2})

        loaded = DQNAgent.load(path, state_size=STATE_SIZE, seed=9)
        assert loaded.state_size == STATE_SIZE
        assert loaded.hidden_sizes == agent.hidden_sizes
        assert loaded.epsilon == pytest.approx(agent.epsilon)
        assert loaded.train_steps == agent.train_steps
        assert loaded.learning_rate == pytest.approx(agent.learning_rate)
        assert loaded.batch_size == agent.batch_size
        assert_same_weights(
            loaded.online_network, snapshot(agent.online_network)
        )
        assert_same_weights(
            loaded.target_network, snapshot(agent.target_network)
        )

        payload = torch.load(path, weights_only=True)
        assert payload["algorithm"] == "dqn"
        assert payload["num_actions"] == NUM_ACTIONS
        assert payload["metadata"]["training_episodes"] == 2

    def test_loaded_network_picks_same_greedy_actions(self, tmp_path) -> None:
        agent = make_agent(seed=11)
        path = tmp_path / "dqn.pt"
        agent.save(path)
        loaded = DQNAgent.load(path)
        states = [
            [index / (STATE_SIZE * 10)] * STATE_SIZE for index in range(5)
        ]
        for state in states:
            assert loaded.select_action(
                state, full_mask(), training=False
            ) == agent.select_action(state, full_mask(), training=False)

    def test_load_mismatched_state_size_raises(self, tmp_path) -> None:
        path = tmp_path / "dqn.pt"
        make_agent().save(path)
        with pytest.raises(ValueError):
            DQNAgent.load(path, state_size=STATE_SIZE - 1)

    def test_load_mismatched_action_count_raises(self, tmp_path) -> None:
        path = tmp_path / "dqn.pt"
        make_agent().save(path)
        with pytest.raises(ValueError):
            DQNAgent.load(path, num_actions=NUM_ACTIONS - 1)

    def test_load_rejects_unknown_algorithm(self, tmp_path) -> None:
        path = tmp_path / "wrong.pt"
        torch.save(
            {
                "algorithm": "q_learning",
                "format_version": 1,
                "state_size": STATE_SIZE,
                "num_actions": NUM_ACTIONS,
            },
            path,
        )
        with pytest.raises(ValueError):
            DQNAgent.load(path)

    def test_load_rejects_garbage_file(self, tmp_path) -> None:
        path = tmp_path / "garbage.pt"
        path.write_bytes(b"this is not a torch checkpoint")
        with pytest.raises(ValueError):
            DQNAgent.load(path)

    def test_load_rejects_missing_weights(self, tmp_path) -> None:
        path = tmp_path / "incomplete.pt"
        torch.save(
            {
                "algorithm": "dqn",
                "format_version": 1,
                "state_size": STATE_SIZE,
                "num_actions": NUM_ACTIONS,
                "hidden_sizes": [64, 64],
                "hyperparameters": {
                    "learning_rate": 1e-3,
                    "discount_factor": 0.95,
                    "epsilon_start": 1.0,
                    "epsilon_min": 0.05,
                    "epsilon_decay": 0.995,
                    "batch_size": 8,
                    "replay_capacity": 100,
                    "target_update_frequency": 2,
                },
            },
            path,
        )
        with pytest.raises(ValueError):
            DQNAgent.load(path)

    def test_load_rejects_missing_hyperparameters(self, tmp_path) -> None:
        path = tmp_path / "incomplete.pt"
        torch.save(
            {
                "algorithm": "dqn",
                "format_version": 1,
                "state_size": STATE_SIZE,
                "num_actions": NUM_ACTIONS,
                "hidden_sizes": [64, 64],
                "hyperparameters": {"learning_rate": 1e-3},
            },
            path,
        )
        with pytest.raises(ValueError):
            DQNAgent.load(path)

    def test_default_model_path(self) -> None:
        assert default_model_path(123, 60) == (
            "models/dqn/dqn_seed123_ep60.pt"
        )
        assert "random" in default_model_path(None, 5)


class TestInference:
    def test_greedy_selection_mutates_nothing(self) -> None:
        agent = make_agent()
        fill_buffer(agent, 16)
        agent.train_step()
        online_before = snapshot(agent.online_network)
        target_before = snapshot(agent.target_network)
        epsilon_before = agent.epsilon
        train_steps_before = agent.train_steps
        buffer_before = len(agent.replay_buffer)

        for _ in range(5):
            agent.select_action(
                zero_state(), full_mask(), training=False
            )

        assert agent.epsilon == epsilon_before
        assert agent.train_steps == train_steps_before
        assert len(agent.replay_buffer) == buffer_before
        assert_same_weights(agent.online_network, online_before)
        assert_same_weights(agent.target_network, target_before)

    def test_inference_episode_preserves_model(self, env: TaxiFleetEnv) -> None:
        from training.dqn_trainer import run_dqn_inference_episode

        agent = make_agent()
        online_before = snapshot(agent.online_network)
        target_before = snapshot(agent.target_network)
        metrics = run_dqn_inference_episode(env, agent)
        assert metrics.steps == 30
        assert metrics.episode == -1
        assert isinstance(metrics.total_reward, float)
        assert metrics.mean_loss is None
        assert metrics.train_steps == 0
        assert len(agent.replay_buffer) == 0
        assert agent.train_steps == 0
        assert_same_weights(agent.online_network, online_before)
        assert_same_weights(agent.target_network, target_before)

    def test_inference_rejects_mismatched_state_size(
        self, env: TaxiFleetEnv
    ) -> None:
        from training.dqn_trainer import run_dqn_inference_episode

        with pytest.raises(ValueError):
            run_dqn_inference_episode(env, make_agent(state_size=10))


class TestTraining:
    def test_short_training_run(self, env: TaxiFleetEnv) -> None:
        from training.dqn_trainer import train_dqn

        agent = make_agent(batch_size=8)
        result = train_dqn(env, num_episodes=2, agent=agent)
        assert len(result.episodes) == 2
        assert all(episode.steps == 30 for episode in result.episodes)
        assert result.episodes[0].mean_loss is not None
        assert result.average_loss() is not None
        assert result.average_reward() is not None
        assert len(result.moving_average(window=2)) == 2
        assert result.final_epsilon == pytest.approx(
            max(0.05, 1.0 * 0.995**2)
        )
        # 30 steps per episode, first update after batch_size transitions.
        assert agent.train_steps == 2 * 30 - (agent.batch_size - 1)
        assert result.episodes[0].train_steps == 30 - (agent.batch_size - 1)
        summary = result.summary_dict()
        assert summary["train_steps"] == agent.train_steps
        assert summary["episodes"][0]["episode"] == 0

    def test_training_is_reproducible(self) -> None:
        from training.dqn_trainer import train_dqn

        env_a = make_env(seed=5)
        env_b = make_env(seed=5)
        agent_a = make_agent(seed=123)
        agent_b = make_agent(seed=123)
        result_a = train_dqn(env_a, num_episodes=2, agent=agent_a)
        result_b = train_dqn(env_b, num_episodes=2, agent=agent_b)
        assert result_a.rewards == pytest.approx(result_b.rewards)
        assert [m.mean_loss for m in result_a.episodes] == pytest.approx(
            [m.mean_loss for m in result_b.episodes]
        )
        for a, b in zip(
            agent_a.online_network.parameters(),
            agent_b.online_network.parameters(),
        ):
            assert torch.equal(a, b)

    def test_invalid_episode_count(self, env: TaxiFleetEnv) -> None:
        from training.dqn_trainer import train_dqn

        with pytest.raises(ValueError):
            train_dqn(env, num_episodes=0)

    def test_training_rejects_mismatched_state_size(
        self, env: TaxiFleetEnv
    ) -> None:
        from training.dqn_trainer import train_dqn

        with pytest.raises(ValueError):
            train_dqn(env, num_episodes=1, agent=make_agent(state_size=10))
