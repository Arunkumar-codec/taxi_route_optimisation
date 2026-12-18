"""Tests for Phase 7: application support, rendering and Streamlit smoke.

The support modules are UI-independent and are tested directly. One smoke
test executes the real Streamlit script headlessly through AppTest.
"""

import csv
import io
import random

import pytest

from application.rendering import legend_html, render_city_svg
from application.simulation_runner import (
    DQN_POLICY,
    METRIC_FIELDS,
    NEAREST_POLICY,
    ORIGINAL_VARIANT,
    Q_LEARNING_POLICY,
    RANDOM_POLICY,
    REFINED_VARIANT,
    VARIANTS,
    CHECKPOINT_VARIANTS,
    EpisodeResult,
    Scenario,
    advance_live,
    aggregate_csv,
    aggregate_results,
    baseline_action,
    checkpoint_info,
    checkpoint_path,
    episode_as_dict,
    live_summary,
    request_rows,
    results_csv,
    run_episode,
    taxi_rows,
)
from environment.actions import DISPATCH_ACTION, NUM_ACTIONS, WAIT_ACTION
from simulation.entities import PassengerRequest


def make_scenario(**kwargs) -> Scenario:
    kwargs.setdefault("seed", 7)
    kwargs.setdefault("arrival_rate_per_min", 0.5)
    kwargs.setdefault("traffic", False)
    kwargs.setdefault("episode_duration_min", 10.0)
    return Scenario(**kwargs)


def inject_request(env, pickup: int = 1, destination: int = 2):
    sim = env.simulator
    request = PassengerRequest(
        request_id=sim._next_request_id,
        pickup_node=pickup,
        destination_node=destination,
        request_time=0.0,
    )
    sim._next_request_id += 1
    sim.requests.append(request)
    return request


def sample_result(policy: str, seed: int = 1, reward: float = -5.0) -> EpisodeResult:
    return EpisodeResult(
        policy=policy,
        seed=seed,
        steps=10,
        total_reward=reward,
        total_requests=4,
        completed_trips=2,
        cancelled_requests=1,
        pending_requests=1,
        average_waiting_time_min=3.0,
        average_journey_time_min=6.0,
        fleet_total_distance_km=4.0,
        fleet_empty_distance_km=1.5,
        fleet_occupied_distance_km=2.5,
        fleet_utilisation=0.625,
        operating_cost=2.0,
        action_counts=[1] + [0] * (NUM_ACTIONS - 1),
        decisions=["t=00.0  wait"],
    )


class TestScenarioAndBaselines:
    def test_scenario_builds_configured_environment(self) -> None:
        scenario = make_scenario(
            seed=11, arrival_rate_per_min=0.3, traffic=True,
            episode_duration_min=30.0,
        )
        env = scenario.make_env()
        env.reset()
        assert env.base_seed == 11
        assert env.arrival_rate_per_min == pytest.approx(0.3)
        assert env.enable_traffic is True
        assert env.episode_duration_min == pytest.approx(30.0)
        assert env.decision_interval_min == pytest.approx(1.0)
        assert env.state_size == 35

    def test_nearest_dispatches_when_feasible(self) -> None:
        env = make_scenario(arrival_rate_per_min=0.0).make_env()
        env.reset()
        assert baseline_action(env, NEAREST_POLICY, random.Random(0)) == (
            WAIT_ACTION
        )
        inject_request(env)
        assert baseline_action(env, NEAREST_POLICY, random.Random(0)) == (
            DISPATCH_ACTION
        )

    def test_random_action_is_feasible_and_reproducible(self) -> None:
        env = make_scenario(arrival_rate_per_min=0.0).make_env()
        env.reset()
        inject_request(env)
        first = [
            baseline_action(env, RANDOM_POLICY, random.Random(5))
            for _ in range(20)
        ]
        second = [
            baseline_action(env, RANDOM_POLICY, random.Random(5))
            for _ in range(20)
        ]
        assert first == second
        mask = env.action_mask()
        assert all(mask[action] for action in first)

    def test_unknown_policy_raises(self) -> None:
        env = make_scenario().make_env()
        env.reset()
        with pytest.raises(ValueError):
            baseline_action(env, "Unknown", random.Random(0))


class TestEpisodeRunner:
    def test_nearest_episode_reports_actual_metrics(self) -> None:
        scenario = make_scenario(seed=3, episode_duration_min=20.0, traffic=True)
        result = run_episode(NEAREST_POLICY, scenario)
        assert result.steps == 20
        assert len(result.decisions) == 20
        assert sum(result.action_counts) == 20
        assert result.total_requests == (
            result.completed_trips
            + result.cancelled_requests
            + result.pending_requests
        )
        assert 0.0 <= result.fleet_utilisation <= 1.0
        assert result.model_unchanged is None
        assert set(result.taxi_status_counts) == {
            "idle",
            "to_pickup",
            "occupied",
            "repositioning",
        }

    def test_random_episode_is_reproducible(self) -> None:
        scenario = make_scenario(seed=9, episode_duration_min=15.0, traffic=True)
        first = run_episode(RANDOM_POLICY, scenario)
        second = run_episode(RANDOM_POLICY, scenario)
        assert first.total_reward == pytest.approx(second.total_reward)
        assert first.decisions == second.decisions
        assert first.action_counts == second.action_counts
        assert first.completed_trips == second.completed_trips

    def test_q_learning_episode_matches_existing_inference(self) -> None:
        from agents.q_learning_agent import QLearningAgent
        from training.q_learning_trainer import run_inference_episode

        scenario = make_scenario(seed=5, episode_duration_min=20.0, traffic=True)
        path = checkpoint_path(Q_LEARNING_POLICY, ORIGINAL_VARIANT)
        result = run_episode(
            Q_LEARNING_POLICY, scenario, checkpoint=path,
            variant=ORIGINAL_VARIANT,
        )
        env = scenario.make_env()
        agent = QLearningAgent.load(str(path), seed=scenario.seed)
        expected = run_inference_episode(env, agent)
        assert result.total_reward == pytest.approx(expected.total_reward)
        assert result.completed_trips == expected.completed_trips
        assert result.cancelled_requests == expected.cancelled_requests
        assert result.model_unchanged is True
        assert result.checkpoint == path.name

    def test_dqn_episode_matches_existing_inference(self) -> None:
        pytest.importorskip("torch")
        from agents.dqn_agent import DQNAgent
        from training.dqn_trainer import run_dqn_inference_episode

        scenario = make_scenario(seed=5, episode_duration_min=20.0, traffic=True)
        path = checkpoint_path(DQN_POLICY, REFINED_VARIANT)
        result = run_episode(
            DQN_POLICY, scenario, checkpoint=path,
            variant=REFINED_VARIANT,
        )
        env = scenario.make_env()
        agent = DQNAgent.load(
            str(path), state_size=env.state_size, seed=scenario.seed
        )
        expected = run_dqn_inference_episode(env, agent)
        assert result.total_reward == pytest.approx(expected.total_reward)
        assert result.completed_trips == expected.completed_trips
        assert result.model_unchanged is True

    def test_model_policy_requires_checkpoint(self) -> None:
        with pytest.raises(ValueError):
            run_episode(Q_LEARNING_POLICY, make_scenario())


class TestCheckpoints:
    def test_all_named_checkpoints_exist_and_are_distinct(self) -> None:
        paths = [
            checkpoint_path(algorithm, variant)
            for algorithm, variant in CHECKPOINT_VARIANTS
        ]
        assert len(paths) == 4
        assert len({path.resolve() for path in paths}) == 4
        assert all(path.exists() for path in paths)
        assert {path.name for path in paths} == {
            "q_learning_seed123_ep60.json",
            "q_learning_refined_seed123.json",
            "dqn_seed123_ep60.pt",
            "dqn_refined_seed123.pt",
        }

    def test_q_learning_metadata(self) -> None:
        info = checkpoint_info(Q_LEARNING_POLICY, REFINED_VARIANT)
        assert info["exists"] is True
        assert info["algorithm"] == Q_LEARNING_POLICY
        assert info["variant"] == REFINED_VARIANT
        assert info["q_table_states"] > 0
        assert info["training_episodes"] == 60

    def test_dqn_metadata(self) -> None:
        pytest.importorskip("torch")
        info = checkpoint_info(DQN_POLICY, REFINED_VARIANT)
        assert info["exists"] is True
        assert info["architecture"] == [64, 64]
        assert info["training_episodes"] == 60
        assert info["size_bytes"] > 0

    def test_unknown_checkpoint_raises(self) -> None:
        with pytest.raises(ValueError):
            checkpoint_path("Unknown", ORIGINAL_VARIANT)


class TestAggregationAndCsv:
    def test_aggregate_means_per_policy(self) -> None:
        results = [
            sample_result(NEAREST_POLICY, seed=1, reward=-4.0),
            sample_result(NEAREST_POLICY, seed=2, reward=-6.0),
            sample_result(RANDOM_POLICY, seed=1, reward=-10.0),
        ]
        rows = aggregate_results(results)
        assert [row["policy"] for row in rows] == [
            RANDOM_POLICY,
            NEAREST_POLICY,
        ]
        nearest = rows[1]
        assert nearest["episodes"] == 2
        assert nearest["seeds"] == "1,2"
        assert nearest["total_reward"] == pytest.approx(-5.0)
        assert nearest["completed_trips"] == pytest.approx(2.0)
        assert nearest["fleet_utilisation"] == pytest.approx(0.625)

    def test_results_csv_has_metrics_and_no_decision_log(self) -> None:
        text = results_csv([sample_result(NEAREST_POLICY)])
        rows = list(csv.DictReader(io.StringIO(text)))
        assert len(rows) == 1
        for field in ("policy", "seed", "steps", *METRIC_FIELDS):
            assert field in rows[0]
        assert "decisions" not in rows[0]
        assert rows[0]["policy"] == NEAREST_POLICY
        assert float(rows[0]["total_reward"]) == pytest.approx(-5.0)

    def test_aggregate_csv_columns(self) -> None:
        rows = aggregate_results([sample_result(NEAREST_POLICY)])
        parsed = list(csv.DictReader(io.StringIO(aggregate_csv(rows))))
        assert parsed[0]["policy"] == NEAREST_POLICY
        assert parsed[0]["episodes"] == "1"
        assert "average_waiting_time_min" in parsed[0]

    def test_episode_as_dict_removes_large_lists(self) -> None:
        data = episode_as_dict(sample_result(NEAREST_POLICY))
        assert "decisions" not in data
        assert "action_counts" not in data
        assert data["policy"] == NEAREST_POLICY


class TestLiveSimulation:
    def test_advance_live_steps_and_terminates(self) -> None:
        scenario = make_scenario(episode_duration_min=5.0)
        env = scenario.make_env()
        env.reset()
        rng = random.Random(1)
        events = advance_live(env, NEAREST_POLICY, rng, 3)
        assert len(events) == 3
        assert env.simulator.current_time == pytest.approx(3.0)
        events = advance_live(env, NEAREST_POLICY, rng, 10)
        assert len(events) == 2
        assert events[-1]["terminated"] is True
        assert advance_live(env, NEAREST_POLICY, rng, 3) == []

    def test_advance_live_rejects_model_policy(self) -> None:
        env = make_scenario().make_env()
        env.reset()
        with pytest.raises(ValueError):
            advance_live(env, Q_LEARNING_POLICY, random.Random(0), 1)

    def test_live_summary_and_tables(self) -> None:
        env = make_scenario(arrival_rate_per_min=0.5).make_env()
        env.reset()
        advance_live(env, NEAREST_POLICY, random.Random(2), 10)
        summary = live_summary(env)
        assert summary["current_time"] == pytest.approx(10.0)
        assert summary["total_requests"] >= 1
        taxis = taxi_rows(env)
        assert len(taxis) == 10
        assert {"taxi", "status", "node", "zone"} <= set(taxis[0])
        requests = request_rows(env)
        if requests:
            assert {"request", "status", "pickup", "destination"} <= set(
                requests[0]
            )


class TestRendering:
    def test_svg_contains_grid_routes_requests_and_taxis(self) -> None:
        env = make_scenario(arrival_rate_per_min=0.0).make_env()
        env.reset()
        inject_request(env)
        env.step(DISPATCH_ACTION)
        svg = render_city_svg(env)
        assert svg.startswith("<svg")
        assert svg.endswith("</svg>")
        assert "Taxi 0" in svg
        assert "polyline" in svg  # taxi route to the pickup
        assert "Request 1" in svg
        assert "#ff9f1c" in svg  # to_pickup taxi colour

    def test_svg_changes_after_actual_transition(self) -> None:
        env = make_scenario(arrival_rate_per_min=0.0).make_env()
        env.reset()
        inject_request(env, pickup=5, destination=6)
        env.step(DISPATCH_ACTION)
        before = render_city_svg(env)
        env.step(WAIT_ACTION)
        after = render_city_svg(env)
        assert before != after

    def test_legend_lists_colours_and_requests(self) -> None:
        html = legend_html()
        assert "Idle" in html
        assert "Occupied" in html
        assert "Low" in html
        assert "Waiting request" in html
        assert "Assigned request" in html


class TestStreamlitApp:
    def test_app_runs_and_all_sections_render(self) -> None:
        pytest.importorskip("streamlit")
        from pathlib import Path

        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=60)
        app.run()
        assert not app.exception
        sections = [
            "2. RL Training",
            "3. Live Fleet Simulation",
            "4. Trained Model Inference",
            "5. Evaluation and Reports",
        ]
        for section in sections:
            app.sidebar.radio[0].set_value(section).run()
            assert not app.exception, section
