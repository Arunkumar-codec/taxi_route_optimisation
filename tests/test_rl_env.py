"""Tests for Phase 4: the RL environment."""

import pytest

from config import NUM_ZONES
from routing.city_map import CityMap
from simulation.entities import PassengerRequest, RequestStatus, TaxiStatus
from environment.actions import (
    DISPATCH_ACTION,
    NUM_ACTIONS,
    REPOSITION_ACTION_START,
    WAIT_ACTION,
    action_to_zone,
    describe_action,
)
from environment.taxi_env import TaxiFleetEnv


@pytest.fixture
def city() -> CityMap:
    return CityMap()


def make_env(**kwargs) -> TaxiFleetEnv:
    """Deterministic environment defaults (no traffic for base-time tests)."""
    kwargs.setdefault("arrival_rate_per_min", 0.0)
    kwargs.setdefault("enable_traffic", False)
    kwargs.setdefault("seed", 42)
    return TaxiFleetEnv(**kwargs)


def inject_request(
    env: TaxiFleetEnv, pickup: int, destination: int, request_time: float = 0.0
) -> PassengerRequest:
    sim = env.simulator
    request = PassengerRequest(
        request_id=sim._next_request_id,
        pickup_node=pickup,
        destination_node=destination,
        request_time=request_time,
    )
    sim._next_request_id += 1
    sim.requests.append(request)
    return request


class TestActionDefinitions:
    def test_eighteen_actions(self) -> None:
        assert NUM_ACTIONS == 18
        assert DISPATCH_ACTION == 0
        assert WAIT_ACTION == 17
        assert REPOSITION_ACTION_START == 1

    def test_action_to_zone(self) -> None:
        assert action_to_zone(1) == 0
        assert action_to_zone(16) == 15
        assert action_to_zone(0) is None
        assert action_to_zone(17) is None

    def test_describe_action(self) -> None:
        assert "dispatch" in describe_action(0)
        assert describe_action(1) == "reposition eligible idle taxi toward zone 0"
        assert describe_action(16) == "reposition eligible idle taxi toward zone 15"
        assert describe_action(17) == "wait"
        with pytest.raises(ValueError):
            describe_action(99)


class TestResetAndState:
    def test_reset_returns_state_and_info(self, city: CityMap) -> None:
        env = make_env(city_map=city)
        state, info = env.reset()
        assert isinstance(state, list)
        assert len(state) == env.state_size == 2 * NUM_ZONES + 3 == 35
        assert all(0.0 <= value <= 1.0 for value in state)
        assert info["sim_time"] == 0.0
        assert env.simulator.current_time == 0.0

    def test_idle_taxis_per_zone_features(self, city: CityMap) -> None:
        # Default positions 0,10,...,90: zone 0 gets rows 0-2 (nodes 0,10,20),
        # so zone 0 holds 3 idle taxis and zone 4 holds 2.
        env = make_env(city_map=city)
        env.reset()
        state = env.state
        cap = 3
        assert state[0] == pytest.approx(min(3, cap) / cap)  # zone 0
        assert state[4] == pytest.approx(min(2, cap) / cap)  # zone 4

    def test_waiting_requests_per_zone_features(self, city: CityMap) -> None:
        env = make_env(city_map=city)
        env.reset()
        inject_request(env, pickup=0, destination=50)
        inject_request(env, pickup=1, destination=51)
        env.step(WAIT_ACTION)  # refresh the observation
        state = env.state
        # Both pickups (nodes 0 and 1) lie in zone 0.
        waiting_zone0 = state[NUM_ZONES]
        assert waiting_zone0 == pytest.approx(2 / 3)

    def test_urgency_and_progress_features(self, city: CityMap) -> None:
        env = make_env(city_map=city, max_wait_time_min=10.0)
        env.reset()
        env.step(WAIT_ACTION)
        request = inject_request(env, pickup=50, destination=60)
        # Step 5 more intervals: by the end (t=6) the request has waited
        # 6 min of its 10-minute maximum.
        for _ in range(5):
            env.step(WAIT_ACTION)
        state = env.state
        assert state[-2] == pytest.approx(6.0 / 10.0)  # urgency
        assert state[-1] == pytest.approx(6.0 / env.episode_duration_min)

    def test_busy_fraction_feature(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=2, initial_positions=[0, 99])
        env.reset()
        inject_request(env, pickup=1, destination=2)
        env.step(DISPATCH_ACTION)
        state = env.state
        assert state[-3] == pytest.approx(1.0 / 2.0)

    def test_discretise_state_is_stable_tuple(self, city: CityMap) -> None:
        env = make_env(city_map=city)
        env.reset()
        discrete = env.discretise_state()
        assert isinstance(discrete, tuple)
        assert len(discrete) == 5
        assert all(isinstance(value, int) for value in discrete)
        assert env.discretise_state() == discrete

    def test_invalid_constructor_config(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            make_env(city_map=city, episode_duration_min=0)
        with pytest.raises(ValueError):
            make_env(city_map=city, decision_interval_min=0)
        with pytest.raises(ValueError):
            make_env(city_map=city, episode_duration_min=1.0, decision_interval_min=5.0)


class TestActionMask:
    def test_mask_fresh_env(self, city: CityMap) -> None:
        env = make_env(city_map=city)
        env.reset()
        mask = env.action_mask()
        assert len(mask) == 18
        assert mask == [False] + [True] * 16 + [True]

    def test_dispatch_feasible_with_demand_and_supply(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        inject_request(env, pickup=1, destination=2)
        mask = env.action_mask()
        assert mask[0] is True
        assert all(mask[1:17]) is True
        assert mask[17] is True

    def test_reposition_infeasible_without_idle_taxis(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        inject_request(env, pickup=1, destination=2)
        env.step(DISPATCH_ACTION)  # only taxi now busy
        mask = env.action_mask()
        assert mask[0] is False  # no idle taxi for dispatch
        assert all(not flag for flag in mask[1:17])
        assert mask[17] is True


class TestWaitAndSafety:
    def test_wait_advances_time_without_assignment(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        inject_request(env, pickup=1, destination=2)
        env.step(WAIT_ACTION)
        env.step(WAIT_ACTION)
        assert env.simulator.current_time == pytest.approx(2.0)
        assert env.simulator.requests[0].status == RequestStatus.WAITING

    def test_masked_dispatch_is_safe_noop(self, city: CityMap) -> None:
        env = make_env(city_map=city)
        env.reset()
        _, reward, _, info = env.step(DISPATCH_ACTION)
        assert info["invalid_action"] is True
        assert reward == pytest.approx(0.0)

    def test_masked_reposition_is_safe_noop(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        # Occupy the only taxi.
        env.simulator.taxis[0].status = TaxiStatus.OCCUPIED
        env.simulator.taxis[0].reset_route([1])
        env.simulator.taxis[0].passenger_request_id = 999
        _, reward, _, info = env.step(REPOSITION_ACTION_START)
        assert info["invalid_action"] is True
        # No repositioning happened; only the occupied taxi's normal
        # movement cost applies to this interval.
        assert reward == pytest.approx(-0.5 * 0.5)

    def test_out_of_range_action_raises(self, city: CityMap) -> None:
        env = make_env(city_map=city)
        env.reset()
        for bad_action in (18, -1, 100):
            with pytest.raises(ValueError):
                env.step(bad_action)

    def test_step_after_termination_raises(self, city: CityMap) -> None:
        env = make_env(city_map=city, episode_duration_min=5.0)
        env.reset()
        for _ in range(5):
            env.step(WAIT_ACTION)
        assert env._terminated is True
        with pytest.raises(RuntimeError):
            env.step(WAIT_ACTION)


class TestDispatchAction:
    def test_dispatch_assigns_best_pair(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        request = inject_request(env, pickup=1, destination=2)
        _, reward, _, info = env.step(DISPATCH_ACTION)
        assert info["invalid_action"] is False
        assert request.status == RequestStatus.ASSIGNED
        assert request.assigned_taxi_id == 0
        assert env.simulator.taxis[0].status == TaxiStatus.TO_PICKUP

    def test_dispatch_prefers_nearest_taxi(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=2, initial_positions=[4, 99])
        env.reset()
        request = inject_request(env, pickup=5, destination=6)
        env.step(DISPATCH_ACTION)
        assert request.assigned_taxi_id == 0

    def test_dispatch_prefers_longest_waiting_request(self, city: CityMap) -> None:
        # Two requests equidistant from the single taxi (roads 1-0 and
        # 1-2); the one that has waited longer must be served first.
        env = make_env(city_map=city, num_taxis=1, initial_positions=[1])
        env.reset()
        for _ in range(5):
            env.step(WAIT_ACTION)  # advance to t=5
        older = inject_request(env, pickup=0, destination=50, request_time=0.0)
        newer = inject_request(env, pickup=2, destination=51, request_time=5.0)
        env.step(DISPATCH_ACTION)
        assert older.status == RequestStatus.ASSIGNED
        assert newer.status == RequestStatus.WAITING

    def test_auto_assignment_is_disabled(self, city: CityMap) -> None:
        env = make_env(city_map=city, arrival_rate_per_min=0.5)
        env.reset()
        for _ in range(10):
            env.step(WAIT_ACTION)
        # Without an explicit dispatch the simulator must not assign anything.
        assigned = [
            r for r in env.simulator.requests if r.status != RequestStatus.WAITING
        ]
        assert assigned == []


class TestRepositionAction:
    def test_reposition_moves_taxi_to_zone_centroid(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        _, reward, _, info = env.step(REPOSITION_ACTION_START + 15)  # zone 15
        taxi = env.simulator.taxis[0]
        assert info["invalid_action"] is False
        assert taxi.status == TaxiStatus.REPOSITIONING
        target = city.zone_centroid(15)
        assert taxi.route_nodes[-1] == target
        # Drive to completion (18 roads at 2 min each with no traffic).
        for _ in range(45):
            env.step(WAIT_ACTION)
        assert taxi.current_node == target
        assert taxi.status == TaxiStatus.IDLE
        assert taxi.passenger_request_id is None

    def test_reposition_uses_nearest_idle_taxi(self, city: CityMap) -> None:
        # Zone 0's centroid is node 11. Taxi 0 already sits there, taxi 1
        # is far away; the nearest eligible taxi (taxi 0) is selected and,
        # being already at the target, is a safe no-op.
        env = make_env(city_map=city, num_taxis=2, initial_positions=[11, 99])
        env.reset()
        assert city.zone_centroid(0) == 11
        _, _, _, info = env.step(REPOSITION_ACTION_START)  # zone 0
        assert info["invalid_action"] is False
        assert env.simulator.taxis[0].status == TaxiStatus.IDLE  # no-op: already there
        assert env.simulator.taxis[0].route_nodes == []
        assert env.simulator.taxis[1].status == TaxiStatus.IDLE

    def test_reposition_infeasible_when_all_taxis_busy(self, city: CityMap) -> None:
        env = make_env(city_map=city, num_taxis=1, initial_positions=[0])
        env.reset()
        env.simulator.taxis[0].status = TaxiStatus.OCCUPIED
        env.simulator.taxis[0].reset_route([1])
        env.simulator.taxis[0].passenger_request_id = 999
        _, _, _, info = env.step(REPOSITION_ACTION_START)
        assert info["invalid_action"] is True


class TestReward:
    def test_reward_components_of_full_trip(self, city: CityMap) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            episode_duration_min=20.0,
        )
        env.reset()
        inject_request(env, pickup=1, destination=2)

        # Step 1: dispatch (executed at t=0); taxi drives 1 min on road 0-1.
        # The assigned request accrued 1 waiting minute in this interval.
        _, reward1, _, info1 = env.step(DISPATCH_ACTION)
        assert info1["reward_components"]["trips_completed"] == 0.0
        assert info1["reward_components"]["waiting_minutes"] == pytest.approx(1.0)
        assert info1["reward_components"]["empty_km"] == pytest.approx(0.5)
        assert info1["reward_components"]["total_km"] == pytest.approx(0.5)
        assert reward1 == pytest.approx(
            -0.5 * 1.0 - 1.0 * 0.5 - 0.5 * 0.5
        )

        # Step 2: pickup happens at t=2 (one more waiting minute).
        _, reward2, _, info2 = env.step(WAIT_ACTION)
        comp2 = info2["reward_components"]
        assert comp2["waiting_minutes"] == pytest.approx(1.0)
        assert comp2["empty_km"] == pytest.approx(0.5)
        assert reward2 == pytest.approx(
            -0.5 * 1.0 - 1.0 * 0.5 - 0.5 * 0.5
        )

        # Steps 3-4: occupied driving; trip completes at t=4.
        _, reward3, _, info3 = env.step(WAIT_ACTION)
        _, reward4, _, info4 = env.step(WAIT_ACTION)
        assert info4["reward_components"]["trips_completed"] == 1.0
        assert reward4 == pytest.approx(10.0 - 0.5 * 0.5)

        # Waiting time counted exactly once across the episode.
        infos = [info1, info2, info3, info4]
        total_waiting = sum(i["reward_components"]["waiting_minutes"] for i in infos)
        assert total_waiting == pytest.approx(2.0)
        assert info4["episode_components"]["waiting_minutes"] == pytest.approx(2.0)
        assert info4["episode_components"]["trips_completed"] == pytest.approx(1.0)

    def test_cancellation_penalty(self, city: CityMap) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            max_wait_time_min=2.0,
            episode_duration_min=20.0,
        )
        env.reset()
        request = inject_request(env, pickup=50, destination=60)
        # Keep the only taxi busy so the request can never be served.
        taxi = env.simulator.taxis[0]
        neighbour = next(iter(city.graph.neighbors(taxi.current_node)))
        taxi.status = TaxiStatus.OCCUPIED
        taxi.reset_route([neighbour, taxi.current_node] * 50)
        taxi.passenger_request_id = 999
        cancellation_intervals = 0
        waiting_total = 0.0
        for _ in range(5):
            _, reward, _, info = env.step(WAIT_ACTION)
            components = info["reward_components"]
            waiting_total += components["waiting_minutes"]
            if components["cancellations"] == 1.0:
                cancellation_intervals += 1
                # Cancellation plus the final waiting increment (1 min).
                assert reward == pytest.approx(
                    -5.0
                    - 0.5 * 1.0
                    - components["total_km"] * 0.5
                )
        assert cancellation_intervals == 1
        # The request waited exactly its 2-minute maximum before cancelling.
        assert waiting_total == pytest.approx(2.0)
        assert request.status == RequestStatus.CANCELLED

    def test_reward_from_simulation_events_only(self, city: CityMap) -> None:
        # Wait-only episode with no demand: all components stay at zero.
        env = make_env(city_map=city, episode_duration_min=5.0)
        env.reset()
        total = 0.0
        for _ in range(5):
            _, reward, _, info = env.step(WAIT_ACTION)
            total += reward
            assert info["reward_components"] == {
                "trips_completed": 0.0,
                "waiting_minutes": 0.0,
                "empty_km": 0.0,
                "total_km": 0.0,
                "cancellations": 0.0,
            }
        assert total == pytest.approx(0.0)


class TestTerminationAndReproducibility:
    def test_episode_terminates_at_duration(self, city: CityMap) -> None:
        env = make_env(city_map=city, episode_duration_min=10.0)
        env.reset()
        terminated = False
        steps = 0
        while not terminated:
            _, _, terminated, _ = env.step(WAIT_ACTION)
            steps += 1
        assert terminated is True
        assert steps == 10
        assert env.simulator.current_time == pytest.approx(10.0)

    def test_same_seed_reproduces_episode(self, city: CityMap) -> None:
        env_a = make_env(
            city_map=CityMap(), arrival_rate_per_min=0.5, seed=11
        )
        env_b = make_env(
            city_map=CityMap(), arrival_rate_per_min=0.5, seed=11
        )
        env_a.reset()
        env_b.reset()
        for _ in range(40):
            rewards = []
            for env in (env_a, env_b):
                _, reward, terminated, _ = env.step(WAIT_ACTION)
                rewards.append(reward)
            assert rewards[0] == pytest.approx(rewards[1])

    def test_episode_variation_with_explicit_seed(self, city: CityMap) -> None:
        # An explicit seed at reset() overrides the episode-index seed and
        # makes two independent environments identical.
        env_a = make_env(city_map=CityMap(), arrival_rate_per_min=0.5)
        env_b = make_env(city_map=CityMap(), arrival_rate_per_min=0.5)
        state_a, _ = env_a.reset(seed=77)
        state_b, _ = env_b.reset(seed=77)
        assert state_a == state_b
        for _ in range(20):
            _, reward_a, _, _ = env_a.step(WAIT_ACTION)
            _, reward_b, _, _ = env_b.step(WAIT_ACTION)
            assert reward_a == pytest.approx(reward_b)

    def test_traffic_enabled_environment_runs(self, city: CityMap) -> None:
        env = TaxiFleetEnv(
            city_map=city,
            arrival_rate_per_min=0.5,
            enable_traffic=True,
            seed=5,
            episode_duration_min=30.0,
        )
        env.reset()
        for _ in range(10):
            state, reward, terminated, info = env.step(DISPATCH_ACTION)
            assert len(state) == 35
            assert isinstance(reward, float)
        assert env.simulator.traffic_manager is not None

