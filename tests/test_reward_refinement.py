"""Tests for Phase 6A: revised (incremental) reward function.

These tests verify the *incentive properties* of the reward function only.
They do not claim that Q-Learning or DQN will learn an optimal policy; they
check that the reward signal itself no longer makes idling attractive while
passenger requests remain unserved.
"""

import pytest

import config
from config import REWARD_WEIGHTS
from routing.city_map import CityMap
from simulation.entities import PassengerRequest, RequestStatus, TaxiStatus
from environment.actions import DISPATCH_ACTION, WAIT_ACTION
from environment.taxi_env import TaxiFleetEnv


@pytest.fixture
def city() -> CityMap:
    return CityMap()


def make_env(**kwargs) -> TaxiFleetEnv:
    """Deterministic environment defaults (no traffic, no arrivals)."""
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


def keep_all_taxis_busy(env: TaxiFleetEnv, city: CityMap) -> None:
    """Make every taxi occupied so requests can never be served."""
    for taxi in env.simulator.taxis:
        neighbour = next(iter(city.graph.neighbors(taxi.current_node)))
        taxi.status = TaxiStatus.OCCUPIED
        taxi.reset_route([neighbour, taxi.current_node] * 100)
        taxi.passenger_request_id = 999


class TestIncrementalWaitingPenalty:
    def test_waiting_requests_accrue_each_interval(
        self, city: CityMap
    ) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            episode_duration_min=20.0,
        )
        env.reset()
        inject_request(env, pickup=50, destination=60)

        total_waiting = 0.0
        for _ in range(5):
            _, reward, _, info = env.step(WAIT_ACTION)
            components = info["reward_components"]
            assert components["waiting_minutes"] == pytest.approx(1.0)
            assert components["trips_completed"] == 0.0
            assert components["cancellations"] == 0.0
            # Waiting only: no driving, so reward is solely the waiting cost.
            assert reward == pytest.approx(
                -REWARD_WEIGHTS["waiting_time"] * 1.0
            )
            total_waiting += components["waiting_minutes"]

        assert total_waiting == pytest.approx(5.0)
        assert info["episode_components"]["waiting_minutes"] == pytest.approx(
            5.0
        )

    def test_assigned_request_accrues_until_pickup_then_stops(
        self, city: CityMap
    ) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            episode_duration_min=20.0,
        )
        env.reset()
        request = inject_request(env, pickup=1, destination=2)

        # One road segment takes two simulated minutes at the base speed;
        # the taxi needs two intervals to reach the pickup point.
        _, _, _, info1 = env.step(DISPATCH_ACTION)
        assert request.status == RequestStatus.ASSIGNED
        assert info1["reward_components"]["waiting_minutes"] == pytest.approx(
            1.0
        )

        _, _, _, info2 = env.step(WAIT_ACTION)
        assert request.pickup_time == pytest.approx(2.0)
        assert info2["reward_components"]["waiting_minutes"] == pytest.approx(
            1.0
        )

        # After pickup the request must not accrue any further waiting cost.
        for _ in range(3):
            _, _, _, info = env.step(WAIT_ACTION)
            assert info["reward_components"][
                "waiting_minutes"
            ] == pytest.approx(0.0)

        assert info["episode_components"]["waiting_minutes"] == pytest.approx(
            request.waiting_time_min
        )
        assert info["episode_components"]["waiting_minutes"] == pytest.approx(
            2.0
        )

    def test_waiting_minutes_are_not_double_counted(
        self, city: CityMap
    ) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            max_wait_time_min=3.0,
            episode_duration_min=10.0,
        )
        env.reset()
        inject_request(env, pickup=50, destination=60)
        keep_all_taxis_busy(env, city)

        intervals = []
        for _ in range(6):
            _, _, _, info = env.step(WAIT_ACTION)
            intervals.append(info["reward_components"])

        # The request waited exactly three simulated minutes before its
        # cancellation; those minutes are charged once each, never repeated.
        assert [item["waiting_minutes"] for item in intervals] == pytest.approx(
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        )
        assert sum(item["waiting_minutes"] for item in intervals) == pytest.approx(
            3.0
        )
        assert info["episode_components"]["waiting_minutes"] == pytest.approx(
            3.0
        )


class TestCancellationPenalty:
    def test_cancellation_charged_once_and_accrual_stops(
        self, city: CityMap
    ) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            max_wait_time_min=3.0,
            episode_duration_min=10.0,
        )
        env.reset()
        request = inject_request(env, pickup=50, destination=60)
        keep_all_taxis_busy(env, city)

        cancellation_intervals = 0
        waiting_total = 0.0
        for _ in range(6):
            _, reward, _, info = env.step(WAIT_ACTION)
            components = info["reward_components"]
            waiting_total += components["waiting_minutes"]
            if components["cancellations"] == 1.0:
                cancellation_intervals += 1
                # Cancellation penalty applies once, together with the final
                # waiting increment and the normal distance costs.
                assert reward == pytest.approx(
                    -REWARD_WEIGHTS["cancellation"]
                    - REWARD_WEIGHTS["waiting_time"] * 1.0
                    - REWARD_WEIGHTS["empty_distance"]
                    * components["empty_km"]
                    - REWARD_WEIGHTS["operating_cost"]
                    * components["total_km"]
                )
            else:
                assert components["cancellations"] == 0.0

        assert cancellation_intervals == 1
        assert waiting_total == pytest.approx(3.0)
        assert request.status == RequestStatus.CANCELLED
        assert info["episode_components"]["cancellations"] == pytest.approx(
            1.0
        )


class TestTripAndCostRewards:
    def test_successful_trip_receives_trip_reward(
        self, city: CityMap
    ) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            episode_duration_min=10.0,
        )
        env.reset()
        # Pickup at the taxi's current node: no empty driving at all.
        inject_request(env, pickup=0, destination=1)

        _, reward1, _, info1 = env.step(DISPATCH_ACTION)
        assert info1["reward_components"]["waiting_minutes"] == pytest.approx(
            0.0
        )
        assert info1["reward_components"]["empty_km"] == pytest.approx(0.0)
        assert reward1 == pytest.approx(
            -REWARD_WEIGHTS["operating_cost"]
            * info1["reward_components"]["total_km"]
        )

        _, reward2, _, info2 = env.step(WAIT_ACTION)
        components = info2["reward_components"]
        assert components["trips_completed"] == 1.0
        assert components["cancellations"] == 0.0
        # +10 trip reward minus operating cost for the final 0.5 km.
        assert reward2 == pytest.approx(
            REWARD_WEIGHTS["trip_completion"]
            - REWARD_WEIGHTS["operating_cost"] * components["total_km"]
        )
        assert info2["episode_components"]["trips_completed"] == pytest.approx(
            1.0
        )

    def test_empty_distance_and_operating_cost_penalties(
        self, city: CityMap
    ) -> None:
        env = make_env(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
            episode_duration_min=20.0,
        )
        env.reset()
        inject_request(env, pickup=1, destination=2)

        # Step 1: dispatch; 1 minute of empty driving (0.5 km), 1 waiting
        # minute, 0.5 km total.
        _, reward1, _, info1 = env.step(DISPATCH_ACTION)
        comp1 = info1["reward_components"]
        assert comp1["empty_km"] == pytest.approx(0.5)
        assert comp1["total_km"] == pytest.approx(0.5)
        assert comp1["waiting_minutes"] == pytest.approx(1.0)
        assert reward1 == pytest.approx(
            -REWARD_WEIGHTS["waiting_time"] * 1.0
            - REWARD_WEIGHTS["empty_distance"] * 0.5
            - REWARD_WEIGHTS["operating_cost"] * 0.5
        )

        # Steps 3-4: occupied driving has no empty-distance penalty but
        # still pays the operating cost.
        env.step(WAIT_ACTION)
        _, reward3, _, info3 = env.step(WAIT_ACTION)
        comp3 = info3["reward_components"]
        assert comp3["empty_km"] == pytest.approx(0.0)
        assert comp3["total_km"] == pytest.approx(0.5)
        assert reward3 == pytest.approx(
            -REWARD_WEIGHTS["operating_cost"] * 0.5
        )

        _, reward4, _, info4 = env.step(WAIT_ACTION)
        comp4 = info4["reward_components"]
        assert comp4["trips_completed"] == 1.0
        assert reward4 == pytest.approx(
            REWARD_WEIGHTS["trip_completion"]
            - REWARD_WEIGHTS["operating_cost"] * comp4["total_km"]
        )


class TestRewardFormulaAndReproducibility:
    def test_reward_matches_configured_weights(self, city: CityMap) -> None:
        env = make_env(
            city_map=city,
            num_taxis=2,
            initial_positions=[0, 50],
            arrival_rate_per_min=0.5,
            enable_traffic=True,
            seed=3,
            episode_duration_min=30.0,
        )
        env.reset()
        actions = [DISPATCH_ACTION, WAIT_ACTION, WAIT_ACTION, DISPATCH_ACTION]
        for index in range(30):
            action = actions[index % len(actions)]
            _, reward, terminated, info = env.step(action)
            components = info["reward_components"]
            expected = (
                REWARD_WEIGHTS["trip_completion"]
                * components["trips_completed"]
                - REWARD_WEIGHTS["waiting_time"]
                * components["waiting_minutes"]
                - REWARD_WEIGHTS["empty_distance"]
                * components["empty_km"]
                - REWARD_WEIGHTS["operating_cost"]
                * components["total_km"]
                - REWARD_WEIGHTS["cancellation"]
                * components["cancellations"]
            )
            assert reward == pytest.approx(expected)
            if terminated:
                break

    def test_reward_is_reproducible_for_identical_seeds(
        self, city: CityMap
    ) -> None:
        def run() -> tuple[list[float], list[dict[str, float]]]:
            env = make_env(
                city_map=CityMap(),
                num_taxis=2,
                initial_positions=[0, 50],
                arrival_rate_per_min=0.5,
                enable_traffic=True,
                seed=11,
                episode_duration_min=20.0,
            )
            env.reset()
            rewards: list[float] = []
            components: list[dict[str, float]] = []
            for index in range(20):
                action = (
                    DISPATCH_ACTION
                    if index % 4 == 0
                    else WAIT_ACTION
                )
                _, reward, _, info = env.step(action)
                rewards.append(reward)
                components.append(dict(info["reward_components"]))
            return rewards, components

        rewards_a, components_a = run()
        rewards_b, components_b = run()
        assert rewards_a == pytest.approx(rewards_b)
        assert components_a == components_b

    def test_configured_weights_are_unchanged_and_centralised(self) -> None:
        # Phase 6A reviewed the weights; the calibrated values are explicit.
        assert config.REWARD_WEIGHTS == {
            "trip_completion": 10.0,
            "waiting_time": 0.5,
            "empty_distance": 1.0,
            "operating_cost": 0.5,
            "cancellation": 5.0,
        }


class TestWaitingIsNotAttractive:
    def test_waiting_while_requests_wait_scores_worse_than_serving(
        self, city: CityMap
    ) -> None:
        """Repeated waiting must be penalised more than dispatching.

        This tests the reward signal's incentive alignment only. It makes no
        claim that an RL agent will discover the serving policy, only that
        idling while a request remains unserved cannot earn a better reward
        than picking the request up and completing the trip.
        """

        def wait_only_run() -> tuple[float, int, int]:
            env = make_env(
                city_map=CityMap(),
                num_taxis=1,
                initial_positions=[0],
                max_wait_time_min=20.0,
                episode_duration_min=20.0,
            )
            env.reset()
            inject_request(env, pickup=1, destination=2)
            total_reward = 0.0
            terminated = False
            while not terminated:
                _, reward, terminated, _ = env.step(WAIT_ACTION)
                total_reward += reward
            summary = env.simulator.summary()
            return (
                total_reward,
                summary.completed_trips,
                summary.cancelled_requests,
            )

        def serve_run() -> tuple[float, int, int]:
            env = make_env(
                city_map=CityMap(),
                num_taxis=1,
                initial_positions=[0],
                max_wait_time_min=20.0,
                episode_duration_min=20.0,
            )
            env.reset()
            inject_request(env, pickup=1, destination=2)
            total_reward = 0.0
            _, reward, terminated, _ = env.step(DISPATCH_ACTION)
            total_reward += reward
            while not terminated:
                _, reward, terminated, _ = env.step(WAIT_ACTION)
                total_reward += reward
            summary = env.simulator.summary()
            return (
                total_reward,
                summary.completed_trips,
                summary.cancelled_requests,
            )

        wait_reward, wait_trips, wait_cancellations = wait_only_run()
        serve_reward, serve_trips, serve_cancellations = serve_run()

        # Waiting costs the full 20 waiting minutes plus the cancellation.
        assert wait_reward == pytest.approx(-15.0)
        assert wait_trips == 0
        assert wait_cancellations == 1

        # Serving earns the trip reward and pays far smaller distance costs.
        assert serve_reward == pytest.approx(7.0)
        assert serve_trips == 1
        assert serve_cancellations == 0

        # The gap is strictly against idling, with no attractive
        # wait-only outcome on this scenario.
        assert wait_reward < 0.0
        assert serve_reward > wait_reward
        assert serve_reward - wait_reward == pytest.approx(22.0)
