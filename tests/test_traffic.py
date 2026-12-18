"""Tests for Phase 3: dynamic traffic simulation."""

import pytest

from config import TRAFFIC_MULTIPLIERS
from routing.algorithms import a_star_route, dijkstra_route
from routing.city_map import CityMap
from simulation.fleet_simulator import FleetSimulator
from simulation.traffic import (
    CURRENT_TRAVEL_TIME_ATTRIBUTE,
    HIGH,
    LOW,
    MEDIUM,
    TrafficCondition,
    TrafficManager,
)


def make_sim_with_traffic(**kwargs) -> FleetSimulator:
    """Fleet simulator with deterministic defaults and traffic enabled."""
    kwargs.setdefault("arrival_rate_per_min", 0.0)
    kwargs.setdefault("seed", 42)
    kwargs.setdefault("enable_traffic", True)
    return FleetSimulator(**kwargs)


@pytest.fixture
def city() -> CityMap:
    return CityMap()


def inject_request(simulator: FleetSimulator, pickup: int, destination: int):
    """Insert a controlled request for deterministic tests."""
    from simulation.entities import PassengerRequest

    request = PassengerRequest(
        request_id=simulator._next_request_id,
        pickup_node=pickup,
        destination_node=destination,
        request_time=simulator.current_time,
    )
    simulator._next_request_id += 1
    simulator.requests.append(request)
    return request


class TestTrafficConditions:
    def test_agreed_multipliers(self) -> None:
        assert LOW.multiplier == 1.0
        assert MEDIUM.multiplier == 1.5
        assert HIGH.multiplier == 2.0
        assert TRAFFIC_MULTIPLIERS == {"low": 1.0, "medium": 1.5, "high": 2.0}

    def test_invalid_condition_name_raises(self) -> None:
        with pytest.raises(ValueError):
            TrafficCondition("gridlock")

    def test_every_road_has_a_condition(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=1)
        assert len(manager.road_conditions) == city.graph.number_of_edges()
        for condition in manager.road_conditions.values():
            assert condition in (LOW, MEDIUM, HIGH)

    def test_current_travel_time_applies_multiplier(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=1)
        manager.set_road_condition(0, 1, MEDIUM)
        base = city.graph.edges[0, 1]["base_travel_time_min"]
        assert manager.current_travel_time(0, 1) == pytest.approx(base * 1.5)
        assert (
            city.graph.edges[0, 1][CURRENT_TRAVEL_TIME_ATTRIBUTE]
            == pytest.approx(base * 1.5)
        )

    def test_set_all_road_conditions(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=1)
        manager.set_all_road_conditions(HIGH)
        assert manager.condition_counts() == {"low": 0, "medium": 0, "high": 180}
        for _, _, data in city.graph.edges(data=True):
            assert data[CURRENT_TRAVEL_TIME_ATTRIBUTE] == pytest.approx(
                data["base_travel_time_min"] * 2.0
            )

    def test_invalid_update_interval_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            TrafficManager(city, update_interval_min=0)

    def test_road_key_is_undirected(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=1)
        manager.set_road_condition(0, 1, HIGH)
        assert manager.road_condition(1, 0) == HIGH


class TestTrafficRouting:
    def test_dijkstra_uses_current_travel_times(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=1)
        manager.set_road_condition(0, 1, MEDIUM)
        route = dijkstra_route(
            city.graph, 0, 1, CURRENT_TRAVEL_TIME_ATTRIBUTE
        )
        assert route.travel_time_min == pytest.approx(2.0 * 1.5)

    def test_astar_uses_current_travel_times(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=1)
        manager.set_road_condition(0, 1, MEDIUM)
        route = a_star_route(city.graph, 0, 1, CURRENT_TRAVEL_TIME_ATTRIBUTE)
        assert route.travel_time_min == pytest.approx(2.0 * 1.5)

    def test_routing_avoids_congested_roads(self, city: CityMap) -> None:
        # Small graph: direct path 0-1-2 costs 4 base, detour 0-3-2 costs 6.
        # With HIGH traffic on the direct roads, the detour becomes optimal.
        graph = city.graph.copy()
        graph.remove_nodes_from(range(4, 100))
        graph.add_edge(0, 3, distance_km=3.0, base_travel_time_min=3.0)
        graph.add_edge(3, 2, distance_km=3.0, base_travel_time_min=3.0)
        manager = TrafficManager(city, seed=1)
        manager.set_road_condition(0, 1, HIGH)
        manager.set_road_condition(1, 2, HIGH)
        # Re-apply forced conditions onto the trimmed graph copy.
        for u, v, data in graph.edges(data=True):
            if (u, v) in ((0, 1), (1, 2)):
                data[CURRENT_TRAVEL_TIME_ATTRIBUTE] = (
                    data["base_travel_time_min"] * HIGH.multiplier
                )
            else:
                data[CURRENT_TRAVEL_TIME_ATTRIBUTE] = data["base_travel_time_min"]
        route = dijkstra_route(graph, 0, 2, CURRENT_TRAVEL_TIME_ATTRIBUTE)
        assert route.path == [0, 3, 2]
        assert route.travel_time_min == pytest.approx(6.0)

    def test_astar_matches_dijkstra_under_traffic(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=3)
        import random

        rng = random.Random(5)
        nodes = list(city.graph.nodes)
        for _ in range(25):
            start, goal = rng.sample(nodes, 2)
            dijkstra = dijkstra_route(
                city.graph, start, goal, CURRENT_TRAVEL_TIME_ATTRIBUTE
            )
            astar = a_star_route(
                city.graph, start, goal, CURRENT_TRAVEL_TIME_ATTRIBUTE
            )
            assert astar.travel_time_min == pytest.approx(
                dijkstra.travel_time_min
            )

    def test_missing_traffic_attribute_raises(self, city: CityMap) -> None:
        # A fresh city graph has no current travel times yet.
        with pytest.raises(ValueError):
            dijkstra_route(city.graph, 0, 1, CURRENT_TRAVEL_TIME_ATTRIBUTE)


class TestTrafficUpdates:
    def test_conditions_change_over_time(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=9)
        before = dict(manager.road_conditions)
        manager.maybe_update(manager.update_interval_min)
        changed = sum(
            1 for key, cond in manager.road_conditions.items() if before[key] != cond
        )
        assert changed > 0

    def test_no_update_before_interval(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=9)
        manager.maybe_update(manager.update_interval_min / 2)
        assert manager.history == []

    def test_history_records_condition_distribution(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=9)
        for t in (15, 30, 45, 60):
            manager.maybe_update(t)
        assert [s.time for s in manager.history] == [15, 30, 45, 60]
        for snapshot in manager.history:
            assert (
                snapshot.low_roads + snapshot.medium_roads + snapshot.high_roads
                == city.graph.number_of_edges()
            )

    def test_multiple_intervals_passed_in_one_update(self, city: CityMap) -> None:
        manager = TrafficManager(city, seed=9)
        manager.maybe_update(45)  # three intervals at once
        assert len(manager.history) == 1


class TestTrafficSimulationIntegration:
    def test_traffic_increases_journey_time(self, city: CityMap) -> None:
        sim = make_sim_with_traffic(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
        )
        sim.traffic_manager.set_all_road_conditions(HIGH)
        # Freeze resampling so the forced conditions stay in place.
        sim.traffic_manager._next_update_time = float("inf")
        request = inject_request(sim, pickup=1, destination=2)
        for _ in range(10):
            sim.step()
        # Each road now takes 4 min (2 base x 2.0): pickup at t=5, done t=9.
        assert request.status.value == "completed"
        assert request.pickup_time == pytest.approx(5.0)
        assert request.completion_time == pytest.approx(9.0)
        assert request.journey_time_min == pytest.approx(4.0)
        # Distances are unaffected by traffic (1 km per road segment).
        assert sim.taxis[0].total_distance_km == pytest.approx(2.0)

    def test_mid_segment_traffic_change_keeps_committed_time(
        self, city: CityMap
    ) -> None:
        sim = make_sim_with_traffic(
            city_map=city,
            num_taxis=1,
            initial_positions=[0],
        )
        sim.traffic_manager.set_all_road_conditions(LOW)
        sim.traffic_manager._next_update_time = float("inf")
        request = inject_request(sim, pickup=1, destination=2)
        sim.step()  # assignment at t=1
        sim.step()  # taxi enters road 0-1, commits 2.0 min, progresses 1.0
        # Congestion hits the road mid-segment.
        sim.traffic_manager.set_road_condition(0, 1, HIGH)
        sim.step()  # committed time: completes the segment at t=3
        assert request.status.value == "pickup_reached"
        assert request.pickup_time == pytest.approx(3.0)

    def test_assignment_uses_current_travel_times(self, city: CityMap) -> None:
        # Taxi 0 at node 4 (road 4-5 HIGH), taxi 1 at node 6 (road 5-6
        # MEDIUM). Both are one road from the pickup at node 5.
        # Base times tie at 2.0 min (taxi 0 wins as first in the list);
        # with traffic, taxi 1 (3.0 min) beats taxi 0 (4.0 min).
        sim = make_sim_with_traffic(
            city_map=city, num_taxis=2, initial_positions=[4, 6]
        )
        sim.traffic_manager.set_road_condition(4, 5, HIGH)
        sim.traffic_manager.set_road_condition(5, 6, MEDIUM)
        sim.traffic_manager._next_update_time = float("inf")
        request = inject_request(sim, pickup=5, destination=7)
        sim.step()
        assert request.assigned_taxi_id == 1

        # Without traffic the same setup assigns taxi 0 (tie, list order).
        sim_base = make_sim_with_traffic(
            city_map=CityMap(), num_taxis=2, initial_positions=[4, 6]
        )
        sim_base.enable_traffic = False
        sim_base.routing_cost_attribute = "base_travel_time_min"
        request_base = inject_request(sim_base, pickup=5, destination=7)
        sim_base.step()
        assert request_base.assigned_taxi_id == 0

    def test_traffic_manager_tracks_conditions_during_run(self, city: CityMap) -> None:
        sim = make_sim_with_traffic(city_map=city, arrival_rate_per_min=0.5)
        sim.run(60)
        assert len(sim.traffic_manager.history) >= 3  # updates at 15/30/45
        for snapshot in sim.traffic_manager.history:
            total = (
                snapshot.low_roads
                + snapshot.medium_roads
                + snapshot.high_roads
            )
            assert total == city.graph.number_of_edges()

    def test_simulation_invariants_with_traffic(self, city: CityMap) -> None:
        sim = make_sim_with_traffic(city_map=city, arrival_rate_per_min=0.5)
        for _ in range(60):
            sim.step()
            for taxi in sim.taxis:
                assert taxi.current_node in city.graph
                if taxi.status.value == "idle":
                    assert taxi.passenger_request_id is None
                    assert taxi.route_nodes == []
                else:
                    assert taxi.passenger_request_id is not None
                    assert taxi.route_nodes != []
        for _, _, data in city.graph.edges(data=True):
            assert CURRENT_TRAVEL_TIME_ATTRIBUTE in data

    def test_reproducible_run_with_traffic(self, city: CityMap) -> None:
        sim_a = make_sim_with_traffic(city_map=CityMap(), arrival_rate_per_min=0.5)
        sim_b = make_sim_with_traffic(city_map=CityMap(), arrival_rate_per_min=0.5)
        assert sim_a.run(60) == sim_b.run(60)

    def test_traffic_manager_conflict_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            FleetSimulator(
                city_map=city,
                enable_traffic=False,
                traffic_manager=TrafficManager(city, seed=1),
            )
