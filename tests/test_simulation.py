"""Tests for Phase 2: taxi fleet and passenger simulation."""

import pytest

from config import NUM_TAXIS
from routing.city_map import CityMap
from simulation.entities import (
    PassengerRequest,
    RequestStatus,
    Taxi,
    TaxiStatus,
)
from simulation.fleet_simulator import FleetSimulator


@pytest.fixture
def city() -> CityMap:
    return CityMap()


def make_simulator(**kwargs) -> FleetSimulator:
    """Simulator with deterministic defaults: no random arrivals and no
    dynamic traffic (Phase 2 semantics)."""
    kwargs.setdefault("arrival_rate_per_min", 0.0)
    kwargs.setdefault("seed", 42)
    kwargs.setdefault("enable_traffic", False)
    return FleetSimulator(**kwargs)


def inject_request(
    simulator: FleetSimulator,
    pickup: int,
    destination: int,
    request_time: float = 0.0,
) -> PassengerRequest:
    """Insert a controlled request into the simulator for deterministic tests."""
    request = PassengerRequest(
        request_id=simulator._next_request_id,
        pickup_node=pickup,
        destination_node=destination,
        request_time=request_time,
    )
    simulator._next_request_id += 1
    simulator.requests.append(request)
    return request


class TestTaxiCreation:
    def test_creates_ten_taxis(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city)
        assert len(sim.taxis) == NUM_TAXIS == 10

    def test_initial_positions_are_valid_and_distinct(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city)
        positions = [taxi.current_node for taxi in sim.taxis]
        assert len(set(positions)) == NUM_TAXIS
        for position in positions:
            assert position in city.graph

    def test_taxis_start_idle(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city)
        assert all(taxi.status == TaxiStatus.IDLE for taxi in sim.taxis)
        assert all(taxi.is_available for taxi in sim.taxis)

    def test_custom_initial_positions(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, num_taxis=2, initial_positions=[0, 99])
        assert [t.current_node for t in sim.taxis] == [0, 99]

    def test_invalid_initial_positions_raise(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            make_simulator(city_map=city, initial_positions=[0, 100])
        with pytest.raises(ValueError):
            make_simulator(city_map=city, initial_positions=[0, 0, 1])
        with pytest.raises(ValueError):
            make_simulator(city_map=city, num_taxis=3, initial_positions=[0, 1])

    def test_invalid_num_taxis_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            make_simulator(city_map=city, num_taxis=0)


class TestRequestGeneration:
    def test_zero_rate_generates_no_requests(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.0)
        sim.run(30)
        assert sim.requests == []

    def test_requests_generated_with_rate(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        sim.run(60)
        assert len(sim.requests) > 0

    def test_generated_requests_are_valid(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        sim.run(60)
        node_count = city.graph.number_of_nodes()
        for request in sim.requests:
            assert 0 <= request.pickup_node < node_count
            assert 0 <= request.destination_node < node_count
            assert request.pickup_node != request.destination_node
            assert request.status in (
                RequestStatus.WAITING,
                RequestStatus.ASSIGNED,
                RequestStatus.PICKUP_REACHED,
                RequestStatus.COMPLETED,
                RequestStatus.CANCELLED,
            )

    def test_request_ids_are_unique_and_sequential(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        sim.run(60)
        ids = [r.request_id for r in sim.requests]
        assert len(set(ids)) == len(ids)
        assert ids == list(range(1, len(ids) + 1))

    def test_reproducible_with_same_seed(self, city: CityMap) -> None:
        sim_a = make_simulator(city_map=city, arrival_rate_per_min=0.5, seed=7)
        sim_b = make_simulator(city_map=city, arrival_rate_per_min=0.5, seed=7)
        sim_a.run(60)
        sim_b.run(60)
        requests_a = [
            (r.pickup_node, r.destination_node, r.request_time)
            for r in sim_a.requests
        ]
        requests_b = [
            (r.pickup_node, r.destination_node, r.request_time)
            for r in sim_b.requests
        ]
        assert requests_a == requests_b


class TestAssignment:
    def test_idle_taxi_assigned_to_waiting_request(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, num_taxis=1, initial_positions=[0])
        request = inject_request(sim, pickup=1, destination=2)
        sim.step()
        assert request.status == RequestStatus.ASSIGNED
        assert request.assigned_taxi_id == 0
        taxi = sim.taxis[0]
        assert taxi.status == TaxiStatus.TO_PICKUP
        assert taxi.route_nodes == [1]

    def test_busy_taxi_not_assigned(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, num_taxis=1, initial_positions=[0])
        first = inject_request(sim, pickup=1, destination=2)
        second = inject_request(sim, pickup=3, destination=4)
        sim.step()
        assert first.status == RequestStatus.ASSIGNED
        assert second.status == RequestStatus.WAITING

    def test_nearest_taxi_selected(self, city: CityMap) -> None:
        # Two idle taxis: node 1 (1 road from pickup 0) and node 99
        # (18 roads away). The nearer taxi must be chosen.
        sim = make_simulator(
            city_map=city, num_taxis=2, initial_positions=[1, 99]
        )
        request = inject_request(sim, pickup=0, destination=2)
        sim.step()
        assert request.assigned_taxi_id == 0

    def test_taxi_already_at_pickup_boards_immediately(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, num_taxis=1, initial_positions=[5])
        request = inject_request(sim, pickup=5, destination=6)
        sim.step()
        assert request.status == RequestStatus.PICKUP_REACHED
        assert request.pickup_time == pytest.approx(sim.current_time)
        taxi = sim.taxis[0]
        assert taxi.status == TaxiStatus.OCCUPIED
        assert taxi.route_nodes == [6]


class TestMovementAndLifecycle:
    def _run_full_trip(self) -> tuple[FleetSimulator, PassengerRequest, Taxi]:
        sim = make_simulator(city_map=CityMap(), num_taxis=1, initial_positions=[0])
        request = inject_request(sim, pickup=1, destination=2)
        for _ in range(10):
            sim.step()
        return sim, request, sim.taxis[0]

    def test_trip_completes(self) -> None:
        sim, request, taxi = self._run_full_trip()
        assert request.status == RequestStatus.COMPLETED
        assert taxi.status == TaxiStatus.IDLE
        assert taxi.completed_trips == 1
        assert taxi.passenger_request_id is None
        assert taxi.route_nodes == []

    def test_lifecycle_order_is_valid(self) -> None:
        sim, request, _ = self._run_full_trip()
        # Completed request must carry valid timing records.
        assert request.request_time is not None
        assert request.assigned_taxi_id is not None
        assert request.pickup_time is not None
        assert request.completion_time is not None
        assert request.waiting_time_min == pytest.approx(
            request.pickup_time - request.request_time
        )
        assert request.journey_time_min == pytest.approx(
            request.completion_time - request.pickup_time
        )

    def test_arrival_times_match_expected_travel(self) -> None:
        # Taxi at 0; pickup 1 and destination 2 are one road (2 min) apart.
        # Assignment happens at the end of step 1 (t=1). Pickup arrival at
        # t=3, destination arrival at t=5.
        sim, request, _ = self._run_full_trip()
        assert request.pickup_time == pytest.approx(3.0)
        assert request.completion_time == pytest.approx(5.0)
        assert request.waiting_time_min == pytest.approx(3.0)
        assert request.journey_time_min == pytest.approx(2.0)

    def test_distances_recorded_separately(self) -> None:
        sim, _, taxi = self._run_full_trip()
        # Each road segment is 1 km long and takes 2 min at the default
        # speed. The taxi drives 2 empty segments (to pickup: 1 km) and
        # 1 occupied segment (1 km), recorded separately.
        assert taxi.empty_distance_km == pytest.approx(1.0)
        assert taxi.occupied_distance_km == pytest.approx(1.0)
        assert taxi.total_distance_km == pytest.approx(2.0)

    def test_taxi_always_at_valid_intersection(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        for _ in range(60):
            sim.step()
            for taxi in sim.taxis:
                assert taxi.current_node in city.graph

    def test_status_route_consistency(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        for _ in range(60):
            sim.step()
            for taxi in sim.taxis:
                if taxi.status == TaxiStatus.IDLE:
                    assert taxi.passenger_request_id is None
                    assert taxi.route_nodes == []
                elif taxi.status == TaxiStatus.REPOSITIONING:
                    assert taxi.passenger_request_id is None
                    assert taxi.route_nodes != []
                else:
                    assert taxi.passenger_request_id is not None
                    assert taxi.route_nodes != []


class TestCancellation:
    def _make_all_taxis_busy(self, sim: FleetSimulator) -> None:
        """Put every taxi on a long valid occupied shuttle route so nothing
        gets assigned and no arrival events fire during the test."""
        for taxi in sim.taxis:
            neighbour = next(iter(sim.city.graph.neighbors(taxi.current_node)))
            taxi.status = TaxiStatus.OCCUPIED
            taxi.reset_route([neighbour, taxi.current_node] * 50)

    def test_expired_waiting_request_cancelled(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, max_wait_time_min=2.0)
        request = inject_request(sim, pickup=1, destination=2)
        self._make_all_taxis_busy(sim)
        sim.step()
        sim.step()
        assert request.status == RequestStatus.CANCELLED

    def test_cancelled_request_has_no_waiting_time(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, max_wait_time_min=2.0)
        request = inject_request(sim, pickup=1, destination=2)
        self._make_all_taxis_busy(sim)
        for _ in range(3):
            sim.step()
        assert request.status == RequestStatus.CANCELLED
        assert request.waiting_time_min is None
        assert request.pickup_time is None

    def test_assigned_request_not_cancelled(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, max_wait_time_min=2.0)
        request = inject_request(sim, pickup=50, destination=60)
        for _ in range(5):
            sim.step()
        assert request.status != RequestStatus.CANCELLED


class TestFleetSummary:
    def test_summary_counts_are_consistent(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        sim.run(120)
        s = sim.summary()
        assert s.total_requests == (
            s.completed_trips + s.cancelled_requests + s.pending_requests
        )
        assert s.current_time == pytest.approx(120.0)
        assert s.completed_trips > 0

    def test_average_metrics_positive(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        s = sim.run(120)
        assert s.average_waiting_time_min > 0
        assert s.average_journey_time_min > 0

    def test_fleet_distances_consistent(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city, arrival_rate_per_min=0.5)
        s = sim.run(120)
        assert s.fleet_empty_distance_km + s.fleet_occupied_distance_km == (
            pytest.approx(s.fleet_total_distance_km)
        )

    def test_reproducible_run_with_same_seed(self, city: CityMap) -> None:
        sim_a = make_simulator(city_map=city, arrival_rate_per_min=0.5, seed=11)
        sim_b = make_simulator(city_map=city, arrival_rate_per_min=0.5, seed=11)
        summary_a = sim_a.run(60)
        summary_b = sim_b.run(60)
        assert summary_a == summary_b

    def test_invalid_duration_raises(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city)
        with pytest.raises(ValueError):
            sim.run(0)
        with pytest.raises(ValueError):
            sim.run(-5)

    def test_invalid_step_raises(self, city: CityMap) -> None:
        sim = make_simulator(city_map=city)
        with pytest.raises(ValueError):
            sim.step(0)
