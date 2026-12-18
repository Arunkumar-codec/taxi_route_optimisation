"""Basic fleet simulation: taxis, passenger requests, assignment, movement.

The simulator advances in discrete time steps. Within one step the order of
operations is:

1. Generate new passenger requests (Poisson arrival process).
2. Move taxis along their current routes (pickup and trip-completion events
   fire at their exact arrival times inside the step).
3. Assign idle taxis to waiting requests (FIFO; nearest idle taxi by
   estimated Dijkstra travel time to the pickup point).

Unassigned requests that wait longer than the configured maximum are
cancelled. When traffic is enabled (default), road travel times are the
base travel times multiplied by per-road traffic conditions managed by the
TrafficManager (Phase 3); with traffic disabled, base travel times are used
(Phase 2 behaviour).
"""

import math
import random
from dataclasses import dataclass

import config
from config import (
    MAX_WAIT_TIME_MIN,
    NUM_TAXIS,
    REQUEST_ARRIVAL_RATE_PER_MIN,
    SIMULATION_TIME_STEP_MIN,
)
from routing.algorithms import dijkstra_route
from routing.city_map import CityMap
from simulation.entities import (
    PassengerRequest,
    RequestStatus,
    Taxi,
    TaxiStatus,
)
from simulation.traffic import CURRENT_TRAVEL_TIME_ATTRIBUTE, TrafficManager


@dataclass
class FleetSummary:
    """Aggregated fleet statistics at a point in simulation time."""

    current_time: float
    total_requests: int
    completed_trips: int
    cancelled_requests: int
    pending_requests: int
    average_waiting_time_min: float | None
    average_journey_time_min: float | None
    fleet_total_distance_km: float
    fleet_empty_distance_km: float
    fleet_occupied_distance_km: float

    @property
    def fleet_utilisation(self) -> float:
        """Share of driven distance that carried a passenger (0.0-1.0).

        Returns 0.0 when the fleet has not driven at all.
        """
        if self.fleet_total_distance_km <= 0:
            return 0.0
        return self.fleet_occupied_distance_km / self.fleet_total_distance_km


class FleetSimulator:
    """Simulates a taxi fleet serving continuously arriving passengers."""

    def __init__(
        self,
        city_map: CityMap | None = None,
        num_taxis: int = NUM_TAXIS,
        arrival_rate_per_min: float = REQUEST_ARRIVAL_RATE_PER_MIN,
        max_wait_time_min: float = MAX_WAIT_TIME_MIN,
        seed: int | None = None,
        initial_positions: list[int] | None = None,
        enable_traffic: bool = True,
        traffic_manager: TrafficManager | None = None,
        auto_assign: bool = True,
    ) -> None:
        config.validate_config()
        config.validate_simulation_config()
        if num_taxis < 1:
            raise ValueError(f"num_taxis must be at least 1, got {num_taxis}")
        if arrival_rate_per_min < 0:
            raise ValueError(
                "arrival_rate_per_min must be non-negative, got "
                f"{arrival_rate_per_min}"
            )
        if traffic_manager is not None and not enable_traffic:
            raise ValueError(
                "traffic_manager was provided but enable_traffic is False"
            )

        self.city = city_map if city_map is not None else CityMap()
        self.num_taxis = num_taxis
        self.arrival_rate_per_min = arrival_rate_per_min
        self.max_wait_time_min = max_wait_time_min
        self.enable_traffic = enable_traffic
        if enable_traffic:
            # Traffic re-samples road conditions on its own schedule using
            # its own seeded generator.
            self.traffic_manager = traffic_manager or TrafficManager(
                self.city, seed=seed
            )
            self.routing_cost_attribute = CURRENT_TRAVEL_TIME_ATTRIBUTE
        else:
            self.traffic_manager = None
            self.routing_cost_attribute = "base_travel_time_min"
        self.auto_assign = auto_assign
        self.rng = random.Random(seed)

        self.current_time = 0.0
        self.requests: list[PassengerRequest] = []
        self._next_request_id = 1
        self.taxis = self._create_taxis(initial_positions)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _create_taxis(self, initial_positions: list[int] | None) -> list[Taxi]:
        """Create the taxi fleet.

        By default, taxis are placed at evenly spaced intersections by node
        id (node 0, 10, 20, ... for the default configuration), a simple
        documented initialisation rule. Explicit positions can be passed
        instead; they must be distinct valid intersections.
        """
        node_count = self.city.grid_size * self.city.grid_size
        if initial_positions is None:
            stride = node_count // self.num_taxis
            positions = [i * stride for i in range(self.num_taxis)]
        else:
            positions = initial_positions
        if len(positions) != self.num_taxis:
            raise ValueError(
                f"Expected {self.num_taxis} initial positions, "
                f"got {len(positions)}"
            )
        if len(set(positions)) != self.num_taxis:
            raise ValueError("Initial taxi positions must be distinct")
        for position in positions:
            if position not in self.city.graph:
                raise ValueError(f"Invalid initial taxi position: {position}")
        return [
            Taxi(taxi_id=i, current_node=position)
            for i, position in enumerate(positions)
        ]

    # ------------------------------------------------------------------
    # Request generation (Poisson process)
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_poisson(rng: random.Random, mean: float) -> int:
        """Sample a Poisson count (Knuth's algorithm) without NumPy."""
        if mean <= 0:
            return 0
        threshold = math.exp(-mean)
        count = 0
        probability = 1.0
        while probability > threshold:
            count += 1
            probability *= rng.random()
        return count - 1

    def _generate_requests(self, time_step_min: float) -> None:
        """Generate new passenger requests for one time step."""
        mean = self.arrival_rate_per_min * time_step_min
        for _ in range(self._sample_poisson(self.rng, mean)):
            pickup, destination = self.rng.sample(
                range(self.city.graph.number_of_nodes()), 2
            )
            request = PassengerRequest(
                request_id=self._next_request_id,
                pickup_node=pickup,
                destination_node=destination,
                request_time=self.current_time,
            )
            self._next_request_id += 1
            self.requests.append(request)

    # ------------------------------------------------------------------
    # Assignment
    # ------------------------------------------------------------------

    def _assign_requests(self) -> None:
        """Assign idle taxis to waiting requests.

        Requests are processed in arrival order (FIFO). For each request,
        the idle taxi with the lowest estimated travel time (Dijkstra on
        base travel times) to the pickup point is assigned.
        """
        for request in self.requests:
            if request.status != RequestStatus.WAITING:
                continue
            best_taxi: Taxi | None = None
            best_time: float = float("inf")
            for taxi in self.taxis:
                if not taxi.is_available:
                    continue
                route = dijkstra_route(
                    self.city.graph,
                    taxi.current_node,
                    request.pickup_node,
                    self.routing_cost_attribute,
                )
                if route is None:
                    continue  # taxi cannot reach the pickup point
                if route.travel_time_min < best_time:
                    best_time = route.travel_time_min
                    best_taxi = taxi
            if best_taxi is None:
                continue  # no idle taxi can serve this request now
            self._assign_taxi_to_request(best_taxi, request)

    def _assign_taxi_to_request(
        self, taxi: Taxi, request: PassengerRequest
    ) -> None:
        """Assign an idle taxi to a waiting request and route it."""
        request.status = RequestStatus.ASSIGNED
        request.assigned_taxi_id = taxi.taxi_id
        taxi.passenger_request_id = request.request_id

        if taxi.current_node == request.pickup_node:
            # Taxi is already at the pickup point: passenger boards at once.
            self._handle_pickup_reached(taxi, request, self.current_time)
        else:
            route = dijkstra_route(
                self.city.graph,
                taxi.current_node,
                request.pickup_node,
                self.routing_cost_attribute,
            )
            taxi.status = TaxiStatus.TO_PICKUP
            taxi.reset_route(route.path[1:])

    def assign_taxi_to_request(
        self, taxi: Taxi, request: PassengerRequest
    ) -> None:
        """Public assignment of a specific idle taxi to a waiting request.

        Used by the RL environment's dispatch action, which selects the
        pair itself instead of relying on automatic assignment.
        """
        if taxi.status != TaxiStatus.IDLE:
            raise ValueError(
                f"Taxi {taxi.taxi_id} is not idle (status "
                f"{taxi.status.value})"
            )
        if request.status != RequestStatus.WAITING:
            raise ValueError(
                f"Request {request.request_id} is not waiting (status "
                f"{request.status.value})"
            )
        self._assign_taxi_to_request(taxi, request)

    # ------------------------------------------------------------------
    # Movement and trip events
    # ------------------------------------------------------------------

    def _handle_pickup_reached(
        self, taxi: Taxi, request: PassengerRequest, event_time: float
    ) -> None:
        """Passenger boards the taxi; the taxi routes to the destination."""
        request.status = RequestStatus.PICKUP_REACHED
        request.pickup_time = event_time
        taxi.status = TaxiStatus.OCCUPIED
        route = dijkstra_route(
            self.city.graph,
            taxi.current_node,
            request.destination_node,
            self.routing_cost_attribute,
        )
        taxi.reset_route(route.path[1:])
        if not taxi.route_nodes:
            # Degenerate case: pickup equals destination.
            self._handle_trip_completed(taxi, request, event_time)

    def _handle_trip_completed(
        self, taxi: Taxi, request: PassengerRequest, event_time: float
    ) -> None:
        """Trip finished: record metrics and free the taxi."""
        request.status = RequestStatus.COMPLETED
        request.completion_time = event_time
        taxi.status = TaxiStatus.IDLE
        taxi.passenger_request_id = None
        taxi.completed_trips += 1

    def _edge_travel_time(self, u: int, v: int) -> float:
        """Current travel time of a road segment.

        Uses the traffic-adjusted time when traffic is enabled, otherwise
        the base travel time.
        """
        edge = self.city.graph.edges[u, v]
        if (
            self.traffic_manager is not None
            and CURRENT_TRAVEL_TIME_ATTRIBUTE in edge
        ):
            return edge[CURRENT_TRAVEL_TIME_ATTRIBUTE]
        return edge["base_travel_time_min"]

    def _move_taxi(self, taxi: Taxi, time_step_min: float) -> None:
        """Move one taxi along its route for up to ``time_step_min`` minutes.

        Distance is recorded fractionally as road segments are traversed,
        separately for empty (to pickup) and occupied (with passenger)
        driving. Pickup and trip-completion events fire at their exact
        arrival times inside the step.

        When a taxi enters a road segment it commits that segment's current
        travel time; later traffic changes during the traversal do not
        alter it, keeping movement logically consistent.
        """
        step_start = self.current_time
        remaining = time_step_min
        while remaining > 0 and taxi.route_nodes:
            next_node = taxi.route_nodes[0]
            if taxi.edge_progress_min == 0.0:
                # Entering a new road segment: commit its current travel time.
                taxi.edge_time_min = self._edge_travel_time(
                    taxi.current_node, next_node
                )
            edge_time_min = taxi.edge_time_min
            edge_distance_km = self.city.graph.edges[taxi.current_node, next_node][
                "distance_km"
            ]
            needed = edge_time_min - taxi.edge_progress_min

            traversed = min(remaining, needed)
            distance = edge_distance_km * (traversed / edge_time_min)
            taxi.total_distance_km += distance
            if taxi.status == TaxiStatus.OCCUPIED:
                taxi.occupied_distance_km += distance
            else:
                taxi.empty_distance_km += distance

            if remaining >= needed:
                # Road segment completed this step.
                remaining -= needed
                taxi.current_node = next_node
                taxi.route_nodes.pop(0)
                taxi.edge_progress_min = 0.0
                if not taxi.route_nodes:
                    event_time = step_start + (time_step_min - remaining)
                    if taxi.status == TaxiStatus.TO_PICKUP:
                        request = self._request_by_id(taxi.passenger_request_id)
                        self._handle_pickup_reached(taxi, request, event_time)
                    elif taxi.status == TaxiStatus.OCCUPIED:
                        request = self._request_by_id(taxi.passenger_request_id)
                        self._handle_trip_completed(taxi, request, event_time)
                    elif taxi.status == TaxiStatus.REPOSITIONING:
                        # Reached the repositioning target zone.
                        taxi.status = TaxiStatus.IDLE
            else:
                # Still en route on the current road segment.
                taxi.edge_progress_min += remaining
                remaining = 0.0

    def _request_by_id(self, request_id: int | None) -> PassengerRequest:
        for request in self.requests:
            if request.request_id == request_id:
                return request
        raise ValueError(f"Unknown passenger request id: {request_id}")

    def _cancel_expired_requests(self) -> None:
        """Cancel unassigned requests that waited too long."""
        for request in self.requests:
            if (
                request.status == RequestStatus.WAITING
                and self.current_time - request.request_time
                >= self.max_wait_time_min
            ):
                request.status = RequestStatus.CANCELLED

    # ------------------------------------------------------------------
    # Public simulation interface
    # ------------------------------------------------------------------

    def step(self, time_step_min: float = SIMULATION_TIME_STEP_MIN) -> None:
        """Advance the simulation by one discrete time step."""
        if time_step_min <= 0:
            raise ValueError(
                f"time_step_min must be positive, got {time_step_min}"
            )
        if self.traffic_manager is not None:
            self.traffic_manager.maybe_update(self.current_time)
        self._generate_requests(time_step_min)
        for taxi in self.taxis:
            self._move_taxi(taxi, time_step_min)
        self.current_time += time_step_min
        self._cancel_expired_requests()
        if self.auto_assign:
            self._assign_requests()

    def run(self, duration_min: float) -> FleetSummary:
        """Run the simulation for a duration in minutes using fixed steps."""
        if duration_min <= 0:
            raise ValueError(f"duration_min must be positive, got {duration_min}")
        steps = int(round(duration_min / SIMULATION_TIME_STEP_MIN))
        for _ in range(steps):
            self.step(SIMULATION_TIME_STEP_MIN)
        return self.summary()

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def summary(self) -> FleetSummary:
        """Aggregate actual simulation statistics."""
        completed = [
            r for r in self.requests if r.status == RequestStatus.COMPLETED
        ]
        cancelled = [
            r for r in self.requests if r.status == RequestStatus.CANCELLED
        ]
        waiting_times = [
            r.waiting_time_min for r in completed if r.waiting_time_min is not None
        ]
        journey_times = [
            r.journey_time_min for r in completed if r.journey_time_min is not None
        ]
        return FleetSummary(
            current_time=self.current_time,
            total_requests=len(self.requests),
            completed_trips=len(completed),
            cancelled_requests=len(cancelled),
            pending_requests=len(self.requests)
            - len(completed)
            - len(cancelled),
            average_waiting_time_min=(
                sum(waiting_times) / len(waiting_times) if waiting_times else None
            ),
            average_journey_time_min=(
                sum(journey_times) / len(journey_times) if journey_times else None
            ),
            fleet_total_distance_km=sum(t.total_distance_km for t in self.taxis),
            fleet_empty_distance_km=sum(t.empty_distance_km for t in self.taxis),
            fleet_occupied_distance_km=sum(
                t.occupied_distance_km for t in self.taxis
            ),
        )
