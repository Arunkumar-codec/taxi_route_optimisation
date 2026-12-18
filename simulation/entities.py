"""Simulation entities: taxis and passenger requests.

Defines the taxi status lifecycle, the passenger request lifecycle and the
statistics tracked for each taxi, following DEVELOPMENT_RULES.md Section 7.

Taxi statuses:            Idle -> To pickup -> Occupied -> Idle ...
Passenger request lifecycle:
    Waiting -> Assigned -> Pickup reached -> Completed
    (or Waiting -> Cancelled when unassigned for too long)
"""

from dataclasses import dataclass, field
from enum import Enum


class TaxiStatus(Enum):
    """Lifecycle statuses of a taxi.

    Idle -> To pickup -> Occupied -> Idle is the passenger-service cycle
    (Phase 2). Idle -> Repositioning -> Idle is the RL repositioning cycle
    (Phase 4); a repositioning taxi drives without a passenger and is not
    available for dispatch until it reaches its target zone.
    """

    IDLE = "idle"
    TO_PICKUP = "to_pickup"
    OCCUPIED = "occupied"
    REPOSITIONING = "repositioning"


class RequestStatus(Enum):
    """Lifecycle statuses of a passenger request."""

    WAITING = "waiting"
    ASSIGNED = "assigned"
    PICKUP_REACHED = "pickup_reached"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass
class Taxi:
    """A taxi operating on the city network.

    ``current_node`` is always a valid city intersection. While moving, the
    taxi follows ``route_nodes`` (the intersections still to visit) and
    ``edge_progress_min`` records how much travel time has already been
    spent on the road segment towards the next node in ``route_nodes``.
    """

    taxi_id: int
    current_node: int
    status: TaxiStatus = TaxiStatus.IDLE
    route_nodes: list[int] = field(default_factory=list)
    edge_progress_min: float = 0.0
    # Travel time committed when the taxi entered its current road segment;
    # traffic changes during the traversal do not alter it.
    edge_time_min: float = 0.0
    passenger_request_id: int | None = None

    # Statistics (all distances in km, times in minutes).
    completed_trips: int = 0
    total_distance_km: float = 0.0
    empty_distance_km: float = 0.0  # driven without a passenger on board
    occupied_distance_km: float = 0.0  # driven with a passenger on board

    @property
    def is_available(self) -> bool:
        """An idle taxi can receive a new assignment."""
        return self.status == TaxiStatus.IDLE

    def reset_route(self, next_nodes: list[int]) -> None:
        """Replace the taxi's remaining route with a new one."""
        self.route_nodes = list(next_nodes)
        self.edge_progress_min = 0.0
        self.edge_time_min = 0.0


@dataclass
class PassengerRequest:
    """A passenger trip request on the city network."""

    request_id: int
    pickup_node: int
    destination_node: int
    request_time: float  # simulation time when the request was made
    status: RequestStatus = RequestStatus.WAITING
    assigned_taxi_id: int | None = None
    pickup_time: float | None = None
    completion_time: float | None = None

    @property
    def waiting_time_min(self) -> float | None:
        """Time from request to pickup (or to cancellation if cancelled)."""
        if self.status == RequestStatus.CANCELLED:
            return None
        if self.pickup_time is None:
            return None
        return self.pickup_time - self.request_time

    @property
    def journey_time_min(self) -> float | None:
        """Time from pickup to destination; only for completed trips."""
        if self.pickup_time is None or self.completion_time is None:
            return None
        return self.completion_time - self.pickup_time
