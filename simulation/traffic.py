"""Dynamic traffic simulation.

Each road in the city carries one of three traffic conditions (low, medium,
high) with the agreed travel-time multipliers:

    Travel Time = Base Travel Time x Traffic Multiplier

The ``TrafficManager`` re-samples every road's condition at fixed
simulation-time intervals, writes the resulting current travel times to the
``current_travel_time_min`` edge attribute of the city graph (which Dijkstra
and A* use as their cost metric), and records snapshots of the condition
distribution over time.
"""

import random
from dataclasses import dataclass

import config
from config import (
    ROAD_CONDITION_PROBABILITIES,
    TRAFFIC_MULTIPLIERS,
    TRAFFIC_UPDATE_INTERVAL_MIN,
)
from routing.city_map import CityMap

# Graph edge attribute holding the traffic-adjusted travel time.
CURRENT_TRAVEL_TIME_ATTRIBUTE = "current_travel_time_min"

# Sampling order for condition probabilities (deterministic).
_CONDITION_ORDER = ("low", "medium", "high")


class TrafficCondition:
    """Traffic condition of a road with its travel-time multiplier."""

    def __init__(self, name: str) -> None:
        if name not in TRAFFIC_MULTIPLIERS:
            raise ValueError(
                f"Unknown traffic condition: '{name}'. "
                f"Expected one of {sorted(TRAFFIC_MULTIPLIERS)}"
            )
        self.name = name

    @property
    def multiplier(self) -> float:
        return TRAFFIC_MULTIPLIERS[self.name]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TrafficCondition) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"TrafficCondition({self.name})"


LOW = TrafficCondition("low")
MEDIUM = TrafficCondition("medium")
HIGH = TrafficCondition("high")


@dataclass
class TrafficSnapshot:
    """Condition distribution across all roads at one point in time."""

    time: float
    low_roads: int
    medium_roads: int
    high_roads: int


class TrafficManager:
    """Manages per-road traffic conditions and current travel times."""

    def __init__(
        self,
        city_map: CityMap,
        update_interval_min: float = TRAFFIC_UPDATE_INTERVAL_MIN,
        seed: int | None = None,
    ) -> None:
        config.validate_config()
        config.validate_traffic_config()
        if update_interval_min <= 0:
            raise ValueError(
                f"update_interval_min must be positive, got {update_interval_min}"
            )
        self.city = city_map
        self.update_interval_min = update_interval_min
        self.rng = random.Random(seed)
        self.road_conditions: dict[tuple[int, int], TrafficCondition] = {}
        self.history: list[TrafficSnapshot] = []
        # First automatic update happens one interval after startup; the
        # initial conditions are sampled in __init__.
        self._next_update_time = update_interval_min
        self._resample_all_roads()

    # ------------------------------------------------------------------
    # Condition sampling and application
    # ------------------------------------------------------------------

    def _sample_condition(self) -> TrafficCondition:
        """Sample a road condition from the configured distribution."""
        roll = self.rng.random()
        cumulative = 0.0
        for name in _CONDITION_ORDER:
            cumulative += ROAD_CONDITION_PROBABILITIES[name]
            if roll < cumulative:
                return TrafficCondition(name)
        return TrafficCondition(_CONDITION_ORDER[-1])

    def _resample_all_roads(self) -> None:
        """Assign a fresh condition to every road and apply travel times."""
        for u, v in self.city.graph.edges:
            key = (min(u, v), max(u, v))
            self.road_conditions[key] = self._sample_condition()
        self._apply_conditions()

    def _apply_conditions(self) -> None:
        """Write current travel times to the graph edges."""
        for (u, v), condition in self.road_conditions.items():
            edge = self.city.graph.edges[u, v]
            edge[CURRENT_TRAVEL_TIME_ATTRIBUTE] = (
                edge["base_travel_time_min"] * condition.multiplier
            )

    # ------------------------------------------------------------------
    # Time-driven updates
    # ------------------------------------------------------------------

    def maybe_update(self, current_time: float) -> None:
        """Re-sample all road conditions when an update interval has passed."""
        if current_time < self._next_update_time:
            return
        self._resample_all_roads()
        counts = self.condition_counts()
        self.history.append(
            TrafficSnapshot(
                time=current_time,
                low_roads=counts["low"],
                medium_roads=counts["medium"],
                high_roads=counts["high"],
            )
        )
        while self._next_update_time <= current_time:
            self._next_update_time += self.update_interval_min

    # ------------------------------------------------------------------
    # Access and tracking
    # ------------------------------------------------------------------

    @staticmethod
    def _road_key(u: int, v: int) -> tuple[int, int]:
        return (min(u, v), max(u, v))

    def road_condition(self, u: int, v: int) -> TrafficCondition:
        """Return the current traffic condition of a road."""
        return self.road_conditions[self._road_key(u, v)]

    def current_travel_time(self, u: int, v: int) -> float:
        """Current travel time of a road: base travel time x multiplier."""
        return (
            self.city.graph.edges[u, v]["base_travel_time_min"]
            * self.road_condition(u, v).multiplier
        )

    def set_road_condition(self, u: int, v: int, condition: TrafficCondition) -> None:
        """Force a road's condition (used for scenario setup and tests)."""
        self.road_conditions[self._road_key(u, v)] = condition
        self._apply_conditions()

    def set_all_road_conditions(self, condition: TrafficCondition) -> None:
        """Force the same condition on every road."""
        for key in self.road_conditions:
            self.road_conditions[key] = condition
        self._apply_conditions()

    def condition_counts(self) -> dict[str, int]:
        """Number of roads per traffic condition."""
        counts = {name: 0 for name in _CONDITION_ORDER}
        for condition in self.road_conditions.values():
            counts[condition.name] += 1
        return counts
