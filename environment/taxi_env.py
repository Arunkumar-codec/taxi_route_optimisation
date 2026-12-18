"""Reinforcement learning environment for the taxi fleet simulation.

Wraps ``FleetSimulator`` (Phases 1-3) in an RL-compatible interface.
The same environment is intended to serve both the Q-Learning (Phase 5)
and DQN (Phase 6) implementations.

State representation (``state_size`` floats, all in [0, 1])
----------------------------------------------------------
1. For each of the 16 zones: number of idle taxis currently located in
   the zone, capped at ``STATE_COUNT_CAP`` and normalised by the cap.
2. For each of the 16 zones: number of waiting passenger requests whose
   pickup point lies in the zone, capped and normalised the same way.
3. Busy fraction of the fleet: share of taxis that are not idle (to
   pickup, occupied or repositioning).
4. Urgency: waiting time of the longest-waiting request relative to the
   maximum wait time (0 when no requests are waiting).
5. Episode progress: simulation time relative to the episode duration.

This gives a compact, bounded vector that a DQN can consume directly and
from which Q-Learning state discretisation support can bucket features
(``discretise_state``).

Actions (18 discrete)
---------------------
    0        Dispatch the best feasible taxi-request pair (deterministic
             helper: serves the longest-waiting request first, then the
             earliest request id; assigns it the idle taxi with the lowest
             estimated travel time to the pickup point, ties by lowest
             taxi id).
    1-16     Reposition an eligible idle taxi toward zone (action - 1).
             The eligible taxi is the idle taxi with the lowest estimated
             travel time to the zone's centroid intersection; the taxi
             drives there without a passenger (REPOSITIONING status,
             empty distance) and becomes idle on arrival.
    17       Wait: advance the simulation by one decision interval.

Action masking
--------------
``action_mask()`` returns one boolean per action. Action 0 is feasible
when at least one request is waiting and at least one taxi is idle (the
city network is connected, so a path always exists in that case);
actions 1-16 are feasible when at least one taxi is idle; action 17 is
always feasible. Masked actions executed via ``step`` are handled safely
as a no-op wait and flagged in ``info["invalid_action"]``.

Reward (per decision interval, from actual simulation events)
-------------------------------------------------------------
With weights from ``config.REWARD_WEIGHTS``:

    reward = + trip_completion * trips_completed_in_interval
             - waiting_time * newly_accumulated_waiting_minutes
             - empty_distance * empty_km_in_interval
             - operating_cost * total_km_in_interval
             - cancellation * requests_cancelled_in_interval

Waiting time is charged incrementally: in every interval, each request
that has not yet reached pickup contributes the minutes it waited during
that interval, whether it is still waiting or already assigned to a taxi.
Per-request cumulative minutes are tracked so the same minute is never
counted twice: a picked-up request stops accruing at its pickup time, and
a cancelled request accrues only in the interval in which the
cancellation is first observed. This makes ignoring requests costly
instead of free. Distances are deltas of the fleet's actual recorded
distances. Individual raw components are reported separately in
``info["reward_components"]`` and accumulated per episode.

Termination
-----------
An episode terminates when the simulation reaches the episode duration.
Calling ``step`` after termination raises ``RuntimeError``.
"""

import config
from config import (
    MAX_WAIT_TIME_MIN,
    NUM_TAXIS,
    REQUEST_ARRIVAL_RATE_PER_MIN,
    REWARD_WEIGHTS,
    RL_DECISION_INTERVAL_MIN,
    RL_EPISODE_DURATION_MIN,
    STATE_COUNT_CAP,
)
from routing.algorithms import dijkstra_route
from routing.city_map import CityMap
from simulation.entities import (
    PassengerRequest,
    RequestStatus,
    Taxi,
    TaxiStatus,
)
from simulation.fleet_simulator import FleetSimulator
from simulation.traffic import CURRENT_TRAVEL_TIME_ATTRIBUTE

from environment.actions import (
    DISPATCH_ACTION,
    NUM_ACTIONS,
    WAIT_ACTION,
    action_to_zone,
)


class TaxiFleetEnv:
    """RL environment over the taxi fleet simulation (18 fleet actions)."""

    def __init__(
        self,
        city_map: CityMap | None = None,
        num_taxis: int = NUM_TAXIS,
        arrival_rate_per_min: float = REQUEST_ARRIVAL_RATE_PER_MIN,
        max_wait_time_min: float = MAX_WAIT_TIME_MIN,
        episode_duration_min: float = RL_EPISODE_DURATION_MIN,
        decision_interval_min: float = RL_DECISION_INTERVAL_MIN,
        enable_traffic: bool = True,
        seed: int | None = None,
        initial_positions: list[int] | None = None,
    ) -> None:
        config.validate_config()
        config.validate_simulation_config()
        config.validate_traffic_config()
        config.validate_rl_config()
        if not episode_duration_min > 0:
            raise ValueError(
                f"episode_duration_min must be positive, got "
                f"{episode_duration_min}"
            )
        if not decision_interval_min > 0:
            raise ValueError(
                f"decision_interval_min must be positive, got "
                f"{decision_interval_min}"
            )
        if episode_duration_min < decision_interval_min:
            raise ValueError(
                "episode_duration_min must be at least decision_interval_min"
            )

        # The environment owns its city map unless one is passed in.
        self.city = city_map if city_map is not None else CityMap()
        self.num_taxis = num_taxis
        self.arrival_rate_per_min = arrival_rate_per_min
        self.max_wait_time_min = max_wait_time_min
        self.episode_duration_min = episode_duration_min
        self.decision_interval_min = decision_interval_min
        self.enable_traffic = enable_traffic
        self.base_seed = seed
        self.initial_positions = initial_positions
        self.reward_weights = dict(REWARD_WEIGHTS)
        self.num_actions = NUM_ACTIONS

        self._episode_index = 0
        self.simulator: FleetSimulator | None = None
        self._terminated = False
        self._state: list[float] = []
        self._reset_episode_state()

    # ------------------------------------------------------------------
    # Episode bookkeeping
    # ------------------------------------------------------------------

    def _reset_episode_state(self) -> None:
        """Clear per-episode counters used for reward accounting."""
        # Cumulative waiting minutes already charged per request id, used to
        # charge only newly accumulated minutes in each interval.
        self._waiting_minutes_counted: dict[int, float] = {}
        self._counted_completions: set[int] = set()
        self._counted_cancellations: set[int] = set()
        self._episode_reward = 0.0
        self._episode_components: dict[str, float] = {
            "trips_completed": 0.0,
            "waiting_minutes": 0.0,
            "empty_km": 0.0,
            "total_km": 0.0,
            "cancellations": 0.0,
        }

    # ------------------------------------------------------------------
    # Core RL interface
    # ------------------------------------------------------------------

    def reset(
        self, seed: int | None = None
    ) -> tuple[list[float], dict]:
        """Start a new episode and return the initial state.

        With a fixed base seed and no explicit ``seed``, episodes remain
        reproducible while varying by episode index. Passing ``seed``
        overrides the seed for this episode.
        """
        if seed is None and self.base_seed is not None:
            seed = self.base_seed + self._episode_index
        self._episode_index += 1
        self.simulator = FleetSimulator(
            city_map=self.city,
            num_taxis=self.num_taxis,
            arrival_rate_per_min=self.arrival_rate_per_min,
            max_wait_time_min=self.max_wait_time_min,
            seed=seed,
            initial_positions=self.initial_positions,
            enable_traffic=self.enable_traffic,
            auto_assign=False,  # the RL agent controls dispatch
        )
        self._terminated = False
        self._reset_episode_state()
        self._state = self._compute_state()
        return self._state, {"sim_time": self.simulator.current_time}

    def step(
        self, action: int
    ) -> tuple[list[float], float, bool, dict]:
        """Execute one fleet action and advance one decision interval.

        Returns ``(state, reward, terminated, info)``. Masked actions are
        executed safely as a no-op wait (flagged in ``info``).
        """
        if self._terminated or self.simulator is None:
            raise RuntimeError(
                "Cannot step a terminated environment; call reset() first"
            )
        if not isinstance(action, int) or isinstance(action, bool):
            raise ValueError(f"Action must be an integer, got {action!r}")
        if not 0 <= action < NUM_ACTIONS:
            raise ValueError(
                f"Action must be in [0, {NUM_ACTIONS - 1}], got {action}"
            )

        interval_start = self.simulator.current_time
        empty_before = sum(t.empty_distance_km for t in self.simulator.taxis)
        total_before = sum(t.total_distance_km for t in self.simulator.taxis)

        invalid_action = not self._execute_action(action)

        self.simulator.step(self.decision_interval_min)

        reward, components = self._compute_reward(
            interval_start, empty_before, total_before
        )
        self._episode_reward += reward
        for key, value in components.items():
            self._episode_components[key] += value

        self._state = self._compute_state()
        self._terminated = (
            self.simulator.current_time
            >= self.episode_duration_min - 1e-9
        )
        info = {
            "invalid_action": invalid_action,
            "reward_components": components,
            "episode_reward": self._episode_reward,
            "episode_components": dict(self._episode_components),
            "sim_time": self.simulator.current_time,
        }
        return self._state, reward, self._terminated, info

    @property
    def state_size(self) -> int:
        """Number of float components in the observation vector."""
        return 2 * self.city.num_zones + 3

    @property
    def state(self) -> list[float]:
        """Latest observation vector."""
        return self._state

    # ------------------------------------------------------------------
    # Action execution
    # ------------------------------------------------------------------

    def _execute_action(self, action: int) -> bool:
        """Execute an action; return False when it was infeasible (no-op)."""
        if action == WAIT_ACTION:
            return True
        if action == DISPATCH_ACTION:
            pair = self._best_dispatch_pair()
            if pair is None:
                return False
            taxi, request = pair
            self.simulator.assign_taxi_to_request(taxi, request)
            return True
        zone = action_to_zone(action)
        assert zone is not None  # guaranteed by the step() range check
        return self._execute_reposition(zone)

    def _execute_reposition(self, zone: int) -> bool:
        """Send the eligible idle taxi toward the zone centroid."""
        taxi = self._select_reposition_taxi(zone)
        if taxi is None:
            return False
        target = self.city.zone_centroid(zone)
        if taxi.current_node == target:
            return True  # already at the target: safe no-op
        route = dijkstra_route(
            self.city.graph,
            taxi.current_node,
            target,
            self.simulator.routing_cost_attribute,
        )
        if route is None:  # unreachable (cannot happen on the connected grid)
            return False
        taxi.status = TaxiStatus.REPOSITIONING
        taxi.reset_route(route.path[1:])
        return True

    def _select_reposition_taxi(self, zone: int) -> Taxi | None:
        """Documented rule: the idle taxi with the lowest estimated travel
        time to the zone centroid (None when no taxi is idle)."""
        idle = [t for t in self.simulator.taxis if t.is_available]
        if not idle:
            return None
        target = self.city.zone_centroid(zone)
        best_taxi: Taxi | None = None
        best_time = float("inf")
        for taxi in idle:
            route = dijkstra_route(
                self.city.graph,
                taxi.current_node,
                target,
                self.simulator.routing_cost_attribute,
            )
            if route is None:
                continue
            if route.travel_time_min < best_time:
                best_time = route.travel_time_min
                best_taxi = taxi
        return best_taxi

    def _best_dispatch_pair(self) -> tuple[Taxi, PassengerRequest] | None:
        """Deterministic dispatch helper: best feasible taxi-request pair.

        Documented rule: serve the longest-waiting request first (waiting
        time = simulation time minus request time; earliest request id as
        tie-break); for that request, use the idle taxi with the lowest
        estimated travel time (current traffic) to the pickup point
        (lowest taxi id as tie-break). Returns None when no feasible pair
        exists.
        """
        waiting = [
            r
            for r in self.simulator.requests
            if r.status == RequestStatus.WAITING
        ]
        if not waiting:
            return None
        waiting.sort(
            key=lambda r: (
                -(self.simulator.current_time - r.request_time),
                r.request_id,
            )
        )
        idle = [t for t in self.simulator.taxis if t.is_available]
        for request in waiting:
            best_taxi: Taxi | None = None
            best_time = float("inf")
            for taxi in idle:
                route = dijkstra_route(
                    self.city.graph,
                    taxi.current_node,
                    request.pickup_node,
                    self.simulator.routing_cost_attribute,
                )
                if route is None:
                    continue
                if route.travel_time_min < best_time or (
                    route.travel_time_min == best_time
                    and best_taxi is not None
                    and taxi.taxi_id < best_taxi.taxi_id
                ):
                    best_time = route.travel_time_min
                    best_taxi = taxi
            if best_taxi is not None:
                return best_taxi, request
        return None

    # ------------------------------------------------------------------
    # Action masking
    # ------------------------------------------------------------------

    def action_mask(self) -> list[bool]:
        """Feasibility flag per action (length 18).

        The city network is connected, so a dispatch is feasible whenever
        a request is waiting and a taxi is idle; repositioning is feasible
        whenever a taxi is idle; waiting is always feasible.
        """
        idle_exists = any(t.is_available for t in self.simulator.taxis)
        waiting_exists = any(
            r.status == RequestStatus.WAITING for r in self.simulator.requests
        )
        return [idle_exists and waiting_exists] + [idle_exists] * self.city.num_zones + [True]

    # ------------------------------------------------------------------
    # State representation
    # ------------------------------------------------------------------

    def _compute_state(self) -> list[float]:
        """Build the compact numeric observation (see module docstring)."""
        cap = STATE_COUNT_CAP
        num_zones = self.city.num_zones
        idle_counts = [0] * num_zones
        waiting_counts = [0] * num_zones
        busy = 0
        for taxi in self.simulator.taxis:
            zone = self.city.graph.nodes[taxi.current_node]["zone_id"]
            if taxi.status == TaxiStatus.IDLE:
                idle_counts[zone] += 1
            else:
                busy += 1
        for request in self.simulator.requests:
            if request.status == RequestStatus.WAITING:
                zone = self.city.graph.nodes[request.pickup_node]["zone_id"]
                waiting_counts[zone] += 1
        busy_ratio = busy / self.num_taxis
        waiting_requests = [
            r
            for r in self.simulator.requests
            if r.status == RequestStatus.WAITING
        ]
        if waiting_requests:
            urgency = max(
                (self.simulator.current_time - r.request_time)
                / self.max_wait_time_min
                for r in waiting_requests
            )
        else:
            urgency = 0.0
        progress = self.simulator.current_time / self.episode_duration_min
        state = [
            min(count, cap) / cap for count in idle_counts
        ] + [min(count, cap) / cap for count in waiting_counts]
        state += [busy_ratio, min(urgency, 1.0), min(progress, 1.0)]
        return state

    def discretise_state(self) -> tuple[int, ...]:
        """Compact discrete state for tabular Q-Learning (Phase 5).

        Documented bucketing of the current observation:
          - total idle taxis, bucketed 0..6
          - total waiting requests, bucketed 0..6
          - zone with the most waiting requests (0..15; 16 when none)
          - busy-ratio bucket 0..3 (quarters)
          - urgency bucket 0..3 (quarters of the max wait time)
        """
        state = self._state
        num_zones = self.city.num_zones
        cap = STATE_COUNT_CAP
        idle_total = min(round(sum(state[:num_zones]) * cap), 6)
        waiting_total = min(round(sum(state[num_zones : 2 * num_zones]) * cap), 6)
        waiting_slice = state[num_zones : 2 * num_zones]
        if max(waiting_slice) > 0:
            hot_zone = waiting_slice.index(max(waiting_slice))
        else:
            hot_zone = num_zones  # no demand anywhere
        busy_bucket = min(int(state[-3] * 4), 3)
        urgency_bucket = min(int(state[-2] * 4), 3)
        return (idle_total, waiting_total, hot_zone, busy_bucket, urgency_bucket)

    # ------------------------------------------------------------------
    # Reward accounting
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        interval_start: float,
        empty_before: float,
        total_before: float,
    ) -> tuple[float, dict[str, float]]:
        """Reward from actual simulation events in the finished interval.

        Waiting time is charged incrementally for every request that has
        not yet reached pickup (waiting or assigned): the increase in its
        cumulative waiting minutes since the previous interval is
        penalised now. Picked-up requests stop accruing at pickup time and
        cancelled requests accrue only until the cancellation is observed,
        so no minute is counted twice. Completed trips, cancellations and
        distance deltas are also each attributed to a single interval.
        """
        interval_end = self.simulator.current_time
        trips = 0
        waiting_minutes = 0.0
        cancellations = 0
        for request in self.simulator.requests:
            if (
                request.status == RequestStatus.CANCELLED
                and request.request_id in self._counted_cancellations
            ):
                # Cancellation and its waiting minutes were already
                # charged in an earlier interval.
                continue

            # Incremental waiting minutes since the previous interval.
            if request.pickup_time is not None:
                elapsed_waiting = request.pickup_time - request.request_time
            else:
                elapsed_waiting = interval_end - request.request_time
            already_counted = self._waiting_minutes_counted.get(
                request.request_id, 0.0
            )
            increment = max(0.0, elapsed_waiting - already_counted)
            if increment > 0.0:
                waiting_minutes += increment
                self._waiting_minutes_counted[request.request_id] = (
                    elapsed_waiting
                )

            if (
                request.status == RequestStatus.COMPLETED
                and request.request_id not in self._counted_completions
                and request.completion_time >= interval_start
            ):
                self._counted_completions.add(request.request_id)
                trips += 1
            if (
                request.status == RequestStatus.CANCELLED
                and request.request_id not in self._counted_cancellations
            ):
                self._counted_cancellations.add(request.request_id)
                cancellations += 1

        empty_after = sum(t.empty_distance_km for t in self.simulator.taxis)
        total_after = sum(t.total_distance_km for t in self.simulator.taxis)
        empty_km = empty_after - empty_before
        total_km = total_after - total_before

        weights = self.reward_weights
        reward = (
            weights["trip_completion"] * trips
            - weights["waiting_time"] * waiting_minutes
            - weights["empty_distance"] * empty_km
            - weights["operating_cost"] * total_km
            - weights["cancellation"] * cancellations
        )
        components = {
            "trips_completed": float(trips),
            "waiting_minutes": waiting_minutes,
            "empty_km": empty_km,
            "total_km": total_km,
            "cancellations": float(cancellations),
        }
        return reward, components
