"""UI-independent support for the Phase 7 Streamlit application.

Everything here reuses the existing environment, agents and trainers:

* Random and Nearest Taxi baselines issue existing environment actions.
* Q-Learning and DQN episodes load the saved checkpoints and call the
  agents' greedy policy; no learning update is ever applied.
* Episode statistics come from ``FleetSimulator.summary()`` and the
  environment's own reward stream.

No Streamlit, plotting or pandas dependency is required by this module.
"""

from __future__ import annotations

import csv
import io
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import (
    MAX_WAIT_TIME_MIN,
    REQUEST_ARRIVAL_RATE_PER_MIN,
    REWARD_WEIGHTS,
    RL_DECISION_INTERVAL_MIN,
    RL_EPISODE_DURATION_MIN,
)
from environment.actions import (
    DISPATCH_ACTION,
    NUM_ACTIONS,
    WAIT_ACTION,
    describe_action,
)
from environment.taxi_env import TaxiFleetEnv
from simulation.entities import RequestStatus, TaxiStatus

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_POLICY = "Random"
NEAREST_POLICY = "Nearest Taxi"
Q_LEARNING_POLICY = "Q-Learning"
DQN_POLICY = "DQN"
POLICIES = (RANDOM_POLICY, NEAREST_POLICY, Q_LEARNING_POLICY, DQN_POLICY)

ORIGINAL_VARIANT = "Original"
REFINED_VARIANT = "Refined"
VARIANTS = (ORIGINAL_VARIANT, REFINED_VARIANT)

# Saved checkpoints created in Phases 5, 6 and 6A.
CHECKPOINT_VARIANTS: dict[tuple[str, str], str] = {
    (Q_LEARNING_POLICY, ORIGINAL_VARIANT): (
        "models/q_learning/q_learning_seed123_ep60.json"
    ),
    (Q_LEARNING_POLICY, REFINED_VARIANT): (
        "models/q_learning/q_learning_refined_seed123.json"
    ),
    (DQN_POLICY, ORIGINAL_VARIANT): "models/dqn/dqn_seed123_ep60.pt",
    (DQN_POLICY, REFINED_VARIANT): "models/dqn/dqn_refined_seed123.pt",
}

METRIC_FIELDS = (
    "total_reward",
    "total_requests",
    "completed_trips",
    "cancelled_requests",
    "pending_requests",
    "average_waiting_time_min",
    "average_journey_time_min",
    "fleet_total_distance_km",
    "fleet_empty_distance_km",
    "fleet_occupied_distance_km",
    "fleet_utilisation",
    "operating_cost",
)


@dataclass(frozen=True)
class Scenario:
    """A concrete simulation scenario shared by every policy."""

    seed: int
    arrival_rate_per_min: float = REQUEST_ARRIVAL_RATE_PER_MIN
    traffic: bool = True
    episode_duration_min: float = RL_EPISODE_DURATION_MIN
    decision_interval_min: float = RL_DECISION_INTERVAL_MIN
    max_wait_time_min: float = MAX_WAIT_TIME_MIN

    def make_env(self) -> TaxiFleetEnv:
        return TaxiFleetEnv(
            arrival_rate_per_min=self.arrival_rate_per_min,
            max_wait_time_min=self.max_wait_time_min,
            episode_duration_min=self.episode_duration_min,
            decision_interval_min=self.decision_interval_min,
            enable_traffic=self.traffic,
            seed=self.seed,
        )


@dataclass
class EpisodeResult:
    """Actual metrics and decisions from one simulated episode."""

    policy: str
    seed: int
    steps: int
    total_reward: float
    total_requests: int
    completed_trips: int
    cancelled_requests: int
    pending_requests: int
    average_waiting_time_min: float | None
    average_journey_time_min: float | None
    fleet_total_distance_km: float
    fleet_empty_distance_km: float
    fleet_occupied_distance_km: float
    fleet_utilisation: float
    operating_cost: float
    action_counts: list[int] = field(default_factory=lambda: [0] * NUM_ACTIONS)
    decisions: list[str] = field(default_factory=list)
    taxi_status_counts: dict[str, int] = field(default_factory=dict)
    traffic_counts: dict[str, int | bool] = field(default_factory=dict)
    checkpoint: str | None = None
    variant: str | None = None
    epsilon: float | None = None
    model_unchanged: bool | None = None


def checkpoint_path(algorithm: str, variant: str) -> Path:
    """Resolve a named checkpoint to an absolute path."""
    try:
        relative = CHECKPOINT_VARIANTS[(algorithm, variant)]
    except KeyError as exc:
        raise ValueError(
            f"Unknown checkpoint {algorithm!r} / {variant!r}"
        ) from exc
    return PROJECT_ROOT / relative


def checkpoint_info(algorithm: str, variant: str) -> dict:
    """Read checkpoint metadata without running a simulation."""
    path = checkpoint_path(algorithm, variant)
    info: dict = {
        "algorithm": algorithm,
        "variant": variant,
        "file": path.relative_to(PROJECT_ROOT).as_posix(),
        "exists": path.exists(),
    }
    if not path.exists():
        return info
    info["size_bytes"] = path.stat().st_size
    if algorithm == Q_LEARNING_POLICY:
        payload = json.loads(path.read_text(encoding="utf-8"))
        params = payload.get("hyperparameters", {})
        info.update(
            {
                "training_episodes": payload.get("training_episodes"),
                "q_table_states": len(payload.get("q_table", {})),
                "epsilon": params.get("epsilon_start"),
                "learning_rate": params.get("learning_rate"),
                "discount_factor": params.get("discount_factor"),
                "epsilon_decay": params.get("epsilon_decay"),
            }
        )
    elif algorithm == DQN_POLICY:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = payload.get("metadata", {})
        params = payload.get("hyperparameters", {})
        info.update(
            {
                "training_episodes": metadata.get("training_episodes"),
                "average_reward": metadata.get("average_reward"),
                "average_loss": metadata.get("average_loss"),
                "epsilon": payload.get("epsilon"),
                "train_steps": payload.get("train_steps"),
                "architecture": payload.get("hidden_sizes"),
                "learning_rate": params.get("learning_rate"),
                "discount_factor": params.get("discount_factor"),
                "batch_size": params.get("batch_size"),
            }
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm!r}")
    return info


def all_checkpoint_info() -> list[dict]:
    """Metadata for all four preserved/refined checkpoints."""
    return [
        checkpoint_info(algorithm, variant)
        for (algorithm, variant) in CHECKPOINT_VARIANTS
    ]


def _feasible_actions(mask: list[bool]) -> list[int]:
    feasible = [action for action, allowed in enumerate(mask) if allowed]
    if not feasible:
        raise ValueError("No feasible actions available (empty mask)")
    return feasible


def baseline_action(env: TaxiFleetEnv, policy: str, rng: random.Random) -> int:
    """Action for a baseline policy using the existing action space.

    Nearest Taxi uses the environment's documented dispatch helper, which
    serves the longest-waiting request with the nearest idle taxi; when no
    dispatch is feasible it waits.
    """
    mask = env.action_mask()
    if policy == RANDOM_POLICY:
        return rng.choice(_feasible_actions(mask))
    if policy == NEAREST_POLICY:
        return DISPATCH_ACTION if mask[DISPATCH_ACTION] else WAIT_ACTION
    raise ValueError(f"Unsupported baseline policy: {policy!r}")


def _q_table_signature(agent) -> tuple:
    return tuple(
        sorted(
            (state, tuple(values)) for state, values in agent.q_table.items()
        )
    )


def _dqn_signature(agent) -> dict:
    return {
        name: tensor.detach().clone()
        for name, tensor in agent.online_network.state_dict().items()
    }


def _dqn_unchanged(agent, signature: dict) -> bool:
    import torch

    return all(
        torch.equal(tensor, signature[name])
        for name, tensor in agent.online_network.state_dict().items()
    )


def _summary_metrics(env: TaxiFleetEnv) -> dict:
    summary = env.simulator.summary()
    return {
        "total_requests": summary.total_requests,
        "completed_trips": summary.completed_trips,
        "cancelled_requests": summary.cancelled_requests,
        "pending_requests": summary.pending_requests,
        "average_waiting_time_min": summary.average_waiting_time_min,
        "average_journey_time_min": summary.average_journey_time_min,
        "fleet_total_distance_km": summary.fleet_total_distance_km,
        "fleet_empty_distance_km": summary.fleet_empty_distance_km,
        "fleet_occupied_distance_km": summary.fleet_occupied_distance_km,
        "fleet_utilisation": summary.fleet_utilisation,
        "operating_cost": (
            summary.fleet_total_distance_km
            * REWARD_WEIGHTS["operating_cost"]
        ),
    }


def taxi_status_counts(env: TaxiFleetEnv) -> dict[str, int]:
    counts = {status.value: 0 for status in TaxiStatus}
    for taxi in env.simulator.taxis:
        counts[taxi.status.value] += 1
    return counts


def traffic_counts(env: TaxiFleetEnv) -> dict[str, int | bool]:
    manager = env.simulator.traffic_manager
    if manager is None:
        return {"enabled": False, "low": 0, "medium": 0, "high": 0}
    return {"enabled": True, **manager.condition_counts()}


def run_episode(
    policy: str,
    scenario: Scenario,
    checkpoint: Path | str | None = None,
    variant: str | None = None,
) -> EpisodeResult:
    """Run one episode with a baseline or a saved greedy model.

    Model parameters are never updated. For Q-Learning and DQN the module
    verifies that the loaded parameters are identical before and after the
    episode and reports the result in ``model_unchanged``.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy!r}")
    if policy in (Q_LEARNING_POLICY, DQN_POLICY) and checkpoint is None:
        raise ValueError(f"{policy} requires a checkpoint path")

    env = scenario.make_env()
    env.reset()
    rng = random.Random(scenario.seed)

    agent = None
    state = None
    signature = None
    model_unchanged: bool | None = None
    epsilon: float | None = None

    if policy == Q_LEARNING_POLICY:
        from agents.q_learning_agent import QLearningAgent

        agent = QLearningAgent.load(str(checkpoint), seed=scenario.seed)
        state = env.discretise_state()
        signature = _q_table_signature(agent)
        epsilon = agent.epsilon
    elif policy == DQN_POLICY:
        from agents.dqn_agent import DQNAgent

        agent = DQNAgent.load(
            str(checkpoint), state_size=env.state_size, seed=scenario.seed
        )
        state = env.state
        signature = _dqn_signature(agent)
        epsilon = agent.epsilon

    action_counts = [0] * NUM_ACTIONS
    decisions: list[str] = []
    total_reward = 0.0
    terminated = False
    while not terminated:
        mask = env.action_mask()
        if policy == RANDOM_POLICY:
            action = baseline_action(env, RANDOM_POLICY, rng)
        elif policy == NEAREST_POLICY:
            action = baseline_action(env, NEAREST_POLICY, rng)
        elif policy == Q_LEARNING_POLICY:
            action = agent.select_action(state, mask, training=False)
        else:
            action = agent.select_action(state, mask, training=False)

        decisions.append(
            f"t={env.simulator.current_time:05.1f}  "
            f"{describe_action(action)}"
        )
        _, reward, terminated, _ = env.step(action)
        total_reward += reward
        action_counts[action] += 1

        if policy == Q_LEARNING_POLICY:
            state = env.discretise_state()
        elif policy == DQN_POLICY:
            state = env.state

    if policy == Q_LEARNING_POLICY:
        model_unchanged = signature == _q_table_signature(agent)
    elif policy == DQN_POLICY:
        model_unchanged = _dqn_unchanged(agent, signature)

    metrics = _summary_metrics(env)
    return EpisodeResult(
        policy=policy,
        seed=scenario.seed,
        steps=sum(action_counts),
        total_reward=total_reward,
        action_counts=action_counts,
        decisions=decisions,
        taxi_status_counts=taxi_status_counts(env),
        traffic_counts=traffic_counts(env),
        checkpoint=(
            Path(checkpoint).name if checkpoint is not None else None
        ),
        variant=variant,
        epsilon=epsilon,
        model_unchanged=model_unchanged,
        **metrics,
    )


def advance_live(
    env: TaxiFleetEnv,
    policy: str,
    rng: random.Random,
    steps: int,
) -> list[dict]:
    """Advance an existing live environment by up to ``steps`` decisions."""
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if policy not in (RANDOM_POLICY, NEAREST_POLICY):
        raise ValueError(
            "Live simulation supports the Random and Nearest Taxi baselines"
        )
    events: list[dict] = []
    for _ in range(steps):
        if env._terminated or env.simulator is None:
            break
        action = baseline_action(env, policy, rng)
        sim_time = env.simulator.current_time
        _, reward, terminated, info = env.step(action)
        events.append(
            {
                "time": sim_time,
                "action": action,
                "description": describe_action(action),
                "reward": reward,
                "trips": info["reward_components"]["trips_completed"],
                "cancellations": info["reward_components"][
                    "cancellations"
                ],
                "terminated": terminated,
            }
        )
    return events


def live_summary(env: TaxiFleetEnv) -> dict:
    """Current live-simulation statistics for display."""
    summary = env.simulator.summary()
    return {
        "current_time": summary.current_time,
        "total_requests": summary.total_requests,
        "completed_trips": summary.completed_trips,
        "cancelled_requests": summary.cancelled_requests,
        "pending_requests": summary.pending_requests,
        "average_waiting_time_min": summary.average_waiting_time_min,
        "average_journey_time_min": summary.average_journey_time_min,
        "fleet_total_distance_km": summary.fleet_total_distance_km,
        "fleet_empty_distance_km": summary.fleet_empty_distance_km,
        "fleet_utilisation": summary.fleet_utilisation,
        "taxi_status_counts": taxi_status_counts(env),
        "traffic_counts": traffic_counts(env),
        "terminated": env._terminated,
    }


def taxi_rows(env: TaxiFleetEnv) -> list[dict]:
    """Per-taxi rows for the live-simulation table."""
    rows = []
    for taxi in env.simulator.taxis:
        rows.append(
            {
                "taxi": taxi.taxi_id,
                "status": taxi.status.value,
                "node": taxi.current_node,
                "zone": env.city.graph.nodes[taxi.current_node]["zone_id"],
                "passenger": taxi.passenger_request_id,
                "route_nodes": len(taxi.route_nodes),
                "total_km": round(taxi.total_distance_km, 3),
                "empty_km": round(taxi.empty_distance_km, 3),
            }
        )
    return rows


def request_rows(
    env: TaxiFleetEnv, limit: int = 20
) -> list[dict]:
    """Most recent passenger requests for the live-simulation table."""
    rows = []
    current_time = env.simulator.current_time
    for request in env.simulator.requests[-limit:]:
        if request.status in (
            RequestStatus.WAITING,
            RequestStatus.ASSIGNED,
        ):
            waiting = current_time - request.request_time
        else:
            waiting = request.waiting_time_min
        rows.append(
            {
                "request": request.request_id,
                "status": request.status.value,
                "pickup": request.pickup_node,
                "destination": request.destination_node,
                "taxi": request.assigned_taxi_id,
                "waiting_min": (
                    round(waiting, 2) if waiting is not None else None
                ),
            }
        )
    return rows


def aggregate_results(results: list[EpisodeResult]) -> list[dict]:
    """Mean metrics per policy, preserving the canonical policy order."""
    rows = []
    for policy in POLICIES:
        subset = [result for result in results if result.policy == policy]
        if not subset:
            continue
        row: dict = {
            "policy": policy,
            "episodes": len(subset),
            "seeds": ",".join(str(result.seed) for result in subset),
        }
        for name in METRIC_FIELDS:
            values = [
                getattr(result, name)
                for result in subset
                if getattr(result, name) is not None
            ]
            row[name] = sum(values) / len(values) if values else None
        row["model_unchanged"] = (
            all(result.model_unchanged for result in subset)
            if subset[0].model_unchanged is not None
            else None
        )
        rows.append(row)
    return rows


def results_csv(results: list[EpisodeResult]) -> str:
    """Per-episode evaluation results as CSV text."""
    fields = [
        "policy",
        "seed",
        "steps",
        *METRIC_FIELDS,
        "checkpoint",
        "variant",
        "model_unchanged",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for result in results:
        writer.writerow(
            {
                "policy": result.policy,
                "seed": result.seed,
                "steps": result.steps,
                "checkpoint": result.checkpoint or "",
                "variant": result.variant or "",
                "model_unchanged": result.model_unchanged,
                **{
                    name: getattr(result, name)
                    for name in METRIC_FIELDS
                },
            }
        )
    return buffer.getvalue()


def aggregate_csv(rows: list[dict]) -> str:
    """Aggregated evaluation table as CSV text."""
    fields = [
        "policy",
        "episodes",
        "seeds",
        *METRIC_FIELDS,
        "model_unchanged",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                **{name: row.get(name) for name in fields},
            }
        )
    return buffer.getvalue()


def episode_as_dict(result: EpisodeResult) -> dict:
    """Plain dict without the long decision log (for tables)."""
    data = asdict(result)
    data.pop("decisions", None)
    data.pop("action_counts", None)
    return data
