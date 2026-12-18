"""Streamlit interface for the taxi fleet reinforcement-learning project.

Phase 7 exposes exactly five sections:

1. Overview Dashboard
2. RL Training
3. Live Fleet Simulation
4. Trained Model Inference
5. Evaluation and Reports

Every number, chart and position comes from the existing environment,
trainers, agents and saved checkpoints. The application never rewrites the
preserved model files and never trains during inference.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict

import pandas as pd
import streamlit as st

import config
from application.rendering import legend_html, render_city_svg
from application.simulation_runner import (
    DQN_POLICY,
    NEAREST_POLICY,
    ORIGINAL_VARIANT,
    Q_LEARNING_POLICY,
    RANDOM_POLICY,
    REFINED_VARIANT,
    VARIANTS,
    Scenario,
    advance_live,
    aggregate_csv,
    aggregate_results,
    checkpoint_path,
    episode_as_dict,
    live_summary,
    request_rows,
    results_csv,
    run_episode,
    taxi_rows,
)
from environment.actions import NUM_ACTIONS, describe_action

SECTIONS = [
    "1. Overview Dashboard",
    "2. RL Training",
    "3. Live Fleet Simulation",
    "4. Trained Model Inference",
    "5. Evaluation and Reports",
]

KNOWN_LIMITATIONS = (
    "The supplied checkpoints are 60-episode demonstration runs and are "
    "not converged. On fresh scenarios (seeds 201-203) the refined "
    "Q-Learning checkpoint completed fewer trips than the original, and "
    "both DQN checkpoints still wait on most decisions. High cancellation "
    "counts reflect the saturated 0.5 requests/minute scenario. Average "
    "waiting/journey times describe completed trips only. No result here "
    "is a claim of optimal or superior performance."
)


def _fmt(value, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:,.{digits}f}{suffix}"


def _display_or_na(value):
    """Display a stored value unchanged, or 'n/a' when it is unavailable."""
    return "n/a" if value is None else value


@st.cache_data(show_spinner=False)
def _overview_result(
    seed: int, arrival: float, traffic: bool, duration: int
):
    scenario = Scenario(
        seed=seed,
        arrival_rate_per_min=arrival,
        traffic=traffic,
        episode_duration_min=float(duration),
    )
    return run_episode(NEAREST_POLICY, scenario)


@st.cache_data(show_spinner=False)
def _checkpoint_metadata(algorithm: str, variant: str) -> dict:
    from application.simulation_runner import checkpoint_info

    return checkpoint_info(algorithm, variant)


def _metric_row(items: list[tuple[str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        column.metric(label, value)


def _parse_seeds(text: str) -> list[int]:
    seeds = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not seeds:
        raise ValueError("Enter at least one integer seed")
    if len(seeds) > 5:
        raise ValueError("Use at most five seeds for a responsive evaluation")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    return seeds


# ----------------------------------------------------------------------
# 1. Overview
# ----------------------------------------------------------------------

def render_overview() -> None:
    st.title("Overview Dashboard")
    st.caption(
        "Figures below are measured from an actual Nearest Taxi simulation, "
        "not cached demonstration values. Change the scenario settings to "
        "rerun it."
    )

    with st.expander("Scenario settings", expanded=False):
        columns = st.columns(4)
        seed = columns[0].number_input(
            "Seed", min_value=0, max_value=100_000, value=42, step=1,
            key="overview_seed",
        )
        arrival = columns[1].slider(
            "Requests per minute", 0.1, 1.0, 0.5, 0.1,
            key="overview_arrival",
        )
        traffic = columns[2].checkbox(
            "Traffic enabled", value=True, key="overview_traffic"
        )
        duration = columns[3].number_input(
            "Duration (min)", min_value=30, max_value=240, value=120,
            step=30, key="overview_duration",
        )

    result = _overview_result(
        int(seed), float(arrival), bool(traffic), int(duration)
    )

    _metric_row(
        [
            ("Total taxis", str(config.NUM_TAXIS)),
            ("Passenger requests", str(result.total_requests)),
            ("Completed trips", str(result.completed_trips)),
            ("Waiting / pending", str(result.pending_requests)),
        ]
    )
    _metric_row(
        [
            ("Cancelled requests", str(result.cancelled_requests)),
            (
                "Average waiting time",
                _fmt(result.average_waiting_time_min, 2, " min"),
            ),
            ("Fleet utilisation", f"{result.fleet_utilisation:.1%}"),
            (
                "Empty distance",
                _fmt(result.fleet_empty_distance_km, 1, " km"),
            ),
        ]
    )
    _metric_row(
        [
            (
                "Total distance",
                _fmt(result.fleet_total_distance_km, 1, " km"),
            ),
            (
                "Operating cost (reward units)",
                _fmt(result.operating_cost, 1),
            ),
            ("Episode reward", _fmt(result.total_reward, 1)),
        ]
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Taxi status at scenario end")
        status_rows = [
            {"status": status.replace("_", " ").title(), "taxis": count}
            for status, count in result.taxi_status_counts.items()
        ]
        st.dataframe(
            pd.DataFrame(status_rows), width="stretch", hide_index=True
        )
    with right:
        st.subheader("Traffic conditions")
        counts = result.traffic_counts
        if counts.get("enabled"):
            _metric_row(
                [
                    ("Low", str(counts["low"])),
                    ("Medium", str(counts["medium"])),
                    ("High", str(counts["high"])),
                ]
            )
            st.caption("Number of roads in each condition at scenario end.")
        else:
            st.info("Traffic is disabled for this scenario.")

    st.info(
        "Average waiting time uses completed trips only. 'Waiting / pending' "
        "includes requests still waiting or already assigned at the end of "
        "the scenario. Operating cost is total distance multiplied by the "
        "configured operating-cost reward weight."
    )


# ----------------------------------------------------------------------
# 2. RL Training
# ----------------------------------------------------------------------

def render_training() -> None:
    st.title("RL Training")
    st.caption(
        "Train Q-Learning or DQN on the existing environment. Charts use the "
        "actual per-episode metrics returned by the trainers."
    )

    algorithm = st.radio(
        "Algorithm",
        [Q_LEARNING_POLICY, DQN_POLICY],
        horizontal=True,
        key="training_algorithm",
    )

    with st.form("training_form"):
        columns = st.columns(4)
        episodes = columns[0].number_input(
            "Episodes", min_value=1, max_value=60, value=10, step=1
        )
        seed = columns[1].number_input(
            "Seed", min_value=0, max_value=100_000, value=123, step=1
        )
        arrival = columns[2].slider(
            "Requests per minute", 0.1, 1.0, 0.5, 0.1
        )
        duration = columns[3].number_input(
            "Episode duration (min)", min_value=30, max_value=240,
            value=240, step=30,
        )
        traffic = st.checkbox("Traffic enabled", value=True)

        st.markdown("**Learning parameters**")
        columns = st.columns(4)
        if algorithm == Q_LEARNING_POLICY:
            learning_rate = columns[0].number_input(
                "Learning rate", min_value=0.0001, max_value=1.0,
                value=float(config.Q_LEARNING_RATE), step=0.0001,
                format="%.4f",
            )
            discount = columns[1].number_input(
                "Discount factor", min_value=0.0, max_value=0.9999,
                value=float(config.Q_DISCOUNT_FACTOR), step=0.01,
                format="%.2f",
            )
            epsilon_start = columns[2].slider(
                "Epsilon start", 0.0, 1.0, float(config.Q_EPSILON_START), 0.05
            )
            epsilon_min = columns[3].slider(
                "Epsilon minimum", 0.0, 1.0, float(config.Q_EPSILON_MIN), 0.01
            )
            epsilon_decay = st.number_input(
                "Epsilon decay per episode", min_value=0.001,
                max_value=1.0, value=float(config.Q_EPSILON_DECAY),
                step=0.001, format="%.3f",
            )
            dqn_params = None
        else:
            learning_rate = columns[0].number_input(
                "Learning rate", min_value=0.00001, max_value=1.0,
                value=float(config.DQN_LEARNING_RATE), step=0.0001,
                format="%.5f",
            )
            discount = columns[1].number_input(
                "Discount factor", min_value=0.0, max_value=0.9999,
                value=float(config.DQN_DISCOUNT_FACTOR), step=0.01,
                format="%.2f",
            )
            epsilon_start = columns[2].slider(
                "Epsilon start", 0.0, 1.0, float(config.DQN_EPSILON_START), 0.05
            )
            epsilon_min = columns[3].slider(
                "Epsilon minimum", 0.0, 1.0, float(config.DQN_EPSILON_MIN), 0.01
            )
            columns = st.columns(4)
            epsilon_decay = columns[0].number_input(
                "Epsilon decay per episode", min_value=0.001,
                max_value=1.0, value=float(config.DQN_EPSILON_DECAY),
                step=0.001, format="%.3f",
            )
            batch_size = columns[1].number_input(
                "Batch size", min_value=8, max_value=512,
                value=int(config.DQN_BATCH_SIZE), step=8,
            )
            replay_capacity = columns[2].number_input(
                "Replay capacity", min_value=100, max_value=100_000,
                value=int(config.DQN_REPLAY_CAPACITY), step=1000,
            )
            target_update = columns[3].number_input(
                "Target update frequency", min_value=10, max_value=5000,
                value=int(config.DQN_TARGET_UPDATE_FREQUENCY), step=50,
            )
            dqn_params = {
                "batch_size": int(batch_size),
                "replay_capacity": int(replay_capacity),
                "target_update_frequency": int(target_update),
            }

        submitted = st.form_submit_button(
            f"Start {algorithm} training", type="primary"
        )

    if submitted:
        if epsilon_min > epsilon_start:
            st.error("Epsilon minimum must not exceed epsilon start.")
        else:
            scenario = Scenario(
                seed=int(seed),
                arrival_rate_per_min=float(arrival),
                traffic=bool(traffic),
                episode_duration_min=float(duration),
            )
            env = scenario.make_env()
            start = time.time()
            try:
                with st.spinner(
                    f"Training {algorithm} for {int(episodes)} episodes..."
                ):
                    if algorithm == Q_LEARNING_POLICY:
                        from agents.q_learning_agent import QLearningAgent
                        from training.q_learning_trainer import (
                            train_q_learning,
                        )

                        agent = QLearningAgent(
                            learning_rate=float(learning_rate),
                            discount_factor=float(discount),
                            epsilon_start=float(epsilon_start),
                            epsilon_min=float(epsilon_min),
                            epsilon_decay=float(epsilon_decay),
                            seed=int(seed),
                        )
                        training = train_q_learning(
                            env, int(episodes), agent=agent
                        )
                        extra = {
                            "Q-table states": len(agent.q_table),
                            "Training decisions": sum(
                                episode.steps
                                for episode in training.episodes
                            ),
                        }
                    else:
                        from agents.dqn_agent import DQNAgent
                        from training.dqn_trainer import train_dqn

                        agent = DQNAgent(
                            state_size=env.state_size,
                            learning_rate=float(learning_rate),
                            discount_factor=float(discount),
                            epsilon_start=float(epsilon_start),
                            epsilon_min=float(epsilon_min),
                            epsilon_decay=float(epsilon_decay),
                            seed=int(seed),
                            **dqn_params,
                        )
                        training = train_dqn(
                            env, int(episodes), agent=agent
                        )
                        extra = {
                            "Gradient steps": agent.train_steps,
                            "Network parameters": sum(
                                parameter.numel()
                                for parameter in agent.online_network.parameters()
                            ),
                        }
                    elapsed = time.time() - start
            except (ValueError, RuntimeError) as exc:
                st.error(f"Training failed: {exc}")
            else:
                st.session_state["training_run"] = {
                    "algorithm": algorithm,
                    "episodes": [
                        asdict(episode) for episode in training.episodes
                    ],
                    "moving_average": training.moving_average(window=10),
                    "elapsed": elapsed,
                    "final_epsilon": training.final_epsilon,
                    "extra": extra,
                    "parameters": {
                        "episodes": int(episodes),
                        "seed": int(seed),
                        "requests_per_min": float(arrival),
                        "traffic": bool(traffic),
                        "duration_min": int(duration),
                        "learning_rate": float(learning_rate),
                        "discount_factor": float(discount),
                        "epsilon_start": float(epsilon_start),
                        "epsilon_min": float(epsilon_min),
                        "epsilon_decay": float(epsilon_decay),
                    },
                }

    run = st.session_state.get("training_run")
    if not run:
        st.info(
            "Choose parameters and start training. Ten episodes keeps the "
            "interactive run quick; 60 reproduces the Phase 5/6 scale."
        )
        return

    st.divider()
    st.subheader(f"Latest run: {run['algorithm']}")
    rewards = [episode["total_reward"] for episode in run["episodes"]]
    _metric_row(
        [
            ("Episodes", str(len(rewards))),
            ("First 10 avg reward", _fmt(sum(rewards[:10]) / len(rewards[:10]), 1)),
            ("Last 10 avg reward", _fmt(sum(rewards[-10:]) / len(rewards[-10:]), 1)),
            ("Best episode", _fmt(max(rewards), 1)),
        ]
    )
    _metric_row(
        [
            ("Final epsilon", _fmt(run["final_epsilon"], 3)),
            ("Wall time", _fmt(run["elapsed"], 1, " s")),
        ]
        + [(label, str(value)) for label, value in run["extra"].items()]
    )

    frame = pd.DataFrame(run["episodes"])
    frame["moving_average_10"] = run["moving_average"]
    st.markdown("**Episode rewards and 10-episode moving average**")
    st.line_chart(
        frame,
        x="episode",
        y=["total_reward", "moving_average_10"],
        height=320,
    )
    st.markdown("**Completed trips and cancellations**")
    st.line_chart(
        frame,
        x="episode",
        y=["completed_trips", "cancelled_requests"],
        height=280,
    )
    if run["algorithm"] == DQN_POLICY and "mean_loss" in frame:
        st.markdown("**DQN mean Huber loss per episode**")
        st.line_chart(
            frame.dropna(subset=["mean_loss"]),
            x="episode",
            y="mean_loss",
            height=280,
        )

    display_columns = [
        "episode",
        "total_reward",
        "moving_average_10",
        "completed_trips",
        "cancelled_requests",
        "average_waiting_time_min",
        "average_journey_time_min",
        "fleet_utilisation",
        "epsilon",
    ]
    if run["algorithm"] == DQN_POLICY:
        display_columns += ["mean_loss", "train_steps"]
    st.dataframe(
        frame[display_columns], width="stretch", hide_index=True
    )
    st.caption(
        "This in-app run is ephemeral: it does not save or modify any model "
        "checkpoint. Training metrics are exactly those returned by the "
        "existing trainers."
    )
    if len(rewards) < 60:
        st.warning(
            "Short run: the policy is unlikely to converge. Increase the "
            "episode count for a less preliminary result."
        )


# ----------------------------------------------------------------------
# 3. Live Fleet Simulation
# ----------------------------------------------------------------------

def _start_live(
    seed: int, arrival: float, traffic: bool, duration: int
) -> None:
    scenario = Scenario(
        seed=seed,
        arrival_rate_per_min=arrival,
        traffic=traffic,
        episode_duration_min=float(duration),
    )
    env = scenario.make_env()
    env.reset()
    st.session_state["live_env"] = env
    st.session_state["live_rng"] = random.Random(seed)
    st.session_state["live_events"] = []
    st.session_state["live_params"] = (seed, arrival, traffic, duration)


def _render_live_canvas(env) -> None:
    summary = live_summary(env)
    _metric_row(
        [
            ("Simulation time", _fmt(summary["current_time"], 0, " min")),
            ("Requests", str(summary["total_requests"])),
            ("Completed trips", str(summary["completed_trips"])),
            ("Cancelled", str(summary["cancelled_requests"])),
            ("Waiting / pending", str(summary["pending_requests"])),
            ("Fleet utilisation", f"{summary['fleet_utilisation']:.1%}"),
        ]
    )
    st.markdown(
        render_city_svg(env), unsafe_allow_html=True
    )
    st.markdown(legend_html(), unsafe_allow_html=True)


def _render_live_tables(env, events: list[dict]) -> None:
    summary = live_summary(env)
    left, right = st.columns(2)
    with left:
        st.markdown("**Taxis**")
        st.dataframe(
            pd.DataFrame(taxi_rows(env)), width="stretch", hide_index=True
        )
    with right:
        st.markdown("**Most recent passenger requests**")
        st.dataframe(
            pd.DataFrame(request_rows(env, limit=15)),
            width="stretch",
            hide_index=True,
        )

    st.markdown("**Current traffic conditions**")
    counts = summary["traffic_counts"]
    if counts.get("enabled"):
        _metric_row(
            [
                ("Low-condition roads", str(counts["low"])),
                ("Medium-condition roads", str(counts["medium"])),
                ("High-condition roads", str(counts["high"])),
            ]
        )
    else:
        st.info("Traffic is disabled for this scenario.")

    st.markdown("**Recent decisions**")
    if events:
        recent = pd.DataFrame(events[-10:])[
            ["time", "description", "reward", "trips", "cancellations"]
        ]
        st.dataframe(recent, width="stretch", hide_index=True)
    else:
        st.caption("No decisions yet. Step or play the simulation.")
    if summary["terminated"]:
        st.success(
            "Episode complete. Start a new simulation or inspect the final "
            "statistics above."
        )


def render_live_simulation() -> None:
    st.title("Live Fleet Simulation")
    st.caption(
        "Every frame is an actual environment transition: taxi positions "
        "interpolate along the current road edge, routes are the remaining "
        "planned nodes, and traffic colours are the current road conditions."
    )

    if "live_env" not in st.session_state:
        _start_live(42, 0.5, True, 120)

    with st.expander("Simulation settings", expanded=False):
        columns = st.columns(4)
        seed = columns[0].number_input(
            "Seed", min_value=0, max_value=100_000, value=42, step=1,
            key="live_seed",
        )
        arrival = columns[1].slider(
            "Requests per minute", 0.1, 1.0, 0.5, 0.1, key="live_arrival"
        )
        traffic = columns[2].checkbox(
            "Traffic enabled", value=True, key="live_traffic"
        )
        duration = columns[3].number_input(
            "Duration (min)", min_value=30, max_value=240, value=120,
            step=30, key="live_duration",
        )
        if st.button("Start new simulation", type="secondary"):
            _start_live(
                int(seed), float(arrival), bool(traffic), int(duration)
            )
            st.rerun()

    env = st.session_state["live_env"]
    policy = st.selectbox(
        "Fleet policy",
        [NEAREST_POLICY, RANDOM_POLICY],
        help=(
            "Nearest Taxi uses the environment's documented dispatch helper "
            "and otherwise waits. Random samples uniformly from feasible "
            "actions."
        ),
    )

    columns = st.columns(4)
    step_clicked = columns[0].button(
        "Step 1 min", disabled=env._terminated
    )
    run_ten = columns[1].button(
        "Run 10 min", disabled=env._terminated
    )
    play_twenty = columns[2].button(
        "Play 20 min", disabled=env._terminated
    )
    columns[3].metric(
        "Simulation time", _fmt(env.simulator.current_time, 0, " min")
    )

    events = st.session_state["live_events"]
    rng = st.session_state["live_rng"]
    view = st.empty()

    if step_clicked:
        events.extend(advance_live(env, policy, rng, 1))
    elif run_ten:
        events.extend(advance_live(env, policy, rng, 10))
    elif play_twenty:
        for _ in range(20):
            if env._terminated:
                break
            events.extend(advance_live(env, policy, rng, 1))
            with view.container():
                _render_live_canvas(env)
            time.sleep(0.2)
    st.session_state["live_events"] = events[-200:]

    with view.container():
        _render_live_canvas(env)
        _render_live_tables(env, events)


# ----------------------------------------------------------------------
# 4. Trained Model Inference
# ----------------------------------------------------------------------

def render_inference() -> None:
    st.title("Trained Model Inference")
    st.caption(
        "Load a preserved original or refined checkpoint and run one greedy "
        "episode. The application verifies that model parameters are "
        "unchanged after inference."
    )

    columns = st.columns(2)
    algorithm = columns[0].radio(
        "Algorithm", [Q_LEARNING_POLICY, DQN_POLICY], horizontal=True
    )
    variant = columns[1].radio(
        "Checkpoint", list(VARIANTS), horizontal=True,
        help="Original checkpoints were trained before the reward refinement; "
        "refined checkpoints were retrained in Phase 6A.",
    )

    metadata = _checkpoint_metadata(algorithm, variant)
    if not metadata.get("exists"):
        st.error(
            f"Checkpoint not found: {metadata['file']}. "
            "Preserved model files are required for this section."
        )
        return

    with st.expander("Checkpoint metadata", expanded=True):
        info_rows = []
        for key, value in metadata.items():
            if value is None:
                continue
            label = key.replace("_", " ").title()
            if key == "size_bytes":
                value = f"{value:,} bytes"
            info_rows.append({"field": label, "value": str(value)})
        st.dataframe(
            pd.DataFrame(info_rows), width="stretch", hide_index=True
        )

    with st.form("inference_form"):
        columns = st.columns(4)
        seed = columns[0].number_input(
            "Scenario seed", min_value=0, max_value=100_000, value=301,
            step=1,
        )
        arrival = columns[1].slider(
            "Requests per minute", 0.1, 1.0, 0.5, 0.1
        )
        traffic = columns[2].checkbox("Traffic enabled", value=True)
        duration = columns[3].number_input(
            "Duration (min)", min_value=30, max_value=240, value=240,
            step=30,
        )
        submitted = st.form_submit_button(
            "Run greedy inference", type="primary"
        )

    if submitted:
        scenario = Scenario(
            seed=int(seed),
            arrival_rate_per_min=float(arrival),
            traffic=bool(traffic),
            episode_duration_min=float(duration),
        )
        with st.spinner("Running greedy inference on a fresh scenario..."):
            try:
                result = run_episode(
                    algorithm,
                    scenario,
                    checkpoint=checkpoint_path(algorithm, variant),
                    variant=variant,
                )
            except (ValueError, RuntimeError) as exc:
                st.error(f"Inference failed: {exc}")
            else:
                st.session_state["inference_run"] = {
                    "algorithm": algorithm,
                    "variant": variant,
                    "result": result,
                    "scenario": scenario,
                }

    stored = st.session_state.get("inference_run")
    if not stored:
        st.info("Run inference to see actual decisions and fleet metrics.")
        return
    if (
        stored["algorithm"] != algorithm
        or stored["variant"] != variant
    ):
        st.info(
            "Showing the last run for "
            f"{stored['algorithm']} / {stored['variant']}. Submit the form "
            "to evaluate the currently selected checkpoint."
        )

    result = stored["result"]
    st.divider()
    st.subheader(
        f"Result: {stored['algorithm']} ({stored['variant']})"
    )
    _metric_row(
        [
            ("Episode reward", _fmt(result.total_reward, 1)),
            ("Completed trips", str(result.completed_trips)),
            ("Cancelled requests", str(result.cancelled_requests)),
            (
                "Average waiting",
                _fmt(result.average_waiting_time_min, 2, " min"),
            ),
        ]
    )
    _metric_row(
        [
            ("Fleet utilisation", f"{result.fleet_utilisation:.1%}"),
            (
                "Average journey",
                _fmt(result.average_journey_time_min, 2, " min"),
            ),
            (
                "Empty distance",
                _fmt(result.fleet_empty_distance_km, 1, " km"),
            ),
            ("Decisions", str(result.steps)),
        ]
    )

    if result.model_unchanged:
        st.success(
            "Model parameters verified unchanged after inference "
            "(no retraining or weight updates)."
        )
    else:
        st.error(
            "Model parameters changed during inference. This should not "
            "happen; treat the result as invalid."
        )

    st.markdown("**Action distribution**")
    action_frame = pd.DataFrame(
        {
            "action": list(range(NUM_ACTIONS)),
            "description": [
                describe_action(action) for action in range(NUM_ACTIONS)
            ],
            "count": result.action_counts,
        }
    )
    st.bar_chart(action_frame, x="action", y="count", height=260)
    st.dataframe(
        action_frame, width="stretch", hide_index=True
    )

    with st.expander("Decision log", expanded=False):
        st.dataframe(
            pd.DataFrame({"decision": result.decisions}),
            width="stretch",
            hide_index=True,
        )

    if stored["algorithm"] == Q_LEARNING_POLICY and stored["variant"] == REFINED_VARIANT:
        st.warning(
            "Phase 6A measured the refined Q-Learning checkpoint slightly "
            "below the original on fresh seeds (11.0 vs 17.3 trips per "
            "episode). This section reports the actual result without "
            "claiming improvement."
        )
    if stored["algorithm"] == DQN_POLICY:
        st.warning(
            "Both saved DQN policies dispatch rarely. The refined model "
            "dispatched 4 times in 720 Phase 6A evaluation decisions and "
            "still waits on most steps."
        )
    with st.expander("Known model limitations"):
        st.write(KNOWN_LIMITATIONS)


# ----------------------------------------------------------------------
# 5. Evaluation and Reports
# ----------------------------------------------------------------------

def render_evaluation() -> None:
    st.title("Evaluation and Reports")
    st.caption(
        "Compare Random, Nearest Taxi, Q-Learning and DQN on identical "
        "scenarios. Every row is an actual simulation episode; CSV export "
        "uses the same measured results."
    )

    with st.form("evaluation_form"):
        seeds_text = st.text_input(
            "Evaluation seeds (comma-separated, maximum five)",
            value="201, 202, 203",
        )
        columns = st.columns(4)
        arrival = columns[0].slider(
            "Requests per minute", 0.1, 1.0, 0.5, 0.1
        )
        traffic = columns[1].checkbox("Traffic enabled", value=True)
        duration = columns[2].number_input(
            "Duration (min)", min_value=30, max_value=240, value=240,
            step=30,
        )
        max_wait = columns[3].number_input(
            "Maximum wait (min)", min_value=5, max_value=60, value=20,
            step=5,
        )
        columns = st.columns(2)
        q_variant = columns[0].selectbox(
            "Q-Learning checkpoint", list(VARIANTS)
        )
        dqn_variant = columns[1].selectbox(
            "DQN checkpoint", list(VARIANTS)
        )
        submitted = st.form_submit_button(
            "Run comparison", type="primary"
        )

    if submitted:
        try:
            seeds = _parse_seeds(seeds_text)
        except ValueError as exc:
            st.error(str(exc))
        else:
            base = {
                "arrival_rate_per_min": float(arrival),
                "traffic": bool(traffic),
                "episode_duration_min": float(duration),
                "max_wait_time_min": float(max_wait),
            }
            policy_specs = [
                (RANDOM_POLICY, None, None),
                (NEAREST_POLICY, None, None),
                (
                    Q_LEARNING_POLICY,
                    checkpoint_path(Q_LEARNING_POLICY, q_variant),
                    q_variant,
                ),
                (
                    DQN_POLICY,
                    checkpoint_path(DQN_POLICY, dqn_variant),
                    dqn_variant,
                ),
            ]
            results = []
            total = len(seeds) * len(policy_specs)
            progress = st.progress(0.0, text="Starting comparison...")
            try:
                for seed in seeds:
                    scenario = Scenario(seed=seed, **base)
                    for policy, checkpoint, variant in policy_specs:
                        progress.progress(
                            len(results) / total,
                            text=(
                                f"Running {policy} on seed {seed} "
                                f"({len(results) + 1}/{total})"
                            ),
                        )
                        results.append(
                            run_episode(
                                policy,
                                scenario,
                                checkpoint=checkpoint,
                                variant=variant,
                            )
                        )
                progress.progress(1.0, text="Comparison complete")
            except (ValueError, RuntimeError) as exc:
                st.error(f"Evaluation failed: {exc}")
            else:
                st.session_state["evaluation_run"] = {
                    "results": results,
                    "aggregates": aggregate_results(results),
                    "seeds": seeds,
                    "parameters": {
                        **base,
                        "q_variant": q_variant,
                        "dqn_variant": dqn_variant,
                    },
                }

    stored = st.session_state.get("evaluation_run")
    if not stored:
        st.info(
            "Run the comparison to produce measured metrics and downloadable "
            "CSV files."
        )
        return

    results = stored["results"]
    aggregates = stored["aggregates"]
    st.divider()
    st.subheader("Measured comparison")
    st.caption(
        f"Seeds: {', '.join(str(seed) for seed in stored['seeds'])}; "
        f"{len(results)} actual episodes. Q-Learning checkpoint: "
        f"{stored['parameters']['q_variant']}; DQN checkpoint: "
        f"{stored['parameters']['dqn_variant']}."
    )

    rename = {
        "policy": "Policy",
        "episodes": "Episodes",
        "seed": "Seed",
        "steps": "Decisions",
        "total_reward": "Total reward",
        "total_requests": "Requests",
        "completed_trips": "Completed trips",
        "cancelled_requests": "Cancellations",
        "pending_requests": "Pending",
        "average_waiting_time_min": "Avg wait (min)",
        "average_journey_time_min": "Avg journey (min)",
        "fleet_total_distance_km": "Total km",
        "fleet_empty_distance_km": "Empty km",
        "fleet_occupied_distance_km": "Occupied km",
        "fleet_utilisation": "Utilisation",
        "operating_cost": "Operating cost",
        "idle_taxis": "Idle taxis",
        "to_pickup_taxis": "To Pickup taxis",
        "occupied_taxis": "Occupied taxis",
        "repositioning_taxis": "Repositioning taxis",
        "traffic_enabled": "Traffic enabled",
        "low_roads": "Low-condition roads",
        "medium_roads": "Medium-condition roads",
        "high_roads": "High-condition roads",
        "checkpoint": "Checkpoint",
        "variant": "Variant",
        "epsilon": "Epsilon",
        "model_unchanged": "Model unchanged",
    }
    summary_frame = pd.DataFrame(aggregates).rename(columns=rename)
    st.dataframe(
        summary_frame, width="stretch", hide_index=True
    )

    chart_frame = summary_frame.set_index("Policy")
    tabs = st.tabs(
        [
            "Trips and cancellations",
            "Waiting and journey",
            "Utilisation and empty distance",
            "Reward and operating cost",
        ]
    )
    with tabs[0]:
        st.bar_chart(
            chart_frame[
                ["Completed trips", "Cancellations", "Pending"]
            ],
            height=330,
        )
    with tabs[1]:
        st.bar_chart(
            chart_frame[["Avg wait (min)", "Avg journey (min)"]],
            height=330,
        )
    with tabs[2]:
        st.bar_chart(
            chart_frame[["Utilisation", "Empty km"]],
            height=330,
        )
    with tabs[3]:
        st.bar_chart(
            chart_frame[["Total reward", "Operating cost"]],
            height=330,
        )

    model_rows = [
        row for row in aggregates
        if row["policy"] in (Q_LEARNING_POLICY, DQN_POLICY)
    ]
    if model_rows and all(
        row.get("model_unchanged") for row in model_rows
    ):
        st.success(
            "All loaded model parameters were verified unchanged after "
            "evaluation inference."
        )

    st.download_button(
        "Download summary CSV",
        data=aggregate_csv(aggregates),
        file_name="taxi_evaluation_summary.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download per-episode CSV",
        data=results_csv(results),
        file_name="taxi_evaluation_episodes.csv",
        mime="text/csv",
    )

    with st.expander("Per-episode results"):
        episode_rows = []
        for result in results:
            data = episode_as_dict(result)
            statuses = data.pop("taxi_status_counts") or {}
            traffic = data.pop("traffic_counts") or {}
            enabled = traffic.get("enabled")
            data.update(
                {
                    "idle_taxis": _display_or_na(statuses.get("idle")),
                    "to_pickup_taxis": _display_or_na(
                        statuses.get("to_pickup")
                    ),
                    "occupied_taxis": _display_or_na(
                        statuses.get("occupied")
                    ),
                    "repositioning_taxis": _display_or_na(
                        statuses.get("repositioning")
                    ),
                    "traffic_enabled": (
                        "n/a"
                        if enabled is None
                        else "Enabled" if enabled else "Disabled"
                    ),
                    "low_roads": _display_or_na(traffic.get("low")),
                    "medium_roads": _display_or_na(traffic.get("medium")),
                    "high_roads": _display_or_na(traffic.get("high")),
                }
            )
            data["checkpoint"] = data.get("checkpoint") or "n/a"
            data["variant"] = data.get("variant") or "n/a"
            data["epsilon"] = (
                "n/a"
                if data.get("epsilon") is None
                else str(data["epsilon"])
            )
            unchanged = data.get("model_unchanged")
            data["model_unchanged"] = (
                "n/a" if unchanged is None else "Yes" if unchanged else "No"
            )
            episode_rows.append(data)

        display_columns = [
            "policy",
            "seed",
            "steps",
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
            "idle_taxis",
            "to_pickup_taxis",
            "occupied_taxis",
            "repositioning_taxis",
            "traffic_enabled",
            "low_roads",
            "medium_roads",
            "high_roads",
            "checkpoint",
            "variant",
            "epsilon",
            "model_unchanged",
        ]
        episode_frame = pd.DataFrame(episode_rows)[display_columns].rename(
            columns=rename
        )
        st.dataframe(
            episode_frame, width="stretch", hide_index=True
        )
    with st.expander("Known model limitations"):
        st.write(KNOWN_LIMITATIONS)


# ----------------------------------------------------------------------
# Sidebar and entry point
# ----------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Taxi Fleet RL",
        page_icon="🚕",
        layout="wide",
    )
    st.sidebar.title("🚕 Taxi Fleet RL")
    st.sidebar.caption(
        "Intelligent Taxi Fleet Management and Optimisation Using "
        "Reinforcement Learning"
    )
    section = st.sidebar.radio("Section", SECTIONS)

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**City:** {config.GRID_SIZE} × {config.GRID_SIZE} grid  \n"
        f"**Zones:** {config.NUM_ZONES}  \n"
        f"**Taxis:** {config.NUM_TAXIS}  \n"
        f"**Actions:** {NUM_ACTIONS}  \n"
        f"**Decision interval:** {config.RL_DECISION_INTERVAL_MIN:g} min"
    )
    with st.sidebar.expander("Saved checkpoints"):
        for algorithm in (Q_LEARNING_POLICY, DQN_POLICY):
            for variant in VARIANTS:
                path = checkpoint_path(algorithm, variant)
                status = "available" if path.exists() else "missing"
                st.write(f"{algorithm} ({variant}): {status}")
                st.caption(path.relative_to(path.parents[2]).as_posix())
    st.sidebar.warning(KNOWN_LIMITATIONS)

    if section == SECTIONS[0]:
        render_overview()
    elif section == SECTIONS[1]:
        render_training()
    elif section == SECTIONS[2]:
        render_live_simulation()
    elif section == SECTIONS[3]:
        render_inference()
    else:
        render_evaluation()


if __name__ == "__main__":
    main()
