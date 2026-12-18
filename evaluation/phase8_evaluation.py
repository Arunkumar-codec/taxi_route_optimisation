"""Phase 8 evaluation runner: four policies, six checkpoints, one scenario set.

The experiment reuses the Phase 7 application support exactly:

* ``Scenario`` builds the existing ``TaxiFleetEnv``.
* ``run_episode`` executes Random and Nearest Taxi baselines and loads the
  saved Q-Learning/DQN checkpoints for greedy inference.
* Metrics come from ``FleetSimulator.summary()`` and the environment's own
  reward stream.

Every configuration sees identical seeds and scenario parameters. The
script only reads the checkpoint files and asserts their SHA-256 hashes are
unchanged after the run.

Usage (WSL2):

    PYTHONPATH=. ~/.venvs/taxi/bin/python -m evaluation.phase8_evaluation
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from application.simulation_runner import (
    DQN_POLICY,
    METRIC_FIELDS,
    NEAREST_POLICY,
    ORIGINAL_VARIANT,
    Q_LEARNING_POLICY,
    RANDOM_POLICY,
    REFINED_VARIANT,
    EpisodeResult,
    Scenario,
    checkpoint_path,
    run_episode,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "phase8_evaluation"
DEFAULT_SEEDS = tuple(range(501, 511))

# Identical to the Phase 5/6/6A evaluation scenario: unseen seeds, 240
# simulated minutes, saturated demand, traffic enabled, 1-minute decisions.
DEFAULT_SCENARIO: dict = {
    "arrival_rate_per_min": 0.5,
    "traffic": True,
    "episode_duration_min": 240.0,
    "decision_interval_min": 1.0,
    "max_wait_time_min": 20.0,
}

STD_METRICS = (
    "total_reward",
    "completed_trips",
    "cancelled_requests",
    "average_waiting_time_min",
    "fleet_utilisation",
)

INT_METRICS = {
    "total_requests",
    "completed_trips",
    "cancelled_requests",
    "pending_requests",
}


@dataclass(frozen=True)
class EvaluationConfig:
    """One evaluated policy/checkpoint configuration."""

    name: str
    policy: str
    variant: str | None = None
    checkpoint: Path | None = None


def build_configs() -> tuple[EvaluationConfig, ...]:
    """The four required policies, with both saved model variants."""

    def model(
        name: str, policy: str, variant: str
    ) -> EvaluationConfig:
        return EvaluationConfig(
            name=name,
            policy=policy,
            variant=variant,
            checkpoint=checkpoint_path(policy, variant),
        )

    return (
        EvaluationConfig("Random", RANDOM_POLICY),
        EvaluationConfig("Nearest Taxi", NEAREST_POLICY),
        model(
            "Q-Learning (original)",
            Q_LEARNING_POLICY,
            ORIGINAL_VARIANT,
        ),
        model(
            "Q-Learning (refined)",
            Q_LEARNING_POLICY,
            REFINED_VARIANT,
        ),
        model("DQN (original)", DQN_POLICY, ORIGINAL_VARIANT),
        model("DQN (refined)", DQN_POLICY, REFINED_VARIANT),
    )


EVALUATION_CONFIGS = build_configs()


def sha256_file(path: Path) -> str:
    """Uppercase SHA-256 digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def checkpoint_hashes(
    configs: tuple[EvaluationConfig, ...] = EVALUATION_CONFIGS,
) -> dict[str, str]:
    """Hashes for every checkpoint used by the experiment."""
    return {
        config.checkpoint.relative_to(PROJECT_ROOT).as_posix(): sha256_file(
            config.checkpoint
        )
        for config in configs
        if config.checkpoint is not None
    }


def evaluate(
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    scenario_options: dict | None = None,
    configs: tuple[EvaluationConfig, ...] = EVALUATION_CONFIGS,
    progress=None,
) -> list[tuple[EvaluationConfig, EpisodeResult]]:
    """Run every configuration on every seed with identical scenarios."""
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("At least one evaluation seed is required")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Evaluation seeds must be unique")
    if not configs:
        raise ValueError("At least one evaluation configuration is required")

    options = {**DEFAULT_SCENARIO, **(scenario_options or {})}
    rows: list[tuple[EvaluationConfig, EpisodeResult]] = []
    total = len(seed_list) * len(configs)
    for seed in seed_list:
        scenario = Scenario(seed=seed, **options)
        for config in configs:
            result = run_episode(
                config.policy,
                scenario,
                checkpoint=config.checkpoint,
                variant=config.variant,
            )
            rows.append((config, result))
            if progress is not None:
                progress(len(rows), total, config, result)
    return rows


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _pstdev(values: list[float]) -> float | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def _round(value, digits: int = 6):
    return None if value is None else round(float(value), digits)


def aggregate(
    rows: list[tuple[EvaluationConfig, EpisodeResult]],
    configs: tuple[EvaluationConfig, ...] = EVALUATION_CONFIGS,
) -> list[dict]:
    """Mean metrics per configured policy/checkpoint, in declared order."""
    output: list[dict] = []
    for config in configs:
        subset = [
            result
            for row_config, result in rows
            if row_config == config
        ]
        if not subset:
            continue
        record: dict = {
            "configuration": config.name,
            "policy": config.policy,
            "variant": config.variant or "",
            "checkpoint": (
                config.checkpoint.name if config.checkpoint else ""
            ),
            "episodes": len(subset),
            "seeds": ",".join(str(result.seed) for result in subset),
        }
        for name in METRIC_FIELDS:
            values = [
                getattr(result, name)
                for result in subset
                if getattr(result, name) is not None
            ]
            record[name] = _round(_mean(values))
            if name in STD_METRICS:
                record[f"{name}_std"] = _round(_pstdev(values))
        unchanged = [
            result.model_unchanged
            for result in subset
            if result.model_unchanged is not None
        ]
        record["model_unchanged"] = (
            all(unchanged) if unchanged else None
        )
        output.append(record)
    return output


def per_episode_rows(
    rows: list[tuple[EvaluationConfig, EpisodeResult]],
) -> list[dict]:
    """One row per configuration/seed pair with the required metrics."""
    output: list[dict] = []
    for config, result in rows:
        record = {
            "configuration": config.name,
            "policy": config.policy,
            "variant": config.variant or "",
            "checkpoint": (
                config.checkpoint.name if config.checkpoint else ""
            ),
            "seed": result.seed,
            "steps": result.steps,
        }
        for name in METRIC_FIELDS:
            value = getattr(result, name)
            if value is not None and name in INT_METRICS:
                record[name] = int(value)
            else:
                record[name] = _round(value)
        record["model_unchanged"] = result.model_unchanged
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows to CSV, preserving the first row's column order."""
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if value is None:
                cells.append("n/a")
            elif isinstance(value, float):
                cells.append(f"{value:.2f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


AGGREGATE_COLUMNS = [
    ("configuration", "Configuration"),
    ("episodes", "Episodes"),
    ("completed_trips", "Trips"),
    ("cancelled_requests", "Cancelled"),
    ("pending_requests", "Pending"),
    ("average_waiting_time_min", "Avg wait (min)"),
    ("average_journey_time_min", "Avg journey (min)"),
    ("fleet_utilisation", "Utilisation"),
    ("fleet_empty_distance_km", "Empty km"),
    ("fleet_total_distance_km", "Total km"),
    ("total_reward", "Reward"),
    ("operating_cost", "Operating cost"),
]

PER_EPISODE_COLUMNS = [
    ("seed", "Seed"),
    ("configuration", "Configuration"),
    ("completed_trips", "Trips"),
    ("cancelled_requests", "Cancelled"),
    ("pending_requests", "Pending"),
    ("average_waiting_time_min", "Avg wait (min)"),
    ("fleet_utilisation", "Utilisation"),
    ("fleet_empty_distance_km", "Empty km"),
    ("total_reward", "Reward"),
]


def build_report(
    rows: list[tuple[EvaluationConfig, EpisodeResult]],
    aggregates: list[dict],
    hashes_before: dict[str, str],
    hashes_after: dict[str, str],
    scenario_options: dict,
) -> str:
    """Markdown report with the measured aggregate and per-episode tables."""
    per_episode = per_episode_rows(rows)
    seeds = sorted({result.seed for _, result in rows})
    configuration_count = len({config for config, _ in rows})
    unchanged = all(
        result.model_unchanged
        for config, result in rows
        if config.checkpoint is not None
    )
    hash_rows = [
        {
            "checkpoint": path,
            "sha256": digest,
            "after": hashes_after.get(path, "missing"),
            "status": "unchanged" if hashes_after.get(path) == digest else "CHANGED",
        }
        for path, digest in hashes_before.items()
    ]
    hash_table = _markdown_table(
        hash_rows,
        [
            ("checkpoint", "Checkpoint"),
            ("sha256", "SHA-256"),
            ("status", "Status"),
        ],
    )
    integration_note = (
        "Checkpoint parameters were verified unchanged after inference "
        "for every model episode."
        if unchanged
        else "WARNING: at least one model reported changed parameters."
    )
    ranked = sorted(
        aggregates,
        key=lambda row: row["completed_trips"] or 0.0,
        reverse=True,
    )
    best_trips = ranked[0]
    lowest_trips = ranked[-1]
    best_reward = max(
        aggregates, key=lambda row: row["total_reward"] or float("-inf")
    )
    zero_trip = [
        row["configuration"]
        for row in aggregates
        if (row["completed_trips"] or 0.0) < 0.01
    ]
    observation_lines = [
        f"- Highest mean completed trips: {best_trips['configuration']} "
        f"({best_trips['completed_trips']:.2f} trips/episode).",
        f"- Lowest mean completed trips: {lowest_trips['configuration']} "
        f"({lowest_trips['completed_trips']:.2f} trips/episode).",
        f"- Highest mean reward: {best_reward['configuration']} "
        f"({best_reward['total_reward']:.2f}). Reward and trip counts need "
        "not rank configurations identically.",
    ]
    if zero_trip:
        observation_lines.append(
            "- Configurations with zero mean completed trips: "
            + ", ".join(zero_trip)
            + "."
        )
    observation_lines.extend(
        [
            "- Differences are descriptive for these "
            f"{len(seeds)} seeds only; no statistical significance test is "
            "performed and no algorithm is claimed to be generally better.",
            "- Every checkpoint is a 60-episode demonstration model and "
            "none is converged.",
        ]
    )
    observations = "\n".join(observation_lines)
    return f"""# Phase 8 — Evaluation and Comparison Report

Generated by `evaluation/phase8_evaluation.py` from actual simulation runs.

## 1. Experimental setup

- City: 10 × 10 grid, 16 zones, 10 taxis, 18 actions, 35-feature state.
- Scenario: {scenario_options["arrival_rate_per_min"]:g} requests/min,
  {scenario_options["episode_duration_min"]:g}-minute episodes,
  {scenario_options["decision_interval_min"]:g}-minute decision interval,
  maximum wait {scenario_options["max_wait_time_min"]:g} min, traffic
  {"enabled" if scenario_options["traffic"] else "disabled"}.
- Evaluation seeds: {", ".join(str(seed) for seed in seeds)} (unseen;
  training used seed 123).
- Configurations: Random, Nearest Taxi, Q-Learning original/refined, DQN
  original/refined.
- Episodes: {len(rows)} ({len(seeds)} seeds × {configuration_count}
  configurations). Every configuration uses the same scenario for a
  given seed.
- Reward weights and simulator code are unchanged from Phase 6A.

## 2. Aggregate results (means over seeds)

{_markdown_table(aggregates, AGGREGATE_COLUMNS)}

Standard deviations:

{_markdown_table(aggregates, [
    ("configuration", "Configuration"),
    ("total_reward_std", "Reward SD"),
    ("completed_trips_std", "Trips SD"),
    ("cancelled_requests_std", "Cancelled SD"),
    ("average_waiting_time_min_std", "Avg wait SD"),
    ("fleet_utilisation_std", "Utilisation SD"),
])}

{integration_note}

## 3. Per-episode results

{_markdown_table(per_episode, PER_EPISODE_COLUMNS)}

Full per-episode metrics are in `per_episode.csv`; the aggregate table is
also exported as `aggregate.csv`.

## 4. Checkpoint integrity

{hash_table}

Hash values before and after the run are identical, so no checkpoint was
modified.

## 5. Reproducibility

```bash
cd /mnt/c/Arunakumara/Machine_Learning/taxi_route_optimisation
PYTHONPATH=. ~/.venvs/taxi/bin/python -m evaluation.phase8_evaluation
```

The script writes `aggregate.csv`, `per_episode.csv` and `REPORT.md` into
`results/phase8_evaluation/`. The same experiment is available
interactively in the Streamlit "5. Evaluation and Reports" section.

## 6. Observations and limitations

{observations}
- Average waiting and journey times are computed over completed trips
  only; a configuration that completes few trips can show a misleadingly
  low or undefined waiting time.
- Fleet utilisation is occupied km divided by total km and can be high on
  a tiny driven distance, so it is reported alongside total and empty km.
- The arrival rate of 0.5 requests/min saturates the fleet, so
  cancellations dominate and reward magnitudes mostly reflect unserved
  demand rather than policy quality.
- The DQN checkpoints were saved after 60 episodes and still wait on most
  decisions; the refined Q-Learning checkpoint was measured below the
  original in Phase 6A. This report repeats measured outcomes without
  asserting an improvement.
"""


def run(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    scenario_options: dict | None = None,
    configs: tuple[EvaluationConfig, ...] = EVALUATION_CONFIGS,
    verbose: bool = True,
) -> list[dict]:
    """Run the experiment and write CSV/report outputs; return aggregates."""
    options = {**DEFAULT_SCENARIO, **(scenario_options or {})}
    hashes_before = checkpoint_hashes(configs)

    def progress(done: int, total: int, config, result) -> None:
        if verbose:
            print(
                f"[{done:3d}/{total:3d}] seed={result.seed} "
                f"{config.name:22s} reward={result.total_reward:9.2f} "
                f"trips={result.completed_trips:3d} "
                f"cancelled={result.cancelled_requests:3d}",
                flush=True,
            )

    rows = evaluate(seeds, options, configs, progress=progress)
    aggregates = aggregate(rows, configs)
    per_episode = per_episode_rows(rows)

    hashes_after = checkpoint_hashes(configs)
    if hashes_before != hashes_after:
        raise RuntimeError("A checkpoint changed during evaluation")

    output_dir = Path(output_dir)
    write_csv(output_dir / "aggregate.csv", aggregates)
    write_csv(output_dir / "per_episode.csv", per_episode)
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "seeds": list(seeds),
                "scenario": options,
                "configurations": [
                    {
                        "name": config.name,
                        "policy": config.policy,
                        "variant": config.variant,
                        "checkpoint": (
                            config.checkpoint.name
                            if config.checkpoint
                            else None
                        ),
                    }
                    for config in configs
                ],
                "checkpoint_sha256": hashes_after,
                "episodes": len(rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "REPORT.md").write_text(
        build_report(rows, aggregates, hashes_before, hashes_after, options),
        encoding="utf-8",
    )
    return aggregates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Phase 8 policy comparison."
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated evaluation seeds.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for CSV and report outputs.",
    )
    args = parser.parse_args()
    seeds = tuple(
        int(part.strip()) for part in args.seeds.split(",") if part.strip()
    )
    aggregates = run(Path(args.output_dir), seeds)
    print("\nAggregate means:")
    print(_markdown_table(aggregates, AGGREGATE_COLUMNS))


if __name__ == "__main__":
    main()
