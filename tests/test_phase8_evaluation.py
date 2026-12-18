"""Phase 8 tests: evaluation configuration, consistency and outputs."""

import csv
from pathlib import Path

import pytest

pytest.importorskip("torch")

from evaluation.phase8_evaluation import (
    DEFAULT_SCENARIO,
    EVALUATION_CONFIGS,
    aggregate,
    build_configs,
    checkpoint_hashes,
    evaluate,
    per_episode_rows,
    run,
)
from application.simulation_runner import (
    DQN_POLICY,
    METRIC_FIELDS,
    NEAREST_POLICY,
    ORIGINAL_VARIANT,
    Q_LEARNING_POLICY,
    RANDOM_POLICY,
    REFINED_VARIANT,
)

TINY_SCENARIO = {
    "arrival_rate_per_min": 0.4,
    "traffic": False,
    "episode_duration_min": 5.0,
    "decision_interval_min": 1.0,
    "max_wait_time_min": 20.0,
}
TINY_SEEDS = (1, 2)


class TestEvaluationConfiguration:
    def test_covers_four_policies_and_both_model_variants(self) -> None:
        configs = build_configs()
        assert len(configs) == 6
        assert {config.policy for config in configs} == {
            RANDOM_POLICY,
            NEAREST_POLICY,
            Q_LEARNING_POLICY,
            DQN_POLICY,
        }
        model_variants = {
            (config.policy, config.variant)
            for config in configs
            if config.variant is not None
        }
        assert model_variants == {
            (Q_LEARNING_POLICY, ORIGINAL_VARIANT),
            (Q_LEARNING_POLICY, REFINED_VARIANT),
            (DQN_POLICY, ORIGINAL_VARIANT),
            (DQN_POLICY, REFINED_VARIANT),
        }
        assert len({config.name for config in configs}) == 6

    def test_checkpoints_exist_and_are_distinct(self) -> None:
        hashes = checkpoint_hashes()
        assert len(hashes) == 4
        assert len(set(hashes.values())) == 4
        for relative in hashes:
            assert (
                Path(__file__).resolve().parents[1] / relative
            ).exists()

    def test_default_scenario_matches_training_evaluation_setup(self) -> None:
        assert DEFAULT_SCENARIO["arrival_rate_per_min"] == 0.5
        assert DEFAULT_SCENARIO["traffic"] is True
        assert DEFAULT_SCENARIO["episode_duration_min"] == 240.0
        assert DEFAULT_SCENARIO["decision_interval_min"] == 1.0
        assert DEFAULT_SCENARIO["max_wait_time_min"] == 20.0


class TestEvaluationConsistency:
    def test_every_configuration_sees_the_same_seeds_and_steps(self) -> None:
        rows = evaluate(
            TINY_SEEDS, TINY_SCENARIO, EVALUATION_CONFIGS, progress=None
        )
        assert len(rows) == len(EVALUATION_CONFIGS) * len(TINY_SEEDS)
        for config in EVALUATION_CONFIGS:
            subset = [
                result
                for row_config, result in rows
                if row_config == config
            ]
            assert [result.seed for result in subset] == list(TINY_SEEDS)
            # Identical scenario and decision interval for every policy.
            assert {result.steps for result in subset} == {5}

        for row_config, result in rows:
            if row_config.checkpoint is not None:
                assert result.model_unchanged is True

    def test_aggregate_uses_declared_configuration_order(self) -> None:
        rows = evaluate(
            TINY_SEEDS, TINY_SCENARIO, EVALUATION_CONFIGS, progress=None
        )
        aggregates = aggregate(rows, EVALUATION_CONFIGS)
        assert [row["configuration"] for row in aggregates] == [
            config.name for config in EVALUATION_CONFIGS
        ]
        for row in aggregates:
            assert row["episodes"] == len(TINY_SEEDS)
            assert row["seeds"] == "1,2"
            for name in METRIC_FIELDS:
                assert name in row
            assert "total_reward_std" in row


class TestEvaluationOutputs:
    def test_run_writes_aggregate_per_episode_and_report(self, tmp_path) -> None:
        aggregates = run(
            tmp_path,
            TINY_SEEDS,
            TINY_SCENARIO,
            EVALUATION_CONFIGS,
            verbose=False,
        )
        assert len(aggregates) == len(EVALUATION_CONFIGS)
        assert (tmp_path / "aggregate.csv").exists()
        assert (tmp_path / "per_episode.csv").exists()
        assert (tmp_path / "metadata.json").exists()
        report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
        assert "Phase 8 — Evaluation and Comparison Report" in report
        assert "Checkpoint integrity" in report

        with (tmp_path / "aggregate.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            aggregate_rows = list(csv.DictReader(handle))
        assert len(aggregate_rows) == len(EVALUATION_CONFIGS)
        assert aggregate_rows[0]["configuration"] == "Random"

        with (tmp_path / "per_episode.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            episode_rows = list(csv.DictReader(handle))
        assert len(episode_rows) == len(EVALUATION_CONFIGS) * len(TINY_SEEDS)
        for name in METRIC_FIELDS:
            assert name in episode_rows[0]
        assert {row["configuration"] for row in episode_rows} == {
            config.name for config in EVALUATION_CONFIGS
        }

    def test_per_episode_rows_match_results(self) -> None:
        rows = evaluate(
            (7,), TINY_SCENARIO, EVALUATION_CONFIGS, progress=None
        )
        records = per_episode_rows(rows)
        assert len(records) == len(EVALUATION_CONFIGS)
        for (config, result), record in zip(rows, records):
            assert record["configuration"] == config.name
            assert record["seed"] == result.seed
            assert record["completed_trips"] == result.completed_trips
