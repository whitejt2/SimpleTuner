import math
import logging
import unittest
from dataclasses import FrozenInstanceError

from simpletuner.helpers.training.diagnostics import (
    DiagnosticNamespace,
    DiagnosticsCollector,
    DiagnosticsSnapshot,
    reduce_rank_metrics,
)


class ScalarWithItem:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class TrainingDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        previous_disable_level = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        self.addCleanup(logging.disable, previous_disable_level)

    def test_snapshot_covers_stable_training_namespaces_and_scalar_types(self):
        collector = DiagnosticsCollector(step=37)
        collector.contribute(DiagnosticNamespace.TRAIN, {"loss": ScalarWithItem(0.25)})
        collector.contribute(
            DiagnosticNamespace.OPTIMIZER,
            {"learning_rate": 1e-4, "gradient_norm": 1.5, "update_applied": True},
        )
        collector.contribute(
            DiagnosticNamespace.PERFORMANCE,
            {"samples_per_second": 2.5, "steps_per_second": 1.25},
        )
        collector.contribute(DiagnosticNamespace.DATA, {"batch_size": 2, "queue_depth": 3})
        collector.contribute(DiagnosticNamespace.CACHE, {"vae_hit_rate": 0.75})
        collector.contribute(
            DiagnosticNamespace.GPU,
            {"memory_allocated_bytes": 1024, "memory_reserved_bytes": 2048},
        )
        collector.contribute(
            DiagnosticNamespace.RUNTIME,
            {"quantization": "nf4", "compile_mode": "max-autotune"},
        )
        collector.contribute(DiagnosticNamespace.VALIDATION, {"loss": 0.2, "media_count": 4})
        collector.contribute(DiagnosticNamespace.CREPA, {"loss": 0.1, "weight": 0.5})
        collector.contribute(DiagnosticNamespace.IDENTITY, {"loss": 0.05})
        collector.contribute(DiagnosticNamespace.DENSE, {"loss": 0.025, "anchor_count": 8})
        collector.contribute(
            DiagnosticNamespace.TIMING,
            {"dataloader_seconds": 0.01, "forward_seconds": 0.2, "backward_seconds": 0.3},
        )

        snapshot = collector.snapshot()

        self.assertEqual(snapshot.step, 37)
        self.assertEqual(snapshot.metrics["train/loss"], 0.25)
        self.assertIsInstance(snapshot.metrics["optimizer/update_applied"], bool)
        self.assertIsInstance(snapshot.metrics["data/batch_size"], int)
        self.assertIsInstance(snapshot.metrics["performance/samples_per_second"], float)
        self.assertIsInstance(snapshot.metrics["runtime/quantization"], str)
        self.assertEqual(
            set(key.split("/", 1)[0] for key in snapshot.metrics),
            {
                "train",
                "optimizer",
                "performance",
                "data",
                "cache",
                "gpu",
                "runtime",
                "validation",
                "crepa",
                "identity",
                "dense",
                "timing",
            },
        )

    def test_snapshot_and_metrics_are_immutable(self):
        collector = DiagnosticsCollector(step=1)
        collector.contribute(DiagnosticNamespace.TRAIN, {"loss": 1.0})
        snapshot = collector.snapshot()

        with self.assertRaises(TypeError):
            snapshot.metrics["train/loss"] = 2.0
        with self.assertRaises(FrozenInstanceError):
            snapshot.step = 2

    def test_snapshot_serialization_returns_a_detached_plain_mapping(self):
        collector = DiagnosticsCollector(step=4)
        collector.contribute(DiagnosticNamespace.TRAIN, {"loss": 0.5})

        payload = collector.snapshot().to_dict()
        payload["metrics"]["train/loss"] = 99

        self.assertEqual(collector.snapshot().metrics["train/loss"], 0.5)
        self.assertEqual(payload["step"], 4)

    def test_nested_contributions_are_flattened_deterministically(self):
        collector = DiagnosticsCollector(step=1)
        collector.contribute(
            DiagnosticNamespace.DATA,
            {"backend": {"queue_depth": 3, "worker": {"idle_seconds": 0.2}}},
        )

        self.assertEqual(
            dict(collector.snapshot().metrics),
            {
                "data/backend/queue_depth": 3,
                "data/backend/worker/idle_seconds": 0.2,
            },
        )

    def test_missing_optional_sources_produce_an_empty_valid_snapshot(self):
        snapshot = DiagnosticsCollector(step=0).snapshot()

        self.assertIsInstance(snapshot, DiagnosticsSnapshot)
        self.assertEqual(dict(snapshot.metrics), {})
        self.assertEqual(snapshot.warnings, ())

    def test_nonfinite_and_unsupported_values_are_filtered_with_warnings(self):
        collector = DiagnosticsCollector(step=2)
        with self.assertLogs("simpletuner.helpers.training.diagnostics", level="WARNING") as captured:
            collector.contribute(
                DiagnosticNamespace.TRAIN,
                {
                    "good": 1.0,
                    "nan": math.nan,
                    "positive_inf": math.inf,
                    "negative_inf": -math.inf,
                    "unsupported": object(),
                },
            )

        snapshot = collector.snapshot()
        self.assertEqual(dict(snapshot.metrics), {"train/good": 1.0})
        self.assertEqual(len(snapshot.warnings), 4)
        self.assertEqual(len(captured.output), 4)

    def test_metric_cardinality_is_bounded_and_sorted_before_truncation(self):
        collector = DiagnosticsCollector(step=3, max_metrics=3)
        with self.assertLogs("simpletuner.helpers.training.diagnostics", level="WARNING"):
            collector.contribute(
                DiagnosticNamespace.DATA,
                {"z": 26, "a": 1, "m": 13, "b": 2, "c": 3},
            )

        snapshot = collector.snapshot()
        self.assertEqual(list(snapshot.metrics), ["data/a", "data/b", "data/c"])
        self.assertEqual(len(snapshot.metrics), 3)
        self.assertTrue(any("cardinality" in warning for warning in snapshot.warnings))

    def test_duplicate_metric_name_is_rejected_instead_of_changing_type(self):
        collector = DiagnosticsCollector(step=3)
        collector.contribute(DiagnosticNamespace.TRAIN, {"loss": 1.0})

        with self.assertRaisesRegex(ValueError, "duplicate diagnostic metric"):
            collector.contribute(DiagnosticNamespace.TRAIN, {"loss": "changed-type"})

    def test_names_are_canonicalized_without_unbounded_user_labels(self):
        collector = DiagnosticsCollector(step=3)
        collector.contribute(DiagnosticNamespace.AUXILIARY, {"My Loss (Left)": 1.0})

        self.assertEqual(dict(collector.snapshot().metrics), {"auxiliary/my_loss_left": 1.0})
        with self.assertRaisesRegex(ValueError, "metric name"):
            collector.contribute(DiagnosticNamespace.AUXILIARY, {"x" * 200: 1.0})

    def test_rank_reduction_defaults_to_numeric_mean_and_preserves_rank_zero_metadata(self):
        reduced = reduce_rank_metrics(
            [
                {"loss": 1.0, "samples": 2, "mode": "nf4", "healthy": True},
                {"loss": 3.0, "samples": 4, "mode": "nf4", "healthy": True},
            ]
        )

        self.assertEqual(
            dict(reduced),
            {"healthy": True, "loss": 2.0, "mode": "nf4", "samples": 3.0},
        )

    def test_rank_reduction_supports_sum_min_max_rank_zero_and_missing_values(self):
        reduced = reduce_rank_metrics(
            [{"samples": 2, "peak": 8.0, "floor": 2.0, "label": "rank-zero"}, {"samples": 3, "peak": 4.0}],
            reductions={"samples": "sum", "peak": "max", "floor": "min", "label": "rank0"},
        )

        self.assertEqual(
            dict(reduced),
            {"floor": 2.0, "label": "rank-zero", "peak": 8.0, "samples": 5.0},
        )

    def test_rank_reduction_filters_nonfinite_values_and_rejects_conflicting_metadata(self):
        with self.assertLogs("simpletuner.helpers.training.diagnostics", level="WARNING"):
            reduced = reduce_rank_metrics([{"loss": math.nan}, {"loss": 4.0}])
        self.assertEqual(dict(reduced), {"loss": 4.0})

        with self.assertRaisesRegex(ValueError, "non-numeric rank values"):
            reduce_rank_metrics([{"mode": "nf4"}, {"mode": "fp8"}])

    def test_rank_reduced_values_can_be_contributed_under_one_namespace(self):
        collector = DiagnosticsCollector(step=8)
        collector.contribute_ranked(
            DiagnosticNamespace.PERFORMANCE,
            [{"samples_per_second": 2.0}, {"samples_per_second": 4.0}],
            reductions={"samples_per_second": "sum"},
        )

        self.assertEqual(collector.snapshot().metrics["performance/samples_per_second"], 6.0)


if __name__ == "__main__":
    unittest.main()
