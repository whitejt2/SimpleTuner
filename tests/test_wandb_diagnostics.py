import os
import inspect
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

from PIL import Image

from simpletuner.helpers.training.diagnostics import DiagnosticNamespace, DiagnosticsCollector
from simpletuner.helpers.training.trainer import Trainer
from simpletuner.helpers.training.validation_images import log_images_to_trackers
from simpletuner.helpers.training.wandb_diagnostics import (
    WandbDiagnosticsSink,
    log_non_wandb_trackers,
    snapshot_from_step_metrics,
    wandb_requested,
)


class FakeTracker:
    def __init__(self, name, run=None):
        self.name = name
        self.log = MagicMock()
        self.tracker = run


class FakeAccelerator:
    def __init__(self, trackers, *, is_main_process=True):
        self.trackers = list(trackers)
        self.is_main_process = is_main_process

    def get_tracker(self, name, *args, **kwargs):
        return next(tracker for tracker in self.trackers if tracker.name == name)


class FakeWandb:
    def __init__(self):
        self.images = []
        self.tables = []
        self.artifacts = []

    def Image(self, image, caption=None):
        result = SimpleNamespace(kind="image", image=image, caption=caption)
        self.images.append(result)
        return result

    def Table(self, columns, data=None):
        table = SimpleNamespace(kind="table", columns=list(columns), data=list(data or []))
        table.add_data = lambda *row: table.data.append(list(row))
        self.tables.append(table)
        return table

    def Artifact(self, name, type, metadata=None):
        artifact = SimpleNamespace(name=name, type=type, metadata=metadata or {}, files=[])
        artifact.add_file = lambda path, name, policy="mutable": artifact.files.append(
            {"path": path, "name": name, "policy": policy, "exists_during_add": Path(path).exists()}
        )
        self.artifacts.append(artifact)
        return artifact


def snapshot(step=4):
    collector = DiagnosticsCollector(step=step)
    collector.contribute(DiagnosticNamespace.TRAIN, {"loss": 0.25})
    collector.contribute(DiagnosticNamespace.OPTIMIZER, {"learning_rate": 1e-4})
    return collector.snapshot()


class WandbDiagnosticsSinkTests(unittest.TestCase):
    def setUp(self):
        previous_disable_level = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        self.addCleanup(logging.disable, previous_disable_level)

    def test_wandb_request_detection_includes_all_platforms(self):
        self.assertTrue(wandb_requested("wandb"))
        self.assertTrue(wandb_requested("all"))
        self.assertTrue(wandb_requested("tensorboard,wandb"))
        self.assertFalse(wandb_requested("tensorboard"))

    def test_rank_zero_emits_one_grouped_log_call_with_explicit_global_step(self):
        wandb_tracker = FakeTracker("wandb")
        sink = WandbDiagnosticsSink(FakeAccelerator([wandb_tracker]), enabled=True)

        emitted = sink.emit(snapshot(step=12))

        self.assertTrue(emitted)
        wandb_tracker.log.assert_called_once_with(
            {"optimizer/learning_rate": 1e-4, "train/loss": 0.25},
            step=12,
        )

    def test_non_main_rank_never_owns_wandb_logging(self):
        wandb_tracker = FakeTracker("wandb")
        sink = WandbDiagnosticsSink(
            FakeAccelerator([wandb_tracker], is_main_process=False),
            enabled=True,
        )

        self.assertFalse(sink.emit(snapshot()))
        wandb_tracker.log.assert_not_called()

    def test_duplicate_optimizer_step_is_not_logged_twice(self):
        wandb_tracker = FakeTracker("wandb")
        sink = WandbDiagnosticsSink(FakeAccelerator([wandb_tracker]), enabled=True)

        self.assertTrue(sink.emit(snapshot(step=7)))
        with self.assertLogs("simpletuner.helpers.training.wandb_diagnostics", level="WARNING"):
            self.assertFalse(sink.emit(snapshot(step=7)))

        wandb_tracker.log.assert_called_once()

    def test_legacy_step_metrics_are_assigned_to_stable_namespaces(self):
        result = snapshot_from_step_metrics(
            9,
            {
                "train_loss": 0.5,
                "optimization_loss": 0.25,
                "learning_rate": 1e-4,
                "epoch": 2,
                "aux_loss/crepa_loss": 0.1,
                "identity_loss": 0.2,
                "dense_depth_loss": 0.3,
                "loss/val/pooled": 0.4,
                "samples_per_second": 2.0,
                "vae_cache_hit_rate": 0.75,
                "memory_allocated_bytes": 1024,
                "compile_mode": "reduce-overhead",
                "forward_seconds": 0.6,
                "unclassified": 3,
            },
        )

        self.assertEqual(result.metrics["train/loss"], 0.5)
        self.assertEqual(result.metrics["train/optimization_loss"], 0.25)
        self.assertEqual(result.metrics["optimizer/learning_rate"], 1e-4)
        self.assertEqual(result.metrics["crepa/loss"], 0.1)
        self.assertEqual(result.metrics["identity/loss"], 0.2)
        self.assertEqual(result.metrics["dense/depth_loss"], 0.3)
        self.assertEqual(result.metrics["validation/loss_pooled"], 0.4)
        self.assertEqual(result.metrics["performance/samples_per_second"], 2.0)
        self.assertEqual(result.metrics["cache/vae_hit_rate"], 0.75)
        self.assertEqual(result.metrics["gpu/memory_allocated_bytes"], 1024)
        self.assertEqual(result.metrics["runtime/compile_mode"], "reduce-overhead")
        self.assertEqual(result.metrics["timing/forward_seconds"], 0.6)
        self.assertEqual(result.metrics["auxiliary/unclassified"], 3)

    def test_non_wandb_trackers_are_preserved_independently(self):
        wandb_tracker = FakeTracker("wandb")
        tensorboard = FakeTracker("tensorboard")
        comet = FakeTracker("comet_ml")
        accelerator = FakeAccelerator([wandb_tracker, tensorboard, comet])

        log_non_wandb_trackers(accelerator, snapshot(step=8))

        wandb_tracker.log.assert_not_called()
        tensorboard.log.assert_called_once_with(
            {"optimizer/learning_rate": 1e-4, "train/loss": 0.25}, step=8
        )
        comet.log.assert_called_once_with(
            {"optimizer/learning_rate": 1e-4, "train/loss": 0.25}, step=8
        )

    def test_enabled_failure_is_visible_and_warn_policy_keeps_other_trackers_available(self):
        wandb_tracker = FakeTracker("wandb")
        wandb_tracker.log.side_effect = RuntimeError("network down")
        tensorboard = FakeTracker("tensorboard")
        accelerator = FakeAccelerator([wandb_tracker, tensorboard])
        sink = WandbDiagnosticsSink(accelerator, enabled=True, failure_policy="warn")

        log_non_wandb_trackers(accelerator, snapshot())
        with self.assertLogs("simpletuner.helpers.training.wandb_diagnostics", level="ERROR") as captured:
            self.assertFalse(sink.emit(snapshot()))

        self.assertEqual(sink.status, "error")
        self.assertIn("network down", captured.output[0])
        tensorboard.log.assert_called_once()

    def test_warn_policy_redacts_credentials_and_local_paths_from_sdk_errors(self):
        tracker = FakeTracker("wandb")
        tracker.log.side_effect = RuntimeError(
            "request https://alice:private-password@example.com failed at /home/alice/private/run"
        )
        sink = WandbDiagnosticsSink(FakeAccelerator([tracker]), enabled=True, failure_policy="warn")

        with self.assertLogs("simpletuner.helpers.training.wandb_diagnostics", level="ERROR") as captured:
            self.assertFalse(sink.emit(snapshot()))

        rendered = "\n".join(captured.output)
        self.assertNotIn("alice", rendered)
        self.assertNotIn("private-password", rendered)
        self.assertIn("[REDACTED]", rendered)
        self.assertIn("[REDACTED_PATH]", rendered)

    def test_raise_and_disable_failure_policies_are_explicit(self):
        raising_tracker = FakeTracker("wandb")
        raising_tracker.log.side_effect = RuntimeError("bad run")
        raising = WandbDiagnosticsSink(
            FakeAccelerator([raising_tracker]), enabled=True, failure_policy="raise"
        )
        with self.assertRaisesRegex(RuntimeError, "bad run"):
            raising.emit(snapshot())

        disabling_tracker = FakeTracker("wandb")
        disabling_tracker.log.side_effect = RuntimeError("bad run")
        disabling = WandbDiagnosticsSink(
            FakeAccelerator([disabling_tracker]), enabled=True, failure_policy="disable"
        )
        with self.assertLogs("simpletuner.helpers.training.wandb_diagnostics", level="ERROR"):
            self.assertFalse(disabling.emit(snapshot()))
        self.assertEqual(disabling.status, "disabled_after_error")
        self.assertFalse(disabling.emit(snapshot(step=5)))
        disabling_tracker.log.assert_called_once()

    def test_disabled_or_unavailable_wandb_is_graceful_but_not_silent_when_requested(self):
        disabled = WandbDiagnosticsSink(FakeAccelerator([]), enabled=False)
        self.assertFalse(disabled.emit(snapshot()))
        self.assertEqual(disabled.status, "disabled")

        with self.assertLogs("simpletuner.helpers.training.wandb_diagnostics", level="WARNING") as captured:
            unavailable = WandbDiagnosticsSink(FakeAccelerator([]), enabled=True)
        self.assertEqual(unavailable.status, "unavailable")
        self.assertIn("requested", captured.output[0])
        self.assertFalse(unavailable.emit(snapshot()))

    def test_unstarted_accelerate_wandb_tracker_is_unavailable(self):
        from accelerate.tracking import WandBTracker

        tracker = WandBTracker("test-project")
        with self.assertLogs("simpletuner.helpers.training.wandb_diagnostics", level="WARNING"):
            sink = WandbDiagnosticsSink(FakeAccelerator([tracker]), enabled=True)

        self.assertEqual("unavailable", sink.status)
        self.assertFalse(sink.emit(snapshot()))

    def test_run_identity_reports_resume_and_offline_mode(self):
        run = SimpleNamespace(
            id="stable-run-id",
            name="continued-run",
            resumed=True,
            settings=SimpleNamespace(mode="offline"),
        )
        sink = WandbDiagnosticsSink(
            FakeAccelerator([FakeTracker("wandb", run=run)]),
            enabled=True,
        )

        self.assertEqual(sink.run_identity.run_id, "stable-run-id")
        self.assertEqual(sink.run_identity.run_name, "continued-run")
        self.assertTrue(sink.run_identity.resumed)
        self.assertEqual(sink.run_identity.mode, "offline")

    def test_environment_offline_mode_is_reported_when_sdk_settings_are_unavailable(self):
        with patch.dict(os.environ, {"WANDB_MODE": "offline"}):
            sink = WandbDiagnosticsSink(
                FakeAccelerator([FakeTracker("wandb", run=SimpleNamespace(id="run"))]),
                enabled=True,
            )
        self.assertEqual(sink.run_identity.mode, "offline")

    def test_validation_gallery_has_namespaced_keys_and_captions(self):
        fake_wandb = FakeWandb()
        tracker = FakeTracker("wandb")
        sink = WandbDiagnosticsSink(
            FakeAccelerator([tracker]), enabled=True, wandb_module=fake_wandb
        )
        images = {"portrait": [Image.new("RGB", (16, 16)), Image.new("RGB", (32, 32))]}

        self.assertTrue(sink.emit_validation(images, [512, (768, 512)], layout="gallery", step=20))

        payload = tracker.log.call_args.args[0]
        self.assertEqual(
            set(payload),
            {"validation/images/portrait/0_512", "validation/images/portrait/1_768x512"},
        )
        self.assertEqual(fake_wandb.images[0].caption, "portrait - 512")
        self.assertEqual(fake_wandb.images[1].caption, "portrait - 768x512")
        self.assertEqual(tracker.log.call_args.kwargs["step"], 20)

    def test_validation_table_has_prompt_resolution_columns_and_captioned_media(self):
        fake_wandb = FakeWandb()
        tracker = FakeTracker("wandb")
        sink = WandbDiagnosticsSink(
            FakeAccelerator([tracker]), enabled=True, wandb_module=fake_wandb
        )

        sink.emit_validation(
            {"cat": [Image.new("RGB", (8, 8))]},
            [(1024, 768), 512],
            layout="table",
            step=3,
        )

        payload = tracker.log.call_args.args[0]
        table = payload["validation/images_table"]
        self.assertEqual(table.columns, ["prompt", "1024x768", "512"])
        self.assertEqual(table.data[0][0], "cat")
        self.assertEqual(table.data[0][1].caption, "cat - 1024x768")
        self.assertIsNone(table.data[0][2])

    def test_validation_image_router_uses_shared_sink_and_preserves_tensorboard(self):
        sink = MagicMock()
        wandb_tracker = FakeTracker("wandb")
        tensorboard = FakeTracker("tensorboard")
        tensorboard.log_images = MagicMock()
        accelerator = FakeAccelerator([wandb_tracker, tensorboard])
        accelerator._simpletuner_wandb_diagnostics_sink = sink
        config = SimpleNamespace(tracker_image_layout="gallery")
        images = {"sample": [Image.new("RGB", (8, 8))]}

        with patch(
            "simpletuner.helpers.training.validation_images.StateTracker.get_global_step",
            return_value=11,
        ):
            log_images_to_trackers(accelerator, images, [512], config)

        sink.emit_validation.assert_called_once_with(images, [512], layout="gallery", step=11)
        wandb_tracker.log.assert_not_called()
        tensorboard.log_images.assert_called_once()

    def test_run_artifacts_are_explicit_opt_in_and_do_not_delete_local_sources(self):
        fake_wandb = FakeWandb()
        run = SimpleNamespace(id="run-id", log_artifact=MagicMock())
        sink = WandbDiagnosticsSink(
            FakeAccelerator([FakeTracker("wandb", run=run)]),
            enabled=True,
            wandb_module=fake_wandb,
        )
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "trainer.log"
            log_path.write_text("token=hf_private_log_value", encoding="utf-8")

            self.assertFalse(
                sink.upload_redacted_run_artifacts(
                    config={"learning_rate": 1e-4},
                    logs={"trainer": log_path},
                    enabled=False,
                    artifact_name="run-diagnostics",
                )
            )
            self.assertTrue(log_path.exists())
            self.assertEqual(fake_wandb.artifacts, [])
            run.log_artifact.assert_not_called()

            self.assertTrue(
                sink.upload_redacted_run_artifacts(
                    config={"learning_rate": 1e-4, "token": "hf_private_config_value"},
                    logs={"trainer": log_path},
                    enabled=True,
                    artifact_name="run-diagnostics",
                )
            )
            self.assertTrue(log_path.exists())

        artifact = fake_wandb.artifacts[0]
        self.assertEqual(artifact.type, "run-diagnostics")
        self.assertEqual({item["name"] for item in artifact.files}, {"config.json", "logs/trainer.log"})
        self.assertTrue(all(item["policy"] == "mutable" for item in artifact.files))
        self.assertTrue(all(item["exists_during_add"] for item in artifact.files))
        self.assertTrue(all(not Path(item["path"]).exists() for item in artifact.files))
        run.log_artifact.assert_called_once_with(artifact)

    def test_trainer_uploads_independently_selected_config_and_runtime_logs_once(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime_log = Path(directory) / "stdout.log"
            runtime_log.write_text("token=hf_private_runtime", encoding="utf-8")
            trainer = object.__new__(Trainer)
            trainer.accelerator = SimpleNamespace(is_main_process=True)
            trainer.config = SimpleNamespace(
                wandb_artifact_upload_config=False,
                wandb_artifact_upload_logs=True,
                wandb_artifact_max_log_bytes=4096,
                tracker_run_name="artifact run",
            )
            trainer._wandb_public_config = {"token": "hf_private_config"}
            trainer._wandb_run_artifacts_uploaded = False
            sink = MagicMock()
            sink.upload_redacted_run_artifacts.return_value = True
            trainer._ensure_wandb_diagnostics_sink = MagicMock(return_value=sink)

            with patch.dict(os.environ, {"SIMPLETUNER_RUNTIME_LOG_FILE": str(runtime_log)}, clear=False):
                self.assertTrue(trainer._upload_wandb_run_artifacts())
                self.assertFalse(trainer._upload_wandb_run_artifacts())

        sink.upload_redacted_run_artifacts.assert_called_once_with(
            config={"token": "hf_private_config"},
            logs={"runtime": runtime_log},
            enabled=True,
            include_config=False,
            artifact_name="artifact-run-run-diagnostics",
            max_log_bytes=4096,
        )

    def test_trainer_enriches_step_metrics_with_runtime_throughput_data_and_gpu_memory(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(num_processes=2)
        trainer.config = SimpleNamespace(
            train_batch_size=3,
            gradient_accumulation_steps=4,
            base_model_precision="nf4-bnb",
            sdnq_compile_mode="eager",
        )
        trainer.iteration_tracker = SimpleNamespace(latest_step_duration=2.0)

        with patch("simpletuner.helpers.training.trainer.torch.cuda.is_available", return_value=True), patch(
            "simpletuner.helpers.training.trainer.torch.cuda.memory_allocated", return_value=1024
        ), patch("simpletuner.helpers.training.trainer.torch.cuda.memory_reserved", return_value=2048), patch(
            "simpletuner.helpers.training.trainer.torch.cuda.max_memory_allocated", return_value=4096
        ):
            enriched = trainer._enrich_step_diagnostics({"train_loss": 0.5})

        self.assertEqual(enriched["step_seconds"], 2.0)
        self.assertEqual(enriched["steps_per_second"], 0.5)
        self.assertEqual(enriched["samples_per_second"], 12.0)
        self.assertEqual(enriched["batch_size"], 3)
        self.assertEqual(enriched["gradient_accumulation_steps"], 4)
        self.assertEqual(enriched["world_size"], 2)
        self.assertEqual(enriched["memory_allocated_bytes"], 1024)
        self.assertEqual(enriched["memory_reserved_bytes"], 2048)
        self.assertEqual(enriched["memory_peak_allocated_bytes"], 4096)
        self.assertEqual(enriched["quantization"], "nf4-bnb")
        self.assertEqual(enriched["compile_mode"], "eager")

    def test_trainer_flattens_bounded_sfad_batch_metrics_for_all_trackers(self):
        trainer = object.__new__(Trainer)
        batch = {
            "sfad/metrics": {
                "sfad/total_captions": 4,
                "sfad/active_captions": 3,
                "sfad/dropped_tokens": 11,
                "sfad/protected_phrase_hits": 2,
                "sfad/skipped_captions": 1,
                "sfad/output_tokens": 37,
                "sfad/effective_strength": 0.75,
            },
            "sfad/selected_variants": {"variant_0": 1, "variant_1": 2, "variant_3": 1},
        }

        metrics = trainer._sfad_step_metrics(batch)
        snapshot = snapshot_from_step_metrics(8, metrics)

        self.assertEqual(metrics["sfad/active_rate"], 0.75)
        self.assertEqual(metrics["sfad/protected_phrase_hits"], 2.0)
        self.assertEqual(metrics["sfad/variant_0"], 1.0)
        self.assertEqual(metrics["sfad/variant_3"], 1.0)
        self.assertEqual(snapshot.metrics["sfad/active_rate"], 0.75)
        self.assertEqual(snapshot.metrics["sfad/variant_1"], 2.0)

    def test_trainer_omits_sfad_metrics_when_feature_is_inactive(self):
        trainer = object.__new__(Trainer)

        self.assertEqual(trainer._sfad_step_metrics({"sfad/metrics": {}, "sfad/selected_variants": {}}), {})

    def test_trainer_emits_one_shared_snapshot_to_wandb_and_other_trackers(self):
        wandb_sink = MagicMock()
        tensorboard = FakeTracker("tensorboard")
        wandb_tracker = FakeTracker("wandb")
        trainer = object.__new__(Trainer)
        trainer.accelerator = FakeAccelerator([wandb_tracker, tensorboard])
        trainer.config = SimpleNamespace(report_to="wandb")
        trainer.wandb_diagnostics_sink = wandb_sink
        trainer.iteration_tracker = SimpleNamespace(latest_step_duration=None)

        result = trainer._emit_training_diagnostics(
            step=14,
            metrics={"train_loss": 0.25, "learning_rate": 1e-4},
            wandb_media={"diagnostics/scatter": "plot"},
        )

        self.assertEqual(result.step, 14)
        self.assertEqual(result.metrics["train/loss"], 0.25)
        wandb_sink.emit.assert_called_once_with(result, media={"diagnostics/scatter": "plot"})
        tensorboard.log.assert_called_once_with(dict(result.metrics), step=14)
        wandb_tracker.log.assert_not_called()

    def test_trainer_attaches_sink_once_with_configured_failure_policy(self):
        tracker = FakeTracker("wandb")
        trainer = object.__new__(Trainer)
        trainer.accelerator = FakeAccelerator([tracker])
        trainer.config = SimpleNamespace(report_to="wandb", wandb_failure_policy="raise")
        trainer.wandb_diagnostics_sink = None

        first = trainer._ensure_wandb_diagnostics_sink()
        second = trainer._ensure_wandb_diagnostics_sink()

        self.assertIs(first, second)
        self.assertIs(trainer.accelerator._simpletuner_wandb_diagnostics_sink, first)
        self.assertEqual(first.failure_policy, "raise")

    def test_sink_builds_checkpoint_uploader_from_the_active_run(self):
        fake_wandb = FakeWandb()
        run = SimpleNamespace(id="run-id", log_artifact=MagicMock())
        sink = WandbDiagnosticsSink(
            FakeAccelerator([FakeTracker("wandb", run=run)]),
            enabled=True,
            wandb_module=fake_wandb,
        )

        uploader = sink.create_checkpoint_uploader("my training run")

        self.assertIs(uploader.run, run)
        self.assertEqual(uploader.artifact_prefix, "my-training-run")
        self.assertTrue(uploader.allow_commit_receipts)

    def test_offline_sink_disables_remote_checkpoint_commit_receipts(self):
        run = SimpleNamespace(
            id="offline-run",
            settings=SimpleNamespace(mode="offline"),
            log_artifact=MagicMock(),
        )
        sink = WandbDiagnosticsSink(
            FakeAccelerator([FakeTracker("wandb", run=run)]),
            enabled=True,
            wandb_module=FakeWandb(),
        )

        uploader = sink.create_checkpoint_uploader("offline")

        self.assertFalse(uploader.allow_commit_receipts)

    def test_trainer_initializes_and_reuses_bounded_checkpoint_artifact_manager(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(is_main_process=True)
        trainer.config = SimpleNamespace(
            wandb_artifact_upload_checkpoints=True,
            wandb_artifact_queue_size=3,
            wandb_artifact_retries=4,
            wandb_artifact_retry_delay_seconds=0.5,
            output_dir="/tmp/output",
            tracker_run_name="diagnostic-run",
        )
        trainer.wandb_artifact_manager = None
        sink = MagicMock()
        sink.create_checkpoint_uploader.return_value = "uploader"
        trainer._ensure_wandb_diagnostics_sink = MagicMock(return_value=sink)
        manager = MagicMock()

        with patch("simpletuner.helpers.training.trainer.ArtifactUploadManager", return_value=manager) as factory:
            first = trainer._ensure_wandb_artifact_manager()
            second = trainer._ensure_wandb_artifact_manager()

        self.assertIs(first, manager)
        self.assertIs(second, manager)
        sink.create_checkpoint_uploader.assert_called_once_with("diagnostic-run")
        factory.assert_called_once_with(
            "uploader",
            is_main_process=True,
            queue_size=3,
            retries=4,
            retry_delay_seconds=0.5,
            journal_path=Path("/tmp/output/.wandb-checkpoint-artifacts.json"),
        )

    def test_trainer_builds_opt_in_retirement_with_resume_and_reader_guards(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(is_main_process=True)
        trainer.config = SimpleNamespace(
            wandb_artifact_upload_checkpoints=True,
            wandb_artifact_delete_local_after_upload=True,
            wandb_artifact_minimum_local_checkpoints=2,
            output_dir="/tmp/output",
            tracker_run_name="diagnostic-run",
            resume_from_checkpoint=None,
        )
        trainer.wandb_artifact_manager = None
        trainer._hub_upload_futures = []
        trainer.should_abort = False
        trainer.checkpoint_state_remove = MagicMock()
        sink = MagicMock()
        sink.create_checkpoint_uploader.return_value = "uploader"
        trainer._ensure_wandb_diagnostics_sink = MagicMock(return_value=sink)
        retirement = MagicMock()

        with (
            patch(
                "simpletuner.helpers.training.trainer.VerifiedCheckpointRetirement",
                return_value=retirement,
            ) as retirement_factory,
            patch("simpletuner.helpers.training.trainer.ArtifactUploadManager") as manager_factory,
        ):
            trainer._ensure_wandb_artifact_manager()

        retirement_factory.assert_called_once_with(
            enabled=True,
            checkpoint_root=Path("/tmp/output"),
            minimum_local_checkpoints=2,
            active_resume_checkpoint=ANY,
            has_outstanding_readers=ANY,
            remove_checkpoint=ANY,
        )
        remove = retirement_factory.call_args.kwargs["remove_checkpoint"]
        remove(Path("/tmp/output/checkpoint-12"))
        trainer.checkpoint_state_remove.assert_called_once_with("/tmp/output", "checkpoint-12")
        manager_factory.assert_called_once_with(
            "uploader",
            is_main_process=True,
            queue_size=2,
            retries=2,
            retry_delay_seconds=1.0,
            journal_path=Path("/tmp/output/.wandb-checkpoint-artifacts.json"),
            retirement_policy=retirement,
        )

    def test_trainer_submits_only_completed_standard_checkpoints_after_assets(self):
        source = inspect.getsource(Trainer.train)
        step_population = source.index("self._populate_checkpoint_assets(step_checkpoint_path)")
        step_submission = source.index("self._submit_wandb_checkpoint_artifact(step_checkpoint_path)")
        epoch_population = source.index("self._populate_checkpoint_assets(epoch_checkpoint_dir)")
        epoch_submission = source.index("self._submit_wandb_checkpoint_artifact(epoch_checkpoint_dir)")

        self.assertLess(step_population, step_submission)
        self.assertLess(epoch_population, epoch_submission)

    def test_trainer_checkpoint_artifact_submit_and_shutdown_are_policy_safe(self):
        trainer = object.__new__(Trainer)
        manager = MagicMock()
        manager.submit.return_value = "job-id"
        trainer.wandb_artifact_manager = manager
        trainer.state = {"global_step": 22}
        trainer.should_abort = False

        self.assertEqual(trainer._submit_wandb_checkpoint_artifact("/tmp/checkpoint-22"), "job-id")
        manager.submit.assert_called_once_with("/tmp/checkpoint-22", step=22)
        trainer._close_wandb_checkpoint_artifacts()
        manager.close.assert_called_once_with(drain=True, raise_errors=False)

        interrupted = object.__new__(Trainer)
        interrupted.wandb_artifact_manager = MagicMock()
        interrupted.should_abort = True
        interrupted._close_wandb_checkpoint_artifacts()
        interrupted.wandb_artifact_manager.close.assert_called_once_with(drain=False, raise_errors=False)

    def test_trainer_reports_each_background_artifact_failure_only_once(self):
        trainer = object.__new__(Trainer)
        failed = SimpleNamespace(job_id="job-1", status="failed", error="upload rejected")
        trainer.wandb_artifact_manager = MagicMock()
        trainer.wandb_artifact_manager.poll.return_value = (failed,)
        trainer._wandb_reported_artifact_failures = set()
        trainer._ensure_wandb_diagnostics_sink = MagicMock(
            return_value=SimpleNamespace(failure_policy="warn")
        )

        with self.assertLogs("SimpleTuner", level="ERROR") as captured:
            trainer._poll_wandb_checkpoint_artifacts()
            trainer._poll_wandb_checkpoint_artifacts()

        self.assertEqual(len(captured.records), 1)
        trainer.wandb_artifact_manager.poll.assert_called_with(raise_errors=False)


if __name__ == "__main__":
    unittest.main()
