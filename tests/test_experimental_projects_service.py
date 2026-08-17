"""Tests for read-only experimental Projects catalog aggregation."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from simpletuner.simpletuner_sdk.server.services.experimental_projects_service import (
    ExperimentalProjectsService,
    PreflightCheck,
)
from simpletuner.simpletuner_sdk.server.services.experimental_registry import FeatureReadiness, UpstreamLifecycle


class ExperimentalProjectsServiceTests(unittest.TestCase):
    def make_service(self, *, dependency_probe=None, capability_probe=None, preflight_probes=None):
        return ExperimentalProjectsService(
            dependency_probe=dependency_probe or (lambda _name: True),
            capability_probe=capability_probe or (lambda _name: True),
            preflight_probes=preflight_probes,
        )

    def test_list_features_is_deterministic_and_does_not_mutate_config(self):
        config = {"model_family": "krea2", "crepa_enabled": False, "nested": {"private": "unchanged"}}
        original = copy.deepcopy(config)

        projects = self.make_service().list_features(config)

        self.assertEqual(config, original)
        self.assertEqual(projects[0].slug, "cradio-repa")
        self.assertEqual(projects[-1].slug, "lora-weight-noise")

    def test_enabled_feature_is_ready_and_disabled_feature_is_disabled(self):
        service = self.make_service()

        disabled = service.get_feature("cradio-repa", {"model_family": "krea2", "crepa_enabled": False})
        ready = service.get_feature("cradio-repa", {"model_family": "krea2", "crepa_enabled": True})

        self.assertFalse(disabled.enabled)
        self.assertEqual(disabled.readiness, FeatureReadiness.DISABLED)
        self.assertTrue(ready.enabled)
        self.assertEqual(ready.readiness, FeatureReadiness.READY)

    def test_missing_assets_produce_structured_needs_configuration_check(self):
        service = self.make_service(
            preflight_probes={
                "cradio-repa": lambda _feature, _config: (
                    PreflightCheck(
                        code="missing_assets",
                        message="C-RADIO weights are not cached.",
                        readiness=FeatureReadiness.NEEDS_CONFIGURATION,
                    ),
                )
            }
        )

        project = service.get_feature("cradio-repa", {"model_family": "krea2", "crepa_enabled": True})

        self.assertEqual(project.readiness, FeatureReadiness.NEEDS_CONFIGURATION)
        self.assertEqual(project.checks[0].code, "missing_assets")
        self.assertEqual(project.checks[0].message, "C-RADIO weights are not cached.")

    def test_incompatible_model_family_is_blocked(self):
        project = self.make_service().get_feature(
            "cradio-repa", {"model_family": "flux", "crepa_enabled": True}
        )

        self.assertEqual(project.readiness, FeatureReadiness.BLOCKED)
        self.assertEqual(project.checks[0].code, "incompatible_model_family")

    def test_missing_dependency_is_unavailable(self):
        service = self.make_service(dependency_probe=lambda name: name != "wandb")

        project = service.get_feature("wandb-diagnostics", {"model_family": "krea2"})

        self.assertEqual(project.readiness, FeatureReadiness.UNAVAILABLE)
        self.assertIn("missing_dependency", {check.code for check in project.checks})

    def test_wandb_project_reads_public_safe_queue_commit_and_retirement_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".wandb-checkpoint-artifacts.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "jobs": [
                            {"status": "queued", "remote_committed": False},
                            {"status": "uploading", "remote_committed": False},
                            {
                                "status": "succeeded",
                                "remote_committed": True,
                                "retirement_status": "retired",
                            },
                            {
                                "status": "failed",
                                "remote_committed": False,
                                "error": "redacted upload error",
                                "checkpoint_path": "/private/checkpoint-1",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            project = self.make_service().get_feature(
                "wandb-diagnostics",
                {"report_to": "wandb", "output_dir": str(root)},
            )

        status = project.artifact_status
        self.assertTrue(project.enabled)
        self.assertEqual(status.journal_state, "active")
        self.assertEqual(status.queued, 1)
        self.assertEqual(status.uploading, 1)
        self.assertEqual(status.succeeded, 1)
        self.assertEqual(status.failed, 1)
        self.assertEqual(status.verified, 1)
        self.assertEqual(status.retired, 1)
        self.assertEqual(status.last_error, "redacted upload error")
        self.assertNotIn("checkpoint_path", vars(status))

    def test_wandb_project_reports_idle_without_creating_or_mutating_a_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = self.make_service().get_feature(
                "wandb-diagnostics",
                {"report_to": "wandb", "output_dir": str(root)},
            )

            self.assertEqual(project.artifact_status.journal_state, "idle")
            self.assertEqual(list(root.iterdir()), [])

    def test_missing_capability_is_unavailable(self):
        service = self.make_service(capability_probe=lambda name: name != "manifest-cache")

        project = service.get_feature("hf-streaming-manifest", {"model_family": "krea2"})

        self.assertEqual(project.readiness, FeatureReadiness.UNAVAILABLE)
        self.assertIn("missing_capability", {check.code for check in project.checks})

    def test_project_exposes_lifecycle_and_canonical_edit_target(self):
        project = self.make_service().get_feature(
            "cradio-repa", {"model_family": "krea2", "crepa_enabled": False}
        )

        self.assertEqual(project.lifecycle, UpstreamLifecycle.PARTIAL)
        self.assertEqual(project.configure_url, "/web/trainer?field=crepa_enabled#training")
        self.assertEqual(project.canonical_fields[0].name, "crepa_enabled")
        self.assertEqual(project.canonical_fields[0].ui_label, "Enable CREPA")

    def test_sfad_project_uses_enable_field_and_canonical_dataset_deep_link(self):
        service = self.make_service()

        disabled = service.get_feature("sfad-caption-dropout", {"sfad_caption_dropout_enabled": False})
        enabled = service.get_feature("sfad-caption-dropout", {"sfad_caption_dropout_enabled": True})

        self.assertFalse(disabled.enabled)
        self.assertTrue(enabled.enabled)
        self.assertEqual(enabled.configure_url, "/web/trainer?field=sfad_caption_dropout_enabled#datasets")
        self.assertEqual(enabled.canonical_fields[0].name, "sfad_caption_dropout_enabled")

    def test_probe_receives_copy_so_it_cannot_mutate_active_config(self):
        config = {"model_family": "krea2", "crepa_enabled": True, "nested": {"value": "safe"}}

        def mutating_probe(_feature, probe_config):
            probe_config["nested"]["value"] = "changed"
            return ()

        service = self.make_service(preflight_probes={"cradio-repa": mutating_probe})
        service.get_feature("cradio-repa", config)

        self.assertEqual(config["nested"]["value"], "safe")

    def test_sapiens2_identity_reports_missing_and_ready_reference_assets(self):
        from simpletuner.simpletuner_sdk.server.services.experimental_projects_service import (
            sapiens2_identity_preflight,
        )

        service = self.make_service(preflight_probes={"sapiens2-identity": sapiens2_identity_preflight})
        missing = service.get_feature(
            "sapiens2-identity",
            {"model_family": "krea2", "sapiens2_identity_anchor_enabled": True},
        )
        self.assertEqual(FeatureReadiness.NEEDS_CONFIGURATION, missing.readiness)
        self.assertIn("missing_references", {check.code for check in missing.checks})

        with tempfile.TemporaryDirectory() as directory:
            reference_dir = Path(directory) / "refs"
            reference_dir.mkdir()
            (reference_dir / "reference.png").write_bytes(b"placeholder")
            ready = service.get_feature(
                "sapiens2-identity",
                {
                    "model_family": "krea2",
                    "sapiens2_identity_anchor_enabled": True,
                    "sapiens2_identity_reference_dir": str(reference_dir),
                },
            )

        self.assertEqual(FeatureReadiness.READY, ready.readiness)
        self.assertEqual((), ready.checks)

    def test_dense_project_exposes_compact_five_task_asset_and_cache_status(self):
        from simpletuner.helpers.training.sapiens2 import SAPIENS2_DENSE_1B_ASSETS

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hub = root / "hub"
            target_cache = root / "targets"
            pose = SAPIENS2_DENSE_1B_ASSETS["pose"]
            snapshot = hub / "models--facebook--sapiens2-pose-1b" / "snapshots" / pose.revision
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"placeholder")
            target_cache.mkdir()
            (target_cache / ".sapiens2_dense_status.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "sample_count": 2,
                        "tasks": {"pose": {"revision": pose.revision, "target_count": 2}},
                    }
                ),
                encoding="utf-8",
            )
            project = self.make_service().get_feature(
                "sapiens2-dense-anchors",
                {
                    "model_family": "krea2",
                    "sapiens2_dense_anchor_enabled": True,
                    "sapiens2_dense_anchor_tasks": ["pose", "seg", "normal", "pointmap", "matting"],
                    "cache_dir": str(hub),
                    "sapiens2_dense_target_cache_dir": str(target_cache),
                },
            )

        self.assertEqual(5, len(project.task_statuses))
        pose_row = project.task_statuses[0]
        self.assertEqual("pose", pose_row.task)
        self.assertEqual("cached", pose_row.download_state)
        self.assertEqual("complete", pose_row.target_state)
        self.assertEqual("ready", pose_row.readiness)
        self.assertEqual("download required", project.task_statuses[1].download_state)
        self.assertEqual("preflight required", project.task_statuses[1].target_state)

    def test_huggingface_streaming_readiness_comes_from_dataset_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "datasets.json"
            plan.write_text(
                json.dumps(
                    [
                        {
                            "id": "streaming-images",
                            "type": "huggingface",
                            "dataset_type": "image",
                            "dataset_name": "example/images",
                            "streaming": True,
                            "streaming_manifest_sample_limit": 10,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            project = self.make_service().get_feature(
                "hf-streaming-manifest", {"data_backend_config": str(plan)}
            )

        self.assertTrue(project.enabled)
        self.assertEqual(FeatureReadiness.NEEDS_CONFIGURATION, project.readiness)
        self.assertIn("manifest_preflight_required", {check.code for check in project.checks})
        self.assertEqual(project.configure_url, "/web/trainer?field=streaming#datasets")


if __name__ == "__main__":
    unittest.main()
