"""Tests for read-only experimental Projects catalog aggregation."""

import copy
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


if __name__ == "__main__":
    unittest.main()
