"""Route and template tests for the experimental Projects catalog."""

import unittest
from unittest.mock import patch

from simpletuner.simpletuner_sdk.server import ServerMode
from simpletuner.simpletuner_sdk.server.dependencies.common import get_config_data
from simpletuner.simpletuner_sdk.server.services.experimental_projects_service import ExperimentalProjectsService
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIDefaults, WebUIStateStore
from tests.unittest_support import APITestCase


class ExperimentalProjectsRoutesTests(APITestCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.service = ExperimentalProjectsService(
            dependency_probe=lambda _name: True,
            capability_probe=lambda _name: True,
        )
        self.route_patch = patch(
            "simpletuner.simpletuner_sdk.server.routes.web.experimental_projects_service",
            self.service,
            create=True,
        )
        self.tab_patch = patch(
            "simpletuner.simpletuner_sdk.server.services.tab_service.experimental_projects_service",
            self.service,
            create=True,
        )
        self.route_patch.start()
        self.tab_patch.start()
        self.client = self.create_test_client(ServerMode.TRAINER)
        self.client.app.dependency_overrides[get_config_data] = lambda: {
            "model_family": "krea2",
            "crepa_enabled": True,
        }
        WebUIStateStore().save_defaults(WebUIDefaults())

    def tearDown(self):
        self.client.app.dependency_overrides.clear()
        self.client.close()
        self.tab_patch.stop()
        self.route_patch.stop()
        super().tearDown()

    def test_projects_is_first_class_trainer_tab(self):
        response = self.client.get("/web/trainer")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-tab="projects"', response.text)
        self.assertIn("Projects", response.text)

    def test_projects_tab_renders_catalog_and_single_detail(self):
        response = self.client.get("/web/trainer/tabs/projects")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-projects-catalog="true"', response.text)
        self.assertEqual(response.text.count('data-project-detail="true"'), 1)
        self.assertIn("C-RADIO REPA", response.text)
        self.assertNotIn("Save Projects", response.text)

    def test_catalog_fragment_lists_only_registered_fork_features(self):
        response = self.client.get("/web/trainer/projects/catalog")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text.count('data-project-card="true"'), 7)
        self.assertIn("Sapiens2 Dense Anchors", response.text)
        self.assertNotIn("PixelDiT", response.text)

    def test_detail_fragment_is_config_aware_and_links_to_canonical_field(self):
        response = self.client.get("/web/trainer/projects/cradio-repa")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-project-readiness="ready"', response.text)
        self.assertIn('href="/web/trainer?field=crepa_enabled#training"', response.text)
        self.assertIn("Enable CREPA", response.text)

    def test_unknown_project_slug_returns_404(self):
        response = self.client.get("/web/trainer/projects/not-a-feature")

        self.assertEqual(response.status_code, 404)

    def test_canonical_field_metadata_endpoint_is_read_only(self):
        response = self.client.get("/api/fields/projects/cradio-repa")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["slug"], "cradio-repa")
        self.assertEqual(payload["configure_url"], "/web/trainer?field=crepa_enabled#training")
        self.assertEqual(payload["fields"][0]["name"], "crepa_enabled")
        self.assertNotIn("value", payload["fields"][0])

    def test_sapiens2_identity_exposes_its_canonical_ui_controls(self):
        response = self.client.get("/api/fields/projects/sapiens2-identity")

        self.assertEqual(200, response.status_code)
        payload = response.json()
        self.assertEqual(
            "/web/trainer?field=sapiens2_identity_anchor_enabled#training",
            payload["configure_url"],
        )
        self.assertEqual("sapiens2_identity_anchor_enabled", payload["fields"][0]["name"])
        self.assertIn("sapiens2_identity_reference_dir", {field["name"] for field in payload["fields"]})

    def test_dense_detail_renders_five_task_status_rows(self):
        self.client.app.dependency_overrides[get_config_data] = lambda: {
            "model_family": "krea2",
            "sapiens2_dense_anchor_enabled": True,
            "sapiens2_dense_anchor_tasks": ["pose", "seg", "normal", "pointmap", "matting"],
        }

        response = self.client.get("/web/trainer/projects/sapiens2-dense-anchors")

        self.assertEqual(200, response.status_code)
        self.assertEqual(5, response.text.count('data-dense-task-row="true"'))
        self.assertIn("Pose", response.text)
        self.assertIn("Matting", response.text)


if __name__ == "__main__":
    unittest.main()
