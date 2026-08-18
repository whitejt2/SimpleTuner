#!/usr/bin/env python3
"""Test that invalid fields are not saved to config files."""

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from simpletuner.simpletuner_sdk.server.services.training_service import build_config_bundle


class TestConfigFieldValidation(unittest.TestCase):
    """Test that only valid registry fields are saved to config."""

    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store")
    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_webui_state")
    def test_invalid_fields_not_in_save_config(self, mock_state, mock_store):
        """Test that UI-only fields are excluded from save_config."""
        # Mock the store and state
        mock_store_instance = MagicMock()
        mock_store_instance.get_active_config.return_value = "test_config"
        mock_store_instance.load_config.return_value = ({}, {})
        mock_store.return_value = mock_store_instance

        mock_state_instance = MagicMock()
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/tmp/configs"
        mock_defaults.output_dir = "/tmp/output"
        mock_state.return_value = (mock_state_instance, mock_defaults)

        # Create form data with both valid and invalid fields
        form_data = {
            "--model_family": "pixart_sigma",
            "--output_dir": "/tmp/output",
            "--model_type": "lora",
            "--optimizer": "adamw_bf16",
            "--data_backend_config": "/tmp/config.json",
            # Invalid fields that should be filtered
            "currentDataset.resolution_type": "pixel_area",
            "datasets_page_data_backend_config": "some_config.json",
            "--currentDataset.cache_dir": "cache",
        }

        bundle = build_config_bundle(form_data)

        # Check that invalid fields are NOT in save_config
        self.assertNotIn("currentDataset.resolution_type", bundle.save_config)
        self.assertNotIn("datasets_page_data_backend_config", bundle.save_config)
        self.assertNotIn("currentDataset.cache_dir", bundle.save_config)

        # Check that valid fields ARE in save_config
        self.assertIn("model_family", bundle.save_config)
        self.assertIn("output_dir", bundle.save_config)
        self.assertIn("model_type", bundle.save_config)
        self.assertIn("optimizer", bundle.save_config)

    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store")
    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_webui_state")
    def test_webhook_config_preserved_in_save(self, mock_state, mock_store):
        """Test that user-provided webhook_config is properly preserved as a list."""
        # Mock the store and state
        mock_store_instance = MagicMock()
        mock_store_instance.get_active_config.return_value = "test_config"
        mock_store_instance.load_config.return_value = ({}, {})
        mock_store.return_value = mock_store_instance

        mock_state_instance = MagicMock()
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/tmp/configs"
        mock_defaults.output_dir = "/tmp/output"
        mock_state.return_value = (mock_state_instance, mock_defaults)

        # Create form data with user-provided webhook config
        user_webhook = [{"webhook_type": "discord", "webhook_url": "https://discord.com/api/webhooks/123"}]
        form_data = {
            "--model_family": "pixart_sigma",
            "--output_dir": "/tmp/output",
            "--model_type": "lora",
            "--optimizer": "adamw_bf16",
            "--data_backend_config": "/tmp/config.json",
            "--webhook_config": json.dumps(user_webhook),
        }

        bundle = build_config_bundle(form_data)

        # User-provided webhook_config should be in save_config as a list
        self.assertIn("webhook_config", bundle.save_config)
        self.assertIsInstance(bundle.save_config["webhook_config"], list)
        self.assertEqual(len(bundle.save_config["webhook_config"]), 1)
        self.assertEqual(bundle.save_config["webhook_config"][0]["webhook_type"], "discord")

    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store")
    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_webui_state")
    def test_ssl_no_verify_true_for_localhost_https(self, mock_state, mock_store):
        """Test that ssl_no_verify is True for localhost HTTPS webhooks at runtime."""
        # Mock the store and state
        mock_store_instance = MagicMock()
        mock_store_instance.get_active_config.return_value = "test_config"
        mock_store_instance.load_config.return_value = ({}, {})
        mock_store.return_value = mock_store_instance

        mock_state_instance = MagicMock()
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/tmp/configs"
        mock_defaults.output_dir = "/tmp/output"
        mock_state.return_value = (mock_state_instance, mock_defaults)

        # Create form data
        form_data = {
            "--model_family": "pixart_sigma",
            "--output_dir": "/tmp/output",
            "--model_type": "lora",
            "--optimizer": "adamw_bf16",
            "--data_backend_config": "/tmp/config.json",
        }

        import os

        # Test with SSL enabled
        # Need to reload the module to pick up new env vars
        with patch.dict(os.environ, {"SIMPLETUNER_SSL_ENABLED": "true"}, clear=False):
            # Force re-evaluation of DEFAULT_WEBHOOK_CONFIG
            from importlib import reload

            from simpletuner.simpletuner_sdk.server.services import webhook_defaults

            reload(webhook_defaults)

            # Patch the DEFAULT_WEBHOOK_CONFIG in training_service
            with patch(
                "simpletuner.simpletuner_sdk.server.services.training_service.DEFAULT_WEBHOOK_CONFIG",
                webhook_defaults.get_default_webhook_config(),
            ):
                bundle = build_config_bundle(form_data)

                # WebUI callback with ssl_no_verify should be in complete_config (runtime)
                # not in save_config (the WebUI callback is merged at runtime, not saved)
                webhook_config = bundle.complete_config.get("--webhook_config")
                self.assertIsNotNone(webhook_config)
                self.assertIsInstance(webhook_config, list)
                self.assertTrue(len(webhook_config) > 0)
                # Find the WebUI callback webhook (uses localhost by default)
                webui_webhook = next(
                    (w for w in webhook_config if w.get("callback_url", "").startswith("https://localhost")), None
                )
                self.assertIsNotNone(webui_webhook, "WebUI callback should be in complete_config")
                self.assertTrue(webui_webhook.get("ssl_no_verify"))
                self.assertTrue(webui_webhook["callback_url"].startswith("https://"))


class TestValidationPreviewField(unittest.TestCase):
    """Ensure the validation_preview field is registered correctly."""

    def test_validation_preview_field_metadata(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import FieldType

        registry = FieldRegistry()
        field = registry.get_field("validation_preview")
        self.assertIsNotNone(field, "validation_preview field should be registered")
        self.assertEqual(field.arg_name, "--validation_preview")
        self.assertEqual(field.field_type, FieldType.CHECKBOX)
        self.assertFalse(field.default_value, "validation_preview should default to False")
        interval_field = registry.get_field("validation_preview_steps")
        self.assertIsNotNone(interval_field, "validation_preview_steps field should be registered")
        self.assertEqual(interval_field.arg_name, "--validation_preview_steps")
        self.assertEqual(interval_field.field_type, FieldType.NUMBER)
        self.assertEqual(interval_field.default_value, 1)


class TestValidationStartFields(unittest.TestCase):
    """Ensure validation start gate fields are registered correctly."""

    def test_validate_after_field_metadata(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import FieldType, ValidationRuleType

        registry = FieldRegistry()
        for field_name, arg_name in (
            ("validate_after_step", "--validate_after_step"),
            ("validate_after_epoch", "--validate_after_epoch"),
        ):
            with self.subTest(field_name=field_name):
                field = registry.get_field(field_name)
                self.assertIsNotNone(field)
                self.assertEqual(field.arg_name, arg_name)
                self.assertEqual(field.field_type, FieldType.NUMBER)
                self.assertIsNone(field.default_value)
                min_rules = [rule for rule in field.validation_rules if rule.rule_type == ValidationRuleType.MIN]
                self.assertEqual(len(min_rules), 1)
                self.assertEqual(min_rules[0].value, 0)


class TestCrepaVisionProviderField(unittest.TestCase):
    """Ensure CREPA exposes one canonical, validated vision-provider field."""

    CRADIO_URI = "radio:c-radio_v4-h:adaptor=siglip2-g"

    def setUp(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry

        self.registry = FieldRegistry()

    def test_crepa_remains_opt_in_and_documents_exact_cradio_uri(self):
        enabled = self.registry.get_field("crepa_enabled")
        encoder = self.registry.get_field("crepa_encoder")

        self.assertFalse(enabled.default_value)
        self.assertIn(self.CRADIO_URI, encoder.help_text)
        self.assertIn(self.CRADIO_URI, encoder.tooltip)

    def test_crepa_model_is_a_cli_alias_not_duplicate_canonical_state(self):
        encoder = self.registry.get_field("crepa_encoder")

        self.assertIn("--crepa_model", encoder.aliases)
        self.assertIsNone(self.registry.get_field("crepa_model"))

    def test_provider_field_accepts_supported_values_and_rejects_malformed_uri(self):
        for value in ("dinov2_vitg14", "qwen3-vl-4b", self.CRADIO_URI):
            with self.subTest(value=value):
                self.assertEqual(self.registry.validate_field_value("crepa_encoder", value), [])

        for value in (
            "qwen3",
            "radio:c-radio_v4-h:adaptor=unknown",
            "radio:c-radio_v4-h:adaptor=siglip2-g:adaptor=backbone",
        ):
            with self.subTest(value=value):
                errors = self.registry.validate_field_value("crepa_encoder", value)
                self.assertEqual(errors, ["Use a supported DINOv2/Qwen-VL identifier or RADIO provider URI."])


class TestSapiens2IdentityFields(unittest.TestCase):
    """Ensure identity anchoring is globally opt-in and pinned to Sapiens2 1B."""

    def setUp(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry

        self.registry = FieldRegistry()

    def test_exact_asset_and_behavior_defaults(self):
        from simpletuner.helpers.training.sapiens2 import SAPIENS2_PRETRAIN_1B_REVISION

        expected = {
            "sapiens2_identity_anchor_enabled": False,
            "sapiens2_identity_repo": "facebook/sapiens2-pretrain-1b",
            "sapiens2_identity_revision": SAPIENS2_PRETRAIN_1B_REVISION,
            "sapiens2_identity_weight": 0.05,
            "sapiens2_identity_every_n_steps": 10,
            "sapiens2_identity_ramp_start_step": 0,
            "sapiens2_identity_ramp_steps": 0,
            "sapiens2_identity_similarity_mode": "nearest",
            "sapiens2_identity_decode_mode": "tae",
            "sapiens2_identity_keep_loaded": False,
            "sapiens2_identity_max_reference_images": 64,
            "sapiens2_identity_teacher_input_scale": 1.0,
        }
        for name, default in expected.items():
            with self.subTest(name=name):
                field = self.registry.get_field(name)
                self.assertIsNotNone(field)
                self.assertEqual(default, field.default_value)

    def test_asset_and_range_validation(self):
        valid_revision = "a" * 40
        self.assertEqual(
            [],
            self.registry.validate_field_value("sapiens2_identity_repo", "facebook/sapiens2-pretrain-1b"),
        )
        self.assertTrue(
            self.registry.validate_field_value("sapiens2_identity_repo", "facebook/sapiens2-pretrain-0.3b")
        )
        self.assertEqual([], self.registry.validate_field_value("sapiens2_identity_revision", valid_revision))
        self.assertTrue(self.registry.validate_field_value("sapiens2_identity_revision", "main"))
        self.assertEqual(
            [],
            self.registry.validate_field_value("sapiens2_identity_teacher_input_scale", 0.1875),
        )
        for name, invalid in (
            ("sapiens2_identity_weight", -0.1),
            ("sapiens2_identity_every_n_steps", 0),
            ("sapiens2_identity_ramp_start_step", -1),
            ("sapiens2_identity_ramp_steps", -1),
            ("sapiens2_identity_max_reference_images", 0),
            ("sapiens2_identity_teacher_input_scale", 0.124),
            ("sapiens2_identity_teacher_input_scale", 1.01),
        ):
            with self.subTest(name=name):
                self.assertTrue(self.registry.validate_field_value(name, invalid))

    def test_reference_and_cache_controls_are_canonical_cli_fields(self):
        for name in (
            "sapiens2_identity_reference_dir",
            "sapiens2_identity_cache_dir",
            "sapiens2_identity_reference_map",
            "sapiens2_identity_cache_map",
            "sapiens2_identity_start_step",
            "sapiens2_identity_end_step",
        ):
            with self.subTest(name=name):
                field = self.registry.get_field(name)
                self.assertIsNotNone(field)
                self.assertEqual(f"--{name}", field.arg_name)

    def test_cli_parser_preserves_identity_paths_maps_and_cadence(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        args = get_argument_parser().parse_args(
            [
                "--model_family",
                "krea2",
                "--output_dir",
                "/tmp/simpletuner-test",
                "--model_type",
                "lora",
                "--optimizer",
                "adamw_bf16",
                "--data_backend_config",
                "/tmp/backend.json",
                "--sapiens2_identity_anchor_enabled",
                "true",
                "--sapiens2_identity_reference_dir",
                "/private/references",
                "--sapiens2_identity_reference_map",
                '{"subject-a": "/private/a"}',
                "--sapiens2_identity_every_n_steps",
                "10",
            ]
        )

        self.assertTrue(args.sapiens2_identity_anchor_enabled)
        self.assertEqual("/private/references", args.sapiens2_identity_reference_dir)
        self.assertEqual('{"subject-a": "/private/a"}', args.sapiens2_identity_reference_map)
        self.assertEqual(10, args.sapiens2_identity_every_n_steps)

    def test_all_options_translations_document_every_identity_field(self):
        documentation = Path(__file__).resolve().parents[1] / "documentation"
        files = (
            "OPTIONS.md",
            "OPTIONS.es.md",
            "OPTIONS.hi.md",
            "OPTIONS.ja.md",
            "OPTIONS.pt-BR.md",
            "OPTIONS.zh.md",
        )
        fields = (
            "sapiens2_identity_anchor_enabled",
            "sapiens2_identity_repo",
            "sapiens2_identity_revision",
            "sapiens2_identity_reference_dir",
            "sapiens2_identity_cache_dir",
            "sapiens2_identity_reference_map",
            "sapiens2_identity_cache_map",
            "sapiens2_identity_weight",
            "sapiens2_identity_start_step",
            "sapiens2_identity_end_step",
            "sapiens2_identity_every_n_steps",
            "sapiens2_identity_ramp_start_step",
            "sapiens2_identity_ramp_steps",
            "sapiens2_identity_similarity_mode",
            "sapiens2_identity_decode_mode",
            "sapiens2_identity_keep_loaded",
            "sapiens2_identity_max_reference_images",
        )
        for filename in files:
            rendered = (documentation / filename).read_text(encoding="utf-8")
            with self.subTest(filename=filename):
                for field in fields:
                    self.assertIn(f"### `--{field}`", rendered)
                self.assertTrue("5.82" in rendered or "5,82" in rendered)
                self.assertIn("sapiens2_identity/", rendered)


class TestSapiens2DenseFields(unittest.TestCase):
    """Ensure dense anchoring is opt-in, complete, and pinned to official 1B assets."""

    def setUp(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry

        self.registry = FieldRegistry()

    def test_exact_dense_defaults_and_all_five_tasks(self):
        expected = {
            "sapiens2_model_size": "1b",
            "sapiens2_dense_anchor_enabled": False,
            "sapiens2_dense_anchor_tasks": ["pose", "seg", "normal", "pointmap", "matting"],
            "sapiens2_dense_anchor_weight": 0.02,
            "sapiens2_dense_pose_weight": 0.5,
            "sapiens2_dense_seg_weight": 1.0,
            "sapiens2_dense_normal_weight": 1.0,
            "sapiens2_dense_pointmap_weight": 0.25,
            "sapiens2_dense_matting_weight": 0.25,
            "sapiens2_dense_start_step": 0,
            "sapiens2_dense_end_step": 0,
            "sapiens2_dense_every_n_steps": 8,
            "sapiens2_dense_strict_targets": True,
            "sapiens2_dense_predict_x0": True,
            "sapiens2_dense_decode_mode": "tae",
            "sapiens2_dense_keep_loaded": False,
            "sapiens2_dense_teacher_input_scale": 1.0,
        }
        for name, default in expected.items():
            with self.subTest(name=name):
                field = self.registry.get_field(name)
                self.assertIsNotNone(field)
                self.assertEqual(default, field.default_value)

    def test_dense_teacher_input_scale_is_bounded(self):
        self.assertEqual([], self.registry.validate_field_value("sapiens2_dense_teacher_input_scale", 0.5))
        self.assertTrue(self.registry.validate_field_value("sapiens2_dense_teacher_input_scale", 0.24))
        self.assertTrue(self.registry.validate_field_value("sapiens2_dense_teacher_input_scale", 1.01))

    def test_dense_task_field_uses_checkbox_group_component(self):
        field = self.registry.get_field("sapiens2_dense_anchor_tasks")

        self.assertEqual("checkbox_group", field.custom_component)

    def test_task_assets_are_exact_pinned_1b_fields(self):
        from simpletuner.helpers.training.sapiens2 import SAPIENS2_DENSE_1B_ASSETS

        for task, asset in SAPIENS2_DENSE_1B_ASSETS.items():
            with self.subTest(task=task):
                repo = self.registry.get_field(f"sapiens2_dense_{task}_repo")
                revision = self.registry.get_field(f"sapiens2_dense_{task}_revision")
                self.assertEqual(asset.repo_id, repo.default_value)
                self.assertEqual(asset.revision, revision.default_value)
                self.assertTrue(self.registry.validate_field_value(repo.name, "facebook/sapiens2-pose-0.3b"))
                self.assertTrue(self.registry.validate_field_value(revision.name, "main"))

    def test_dense_cli_preserves_tasks_cache_and_cadence(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        args = get_argument_parser().parse_args(
            [
                "--model_family", "krea2",
                "--output_dir", "/tmp/simpletuner-test",
                "--model_type", "lora",
                "--optimizer", "adamw_bf16",
                "--data_backend_config", "/tmp/backend.json",
                "--sapiens2_dense_anchor_enabled", "true",
                "--sapiens2_dense_anchor_tasks", "pose,seg,normal,pointmap,matting",
                "--sapiens2_dense_target_cache_dir", "/private/dense-cache",
                "--sapiens2_dense_every_n_steps", "8",
            ]
        )

        self.assertTrue(args.sapiens2_dense_anchor_enabled)
        self.assertEqual("pose,seg,normal,pointmap,matting", args.sapiens2_dense_anchor_tasks)
        self.assertEqual("/private/dense-cache", args.sapiens2_dense_target_cache_dir)
        self.assertEqual(8, args.sapiens2_dense_every_n_steps)

    def test_dense_task_checkbox_values_serialize_as_one_comma_separated_cli_argument(self):
        from simpletuner.helpers.configuration.cli_utils import mapping_to_cli_args

        cli_args = mapping_to_cli_args(
            {"sapiens2_dense_anchor_tasks": ["seg", "normal", "pointmap"]}
        )

        self.assertEqual(
            ["--sapiens2_dense_anchor_tasks=seg,normal,pointmap"],
            cli_args,
        )

    def test_all_options_translations_and_guides_cover_every_dense_field(self):
        documentation = Path(__file__).resolve().parents[1] / "documentation"
        suffixes = ("", ".es", ".hi", ".ja", ".pt-BR", ".zh")
        fields = (
            "sapiens2_model_size",
            "sapiens2_dense_anchor_enabled",
            "sapiens2_dense_anchor_tasks",
            "sapiens2_dense_anchor_weight",
            "sapiens2_dense_pose_weight",
            "sapiens2_dense_seg_weight",
            "sapiens2_dense_normal_weight",
            "sapiens2_dense_pointmap_weight",
            "sapiens2_dense_matting_weight",
            "sapiens2_dense_start_step",
            "sapiens2_dense_end_step",
            "sapiens2_dense_every_n_steps",
            "sapiens2_dense_target_cache_dir",
            "sapiens2_dense_strict_targets",
            "sapiens2_dense_predict_x0",
            "sapiens2_dense_decode_mode",
            "sapiens2_dense_keep_loaded",
            "sapiens2_dense_pose_repo",
            "sapiens2_dense_pose_revision",
            "sapiens2_dense_seg_repo",
            "sapiens2_dense_seg_revision",
            "sapiens2_dense_normal_repo",
            "sapiens2_dense_normal_revision",
            "sapiens2_dense_pointmap_repo",
            "sapiens2_dense_pointmap_revision",
            "sapiens2_dense_matting_repo",
            "sapiens2_dense_matting_revision",
        )
        for suffix in suffixes:
            with self.subTest(suffix=suffix):
                options = (documentation / f"OPTIONS{suffix}.md").read_text(encoding="utf-8")
                guide = (documentation / "experimental" / f"SAPIENS2_ANCHORS{suffix}.md").read_text(encoding="utf-8")
                for field in fields:
                    self.assertIn(f"### `--{field}`", options)
                self.assertIn("Sapiens2", guide)
                self.assertIn("1B", guide)


if __name__ == "__main__":
    unittest.main()
