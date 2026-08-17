import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PRESET_PATH = REPOSITORY_ROOT / "config/examples/krea2/krea2-peft-cradio-sapiens-v1.json"
CRADIO_URI = "radio:c-radio_v4-h:adaptor=siglip2-g"
SAPIENS2_REPO = "facebook/sapiens2-pretrain-1b"
DENSE_TASKS = ["pose", "seg", "normal", "pointmap", "matting"]


class KreaExperimentalPresetTests(unittest.TestCase):
    def test_versioned_public_preset_enables_krea_cradio_and_sapiens2_identity(self):
        from scripts.merge_krea_experimental_preset import load_preset
        from simpletuner.helpers.models.krea2.model import Krea2

        preset = load_preset(PRESET_PATH)

        self.assertEqual(preset["model_family"], "krea2")
        self.assertTrue(preset["crepa_enabled"])
        self.assertEqual(preset["crepa_feature_source"], "encoder")
        self.assertEqual(preset["crepa_encoder"], CRADIO_URI)
        self.assertFalse(preset["urepa_enabled"])
        self.assertTrue(preset["sapiens2_identity_anchor_enabled"])
        self.assertEqual(SAPIENS2_REPO, preset["sapiens2_identity_repo"])
        self.assertEqual(10, preset["sapiens2_identity_every_n_steps"])
        self.assertEqual(0.05, preset["sapiens2_identity_weight"])
        self.assertEqual("nearest", preset["sapiens2_identity_similarity_mode"])
        self.assertEqual("tae", preset["sapiens2_identity_decode_mode"])
        self.assertFalse(preset["sapiens2_identity_keep_loaded"])
        self.assertEqual("1b", preset["sapiens2_model_size"])
        self.assertTrue(preset["sapiens2_dense_anchor_enabled"])
        self.assertEqual(DENSE_TASKS, preset["sapiens2_dense_anchor_tasks"])
        self.assertEqual(8, preset["sapiens2_dense_every_n_steps"])
        self.assertTrue(preset["sapiens2_dense_strict_targets"])
        self.assertTrue(preset["sapiens2_dense_predict_x0"])
        self.assertEqual("tae", preset["sapiens2_dense_decode_mode"])
        self.assertFalse(preset["sapiens2_dense_keep_loaded"])
        self.assertEqual(Krea2._validate_krea2_specific(preset), [])

    def test_public_preset_contains_no_private_or_operational_values(self):
        from scripts.merge_krea_experimental_preset import EXPERIMENTAL_KEYS, load_preset

        preset = load_preset(PRESET_PATH)

        self.assertEqual(set(preset), {"model_family", *EXPERIMENTAL_KEYS})
        self.assertFalse(
            {
                "data_backend_config",
                "output_dir",
                "base_model_precision",
                "optimizer",
                "hub_model_id",
                "hub_token",
                "validation_prompt",
                "sapiens2_identity_reference_dir",
                "sapiens2_identity_cache_dir",
                "sapiens2_identity_reference_map",
                "sapiens2_identity_cache_map",
                "sapiens2_dense_target_cache_dir",
            }.intersection(preset)
        )

    def test_krea_validator_rejects_non_1b_or_non_x0_dense_substitutions(self):
        from simpletuner.helpers.models.krea2.model import Krea2

        base = {
            "model_family": "krea2",
            "sapiens2_dense_anchor_enabled": True,
            "sapiens2_dense_anchor_tasks": ["pose"],
        }
        mutations = (
            ("sapiens2_model_size", "0.3b"),
            ("sapiens2_dense_pose_repo", "facebook/sapiens2-pose-0.3b"),
            ("sapiens2_dense_pose_revision", "main"),
            ("sapiens2_dense_strict_targets", False),
            ("sapiens2_dense_predict_x0", False),
        )
        for field, value in mutations:
            with self.subTest(field=field):
                results = Krea2._validate_krea2_specific({**base, field: value})
                self.assertIn(field, {result.field for result in results if not result.passed})

    def test_allowlisted_merge_preserves_private_and_training_settings(self):
        from scripts.merge_krea_experimental_preset import EXPERIMENTAL_KEYS, load_preset, merge_preset

        active = self._active_config()
        preset = load_preset(PRESET_PATH)
        merged, changes = merge_preset(active, preset)

        for key in (
            "data_backend_config",
            "output_dir",
            "base_model_precision",
            "optimizer",
            "hub_token",
            "validation_prompt",
            "validation_steps",
            "sapiens2_identity_reference_dir",
            "sapiens2_identity_cache_dir",
            "sapiens2_identity_reference_map",
            "sapiens2_identity_cache_map",
            "sapiens2_dense_target_cache_dir",
        ):
            with self.subTest(key=key):
                self.assertEqual(merged[key], active[key])
        expected_changes = {key for key in EXPERIMENTAL_KEYS if active.get(key) != preset[key]}
        self.assertEqual(set(changes), expected_changes)
        self.assertEqual(merged["crepa_encoder"], CRADIO_URI)
        self.assertFalse(merged["urepa_enabled"])
        self.assertTrue(merged["sapiens2_identity_anchor_enabled"])
        self.assertEqual(SAPIENS2_REPO, merged["sapiens2_identity_repo"])

    def test_merge_removes_legacy_alias_that_would_override_canonical_provider(self):
        from scripts.merge_krea_experimental_preset import load_preset, merge_preset

        active = self._active_config()
        active["crepa_model"] = "qwen3-vl-4b"

        merged, changes = merge_preset(active, load_preset(PRESET_PATH))

        self.assertNotIn("crepa_model", merged)
        self.assertEqual(changes["crepa_model"], "removed")
        self.assertEqual(merged["crepa_encoder"], CRADIO_URI)

    def test_apply_creates_timestamped_backup_then_atomically_replaces_active_config(self):
        from scripts.merge_krea_experimental_preset import apply_preset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            active_path = root / "active.json"
            original = json.dumps(self._active_config(), indent=2) + "\n"
            active_path.write_text(original, encoding="utf-8")
            fixed_time = datetime(2026, 8, 16, 20, 48, 0, 123456, tzinfo=timezone.utc)

            with patch("scripts.merge_krea_experimental_preset.os.replace", wraps=os.replace) as replace:
                result = apply_preset(active_path, PRESET_PATH, timestamp=fixed_time)

            self.assertEqual(result.backup_path.name, "active.json.backup-20260816T204800123456Z")
            self.assertEqual(result.backup_path.read_text(encoding="utf-8"), original)
            replace.assert_called_once()
            temporary_path, replacement_target = replace.call_args.args
            self.assertEqual(Path(temporary_path).parent, active_path.parent)
            self.assertEqual(Path(replacement_target), active_path)
            merged = json.loads(active_path.read_text(encoding="utf-8"))
            self.assertEqual(merged["crepa_encoder"], CRADIO_URI)
            self.assertEqual(merged["output_dir"], self._active_config()["output_dir"])

    def test_cli_output_redacts_values_and_never_prints_unrelated_private_config(self):
        from scripts.merge_krea_experimental_preset import main

        with tempfile.TemporaryDirectory() as directory:
            active_path = Path(directory) / "active.json"
            active_path.write_text(json.dumps(self._active_config()), encoding="utf-8")
            output = io.StringIO()

            with contextlib.redirect_stdout(output):
                exit_code = main([str(active_path), "--preset", str(PRESET_PATH)])

            rendered = output.getvalue()
            self.assertEqual(exit_code, 0)
            self.assertIn("crepa_encoder: <changed>", rendered)
            self.assertNotIn(self._active_config()["output_dir"], rendered)
            self.assertNotIn(self._active_config()["hub_token"], rendered)

    def test_preset_rejects_non_krea_family_or_non_experimental_keys(self):
        from scripts.merge_krea_experimental_preset import load_preset

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for payload in (
                {"model_family": "flux", "crepa_enabled": True},
                {"model_family": "krea2", "crepa_enabled": True, "output_dir": "/srv/not-allowed"},
            ):
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_preset(path)

    def test_preset_rejects_modified_versioned_values(self):
        from scripts.merge_krea_experimental_preset import load_preset

        payload = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
        payload["crepa_lambda"] = "/srv/private/not-a-number"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "modified.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "versioned values"):
                load_preset(path)

    def test_merge_rejects_non_krea_active_config_without_writing_backup(self):
        from scripts.merge_krea_experimental_preset import apply_preset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            active_path = root / "active.json"
            active_path.write_text(json.dumps({"model_family": "flux"}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Krea 2"):
                apply_preset(active_path, PRESET_PATH)

            self.assertEqual(list(root.glob("*.backup-*")), [])
            self.assertEqual(json.loads(active_path.read_text(encoding="utf-8")), {"model_family": "flux"})

    @staticmethod
    def _active_config():
        return {
            "model_family": "krea2",
            "data_backend_config": "/srv/private/dataset.json",
            "output_dir": "/srv/private/output",
            "base_model_precision": "nf4-bnb",
            "optimizer": "adamw_bf16",
            "hub_token": "SECRET_VALUE",
            "validation_prompt": "retain this prompt",
            "validation_steps": 25,
            "sapiens2_identity_reference_dir": "/srv/private/references",
            "sapiens2_identity_cache_dir": "/srv/private/identity-cache",
            "sapiens2_identity_reference_map": {"subject-a": "/srv/private/a"},
            "sapiens2_identity_cache_map": {"subject-a": "/srv/private/cache-a"},
            "sapiens2_dense_target_cache_dir": "/srv/private/dense-cache",
            "crepa_enabled": False,
            "crepa_encoder": "dinov2_vitg14",
            "urepa_enabled": False,
        }


if __name__ == "__main__":
    unittest.main()
