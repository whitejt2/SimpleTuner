import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from simpletuner.helpers.training.artifact_redaction import (
    REDACTED_ENV,
    REDACTED_PATH,
    REDACTED_SECRET,
    redact_artifact_payload,
    redact_object_repr,
    redact_text,
    stage_redacted_artifacts,
)


class SecretObject:
    def __repr__(self):
        return "SecretObject(token='hf_super_secret_token', output='/home/alice/private/run')"


class ArtifactRedactionTests(unittest.TestCase):
    def test_recursive_payload_redacts_secret_keys_and_retains_hyperparameters(self):
        payload = {
            "learning_rate": 1e-4,
            "optimizer": {"name": "adamw", "api_key": "service-key-value"},
            "datasets": [
                {"name": "org/public-dataset", "auth_token": "hf_private_dataset_token"},
                {"name": "another/public-dataset", "caption_dropout": 0.1},
            ],
            "headers": {"Authorization": "Bearer abcdefghijklmnopqrstuvwxyz"},
        }

        redacted = redact_artifact_payload(payload)

        self.assertEqual(redacted["learning_rate"], 1e-4)
        self.assertEqual(redacted["optimizer"]["name"], "adamw")
        self.assertEqual(redacted["optimizer"]["api_key"], REDACTED_SECRET)
        self.assertEqual(redacted["datasets"][0]["name"], "org/public-dataset")
        self.assertEqual(redacted["datasets"][0]["auth_token"], REDACTED_SECRET)
        self.assertEqual(redacted["datasets"][1]["caption_dropout"], 0.1)
        self.assertEqual(redacted["headers"]["Authorization"], REDACTED_SECRET)

    def test_environment_is_deny_by_default_with_small_safe_allowlist(self):
        payload = {
            "environment": {
                "CUDA_VISIBLE_DEVICES": "0",
                "WANDB_MODE": "offline",
                "CUSTOM_SERVICE_VALUE": "not-obviously-secret",
                "HF_TOKEN": "hf_private",
            }
        }

        redacted = redact_artifact_payload(payload)

        self.assertEqual(redacted["environment"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(redacted["environment"]["WANDB_MODE"], "offline")
        self.assertEqual(redacted["environment"]["CUSTOM_SERVICE_VALUE"], REDACTED_ENV)
        self.assertEqual(redacted["environment"]["HF_TOKEN"], REDACTED_SECRET)

    def test_local_paths_and_home_usernames_are_removed_but_repo_ids_survive(self):
        payload = {
            "dataset_name": "org/images",
            "output_dir": "/home/alice/training/private-output",
            "logging_dir": "logs/private-run",
            "relative_cache_dir": "cache",
            "cache_dir": r"C:\Users\alice\.cache\models",
            "manifest_path": r"E:\SimpleTuner\cache\manifest.json",
            "pretrained_model_name_or_path": "org/public-model",
            "message": "loaded /home/bob/datasets/cats/image.png into C:\\Users\\bob\\cache",
        }

        redacted = redact_artifact_payload(payload)

        self.assertEqual(redacted["dataset_name"], "org/images")
        self.assertEqual(redacted["output_dir"], REDACTED_PATH)
        self.assertEqual(redacted["logging_dir"], REDACTED_PATH)
        self.assertEqual(redacted["relative_cache_dir"], REDACTED_PATH)
        self.assertEqual(redacted["cache_dir"], REDACTED_PATH)
        self.assertEqual(redacted["manifest_path"], REDACTED_PATH)
        self.assertEqual(redacted["pretrained_model_name_or_path"], "org/public-model")
        self.assertNotIn("alice", json.dumps(redacted))
        self.assertNotIn("bob", json.dumps(redacted))
        self.assertIn(REDACTED_PATH, redacted["message"])

    def test_url_credentials_and_authorization_lines_are_removed(self):
        text = (
            "upload https://alice:correct-horse@example.com/api\n"
            "Authorization: Bearer secret-bearer-value\n"
            "password = cleartext-password"
        )

        redacted = redact_text(text)

        self.assertNotIn("alice", redacted)
        self.assertNotIn("correct-horse", redacted)
        self.assertNotIn("secret-bearer-value", redacted)
        self.assertNotIn("cleartext-password", redacted)
        self.assertIn("https://[REDACTED]@example.com/api", redacted)

    def test_json_config_text_is_structurally_redacted(self):
        redacted = redact_text(
            json.dumps(
                {
                    "learning_rate": 0.001,
                    "token": "hf_private",
                    "output_dir": "/home/alice/output",
                }
            )
        )
        parsed = json.loads(redacted)

        self.assertEqual(parsed["learning_rate"], 0.001)
        self.assertEqual(parsed["token"], REDACTED_SECRET)
        self.assertEqual(parsed["output_dir"], REDACTED_PATH)

    def test_object_repr_is_redacted_without_introspection_side_effects(self):
        redacted = redact_object_repr(SecretObject())

        self.assertIn("SecretObject", redacted)
        self.assertNotIn("hf_super_secret_token", redacted)
        self.assertNotIn("alice", redacted)

    def test_unknown_high_entropy_secret_is_denied_but_revision_hash_is_retained(self):
        opaque = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789Opaque"
        revision = "0123456789abcdef0123456789abcdef01234567"

        redacted = redact_artifact_payload({"custom_value": opaque, "revision": revision})

        self.assertEqual(redacted["custom_value"], REDACTED_SECRET)
        self.assertEqual(redacted["revision"], revision)

    def test_cyclic_payload_is_bounded_without_exposing_nested_values(self):
        payload = {"learning_rate": 1e-4}
        payload["self"] = payload

        redacted = redact_artifact_payload(payload)

        self.assertEqual(redacted["learning_rate"], 1e-4)
        self.assertEqual(redacted["self"], "[REDACTED_RECURSION]")

    def test_staging_writes_only_redacted_bounded_files_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "trainer-private.log"
            log_path.write_text(
                "HF_TOKEN=hf_should_not_escape\noutput=/home/alice/private\n" + ("x" * 200),
                encoding="utf-8",
            )
            with stage_redacted_artifacts(
                {"learning_rate": 1e-4, "token": "hf_config_secret"},
                {"trainer": log_path},
                max_log_bytes=80,
            ) as staged:
                staging_directory = staged.directory
                self.assertTrue(staging_directory.exists())
                self.assertEqual({path.name for path in staged.files}, {"config.json", "trainer.log"})
                combined = "\n".join(path.read_text(encoding="utf-8") for path in staged.files)
                self.assertNotIn("hf_should_not_escape", combined)
                self.assertNotIn("hf_config_secret", combined)
                self.assertNotIn("alice", combined)
                self.assertIn("truncated", combined)
                self.assertLess(len((staging_directory / "trainer.log").read_bytes()), 300)

            self.assertFalse(staging_directory.exists())

    def test_log_only_staging_does_not_implicitly_upload_configuration(self):
        with stage_redacted_artifacts(
            {"token": "hf_config_must_not_be_included"},
            {"trainer": "safe log line"},
            include_config=False,
        ) as staged:
            self.assertEqual([path.name for path in staged.files], ["trainer.log"])
            self.assertEqual(staged.files[0].read_text(encoding="utf-8"), "safe log line")


if __name__ == "__main__":
    unittest.main()
