# test_config.py - Common test configuration

import logging
import os
import sys
import warnings
from contextlib import redirect_stderr
from io import StringIO

# Set a reasonable log level that reduces noise but doesn't break tests
# Tests that use assertLogs() need logging to work
os.environ.setdefault("SIMPLETUNER_LOG_LEVEL", "ERROR")

# Suppress the annoying PyTorch distributed elastic multiprocessing NOTE
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

# Suppress specific warnings that commonly appear in tests
warnings.filterwarnings("ignore", category=UserWarning, module="torch.amp.autocast_mode")
warnings.filterwarnings("ignore", message="NOTE: Redirects are currently not supported")
warnings.filterwarnings("ignore", message="Warning: Detected no triton")

# Suppress torch autocast warnings for unsupported dtypes
warnings.filterwarnings("ignore", category=UserWarning, message=".*CPU autocast.*target dtype.*not supported.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*MPS autocast.*target dtype.*not supported.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*autocast.*dtype.*torch.bfloat16.*torch.float16.*")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=".*In MPS autocast.*target dtype.*not supported.*Disabling autocast.*"
)

# Suppress opencv duplicate class warnings (these are harmless but noisy)
warnings.filterwarnings("ignore", message=".*Class.*is implemented in both.*")

# For system-level warnings (like OpenCV objc warnings), we can redirect stderr
# but this is more aggressive and might hide actual errors, so use cautiously
_original_stderr = sys.stderr


def suppress_noisy_warnings():
    """Suppress common noisy warnings that don't affect test results."""
    # This is a lighter approach than completely disabling logging
    pass


def suppress_system_warnings():
    """Suppress system-level warnings by redirecting stderr."""
    sys.stderr = StringIO()


def restore_system_warnings():
    """Restore normal stderr output."""
    sys.stderr = _original_stderr


# Context managers for selective logging control
class QuietLogs:
    """Context manager to temporarily suppress logging for specific tests."""

    def __init__(self, level=logging.CRITICAL):
        self.level = level
        self.old_level = None

    def __enter__(self):
        self.old_level = logging.root.level
        logging.root.setLevel(self.level)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        logging.root.setLevel(self.old_level)


def setup_test_environment():
    """Set up test environment with minimal logging and warnings."""
    pass  # Configuration is done at module import time


class CrepaProviderCliTests(__import__("unittest").TestCase):
    CRADIO_URI = "radio:c-radio_v4-h:adaptor=siglip2-g"

    @staticmethod
    def _required_args():
        return [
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
        ]

    def test_generated_parser_accepts_cradio_uri(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        args = get_argument_parser().parse_args(self._required_args() + ["--crepa_encoder", self.CRADIO_URI])

        self.assertEqual(args.crepa_encoder, self.CRADIO_URI)

    def test_legacy_crepa_model_alias_targets_canonical_destination(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        args = get_argument_parser().parse_args(self._required_args() + ["--crepa_model", self.CRADIO_URI])

        self.assertEqual(args.crepa_encoder, self.CRADIO_URI)
        self.assertFalse(hasattr(args, "crepa_model"))


class WandbArtifactCliTests(__import__("unittest").TestCase):
    @staticmethod
    def _required_args():
        return CrepaProviderCliTests._required_args()

    def test_wandb_artifact_defaults_are_safe_and_disabled(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        args = get_argument_parser().parse_args(self._required_args())

        self.assertEqual(args.wandb_failure_policy, "warn")
        self.assertFalse(args.wandb_artifact_upload_config)
        self.assertFalse(args.wandb_artifact_upload_logs)
        self.assertFalse(args.wandb_artifact_upload_checkpoints)
        self.assertFalse(args.wandb_artifact_delete_local_after_upload)
        self.assertEqual(args.wandb_artifact_queue_size, 2)
        self.assertEqual(args.wandb_artifact_retries, 2)
        self.assertEqual(args.wandb_artifact_retry_delay_seconds, 1.0)
        self.assertEqual(args.wandb_artifact_max_log_bytes, 2 * 1024 * 1024)
        self.assertEqual(args.wandb_artifact_minimum_local_checkpoints, 1)

    def test_wandb_artifact_options_are_available_from_generated_cli(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        args = get_argument_parser().parse_args(
            self._required_args()
            + [
                "--wandb_failure_policy",
                "raise",
                "--wandb_artifact_upload_config",
                "true",
                "--wandb_artifact_upload_logs",
                "true",
                "--wandb_artifact_upload_checkpoints",
                "true",
                "--wandb_artifact_queue_size",
                "4",
                "--wandb_artifact_retries",
                "5",
                "--wandb_artifact_retry_delay_seconds",
                "0.25",
                "--wandb_artifact_delete_local_after_upload",
                "true",
                "--wandb_artifact_minimum_local_checkpoints",
                "2",
            ]
        )

        self.assertEqual(args.wandb_failure_policy, "raise")
        self.assertTrue(args.wandb_artifact_upload_config)
        self.assertTrue(args.wandb_artifact_upload_logs)
        self.assertTrue(args.wandb_artifact_upload_checkpoints)
        self.assertEqual(args.wandb_artifact_queue_size, 4)
        self.assertEqual(args.wandb_artifact_retries, 5)
        self.assertEqual(args.wandb_artifact_retry_delay_seconds, 0.25)
        self.assertTrue(args.wandb_artifact_delete_local_after_upload)
        self.assertEqual(args.wandb_artifact_minimum_local_checkpoints, 2)


class SFADCliTests(__import__("unittest").TestCase):
    def test_generated_parser_exposes_typed_sfad_options_with_safe_defaults(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser

        required = CrepaProviderCliTests._required_args()
        defaults = get_argument_parser().parse_args(required)
        configured = get_argument_parser().parse_args(
            required
            + [
                "--sfad_caption_dropout_enabled",
                "true",
                "--sfad_protected_phrases",
                "red fox style",
                "--sfad_statistics_scope",
                "caption",
                "--sfad_variant_count",
                "7",
                "--sfad_p_max",
                "0.6",
            ]
        )

        self.assertFalse(defaults.sfad_caption_dropout_enabled)
        self.assertEqual(defaults.sfad_statistics_scope, "dataset")
        self.assertTrue(configured.sfad_caption_dropout_enabled)
        self.assertEqual(configured.sfad_protected_phrases, "red fox style")
        self.assertEqual(configured.sfad_statistics_scope, "caption")
        self.assertEqual(configured.sfad_variant_count, 7)
        self.assertEqual(configured.sfad_p_max, 0.6)
