import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from simpletuner.helpers.training.sapiens2 import (
    SAPIENS2_PRETRAIN_1B_REPO,
    SAPIENS2_PRETRAIN_1B_REVISION,
    Sapiens2AssetSpec,
    Sapiens2AssetInventory,
    Sapiens2PretrainTeacher,
    Sapiens2PreprocessSpec,
    Sapiens2TeacherManager,
    place_sapiens2_model,
    scaled_sapiens2_size,
    sapiens2_model_load_kwargs,
)


class FakeProcessor:
    size = {"height": 1024, "width": 768}
    do_resize = True
    do_rescale = True
    rescale_factor = 1 / 255
    do_normalize = True
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]
    resample = 2


class NormalizedSize:
    height = 1024
    width = 768


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(3, 4, bias=False)
        self.moves = []
        self.gradient_checkpointing_kwargs = None

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs

    def to(self, *args, **kwargs):
        self.moves.append((args, kwargs))
        return super().to(*args, **kwargs)

    def forward(self, pixel_values):
        pooled = pixel_values.mean(dim=(-2, -1))
        return SimpleNamespace(last_hidden_state=self.projection(pooled).unsqueeze(1))


class LoaderHarness:
    def __init__(self, *, model_error=None, model_delay=0.0):
        self.model_error = model_error
        self.model_delay = model_delay
        self.model_calls = []
        self.processor_calls = []
        self.models = []

    def load_model(self, repo_id, **kwargs):
        self.model_calls.append((repo_id, kwargs))
        if self.model_delay:
            time.sleep(self.model_delay)
        if self.model_error is not None:
            raise self.model_error
        model = FakeModel()
        self.models.append(model)
        return model

    def load_processor(self, repo_id, **kwargs):
        self.processor_calls.append((repo_id, kwargs))
        return FakeProcessor()


class Sapiens2AssetSpecTests(unittest.TestCase):
    def test_fp8_torchao_precision_builds_dynamic_float8_quantization(self):
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
        from transformers import TorchAoConfig

        kwargs = sapiens2_model_load_kwargs("fp8-torchao", "cuda")

        self.assertEqual(torch.bfloat16, kwargs["dtype"])
        self.assertEqual({"": "cuda"}, kwargs["device_map"])
        self.assertIsInstance(kwargs["quantization_config"], TorchAoConfig)
        self.assertIsInstance(
            kwargs["quantization_config"].quant_type,
            Float8DynamicActivationFloat8WeightConfig,
        )

    def test_torchao_teacher_moves_without_casting_float8_weights(self):
        model = FakeModel()
        model.hf_quantizer = SimpleNamespace(
            quantization_config=SimpleNamespace(quant_method="torchao")
        )

        place_sapiens2_model(model, "cpu")

        self.assertEqual(((), {"device": "cpu"}), model.moves[-1])

    def test_canonical_asset_is_exact_pretrain_1b_revision(self):
        spec = Sapiens2AssetSpec()

        self.assertEqual("facebook/sapiens2-pretrain-1b", SAPIENS2_PRETRAIN_1B_REPO)
        self.assertEqual(SAPIENS2_PRETRAIN_1B_REPO, spec.repo_id)
        self.assertEqual(SAPIENS2_PRETRAIN_1B_REVISION, spec.revision)
        self.assertRegex(spec.revision, r"^[0-9a-f]{40}$")

    def test_rejects_silent_size_task_or_unpinned_revision_substitution(self):
        with self.assertRaisesRegex(ValueError, "facebook/sapiens2-pretrain-1b"):
            Sapiens2AssetSpec(repo_id="facebook/sapiens2-pretrain-0.4b")
        with self.assertRaisesRegex(ValueError, "pinned"):
            Sapiens2AssetSpec(revision="main")

    def test_cache_identity_contains_exact_asset_and_preprocessing_contract(self):
        identity = Sapiens2AssetSpec().cache_identity(Sapiens2PreprocessSpec())

        self.assertEqual(SAPIENS2_PRETRAIN_1B_REPO, identity["repo_id"])
        self.assertEqual(SAPIENS2_PRETRAIN_1B_REVISION, identity["revision"])
        self.assertEqual([1024, 768], identity["preprocess"]["size"])
        self.assertEqual([0.485, 0.456, 0.406], identity["preprocess"]["mean"])
        self.assertEqual([0.229, 0.224, 0.225], identity["preprocess"]["std"])

    def test_preprocessing_metadata_must_match_official_processor(self):
        self.assertEqual(Sapiens2PreprocessSpec(), Sapiens2PreprocessSpec.from_processor(FakeProcessor()))
        bad_processor = FakeProcessor()
        bad_processor.size = {"height": 224, "width": 224}
        with self.assertRaisesRegex(ValueError, "preprocessing metadata"):
            Sapiens2PreprocessSpec.from_processor(bad_processor)

    def test_preprocessing_accepts_transformers_normalized_size_object(self):
        processor = FakeProcessor()
        processor.size = NormalizedSize()
        self.assertEqual(Sapiens2PreprocessSpec(), Sapiens2PreprocessSpec.from_processor(processor))


class Sapiens2TeacherManagerTests(unittest.TestCase):
    def _manager(self, harness, cache_dir, **kwargs):
        return Sapiens2TeacherManager(
            cache_dir=cache_dir,
            model_loader=harness.load_model,
            processor_loader=harness.load_processor,
            **kwargs,
        )

    def test_load_uses_exact_cache_revision_bf16_eval_and_frozen_parameters(self):
        harness = LoaderHarness()
        with tempfile.TemporaryDirectory() as cache_dir:
            manager = self._manager(harness, cache_dir)
            teacher = manager.load(device="cpu")

        repo_id, model_kwargs = harness.model_calls[0]
        self.assertEqual(SAPIENS2_PRETRAIN_1B_REPO, repo_id)
        self.assertEqual(SAPIENS2_PRETRAIN_1B_REVISION, model_kwargs["revision"])
        self.assertEqual(cache_dir, model_kwargs["cache_dir"])
        self.assertEqual(torch.bfloat16, model_kwargs["dtype"])
        self.assertFalse(model_kwargs["local_files_only"])
        self.assertEqual((repo_id, {k: model_kwargs[k] for k in ("revision", "cache_dir", "local_files_only")}), harness.processor_calls[0])
        self.assertFalse(teacher.model.training)
        self.assertTrue(all(parameter.dtype == torch.bfloat16 for parameter in teacher.model.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in teacher.model.parameters()))
        self.assertEqual({"use_reentrant": False}, teacher.model.gradient_checkpointing_kwargs)

    def test_quantized_teacher_does_not_enable_gradient_checkpointing(self):
        model = FakeModel()
        model.is_loaded_in_4bit = True
        teacher = Sapiens2PretrainTeacher(model, Sapiens2AssetSpec(), Sapiens2PreprocessSpec())

        self.assertIsNone(teacher.model.gradient_checkpointing_kwargs)

    def test_tensor_preprocessing_is_differentiable_and_matches_metadata(self):
        harness = LoaderHarness()
        with tempfile.TemporaryDirectory() as cache_dir:
            teacher = self._manager(harness, cache_dir).load(device="cpu")
            images = torch.zeros(1, 3, 8, 6, dtype=torch.float32, requires_grad=True)
            processed = teacher.preprocess(images)
            processed.float().sum().backward()

        self.assertEqual((1, 3, 1024, 768), tuple(processed.shape))
        self.assertEqual(torch.bfloat16, processed.dtype)
        self.assertIsNotNone(images.grad)
        expected = -torch.tensor([0.485, 0.456, 0.406]) / torch.tensor([0.229, 0.224, 0.225])
        torch.testing.assert_close(processed[0, :, 0, 0].float(), expected, rtol=0.01, atol=0.01)

    def test_runtime_input_scale_halves_teacher_shape_without_changing_default(self):
        model = FakeModel().to(dtype=torch.bfloat16)
        teacher = Sapiens2PretrainTeacher(model, Sapiens2AssetSpec(), Sapiens2PreprocessSpec())
        images = torch.zeros(1, 3, 8, 6, dtype=torch.float32, requires_grad=True)

        scaled = teacher.preprocess(images, input_scale=0.5)
        default = teacher.preprocess(images)
        scaled.float().sum().backward()

        self.assertEqual((1, 3, 512, 384), tuple(scaled.shape))
        self.assertEqual((1, 3, 1024, 768), tuple(default.shape))
        self.assertIsNotNone(images.grad)

    def test_runtime_input_scale_supports_identity_only_three_sixteenths_resolution(self):
        self.assertEqual((192, 144), scaled_sapiens2_size((1024, 768), 0.1875))

    def test_same_asset_reuses_one_teacher_and_different_revision_fails_loudly(self):
        harness = LoaderHarness()
        with tempfile.TemporaryDirectory() as cache_dir:
            manager = self._manager(harness, cache_dir)
            first = manager.load(device="cpu")
            second = manager.load(device="cpu")
            with self.assertRaisesRegex(RuntimeError, "unload"):
                manager.load(
                    spec=Sapiens2AssetSpec(revision="0" * 40),
                    device="cpu",
                )

        self.assertIs(first, second)
        self.assertEqual(1, len(harness.models))

    def test_offload_and_unload_release_the_only_live_teacher(self):
        harness = LoaderHarness()
        cache_clears = []
        with tempfile.TemporaryDirectory() as cache_dir:
            manager = self._manager(harness, cache_dir, cache_clearer=lambda: cache_clears.append(True))
            teacher = manager.load(device="cpu")
            manager.offload()
            self.assertEqual(torch.device("cpu"), teacher.device)
            manager.unload()

        self.assertIsNone(manager.teacher)
        self.assertEqual([True], cache_clears)

    def test_load_error_names_exact_asset_revision_and_cache_without_fallback(self):
        harness = LoaderHarness(model_error=OSError("offline"))
        with tempfile.TemporaryDirectory() as cache_dir:
            manager = self._manager(harness, cache_dir)
            with self.assertRaisesRegex(RuntimeError, "Could not load.*facebook/sapiens2-pretrain-1b") as caught:
                manager.load(device="cpu")

        message = str(caught.exception)
        self.assertIn(SAPIENS2_PRETRAIN_1B_REVISION, message)
        self.assertIn(cache_dir, message)
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(1, len(harness.model_calls))

    def test_heartbeat_runs_during_slow_load_and_precompute_operation(self):
        events = []
        harness = LoaderHarness(model_delay=0.055)
        with tempfile.TemporaryDirectory() as cache_dir:
            manager = self._manager(
                harness,
                cache_dir,
                heartbeat_callback=events.append,
                heartbeat_interval=0.01,
            )
            manager.load(device="cpu")
            with manager.operation_heartbeat("sapiens2_target_precompute"):
                time.sleep(0.035)

        load_events = [event for event in events if event["operation"] == "sapiens2_teacher_load"]
        precompute_events = [event for event in events if event["operation"] == "sapiens2_target_precompute"]
        self.assertGreaterEqual(len(load_events), 4)
        self.assertGreaterEqual(len(precompute_events), 3)
        self.assertTrue(all(event["elapsed_seconds"] >= 0 for event in events))

    def test_inventory_reports_expected_and_cached_bytes_without_paths(self):
        harness = LoaderHarness()
        events = []
        with tempfile.TemporaryDirectory() as cache_dir:
            snapshot = (
                Path(cache_dir)
                / "models--facebook--sapiens2-pretrain-1b"
                / "snapshots"
                / SAPIENS2_PRETRAIN_1B_REVISION
            )
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_bytes(b"config")
            (snapshot / "preprocessor_config.json").write_bytes(b"processor")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            info = SimpleNamespace(
                siblings=[
                    SimpleNamespace(rfilename="config.json", size=6),
                    SimpleNamespace(rfilename="preprocessor_config.json", size=9),
                    SimpleNamespace(rfilename="model.safetensors", size=7),
                    SimpleNamespace(rfilename="README.md", size=1000),
                ]
            )
            manager = self._manager(
                harness,
                cache_dir,
                heartbeat_callback=events.append,
                model_info_loader=lambda **_kwargs: info,
            )
            manager.load(device="cpu")

        self.assertIsInstance(manager.last_inventory, Sapiens2AssetInventory)
        self.assertEqual(22, manager.last_inventory.expected_bytes)
        self.assertEqual(22, manager.last_inventory.actual_bytes)
        self.assertTrue(manager.last_inventory.complete)
        inventory_events = [event for event in events if event["operation"] == "sapiens2_asset_inventory"]
        self.assertEqual(1, len(inventory_events))
        self.assertEqual(22, inventory_events[0]["expected_bytes"])
        self.assertNotIn(cache_dir, str(inventory_events[0]))


@unittest.skipUnless(
    os.environ.get("SIMPLETUNER_RUN_MODEL_DOWNLOAD_TESTS") == "1",
    "set SIMPLETUNER_RUN_MODEL_DOWNLOAD_TESTS=1 to contact the Hub",
)
class Sapiens2NetworkSmokeTests(unittest.TestCase):
    def test_pinned_asset_metadata_is_downloadable(self):
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoImageProcessor

        config_path = hf_hub_download(
            repo_id=SAPIENS2_PRETRAIN_1B_REPO,
            filename="config.json",
            revision=SAPIENS2_PRETRAIN_1B_REVISION,
        )
        self.assertGreater(Path(config_path).stat().st_size, 0)

        config = AutoConfig.from_pretrained(
            SAPIENS2_PRETRAIN_1B_REPO,
            revision=SAPIENS2_PRETRAIN_1B_REVISION,
        )
        processor = AutoImageProcessor.from_pretrained(
            SAPIENS2_PRETRAIN_1B_REPO,
            revision=SAPIENS2_PRETRAIN_1B_REVISION,
        )
        self.assertEqual("sapiens2", config.model_type)
        self.assertEqual(1536, config.hidden_size)
        self.assertEqual(
            Sapiens2PreprocessSpec(),
            Sapiens2PreprocessSpec.from_processor(processor),
        )


if __name__ == "__main__":
    unittest.main()
