import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from simpletuner.helpers.training.dense_anchors import (
    DENSE_TASK_ADAPTERS,
    DENSE_TASK_ORDER,
    DenseTask,
    DenseTaskAdapter,
    DenseAnchorConfig,
    DenseAnchorRegularizer,
    DenseTargetPreflight,
    DenseTargetRequest,
    DenseTargetRequestBuilder,
    DenseTargetSet,
    Sapiens2AnchorCoordinator,
    Sapiens2DensePreprocessSpec,
    Sapiens2DenseTeacher,
    Sapiens2DenseTeacherManager,
    dense_sample_id,
)
from simpletuner.helpers.training.auxiliary_cache import AtomicTensorCache
from simpletuner.helpers.models.common import ImageModelFoundation, PredictionTypes
from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
from simpletuner.helpers.training.sapiens2 import (
    SAPIENS2_DENSE_1B_ASSETS,
    Sapiens2DenseAssetSpec,
)


class DenseAssetSpecTests(unittest.TestCase):
    def test_every_dense_task_uses_the_exact_official_1b_repository(self):
        expected = {
            "pose": "facebook/sapiens2-pose-1b",
            "seg": "facebook/sapiens2-seg-1b",
            "normal": "facebook/sapiens2-normal-1b",
            "pointmap": "facebook/sapiens2-pointmap-1b",
            "matting": "facebook/sapiens2-matting-1b",
        }

        self.assertEqual(tuple(task.value for task in DENSE_TASK_ORDER), tuple(expected))
        self.assertEqual({task: spec.repo_id for task, spec in SAPIENS2_DENSE_1B_ASSETS.items()}, expected)
        for task, spec in SAPIENS2_DENSE_1B_ASSETS.items():
            with self.subTest(task=task):
                self.assertRegex(spec.revision, r"^[0-9a-f]{40}$")

    def test_task_or_model_size_substitution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exact official Sapiens2 1B"):
            Sapiens2DenseAssetSpec(
                task="pose",
                repo_id="facebook/sapiens2-pose-0.4b",
                revision=SAPIENS2_DENSE_1B_ASSETS["pose"].revision,
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            Sapiens2DenseAssetSpec(
                task="pose",
                repo_id=SAPIENS2_DENSE_1B_ASSETS["seg"].repo_id,
                revision=SAPIENS2_DENSE_1B_ASSETS["pose"].revision,
            )


class DenseAnchorConfigTests(unittest.TestCase):
    def test_optimized_dense_controls_are_exposed_in_ui_registry(self):
        registry = FieldRegistry()
        for name in (
            "sapiens2_dense_teacher_cache",
            "sapiens2_dense_prefetch_teachers",
            "sapiens2_dense_saved_tensor_gpu_budget_mb",
            "sapiens2_dense_compile",
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(registry.get_field(name))

    def test_globally_disabled_defaults_still_resolve_all_exact_1b_assets(self):
        config = DenseAnchorConfig.from_config({})

        self.assertFalse(config.enabled)
        self.assertEqual("1b", config.model_size)
        self.assertEqual(DENSE_TASK_ORDER, config.tasks)
        self.assertEqual(8, config.every_n_steps)
        self.assertEqual(1.0, config.teacher_input_scale)
        self.assertEqual(
            {task: SAPIENS2_DENSE_1B_ASSETS[task.value] for task in DENSE_TASK_ORDER},
            config.asset_specs,
        )

    def test_teacher_input_scale_parses_half_scale_and_rejects_out_of_bounds(self):
        config = DenseAnchorConfig.from_config({"sapiens2_dense_teacher_input_scale": 0.5})

        self.assertEqual(0.5, config.teacher_input_scale)
        for value in (0.24, 1.01):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "teacher input scale"):
                DenseAnchorConfig.from_config({"sapiens2_dense_teacher_input_scale": value})

    def test_teacher_input_scale_retains_dense_quarter_resolution_floor(self):
        with self.assertRaisesRegex(ValueError, "teacher input scale"):
            DenseAnchorConfig.from_config({"sapiens2_dense_teacher_input_scale": 0.1875})

    def test_enabled_config_parses_cli_tasks_weights_cache_and_lifecycle(self):
        config = DenseAnchorConfig.from_config(
            {
                "sapiens2_dense_anchor_enabled": "true",
                "sapiens2_dense_anchor_tasks": "pose,seg,normal,pointmap,matting",
                "sapiens2_dense_target_cache_dir": "/private/cache",
                "sapiens2_dense_pose_weight": 0.75,
                "sapiens2_dense_start_step": 16,
                "sapiens2_dense_end_step": 160,
                "sapiens2_dense_every_n_steps": 8,
                "sapiens2_dense_decode_mode": "tae",
            }
        )

        self.assertTrue(config.enabled)
        self.assertEqual(DENSE_TASK_ORDER, config.tasks)
        self.assertEqual(0.75, config.task_weights[DenseTask.POSE])
        self.assertEqual("/private/cache", config.target_cache_dir)
        self.assertEqual((16, 160), (config.start_step, config.end_step))

    def test_optimized_runtime_options_are_parsed(self):
        config = DenseAnchorConfig.from_config(
            {
                "sapiens2_dense_teacher_cache": "cpu",
                "sapiens2_dense_prefetch_teachers": True,
                "sapiens2_dense_saved_tensor_gpu_budget_mb": 256,
                "sapiens2_dense_compile": True,
            }
        )

        self.assertEqual("cpu", config.teacher_cache)
        self.assertTrue(config.prefetch_teachers)
        self.assertEqual(256, config.saved_tensor_gpu_budget_mb)
        self.assertTrue(config.compile_teacher)

    def test_non_1b_duplicate_or_non_x0_config_is_rejected(self):
        invalid = (
            {"sapiens2_model_size": "0.3b"},
            {"sapiens2_dense_anchor_tasks": "pose,pose"},
            {"sapiens2_dense_anchor_enabled": True, "sapiens2_dense_predict_x0": False},
            {"sapiens2_dense_anchor_enabled": True, "sapiens2_dense_strict_targets": False},
        )
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                DenseAnchorConfig.from_config(payload)


class DenseTaskAdapterTests(unittest.TestCase):
    def test_registry_publishes_explicit_output_contracts(self):
        expected = {
            DenseTask.POSE: ("heatmaps", 308, "confidence_heatmap"),
            DenseTask.SEG: ("logits", 29, "class_logits"),
            DenseTask.NORMAL: ("normals", 3, "unit_camera_vector"),
            DenseTask.POINTMAP: ("pointmaps", 3, "metric_camera_xyz"),
            DenseTask.MATTING: ("alphas", 1, "alpha"),
        }

        self.assertEqual(set(DENSE_TASK_ADAPTERS), set(DenseTask))
        for task, (field, channels, units) in expected.items():
            with self.subTest(task=task):
                contract = DENSE_TASK_ADAPTERS[task].contract
                self.assertEqual(contract.output_field, field)
                self.assertEqual(contract.channels, channels)
                self.assertEqual(contract.units, units)
                self.assertEqual(contract.interpolation, "bilinear")

    def test_task_outputs_are_selected_and_normalized(self):
        pose = DENSE_TASK_ADAPTERS[DenseTask.POSE].extract(
            SimpleNamespace(heatmaps=torch.full((1, 308, 2, 2), 0.25))
        )
        seg = DENSE_TASK_ADAPTERS[DenseTask.SEG].extract(
            SimpleNamespace(logits=torch.randn(1, 29, 2, 2))
        )
        normal = DENSE_TASK_ADAPTERS[DenseTask.NORMAL].extract(
            SimpleNamespace(normals=torch.tensor([[[[3.0]], [[4.0]], [[0.0]]]]))
        )
        pointmap = DENSE_TASK_ADAPTERS[DenseTask.POINTMAP].extract(
            SimpleNamespace(pointmaps=torch.full((2, 3, 1, 1), 6.0), scales=torch.tensor([[2.0], [3.0]]))
        )
        matting = DENSE_TASK_ADAPTERS[DenseTask.MATTING].extract(
            SimpleNamespace(alphas=torch.tensor([[[[-0.2, 1.4]]]]))
        )

        self.assertEqual(pose.shape, (1, 308, 2, 2))
        self.assertEqual(seg.shape, (1, 29, 2, 2))
        torch.testing.assert_close(normal, torch.tensor([[[[0.6]], [[0.8]], [[0.0]]]]))
        torch.testing.assert_close(pointmap[:, 0, 0, 0], torch.tensor([3.0, 2.0]))
        torch.testing.assert_close(matting, torch.tensor([[[[0.0, 1.0]]]]))

    def test_wrong_output_field_and_channel_count_fail_loudly(self):
        with self.assertRaisesRegex(TypeError, "heatmaps"):
            DENSE_TASK_ADAPTERS[DenseTask.POSE].extract(SimpleNamespace(logits=torch.ones(1, 308, 1, 1)))
        with self.assertRaisesRegex(ValueError, "29 channels"):
            DENSE_TASK_ADAPTERS[DenseTask.SEG].extract(SimpleNamespace(logits=torch.ones(1, 28, 1, 1)))

    def test_task_asset_mismatch_is_rejected_by_adapter(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            DenseTaskAdapter(DenseTask.POSE, asset=SAPIENS2_DENSE_1B_ASSETS["seg"])


class DenseTaskLossTests(unittest.TestCase):
    def test_pose_uses_masked_mean_squared_heatmap_loss(self):
        adapter = DENSE_TASK_ADAPTERS[DenseTask.POSE]
        prediction = torch.zeros(1, 308, 2, 2, requires_grad=True)
        target = torch.ones_like(prediction)
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])

        loss = adapter.loss(prediction, target, mask=mask)

        torch.testing.assert_close(loss, torch.tensor(1.0))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_segmentation_resizes_logits_and_ignores_invalid_labels(self):
        adapter = DENSE_TASK_ADAPTERS[DenseTask.SEG]
        logits = torch.zeros(1, 29, 1, 1, requires_grad=True)
        labels = torch.tensor([[[1, 255], [1, 255]]])

        loss = adapter.loss(logits, labels)

        torch.testing.assert_close(loss, torch.log(torch.tensor(29.0)))
        valid = adapter.valid_mask(labels)
        torch.testing.assert_close(valid, torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]]))

    def test_normal_loss_uses_unit_vectors_and_rejects_invalid_pixels(self):
        adapter = DENSE_TASK_ADAPTERS[DenseTask.NORMAL]
        prediction = torch.tensor([[[[1.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]]], requires_grad=True)
        target = torch.tensor([[[[1.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]]])

        loss = adapter.loss(prediction, target)

        torch.testing.assert_close(loss, torch.tensor(0.0))
        torch.testing.assert_close(adapter.valid_mask(target), torch.tensor([[[[1.0, 0.0]]]]))

    def test_pointmap_uses_finite_nonzero_valid_region_and_charbonnier_loss(self):
        adapter = DENSE_TASK_ADAPTERS[DenseTask.POINTMAP]
        prediction = torch.tensor([[[[2.0, 9.0]], [[2.0, 9.0]], [[2.0, 9.0]]]], requires_grad=True)
        target = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])

        loss = adapter.loss(prediction, target)

        torch.testing.assert_close(loss, torch.sqrt(torch.tensor(1.0 + 1e-6)))
        torch.testing.assert_close(adapter.valid_mask(target), torch.tensor([[[[1.0, 0.0]]]]))

    def test_matting_clamps_targets_and_honors_external_valid_mask(self):
        adapter = DENSE_TASK_ADAPTERS[DenseTask.MATTING]
        prediction = torch.tensor([[[[0.2, 0.9]]]], requires_grad=True)
        target = torch.tensor([[[[0.0, 1.0]]]])
        mask = torch.tensor([[[[1.0, 0.0]]]])

        loss = adapter.loss(prediction, target, mask=mask)

        torch.testing.assert_close(loss, torch.sqrt(torch.tensor(0.04 + 1e-6)))


class DenseTeacherPreprocessTests(unittest.TestCase):
    def test_runtime_input_scale_halves_teacher_shape_without_changing_default(self):
        model = torch.nn.Conv2d(3, 3, kernel_size=1).to(dtype=torch.bfloat16)
        teacher = Sapiens2DenseTeacher(
            model,
            SAPIENS2_DENSE_1B_ASSETS["seg"],
            Sapiens2DensePreprocessSpec(DenseTask.SEG),
        )
        images = torch.zeros(1, 3, 8, 6, dtype=torch.float32, requires_grad=True)

        scaled = teacher.preprocess(images, input_scale=0.5)
        default = teacher.preprocess(images)
        scaled.float().sum().backward()

        self.assertEqual((1, 3, 512, 384), tuple(scaled.shape))
        self.assertEqual((1, 3, 1024, 768), tuple(default.shape))
        self.assertIsNotNone(images.grad)

    def test_scaled_pointmap_upsamples_only_scale_head_feature_grid(self):
        class FakePointmapModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.ones(()), requires_grad=False)
                self.config = SimpleNamespace(patch_size=16, num_register_tokens=0)
                self.scale_shapes = []
                self.model = self._backbone
                self.decode_head = lambda feature_map: torch.nn.functional.interpolate(
                    feature_map[:, :3], size=(4, 2), mode="bilinear", align_corners=False
                )
                self.scale_head = self._scale_head

            def forward(self, **_kwargs):
                raise AssertionError("scaled pointmap prediction must bypass the fixed-grid forward")

            def _backbone(self, pixel_values):
                feature_map = torch.nn.functional.adaptive_avg_pool2d(pixel_values, (2, 1))
                tokens = feature_map.flatten(2).transpose(1, 2)
                cls = torch.zeros(tokens.shape[0], 1, tokens.shape[2], device=tokens.device, dtype=tokens.dtype)
                return SimpleNamespace(last_hidden_state=torch.cat((cls, tokens), dim=1))

            def _scale_head(self, feature_map):
                self.scale_shapes.append(tuple(feature_map.shape[-2:]))
                return feature_map.mean(dim=(1, 2, 3), keepdim=True).abs() + 1.0

        model = FakePointmapModel()
        teacher = Sapiens2DenseTeacher(
            model,
            SAPIENS2_DENSE_1B_ASSETS["pointmap"],
            Sapiens2DensePreprocessSpec(DenseTask.POINTMAP),
        )
        teacher.preprocess = lambda images, input_scale=1.0: torch.nn.functional.interpolate(
            images, size=(32, 16), mode="bilinear", align_corners=False
        )
        images = torch.rand(1, 3, 8, 6, requires_grad=True)

        prediction = teacher.prediction(images, output_size=(8, 6), input_scale=0.5)
        prediction.sum().backward()

        self.assertEqual([(64, 48)], model.scale_shapes)
        self.assertEqual((1, 3, 8, 6), tuple(prediction.shape))
        self.assertIsNotNone(images.grad)


class FakeDenseTeacher:
    def __init__(self, asset, calls, delay=0.0, fail_task=None):
        self.asset = asset
        self.calls = calls
        self.delay = delay
        self.fail_task = fail_task

    def target(self, image, *, output_size):
        self.calls[self.asset.task] = self.calls.get(self.asset.task, 0) + 1
        if self.asset.task == self.fail_task:
            raise RuntimeError("synthetic teacher failure")
        if self.delay:
            time.sleep(self.delay)
        batch = image.shape[0] if image.ndim == 4 else 1
        height, width = output_size
        task = DenseTask(self.asset.task)
        if task is DenseTask.SEG:
            return torch.full((batch, height, width), 1, dtype=torch.long)
        channels = DENSE_TASK_ADAPTERS[task].contract.channels
        return torch.ones((batch, channels, height, width), dtype=torch.float32)


class FakeDenseTeacherManager:
    def __init__(self, *, delay=0.0, fail_task=None):
        self.calls = {}
        self.delay = delay
        self.fail_task = fail_task
        self.teacher = None
        self.load_order = []
        self.unload_order = []
        self.maximum_resident = 0

    def load(self, *, spec, device, local_files_only=False):
        del device, local_files_only
        if self.teacher is not None:
            raise AssertionError("attempted to load two dense teachers")
        self.teacher = FakeDenseTeacher(spec, self.calls, self.delay, self.fail_task)
        self.load_order.append(spec.task)
        self.maximum_resident = max(self.maximum_resident, int(self.teacher is not None))
        return self.teacher

    def unload(self):
        if self.teacher is not None:
            self.unload_order.append(self.teacher.asset.task)
        self.teacher = None


class FakeDenseAccelerator:
    def __init__(self, *, is_main_process):
        self.is_main_process = is_main_process
        self.device = torch.device("cpu")
        self.barriers = 0

    def wait_for_everyone(self):
        self.barriers += 1


class DenseTargetRequestBuilderTests(unittest.TestCase):
    def test_builds_privacy_safe_lazy_requests_for_only_selected_training_samples(self):
        load_calls = []

        class Metadata:
            id = "people"
            aspect_ratio_bucket_indices = {"1.0": ["/private/a.png", "/private/b.png"]}

            @staticmethod
            def get_metadata_by_filepath(filepath):
                return {
                    "original_size": (96, 80),
                    "intermediary_size": (64, 64),
                    "target_size": (64, 64),
                    "crop_coordinates": (0, 0),
                    "aspect_ratio": 1.0,
                    "filepath_marker": filepath,
                }

        class Tracker:
            @staticmethod
            def get_data_backends(*args, **kwargs):
                del args, kwargs
                return {
                    "people": {
                        "id": "people",
                        "dataset_type": "image",
                        "config": {"crop": True, "resolution": 1.0, "resolution_type": "area"},
                        "metadata_backend": Metadata(),
                        "data_backend": object(),
                    },
                    "captions": {"id": "captions", "dataset_type": "caption"},
                }

        def source_fingerprint(_backend, filepath, _metadata):
            return f"fingerprint:{Path(filepath).name}"

        def image_loader(_backend, filepath, metadata):
            def load():
                load_calls.append(filepath)
                self.assertEqual(filepath, metadata["filepath_marker"])
                return torch.ones(1, 3, 64, 64)

            return load

        requests = DenseTargetRequestBuilder(
            state_tracker=Tracker,
            source_fingerprint=source_fingerprint,
            image_loader=image_loader,
        ).build()

        self.assertEqual(2, len(requests))
        self.assertEqual([], load_calls)
        self.assertEqual([dense_sample_id("people", path) for path in ("/private/a.png", "/private/b.png")], [request.sample_id for request in requests])
        self.assertNotIn("/private", repr(requests[0].transform))
        self.assertEqual((64, 64), requests[0].output_size)
        self.assertEqual((1, 3, 64, 64), tuple(requests[0].load_image().shape))
        self.assertEqual(["/private/a.png"], load_calls)

    def test_rejects_missing_geometry_or_empty_selected_manifest(self):
        class EmptyTracker:
            @staticmethod
            def get_data_backends(*args, **kwargs):
                return {}

        with self.assertRaisesRegex(ValueError, "selected image samples"):
            DenseTargetRequestBuilder(state_tracker=EmptyTracker).build()

    def test_distributed_path_union_builds_the_same_manifest_on_every_rank(self):
        class Metadata:
            id = "people"
            aspect_ratio_bucket_indices = {"1.0": ["a.png"]}

            @staticmethod
            def get_metadata_by_filepath(_filepath):
                return {
                    "original_size": (2, 2),
                    "intermediary_size": (2, 2),
                    "target_size": (2, 2),
                    "crop_coordinates": (0, 0),
                    "aspect_ratio": 1.0,
                }

        class Tracker:
            @staticmethod
            def get_data_backends(*args, **kwargs):
                return {
                    "people": {
                        "id": "people",
                        "dataset_type": "image",
                        "config": {},
                        "metadata_backend": Metadata(),
                        "data_backend": object(),
                    }
                }

        requests = DenseTargetRequestBuilder(
            state_tracker=Tracker,
            source_fingerprint=lambda _backend, filepath, _metadata: f"source:{filepath}",
            image_loader=lambda _backend, _filepath, _metadata: lambda: torch.ones(1, 3, 2, 2),
            path_union=lambda backend_id, paths: tuple(sorted({*paths, "remote-rank.png"})),
        ).build()

        self.assertEqual(2, len(requests))
        self.assertEqual(
            {dense_sample_id("people", "a.png"), dense_sample_id("people", "remote-rank.png")},
            {request.sample_id for request in requests},
        )


class DenseTargetPreflightTests(unittest.TestCase):
    def _request(self, sample_id="sample-a", **overrides):
        values = {
            "sample_id": sample_id,
            "source_fingerprint": f"source-{sample_id}",
            "dataset_fingerprint": "dataset-v1",
            "transform": {"crop": [0, 0, 64, 64], "resize": [32, 24]},
            "image": torch.ones(1, 3, 8, 6),
            "output_size": (4, 3),
            "target_parameters": {"pose_sigma": 2.0},
        }
        values.update(overrides)
        return DenseTargetRequest(**values)

    def _preflight(self, directory, manager, **overrides):
        values = {
            "cache": AtomicTensorCache(directory),
            "teacher_manager": manager,
            "tasks": DENSE_TASK_ORDER,
            "accelerator": FakeDenseAccelerator(is_main_process=True),
        }
        values.update(overrides)
        return DenseTargetPreflight(**values)

    def test_cache_identity_covers_dataset_transform_task_revision_preprocess_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            preflight = self._preflight(directory, FakeDenseTeacherManager())
            request = self._request()
            base = preflight.cache_key(DenseTask.POSE, request)

            variants = (
                preflight.cache_key(DenseTask.POSE, replace(request, source_fingerprint="other-source")),
                preflight.cache_key(DenseTask.POSE, replace(request, dataset_fingerprint="other-dataset")),
                preflight.cache_key(DenseTask.POSE, replace(request, transform={"crop": [1, 0, 64, 64]})),
                preflight.cache_key(DenseTask.POSE, replace(request, output_size=(8, 6))),
                preflight.cache_key(DenseTask.POSE, replace(request, target_parameters={"pose_sigma": 3.0})),
                preflight.cache_key(DenseTask.SEG, request),
            )
            for variant in variants:
                self.assertNotEqual(base.digest, variant.digest)

            overridden_assets = dict(SAPIENS2_DENSE_1B_ASSETS)
            overridden_assets["pose"] = replace(overridden_assets["pose"], revision="a" * 40)
            revised = self._preflight(
                directory,
                FakeDenseTeacherManager(),
                asset_specs=overridden_assets,
            ).cache_key(DenseTask.POSE, request)
            self.assertNotEqual(base.digest, revised.digest)
            self.assertEqual("dataset-v1", base.transform["dataset_fingerprint"])
            self.assertIn("teacher_preprocess", base.transform)
            self.assertEqual([4, 3], base.transform["output_size"])

    def test_enabled_preflight_rejects_empty_selected_sample_set(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "at least one selected sample"):
                self._preflight(directory, FakeDenseTeacherManager()).prepare([])

    def test_precomputes_every_task_sequentially_and_returns_detached_targets_and_masks(self):
        manager = FakeDenseTeacherManager()
        requests = (self._request("a"), self._request("b"))
        with tempfile.TemporaryDirectory() as directory:
            result = self._preflight(directory, manager).prepare(requests)

        self.assertEqual(tuple(task.value for task in DENSE_TASK_ORDER), tuple(manager.load_order))
        self.assertEqual(manager.load_order, manager.unload_order)
        self.assertEqual(1, manager.maximum_resident)
        self.assertIsNone(manager.teacher)
        self.assertEqual(0.0, result.cache_hit_rate)
        self.assertEqual(2, result.sample_count)
        self.assertEqual(10, result.target_count)
        for sample_id in ("a", "b"):
            self.assertEqual(set(DenseTask), set(result.targets_by_sample[sample_id]))
            self.assertEqual(set(DenseTask), set(result.masks_by_sample[sample_id]))
            for target in result.targets_by_sample[sample_id].values():
                self.assertFalse(target.requires_grad)
            for mask in result.masks_by_sample[sample_id].values():
                self.assertEqual(torch.float32, mask.dtype)
                self.assertTrue(bool(mask.all()))

    def test_complete_cache_avoids_all_teacher_loads(self):
        request = self._request()
        with tempfile.TemporaryDirectory() as directory:
            self._preflight(directory, FakeDenseTeacherManager()).prepare([request])
            manager = FakeDenseTeacherManager()
            result = self._preflight(directory, manager).prepare([request])

        self.assertEqual([], manager.load_order)
        self.assertEqual({}, manager.calls)
        self.assertEqual(1.0, result.cache_hit_rate)

    def test_corrupt_entry_is_removed_and_only_that_task_is_rebuilt(self):
        request = self._request()
        with tempfile.TemporaryDirectory() as directory:
            initial = self._preflight(directory, FakeDenseTeacherManager())
            initial.prepare([request])
            pose_key = initial.cache_key(DenseTask.POSE, request)
            pose_path = initial.cache.path_for(pose_key)
            pose_path.write_bytes(b"corrupt")

            manager = FakeDenseTeacherManager()
            repaired = self._preflight(directory, manager).prepare([request])
            self.assertEqual(["pose"], manager.load_order)
            self.assertEqual({"pose": 1}, manager.calls)
            self.assertEqual(0.8, repaired.cache_hit_rate)
            self.assertFalse(any(path.name.endswith(".tmp") for path in Path(directory).rglob("*")))

    def test_nonzero_rank_never_loads_teacher_and_requires_complete_shared_cache(self):
        request = self._request()
        with tempfile.TemporaryDirectory() as directory:
            self._preflight(directory, FakeDenseTeacherManager()).prepare([request])
            manager = FakeDenseTeacherManager()
            accelerator = FakeDenseAccelerator(is_main_process=False)
            result = self._preflight(directory, manager, accelerator=accelerator).prepare([request])

            self.assertEqual(1.0, result.cache_hit_rate)
            self.assertEqual([], manager.load_order)
            self.assertEqual(6, accelerator.barriers)

            missing_request = self._request("missing")
            with self.assertRaisesRegex(RuntimeError, "missing cached Sapiens2 dense target"):
                self._preflight(directory, manager, accelerator=accelerator).prepare([missing_request])

    def test_failure_unloads_teacher_and_heartbeat_reports_task_rate_and_eta(self):
        events = []
        manager = FakeDenseTeacherManager(delay=0.01)
        requests = (self._request("a"), self._request("b"))
        with tempfile.TemporaryDirectory() as directory:
            self._preflight(
                directory,
                manager,
                heartbeat_callback=events.append,
                heartbeat_interval=0.002,
            ).prepare(requests)

        self.assertIsNone(manager.teacher)
        self.assertTrue(events)
        self.assertEqual(set(task.value for task in DENSE_TASK_ORDER), {event["task"] for event in events})
        self.assertTrue(all(event["total"] == 2 for event in events))
        self.assertTrue(all(event["rate"] >= 0 and event["eta_seconds"] >= 0 for event in events))

    def test_rank_zero_teacher_failure_unloads_and_reaches_barrier_before_error(self):
        manager = FakeDenseTeacherManager(fail_task="pose")
        accelerator = FakeDenseAccelerator(is_main_process=True)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "production failed for task pose"):
                self._preflight(directory, manager, accelerator=accelerator).prepare([self._request()])

        self.assertIsNone(manager.teacher)
        self.assertEqual(["pose"], manager.unload_order)
        self.assertEqual(1, accelerator.barriers)


class DenseTeacherManagerTests(unittest.TestCase):
    @staticmethod
    def _processor(task):
        return SimpleNamespace(
            size={"height": 1024, "width": 768},
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
            do_resize=True,
            do_rescale=True,
            do_normalize=True,
            do_pad=task in {"normal", "pointmap"},
            resample=2,
        )

    def test_task_specific_processor_contracts_match_official_padding_modes(self):
        for task in DenseTask:
            with self.subTest(task=task):
                spec = Sapiens2DensePreprocessSpec.from_processor(task, self._processor(task.value))
                self.assertEqual(task in {DenseTask.NORMAL, DenseTask.POINTMAP}, spec.do_pad)

        invalid = self._processor("pose")
        invalid.do_pad = True
        with self.assertRaisesRegex(ValueError, "pinned contract"):
            Sapiens2DensePreprocessSpec.from_processor(DenseTask.POSE, invalid)

    def test_processor_contract_accepts_transformers_size_dict_attributes(self):
        for task in DenseTask:
            with self.subTest(task=task):
                processor = self._processor(task.value)
                processor.size = SimpleNamespace(height=1024, width=768)

                spec = Sapiens2DensePreprocessSpec.from_processor(task, processor)

                self.assertEqual((1024, 768), spec.size)
                self.assertEqual(task in {DenseTask.NORMAL, DenseTask.POINTMAP}, spec.do_pad)

    def test_default_loader_dispatches_every_dense_task_to_its_dedicated_class(self):
        import transformers
        from transformers import AutoModel

        model_classes = {
            DenseTask.POSE: transformers.Sapiens2ForPoseEstimation,
            DenseTask.SEG: transformers.Sapiens2ForSemanticSegmentation,
            DenseTask.NORMAL: transformers.Sapiens2ForNormalEstimation,
            DenseTask.POINTMAP: transformers.Sapiens2ForPointmapEstimation,
            DenseTask.MATTING: transformers.Sapiens2ForImageMatting,
        }
        for task, model_class in model_classes.items():
            with self.subTest(task=task):
                marker = object()
                with (
                    patch.object(model_class, "from_pretrained", return_value=marker) as loader,
                    patch.object(AutoModel, "from_pretrained", side_effect=AssertionError("backbone loader used")),
                ):
                    result = Sapiens2DenseTeacherManager._load_model(
                        "facebook/example",
                        task=task.value,
                        revision="pinned",
                    )

                self.assertIs(marker, result)
                loader.assert_called_once_with("facebook/example", revision="pinned")

    def test_manager_requires_unload_before_switching_tasks(self):
        loaded = []
        cleared = []
        trimmed = []

        def load_processor(repo_id, **kwargs):
            del kwargs
            task = repo_id.removeprefix("facebook/sapiens2-").removesuffix("-1b")
            return self._processor(task)

        def load_model(repo_id, **kwargs):
            loaded.append((repo_id, kwargs["revision"], kwargs["task"], kwargs["dtype"]))
            return torch.nn.Conv2d(3, 3, 1)

        with tempfile.TemporaryDirectory() as directory:
            manager = Sapiens2DenseTeacherManager(
                cache_dir=directory,
                model_loader=load_model,
                processor_loader=load_processor,
                cache_clearer=lambda: cleared.append(True),
                heap_trimmer=lambda: trimmed.append(True),
            )
            pose = manager.load(spec=SAPIENS2_DENSE_1B_ASSETS["pose"], device="cpu")
            self.assertEqual("pose", pose.asset.task)
            with self.assertRaisesRegex(RuntimeError, "unload"):
                manager.load(spec=SAPIENS2_DENSE_1B_ASSETS["seg"], device="cpu")
            manager.unload()
            seg = manager.load(spec=SAPIENS2_DENSE_1B_ASSETS["seg"], device="cpu")
            self.assertEqual("seg", seg.asset.task)
            manager.unload()

        self.assertEqual(2, len(loaded))
        self.assertEqual(["pose", "seg"], [entry[2] for entry in loaded])
        self.assertEqual([True, True], cleared)
        self.assertEqual([True, True], trimmed)
        self.assertIsNone(manager.teacher)

    def test_cpu_cache_reuses_quantized_teacher_when_task_rotates_back(self):
        loaded = []

        def load_processor(repo_id, **kwargs):
            del kwargs
            task = repo_id.removeprefix("facebook/sapiens2-").removesuffix("-1b")
            return self._processor(task)

        def load_model(repo_id, **kwargs):
            loaded.append((repo_id, kwargs["task"]))
            return torch.nn.Conv2d(3, 3, 1)

        with tempfile.TemporaryDirectory() as directory:
            manager = Sapiens2DenseTeacherManager(
                cache_dir=directory,
                model_loader=load_model,
                processor_loader=load_processor,
                cache_teachers=True,
            )
            pose = manager.load(spec=SAPIENS2_DENSE_1B_ASSETS["pose"], device="cpu")
            manager.unload()
            manager.load(spec=SAPIENS2_DENSE_1B_ASSETS["seg"], device="cpu")
            manager.unload()
            pose_again = manager.load(spec=SAPIENS2_DENSE_1B_ASSETS["pose"], device="cpu")
            manager.clear()

        self.assertIs(pose, pose_again)
        self.assertEqual(["pose", "seg"], [task for _, task in loaded])


class DenseSavedTensorPolicyTests(unittest.TestCase):
    def test_gpu_budget_retains_only_small_tensors_until_budget_is_full(self):
        from simpletuner.helpers.training.dense_anchors import _DenseSavedTensorPolicy

        policy = _DenseSavedTensorPolicy(gpu_budget_bytes=10, max_retained_tensor_bytes=6)

        self.assertTrue(policy.retain(4))
        self.assertFalse(policy.retain(7))
        self.assertTrue(policy.retain(6))
        self.assertFalse(policy.retain(1))
        self.assertEqual(10, policy.retained_bytes)
        self.assertEqual(8, policy.offloaded_bytes)


class DifferentiableDenseTeacher:
    def __init__(self, task):
        self.asset = SAPIENS2_DENSE_1B_ASSETS[task.value]
        self.task = task
        self.model = torch.nn.Conv2d(3, 3, 1, bias=False)
        self.model.weight.data.zero_()
        self.model.weight.data[0, 0, 0, 0] = 0.25
        self.model.weight.data[1, 1, 0, 0] = 0.5
        self.model.weight.data[2, 2, 0, 0] = 0.75
        self.model.requires_grad_(False)
        self.input_scales = []

    def prediction(self, images, *, output_size, input_scale=1.0):
        self.input_scales.append(input_scale)
        base = self.model(images)
        base = torch.nn.functional.interpolate(base, size=output_size, mode="bilinear", align_corners=False)
        if self.task is DenseTask.POSE:
            return base.mean(dim=1, keepdim=True).repeat(1, 308, 1, 1)
        if self.task is DenseTask.SEG:
            return torch.cat([base.mean(dim=1, keepdim=True) * (index + 1) for index in range(29)], dim=1)
        if self.task is DenseTask.NORMAL:
            return torch.nn.functional.normalize(base, dim=1)
        if self.task is DenseTask.POINTMAP:
            return base + 0.5
        return base[:, :1].sigmoid()


class DifferentiableDenseManager:
    def __init__(self):
        self.teacher = None
        self.created = []
        self.unloaded = []

    def load(self, *, spec, device, local_files_only=False):
        del local_files_only
        if self.teacher is not None and self.teacher.asset.task != spec.task:
            raise RuntimeError("wrong resident task")
        if self.teacher is None:
            self.teacher = DifferentiableDenseTeacher(DenseTask(spec.task))
            self.teacher.model.to(device)
            self.created.append(self.teacher)
        return self.teacher

    def unload(self):
        if self.teacher is not None:
            self.unloaded.append(self.teacher.asset.task)
        self.teacher = None


class FakeDenseDecoder:
    device = torch.device("cpu")
    dtype = torch.float32

    def decode_differentiable(self, latents):
        return latents.sigmoid()


class FakeDenseFoundation:
    PREDICTION_TYPE = PredictionTypes.SAMPLE

    def __init__(self):
        self.accelerator = SimpleNamespace(device=torch.device("cpu"))
        self.decoder = FakeDenseDecoder()

    def get_validation_preview_decoder(self):
        return self.decoder

    @staticmethod
    def pre_latent_decode(latents):
        return latents

    @staticmethod
    def _ensure_video_format(images):
        return images


class DenseAnchorRuntimeTests(unittest.TestCase):
    def test_runtime_teacher_receives_configured_input_scale(self):
        task = DenseTask.NORMAL
        manager = DifferentiableDenseManager()
        regularizer = DenseAnchorRegularizer(
            teacher_manager=manager,
            tasks=(task,),
            teacher_input_scale=0.5,
            keep_loaded=True,
        )
        prediction = torch.randn(1, 3, 2, 2, requires_grad=True)
        loss, _ = regularizer.compute_loss(
            task=task,
            foundation=FakeDenseFoundation(),
            model_output={"model_prediction": prediction},
            prepared_batch={
                "noisy_latents": torch.zeros_like(prediction),
                "sapiens2_dense_targets": {task.value: self._target(task)},
            },
            optimizer_step=8,
        )
        loss.backward()

        self.assertEqual([0.5], manager.teacher.input_scales)

    def test_dense_step_persists_forward_and_backward_timing_log(self):
        task = DenseTask.NORMAL
        manager = DifferentiableDenseManager()
        regularizer = DenseAnchorRegularizer(
            teacher_manager=manager,
            tasks=(task,),
            weight=0.1,
            decode_mode="tae",
        )
        prediction = torch.randn(1, 3, 2, 2, requires_grad=True)
        prepared = {
            "noisy_latents": torch.zeros_like(prediction),
            "sapiens2_dense_targets": {task.value: self._target(task)},
            "sapiens2_dense_masks": {task.value: torch.ones(1, 1, 2, 2)},
        }

        with patch("simpletuner.helpers.training.dense_anchors.logger") as logger:
            loss, _ = regularizer.compute_loss(
                task=task,
                foundation=FakeDenseFoundation(),
                model_output={"model_prediction": prediction},
                prepared_batch=prepared,
                optimizer_step=8,
            )
            loss.backward()

        messages = [call.args[0] for call in logger.info.call_args_list]
        self.assertTrue(any(message.startswith("Sapiens2 dense forward timing:") for message in messages))
        self.assertTrue(any(message.startswith("Sapiens2 dense backward timing:") for message in messages))

    def test_cuda_teacher_activation_offload_uses_pageable_cpu_memory(self):
        from simpletuner.helpers.training.dense_anchors import _dense_teacher_saved_tensor_context

        fake_images = SimpleNamespace(device=torch.device("cuda"))
        sentinel = object()
        with patch("torch.autograd.graph.save_on_cpu", return_value=sentinel) as save_on_cpu:
            context = _dense_teacher_saved_tensor_context(fake_images)

        self.assertIs(sentinel, context)
        save_on_cpu.assert_called_once_with(pin_memory=False)

    @staticmethod
    def _target(task):
        if task is DenseTask.SEG:
            return torch.ones(1, 2, 2, dtype=torch.long)
        channels = DENSE_TASK_ADAPTERS[task].contract.channels
        if task is DenseTask.NORMAL:
            target = torch.zeros(1, channels, 2, 2)
            target[:, 0] = 1.0
            return target
        return torch.ones(1, channels, 2, 2)

    def test_each_task_backpropagates_to_x0_without_teacher_parameter_gradients(self):
        for task in DenseTask:
            with self.subTest(task=task):
                manager = DifferentiableDenseManager()
                regularizer = DenseAnchorRegularizer(
                    teacher_manager=manager,
                    tasks=(task,),
                    task_weights={task.value: 1.0},
                    weight=0.1,
                    decode_mode="tae",
                    keep_loaded=False,
                )
                prediction = torch.randn(1, 3, 2, 2, requires_grad=True)
                prepared = {
                    "noisy_latents": torch.zeros_like(prediction),
                    "sapiens2_dense_targets": {task.value: self._target(task)},
                    "sapiens2_dense_masks": {task.value: torch.ones(1, 1, 2, 2)},
                    "sapiens2_dense_cache_hit_rate": 1.0,
                }

                loss, metrics = regularizer.compute_loss(
                    task=task,
                    foundation=FakeDenseFoundation(),
                    model_output={"model_prediction": prediction},
                    prepared_batch=prepared,
                    optimizer_step=8,
                )
                teacher = manager.created[0]
                before = teacher.model.weight.detach().clone()
                self.assertIsNone(manager.teacher)
                loss.backward()

                self.assertTrue(torch.isfinite(loss))
                self.assertIsNotNone(prediction.grad)
                self.assertTrue(torch.isfinite(prediction.grad).all())
                self.assertGreater(float(prediction.grad.abs().sum()), 0.0)
                self.assertTrue(all(parameter.grad is None for parameter in teacher.model.parameters()))
                torch.testing.assert_close(before, teacher.model.weight)
                self.assertIsNone(manager.teacher)
                self.assertEqual(1.0, metrics[f"sapiens2_dense/task_{task.value}"])
                self.assertIn(f"sapiens2_dense/{task.value}_loss", metrics)

    def test_teacher_unloads_after_staged_backward_finishes(self):
        from simpletuner.helpers.training import dense_anchors as dense_anchor_module

        task = DenseTask.NORMAL
        events = []
        manager = DifferentiableDenseManager()
        original_unload = manager.unload

        def record_unload():
            events.append("unload")
            original_unload()

        manager.unload = record_unload
        regularizer = DenseAnchorRegularizer(
            teacher_manager=manager,
            tasks=(task,),
            weight=0.1,
            decode_mode="tae",
            keep_loaded=False,
        )
        prediction = torch.randn(1, 3, 2, 2, requires_grad=True)
        original_stage = dense_anchor_module.stage_loss_gradient_at_tensor

        def record_staging(loss, boundary):
            events.append("stage_start")
            staged = original_stage(loss, boundary)
            events.append("stage_end")
            return staged

        with patch.object(dense_anchor_module, "stage_loss_gradient_at_tensor", side_effect=record_staging):
            loss, _ = regularizer.compute_loss(
                task=task,
                foundation=FakeDenseFoundation(),
                model_output={"model_prediction": prediction},
                prepared_batch={
                    "noisy_latents": torch.zeros_like(prediction),
                    "sapiens2_dense_targets": {task.value: self._target(task)},
                },
                optimizer_step=8,
            )

        self.assertEqual(["stage_start", "stage_end", "unload"], events)
        loss.backward()

    def test_missing_target_and_nonfinite_loss_fail_loudly_and_unload(self):
        manager = DifferentiableDenseManager()
        regularizer = DenseAnchorRegularizer(teacher_manager=manager, tasks=(DenseTask.NORMAL,))
        prediction = torch.randn(1, 3, 2, 2, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "cached target"):
            regularizer.compute_loss(
                task=DenseTask.NORMAL,
                foundation=FakeDenseFoundation(),
                model_output={"model_prediction": prediction},
                prepared_batch={"noisy_latents": torch.zeros_like(prediction)},
                optimizer_step=8,
            )
        self.assertIsNone(manager.teacher)

        manager = DifferentiableDenseManager()
        regularizer = DenseAnchorRegularizer(teacher_manager=manager, tasks=(DenseTask.NORMAL,))
        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            regularizer.compute_loss(
                task=DenseTask.NORMAL,
                foundation=FakeDenseFoundation(),
                model_output={"model_prediction": prediction},
                prepared_batch={
                    "noisy_latents": torch.zeros_like(prediction),
                    "sapiens2_dense_targets": {"normal": torch.full((1, 3, 2, 2), float("nan"))},
                },
                optimizer_step=8,
            )
        self.assertIsNone(manager.teacher)


class StubIdentityRegularizer:
    enabled = True
    every_n_steps = 10
    start_step = 0
    end_step = 0

    def __init__(self):
        self.calls = []
        self.teacher = SimpleNamespace(offload_calls=0)
        self.teacher.offload = lambda: setattr(self.teacher, "offload_calls", self.teacher.offload_calls + 1)

    def release_teacher(self):
        self.teacher.offload()

    def compute_loss(self, *, global_step, event_due, **kwargs):
        del kwargs
        self.calls.append((global_step + 1, event_due))
        return torch.tensor(0.1), {"identity": 1.0}


class StubDenseRegularizer:
    enabled = True
    every_n_steps = 8
    start_step = 0
    end_step = 0
    tasks = DENSE_TASK_ORDER

    def __init__(self):
        self.calls = []
        self.close_calls = 0

    def close(self):
        self.close_calls += 1

    def compute_loss(self, *, task, optimizer_step, **kwargs):
        del kwargs
        self.calls.append((optimizer_step, task))
        return torch.tensor(0.2), {"dense": 1.0}


class Sapiens2AnchorCoordinatorTests(unittest.TestCase):
    def test_shared_queue_dispatches_only_one_teacher_and_defers_collision(self):
        identity = StubIdentityRegularizer()
        dense = StubDenseRegularizer()
        coordinator = Sapiens2AnchorCoordinator(identity_regularizer=identity, dense_regularizer=dense)
        dispatched = {}
        for step in range(1, 42):
            loss, _ = coordinator.compute_loss(
                foundation=object(),
                model_output={},
                prepared_batch={},
                global_step=step - 1,
                optimizer_step_boundary=True,
            )
            dispatched[step] = loss

        self.assertEqual((40, True), identity.calls[-1])
        self.assertEqual((41, DenseTask.MATTING), dense.calls[-1])
        self.assertAlmostEqual(0.1, float(dispatched[40]), places=6)
        self.assertAlmostEqual(0.2, float(dispatched[41]), places=6)
        self.assertFalse(any(step == 40 for step, _ in dense.calls))
        self.assertGreaterEqual(dense.close_calls, 1)
        self.assertGreaterEqual(identity.teacher.offload_calls, 1)

    def test_coordinator_state_round_trip_preserves_pending_dense_event(self):
        original = Sapiens2AnchorCoordinator(
            identity_regularizer=StubIdentityRegularizer(),
            dense_regularizer=StubDenseRegularizer(),
        )
        for step in range(1, 41):
            original.compute_loss(
                foundation=object(),
                model_output={},
                prepared_batch={},
                global_step=step - 1,
                optimizer_step_boundary=True,
            )
        resumed_dense = StubDenseRegularizer()
        resumed = Sapiens2AnchorCoordinator(
            identity_regularizer=StubIdentityRegularizer(),
            dense_regularizer=resumed_dense,
        )
        resumed.load_state_dict(original.state_dict())
        resumed.compute_loss(
            foundation=object(),
            model_output={},
            prepared_batch={},
            global_step=40,
            optimizer_step_boundary=True,
        )
        self.assertEqual([(41, DenseTask.MATTING)], resumed_dense.calls)

    def test_coordinator_resume_migrates_only_dense_variant_selection(self):
        dense = StubDenseRegularizer()
        dense.tasks = (DenseTask.SEG, DenseTask.NORMAL, DenseTask.POINTMAP)
        resumed = Sapiens2AnchorCoordinator(
            identity_regularizer=StubIdentityRegularizer(),
            dense_regularizer=dense,
        )
        state = resumed.state_dict()
        schedule = state["schedule"]
        schedule["last_optimizer_step"] = 200
        schedule["next_sequence"] = 45
        schedule["rotation_indices"]["sapiens2_dense"] = 25
        schedule["tasks"][1]["variants"] = ["pointmap"]
        schedule["pending_events"] = [
            {
                "name": "sapiens2_dense",
                "due_step": 200,
                "priority": 20,
                "sequence": 44,
                "variant": "pointmap",
            }
        ]

        resumed.load_state_dict(state)
        resumed.compute_loss(
            foundation=object(),
            model_output={},
            prepared_batch={},
            global_step=200,
            optimizer_step_boundary=True,
        )
        resumed.compute_loss(
            foundation=object(),
            model_output={},
            prepared_batch={},
            global_step=207,
            optimizer_step_boundary=True,
        )

        self.assertEqual(
            [(201, DenseTask.POINTMAP), (208, DenseTask.NORMAL)],
            dense.calls,
        )


class ConcreteImageFoundation(ImageModelFoundation):
    def model_predict(self, prepared_batch, custom_timesteps=None):
        del prepared_batch, custom_timesteps

    def _encode_prompts(self, prompts):
        del prompts

    def convert_text_embed_for_pipeline(self, text_embedding):
        return text_embedding

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        return text_embedding


class DenseBatchAttachmentTests(unittest.TestCase):
    def test_model_foundation_attaches_stacked_targets_by_privacy_safe_sample_id(self):
        paths = ("private/a.png", "private/b.png")
        backend = "train"
        targets = {}
        masks = {}
        for index, path in enumerate(paths):
            sample_id = dense_sample_id(backend, path)
            targets[sample_id] = {DenseTask.NORMAL: torch.full((3, 2, 2), float(index + 1))}
            masks[sample_id] = {DenseTask.NORMAL: torch.ones(1, 2, 2)}
        foundation = object.__new__(ConcreteImageFoundation)
        foundation._dense_target_set = DenseTargetSet(targets, masks, 0.75, 2, 2)

        attached = foundation._attach_dense_targets({"filepaths": list(paths), "data_backend_id": backend})

        self.assertEqual((2, 3, 2, 2), attached["sapiens2_dense_targets"]["normal"].shape)
        self.assertEqual((2, 1, 2, 2), attached["sapiens2_dense_masks"]["normal"].shape)
        self.assertEqual(0.75, attached["sapiens2_dense_cache_hit_rate"])

    def test_generic_auxiliary_hook_dispatches_coordinator_and_saves_its_state(self):
        coordinator = Sapiens2AnchorCoordinator(
            identity_regularizer=StubIdentityRegularizer(),
            dense_regularizer=StubDenseRegularizer(),
        )
        foundation = object.__new__(ConcreteImageFoundation)
        foundation.sapiens2_anchor_coordinator = coordinator
        foundation.identity_anchor_regularizer = None
        foundation.accelerator = SimpleNamespace(sync_gradients=True)
        foundation._twinflow_active = lambda: False
        foundation._apply_layersync_regularizer = lambda loss, logs, buffer: (loss, logs)

        with patch("simpletuner.helpers.models.common.StateTracker.get_global_step", return_value=7):
            loss, logs = foundation.auxiliary_loss(
                model_output={},
                prepared_batch={},
                loss=torch.tensor(1.0),
                apply_layersync=False,
            )

        self.assertAlmostEqual(1.2, float(loss), places=6)
        self.assertEqual(1.0, logs["dense"])
        state = foundation.auxiliary_state_dict()
        self.assertEqual({"sapiens2"}, set(state))

        resumed = Sapiens2AnchorCoordinator(
            identity_regularizer=StubIdentityRegularizer(),
            dense_regularizer=StubDenseRegularizer(),
        )
        foundation.sapiens2_anchor_coordinator = resumed
        foundation.load_auxiliary_state_dict(state)
        self.assertEqual(coordinator.state_dict(), resumed.state_dict())


class DenseFoundationIntegrationTests(unittest.TestCase):
    def _foundation(self, config):
        foundation = object.__new__(ConcreteImageFoundation)
        foundation.config = config
        foundation.accelerator = SimpleNamespace(
            device=torch.device("cpu"),
            is_main_process=True,
            wait_for_everyone=lambda: None,
        )
        foundation.identity_anchor_regularizer = None
        foundation.dense_anchor_regularizer = None
        foundation.sapiens2_anchor_coordinator = None
        foundation._dense_teacher_manager = None
        foundation._dense_target_set = None
        return foundation

    def test_disabled_dense_config_constructs_no_manifest_or_teacher(self):
        foundation = self._foundation(SimpleNamespace(sapiens2_dense_anchor_enabled=False))
        with (
            patch("simpletuner.helpers.models.common.DenseTargetRequestBuilder") as builder,
            patch("simpletuner.helpers.models.common.Sapiens2DenseTeacherManager") as manager,
        ):
            ImageModelFoundation._init_dense_anchor_regularizer(foundation)

        builder.assert_not_called()
        manager.assert_not_called()
        self.assertIsNone(foundation.dense_anchor_regularizer)

    def test_enabled_dense_config_preflights_targets_and_joins_shared_coordinator(self):
        config = SimpleNamespace(
            sapiens2_dense_anchor_enabled=True,
            sapiens2_dense_anchor_tasks="pose,seg,normal,pointmap,matting",
            sapiens2_dense_target_cache_dir="/tmp/dense-cache",
            sapiens2_dense_every_n_steps=8,
            sapiens2_dense_decode_mode="tae",
        )
        foundation = self._foundation(config)
        manager = FakeDenseTeacherManager()
        request = DenseTargetRequest(
            sample_id="sample",
            source_fingerprint="source",
            dataset_fingerprint="dataset",
            transform={},
            image=torch.ones(1, 3, 2, 2),
            output_size=(2, 2),
            target_parameters={},
        )
        target_set = DenseTargetSet(
            targets_by_sample={"sample": {DenseTask.POSE: torch.ones(308, 2, 2)}},
            masks_by_sample={"sample": {DenseTask.POSE: torch.ones(1, 2, 2)}},
            cache_hit_rate=1.0,
            sample_count=1,
            target_count=1,
        )
        with (
            patch("simpletuner.helpers.models.common.Sapiens2DenseTeacherManager", return_value=manager),
            patch("simpletuner.helpers.models.common.DenseTargetRequestBuilder") as builder,
            patch("simpletuner.helpers.models.common.DenseTargetPreflight") as preflight,
        ):
            builder.return_value.build.return_value = (request,)
            preflight.return_value.prepare.return_value = target_set
            ImageModelFoundation._init_dense_anchor_regularizer(foundation)
            ImageModelFoundation._init_sapiens2_anchor_coordinator(foundation)

        self.assertIs(target_set, foundation._dense_target_set)
        self.assertEqual(DENSE_TASK_ORDER, foundation.dense_anchor_regularizer.tasks)

    def test_optimized_dense_config_caches_prefetches_and_sets_saved_tensor_budget(self):
        config = SimpleNamespace(
            sapiens2_dense_anchor_enabled=True,
            sapiens2_dense_anchor_tasks="seg,normal,pointmap",
            sapiens2_dense_teacher_cache="cpu",
            sapiens2_dense_prefetch_teachers=True,
            sapiens2_dense_saved_tensor_gpu_budget_mb=256,
            sapiens2_dense_compile=False,
        )
        foundation = self._foundation(config)
        target_set = DenseTargetSet({}, {}, 1.0, 1, 3)

        with (
            patch("simpletuner.helpers.models.common.Sapiens2DenseTeacherManager") as manager_class,
            patch("simpletuner.helpers.models.common.DenseTargetRequestBuilder") as builder,
            patch("simpletuner.helpers.models.common.DenseTargetPreflight") as preflight,
        ):
            builder.return_value.build.return_value = (object(),)
            preflight.return_value.prepare.return_value = target_set
            ImageModelFoundation._init_dense_anchor_regularizer(foundation)
            ImageModelFoundation._init_sapiens2_anchor_coordinator(foundation)

        manager_class.assert_called_once_with(
            cache_dir="~/.cache/huggingface/hub",
            precision="auto",
            cache_teachers=True,
            compile_teacher=False,
        )
        specs = tuple(
            foundation.dense_anchor_regularizer.asset_specs[task]
            for task in (DenseTask.SEG, DenseTask.NORMAL, DenseTask.POINTMAP)
        )
        manager_class.return_value.prefetch.assert_called_once_with(
            specs,
            device=torch.device("cpu"),
            local_files_only=False,
        )
        self.assertEqual(256, foundation.dense_anchor_regularizer.saved_tensor_gpu_budget_mb)
        self.assertEqual(8, foundation.dense_anchor_regularizer.every_n_steps)
        self.assertIsNotNone(foundation.sapiens2_anchor_coordinator)
        self.assertTrue(foundation.sapiens2_anchor_coordinator.enabled)


if __name__ == "__main__":
    unittest.main()
