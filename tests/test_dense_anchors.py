import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from simpletuner.helpers.training.dense_anchors import (
    DENSE_TASK_ADAPTERS,
    DENSE_TASK_ORDER,
    DenseTask,
    DenseTaskAdapter,
    DenseTargetPreflight,
    DenseTargetRequest,
    Sapiens2DensePreprocessSpec,
    Sapiens2DenseTeacherManager,
)
from simpletuner.helpers.training.auxiliary_cache import AtomicTensorCache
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
            self.assertEqual(5, accelerator.barriers)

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

    def test_manager_requires_unload_before_switching_tasks(self):
        loaded = []
        cleared = []

        def load_processor(repo_id, **kwargs):
            del kwargs
            task = repo_id.removeprefix("facebook/sapiens2-").removesuffix("-1b")
            return self._processor(task)

        def load_model(repo_id, **kwargs):
            loaded.append((repo_id, kwargs["revision"], kwargs["dtype"]))
            return torch.nn.Conv2d(3, 3, 1)

        with tempfile.TemporaryDirectory() as directory:
            manager = Sapiens2DenseTeacherManager(
                cache_dir=directory,
                model_loader=load_model,
                processor_loader=load_processor,
                cache_clearer=lambda: cleared.append(True),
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
        self.assertEqual([True, True], cleared)
        self.assertIsNone(manager.teacher)


if __name__ == "__main__":
    unittest.main()
