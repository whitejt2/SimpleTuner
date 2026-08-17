import unittest
from types import SimpleNamespace

import torch

from simpletuner.helpers.training.dense_anchors import (
    DENSE_TASK_ADAPTERS,
    DENSE_TASK_ORDER,
    DenseTask,
    DenseTaskAdapter,
)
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


if __name__ == "__main__":
    unittest.main()
