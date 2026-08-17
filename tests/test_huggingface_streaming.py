import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from simpletuner.helpers.data_backend.huggingface import (
    HuggingfaceDatasetsBackend,
    StreamingManifestOfflineError,
    StreamingManifestResolutionError,
)


class FakeStreamingDataset:
    def __init__(self, rows, tracker=None):
        self.rows = list(rows)
        self.tracker = tracker if tracker is not None else {}

    def __len__(self):
        raise AssertionError("streaming source length must not be requested")

    def __getitem__(self, _index):
        raise AssertionError("streaming source must not use random indexing")

    def shuffle(self, *, seed, buffer_size):
        self.tracker.setdefault("shuffles", []).append((seed, buffer_size))
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return FakeStreamingDataset(rows, self.tracker)

    def __iter__(self):
        self.tracker["iterations"] = self.tracker.get("iterations", 0) + 1
        yield from self.rows


class FailingStreamingDataset(FakeStreamingDataset):
    def shuffle(self, *, seed, buffer_size):
        self.tracker.setdefault("shuffles", []).append((seed, buffer_size))
        return self

    def __iter__(self):
        self.tracker["iterations"] = self.tracker.get("iterations", 0) + 1
        raise OSError("transient stream failure")
        yield


def row(key, width=32, height=24, color=(1, 2, 3), caption="caption"):
    return {
        "id": key,
        "image": Image.new("RGB", (width, height), color=color),
        "text": caption,
    }


class HuggingfaceStreamingBackendTests(unittest.TestCase):
    def create_backend(self, directory, rows, *, tracker=None, filter_func=None, refresh="always", **overrides):
        tracker = tracker if tracker is not None else {}
        dataset = FakeStreamingDataset(rows, tracker)
        builder_info = SimpleNamespace(info=SimpleNamespace(splits={"train": object()}))
        values = {
            "accelerator": None,
            "id": "streaming-images",
            "dataset_name": "example/images",
            "dataset_config_name": "large",
            "split": "train",
            "revision": "0123456789abcdef",
            "image_column": "image",
            "cache_dir": str(directory),
            "streaming": True,
            "streaming_seed": 17,
            "streaming_manifest_path": str(Path(directory) / "manifest.json"),
            "streaming_manifest_sample_limit": 3,
            "streaming_manifest_refresh": refresh,
            "filter_func": filter_func,
            "auto_load": False,
        }
        values.update(overrides)
        with patch("datasets.load_dataset_builder", return_value=builder_info) as load_builder, patch(
            "datasets.load_dataset", return_value=dataset
        ) as load_dataset:
            backend = HuggingfaceDatasetsBackend(**values)
            backend.list_files()
        return backend, tracker, load_builder, load_dataset

    def test_list_len_exists_read_and_get_item_use_bounded_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, tracker, load_builder, load_dataset = self.create_backend(
                directory,
                [row("zero", 20, 10), row("one", 21, 11), row("two", 22, 12), row("three", 23, 13)],
            )
            listed = backend.list_files()
            files = listed[0][2]

            self.assertEqual(len(files), 3)
            self.assertEqual(len(backend), 3)
            self.assertTrue(all(len(Path(filepath).stem) == 64 for filepath in files))
            self.assertTrue(backend.exists(files[0]))
            self.assertFalse(backend.exists("missing.jpg"))
            self.assertIn(backend.get_dataset_item(0)["id"], {"zero", "one", "two", "three"})
            self.assertGreater(len(backend.read(files[0])), 0)
            self.assertIsInstance(backend.read_image(files[0]), Image.Image)
            self.assertGreaterEqual(tracker["iterations"], 4)

            load_builder.assert_called_once_with(
                "example/images",
                name="large",
                revision="0123456789abcdef",
                cache_dir=str(directory),
            )
            self.assertEqual(load_dataset.call_args.kwargs["name"], "large")
            self.assertEqual(load_dataset.call_args.kwargs["revision"], "0123456789abcdef")
            self.assertTrue(load_dataset.call_args.kwargs["streaming"])

    def test_batch_read_resolves_all_requested_rows_in_one_fresh_iterator(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, tracker, _, _ = self.create_backend(
                directory, [row("zero"), row("one"), row("two"), row("three")]
            )
            files = backend.list_files()[0][2]
            iterations_before = tracker["iterations"]

            available, images = backend.read_image_batch([files[2], files[0]])

            self.assertEqual(available, [files[2], files[0]])
            self.assertEqual(len(images), 2)
            self.assertTrue(all(isinstance(image, Image.Image) for image in images))
            self.assertEqual(tracker["iterations"] - iterations_before, 1)

            iterations_before = tracker["iterations"]
            resolved = backend.get_dataset_items([2, 0])
            self.assertEqual(set(resolved), {0, 2})
            self.assertEqual(tracker["iterations"] - iterations_before, 1)
            self.assertEqual(backend.get_virtual_path(2), files[2])
            self.assertEqual(backend.get_streaming_manifest().entries[2].entry_id, Path(files[2]).stem)

    def test_random_access_restarts_deterministic_iterator_without_shared_state(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, tracker, _, _ = self.create_backend(
                directory, [row("zero"), row("one"), row("two"), row("three")]
            )
            first = backend.get_dataset_item(2)["id"]
            second = backend.get_dataset_item(0)["id"]
            repeated = backend.get_dataset_item(2)["id"]

            self.assertEqual(first, repeated)
            self.assertNotEqual(first, second)
            self.assertGreaterEqual(tracker["iterations"], 4)

    def test_filter_and_bad_rows_are_applied_identically_during_build_and_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [
                row("keep-one"),
                row("drop"),
                {"id": "bad", "image": None, "text": "caption"},
                row("keep-two"),
                row("keep-three"),
            ]
            backend, _, _, _ = self.create_backend(
                directory,
                rows,
                filter_func=lambda item: item.get("id") != "drop",
            )

            resolved_ids = {backend.get_dataset_item(index)["id"] for index in range(len(backend))}

            self.assertEqual(resolved_ids, {"keep-one", "keep-two", "keep-three"})

    def test_source_revision_drift_is_detected_before_returning_wrong_row(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, _, _, _ = self.create_backend(
                directory, [row("zero"), row("one"), row("two"), row("three")]
            )
            backend._dataset = FakeStreamingDataset(
                [
                    row("zero", color=(9, 9, 9)),
                    row("one", color=(9, 9, 9)),
                    row("two", color=(9, 9, 9)),
                    row("three", color=(9, 9, 9)),
                ]
            )

            with self.assertRaisesRegex(StreamingManifestResolutionError, "identity drift"):
                backend.get_dataset_item(0)

    def test_resolution_retry_exhaustion_fails_loudly(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, _, _, _ = self.create_backend(
                directory, [row("zero"), row("one"), row("two"), row("three")]
            )
            tracker = {}
            backend._dataset = FailingStreamingDataset([], tracker)
            backend.streaming_resolution_retries = 2

            with self.assertRaisesRegex(StreamingManifestResolutionError, "after 3 attempts"):
                backend.get_dataset_item(0)
            self.assertEqual(tracker["iterations"], 3)

    def test_offline_reuse_reports_that_manifest_alone_cannot_supply_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, _, _, _ = self.create_backend(
                directory, [row("zero"), row("one"), row("two")]
            )
            representation = backend.get_instance_representation()
            with patch("datasets.load_dataset_builder", side_effect=ConnectionError("offline")):
                offline_backend = HuggingfaceDatasetsBackend.from_instance_representation(representation)
                with self.assertRaisesRegex(StreamingManifestOfflineError, "source dataset is unavailable"):
                    len(offline_backend)

    def test_instance_representation_round_trips_streaming_identity_and_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, _, _, _ = self.create_backend(
                directory, [row("zero"), row("one"), row("two")]
            )
            representation = backend.get_instance_representation()

            restored = HuggingfaceDatasetsBackend.from_instance_representation(representation)

            self.assertEqual(restored.dataset_config_name, "large")
            self.assertEqual(restored.streaming_seed, 17)
            self.assertEqual(restored.streaming_manifest_path, str(Path(directory) / "manifest.json"))
            self.assertEqual(restored.streaming_manifest_sample_limit, 3)
            self.assertEqual(restored.streaming_manifest_refresh, "always")

    def test_manifest_heartbeat_forwards_public_progress_to_scan_callback(self):
        backend = HuggingfaceDatasetsBackend(
            accelerator=None,
            id="streaming-images",
            dataset_name="example/images",
            streaming=True,
            streaming_manifest_sample_limit=3,
        )
        events = []
        backend.streaming_manifest_progress_callback = events.append

        backend._streaming_manifest_heartbeat(
            {
                "event": "progress",
                "accepted": 2,
                "consumed": 3,
                "skipped": 1,
                "elapsed": 5.0,
                "rate": 0.4,
                "sample_limit": 3,
                "time_limit_seconds": None,
            }
        )

        self.assertEqual(events[0]["accepted"], 2)
        self.assertNotIn("dataset_name", events[0])


if __name__ == "__main__":
    unittest.main()
