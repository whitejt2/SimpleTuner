import unittest
from pathlib import Path
from threading import Semaphore
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simpletuner.helpers.data_backend.dataset_types import DatasetType
from simpletuner.helpers.metadata.backends.huggingface import HuggingfaceMetadataBackend


class _DummyDataBackend:
    def __init__(self, item):
        self.item = item
        self.id = "test-backend"

    def _get_index_from_path(self, path):
        return 0

    def get_dataset_item(self, index):
        return self.item


class _MinimalHuggingfaceMetadataBackend(HuggingfaceMetadataBackend):
    """Collect just enough state to exercise _process_for_bucket without side effects."""

    def __init__(self, data_backend):
        self.data_backend = data_backend
        self.video_column = "video"
        self.minimum_num_frames = None
        self.maximum_num_frames = None
        self.minimum_image_size = None
        self.dataset_type = "video"
        self.bucket_report = None
        self.aspect_ratio_bucket_indices = {}
        self.quality_filter = None
        self.quality_column = "quality_assessment"
        self.bbox_column = None
        self.id = data_backend.id

    def _get_video_metadata_from_item(self, item):
        return item["metadata"]


def _manifest_entry(character, width, height):
    return SimpleNamespace(
        entry_id=character * 64,
        width=width,
        height=height,
        source_row_index=0,
    )


class _StreamingDataBackend:
    def __init__(self, manifest, probe_items=None, storage=None):
        self.id = "streaming-backend"
        self.streaming = True
        self.file_extension = "jpg"
        self.image_column = "image"
        self.manifest = manifest
        self.probe_items = probe_items or {}
        self.storage = storage if storage is not None else {}
        self.probed = []
        self.batch_probes = []

    def get_streaming_manifest(self):
        return self.manifest

    def get_virtual_path(self, index):
        return f"{self.manifest.entries[index].entry_id}.jpg"

    def get_dataset_item(self, index):
        self.probed.append(index)
        return self.probe_items[index]

    def get_dataset_items(self, indices):
        self.batch_probes.append(list(indices))
        return {index: self.probe_items[index] for index in indices}

    def exists(self, filepath):
        return str(filepath) in self.storage

    def read(self, filepath):
        return self.storage.get(str(filepath))

    def write(self, filepath, data):
        self.storage[str(filepath)] = data


class _StreamingMetadataBackend(HuggingfaceMetadataBackend):
    def __init__(self, data_backend, *, batch_size=1, repeats=0, minimum_image_size=None):
        self.id = data_backend.id
        self.data_backend = data_backend
        self.dataset_type = DatasetType.IMAGE
        self.batch_size = batch_size
        self.repeats = repeats
        self.minimum_image_size = minimum_image_size
        self.minimum_aspect_ratio = None
        self.maximum_aspect_ratio = None
        self.resolution = 1024.0
        self.resolution_type = "pixel_area"
        self.dataset_config = {"dataset_type": "image"}
        self.cache_file = Path("buckets.json")
        self.metadata_file = Path("metadata.json")
        self.aspect_ratio_bucket_indices = {}
        self.image_metadata = {}
        self.image_metadata_loaded = False
        self.metadata_semaphor = Semaphore()
        self.filtering_statistics = None
        self.bucket_report = None
        self.read_only = False
        self.config = {}
        self.max_num_samples = None
        self.metadata_update_interval = 3600
        self.delete_problematic_images = False
        self.delete_unwanted_images = False
        self.quality_filter = None
        self.quality_column = "quality_assessment"
        self.caption_column = "text"
        self.fallback_caption_column = None
        self.width_column = None
        self.height_column = None
        self.num_frames_column = None
        self.fps_column = None
        self.composite_config = {}
        self.file_extension = "jpg"
        self.accelerator = None
        self._streaming_cache_stale = False

    def meets_resolution_requirements(self, image_path=None, image=None, image_metadata=None):
        if self.minimum_image_size is None:
            return True
        width, height = image_metadata["original_size"]
        return min(width, height) >= self.minimum_image_size

    def _enforce_min_bucket_size(self):
        # The base implementation also checks on-disk images, which do not exist for virtual HF paths.
        for bucket in list(self.aspect_ratio_bucket_indices):
            if len(self.aspect_ratio_bucket_indices[bucket]) * (self.repeats + 1) < self.batch_size:
                del self.aspect_ratio_bucket_indices[bucket]


def _manifest(entries, fingerprint="f" * 64, checksum="c" * 64):
    return SimpleNamespace(
        schema_version=1,
        spec_fingerprint=fingerprint,
        manifest_checksum=checksum,
        entries=tuple(entries),
    )


def _prepared_training_sample(*, image_metadata, **_kwargs):
    width, height = image_metadata["original_size"]
    prepared = SimpleNamespace(
        aspect_ratio=width / height,
        intermediary_size=(width, height),
        crop_coordinates=(0, 0),
        target_size=(width, height),
    )
    return SimpleNamespace(prepare=lambda: prepared)


class HuggingfaceMetadataBackendTests(unittest.TestCase):
    @patch("simpletuner.helpers.metadata.backends.huggingface.TrainingSample")
    def test_video_without_maximum_num_frames_is_not_flagged_as_too_many(self, mock_training_sample):
        prepared = SimpleNamespace(
            aspect_ratio=1.0,
            intermediary_size=(1, 1),
            crop_coordinates=(0, 0),
            target_size=(1, 1),
        )
        mock_training_sample.return_value.prepare.return_value = prepared

        item = {"video": object(), "metadata": {"original_size": (640, 480), "num_frames": 5}}
        backend = _MinimalHuggingfaceMetadataBackend(_DummyDataBackend(item))

        statistics = {"skipped": {"too_many_frames": 0}}
        aspect_ratio_buckets = backend._process_for_bucket("0.mp4", {}, statistics=statistics)

        self.assertIn("1.0", aspect_ratio_buckets)
        self.assertEqual(aspect_ratio_buckets["1.0"], ["0.mp4"])
        self.assertEqual(statistics["skipped"]["too_many_frames"], 0)

    @patch(
        "simpletuner.helpers.metadata.backends.huggingface.TrainingSample",
        side_effect=_prepared_training_sample,
    )
    def test_streaming_manifest_dimensions_build_deterministic_buckets_without_source_reads(self, _mock_sample):
        manifest = _manifest(
            [
                _manifest_entry("a", 1024, 512),
                _manifest_entry("b", 512, 512),
                _manifest_entry("c", 2048, 1024),
            ]
        )
        data_backend = _StreamingDataBackend(manifest)
        backend = _StreamingMetadataBackend(data_backend)
        progress = Mock()

        backend.compute_aspect_ratio_bucket_indices(progress_callback=progress)

        self.assertEqual(
            backend.aspect_ratio_bucket_indices,
            {
                1.0: [f"{'b' * 64}.jpg"],
                2.0: [f"{'a' * 64}.jpg", f"{'c' * 64}.jpg"],
            },
        )
        self.assertEqual(data_backend.probed, [])
        self.assertEqual(progress.call_args_list[-1].args, (3, 3))

    @patch(
        "simpletuner.helpers.metadata.backends.huggingface.TrainingSample",
        side_effect=_prepared_training_sample,
    )
    def test_streaming_buckets_apply_minimum_size_and_repeats(self, _mock_sample):
        manifest = _manifest(
            [
                _manifest_entry("a", 1024, 1024),
                _manifest_entry("b", 768, 768),
                _manifest_entry("c", 256, 256),
            ]
        )
        backend = _StreamingMetadataBackend(
            _StreamingDataBackend(manifest), batch_size=3, repeats=1, minimum_image_size=512
        )

        backend.compute_aspect_ratio_bucket_indices()

        self.assertEqual(len(backend.aspect_ratio_bucket_indices[1.0]), 2)
        self.assertEqual(len(backend), 2)
        self.assertEqual(backend.filtering_statistics["skipped"]["too_small"], 1)

    @patch(
        "simpletuner.helpers.metadata.backends.huggingface.TrainingSample",
        side_effect=_prepared_training_sample,
    )
    def test_missing_manifest_dimensions_use_one_bounded_probe(self, _mock_sample):
        manifest = _manifest([_manifest_entry("a", 0, 0)])
        data_backend = _StreamingDataBackend(
            manifest,
            probe_items={0: {"image": SimpleNamespace(size=(640, 320))}},
        )
        backend = _StreamingMetadataBackend(data_backend)

        backend.compute_aspect_ratio_bucket_indices()

        self.assertEqual(data_backend.probed, [0])
        self.assertEqual(backend.aspect_ratio_bucket_indices, {2.0: [f"{'a' * 64}.jpg"]})

    @patch(
        "simpletuner.helpers.metadata.backends.huggingface.TrainingSample",
        side_effect=_prepared_training_sample,
    )
    def test_streaming_cache_resumes_only_for_exact_manifest_identity_across_ranks(self, _mock_sample):
        shared_storage = {}
        first_manifest = _manifest([_manifest_entry("a", 640, 320)])
        rank_zero_data = _StreamingDataBackend(first_manifest, storage=shared_storage)
        rank_zero = _StreamingMetadataBackend(rank_zero_data)
        rank_zero.compute_aspect_ratio_bucket_indices()

        rank_one_data = _StreamingDataBackend(first_manifest, storage=shared_storage)
        rank_one = _StreamingMetadataBackend(rank_one_data)
        rank_one.reload_cache()
        rank_one.load_image_metadata()

        self.assertEqual(rank_one.aspect_ratio_bucket_indices, rank_zero.aspect_ratio_bucket_indices)
        self.assertEqual(set(rank_one.image_metadata), set(rank_zero.image_metadata))
        self.assertEqual(
            next(iter(rank_one.image_metadata.values()))["aspect_ratio"],
            next(iter(rank_zero.image_metadata.values()))["aspect_ratio"],
        )

        changed_manifest = _manifest(
            [_manifest_entry("b", 320, 640)],
            checksum="d" * 64,
        )
        changed = _StreamingMetadataBackend(_StreamingDataBackend(changed_manifest, storage=shared_storage))
        changed.reload_cache()
        changed.load_image_metadata()

        self.assertEqual(changed.aspect_ratio_bucket_indices, {})
        self.assertEqual(changed.image_metadata, {})
        self.assertTrue(changed._streaming_cache_stale)

        # Metadata must carry its own identity too: a missing bucket cache cannot
        # make stale metadata from another manifest look reusable.
        shared_storage.pop("buckets.json")
        metadata_only = _StreamingMetadataBackend(
            _StreamingDataBackend(changed_manifest, storage=shared_storage)
        )
        metadata_only.load_image_metadata()
        self.assertEqual(metadata_only.image_metadata, {})

    def test_streaming_captions_use_stable_paths_and_one_bounded_resolution_pass(self):
        manifest = _manifest([_manifest_entry("a", 640, 320), _manifest_entry("b", 320, 640)])
        data_backend = _StreamingDataBackend(
            manifest,
            probe_items={
                0: {"text": "first caption"},
                1: {"text": "second caption"},
            },
        )
        backend = _StreamingMetadataBackend(data_backend)

        captions = backend._extract_captions_to_dict()

        self.assertEqual(
            captions,
            {
                f"{'a' * 64}.jpg": "first caption",
                f"{'b' * 64}.jpg": "second caption",
            },
        )
        self.assertEqual(data_backend.batch_probes, [[0, 1]])
        self.assertEqual(data_backend.probed, [])


if __name__ == "__main__":
    unittest.main()
