import json
import random
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from simpletuner.helpers.data_backend.huggingface_manifest import (
    STREAMING_MANIFEST_SCHEMA_VERSION,
    StreamingManifest,
    StreamingManifestBuilder,
    StreamingManifestCorruptionError,
    StreamingManifestError,
    StreamingManifestLockError,
    StreamingManifestSpec,
)


class FakeIterableDataset:
    def __init__(self, rows, tracker=None):
        self.rows = list(rows)
        self.tracker = tracker if tracker is not None else {}

    def __len__(self):
        raise AssertionError("bounded streaming must never call len() on the source")

    def shuffle(self, *, seed, buffer_size):
        self.tracker["shuffle"] = {"seed": seed, "buffer_size": buffer_size}
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return FakeIterableDataset(rows, self.tracker)

    def __iter__(self):
        self.tracker["iterations"] = self.tracker.get("iterations", 0) + 1
        yield from self.rows


class FakeAccelerator:
    def __init__(self, is_main_process):
        self.is_main_process = is_main_process
        self.barriers = 0

    def wait_for_everyone(self):
        self.barriers += 1


class AdvancingClock:
    def __init__(self, values):
        self.values = iter(values)
        self.last = 0.0

    def __call__(self):
        try:
            self.last = float(next(self.values))
        except StopIteration:
            pass
        return self.last


def image_row(key, width=32, height=24, caption="caption", **private_values):
    return {
        "id": key,
        "image": Image.new("RGB", (width, height), color=(1, 2, 3)),
        "text": caption,
        **private_values,
    }


class StreamingManifestTests(unittest.TestCase):
    def spec(self, **overrides):
        values = {
            "dataset_name": "example/private-images",
            "dataset_config_name": "large",
            "split": "train",
            "revision": "0123456789abcdef",
            "seed": 1729,
            "sample_limit": 3,
            "time_limit_seconds": None,
            "image_column": "image",
            "caption_columns": ("text",),
        }
        values.update(overrides)
        return StreamingManifestSpec(**values)

    def test_build_is_deterministic_bounded_and_never_calls_len(self):
        rows = [image_row(str(index), width=20 + index, height=10 + index) for index in range(8)]
        first_tracker = {}
        second_tracker = {}
        first = StreamingManifestBuilder(
            self.spec(), lambda _spec: FakeIterableDataset(rows, first_tracker)
        ).build_in_memory()
        second = StreamingManifestBuilder(
            self.spec(), lambda _spec: FakeIterableDataset(rows, second_tracker)
        ).build_in_memory()

        self.assertEqual(len(first.entries), 3)
        self.assertEqual(first.entries, second.entries)
        self.assertEqual(first.stop_reason, "sample_limit")
        self.assertEqual(first_tracker["shuffle"], {"seed": 1729, "buffer_size": 1000})
        self.assertEqual(first.spec_fingerprint, second.spec_fingerprint)

    def test_duplicate_stable_keys_are_preserved_with_unique_entry_ids(self):
        rows = [image_row("duplicate"), image_row("duplicate"), image_row("unique")]
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=3), lambda _spec: FakeIterableDataset(rows)
        ).build_in_memory()

        groups = {}
        for entry in manifest.entries:
            groups.setdefault(entry.row_key, []).append(entry)
        duplicate_entries = max(groups.values(), key=len)
        self.assertEqual(len({entry.entry_id for entry in manifest.entries}), 3)
        self.assertEqual([entry.duplicate_ordinal for entry in duplicate_entries], [0, 1])

    def test_bad_rows_are_skipped_until_exact_accepted_sample_bound(self):
        rows = [
            {"id": "bad", "image": None, "text": "missing"},
            image_row("one"),
            image_row("two"),
            image_row("three"),
            image_row("not-consumed"),
        ]
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=3, seed=0), lambda _spec: FakeIterableDataset(rows)
        ).build_in_memory()

        self.assertEqual(len(manifest.entries), 3)
        self.assertGreaterEqual(manifest.consumed_rows, 3)
        self.assertEqual(manifest.skipped_rows, 1)

    def test_time_bound_stops_without_materializing_remaining_stream(self):
        rows = [image_row(str(index)) for index in range(100)]
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=None, time_limit_seconds=2.0),
            lambda _spec: FakeIterableDataset(rows),
            clock=AdvancingClock([0, 0, 1, 2]),
        ).build_in_memory()

        self.assertEqual(len(manifest.entries), 2)
        self.assertEqual(manifest.stop_reason, "time_limit")
        self.assertLess(manifest.consumed_rows, 100)

    def test_source_exhaustion_is_a_complete_finite_manifest(self):
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=10), lambda _spec: FakeIterableDataset([image_row("only")])
        ).build_in_memory()

        self.assertEqual(len(manifest.entries), 1)
        self.assertEqual(manifest.stop_reason, "source_exhausted")
        self.assertTrue(manifest.complete)

    def test_source_without_stable_key_or_fingerprint_fails_preflight(self):
        class OpaqueImage:
            pass

        rows = [{"image": OpaqueImage(), "width": 32, "height": 24, "text": "caption"}]
        with self.assertRaisesRegex(StreamingManifestError, "stable row identity"):
            StreamingManifestBuilder(
                self.spec(sample_limit=1), lambda _spec: FakeIterableDataset(rows)
            ).build_in_memory()

    def test_stable_rows_with_deferred_image_decoding_keep_unknown_dimensions(self):
        class DeferredImage:
            pass

        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=1),
            lambda _spec: FakeIterableDataset(
                [{"id": "deferred", "image": DeferredImage(), "text": "caption"}]
            ),
        ).build_in_memory()

        self.assertEqual(len(manifest.entries), 1)
        self.assertEqual((manifest.entries[0].width, manifest.entries[0].height), (0, 0))
        self.assertEqual(StreamingManifest.from_dict(manifest.to_dict()), manifest)

    def test_numpy_hwc_and_torch_chw_dimensions_are_interpreted_correctly(self):
        rows = [
            {"id": "hwc", "image": np.zeros((12, 18, 3), dtype=np.uint8), "text": "caption"},
            {"id": "chw", "image": torch.zeros(3, 15, 21), "text": "caption"},
        ]
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=2), lambda _spec: FakeIterableDataset(rows)
        ).build_in_memory()

        self.assertEqual({(entry.width, entry.height) for entry in manifest.entries}, {(18, 12), (21, 15)})

    def test_schema_identity_and_entries_contain_only_safe_metadata(self):
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=1),
            lambda _spec: FakeIterableDataset(
                [
                    image_row(
                        "row-1",
                        width=41,
                        height=29,
                        token="hf_secret_should_not_leak",
                        path="secret-local-path-marker/image.png",
                    )
                ]
            ),
        ).build_in_memory()
        payload = manifest.to_dict()
        rendered = json.dumps(payload, sort_keys=True)

        self.assertEqual(payload["schema_version"], STREAMING_MANIFEST_SCHEMA_VERSION)
        self.assertEqual(payload["spec"]["dataset_name"], "example/private-images")
        self.assertEqual(payload["spec"]["dataset_config_name"], "large")
        self.assertEqual(payload["spec"]["split"], "train")
        self.assertEqual(payload["spec"]["revision"], "0123456789abcdef")
        self.assertEqual((manifest.entries[0].width, manifest.entries[0].height), (41, 29))
        self.assertTrue(manifest.entries[0].caption_present)
        self.assertNotIn("hf_secret_should_not_leak", rendered)
        self.assertNotIn("secret-local-path-marker", rendered)
        self.assertNotIn("image_bytes", rendered)

    def test_atomic_write_load_and_checksum_corruption_rejection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            manifest = StreamingManifestBuilder(
                self.spec(sample_limit=2),
                lambda _spec: FakeIterableDataset([image_row("one"), image_row("two")]),
            ).build(destination)

            loaded = StreamingManifest.load(destination)
            self.assertEqual(loaded, manifest)
            self.assertEqual(destination.stat().st_mode & 0o777, 0o600)
            self.assertEqual(list(destination.parent.glob("*.tmp")), [])

            payload = json.loads(destination.read_text(encoding="utf-8"))
            payload["entries"][0]["width"] += 1
            destination.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(StreamingManifestCorruptionError, "checksum"):
                StreamingManifest.load(destination)

    def test_invalid_json_and_schema_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            destination.write_text("not-json", encoding="utf-8")
            with self.assertRaises(StreamingManifestCorruptionError):
                StreamingManifest.load(destination)

            destination.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
            with self.assertRaisesRegex(StreamingManifestCorruptionError, "schema"):
                StreamingManifest.load(destination)

    def test_structurally_invalid_entries_are_rejected_even_with_valid_checksum(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            manifest = StreamingManifestBuilder(
                self.spec(sample_limit=2),
                lambda _spec: FakeIterableDataset([image_row("one"), image_row("two")]),
            ).build_in_memory()
            malformed = replace(
                manifest,
                entries=(manifest.entries[0], manifest.entries[0]),
                manifest_checksum="",
            ).with_checksum()
            malformed.write_atomic(destination)

            with self.assertRaisesRegex(StreamingManifestCorruptionError, "duplicate entry"):
                StreamingManifest.load(destination)

    def test_interrupted_build_removes_temp_and_does_not_replace_destination(self):
        class BrokenRows:
            def shuffle(self, **_kwargs):
                return self

            def __iter__(self):
                yield image_row("one")
                raise RuntimeError("stream interrupted")

        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            destination.write_text("previous", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "stream interrupted"):
                StreamingManifestBuilder(self.spec(sample_limit=3), lambda _spec: BrokenRows()).build(destination)

            self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(destination.parent.glob("*.tmp")), [])

    def test_lock_contention_fails_without_touching_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            lock_path = destination.with_suffix(destination.suffix + ".lock")
            lock_path.write_text("busy", encoding="utf-8")

            with self.assertRaises(StreamingManifestLockError):
                StreamingManifestBuilder(
                    self.spec(sample_limit=1), lambda _spec: FakeIterableDataset([image_row("one")])
                ).build(destination)
            self.assertFalse(destination.exists())

    def test_reuse_and_refresh_are_driven_by_exact_spec_identity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            calls = []

            def factory(spec):
                calls.append(spec.spec_fingerprint())
                return FakeIterableDataset([image_row("one"), image_row("two"), image_row("three")])

            first = StreamingManifestBuilder(self.spec(sample_limit=2), factory).build_or_load(
                destination, refresh="if-stale"
            )
            reused = StreamingManifestBuilder(self.spec(sample_limit=2), factory).build_or_load(
                destination, refresh="reuse"
            )
            refreshed = StreamingManifestBuilder(self.spec(sample_limit=3), factory).build_or_load(
                destination, refresh="if-stale"
            )

            self.assertEqual(first, reused)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(refreshed.entries), 3)

    def test_reuse_rejects_missing_or_stale_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            builder = StreamingManifestBuilder(
                self.spec(sample_limit=None, time_limit_seconds=None),
                lambda _spec: self.fail("reuse must not open the source"),
            )
            with self.assertRaisesRegex(FileNotFoundError, "reusable streaming manifest"):
                builder.build_or_load(destination, refresh="reuse")

    def test_non_main_rank_waits_and_loads_rank_zero_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "manifest.json"
            main_accelerator = FakeAccelerator(True)
            worker_accelerator = FakeAccelerator(False)
            main = StreamingManifestBuilder(
                self.spec(sample_limit=1),
                lambda _spec: FakeIterableDataset([image_row("one")]),
                accelerator=main_accelerator,
            ).build_distributed(destination, refresh="always")
            worker = StreamingManifestBuilder(
                self.spec(sample_limit=1),
                lambda _spec: self.fail("non-main rank must not build"),
                accelerator=worker_accelerator,
            ).build_distributed(destination, refresh="reuse")

            self.assertEqual(worker, main)
            self.assertEqual(main_accelerator.barriers, 1)
            self.assertEqual(worker_accelerator.barriers, 1)

    def test_heartbeat_reports_progress_rate_elapsed_and_bounds(self):
        events = []
        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=3, time_limit_seconds=120),
            lambda _spec: FakeIterableDataset([image_row("one"), image_row("two"), image_row("three")]),
            clock=AdvancingClock([0, 0, 31, 62, 63]),
            heartbeat=events.append,
        ).build_in_memory()

        self.assertEqual(len(manifest.entries), 3)
        periodic = [event for event in events if event["event"] == "progress"]
        self.assertGreaterEqual(len(periodic), 2)
        for event in periodic:
            self.assertIn("rate", event)
            self.assertIn("elapsed", event)
            self.assertEqual(event["sample_limit"], 3)
            self.assertEqual(event["time_limit_seconds"], 120)

    def test_heartbeat_continues_while_source_blocks_between_rows(self):
        class SlowRows:
            def shuffle(self, **_kwargs):
                return self

            def __iter__(self):
                time.sleep(0.045)
                yield image_row("one")

        events = []
        StreamingManifestBuilder(
            self.spec(sample_limit=1),
            lambda _spec: SlowRows(),
            heartbeat=events.append,
            heartbeat_interval_seconds=0.01,
        ).build_in_memory()

        self.assertGreaterEqual(len([event for event in events if event["event"] == "progress"]), 2)

    def test_heartbeat_callback_failure_does_not_abort_manifest_build(self):
        def broken_heartbeat(_event):
            raise RuntimeError("webhook unavailable")

        manifest = StreamingManifestBuilder(
            self.spec(sample_limit=1),
            lambda _spec: FakeIterableDataset([image_row("one")]),
            heartbeat=broken_heartbeat,
        ).build_in_memory()

        self.assertEqual(len(manifest.entries), 1)


if __name__ == "__main__":
    unittest.main()
