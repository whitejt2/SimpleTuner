import os
import tempfile
import time
import unittest
from pathlib import Path

import torch

from simpletuner.helpers.training.auxiliary_cache import (
    AuxiliaryCacheKey,
    AtomicTensorCache,
    CacheCorruptionError,
)
from simpletuner.helpers.training.identity_anchor import IdentityAnchor, IdentityTargetRequest
from simpletuner.helpers.training.sapiens2 import Sapiens2AssetSpec, Sapiens2PreprocessSpec


class FakeTeacher:
    def __init__(self):
        self.asset = Sapiens2AssetSpec()
        self.preprocess_spec = Sapiens2PreprocessSpec()
        self.calls = 0

    def features(self, images):
        self.calls += 1
        return images.mean(dim=(-2, -1)).unsqueeze(1)


class FakeAccelerator:
    def __init__(self, is_main_process):
        self.is_main_process = is_main_process
        self.barriers = 0

    def wait_for_everyone(self):
        self.barriers += 1


def make_key(**overrides):
    values = {
        "source_fingerprint": "source-sha256",
        "transform": {"crop": [0, 0, 512, 512], "resize": [1024, 768]},
        "teacher_repo": "facebook/sapiens2-pretrain-1b",
        "teacher_revision": "1" * 40,
        "feature_layer": "last_hidden_state",
        "schema_version": 1,
    }
    values.update(overrides)
    return AuxiliaryCacheKey(**values)


class AuxiliaryCacheKeyTests(unittest.TestCase):
    def test_digest_is_deterministic_and_contains_every_identity_component(self):
        base = make_key()
        self.assertEqual(base.digest, make_key().digest)
        self.assertEqual(
            {
                "feature_layer",
                "schema_version",
                "source_fingerprint",
                "teacher_repo",
                "teacher_revision",
                "transform",
            },
            set(base.payload),
        )

        variants = (
            {"source_fingerprint": "other-source"},
            {"transform": {"crop": [1, 0, 512, 512], "resize": [1024, 768]}},
            {"teacher_repo": "other/repo"},
            {"teacher_revision": "2" * 40},
            {"feature_layer": "stage39"},
            {"schema_version": 2},
        )
        for changed in variants:
            with self.subTest(changed=changed):
                self.assertNotEqual(base.digest, make_key(**changed).digest)

    def test_rejects_non_serializable_transform(self):
        with self.assertRaisesRegex(ValueError, "JSON"):
            make_key(transform={"crop": object()})


class AtomicTensorCacheTests(unittest.TestCase):
    def test_write_uses_adjacent_temp_and_atomic_replace_then_loads_detached(self):
        with tempfile.TemporaryDirectory() as directory:
            key = make_key()
            target = torch.arange(12, dtype=torch.float32, requires_grad=True).reshape(3, 4)
            calls = []

            def recording_replace(source, destination):
                calls.append((Path(source), Path(destination)))
                os.replace(source, destination)

            cache = AtomicTensorCache(directory, replacer=recording_replace)
            path = cache.write(key, target)

            self.assertEqual(1, len(calls))
            self.assertEqual(path.parent, calls[0][0].parent)
            self.assertEqual(path, calls[0][1])
            self.assertFalse(calls[0][0].exists())
            loaded = cache.read(key)
            torch.testing.assert_close(target.detach(), loaded)
            self.assertFalse(loaded.requires_grad)

    def test_interrupted_write_removes_its_temporary_file(self):
        written_temp_paths = []

        def interrupted_writer(_tensors, filename, metadata):
            del metadata
            temp_path = Path(filename)
            temp_path.write_bytes(b"partial")
            written_temp_paths.append(temp_path)
            raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as directory:
            cache = AtomicTensorCache(directory, tensor_writer=interrupted_writer)
            key = make_key()
            with self.assertRaisesRegex(OSError, "interrupted"):
                cache.write(key, torch.ones(2))

            self.assertFalse(cache.path_for(key).exists())
            self.assertEqual(1, len(written_temp_paths))
            self.assertFalse(written_temp_paths[0].exists())

    def test_corruption_is_detected_even_when_tensor_file_header_survives(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AtomicTensorCache(directory)
            key = make_key()
            path = cache.write(key, torch.arange(128, dtype=torch.float32))
            data = bytearray(path.read_bytes())
            data[-1] ^= 0x01
            path.write_bytes(data)

            with self.assertRaisesRegex(CacheCorruptionError, "checksum"):
                cache.read(key)

    def test_truncated_file_is_reported_as_corrupt(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = AtomicTensorCache(directory)
            key = make_key()
            path = cache.path_for(key)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not a tensor cache")

            with self.assertRaises(CacheCorruptionError):
                cache.read(key)

    def test_missing_entry_returns_none(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(AtomicTensorCache(directory).read(make_key()))


class IdentityAnchorTests(unittest.TestCase):
    def _request(self, fingerprint="source-a", value=1.0):
        return IdentityTargetRequest(
            source_fingerprint=fingerprint,
            transform={"crop": [0, 0, 64, 64], "resize": [1024, 768]},
            image=torch.full((1, 3, 4, 4), value, requires_grad=True),
        )

    def test_rank_zero_produces_only_missing_targets_then_all_ranks_barrier(self):
        teacher = FakeTeacher()
        accelerator = FakeAccelerator(is_main_process=True)
        with tempfile.TemporaryDirectory() as directory:
            anchor = IdentityAnchor(
                cache=AtomicTensorCache(directory),
                teacher=teacher,
                accelerator=accelerator,
            )
            cached_request = self._request("cached", 2.0)
            missing_request = self._request("missing", 3.0)
            anchor.cache.write(anchor.cache_key(cached_request), torch.tensor([[[-1.0]]]))

            targets = anchor.prepare_targets([cached_request, missing_request])

        self.assertEqual(1, teacher.calls)
        self.assertEqual(1, accelerator.barriers)
        self.assertEqual(2, len(targets))
        self.assertTrue(all(not target.requires_grad for target in targets.values()))

    def test_nonzero_rank_never_runs_teacher_and_reads_after_barrier(self):
        teacher = FakeTeacher()
        accelerator = FakeAccelerator(is_main_process=False)
        request = self._request()
        with tempfile.TemporaryDirectory() as directory:
            anchor = IdentityAnchor(
                cache=AtomicTensorCache(directory),
                teacher=teacher,
                accelerator=accelerator,
            )
            anchor.cache.write(anchor.cache_key(request), torch.tensor([[[4.0]]]))
            targets = anchor.prepare_targets([request])

        self.assertEqual(0, teacher.calls)
        self.assertEqual(1, accelerator.barriers)
        self.assertEqual(4.0, targets[anchor.cache_key(request).digest].item())

    def test_missing_target_after_distributed_barrier_fails_loudly(self):
        accelerator = FakeAccelerator(is_main_process=False)
        with tempfile.TemporaryDirectory() as directory:
            anchor = IdentityAnchor(
                cache=AtomicTensorCache(directory),
                teacher=FakeTeacher(),
                accelerator=accelerator,
            )
            with self.assertRaisesRegex(RuntimeError, "missing cached identity target"):
                anchor.prepare_targets([self._request()])

    def test_cache_key_uses_teacher_repo_revision_feature_layer_and_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            anchor = IdentityAnchor(
                cache=AtomicTensorCache(directory),
                teacher=FakeTeacher(),
                feature_layer="stage40",
            )
            key = anchor.cache_key(self._request())

        self.assertEqual("facebook/sapiens2-pretrain-1b", key.teacher_repo)
        self.assertEqual(Sapiens2AssetSpec().revision, key.teacher_revision)
        self.assertEqual("stage40", key.feature_layer)
        self.assertEqual([1024, 768], key.transform["resize"])

    def test_progress_heartbeat_reports_count_rate_eta_at_requested_interval(self):
        events = []
        teacher = FakeTeacher()

        def slow_features(images):
            time.sleep(0.035)
            return images.mean(dim=(-2, -1)).unsqueeze(1)

        teacher.features = slow_features
        with tempfile.TemporaryDirectory() as directory:
            anchor = IdentityAnchor(
                cache=AtomicTensorCache(directory),
                teacher=teacher,
                heartbeat_callback=events.append,
                heartbeat_interval=0.01,
            )
            anchor.prepare_targets([self._request("a"), self._request("b")])

        periodic = [event for event in events if event["current"] > 0]
        self.assertGreaterEqual(len(events), 5)
        self.assertTrue(periodic)
        self.assertTrue(all(event["total"] == 2 for event in events))
        self.assertTrue(all(event["rate"] >= 0 for event in events))
        self.assertTrue(all(event["eta_seconds"] >= 0 for event in events))
        self.assertEqual(2, events[-1]["current"])
        self.assertEqual(0.0, events[-1]["cache_hit_rate"])


if __name__ == "__main__":
    unittest.main()
