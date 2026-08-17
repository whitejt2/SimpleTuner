import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from simpletuner.helpers.training.wandb_artifacts import (
    ArtifactUploadError,
    ArtifactUploadManager,
    CheckpointSnapshot,
    CommittedArtifactReceipt,
    IncompleteCheckpointError,
    VerifiedCheckpointRetirement,
    WandbCheckpointUploader,
)
from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager


def create_checkpoint(root: Path, step: int, *, complete: bool = True) -> Path:
    checkpoint = root / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "training_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
    (checkpoint / "adapter_model.safetensors").write_bytes(f"weights-{step}".encode("utf-8"))
    manager = CheckpointManager(str(root))
    manager.write_manifest(str(checkpoint), metadata={"model_family": "krea2"})
    if complete:
        manager.write_guard(str(checkpoint))
    return checkpoint


class FakeArtifact:
    def __init__(self, name, type, metadata):
        self.name = name
        self.type = type
        self.metadata = metadata
        self.directories = []
        self.files = []

    def add_dir(self, path, name=None, policy="mutable"):
        self.directories.append(
            {"path": path, "name": name, "policy": policy, "exists": Path(path).exists()}
        )

    def add_file(self, path, name=None, policy="mutable"):
        self.files.append(
            {
                "path": path,
                "name": name,
                "policy": policy,
                "exists": Path(path).exists(),
                "contents": Path(path).read_text(encoding="utf-8"),
            }
        )


class FakeWandb:
    def __init__(self):
        self.artifacts = []

    def Artifact(self, name, type, metadata=None):
        artifact = FakeArtifact(name, type, metadata or {})
        self.artifacts.append(artifact)
        return artifact


class WandbArtifactTests(unittest.TestCase):
    def test_checkpoint_snapshot_requires_guard_and_captures_stable_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            incomplete = create_checkpoint(root, 1, complete=False)
            with self.assertRaises(IncompleteCheckpointError):
                CheckpointSnapshot.capture(incomplete)

            checkpoint = create_checkpoint(root, 2)
            snapshot = CheckpointSnapshot.capture(checkpoint)

            self.assertEqual(snapshot.step, 2)
            self.assertEqual(snapshot.checkpoint_name, "checkpoint-2")
            self.assertEqual(
                {entry.relative_path for entry in snapshot.files},
                {"adapter_model.safetensors", "checkpoint_manifest.json", "training_state.json"},
            )
            self.assertTrue(snapshot.verify())
            (checkpoint / "adapter_model.safetensors").write_bytes(b"changed")
            self.assertFalse(snapshot.verify())

    def test_snapshot_rejects_temporary_or_manifestless_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            temporary = root / "checkpoint-3-tmp"
            temporary.mkdir()
            (temporary / ".guard").write_text("complete\n", encoding="utf-8")
            with self.assertRaises(IncompleteCheckpointError):
                CheckpointSnapshot.capture(temporary)

            missing_manifest = root / "checkpoint-4"
            missing_manifest.mkdir()
            (missing_manifest / ".guard").write_text("complete\n", encoding="utf-8")
            with self.assertRaises(IncompleteCheckpointError):
                CheckpointSnapshot.capture(missing_manifest)

    def test_non_owner_never_starts_or_submits_uploads(self):
        upload = MagicMock()
        manager = ArtifactUploadManager(upload, is_main_process=False)
        try:
            self.assertIsNone(manager.submit("/does/not/matter"))
            self.assertEqual(manager.status, "non_owner")
            upload.assert_not_called()
        finally:
            manager.close()

    def test_submit_is_nonblocking_while_worker_uploads(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = create_checkpoint(Path(directory), 5)
            started = threading.Event()
            release = threading.Event()

            def upload(_snapshot):
                started.set()
                release.wait(timeout=5)
                return "uploaded"

            manager = ArtifactUploadManager(upload, is_main_process=True, queue_size=2)
            try:
                before = time.monotonic()
                job_id = manager.submit(checkpoint)
                elapsed = time.monotonic() - before
                self.assertIsNotNone(job_id)
                self.assertLess(elapsed, 0.25)
                self.assertTrue(started.wait(timeout=2))
                self.assertEqual(manager.poll(job_id, raise_errors=False).status, "uploading")
            finally:
                release.set()
                manager.close(drain=True)

    def test_bounded_queue_reports_backpressure_without_deleting_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = [create_checkpoint(root, step) for step in (10, 11, 12)]
            started = threading.Event()
            release = threading.Event()

            def upload(_snapshot):
                started.set()
                release.wait(timeout=5)

            manager = ArtifactUploadManager(upload, is_main_process=True, queue_size=1)
            try:
                self.assertIsNotNone(manager.submit(checkpoints[0]))
                self.assertTrue(started.wait(timeout=2))
                self.assertIsNotNone(manager.submit(checkpoints[1]))
                self.assertIsNone(manager.submit(checkpoints[2]))
                self.assertEqual(manager.last_error, "checkpoint artifact queue is full")
                self.assertTrue(all(path.exists() for path in checkpoints))
            finally:
                release.set()
                manager.close(drain=True)

    def test_retry_then_success_records_attempts_and_result(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = create_checkpoint(Path(directory), 20)
            attempts = []

            def upload(snapshot):
                attempts.append(snapshot.checkpoint_name)
                if len(attempts) < 3:
                    raise OSError("temporary network error")
                return "artifact:v3"

            manager = ArtifactUploadManager(
                upload,
                is_main_process=True,
                retries=2,
                retry_delay_seconds=0,
            )
            job_id = manager.submit(checkpoint)
            manager.close(drain=True)
            status = manager.poll(job_id)

            self.assertEqual(status.status, "succeeded")
            self.assertEqual(status.attempts, 3)
            self.assertEqual(status.result, "artifact:v3")

    def test_failed_upload_is_surfaced_and_local_checkpoint_is_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = create_checkpoint(Path(directory), 30)
            manager = ArtifactUploadManager(
                lambda _snapshot: (_ for _ in ()).throw(RuntimeError("upload rejected")),
                is_main_process=True,
                retries=1,
                retry_delay_seconds=0,
            )
            job_id = manager.submit(checkpoint)
            manager.close(drain=True, raise_errors=False)

            self.assertTrue(checkpoint.exists())
            with self.assertRaisesRegex(ArtifactUploadError, "upload rejected"):
                manager.poll(job_id)
            status = manager.poll(job_id, raise_errors=False)
            self.assertEqual(status.status, "failed")
            self.assertEqual(status.attempts, 2)

    def test_close_drain_waits_for_every_queued_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uploaded = []
            manager = ArtifactUploadManager(
                lambda snapshot: uploaded.append(snapshot.checkpoint_name),
                is_main_process=True,
                queue_size=3,
            )
            job_ids = [manager.submit(create_checkpoint(root, step)) for step in (40, 41, 42)]

            manager.close(drain=True)

            self.assertEqual(uploaded, ["checkpoint-40", "checkpoint-41", "checkpoint-42"])
            self.assertTrue(all(manager.poll(job_id).status == "succeeded" for job_id in job_ids))
            self.assertEqual(manager.status, "closed")

    def test_interrupted_close_cancels_queued_work_and_retains_local_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = create_checkpoint(root, 50)
            second = create_checkpoint(root, 51)
            started = threading.Event()
            release = threading.Event()

            def upload(_snapshot):
                started.set()
                release.wait(timeout=5)

            manager = ArtifactUploadManager(upload, is_main_process=True, queue_size=2)
            first_job = manager.submit(first)
            self.assertTrue(started.wait(timeout=2))
            second_job = manager.submit(second)
            manager.close(drain=False, timeout=0.05, raise_errors=False)
            release.set()
            manager.close(drain=True, raise_errors=False)

            self.assertTrue(first.exists())
            self.assertTrue(second.exists())
            self.assertIn(manager.poll(first_job, raise_errors=False).status, {"succeeded", "uploading"})
            self.assertEqual(manager.poll(second_job, raise_errors=False).status, "cancelled")

    def test_journal_resumes_a_job_left_uploading_by_an_interrupted_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = create_checkpoint(root, 60)
            journal = root / "upload-state.json"
            journal.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "jobs": [
                            {
                                "job_id": "resume-job",
                                "checkpoint_path": str(checkpoint),
                                "step": 60,
                                "status": "uploading",
                                "attempts": 1,
                                "error": None,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            uploaded = []

            manager = ArtifactUploadManager(
                lambda snapshot: uploaded.append(snapshot.checkpoint_name) or "resumed",
                is_main_process=True,
                journal_path=journal,
            )
            manager.close(drain=True)

            self.assertEqual(uploaded, ["checkpoint-60"])
            status = manager.poll("resume-job")
            self.assertEqual(status.status, "succeeded")
            self.assertEqual(status.result, "resumed")

    def test_wandb_uploader_references_completed_directory_and_adds_checksum_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = create_checkpoint(Path(directory), 70)
            snapshot = CheckpointSnapshot.capture(checkpoint)
            fake_wandb = FakeWandb()
            run = SimpleNamespace(log_artifact=MagicMock(return_value="queued-artifact"))
            uploader = WandbCheckpointUploader(fake_wandb, run, artifact_prefix="simpletuner")

            result = uploader(snapshot)

            self.assertEqual(result, "queued-artifact")
            artifact = fake_wandb.artifacts[0]
            self.assertEqual(artifact.name, "simpletuner-checkpoint-70")
            self.assertEqual(artifact.type, "model-checkpoint")
            self.assertEqual(
                artifact.directories,
                [{"path": str(checkpoint), "name": "checkpoint", "policy": "immutable", "exists": True}],
            )
            self.assertEqual(artifact.files[0]["name"], "simpletuner-checkpoint-manifest.json")
            self.assertEqual(artifact.files[0]["policy"], "mutable")
            uploaded_manifest = json.loads(artifact.files[0]["contents"])
            self.assertEqual(uploaded_manifest["snapshot_checksum"], snapshot.snapshot_checksum)
            self.assertEqual(len(uploaded_manifest["files"]), len(snapshot.files))
            self.assertFalse(Path(artifact.files[0]["path"]).exists())
            run.log_artifact.assert_called_once_with(artifact)

    def test_wandb_uploader_waits_for_async_artifact_commit_when_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = CheckpointSnapshot.capture(create_checkpoint(Path(directory), 71))
            committed = SimpleNamespace(id="artifact:v1")
            pending = SimpleNamespace(wait=MagicMock(return_value=committed))
            run = SimpleNamespace(log_artifact=MagicMock(return_value=pending))

            result = WandbCheckpointUploader(FakeWandb(), run, artifact_prefix="run")(snapshot)

            pending.wait.assert_called_once_with()
            self.assertIs(result, committed)

    @staticmethod
    def committed_receipt(snapshot: CheckpointSnapshot) -> CommittedArtifactReceipt:
        return CommittedArtifactReceipt(
            state="COMMITTED",
            snapshot_checksum=snapshot.snapshot_checksum,
            artifact_name=f"run-{snapshot.checkpoint_name}",
            version="v1",
            digest="wandb-digest",
            commit_hash="wandb-commit",
        )

    def test_verified_retirement_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = create_checkpoint(root, 80)
            snapshot = CheckpointSnapshot.capture(checkpoint)
            removed = []
            policy = VerifiedCheckpointRetirement(
                checkpoint_root=root,
                minimum_local_checkpoints=0,
                remove_checkpoint=removed.append,
            )

            results = policy.consider(snapshot, self.committed_receipt(snapshot))

            self.assertEqual(results[-1].status, "retained")
            self.assertEqual(results[-1].reason, "verified checkpoint retirement is disabled")
            self.assertEqual(removed, [])
            self.assertTrue(checkpoint.exists())

    def test_verified_retirement_requires_committed_matching_receipt_and_unchanged_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = create_checkpoint(root, 81)
            snapshot = CheckpointSnapshot.capture(checkpoint)
            removed = []
            policy = VerifiedCheckpointRetirement(
                enabled=True,
                checkpoint_root=root,
                minimum_local_checkpoints=0,
                remove_checkpoint=removed.append,
            )

            pending = CommittedArtifactReceipt(
                state="PENDING",
                snapshot_checksum=snapshot.snapshot_checksum,
            )
            self.assertIn("not committed", policy.consider(snapshot, pending)[-1].reason)
            mismatched = CommittedArtifactReceipt(state="COMMITTED", snapshot_checksum="wrong")
            self.assertIn("checksum", policy.consider(snapshot, mismatched)[-1].reason)
            (checkpoint / "adapter_model.safetensors").write_bytes(b"mutated")
            self.assertIn("changed", policy.consider(snapshot, self.committed_receipt(snapshot))[-1].reason)
            self.assertEqual(removed, [])
            self.assertTrue(checkpoint.exists())

    def test_verified_retirement_preserves_newest_minimum_and_retires_older_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            older = create_checkpoint(root, 90)
            older_snapshot = CheckpointSnapshot.capture(older)
            removed = []

            def remove(path):
                removed.append(Path(path).name)
                shutil.rmtree(path)

            policy = VerifiedCheckpointRetirement(
                enabled=True,
                checkpoint_root=root,
                minimum_local_checkpoints=1,
                remove_checkpoint=remove,
            )
            self.assertEqual(
                policy.consider(older_snapshot, self.committed_receipt(older_snapshot))[-1].reason,
                "minimum local checkpoint retention",
            )

            newest = create_checkpoint(root, 91)
            newest_snapshot = CheckpointSnapshot.capture(newest)
            results = policy.consider(newest_snapshot, self.committed_receipt(newest_snapshot))

            self.assertIn("checkpoint-90", removed)
            self.assertFalse(older.exists())
            self.assertTrue(newest.exists())
            self.assertTrue(any(result.status == "retired" for result in results))

    def test_verified_retirement_refuses_active_resume_and_outstanding_readers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = create_checkpoint(root, 100)
            snapshot = CheckpointSnapshot.capture(checkpoint)
            receipt = self.committed_receipt(snapshot)
            removed = []
            active_resume = {"value": checkpoint.name}
            readers = {"active": False}
            policy = VerifiedCheckpointRetirement(
                enabled=True,
                checkpoint_root=root,
                minimum_local_checkpoints=0,
                active_resume_checkpoint=lambda: active_resume["value"],
                has_outstanding_readers=lambda _path: readers["active"],
                remove_checkpoint=removed.append,
            )

            self.assertEqual(policy.consider(snapshot, receipt)[-1].reason, "checkpoint is active for resume")
            active_resume["value"] = None
            readers["active"] = True
            self.assertEqual(policy.sweep()[-1].reason, "checkpoint has outstanding readers")
            readers["active"] = False
            active_resume["value"] = "latest"
            self.assertEqual(policy.sweep()[-1].reason, "active resume checkpoint is unresolved")
            self.assertEqual(removed, [])
            self.assertTrue(checkpoint.exists())

    def test_manager_records_retirement_status_but_removal_failure_retains_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = create_checkpoint(root, 110)
            policy = VerifiedCheckpointRetirement(
                enabled=True,
                checkpoint_root=root,
                minimum_local_checkpoints=0,
                remove_checkpoint=lambda _path: (_ for _ in ()).throw(OSError("busy")),
            )
            manager = ArtifactUploadManager(
                lambda snapshot: self.committed_receipt(snapshot),
                is_main_process=True,
                retirement_policy=policy,
            )
            job_id = manager.submit(checkpoint)
            manager.close(drain=True, raise_errors=False)
            status = manager.poll(job_id, raise_errors=False)

            self.assertEqual(status.status, "succeeded")
            self.assertEqual(status.retirement_status, "retained")
            self.assertIn("removal failed", status.retirement_reason)
            self.assertTrue(checkpoint.exists())

    def test_interrupted_manager_disables_retirement_even_if_active_upload_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = create_checkpoint(root, 120)
            started = threading.Event()
            release = threading.Event()

            def upload(snapshot):
                started.set()
                release.wait(timeout=5)
                return self.committed_receipt(snapshot)

            policy = VerifiedCheckpointRetirement(
                enabled=True,
                checkpoint_root=root,
                minimum_local_checkpoints=0,
                remove_checkpoint=shutil.rmtree,
            )
            manager = ArtifactUploadManager(
                upload,
                is_main_process=True,
                retirement_policy=policy,
            )
            manager.submit(checkpoint)
            self.assertTrue(started.wait(timeout=2))
            manager.close(drain=False, timeout=0.01, raise_errors=False)
            release.set()
            manager.close(drain=False, timeout=2, raise_errors=False)

            self.assertTrue(checkpoint.exists())

    def test_wandb_uploader_returns_commit_evidence_only_for_committed_state(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = CheckpointSnapshot.capture(create_checkpoint(Path(directory), 121))
            committed = SimpleNamespace(
                state="COMMITTED",
                name="run-checkpoint-121",
                version="v3",
                digest="digest",
                commit_hash="commit",
            )
            pending = SimpleNamespace(wait=MagicMock(return_value=committed))
            result = WandbCheckpointUploader(
                FakeWandb(),
                SimpleNamespace(log_artifact=MagicMock(return_value=pending)),
                artifact_prefix="run",
            )(snapshot)

            self.assertIsInstance(result, CommittedArtifactReceipt)
            self.assertTrue(result.committed)
            self.assertEqual(result.snapshot_checksum, snapshot.snapshot_checksum)
            self.assertEqual(result.commit_hash, "commit")

    def test_offline_uploader_never_produces_remote_commit_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = CheckpointSnapshot.capture(create_checkpoint(Path(directory), 122))
            local_commit = SimpleNamespace(state="COMMITTED", commit_hash="local-only")
            pending = SimpleNamespace(wait=MagicMock(return_value=local_commit))
            uploader = WandbCheckpointUploader(
                FakeWandb(),
                SimpleNamespace(log_artifact=MagicMock(return_value=pending)),
                artifact_prefix="offline-run",
                allow_commit_receipts=False,
            )

            result = uploader(snapshot)

            self.assertIs(result, local_commit)
            self.assertNotIsInstance(result, CommittedArtifactReceipt)


if __name__ == "__main__":
    unittest.main()
