import json
import multiprocessing
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from accelerate.utils import DistributedType

from simpletuner.helpers.training.save_hooks import SaveHookManager
from simpletuner.helpers.training.state_tracker import StateTracker


def _concurrent_writer(directory, barrier, iterations, errors):
    from simpletuner.helpers.training.state_tracker import StateTracker as tracker

    for _ in range(iterations):
        barrier.wait()
        try:
            tracker.save_ramtorch_prefetch_orders(directory)
        except FileNotFoundError:
            with errors.get_lock():
                errors.value += 1


class SaveHookManagerTests(unittest.TestCase):
    def _run_save_model_hook(self, is_local_main_process):
        output_dir = "/tmp/checkpoint"

        with (
            patch("simpletuner.helpers.training.save_hooks.StateTracker.save_training_state") as save_state,
            patch("simpletuner.helpers.training.save_hooks.StateTracker.save_ramtorch_prefetch_orders") as save_orders,
        ):
            manager = object.__new__(SaveHookManager)
            manager.accelerator = SimpleNamespace(
                distributed_type=DistributedType.NO,
                is_main_process=is_local_main_process,
                is_local_main_process=is_local_main_process,
            )
            manager.args = SimpleNamespace(model_type="full")
            manager.training_state_path = "training_state.json"
            manager._offload_models_during_save = Mock(return_value=nullcontext())
            manager._save_ema_state = Mock()
            manager._is_fsdp2 = Mock(return_value=False)
            manager._save_full_model = Mock()

            manager.save_model_hook([], [], output_dir)

        return save_state, save_orders

    def test_ramtorch_prefetch_orders_are_saved_only_on_local_main_process(self):
        for is_local_main_process in (True, False):
            with self.subTest(is_local_main_process=is_local_main_process):
                _, save_orders = self._run_save_model_hook(is_local_main_process)
                self.assertEqual(save_orders.call_count, int(is_local_main_process))

    def test_ramtorch_prefetch_orders_ignore_global_main_flag(self):
        # A non-zero node's local main has is_main_process=False but must still
        # write, so the file lands on that node's storage in multi-node runs.
        output_dir = "/tmp/checkpoint"

        with (
            patch("simpletuner.helpers.training.save_hooks.StateTracker.save_training_state"),
            patch("simpletuner.helpers.training.save_hooks.StateTracker.save_ramtorch_prefetch_orders") as save_orders,
        ):
            manager = object.__new__(SaveHookManager)
            manager.accelerator = SimpleNamespace(
                distributed_type=DistributedType.NO,
                is_main_process=False,
                is_local_main_process=True,
            )
            manager.args = SimpleNamespace(model_type="full")
            manager.training_state_path = "training_state.json"
            manager._offload_models_during_save = Mock(return_value=nullcontext())
            manager._save_ema_state = Mock()
            manager._is_fsdp2 = Mock(return_value=False)
            manager._save_full_model = Mock()

            manager.save_model_hook([], [], output_dir)

        self.assertEqual(save_orders.call_count, 1)

    def test_auxiliary_scheduler_state_is_saved_atomically_on_main_process(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = object.__new__(SaveHookManager)
            manager.model = SimpleNamespace(
                auxiliary_state_dict=lambda: {"identity": {"last_optimizer_step": 10}}
            )
            manager.accelerator = SimpleNamespace(is_main_process=True)
            replacements = []
            real_replace = os.replace

            def replace(source, destination):
                replacements.append((Path(source), Path(destination)))
                real_replace(source, destination)

            with patch("simpletuner.helpers.training.save_hooks.os.replace", side_effect=replace):
                manager._save_auxiliary_state(directory, is_main_process=True)

            state_path = Path(directory) / "auxiliary_state.json"
            self.assertEqual({"identity": {"last_optimizer_step": 10}}, json.loads(state_path.read_text()))
            self.assertEqual(1, len(replacements))
            self.assertEqual(state_path.parent, replacements[0][0].parent)
            self.assertEqual(state_path, replacements[0][1])

    def test_auxiliary_scheduler_state_is_not_written_by_non_main_process(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = object.__new__(SaveHookManager)
            manager.model = SimpleNamespace(auxiliary_state_dict=lambda: {"identity": {}})
            manager._save_auxiliary_state(directory, is_main_process=False)
            self.assertFalse((Path(directory) / "auxiliary_state.json").exists())

    def test_auxiliary_scheduler_state_is_restored(self):
        loaded = []
        with tempfile.TemporaryDirectory() as directory:
            state = {"identity": {"last_optimizer_step": 20}}
            (Path(directory) / "auxiliary_state.json").write_text(json.dumps(state))
            manager = object.__new__(SaveHookManager)
            manager.model = SimpleNamespace(load_auxiliary_state_dict=loaded.append)
            manager._load_auxiliary_state(directory)

        self.assertEqual([state], loaded)

    def test_checkpoint_inference_can_skip_training_only_auxiliary_state(self):
        loaded = []
        with tempfile.TemporaryDirectory() as directory:
            state = {"sapiens2": {"last_optimizer_step": 176}}
            (Path(directory) / "auxiliary_state.json").write_text(json.dumps(state))
            manager = object.__new__(SaveHookManager)
            manager.args = SimpleNamespace(checkpoint_inference_skip_auxiliary_state=True)
            manager.model = SimpleNamespace(load_auxiliary_state_dict=loaded.append)
            manager._load_auxiliary_state(directory)

        self.assertEqual([], loaded)

    def test_missing_auxiliary_state_remains_compatible_with_old_checkpoint(self):
        manager = object.__new__(SaveHookManager)
        manager.model = SimpleNamespace(load_auxiliary_state_dict=Mock())
        with tempfile.TemporaryDirectory() as directory:
            manager._load_auxiliary_state(directory)
        manager.model.load_auxiliary_state_dict.assert_not_called()

    def test_training_state_is_saved_on_every_rank(self):
        for is_local_main_process in (True, False):
            with self.subTest(is_local_main_process=is_local_main_process):
                save_state, _ = self._run_save_model_hook(is_local_main_process)
                self.assertEqual(save_state.call_count, 1)


class RamtorchPrefetchOrderWriterTests(unittest.TestCase):
    def test_writer_leaves_only_the_final_file_behind(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            StateTracker.reset_ramtorch_prefetch_orders()
            StateTracker.save_ramtorch_prefetch_orders(tmpdir)

            entries = sorted(p.name for p in Path(tmpdir).iterdir())
            self.assertEqual(entries, ["ramtorch_prefetch_orders.json"])
            with (Path(tmpdir) / "ramtorch_prefetch_orders.json").open() as handle:
                self.assertEqual(json.load(handle), {"version": 1, "components": {}})

    def test_concurrent_writers_do_not_race(self):
        # Two node-mains on a shared filesystem write the same path at once.
        # With a shared temp filename this raises FileNotFoundError almost every
        # barrier-synchronised round; the process-unique temp name makes every
        # write an atomic last-writer-wins rename.
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmpdir:
            barrier = ctx.Barrier(2, timeout=60)
            errors = ctx.Value("i", 0)
            workers = [ctx.Process(target=_concurrent_writer, args=(tmpdir, barrier, 30, errors)) for _ in range(2)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(120)

            self.assertEqual(errors.value, 0)
            entries = sorted(p.name for p in Path(tmpdir).iterdir())
            self.assertEqual(entries, ["ramtorch_prefetch_orders.json"])
            with (Path(tmpdir) / "ramtorch_prefetch_orders.json").open() as handle:
                json.load(handle)


if __name__ == "__main__":
    unittest.main()
