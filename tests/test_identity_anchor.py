import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from simpletuner.helpers.models.common import ModelFoundation, PredictionTypes
from simpletuner.helpers.training.auxiliary_cache import (
    AuxiliaryCacheKey,
    AtomicTensorCache,
    CacheCorruptionError,
)
from simpletuner.helpers.training.identity_anchor import (
    IdentityAnchor,
    IdentityAnchorRegularizer,
    IdentityTargetRequest,
    estimate_clean_latents,
)
from simpletuner.helpers.training.sapiens2 import (
    Sapiens2AssetSpec,
    Sapiens2PreprocessSpec,
    Sapiens2PretrainTeacher,
)
from simpletuner.helpers.training.state_tracker import StateTracker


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


class FakeVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Conv2d(3, 3, kernel_size=1, bias=False)
        torch.nn.init.eye_(self.decoder.weight[:, :, 0, 0])
        self.config = SimpleNamespace(scaling_factor=1.0, latents_mean=None, latents_std=None)
        self.decode_inputs = []

    def decode(self, latents):
        self.decode_inputs.append(latents)
        return SimpleNamespace(sample=self.decoder(latents))


class FakeTAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Conv2d(3, 3, kernel_size=1, bias=False)
        torch.nn.init.eye_(self.decoder.weight[:, :, 0, 0])

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def decode(self, latents):
        return torch.sigmoid(self.decoder(latents))


class FakeFeatureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(3, 4, bias=False)
        torch.nn.init.constant_(self.projection.weight, 0.25)

    def forward(self, pixel_values):
        pooled = pixel_values.mean(dim=(-2, -1))
        return SimpleNamespace(last_hidden_state=self.projection(pooled).unsqueeze(1))


class FakeIdentityFoundation:
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    NAME = "fake-image"

    def __init__(self):
        self.accelerator = SimpleNamespace(device=torch.device("cpu"), sync_gradients=True)
        self.vae = FakeVAE()
        self.noise_schedule = SimpleNamespace(
            alphas_cumprod=torch.tensor([0.81, 0.64], dtype=torch.float32)
        )

    def prediction_to_noiseward_flow(self, prediction):
        return prediction

    def get_vae(self):
        return self.vae

    def denormalize_latents_for_preview(self, latents):
        return latents

    def pre_latent_decode(self, latents):
        return latents

    def _ensure_video_format(self, decoded):
        return decoded.unsqueeze(1) if decoded.ndim == 4 else decoded


class ConcreteModelFoundation(ModelFoundation):
    def _encode_prompts(self, prompts, is_negative_prompt=False):
        raise NotImplementedError

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        raise NotImplementedError

    def convert_text_embed_for_pipeline(self, text_embedding):
        raise NotImplementedError

    def model_predict(self, prepared_batch):
        raise NotImplementedError


def make_teacher():
    model = FakeFeatureModel().eval().requires_grad_(False)
    return Sapiens2PretrainTeacher(
        model,
        Sapiens2AssetSpec(),
        Sapiens2PreprocessSpec(
            size=(4, 4),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        ),
    )


class IdentityAnchorRegularizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.foundation = FakeIdentityFoundation()
        self.teacher = make_teacher()
        self.adapter = torch.nn.Conv2d(3, 3, kernel_size=1, bias=False)
        torch.nn.init.eye_(self.adapter.weight[:, :, 0, 0])
        self.noisy = torch.rand(2, 3, 4, 4) * 0.2
        self.prepared_batch = {
            "noisy_latents": self.noisy,
            "sigmas": torch.tensor([0.25, 0.5]),
            "sapiens2_identity_targets": torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
            ),
            "sapiens2_identity_cache_hit_rate": 1.0,
        }

    def _model_output(self):
        return {"model_prediction": self.adapter(self.noisy)}

    def _regularizer(self, **kwargs):
        settings = {
            "teacher": self.teacher,
            "enabled": True,
            "weight": 0.25,
            "every_n_steps": 10,
            "decode_mode": "vae",
        }
        settings.update(kwargs)
        return IdentityAnchorRegularizer(**settings)

    def test_flow_x0_estimate_uses_foundation_prediction_direction(self):
        prediction = self.adapter(self.noisy)
        clean = estimate_clean_latents(
            foundation=self.foundation,
            prepared_batch=self.prepared_batch,
            model_output={"model_prediction": prediction},
        )
        sigma = self.prepared_batch["sigmas"].view(2, 1, 1, 1)
        torch.testing.assert_close(clean, self.noisy - sigma * prediction)

    def test_epsilon_and_velocity_x0_estimates_use_scheduler_alphas(self):
        prediction = self.adapter(self.noisy)
        batch = {"noisy_latents": self.noisy, "timesteps": torch.tensor([0, 1])}
        alpha = torch.tensor([0.9, 0.8]).view(2, 1, 1, 1)
        sigma = torch.tensor([0.4358899, 0.6]).view(2, 1, 1, 1)

        self.foundation.PREDICTION_TYPE = PredictionTypes.EPSILON
        epsilon_x0 = estimate_clean_latents(
            foundation=self.foundation,
            prepared_batch=batch,
            model_output={"model_prediction": prediction},
        )
        torch.testing.assert_close(epsilon_x0, (self.noisy - sigma * prediction) / alpha)

        self.foundation.PREDICTION_TYPE = PredictionTypes.V_PREDICTION
        velocity_x0 = estimate_clean_latents(
            foundation=self.foundation,
            prepared_batch=batch,
            model_output={"model_prediction": prediction},
        )
        torch.testing.assert_close(velocity_x0, alpha * self.noisy - sigma * prediction)

    def test_due_loss_backpropagates_only_to_adapter_not_teacher_or_vae(self):
        regularizer = self._regularizer()
        identity_loss, metrics = regularizer.compute_loss(
            foundation=self.foundation,
            model_output=self._model_output(),
            prepared_batch=self.prepared_batch,
            global_step=9,
            optimizer_step_boundary=True,
        )
        identity_loss.backward()

        self.assertTrue(torch.isfinite(identity_loss))
        self.assertIsNotNone(self.adapter.weight.grad)
        self.assertGreater(self.adapter.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in self.teacher.model.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in self.foundation.vae.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in self.teacher.model.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in self.foundation.vae.parameters()))
        self.assertTrue(self.foundation.vae.decode_inputs[0].requires_grad)
        self.assertEqual(1.0, metrics["sapiens2_identity/running"])
        self.assertEqual(1.0, metrics["sapiens2_identity/cache_hit_rate"])
        for key in (
            "sapiens2_identity/loss",
            "sapiens2_identity/teacher_seconds",
            "sapiens2_identity/decode_seconds",
            "sapiens2_identity/peak_allocated_mb",
            "sapiens2_identity/peak_reserved_mb",
        ):
            self.assertIn(key, metrics)

    def test_tae_decode_is_differentiable_but_keeps_decoder_frozen(self):
        tae = FakeTAE()
        self.foundation.get_validation_preview_decoder = lambda: tae
        regularizer = self._regularizer(decode_mode="tae")
        loss, _ = regularizer.compute_loss(
            foundation=self.foundation,
            model_output=self._model_output(),
            prepared_batch=self.prepared_batch,
            global_step=9,
            optimizer_step_boundary=True,
        )
        loss.backward()

        self.assertGreater(self.adapter.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in tae.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in tae.parameters()))

    def test_runs_at_optimizer_steps_10_20_30_not_accumulation_microsteps(self):
        regularizer = self._regularizer()
        ran_at = []
        for completed_steps in range(30):
            skipped_loss, _ = regularizer.compute_loss(
                foundation=self.foundation,
                model_output=self._model_output(),
                prepared_batch=self.prepared_batch,
                global_step=completed_steps,
                optimizer_step_boundary=False,
            )
            self.assertIsNone(skipped_loss)
            loss, metrics = regularizer.compute_loss(
                foundation=self.foundation,
                model_output=self._model_output(),
                prepared_batch=self.prepared_batch,
                global_step=completed_steps,
                optimizer_step_boundary=True,
            )
            if loss is not None:
                ran_at.append(int(metrics["sapiens2_identity/optimizer_step"]))
        self.assertEqual([10, 20, 30], ran_at)

    def test_schedule_state_round_trip_preserves_resume_cadence(self):
        original = self._regularizer()
        original.compute_loss(
            foundation=self.foundation,
            model_output=self._model_output(),
            prepared_batch=self.prepared_batch,
            global_step=9,
            optimizer_step_boundary=True,
        )
        resumed = self._regularizer()
        resumed.load_state_dict(original.state_dict())

        duplicate, _ = resumed.compute_loss(
            foundation=self.foundation,
            model_output=self._model_output(),
            prepared_batch=self.prepared_batch,
            global_step=9,
            optimizer_step_boundary=True,
        )
        next_loss, metrics = resumed.compute_loss(
            foundation=self.foundation,
            model_output=self._model_output(),
            prepared_batch=self.prepared_batch,
            global_step=19,
            optimizer_step_boundary=True,
        )
        self.assertIsNone(duplicate)
        self.assertIsNotNone(next_loss)
        self.assertEqual(20.0, metrics["sapiens2_identity/optimizer_step"])

    def test_due_step_fails_loudly_without_cached_targets(self):
        regularizer = self._regularizer()
        with self.assertRaisesRegex(RuntimeError, "cached Sapiens2 identity targets"):
            regularizer.compute_loss(
                foundation=self.foundation,
                model_output=self._model_output(),
                prepared_batch={
                    "noisy_latents": self.noisy,
                    "sigmas": torch.tensor([0.25, 0.5]),
                },
                global_step=9,
                optimizer_step_boundary=True,
            )

    def test_model_foundation_hook_adds_identity_loss_and_neutral_metrics(self):
        foundation = object.__new__(ConcreteModelFoundation)
        foundation.identity_anchor_regularizer = self._regularizer()
        foundation.accelerator = self.foundation.accelerator
        foundation._twinflow_active = lambda: False
        foundation._apply_layersync_regularizer = lambda loss, logs, hidden: (loss, logs)
        foundation.PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
        foundation.prediction_to_noiseward_flow = lambda prediction: prediction
        foundation.get_vae = self.foundation.get_vae
        foundation.denormalize_latents_for_preview = self.foundation.denormalize_latents_for_preview
        foundation.pre_latent_decode = self.foundation.pre_latent_decode
        foundation._ensure_video_format = self.foundation._ensure_video_format
        StateTracker.set_global_step(9)

        total, metrics = ConcreteModelFoundation.auxiliary_loss(
            foundation,
            self._model_output(),
            self.prepared_batch,
            torch.tensor(2.0, requires_grad=True),
            apply_layersync=False,
        )
        self.assertGreater(total.item(), 2.0)
        self.assertEqual(1.0, metrics["sapiens2_identity/running"])


if __name__ == "__main__":
    unittest.main()
