import inspect
import unittest
from types import SimpleNamespace

import torch

from simpletuner.helpers.training.weight_noise import (
    WeightNoiseConfig,
    WeightNoiseInjector,
    select_adapter_parameters,
    validate_weight_noise_configuration,
)
from simpletuner.helpers.training.trainer import Trainer
from simpletuner.helpers.configuration.cmd_args import get_argument_parser
from simpletuner.simpletuner_sdk.server.services.experimental_projects_service import ExperimentalProjectsService
from simpletuner.simpletuner_sdk.server.services.experimental_registry import FeatureReadiness
from simpletuner.simpletuner_sdk.server.services.field_registry import FieldRegistry


class WeightNoiseConfigTests(unittest.TestCase):
    def test_builds_schedule_and_seed_from_training_config(self):
        config = WeightNoiseConfig.from_config(
            SimpleNamespace(
                weight_noise_enabled=True,
                weight_noise_mode="relative",
                weight_noise_sigma=0.02,
                weight_noise_sigma_end=0.005,
                weight_noise_schedule="linear",
                weight_noise_start_step=10,
                weight_noise_end_step=110,
                weight_noise_exclusions='["*to_k*", "norm"]',
                weight_noise_seed=None,
                weight_noise_log_every=5,
                seed=1234,
                max_train_steps=1000,
            )
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.seed, 1234)
        self.assertEqual(config.exclusions, ("*to_k*", "norm"))
        self.assertAlmostEqual(config.sigma_at(10), 0.02)
        self.assertAlmostEqual(config.sigma_at(60), 0.0125)
        self.assertAlmostEqual(config.sigma_at(110), 0.005)
        self.assertIsNone(config.sigma_at(9))
        self.assertIsNone(config.sigma_at(111))

    def test_cosine_schedule_uses_max_steps_when_stop_is_unbounded(self):
        config = WeightNoiseConfig(
            enabled=True,
            sigma=0.02,
            sigma_end=0.0,
            schedule="cosine",
            start_step=1,
            end_step=None,
            max_train_steps=101,
        )

        self.assertAlmostEqual(config.sigma_at(1), 0.02)
        self.assertAlmostEqual(config.sigma_at(51), 0.01)
        self.assertAlmostEqual(config.sigma_at(101), 0.0)

    def test_invalid_values_raise_clear_errors(self):
        invalid = (
            ({"mode": "diagonal"}, "weight_noise_mode"),
            ({"schedule": "random"}, "weight_noise_schedule"),
            ({"sigma": -0.1}, "weight_noise_sigma"),
            ({"sigma": float("nan")}, "weight_noise_sigma"),
            ({"sigma": float("inf")}, "weight_noise_sigma"),
            ({"sigma_end": float("nan")}, "weight_noise_sigma_end"),
            ({"sigma_end": float("inf")}, "weight_noise_sigma_end"),
            ({"start_step": -1}, "weight_noise_start_step"),
            ({"start_step": 10, "end_step": 9}, "weight_noise_end_step"),
        )
        for overrides, message in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    WeightNoiseConfig(enabled=True, **overrides)

    def test_enabled_weight_noise_rejects_non_lora_training(self):
        config = SimpleNamespace(
            model_type="full",
            lora_weight_noise_enabled=True,
            seed=1,
            max_train_steps=10,
        )
        with self.assertRaisesRegex(ValueError, "requires model_type='lora'"):
            validate_weight_noise_configuration(config)

    def test_enabled_weight_noise_rejects_fsdp2(self):
        config = SimpleNamespace(
            model_type="lora",
            lora_weight_noise_enabled=True,
            fsdp_enable=True,
            fsdp_version=2,
            seed=1,
            max_train_steps=10,
        )
        with self.assertRaisesRegex(ValueError, "not supported with FSDP2"):
            validate_weight_noise_configuration(config)


class AdapterParameterSelectionTests(unittest.TestCase):
    def test_selects_only_trainable_lora_parameters_and_honors_exclusions(self):
        lora_q = torch.nn.Parameter(torch.ones(2))
        lora_k = torch.nn.Parameter(torch.ones(2))
        magnitude = torch.nn.Parameter(torch.ones(2))
        base = torch.nn.Parameter(torch.ones(2))
        frozen_lora = torch.nn.Parameter(torch.ones(2), requires_grad=False)

        selected = select_adapter_parameters(
            [
                ("blocks.0.to_q.lora_A.default.weight", lora_q),
                ("blocks.0.to_k.lora_A.default.weight", lora_k),
                ("blocks.0.to_q.lora_magnitude_vector.default.weight", magnitude),
                ("blocks.0.to_q.weight", base),
                ("blocks.1.to_q.lora_B.default.weight", frozen_lora),
            ],
            exclusions=("*to_k*",),
        )

        self.assertEqual([name for name, _ in selected], [
            "blocks.0.to_q.lora_A.default.weight",
            "blocks.0.to_q.lora_magnitude_vector.default.weight",
        ])

    def test_lycoris_wrapper_can_mark_all_its_trainable_parameters_as_adapters(self):
        adapter = torch.nn.Parameter(torch.ones(2))
        selected = select_adapter_parameters(
            [("lycoris_network.layer.hada_w1_a", adapter)],
            exclusions=(),
            all_trainable_are_adapters=True,
        )
        self.assertEqual(selected, [("lycoris_network.layer.hada_w1_a", adapter)])


class WeightNoiseInjectorTests(unittest.TestCase):
    def test_relative_noise_scales_by_tensor_rms_and_skips_zero_tensor(self):
        nonzero = torch.nn.Parameter(torch.full((8,), 2.0))
        zero = torch.nn.Parameter(torch.zeros(8))
        config = WeightNoiseConfig(enabled=True, mode="relative", sigma=0.1, seed=7)
        injector = WeightNoiseInjector(config)

        before = nonzero.detach().clone()
        metrics = injector.inject(
            [
                ("to_q.lora_A.default.weight", nonzero),
                ("to_q.lora_B.default.weight", zero),
            ],
            step=1,
        )

        self.assertFalse(torch.equal(nonzero, before))
        torch.testing.assert_close(zero, torch.zeros_like(zero))
        self.assertEqual(metrics["regularization/weight_noise_tensor_count"], 1.0)
        self.assertEqual(metrics["regularization/weight_noise_param_count"], 8.0)
        self.assertAlmostEqual(metrics["regularization/weight_noise_sigma_mean"], 0.2)

    def test_fixed_seed_is_deterministic_per_step_and_parameter_name(self):
        config = WeightNoiseConfig(enabled=True, mode="absolute", sigma=0.1, seed=55)
        first = torch.nn.Parameter(torch.zeros(16))
        second = torch.nn.Parameter(torch.zeros(16))

        WeightNoiseInjector(config).inject([("layer.lora_A.weight", first)], step=20)
        WeightNoiseInjector(config).inject([("layer.lora_A.weight", second)], step=20)

        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_resume_continues_with_next_step_without_reapplying_checkpoint_step(self):
        config = WeightNoiseConfig(enabled=True, mode="absolute", sigma=0.1, seed=99)
        uninterrupted = torch.nn.Parameter(torch.zeros(16))
        WeightNoiseInjector(config).inject([("layer.lora_A.weight", uninterrupted)], step=8)
        checkpoint_value = uninterrupted.detach().clone()
        WeightNoiseInjector(config).inject([("layer.lora_A.weight", uninterrupted)], step=9)

        resumed = torch.nn.Parameter(checkpoint_value.clone())
        resumed_injector = WeightNoiseInjector(config)
        stale_metrics = resumed_injector.inject(
            [("layer.lora_A.weight", resumed)],
            step=8,
            resume_step=8,
        )
        self.assertEqual(stale_metrics, {})
        torch.testing.assert_close(resumed, checkpoint_value, rtol=0, atol=0)
        resumed_injector.inject(
            [("layer.lora_A.weight", resumed)],
            step=9,
            resume_step=8,
        )

        torch.testing.assert_close(resumed, uninterrupted, rtol=0, atol=0)

    def test_disabled_schedule_and_duplicate_step_are_noops(self):
        parameter = torch.nn.Parameter(torch.zeros(4))
        injector = WeightNoiseInjector(
            WeightNoiseConfig(enabled=True, mode="absolute", sigma=0.1, start_step=5, end_step=6)
        )

        self.assertEqual(injector.inject([("layer.lora_A.weight", parameter)], step=4), {})
        injector.inject([("layer.lora_A.weight", parameter)], step=5)
        after_first = parameter.detach().clone()
        self.assertEqual(injector.inject([("layer.lora_A.weight", parameter)], step=5), {})
        torch.testing.assert_close(parameter, after_first, rtol=0, atol=0)


class WeightNoiseRegistryTests(unittest.TestCase):
    FIELD_NAMES = (
        "lora_weight_noise_enabled",
        "lora_weight_noise_mode",
        "lora_weight_noise_sigma",
        "lora_weight_noise_sigma_end",
        "lora_weight_noise_schedule",
        "lora_weight_noise_start_step",
        "lora_weight_noise_end_step",
        "lora_weight_noise_exclusions",
        "lora_weight_noise_seed",
        "lora_weight_noise_log_every",
    )

    def test_fields_are_experimental_lora_controls_with_safe_defaults(self):
        registry = FieldRegistry()
        fields = {name: registry.get_field(name) for name in self.FIELD_NAMES}

        self.assertTrue(all(field is not None for field in fields.values()))
        self.assertIs(fields["lora_weight_noise_enabled"].default_value, False)
        self.assertEqual(fields["lora_weight_noise_mode"].default_value, "relative")
        self.assertEqual(fields["lora_weight_noise_sigma"].default_value, 0.0125)
        self.assertEqual(fields["lora_weight_noise_schedule"].default_value, "constant")
        for field in fields.values():
            self.assertEqual(field.importance.value, "experimental")
            self.assertTrue(any(dep.field == "model_type" and dep.value == "lora" for dep in field.dependencies))

    def test_canonical_and_legacy_cli_flags_resolve_to_canonical_config(self):
        parser = get_argument_parser()
        required = [
            "--model_family=pixart",
            "--output_dir=/tmp/output",
            "--model_type=lora",
            "--optimizer=adamw_bf16",
            "--data_backend_config=/tmp/config.json",
        ]
        canonical, _ = parser.parse_known_args(
            required + [
                "--lora_weight_noise_enabled",
                "--lora_weight_noise_mode=absolute",
                "--lora_weight_noise_sigma=0.02",
                "--lora_weight_noise_start_step=10",
            ]
        )
        legacy, _ = parser.parse_known_args(
            required + [
                "--weight_noise_enabled",
                "--weight_noise_mode=absolute",
                "--weight_noise_sigma=0.02",
                "--weight_noise_start_step=10",
            ]
        )

        for parsed in (canonical, legacy):
            self.assertTrue(parsed.lora_weight_noise_enabled)
            self.assertEqual(parsed.lora_weight_noise_mode, "absolute")
            self.assertEqual(parsed.lora_weight_noise_sigma, 0.02)
            self.assertEqual(parsed.lora_weight_noise_start_step, 10)

    def test_projects_card_is_configurable_and_reports_enabled_state(self):
        service = ExperimentalProjectsService(
            dependency_probe=lambda _name: True,
            capability_probe=lambda _name: True,
        )
        disabled = service.get_feature("lora-weight-noise", {"lora_weight_noise_enabled": False})
        enabled = service.get_feature("lora-weight-noise", {"lora_weight_noise_enabled": True})

        self.assertEqual(disabled.readiness, FeatureReadiness.DISABLED)
        self.assertEqual(enabled.readiness, FeatureReadiness.READY)
        self.assertEqual(enabled.configure_url, "/web/trainer?field=lora_weight_noise_enabled#model")
        self.assertEqual(enabled.canonical_fields[0].name, "lora_weight_noise_enabled")


class WeightNoiseTrainerIntegrationTests(unittest.TestCase):
    class _Model:
        def __init__(self, trained_component, text_encoders=()):
            self._trained_component = trained_component
            self.text_encoders = list(text_encoders)

        def get_trained_component(self, unwrap_model=False):
            return self._trained_component

    @staticmethod
    def _config(**overrides):
        values = {
            "model_type": "lora",
            "lora_type": "standard",
            "lora_weight_noise_enabled": True,
            "lora_weight_noise_mode": "absolute",
            "lora_weight_noise_sigma": 0.1,
            "lora_weight_noise_sigma_end": None,
            "lora_weight_noise_schedule": "constant",
            "lora_weight_noise_start_step": 1,
            "lora_weight_noise_end_step": 0,
            "lora_weight_noise_exclusions": "",
            "lora_weight_noise_seed": 42,
            "lora_weight_noise_log_every": 1,
            "max_train_steps": 100,
            "seed": 42,
            "train_text_encoder": False,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_trainer_hook_changes_adapter_but_never_trainable_base_parameter(self):
        component = torch.nn.Module()
        component.register_parameter("base_weight", torch.nn.Parameter(torch.zeros(8)))
        component.register_parameter("lora_A_weight", torch.nn.Parameter(torch.zeros(8)))
        trainer = object.__new__(Trainer)
        trainer.config = self._config()
        trainer.model = self._Model(component)
        trainer.lycoris_wrapped_network = None
        trainer.state = {"global_step": 1, "global_resume_step": 0}
        trainer.weight_noise_injector = None
        trainer._weight_noise_named_parameters = None

        metrics = trainer._apply_lora_weight_noise()

        torch.testing.assert_close(component.base_weight, torch.zeros(8))
        self.assertFalse(torch.equal(component.lora_A_weight, torch.zeros(8)))
        self.assertEqual(metrics["regularization/weight_noise_param_count"], 8.0)

    def test_trainer_hook_includes_trainable_text_encoder_lora(self):
        denoiser = torch.nn.Module()
        denoiser.register_parameter("lora_A_weight", torch.nn.Parameter(torch.zeros(4)))
        text_encoder = torch.nn.Module()
        text_encoder.register_parameter("lora_B_weight", torch.nn.Parameter(torch.zeros(6)))
        trainer = object.__new__(Trainer)
        trainer.config = self._config(train_text_encoder=True)
        trainer.model = self._Model(denoiser, [text_encoder])
        trainer.lycoris_wrapped_network = None
        trainer.state = {"global_step": 2, "global_resume_step": 0}
        trainer.weight_noise_injector = None
        trainer._weight_noise_named_parameters = None

        metrics = trainer._apply_lora_weight_noise()

        self.assertEqual(metrics["regularization/weight_noise_param_count"], 10.0)
        self.assertFalse(torch.equal(text_encoder.lora_B_weight, torch.zeros(6)))

    def test_trainer_hook_skips_checkpoint_step_on_resume(self):
        component = torch.nn.Module()
        component.register_parameter("lora_A_weight", torch.nn.Parameter(torch.zeros(4)))
        trainer = object.__new__(Trainer)
        trainer.config = self._config()
        trainer.model = self._Model(component)
        trainer.lycoris_wrapped_network = None
        trainer.state = {"global_step": 20, "global_resume_step": 20}
        trainer.weight_noise_injector = None
        trainer._weight_noise_named_parameters = None

        self.assertEqual(trainer._apply_lora_weight_noise(), {})
        torch.testing.assert_close(component.lora_A_weight, torch.zeros(4))

    def test_trainer_hook_skips_accelerate_overflow_step(self):
        component = torch.nn.Module()
        component.register_parameter("lora_A_weight", torch.nn.Parameter(torch.zeros(4)))
        trainer = object.__new__(Trainer)
        trainer.config = self._config()
        trainer.model = self._Model(component)
        trainer.accelerator = SimpleNamespace(optimizer_step_was_skipped=True)
        trainer.lycoris_wrapped_network = None
        trainer.state = {"global_step": 1, "global_resume_step": 0}
        trainer.weight_noise_injector = None
        trainer._weight_noise_named_parameters = None
        trainer._weight_noise_parameter_signature = None

        self.assertEqual(trainer._apply_lora_weight_noise(), {})
        torch.testing.assert_close(component.lora_A_weight, torch.zeros(4))

    def test_training_loop_applies_noise_after_ema_and_before_checkpointing(self):
        source = inspect.getsource(Trainer.train)
        ema_offset = source.index("self.ema_model.step(")
        noise_offset = source.index("self._apply_lora_weight_noise()")
        checkpoint_offset = source.index("self._run_standard_checkpoint(")

        self.assertLess(ema_offset, noise_offset)
        self.assertLess(noise_offset, checkpoint_offset)


if __name__ == "__main__":
    unittest.main()
