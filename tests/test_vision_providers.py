import unittest
from dataclasses import FrozenInstanceError
from unittest import mock

import torch

from simpletuner.helpers.training.vision_providers import (
    VisionProvider,
    VisionProviderRegistry,
    VisionProviderSpec,
    validate_token_features,
)


class _ContractProvider:
    def __init__(self, spec, *, device, dtype, image_size, loader=None):
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = dtype
        self.image_size = image_size
        self.hidden_size = 6
        self.loader = loader
        self.loaded = False

    def load(self):
        self.loaded = True
        if self.loader is not None:
            self.loader(self.spec)
        return self

    def preprocess(self, images):
        return images.to(device=self.device, dtype=self.dtype)

    def forward_features(self, images):
        return torch.ones(images.shape[0], 2, self.hidden_size, device=self.device, dtype=self.dtype)

    def close(self):
        self.loaded = False


class VisionProviderSpecTests(unittest.TestCase):
    def test_legacy_dino_values_resolve_to_canonical_specs(self):
        expected = VisionProviderSpec(provider="dino", model="dinov2_vitg14")

        for value in (None, "", "dinov2_vitg14", "dino_v2_g", "dinov2-vitg14"):
            with self.subTest(value=value):
                self.assertEqual(VisionProviderSpec.parse(value), expected)

    def test_legacy_qwen_values_resolve_to_canonical_specs(self):
        aliases = {
            "qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
            "qwen3_vl": "Qwen/Qwen3-VL-4B-Instruct",
            "Qwen/Qwen3-VL-4B-Instruct": "Qwen/Qwen3-VL-4B-Instruct",
            "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
        }

        for value, model in aliases.items():
            with self.subTest(value=value):
                self.assertEqual(
                    VisionProviderSpec.parse(value),
                    VisionProviderSpec(provider="qwen-vl", model=model),
                )

    def test_radio_uri_parses_model_adaptor_and_revision(self):
        spec = VisionProviderSpec.parse(
            "radio:c-radio_v4-h:adaptor=siglip2-g:revision=4eb276165b40eabcbb3f515cce2463535390a2eb"
        )

        self.assertEqual(spec.provider, "radio")
        self.assertEqual(spec.model, "c-radio_v4-h")
        self.assertEqual(spec.adaptor, "siglip2-g")
        self.assertEqual(spec.revision, "4eb276165b40eabcbb3f515cce2463535390a2eb")
        self.assertEqual(
            str(VisionProviderSpec.parse("radio:c-radio_v4-h:adaptor=siglip2-g")),
            "radio:c-radio_v4-h:adaptor=siglip2-g",
        )

    def test_spec_is_immutable(self):
        spec = VisionProviderSpec.parse("radio:c-radio_v4-h:adaptor=siglip2-g")

        with self.assertRaises(FrozenInstanceError):
            spec.model = "different"

    def test_unknown_provider_model_adaptor_and_option_are_rejected(self):
        invalid_values = {
            "unknown:model": "provider",
            "radio:c-radio-v9:adaptor=siglip2-g": "model",
            "radio:c-radio_v4-h:adaptor=dinov2": "adaptor",
            "radio:c-radio_v4-h:branch=main": "option",
        }

        for value, message in invalid_values.items():
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                VisionProviderSpec.parse(value)

    def test_duplicate_and_malformed_radio_options_are_rejected(self):
        invalid_values = (
            "radio:c-radio_v4-h:adaptor=siglip2-g:adaptor=sam3",
            "radio:c-radio_v4-h:revision=main:revision=next",
            "radio:c-radio_v4-h:adaptor",
            "radio::adaptor=siglip2-g",
        )

        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                VisionProviderSpec.parse(value)


class VisionProviderContractTests(unittest.TestCase):
    def test_registry_constructs_runtime_protocol_with_injected_loader(self):
        loader = mock.Mock()
        registry = VisionProviderRegistry()
        registry.register("contract", _ContractProvider)
        spec = VisionProviderSpec(provider="contract", model="fixture")

        provider = registry.create(
            spec,
            device=torch.device("cpu"),
            dtype=torch.float32,
            image_size=16,
            loader=loader,
        )
        self.assertIsInstance(provider, VisionProvider)
        self.assertIs(provider.load(), provider)
        loader.assert_called_once_with(spec)

        images = torch.zeros(2, 3, 8, 8)
        processed = provider.preprocess(images)
        features = provider.forward_features(processed)
        self.assertEqual(features.shape, (2, 2, 6))
        self.assertEqual(provider.hidden_size, 6)
        self.assertEqual(provider.image_size, 16)
        self.assertEqual(provider.dtype, torch.float32)

        provider.close()
        self.assertFalse(provider.loaded)

    def test_registry_rejects_duplicate_and_unknown_provider_names(self):
        registry = VisionProviderRegistry()
        registry.register("contract", _ContractProvider)

        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register("contract", _ContractProvider)
        with self.assertRaisesRegex(ValueError, "Unknown vision provider"):
            registry.create(
                VisionProviderSpec(provider="missing", model="fixture"),
                device="cpu",
                dtype=torch.float32,
                image_size=16,
            )

    def test_token_validation_normalizes_supported_shapes(self):
        two_dimensional = torch.zeros(2, 6)
        four_dimensional = torch.zeros(2, 6, 4, 3)

        self.assertEqual(validate_token_features(two_dimensional, source="fixture").shape, (2, 1, 6))
        self.assertEqual(validate_token_features(four_dimensional, source="fixture").shape, (2, 12, 6))

    def test_token_validation_rejects_non_tensor_and_ambiguous_shapes(self):
        with self.assertRaisesRegex(TypeError, "fixture"):
            validate_token_features({"features": torch.zeros(1)}, source="fixture")
        with self.assertRaisesRegex(ValueError, "fixture"):
            validate_token_features(torch.zeros(1, 2, 3, 4, 5), source="fixture")
        with self.assertRaisesRegex(ValueError, "channels"):
            validate_token_features(torch.zeros(1, 2, 0), source="fixture")


if __name__ == "__main__":
    unittest.main()
