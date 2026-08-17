import os
import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest import mock

import torch

from simpletuner.helpers.training.vision_providers import (
    CRADIO_H_REPOSITORY,
    DEFAULT_CRADIO_H_REVISION,
    CRadioVisionProvider,
    DinoVisionProvider,
    QwenVisionProvider,
    VisionProvider,
    VisionProviderRegistry,
    VisionProviderSpec,
    create_default_vision_provider_registry,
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


class _DummyRadioModel(torch.nn.Module):
    def __init__(self, *, include_adaptor=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.adaptors = torch.nn.ModuleDict()
        self.include_adaptor = include_adaptor
        self.forward_inputs = []

    def get_nearest_supported_resolution(self, height, width):
        return SimpleNamespace(height=16, width=16)

    def forward(self, images):
        self.forward_inputs.append(images.detach().clone())
        backbone = SimpleNamespace(
            summary=torch.ones(images.shape[0], 3, device=images.device, dtype=images.dtype),
            features=torch.ones(images.shape[0], 4, 3, device=images.device, dtype=images.dtype),
        )
        output = {"backbone": backbone}
        if self.include_adaptor:
            output["siglip2-g"] = SimpleNamespace(
                summary=torch.ones(images.shape[0], 5, device=images.device, dtype=images.dtype),
                features=torch.full(
                    (images.shape[0], 4, 5),
                    2.0,
                    device=images.device,
                    dtype=images.dtype,
                ),
            )
        return output


class _DummyDinoModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, images):
        return {
            "x_norm_patchtokens": torch.ones(
                images.shape[0], 2, 4, device=images.device, dtype=images.dtype
            )
        }


class _DummyQwenProcessor:
    image_token = "<image>"
    vision_start_token = "<start>"
    vision_end_token = "<end>"

    def __call__(self, *, images, text, return_tensors):
        self.last_text = text
        return {
            "pixel_values": torch.ones(len(images), 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images)),
        }


class _DummyQwenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def get_image_features(self, *, pixel_values, image_grid_thw, return_dict):
        return SimpleNamespace(
            pooler_output=tuple(
                torch.ones(2, 6, device=pixel_values.device, dtype=pixel_values.dtype)
                for _ in range(image_grid_thw.shape[0])
            )
        )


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


class LegacyVisionProviderTests(unittest.TestCase):
    def test_dino_provider_preserves_legacy_loader_and_patch_tokens(self):
        model = _DummyDinoModel()
        provider = DinoVisionProvider(
            VisionProviderSpec.parse("dino_v2_g"),
            device="cpu",
            dtype=torch.bfloat16,
            image_size=8,
        )

        with mock.patch("torch.hub.load", return_value=model) as hub_load:
            provider.load()
            processed = provider.preprocess(torch.ones(2, 3, 4, 4))
            features = provider.forward_features(processed)

        hub_load.assert_called_once_with("facebookresearch/dinov2", "dinov2_vitg14")
        self.assertEqual(provider.dtype, torch.float32)
        self.assertEqual(provider.hidden_size, 4)
        self.assertEqual(features.shape, (2, 2, 4))
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_qwen_provider_preserves_transformers_visual_feature_path(self):
        processor = _DummyQwenProcessor()
        model = _DummyQwenModel()
        provider = QwenVisionProvider(
            VisionProviderSpec.parse("qwen3-vl-4b"),
            device="cpu",
            dtype=torch.bfloat16,
            image_size=8,
        )

        with (
            mock.patch("transformers.AutoProcessor.from_pretrained", return_value=processor) as processor_load,
            mock.patch("transformers.Qwen3VLModel.from_pretrained", return_value=model) as model_load,
        ):
            provider.load()
            processed = provider.preprocess(torch.rand(2, 3, 4, 4))
            features = provider.forward_features(processed)

        processor_load.assert_called_once_with("Qwen/Qwen3-VL-4B-Instruct")
        model_load.assert_called_once_with("Qwen/Qwen3-VL-4B-Instruct", torch_dtype=torch.float32)
        self.assertEqual(provider.dtype, torch.float32)
        self.assertEqual(provider.hidden_size, 6)
        self.assertEqual(features.shape, (2, 2, 6))
        self.assertEqual(processor.last_text, ["<start><image><end>", "<start><image><end>"])


class CRadioVisionProviderTests(unittest.TestCase):
    def _make_provider(self, value="radio:c-radio_v4-h:adaptor=siglip2-g", **kwargs):
        return CRadioVisionProvider(
            VisionProviderSpec.parse(value),
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            image_size=18,
            **kwargs,
        )

    def test_load_uses_pinned_huggingface_repository_and_attaches_visual_adaptor(self):
        model = _DummyRadioModel()
        provider = self._make_provider()

        with (
            mock.patch("transformers.AutoModel.from_pretrained", return_value=model) as from_pretrained,
            mock.patch.object(CRadioVisionProvider, "_attach_adaptor", autospec=True) as attach_adaptor,
        ):
            loaded = provider.load()

        self.assertIs(loaded, provider)
        from_pretrained.assert_called_once_with(
            CRADIO_H_REPOSITORY,
            revision=DEFAULT_CRADIO_H_REVISION,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        attach_adaptor.assert_called_once_with(provider, model)
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertEqual(next(model.parameters()).dtype, torch.bfloat16)
        self.assertEqual(provider.hidden_size, 5)
        self.assertEqual(provider.image_size, 16)

    def test_visual_adaptor_is_restored_from_cached_huggingface_checkpoint(self):
        provider = self._make_provider()
        model = _DummyRadioModel()
        adaptor = torch.nn.Linear(1, 1)
        adaptor_factory = mock.Mock(return_value=adaptor)
        args = SimpleNamespace(
            teachers=[
                {
                    "name": "siglip2-g",
                    "type": "siglip2",
                    "spatial_mlp_version": "attn",
                    "use_summary": True,
                }
            ],
            cls_token_per_teacher=True,
            mlp_version="v2",
            spectral_heads=False,
        )
        state_dict = {
            "_heads.0.weight": torch.ones(1),
            "_feature_projections.0.weight": torch.ones(1),
        }

        with (
            mock.patch("huggingface_hub.hf_hub_download", return_value="/cache/radio.pth") as download,
            mock.patch(
                "torch.load",
                return_value={"args": args, "state_dict_ema": state_dict},
            ) as torch_load,
            mock.patch("timm.models.clean_state_dict", return_value=state_dict),
            mock.patch(
                "importlib.import_module",
                return_value=SimpleNamespace(GenericAdaptor=adaptor_factory),
            ) as import_module,
        ):
            provider._attach_adaptor(model)

        download.assert_called_once_with(
            repo_id=CRADIO_H_REPOSITORY,
            filename="c-radio_v4-h_half.pth.tar",
            revision=DEFAULT_CRADIO_H_REVISION,
        )
        torch_load.assert_called_once_with(
            "/cache/radio.pth",
            map_location="cpu",
            weights_only=False,
        )
        import_module.assert_called_once_with(f"{model.__class__.__module__.rsplit('.', 1)[0]}.adaptor_generic")
        adaptor_factory.assert_called_once()
        adaptor_args = adaptor_factory.call_args.args
        self.assertIs(adaptor_args[0], args)
        self.assertEqual(adaptor_args[1]["name"], "siglip2-g")
        self.assertEqual(
            set(adaptor_args[2]),
            {"summary.weight", "feature.weight"},
        )
        self.assertIs(model.adaptors["siglip2-g"], adaptor)
        self.assertEqual(adaptor.head_idx, 0)

    def test_explicit_revision_is_passed_to_huggingface(self):
        revision = "4eb276165b40eabcbb3f515cce2463535390a2eb"
        provider = self._make_provider(
            f"radio:c-radio_v4-h:adaptor=siglip2-g:revision={revision}"
        )

        with (
            mock.patch("transformers.AutoModel.from_pretrained", return_value=_DummyRadioModel()) as from_pretrained,
            mock.patch.object(CRadioVisionProvider, "_attach_adaptor", autospec=True),
        ):
            provider.load()

        self.assertEqual(from_pretrained.call_args.kwargs["revision"], revision)

    def test_load_is_idempotent_and_reuses_huggingface_cache(self):
        provider = self._make_provider()

        with (
            mock.patch("transformers.AutoModel.from_pretrained", return_value=_DummyRadioModel()) as from_pretrained,
            mock.patch.object(CRadioVisionProvider, "_attach_adaptor", autospec=True),
        ):
            self.assertIs(provider.load(), provider)
            self.assertIs(provider.load(), provider)

        from_pretrained.assert_called_once()
        self.assertNotIn("force_download", from_pretrained.call_args.kwargs)

    def test_preprocess_clamps_and_resizes_to_supported_resolution(self):
        provider = self._make_provider()
        provider.model = _DummyRadioModel().to(dtype=torch.bfloat16)
        images = torch.linspace(-1, 2, steps=3 * 9 * 7).reshape(1, 3, 9, 7)

        processed = provider.preprocess(images)

        self.assertEqual(processed.shape, (1, 3, 16, 16))
        self.assertEqual(processed.dtype, torch.bfloat16)
        self.assertGreaterEqual(processed.min().item(), 0.0)
        self.assertLessEqual(processed.max().item(), 1.0)

    def test_forward_features_selects_exact_adaptor_spatial_tokens(self):
        provider = self._make_provider()
        provider.model = _DummyRadioModel().to(dtype=torch.bfloat16)
        images = torch.zeros(2, 3, 16, 16, dtype=torch.bfloat16)

        features = provider.forward_features(images)

        self.assertEqual(features.shape, (2, 4, 5))
        self.assertTrue(torch.all(features == 2.0))

    def test_missing_or_ambiguous_adaptor_output_is_fatal(self):
        provider = self._make_provider()
        provider.model = _DummyRadioModel(include_adaptor=False).to(dtype=torch.bfloat16)

        with self.assertRaisesRegex(RuntimeError, "siglip2-g"):
            provider.forward_features(torch.zeros(1, 3, 16, 16, dtype=torch.bfloat16))

        provider.model = mock.Mock(return_value={"siglip2-g": torch.zeros(1, 4, 5)})
        with self.assertRaisesRegex(TypeError, "spatial features"):
            provider.forward_features(torch.zeros(1, 3, 16, 16, dtype=torch.bfloat16))

    def test_load_errors_are_actionable_and_never_fall_back(self):
        errors = (
            (OSError("gated repository"), "access"),
            (ImportError("custom model API changed"), "Transformers"),
            (torch.OutOfMemoryError("CUDA out of memory"), "memory"),
        )

        for error, message in errors:
            with self.subTest(error=type(error).__name__):
                provider = self._make_provider()
                with (
                    mock.patch("transformers.AutoModel.from_pretrained", side_effect=error) as from_pretrained,
                    mock.patch("torch.hub.load") as torch_hub_load,
                    self.assertRaisesRegex(RuntimeError, message),
                ):
                    provider.load()
                from_pretrained.assert_called_once()
                torch_hub_load.assert_not_called()

    def test_close_releases_model_reference(self):
        provider = self._make_provider()
        provider.model = _DummyRadioModel()
        provider.hidden_size = 5

        provider.close()

        self.assertIsNone(provider.model)
        self.assertIsNone(provider.hidden_size)

    def test_default_registry_exposes_radio_provider(self):
        registry = create_default_vision_provider_registry()
        provider = registry.create(
            "radio:c-radio_v4-h:adaptor=siglip2-g",
            device="cpu",
            dtype=torch.bfloat16,
            image_size=16,
        )

        self.assertIsInstance(provider, CRadioVisionProvider)

    @unittest.skipUnless(
        os.environ.get("SIMPLETUNER_RUN_MODEL_DOWNLOAD_TESTS") == "1",
        "set SIMPLETUNER_RUN_MODEL_DOWNLOAD_TESTS=1 to download C-RADIO",
    )
    def test_network_model_load_and_forward(self):
        if not torch.cuda.is_available():
            self.skipTest("C-RADIO network smoke test requires CUDA")
        provider = CRadioVisionProvider(
            VisionProviderSpec.parse("radio:c-radio_v4-h:adaptor=siglip2-g"),
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            image_size=16,
        ).load()
        try:
            features = provider.forward_features(
                provider.preprocess(torch.rand(1, 3, 16, 16))
            )
            self.assertEqual(features.ndim, 3)
            self.assertEqual(features.shape[-1], provider.hidden_size)
        finally:
            provider.close()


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
