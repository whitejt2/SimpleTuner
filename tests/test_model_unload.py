import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simpletuner.helpers.models.common import ImageModelFoundation


class ModelUnloadTests(unittest.TestCase):
    def test_bitsandbytes_main_model_is_released_without_unsupported_device_move(self):
        quantized_model = Mock(is_loaded_in_4bit=True, is_loaded_in_8bit=False)
        foundation = SimpleNamespace(
            model=quantized_model,
            controlnet=None,
            pipelines={},
            unload_vae=Mock(),
            unload_text_encoder=Mock(),
            _close_crepa_regularizer=Mock(),
            _close_identity_anchor_regularizer=Mock(),
            _close_dense_anchor_regularizer=Mock(),
            _is_bitsandbytes_model=ImageModelFoundation._is_bitsandbytes_model,
        )

        with patch("simpletuner.helpers.caching.memory.reclaim_memory"):
            ImageModelFoundation.unload(foundation)

        quantized_model.to.assert_not_called()
        self.assertIsNone(foundation.model)


if __name__ == "__main__":
    unittest.main()
