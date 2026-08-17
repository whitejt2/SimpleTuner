import unittest

import torch


class DifferentiableTAEDecoderTests(unittest.TestCase):
    def test_disables_inplace_activations_for_auxiliary_backward(self):
        from simpletuner.helpers.models.tae.loader import _disable_inplace_activations

        model = torch.nn.Sequential(
            torch.nn.ReLU(inplace=True),
            torch.nn.Sequential(torch.nn.SiLU(inplace=True)),
        )

        _disable_inplace_activations(model)

        self.assertFalse(model[0].inplace)
        self.assertFalse(model[1][0].inplace)


if __name__ == "__main__":
    unittest.main()
