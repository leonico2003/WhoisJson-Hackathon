import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app.downscaling import DownscalingCNN
from app.ejemplo_producto import predecir_cnn
from train.cnn import save_checkpoint


class GroupedHeadsTests(unittest.TestCase):
    def test_groups_route_hidden_features_only_to_their_outputs(self):
        for architecture, heads, count in (("two_heads", 2, 54068), ("four_heads", 4, 54036)):
            with self.subTest(architecture=architecture):
                model = DownscalingCNN(architecture=architecture)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                output = model.decoder[-1]
                with torch.no_grad():
                    output.weight.fill_(1)
                hidden = torch.ones(1, 32, 1, 1, requires_grad=True)
                for channel in range(4):
                    grad, = torch.autograd.grad(output(hidden)[0, channel, 0, 0], hidden)
                    expected = torch.zeros_like(hidden)
                    group = channel // (4 // heads)
                    expected[:, group * (32 // heads):(group + 1) * (32 // heads)] = 1
                    torch.testing.assert_close(grad, expected)

    def test_residual_and_app_reload(self):
        x = torch.randn(2, 3, 17, 13, 4)
        hours = torch.tensor([0, 1])
        times = np.array(["2024060100", "2024060101"])
        for architecture in ("two_heads", "four_heads"):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as folder:
                model = DownscalingCNN(architecture=architecture)
                reference = model.reference(x[:, -1], hours, "corrected")
                torch.testing.assert_close(model(x, hours), reference, rtol=0, atol=0)
                with torch.no_grad():
                    model.decoder[-1].weight.normal_()
                expected = model(x, hours).detach()
                self.assertEqual(tuple(expected.shape), (2, 70, 35, 4))
                path = Path(folder) / "model.pt"
                save_checkpoint(path, model)
                np.testing.assert_array_equal(predecir_cnn(x.numpy(), times, path), expected.numpy())
