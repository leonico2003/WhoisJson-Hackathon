import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app.downscaling import DownscalingCNN, WRF_SHAPE, load_model
from app.ejemplo_producto import predecir_cnn
from proposals.residual_unet.model import ResidualUNetDecoder
from train.cnn import normalized_mse, save_checkpoint


class ResidualUNetTests(unittest.TestCase):
    def test_spatial_alignment(self):
        north, east = torch.meshgrid(torch.linspace(-1, 1, 70), torch.linspace(-1, 1, 35),
                                     indexing="ij")
        ramps = torch.stack((north, east))[None]
        resize = ResidualUNetDecoder.resize
        coarse = resize(ramps, (35, 17))
        torch.testing.assert_close(resize(coarse, (70, 35)), ramps, rtol=0, atol=1e-6)

    def test_residual_training_and_product_reload(self):
        torch.manual_seed(0)
        model = DownscalingCNN(architecture="residual_unet")
        x = torch.randn(2, 3, 17, 13, 4)
        hours = torch.tensor([0, 1])
        pred = model(x, hours)
        self.assertEqual(pred.shape, (2, *WRF_SHAPE))
        torch.testing.assert_close(pred, model.reference(x[:, -1], hours, "corrected"))
        target = torch.randn_like(pred)
        optimizer = torch.optim.AdamW(model.parameters())
        for _ in range(2):
            optimizer.zero_grad()
            normalized_mse(model(x, hours), target, model.y_scale).backward()
            optimizer.step()
        grad = model.decoder.coarse[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            save_checkpoint(path, model)
            actual = predecir_cnn(x[:1].numpy(), np.array(["2024060100"]), path)
            np.testing.assert_array_equal(actual, model(x[:1], hours[:1]).detach().numpy())

    def test_legacy_checkpoint(self):
        model = DownscalingCNN()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save(dict(width=32, base="corrected", state_dict=model.state_dict()), path)
            restored = load_model(path)
            self.assertEqual(restored.architecture, "cnn")
            torch.testing.assert_close(restored.state_dict(), model.state_dict())
