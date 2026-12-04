import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app.downscaling import DownscalingCNN
from app.ejemplo_producto import predecir_cnn
from train.cnn import normalized_mse, save_checkpoint


class SpatialRidgeTests(unittest.TestCase):
    def test_local_cross_variable_fit_and_product(self):
        # Columnas ortogonales, escalas diferentes y un predictor sin anomalía.
        h = np.tile(np.arange(24), 2)
        a = (-1.0) ** h
        b = (-1.0) ** (h // 2)
        signs = np.column_stack((a, b, a * b, np.zeros_like(a)))
        anomalies = signs * np.repeat([1, -1], 24)[:, None] * [2, 3, 4, 1]
        x = np.broadcast_to((anomalies + h[:, None])[:, None, None], (48, 17, 13, 4)).astype("f")
        coefficients = np.broadcast_to(np.eye(4), (70, 35, 4, 4)).copy()
        coefficients[:, :, 3] = 0
        coefficients[:35, :, 0, 3] = 2
        coefficients[35:, :, 0, 3] = -1
        y = (np.einsum("bi,hwio->bhwo", anomalies, coefficients) + h[:, None, None, None]).astype("f")
        static = dict(gfs_lats=np.linspace(2, -2, 17), gfs_lons=np.linspace(0, 4, 13),
                      wrf_lats=np.linspace(-1, 1, 70), wrf_lons=np.linspace(1, 3, 35),
                      dem=np.arange(2450).reshape(70, 35))
        model = DownscalingCNN(width=4, architecture="spatial_ridge")
        model.set_preprocessing(static, x, y, h)
        regional = coefficients.mean(axis=(0, 1)) / 1.01
        expected = (coefficients + 0.25 * regional) / 1.25
        np.testing.assert_allclose(model.ridge.weights.numpy(), expected, atol=2e-6, rtol=0)
        windows = torch.from_numpy(x[:2]).unsqueeze(1).expand(-1, 3, -1, -1, -1)
        hours = torch.from_numpy(h[:2])
        pred = model(windows, hours)
        expected_output = np.einsum("bi,hwio->bhwo", anomalies[:2], expected) + h[:2, None, None, None]
        np.testing.assert_allclose(pred.detach().numpy(), expected_output, atol=3e-6)
        normalized_mse(pred, torch.from_numpy(y[:2]), model.y_scale).backward()
        self.assertTrue(torch.isfinite(model.decoder[-1].weight.grad).all())
        self.assertGreater(model.decoder[-1].bias.grad.norm().item(), 0)
        self.assertFalse(model.ridge.weights.requires_grad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model)
            actual = predecir_cnn(windows.numpy(), np.array(["2024050100", "2024050101"]), path)
            np.testing.assert_array_equal(actual, pred.detach().numpy())
