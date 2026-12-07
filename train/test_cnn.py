"""Pruebas del contrato oficial y de la inferencia compartida."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.downscaling import BASES, VARS, WRF_SHAPE, DownscalingCNN, terrain_gradients
from app.ejemplo_producto import predecir_cnn
from app.gfs_forecast import make_windows
from train.cnn import (
    DEV_START, HOLDOUT_START, Block, evaluate, locate_data, metrics, normalized_mse,
    normalized_rmse, read_training, save_checkpoint, submission_frame, wind_loss,
)


class CNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.directory = locate_data()
        x, y, times, cls.static = read_training(cls.directory)
        fit = times < DEV_START
        dev = (times >= DEV_START) & (times < HOLDOUT_START)
        cls.fit = Block(x[fit], times[fit], y[fit])
        cls.dev = Block(x[dev], times[dev], y[dev])
        cls.model = DownscalingCNN()
        cls.model.set_preprocessing(cls.static, cls.fit.x, cls.fit.y, cls.fit.hours)

    def test_windows_and_split(self):
        times = np.array(["2024060100", "2024060102", "2024060103"])
        x = np.arange(len(times))
        windows, _ = make_windows(x, times)
        np.testing.assert_array_equal(windows, [[0, 0, 0], [0, 1, 1], [2, 1, 2]])
        self.assertEqual(self.fit.times[-1], "2024053023")
        self.assertEqual(self.dev.times[0], DEV_START)
        np.testing.assert_array_equal(self.dev.indices[0], [0, 0, 0])
        self.assertEqual(len(self.fit.times), 2239)
        self.assertEqual(int((self.dev.hours % 3 == 0).sum()), 120)

    def test_remap_and_normalization(self):
        lat, lon = np.meshgrid(self.static["gfs_lats"], self.static["gfs_lons"], indexing="ij")
        wlat, wlon = np.meshgrid(self.static["wrf_lats"], self.static["wrf_lons"], indexing="ij")
        source = np.stack((lat, lon, np.full_like(lat, -3), np.full_like(lat, 2)))
        expected = np.stack((wlat, wlon, np.full_like(wlat, -3), np.full_like(wlat, 2)))
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            model = DownscalingCNN()
            model.load_state_dict(self.model.state_dict())
            model.to(device)
            actual = model.remap(torch.tensor(source[None], device=device)).cpu().numpy()[0]
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
        x, _, _ = self.fit.batch(slice(0, 3), "cpu")
        torch.testing.assert_close((x - self.model.x_mean) / self.model.x_std * self.model.x_std
                                   + self.model.x_mean, x)

    def test_references_loss_and_checkpoint(self):
        x, h, y = self.dev.batch(slice(0, 3), "cpu")
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 54_132)
        for base in BASES:
            model = DownscalingCNN(base=base)
            model.load_state_dict(self.model.state_dict())
            pred = model(x, h)
            self.assertEqual(pred.shape, (3, *WRF_SHAPE))
            self.assertEqual(model(x[:1], h[:1]).shape, (1, *WRF_SHAPE))
            torch.testing.assert_close(pred, model.reference(x[:, -1], h, base), rtol=0, atol=0)
            loss = normalized_mse(pred, y, model.y_scale)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            scale = torch.tensor([1, 1.8, 3.6, 3.6])
            torch.testing.assert_close(loss, normalized_mse(pred * scale, y * scale,
                                                           model.y_scale * scale))
        with tempfile.TemporaryDirectory() as directory:
            model = DownscalingCNN()
            model.load_state_dict(self.model.state_dict())
            with torch.no_grad():
                model.decoder[-1].bias.copy_(torch.tensor([0.25, -0.1, 0.2, -0.3]))
            checkpoint = Path(directory) / "model.pt"
            save_checkpoint(checkpoint, model)
            actual = predecir_cnn(x.numpy(), self.dev.times[:3], checkpoint)
            np.testing.assert_array_equal(actual, model(x, h).detach().numpy())

    def test_normalized_rmse(self):
        scale = torch.tensor([2., 3., 4., 5.], dtype=torch.float64)
        pred = torch.arange(32, dtype=scale.dtype).reshape(2, 2, 2, 4).requires_grad_()
        true = torch.ones_like(pred)
        for n in (1, 2):
            expected = np.mean([
                np.sqrt(np.mean(((pred[:n, ..., c].detach().numpy() - 1) / scale[c].item()) ** 2) + 1e-8)
                for c in range(4)
            ])
            loss = normalized_rmse(pred[:n], true[:n], scale)
            self.assertAlmostEqual(loss.item(), expected)
            units = torch.tensor([1., 1.8, 3.6, 3.6], dtype=scale.dtype)
            torch.testing.assert_close(loss, normalized_rmse(pred[:n] * units, true[:n] * units, scale * units))
        perfect = normalized_rmse(pred, pred.detach(), scale)
        self.assertAlmostEqual(perfect.item(), 1e-4)
        perfect.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred))

    def test_upslope_wind_uses_current_physical_components(self):
        model = DownscalingCNN(upslope_wind=True)
        model.set_preprocessing(self.static, self.fit.x, self.fit.y, self.fit.hours)
        x, h, _ = self.dev.batch(slice(0, 2), "cpu")
        x[:, -1, :, :, 2] = 3
        x[:, -1, :, :, 3] = -2
        captured = []
        hook = model.decoder.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        with torch.no_grad():
            model.decoder[-1].weight.fill_(0.01)
            pred = model(x, h)
        hook.remove()
        self.assertEqual(captured[0].shape, (2, 42, *WRF_SHAPE[:2]))
        expected = 3 * model.terrain_gradient[:, 0] - 2 * model.terrain_gradient[:, 1]
        torch.testing.assert_close(captured[0][:, -1], expected.expand(2, -1, -1))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            save_checkpoint(checkpoint, model)
            np.testing.assert_allclose(predecir_cnn(x.numpy(), self.dev.times[:2], checkpoint),
                                       pred.numpy(), atol=2e-5, rtol=1e-6)

    def test_terrain_and_wind(self):
        lat = self.static["wrf_lats"].astype(float)
        lon = self.static["wrf_lons"].astype(float)
        dem = 6371000 * (0.15 * np.deg2rad(lat[:, None]) - 0.08 * np.deg2rad(lon))
        east, north = terrain_gradients(dem, lat, lon)
        np.testing.assert_allclose(east * np.cos(np.deg2rad(lat[:, None])), -0.08)
        np.testing.assert_allclose(north, 0.15)
        p = torch.zeros(2, 4, requires_grad=True)
        t = torch.zeros_like(p)
        scale = torch.ones(4)
        self.assertEqual(wind_loss(p, t, scale).item(), 0)
        t[:, 2] = 3
        wind_loss(p, t, scale).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(wind_loss(t, t, scale).item(), 0)
        self.assertEqual(wind_loss(-t, t, scale).item(), 2)
        model = DownscalingCNN(slopes=True)
        model.set_preprocessing(self.static, self.fit.x, self.fit.y, self.fit.hours)
        self.assertEqual(tuple(model.dem.shape), (1, 3, 70, 35))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model)
            x, h, _ = self.dev.batch(slice(0, 2), "cpu")
            np.testing.assert_array_equal(predecir_cnn(x.numpy(), self.dev.times[:2], path),
                                          model(x, h).detach().numpy())

    def test_seven_hour_windows_and_checkpoint(self):
        times = np.array(["2024060100", "2024060102", "2024060106"])
        raw = self.dev.x[:3]
        block = Block(raw, times, self.dev.y[:3], window_size=7)
        np.testing.assert_array_equal(block.indices[-1], [0, 2, 1, 2, 2, 2, 2])
        model = DownscalingCNN(window_size=7)
        model.set_preprocessing(self.static, self.fit.x, self.fit.y, self.fit.hours)
        self.assertEqual(model.encoder[0].in_channels, 30)
        with torch.no_grad():
            model.decoder[-1].weight.fill_(0.01)
            x, h, _ = block.batch(slice(None), "cpu")
            expected = model(x, h).numpy()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            save_checkpoint(checkpoint, model)
            np.testing.assert_array_equal(predecir_cnn(raw, times, checkpoint), expected)

    def test_metric(self):
        refs = np.array([16, 4, 9, 25])
        self.assertEqual(metrics(refs * 0, refs, 1)["score"], 1)
        self.assertEqual(metrics(refs, refs, 1)["score"], 0)
        self.assertAlmostEqual(metrics(refs * [4, 1, 1, 1], refs, 1)["score"], -0.25)
        for base, expected in (("clim", 0), ("bilinear", -0.2315108), ("corrected", 0.2478009)):
            result = evaluate(self.model, self.dev, 31, reference=base)
            self.assertAlmostEqual(result["kaggle"]["score"], expected, places=5)
        whole = evaluate(self.model, self.dev, 360, reference="corrected")
        self.assertAlmostEqual(result["kaggle"]["score"], whole["kaggle"]["score"], places=12)

    def test_submission_uses_each_id(self):
        with np.load(self.directory / "test.npz") as archive:
            times = archive["times"].astype(str)
        sample = pd.read_csv(self.directory / "sample_submission.csv", dtype={"id": str})
        sample = sample.sample(frac=1, random_state=0)
        pred = np.arange(len(times) * np.prod(WRF_SHAPE), dtype=np.float32).reshape(
            len(times), *WRF_SHAPE
        )
        frame = submission_frame(sample, pred, times)
        self.assertEqual(len(frame), 646_800)
        self.assertTrue(frame["id"].equals(sample["id"]))
        positions = {t: i for i, t in enumerate(times)}
        for record in frame.iloc[::997].itertuples(index=False):
            stamp, row, col = record.id.split("_")
            self.assertEqual(record[1:], tuple(pred[positions[stamp], int(row), int(col)]))
        with self.assertRaises(ValueError):
            submission_frame(sample.iloc[:-1], pred, times)
        self.assertEqual(tuple(frame.columns), ("id", *VARS))


if __name__ == "__main__":
    unittest.main()
