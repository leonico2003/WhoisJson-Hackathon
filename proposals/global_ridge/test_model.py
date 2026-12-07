import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from app.conjunto import predecir_conjunto
from app.downscaling import DownscalingCNN, GFS_SHAPE, WRF_SHAPE
from proposals.global_ridge.model import (DeepCNN, GlobalCNN, RidgeCNN, RidgeHourCNN, apply_hourly_wind,
                                          checkpoint, fit_hourly_wind, fit_lowrank, load_model, round_to_half)
from proposals.gpu_sweep import exp


def synthetic(hours=24 * 12, seed=0):
    rng = np.random.default_rng(seed)
    start = datetime(2024, 5, 1)
    times = np.array([(start + timedelta(hours=h)).strftime("%Y%m%d%H") for h in range(hours)])
    x = rng.normal(size=(hours, *GFS_SHAPE)).astype(np.float32) + np.array([70, 280, 0, 0], np.float32)
    y = rng.normal(size=(hours, *WRF_SHAPE)).astype(np.float32) + np.array([70, 280, 0, 0], np.float32)
    static = {"gfs_lats": np.linspace(-8, -10, 17), "gfs_lons": np.linspace(-78.5, -76.5, 13),
              "wrf_lats": np.linspace(-9.8, -8.2, 70), "wrf_lons": np.linspace(-78.2, -76.8, 35),
              "dem": rng.uniform(2000, 6000, size=WRF_SHAPE[:2])}
    return x, y, times, static


class GlobalRidgeTests(unittest.TestCase):
    def test_lowrank_recovers_linear_map(self):
        rng = np.random.default_rng(0)
        true = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 40))
        a = rng.normal(size=(500, 30))
        target = a @ true + 0.01 * rng.normal(size=(500, 40))
        p, q = fit_lowrank(a, target, lambdas=(1e-6,) * 4, rank=3)
        np.testing.assert_allclose(p @ q, true, atol=0.02)

    def test_zero_head_is_global_base_and_reload(self):
        x, y, times, static = synthetic()
        hours = np.array([int(t[8:]) for t in times])
        windows = torch.as_tensor(x[:4, None].repeat(3, axis=1))
        for ridge_base, ridge_input in ((True, False), (False, True)):
            torch.manual_seed(0)
            model = RidgeCNN(8, ridge_input=ridge_input, ridge_base=ridge_base)
            model.set_preprocessing(static, x, y, hours)
            rng = np.random.default_rng(1)
            model.set_ridge(np.ones(4), rng.normal(size=(884, 64)) * 0.01, rng.normal(size=(64, 9800)) * 0.01)
            h = torch.as_tensor(hours[:4])
            base = model.y_clim[h] + model.remapped_anomaly(windows[:, -1], h)
            if ridge_base:
                base = base + model.ridge_correction(windows[:, -1], h)
            torch.testing.assert_close(model(windows, h), base)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "m.pt"
                torch.save(checkpoint(model, (-1, 1, 0)), path)
                back = load_model(path)
                self.assertEqual(back.offsets, (-1, 1, 0))
                torch.testing.assert_close(back(windows, h), model(windows, h))

    def test_deep_unet_shapes_and_reload(self):
        model = DeepCNN(8)
        out = model(torch.zeros(2, 3, *GFS_SHAPE), torch.tensor([0, 12]))
        self.assertEqual(out.shape, (2, *WRF_SHAPE))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.pt"
            torch.save(checkpoint(model), path)
            self.assertIsInstance(load_model(path), DeepCNN)

    def test_trailing_window_matches_direct_mean(self):
        x, y, times, static = synthetic()
        data = exp.Series(x, times, torch.device("cpu"), y)
        rows = np.arange(len(times) - 48)
        trailing = exp.Trailing(data, static, rows)
        row = len(rows) - 1
        gap, length = 3, 5
        bias, x_clim = trailing.window(data.day_t[[row]], data.hours_t[[row]], torch.tensor([gap]), length)
        day = data.day[row]
        pick = [i for i in rows if day - gap - length < data.day[i] <= day - gap and data.hours[i] == data.hours[row]]
        resid = y[pick] - trailing.remap(torch.as_tensor(x[pick])).numpy()
        np.testing.assert_allclose(bias[0].numpy(), resid.mean(0), atol=1e-4)
        np.testing.assert_allclose(x_clim[0].numpy(), x[pick].mean(0), atol=1e-4)

    def test_product_ensemble_average(self):
        x, y, times, static = synthetic()
        hours = np.array([int(t[8:]) for t in times])
        models = []
        with tempfile.TemporaryDirectory() as folder:
            members = []
            for i, offsets in enumerate(((-2, -1, 0), (-1, 1, 0))):
                torch.manual_seed(i)
                model = DownscalingCNN(8, zero_head=False)
                model.set_preprocessing(static, x, y, hours)
                torch.save(checkpoint(model, offsets), Path(folder) / f"m{i}.pt")
                members.append({"archivo": f"m{i}.pt", "peso": 1 + i})
                models.append((model.eval(), offsets))
            (Path(folder) / "conjunto.json").write_text(json.dumps(members), encoding="utf-8")
            actual = predecir_conjunto(x[:30], times[:30], folder)
        expected = 0
        for (model, offsets), weight in zip(models, (1 / 3, 2 / 3)):
            index = exp.offset_indices(times[:30], offsets)
            with torch.no_grad():
                pred = model(torch.as_tensor(x[:30][index]), torch.as_tensor(hours[:30])).numpy()
            pred[..., 0] = pred[..., 0].clip(0, 100)
            expected = expected + weight * pred
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)


    def test_hourly_wind_learns_interaction_and_reloads(self):
        x, y, times, static = synthetic(24 * 20)
        hours = np.array([int(t[8:]) for t in times])
        # Un modo regional dominante en el GFS y un viento que depende de modo x fase del dia.
        mode = np.random.default_rng(3).normal(size=len(x)).astype(np.float32)
        x = x + 3 * mode[:, None, None, None]
        model = RidgeHourCNN(8)
        model.set_preprocessing(static, x, y, hours)

        def remap(a):
            return model.remap(a.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        signal = (mode * np.sin(2 * np.pi * hours / 24))[:, None]
        y_signal = y.copy()
        y_signal[..., 2] += 3 * signal.reshape(-1, 1, 1)
        params = fit_hourly_wind(x, y_signal, hours, remap, modes=8, penalty=1e-3)
        wind = apply_hourly_wind(params, torch.as_tensor(x), torch.as_tensor(hours)).numpy()
        corr = np.corrcoef(wind[..., 0].mean(axis=(1, 2)), signal[:, 0])[0, 1]
        self.assertGreater(corr, 0.8)
        model = RidgeHourCNN(8, modes=8)
        model.set_preprocessing(static, x, y, hours)
        model.set_hourly(params)
        windows = torch.as_tensor(x[:4, None].repeat(3, axis=1))
        h = torch.as_tensor(hours[:4])
        out = model(windows, h)
        base = RidgeCNN.forward(model, windows, h)
        torch.testing.assert_close(out[..., :2], base[..., :2])
        torch.testing.assert_close(out[..., 2:] - base[..., 2:], model.hourly(windows[:, -1], h))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.pt"
            round_to_half(model)
            torch.save(checkpoint(model, half=True), path)
            back = load_model(path)
            self.assertIsInstance(back, RidgeHourCNN)
            torch.testing.assert_close(back(windows, h), model(windows, h))

    def test_global_cnn_starts_as_base_cnn_and_reloads(self):
        x, y, times, static = synthetic()
        hours = np.array([int(t[8:]) for t in times])
        torch.manual_seed(0)
        model = GlobalCNN(16, modes=8, hidden=8)
        model.set_preprocessing(static, x, y, hours)
        model.set_modes(x, hours)
        windows = torch.as_tensor(x[:4, None].repeat(3, axis=1))
        h = torch.as_tensor(hours[:4])
        reference = model.reference(windows[:, -1], h, "corrected")
        torch.testing.assert_close(model(windows, h), reference)
        target = torch.randn(4, *WRF_SHAPE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(3):
            optimizer.zero_grad()
            ((model(windows, h) - target) / model.y_scale).square().mean().backward()
            optimizer.step()
        self.assertGreater(model.film[-1].weight.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.pt"
            round_to_half(model)
            torch.save(checkpoint(model, half=True), path)
            data = torch.load(path, weights_only=True)
            self.assertEqual(data["state_dict"]["film.0.weight"].dtype, torch.float16)
            self.assertEqual(data["state_dict"]["y_clim"].dtype, torch.float32)
            back = load_model(path)
            self.assertIsInstance(back, GlobalCNN)
            torch.testing.assert_close(back(windows, h), model(windows, h))

    def test_half_checkpoint_of_team_cnn_loads_in_app(self):
        x, y, times, static = synthetic()
        hours = np.array([int(t[8:]) for t in times])
        model = DownscalingCNN(16, zero_head=False)
        model.set_preprocessing(static, x, y, hours)
        round_to_half(model)
        windows = torch.as_tensor(x[:3, None].repeat(3, axis=1))
        h = torch.as_tensor(hours[:3])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.pt"
            torch.save(checkpoint(model, half=True), path)
            from app.downscaling import load_model as load_team
            torch.testing.assert_close(load_team(path)(windows, h), model(windows, h))


if __name__ == "__main__":
    unittest.main()
