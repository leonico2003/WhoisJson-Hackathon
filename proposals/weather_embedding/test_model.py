import tempfile
import unittest
from pathlib import Path

import torch

from app.downscaling import GFS_SHAPE, WRF_SHAPE, load_model, model_from_checkpoint
from proposals.weather_embedding.model import WeatherEmbedding


class EmbeddingTests(unittest.TestCase):
    def test_seed_average_keeps_one_third_for_ridge(self):
        def constant(value):
            model = WeatherEmbedding(0)
            model.scale.fill_(1)
            model.y_clim.fill_(value)
            return model.checkpoint()

        replicas = [constant(value) for value in (1, 4, 7)]
        group = {"architecture": "weather_average", "members": replicas}
        checkpoint = {"architecture": "weather_average", "members": [group, group, constant(10)]}
        output = model_from_checkpoint(checkpoint)(torch.zeros(1, 3, *GFS_SHAPE), torch.tensor([2]))
        torch.testing.assert_close(output, torch.full((1, *WRF_SHAPE), 6.))

    def test_diurnal_features(self):
        model = WeatherEmbedding(2)
        model.scale.fill_(1)
        model.projection[0, 0] = 1
        inputs = torch.ones(3, *GFS_SHAPE)
        modes = model.features(inputs, torch.tensor([0, 6, 12]))
        self.assertEqual(modes.shape, (3, 240))
        torch.testing.assert_close(modes[:, 48], torch.tensor([1., 0., -1.]))
        torch.testing.assert_close(modes[:, 96], torch.tensor([0., 1., 0.]))
        torch.testing.assert_close(modes[:, 144], torch.tensor([1., -1., 1.]))

    def test_physical_average_after_reload(self):
        members = []
        for value in (1., 4., 10.):
            model = WeatherEmbedding(0)
            model.scale.fill_(1)
            model.y_clim.fill_(value)
            members.append(model.checkpoint())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ensemble.pt"
            torch.save({"architecture": "weather_average", "members": members}, path)
            loaded = load_model(path)
            result = loaded(torch.zeros(2, 3, *GFS_SHAPE), torch.tensor([0, 23]))
            torch.testing.assert_close(result, torch.full((2, *WRF_SHAPE), 5.))
