import unittest

import numpy as np
import torch

from app.downscaling import GFS_SHAPE, WRF_SHAPE
from app.windowing import window_indices
from proposals.temporal_embedding.model import TemporalEmbedding


class TemporalTests(unittest.TestCase):
    def test_lags_at_midnight_and_after_gap(self):
        model = TemporalEmbedding()
        model.scale.fill_(1)
        model.projection[0, 0] = 1
        times = ["2024040123", "2024040200", "2024040202", "2024040203"]
        x = torch.zeros(4, *GFS_SHAPE)
        x[:, 0, 0, 0] = torch.tensor([2., 4., 7., 8.])
        indices, hours = window_indices(times)
        windows = x[indices]
        features = model.window_features(windows, torch.as_tensor(hours))
        np.testing.assert_array_equal(features[:, [0, 48, 96]].numpy(),
                                      [[2, 0, 0], [4, 2, 0], [7, 0, 3], [8, 1, 0]])
        model.weights[48, 0] = 1
        restored = TemporalEmbedding()
        restored.load_state_dict(model.checkpoint()["state_dict"])
        prediction = restored(windows, torch.as_tensor(hours))
        self.assertEqual(tuple(prediction.shape), (4, *WRF_SHAPE))
        torch.testing.assert_close(prediction, model(windows, torch.as_tensor(hours)))
