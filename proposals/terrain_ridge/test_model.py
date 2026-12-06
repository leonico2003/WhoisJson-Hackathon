import unittest

import numpy as np
import torch

from app.downscaling import GFS_SHAPE
from proposals.terrain_ridge.model import TerrainRidge, directional_shelter, vapor_deficit


class TerrainRidgeTests(unittest.TestCase):
    def test_windward_sector_and_edges(self):
        dem = np.zeros((3, 3))
        dem[1, 2] = 1000
        maps = directional_shelter({"dem": dem, "wrf_lats": [-10, -9.99, -9.98],
                                    "wrf_lons": [-78, -77.99, -77.98]}, radius_m=1200)
        self.assertTrue(np.isfinite(maps).all())
        self.assertGreater(maps[0, 1, 1], 0.9)
        self.assertEqual(maps[4, 1, 1], 0)
        self.assertTrue((maps[:, 1, 2] == 0).all())

    def test_shelter_uses_upwind_and_neutral_calm(self):
        model = TerrainRidge(shelter=True)
        model.barriers[0].fill_(0.7)
        x = torch.zeros(3, *GFS_SHAPE)
        x[:, :, :, 2] = torch.tensor([-2., 2., -0.5])[:, None, None]
        sheltered = model.predictors(x)[:, 0, 0, -1]
        torch.testing.assert_close(sheltered, torch.tensor([1.4, 0., 0.]))

    def test_vpd_units_and_saturation(self):
        x = torch.tensor([[100., 273.15, 0., 0.], [50., 273.15, 0., 0.]])
        torch.testing.assert_close(vapor_deficit(x), torch.tensor([0., 0.3054]))
