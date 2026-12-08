import unittest

import numpy as np
import torch

from .generative import ConditionalFlow
from .spatial import ConvGRU, NAMES, SpatialMember
from .statistical import TreeBank


class FullEnsembleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)

    def test_tree_routing_and_boosting(self):
        # A one-level forest splits the first predictor at zero.
        bank = TreeBank(torch.tensor([[0], [0]]), torch.zeros(2, 1),
                        torch.tensor([[[2.], [5.]], [[4.], [9.]]]), torch.tensor([.5, .5]))
        torch.testing.assert_close(bank(torch.tensor([[-1.], [0.], [2.]])), torch.tensor([[3.], [3.], [7.]]))
        x = np.random.default_rng(0).normal(size=(180, 8)).astype("float32")
        y = np.stack((x[:, 0], x[:, 1]), 1)
        for boosting in (True, False):
            model = TreeBank.fit(x, y, boosting, depth=3, count=12)
            mse = (model(torch.from_numpy(x)).numpy() - y) ** 2
            self.assertLess(mse.mean(), (y ** 2).mean())

    def test_flow_inverse_and_determinant(self):
        flow = ConditionalFlow(8, 4)
        z, context = torch.randn(5, 4), torch.randn(5, 8)
        sample, forward = flow.transform(z, context)
        restored, reverse = flow.transform(sample, context, inverse=True)
        torch.testing.assert_close(restored, z)
        torch.testing.assert_close(forward, -reverse)

    def test_gridded_members_dimensions_gradients_and_order(self):
        gy, gx = torch.meshgrid(torch.linspace(-.8, .8, 70), torch.linspace(-.8, .8, 35), indexing="ij")
        grid = torch.stack((gx, gy), -1)[None]
        sequence = torch.randn(2, 3, 4, 17, 13)
        for name in NAMES:
            with self.subTest(name=name):
                member = SpatialMember(name, grid)
                value = member(sequence, torch.randn(1, 3, 70, 35), torch.randn(2, 2))
                self.assertEqual(value.shape, (2, 70, 35, 2 if name == "wind_terrain" else 4))
                value.square().mean().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in member.parameters()))
        encoder = ConvGRU(4)
        self.assertFalse(torch.allclose(encoder(sequence), encoder(sequence.flip(1))))


if __name__ == "__main__":
    unittest.main()
