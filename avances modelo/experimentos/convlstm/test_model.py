import unittest

import torch

from .model import ConvLSTMEncoder


class ConvLSTMTest(unittest.TestCase):
    def test_history_order_gradients_and_independent_windows(self):
        torch.manual_seed(0)
        encoder = ConvLSTMEncoder(8)
        sequence = torch.randn(2, 3, 4, 17, 13, requires_grad=True)
        hour = torch.randn(2, 2, 17, 13)
        features = encoder(sequence, hour)
        self.assertEqual(features.shape, (2, 8, 17, 13))
        torch.testing.assert_close(features[:1], encoder(sequence[:1], hour[:1]))
        reordered = encoder(sequence[:, [1, 0, 2]], hour)
        self.assertFalse(torch.allclose(features, reordered))
        features.square().mean().backward()
        self.assertTrue(torch.isfinite(sequence.grad).all())
        self.assertTrue((sequence.grad.abs().sum((0, 2, 3, 4)) > 0).all())
