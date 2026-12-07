import unittest

import numpy as np

from proposals.calibrated_ensemble.compare import PRIOR, calibration_terms, weights_from_terms


class CalibrationTests(unittest.TestCase):
    def test_identical_predictions_keep_equal_weights(self):
        truth = np.zeros((2, 1, 1, 4))
        cnn = np.ones_like(truth)
        terms = calibration_terms(cnn, cnn, truth, cnn)
        for weights in weights_from_terms([terms]).values():
            np.testing.assert_array_equal(weights, np.full(4, PRIOR))

    def test_unequal_units_and_opposite_skill(self):
        cnn = np.zeros((2, 1, 1, 4))
        ridge = np.broadcast_to([100., 1., 10., 2.], cnn.shape)
        truth = ridge.copy()
        truth[..., ::2] = 0
        terms = calibration_terms(cnn, ridge, truth, truth + ridge)
        weights = weights_from_terms([terms])["per_channel"]
        np.testing.assert_array_equal(weights, [0., 1., 0., 1.])
