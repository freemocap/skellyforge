import unittest
import numpy as np
from bootstrap_geometry import consensus_views


class ConsensusTests(unittest.TestCase):
    def test_isolated_bad_camera_is_rejected(self):
        np.testing.assert_array_equal(consensus_views([.8,.82,.79,.3]),[True,True,True,False])
    def test_uniformly_bad_fit_cannot_pass_by_relative_agreement(self):
        self.assertFalse(consensus_views([.2,.21,.2,.2]).any())
    def test_small_camera_differences_are_not_outliers(self):
        self.assertTrue(consensus_views([.8,.8,.8,.79]).all())


if __name__=='__main__':unittest.main()
