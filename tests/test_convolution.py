"""2D and 3D convolution helpers (wsc/models/convolution.py), against their definitions. CPU, under a second."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.models import convolution as conv  # noqa: E402


class Conv3dTest(unittest.TestCase):
    def setUp(self):
        self.volume = np.random.default_rng(0).random((6, 9, 11))
        self.kernels = conv.fixed_kernels()

    def test_torch_equals_the_definition(self):
        out = conv.conv3d_torch(self.volume, self.kernels)
        for name, kernel in self.kernels.items():
            np.testing.assert_allclose(out[name], conv.conv3d_reference(self.volume, kernel), atol=1e-12, err_msg=name)
            self.assertEqual(out[name].shape, (4, 9, 11))         # valid in time, same size in space

    def test_a_random_kernel_too(self):
        kernel = np.random.default_rng(1).normal(size=(3, 3, 3))
        out = conv.conv3d_torch(self.volume, {"k": kernel})["k"]
        np.testing.assert_allclose(out, conv.conv3d_reference(self.volume, kernel), atol=1e-12)

    def test_reference_by_hand_at_one_position(self):
        kernel = np.random.default_rng(2).normal(size=(3, 3, 3))
        t, y, x = 1, 4, 5
        by_hand = sum(kernel[a, b, c] * self.volume[t + a, y + b - 1, x + c - 1]
                      for a in range(3) for b in range(3) for c in range(3))
        self.assertAlmostEqual(conv.conv3d_reference(self.volume, kernel)[t, y, x], by_hand, places=12)

    def test_spatial_kernel_is_a_2d_convolution_of_every_frame(self):
        out = conv.conv3d_torch(self.volume, self.kernels)["spatial_edge"]
        for t in range(out.shape[0]):
            np.testing.assert_allclose(out[t], conv.conv2d_torch(self.volume[t + 1], conv.SOBEL_X), atol=1e-12)

    def test_temporal_kernels_see_change_only(self):
        still = np.repeat(self.volume[:1], 6, axis=0)                      # the same frame six times
        out = conv.conv3d_torch(still, self.kernels)
        np.testing.assert_allclose(out["temporal_difference"], 0.0, atol=1e-12)
        np.testing.assert_allclose(out["moving_edge"], 0.0, atol=1e-12)
        np.testing.assert_allclose(out["temporal_mean"], still[1:5], atol=1e-12)
        ramp = np.arange(6, dtype=float)[:, None, None] * 0.1 + np.zeros((6, 9, 11))   # brightness +0.1 per frame
        np.testing.assert_allclose(conv.conv3d_torch(ramp, self.kernels)["temporal_difference"], 0.1, atol=1e-12)

    def test_masks_and_contrast(self):
        mask = conv.box_mask((10, 20), [[4, 4, 8, 6]], scale=2)            # box in a frame twice as large
        self.assertEqual(int(mask.sum()), 4 * 3)
        self.assertTrue(mask[2:5, 2:6].all())
        response = np.where(mask, -3.0, 1.0)
        io = conv.inside_outside(response, mask)
        self.assertEqual((io["inside"], io["outside"], io["ratio"]), (3.0, 1.0, 3.0))


if __name__ == "__main__":
    unittest.main()
