"""The unknown-object check (wsc/quality_control/openset.py) on cases small enough to work out by hand: the four
scores, AUROC with ties, the threshold, the grouped bootstrap, the feature hook, and the track rule of the
application. CPU only."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.quality_control import openset as O  # noqa: E402


class ScoresTest(unittest.TestCase):
    def test_msp_and_energy(self):
        z = np.array([[0.0, 0.0], [np.log(3.0), 0.0]])
        np.testing.assert_allclose(O.score("msp", None, z), [-0.5, -0.75])
        np.testing.assert_allclose(O.score("energy", None, z), [-np.log(2.0), -np.log(4.0)])

    def test_mahalanobis_by_hand(self):
        # two classes in 2-D, each with deviations (+-1, 0) and (0, +-2): covariance diag(4/8, 16/8) = diag(0.5, 2)
        dev = np.array([[-1, 0], [1, 0], [0, -2], [0, 2]], float)
        f = np.concatenate([dev, dev + 10])
        y = np.array([0] * 4 + [1] * 4)
        stats = O.fit(f, y, 2, ridge=0.0)
        np.testing.assert_allclose(stats["means"], [[0, 0], [10, 10]])
        np.testing.assert_allclose(stats["precision"], np.diag([2.0, 0.5]), atol=1e-6)
        # (2, 4) is nearest class 0: 2^2 * 2 + 4^2 * 0.5 = 16
        self.assertAlmostEqual(float(O.score("mahalanobis", [[2.0, 4.0]], None, stats)[0]), 16.0, places=5)

    def test_knn_distance_to_kth_neighbour(self):
        bank = O.normalise(np.array([[1, 0], [0, 1], [-1, 0]], float))
        stats = {"bank": bank}
        # query along x: neighbours at cos 1, 0, -1 -> 2nd nearest has cos 0, distance sqrt(2)
        self.assertAlmostEqual(float(O.score("knn", [[5.0, 0.0]], None, stats, k=2)[0]), np.sqrt(2.0), places=6)
        self.assertAlmostEqual(float(O.score("knn", [[5.0, 0.0]], None, stats, k=1)[0]), 0.0, places=6)

    def test_unknown_score_name(self):
        with self.assertRaises(ValueError):
            O.score("entropy", None, np.zeros((1, 2)))


class RatesTest(unittest.TestCase):
    def test_auroc_counts_ties_half(self):
        # pairs (known, unknown): (0,1) (0,2) (1,1 tie) (1,2) -> 3.5 / 4
        self.assertAlmostEqual(O.auroc([0, 1], [1, 2]), 0.875)
        self.assertAlmostEqual(O.auroc([0, 0], [1, 1]), 1.0)
        self.assertTrue(np.isnan(O.auroc([], [1])))

    def test_threshold_rejects_the_share_asked_for(self):
        known = np.arange(1, 21, dtype=float)
        thr = O.threshold_for(known, 0.05)
        self.assertEqual(int(np.sum(known > thr)), 1)

    def test_bootstrap_interval(self):
        rng = np.random.default_rng(0)
        known, unknown = rng.normal(0, 1, 200), rng.normal(1, 1, 100)
        lo, hi = O.bootstrap_auroc(known, unknown, np.arange(200) // 4, np.arange(100) // 2, n_boot=200, seed=1)
        self.assertLess(lo, O.auroc(known, unknown))
        self.assertLess(O.auroc(known, unknown), hi)
        self.assertTrue(all(np.isnan(O.bootstrap_auroc([], unknown, [], np.arange(100)))))

    def test_group_means(self):
        means, keys = O.group_means([1, 3, 10], ["b", "b", "a"])
        self.assertEqual(list(keys), ["a", "b"])
        np.testing.assert_allclose(means, [10, 2])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, 2)

    def body(self, x):
        return torch.flatten(nn.functional.adaptive_avg_pool2d(torch.relu(self.conv(x)), 1), 1)

    def forward(self, x):
        return self.fc(self.body(x))


class FeatureHookTest(unittest.TestCase):
    def test_features_are_the_input_of_fc(self):
        from wsc.data.augment import eval_transform
        torch.manual_seed(0)
        m = Tiny().eval()
        crops = np.random.default_rng(0).integers(0, 256, (5, 8, 8, 3), dtype=np.uint8)
        f, z = O.features_and_logits(m, crops, 8, torch.device("cpu"), batch_size=2)
        with torch.no_grad():
            want = m.body(eval_transform(torch.from_numpy(crops), 8)).numpy()
        np.testing.assert_allclose(f, want, atol=1e-5)
        np.testing.assert_allclose(z, m.fc(torch.from_numpy(want)).detach().numpy(), atol=1e-5)
        self.assertEqual(len(m.fc._forward_pre_hooks), 0)         # the hook is removed again


class TrackRuleTest(unittest.TestCase):
    def check(self, threshold):
        c = O.UnknownCheck.__new__(O.UnknownCheck)              # the rule only, without loading a model
        c.threshold, c.sums = threshold, {}
        return c

    def test_a_track_is_flagged_by_its_mean_score(self):
        c = self.check(1.0)
        np.testing.assert_array_equal(c.update([7, 8], [3.0, 0.5]), [True, False])
        # track 7: mean (3 + 0) / 2 = 1.5 still above; track 8: (0.5 + 2.5) / 2 = 1.5 now above
        np.testing.assert_array_equal(c.update([7, 8], [0.0, 2.5]), [True, True])
        np.testing.assert_array_equal(c.update([7], [-3.0]), [False])   # (3 + 0 - 3) / 3 = 0
        self.assertEqual(c.flagged(), {8})

    def test_tracks_seen_once_are_not_counted(self):
        c = self.check(0.0)
        c.update([1, 2], [5.0, 5.0])
        c.update([1], [5.0])
        self.assertEqual(c.flagged(min_crops=2), {1})


if __name__ == "__main__":
    unittest.main()
