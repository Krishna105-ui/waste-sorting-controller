"""Stream monitor: gate equations against torch, windows and baselines by hand (CPU, a few seconds)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.data.stream import composition, forecast_scores, make_windows  # noqa: E402
from wsc.models.sequence import StreamForecaster, lstm_by_hand, rnn_by_hand  # noqa: E402


class GateEquationsTest(unittest.TestCase):
    def test_lstm_by_hand_equals_torch(self):
        torch.manual_seed(0)
        model = StreamForecaster(24, 8, hidden=16, layers=2, dropout=0.0, cell="lstm").double().eval()
        x = torch.randn(3, 7, 24, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(lstm_by_hand(model.rnn, x), model.rnn(x)[0], atol=1e-12, rtol=0)

    def test_rnn_by_hand_equals_torch(self):
        torch.manual_seed(1)
        model = StreamForecaster(24, 8, hidden=16, layers=1, cell="rnn").double().eval()
        x = torch.randn(2, 5, 24, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(rnn_by_hand(model.rnn, x), model.rnn(x)[0], atol=1e-12, rtol=0)

    def test_parameter_count_of_the_design(self):
        """docs/DESIGN.md 3.6: two layers, hidden 64, 24 features, 8 classes + alert -> 56,905."""
        model = StreamForecaster(24, 8, hidden=64, layers=2, cell="lstm")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 56_905)


class WindowsTest(unittest.TestCase):
    def scene(self, frames, counts):
        counts = np.asarray(counts, dtype=float)
        return {"scene": "s", "frames": np.asarray(frames), "counts": counts, "new": np.zeros_like(counts)}

    def test_windows_targets_and_baselines_by_hand(self):
        # two classes, 6 frames; input 3 frames, horizon 2
        counts = [[1, 0], [1, 1], [0, 2], [2, 0], [1, 1], [0, 0]]
        x, y, pers, mavg, names = make_windows([self.scene(range(10, 16), counts)], 3, 2)
        self.assertEqual(len(y), 2)                                   # starts 0 and 1
        np.testing.assert_allclose(y[0], [3 / 4, 1 / 4])              # frames 3, 4: (2,0) + (1,1)
        np.testing.assert_allclose(pers[0], [1 / 4, 3 / 4])           # last two input frames: (1,1) + (0,2)
        np.testing.assert_allclose(mavg[0], [2 / 5, 3 / 5])           # all three: (2, 3)
        np.testing.assert_allclose(y[1], [0.5, 0.5])                  # frames 4, 5: (1,1) + (0,0)
        self.assertEqual(x.shape, (2, 3, 6))
        np.testing.assert_allclose(x[0, 1], [1, 1, 0, 0, 0.5, 0.5])  # counts, new, shares of frame 11

    def test_windows_skip_gaps_and_empty_futures(self):
        counts = [[1, 0]] * 6
        _, y, _, _, _ = make_windows([self.scene([0, 1, 2, 4, 5, 6], counts)], 2, 1)
        self.assertEqual(len(y), 2)                                   # only windows not touching the gap 2 -> 4
        empty = [[1, 0], [1, 0], [0, 0], [0, 0]]
        _, y, _, _, _ = make_windows([self.scene(range(4), empty)], 2, 1)
        self.assertEqual(len(y), 0)

    def test_scores_by_hand(self):
        truth = np.array([[0.9, 0.1], [0.5, 0.5]])
        pred = np.array([[0.8, 0.2], [0.7, 0.3]])
        s = forecast_scores(pred, truth, [0], alert_share=0.35)
        self.assertAlmostEqual(s["composition_mae_points"], 100 * (0.1 + 0.1 + 0.2 + 0.2) / 4)
        self.assertAlmostEqual(s["purity_mae_points"], 100 * (0.1 + 0.2) / 2)
        self.assertEqual((s["alerts_due"], s["alerts_raised"]), (1, 0))        # contaminant 0.5 > 0.35 only in the 2nd
        self.assertEqual(s["alert_f1"], 0.0)
        self.assertTrue(np.isnan(composition(np.array([0.0, 0.0]))).all())


if __name__ == "__main__":
    unittest.main()
