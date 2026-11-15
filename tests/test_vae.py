"""Conditional VAE: size of the design, KL by hand, learning on one batch (CPU, a few seconds)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from wsc.models.vae import LOGVAR_LIMIT, ConditionalVAE, kl_divergence, vae_loss  # noqa: E402


class VAETest(unittest.TestCase):
    def test_parameter_count_of_the_design(self):
        self.assertEqual(sum(p.numel() for p in ConditionalVAE(8).parameters()), 2_208_963)

    def test_kl_by_hand(self):
        mu = torch.tensor([[0.0, 1.0]])
        logvar = torch.tensor([[0.0, math.log(4.0)]])
        # dimension 1: N(0,1) -> 0; dimension 2: mu 1, var 4 -> 0.5 (4 + 1 - 1 - ln 4)
        self.assertAlmostEqual(float(kl_divergence(mu, logvar)[0]), 0.5 * (4 + 1 - 1 - math.log(4)), places=5)

    def test_log_variance_is_bounded_and_the_loss_stays_finite(self):
        # problem 20: log sigma^2 of 104 made exp() overflow and, with beta 0, the loss 0 * inf = NaN
        vae = ConditionalVAE(2)
        with torch.no_grad():
            vae.fc_logvar.bias.fill_(200.0)
        x = torch.rand(2, 3, 64, 64)
        out = vae(x, torch.tensor([0, 1]))
        self.assertLessEqual(float(out["logvar"].max()), LOGVAR_LIMIT)
        for beta in (0.0, 1.0):
            loss, _, kl = vae_loss(out, x, beta)
            self.assertTrue(math.isfinite(float(loss)) and math.isfinite(float(kl)), f"beta {beta}")

    def test_shapes_and_conditioning(self):
        vae = ConditionalVAE(3).eval()
        x = torch.rand(2, 3, 64, 64)
        out = vae(x, torch.tensor([0, 2]))
        self.assertEqual(tuple(out["recon"].shape), (2, 3, 64, 64))
        self.assertTrue(bool(((out["recon"] >= 0) & (out["recon"] <= 1)).all()))
        z = torch.zeros(2, 64)
        a, b = vae.decode(z, torch.tensor([0, 1]))
        self.assertGreater(float((a - b).abs().max()), 0.0, "the label must change the output")

    def test_learns_one_batch(self):
        torch.manual_seed(0)
        vae = ConditionalVAE(2)
        x = torch.rand(8, 3, 64, 64).round()
        y = torch.tensor([0, 1] * 4)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
        first = None
        for _ in range(40):
            loss, rec, kl = vae_loss(vae(x, y), x, beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first or float(rec.detach())
        self.assertLess(float(rec), 0.7 * first)

    def test_concat_of_real_and_synthetic_crops(self):
        from run_vae import Concat
        a = np.arange(5)[:, None] * np.ones((1, 2))
        b = 100 + np.arange(3)[:, None] * np.ones((1, 2))
        c = Concat(a, b)
        self.assertEqual(len(c), 8)
        np.testing.assert_array_equal(c[np.array([1, 4, 5, 7])][:, 0], [1, 4, 100, 102])


if __name__ == "__main__":
    unittest.main()
