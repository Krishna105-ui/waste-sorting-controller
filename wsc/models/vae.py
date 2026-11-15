"""Conditional variational autoencoder for 64x64 object crops (docs/DESIGN.md 3.7).

The class label is given to both halves: as constant planes appended to the encoder's input and as
a one-hot vector appended to the latent code. Sampling z ~ N(0, I) with a chosen label therefore
draws crops of that class.

  encoder  four stride-2 convolutions (32, 64, 128, 256 channels), batch norm, leaky ReLU;
           two linear maps to the mean and log-variance of a 64-dimensional Gaussian
  decoder  linear map from [z, label] to 256 x 4 x 4, three transposed convolutions back to 32
           channels, a last one to 3 channels, sigmoid
  loss     binary cross-entropy of the reconstruction, summed over pixels, plus beta times the
           KL divergence KL(N(mu, sigma^2) || N(0, I)) = -1/2 sum(1 + log sigma^2 - mu^2 - sigma^2)

The log-variance is bounded to [-LOGVAR_LIMIT, LOGVAR_LIMIT]. Without the bound the first full run
(2026-11-15) failed at step 9: with beta still 0 nothing holds log sigma^2 down, Adam moved it to 104,
exp(104) overflows float32, and 0 * inf made the loss NaN. With the bound the limit is reached only in
the first epochs; afterwards log sigma^2 stays inside about [-7.5, -0.5] (PROJECT_PROGRESS.md, problem 20).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGVAR_LIMIT = 10.0          # sigma between exp(-5) and exp(5); exp(10) is far from the float32 limit


class ConditionalVAE(nn.Module):
    def __init__(self, num_classes, latent=64, widths=(32, 64, 128, 256), size=64):
        super().__init__()
        self.num_classes, self.latent, self.widths = num_classes, latent, tuple(widths)
        self.side = size // 2 ** len(widths)                                     # 4
        enc, c_in = [], 3 + num_classes
        for w in widths:
            enc += [nn.Conv2d(c_in, w, 4, 2, 1), nn.BatchNorm2d(w), nn.LeakyReLU(0.2, inplace=True)]
            c_in = w
        self.encoder = nn.Sequential(*enc)
        flat = widths[-1] * self.side ** 2
        self.fc_mu = nn.Linear(flat, latent)
        self.fc_logvar = nn.Linear(flat, latent)
        self.fc_dec = nn.Linear(latent + num_classes, flat)
        dec = []
        rev = list(widths[::-1])
        for a, b in zip(rev, rev[1:]):
            dec += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        dec += [nn.ConvTranspose2d(rev[-1], 3, 4, 2, 1)]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x, y):
        onehot = F.one_hot(y, self.num_classes).float()
        planes = onehot[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = torch.flatten(self.encoder(torch.cat([x, planes], 1)), 1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-LOGVAR_LIMIT, LOGVAR_LIMIT)

    def decode(self, z, y):
        onehot = F.one_hot(y, self.num_classes).float()
        h = self.fc_dec(torch.cat([z, onehot], 1)).view(-1, self.widths[-1], self.side, self.side)
        return torch.sigmoid(self.decoder(h))

    def forward(self, x, y, sample=True):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return {"recon": self.decode(z, y), "mu": mu, "logvar": logvar}

    @torch.no_grad()
    def sample(self, y, generator=None):
        z = torch.randn(len(y), self.latent, generator=generator, device=y.device)
        return self.decode(z, y)


def kl_divergence(mu, logvar):
    """KL(N(mu, exp(logvar)) || N(0, I)) per sample, summed over the latent dimensions."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)


def vae_loss(out, x, beta):
    """Per-image means of the reconstruction term (summed over pixels) and the KL term; total = rec + beta KL."""
    rec = F.binary_cross_entropy(out["recon"].clamp(1e-6, 1 - 1e-6), x, reduction="none").sum((1, 2, 3)).mean()
    kl = kl_divergence(out["mu"], out["logvar"]).mean()
    return rec + beta * kl, rec, kl
