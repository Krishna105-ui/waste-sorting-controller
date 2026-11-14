"""Sequence models of the stream monitor: a stacked LSTM and a single-layer tanh RNN.

Both read a window of per-frame stream features and predict, from their last hidden state, the
class composition of the next frames (logits over the classes) and a contamination-alert logit.
Training uses torch's nn.LSTM / nn.RNN; `lstm_by_hand` and `rnn_by_hand` write the same
computation out gate by gate and are checked against them in tests/test_sequence.py:

  LSTM   i = s(W_ii x + b_ii + W_hi h + b_hi)     input gate
         f = s(W_if x + b_if + W_hf h + b_hf)     forget gate
         g = tanh(W_ig x + b_ig + W_hg h + b_hg)  candidate
         o = s(W_io x + b_io + W_ho h + b_ho)     output gate
         c' = f * c + i * g,   h' = o * tanh(c')
  RNN    h' = tanh(W_ih x + b_ih + W_hh h + b_hh)
(s is the logistic sigmoid; torch stores the four LSTM gates stacked in the order i, f, g, o.)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class StreamForecaster(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64, layers=2, dropout=0.2, cell="lstm"):
        super().__init__()
        self.cell = cell
        if cell == "lstm":
            self.rnn = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        elif cell == "rnn":
            self.rnn = nn.RNN(n_features, hidden, layers, batch_first=True, nonlinearity="tanh",
                              dropout=dropout if layers > 1 else 0.0)
        else:
            raise ValueError(f"unknown cell {cell!r}")
        self.drop = nn.Dropout(dropout)
        self.composition = nn.Linear(hidden, n_classes)
        self.alert = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        last = self.drop(h[:, -1])
        return {"composition": self.composition(last), "alert": self.alert(last).squeeze(-1)}


def lstm_by_hand(lstm, x):
    """Output sequence of a (batch_first) nn.LSTM, recomputed from its weights with the gate equations."""
    b = x.shape[0]
    out = x
    for layer in range(lstm.num_layers):
        w_ih, w_hh = getattr(lstm, f"weight_ih_l{layer}"), getattr(lstm, f"weight_hh_l{layer}")
        b_ih, b_hh = getattr(lstm, f"bias_ih_l{layer}"), getattr(lstm, f"bias_hh_l{layer}")
        n = lstm.hidden_size
        h = torch.zeros(b, n, dtype=x.dtype)
        c = torch.zeros(b, n, dtype=x.dtype)
        steps = []
        for t in range(out.shape[1]):
            z = out[:, t] @ w_ih.T + b_ih + h @ w_hh.T + b_hh
            i, f, g, o = torch.sigmoid(z[:, :n]), torch.sigmoid(z[:, n:2 * n]), torch.tanh(z[:, 2 * n:3 * n]), \
                torch.sigmoid(z[:, 3 * n:])
            c = f * c + i * g
            h = o * torch.tanh(c)
            steps.append(h)
        out = torch.stack(steps, 1)
    return out


def rnn_by_hand(rnn, x):
    b = x.shape[0]
    out = x
    for layer in range(rnn.num_layers):
        w_ih, w_hh = getattr(rnn, f"weight_ih_l{layer}"), getattr(rnn, f"weight_hh_l{layer}")
        b_ih, b_hh = getattr(rnn, f"bias_ih_l{layer}"), getattr(rnn, f"bias_hh_l{layer}")
        h = torch.zeros(b, rnn.hidden_size, dtype=x.dtype)
        steps = []
        for t in range(out.shape[1]):
            h = torch.tanh(out[:, t] @ w_ih.T + b_ih + h @ w_hh.T + b_hh)
            steps.append(h)
        out = torch.stack(steps, 1)
    return out
