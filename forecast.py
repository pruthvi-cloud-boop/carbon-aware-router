"""Deep-learning carbon-intensity forecasters (PyTorch).

Two models, both mapping the last L hours of (normalised) intensity to the next H hours:
  * DLinear  - trend/seasonal decomposition + two linear layers (tiny, very cheap)
  * LSTM     - 2-layer LSTM encoder + linear head

A single model is trained on all regions pooled (each region z-scored with train statistics).
A seasonal-naive baseline ("same hour yesterday") is provided for comparison.
"""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from numpy.lib.stride_tricks import sliding_window_view

L = 72  # look-back window (hours)
H = 24  # forecast horizon (hours)

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


class DLinear(nn.Module):
    def __init__(self, in_len: int = L, out_len: int = H, kernel: int = 25):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(in_len, out_len)
        self.seasonal = nn.Linear(in_len, out_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L)
        pad = (self.kernel - 1) // 2
        xp = Fn.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        trend = Fn.avg_pool1d(xp, self.kernel, stride=1).squeeze(1)
        return self.trend(trend) + self.seasonal(x - trend)


class LSTMForecaster(nn.Module):
    def __init__(self, out_len: int = H, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, out_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L)
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1])


def build_model(kind: str) -> nn.Module:
    return DLinear() if kind.lower() == "dlinear" else LSTMForecaster()


def _windows(series: np.ndarray):
    w = sliding_window_view(series, L + H)
    return w[:, :L], w[:, L:]


def fit_and_forecast(values: np.ndarray, train_hours: int, kind: str = "dlinear", epochs: int = 25,
                     seed: int = 0, progress: Callable[[float], None] | None = None):
    """Train on values[:train_hours] and forecast for every hour of the evaluation window.

    values: (T_total, R) hourly intensities.
    Returns (F, history) where F has shape (R, T_eval, H): F[r, i, j] is the forecast made at
    evaluation hour i (using data up to and including hour i) for hour i + j + 1.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T, R = values.shape
    mu = values[:train_hours].mean(0)
    sd = values[:train_hours].std(0) + 1e-6
    norm = ((values - mu) / sd).astype(np.float32)

    xs_tr, ys_tr, xs_va, ys_va = [], [], [], []
    for r in range(R):
        x, y = _windows(norm[:train_hours, r])
        cut = int(len(x) * 0.9)
        xs_tr.append(x[:cut]); ys_tr.append(y[:cut])
        xs_va.append(x[cut:]); ys_va.append(y[cut:])
    Xtr = torch.tensor(np.concatenate(xs_tr)); Ytr = torch.tensor(np.concatenate(ys_tr))
    Xva = torch.tensor(np.concatenate(xs_va)); Yva = torch.tensor(np.concatenate(ys_va))

    model = build_model(kind)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3 if kind.lower() == "dlinear" else 2e-3)
    history = {"train": [], "val": []}
    bs = 256
    for ep in range(epochs):
        model.train()
        perm = torch.tensor(rng.permutation(len(Xtr)))
        losses = []
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = Fn.l1_loss(model(Xtr[b]), Ytr[b])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val = Fn.l1_loss(model(Xva), Yva).item()
        history["train"].append(float(np.mean(losses)))
        history["val"].append(val)
        if progress:
            progress((ep + 1) / epochs)

    # forecasts for every evaluation hour
    T_eval = T - train_hours
    F = np.zeros((R, T_eval, H), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for r in range(R):
            w = sliding_window_view(norm[:, r], L)  # window ending at t0 starts at t0-L+1
            x = torch.tensor(w[train_hours - L + 1: T - L + 1])
            pred = model(x).numpy()
            F[r] = np.clip(pred * sd[r] + mu[r], 1.0, None)
    n_params = int(sum(p.numel() for p in model.parameters()))
    history["n_params"] = n_params
    return F, history


def seasonal_naive(values: np.ndarray, train_hours: int) -> np.ndarray:
    """Forecast for hour t0+j (j=1..H) = observed value 24h earlier (needs H <= 24)."""
    T, R = values.shape
    T_eval = T - train_hours
    F = np.zeros((R, T_eval, H), dtype=np.float32)
    for i in range(T_eval):
        t0 = train_hours + i
        for j in range(1, H + 1):
            F[:, i, j - 1] = values[t0 + j - 24 * int(np.ceil(j / 24)), :]
    return F


def oracle_forecast(values: np.ndarray, train_hours: int) -> np.ndarray:
    T, R = values.shape
    T_eval = T - train_hours
    idx = np.minimum(train_hours + np.arange(T_eval)[:, None] + 1 + np.arange(H)[None, :], T - 1)
    return values.T[:, idx].astype(np.float32)


def evaluate(values: np.ndarray, train_hours: int, forecasts: dict[str, np.ndarray]):
    """MAE per region and per horizon step for each forecast set. Returns dict of dicts."""
    T, R = values.shape
    T_eval = T - train_hours
    idx = train_hours + np.arange(T_eval)[:, None] + 1 + np.arange(H)[None, :]
    valid = idx < T
    truth = values.T[:, np.minimum(idx, T - 1)]  # (R, T_eval, H)
    out = {}
    for name, F in forecasts.items():
        err = np.abs(F - truth) * valid[None]
        out[name] = {
            "by_region": err.sum((1, 2)) / valid.sum(),
            "by_horizon": err.sum((0, 1)) / (valid.sum(0) * R),
            "overall": float(err.sum() / (valid.sum() * R)),
        }
    return out
