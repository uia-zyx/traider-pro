"""Causal temporal encoding with date-local cross-sectional context."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_HORIZONS = 3
_BATCH_DATES = 64
_MAX_DATES_PER_EPOCH = 4096


class CrossSectionalNetwork(nn.Module):
    """Share the temporal encoder and return head across all assets."""

    def __init__(self, feature_count: int, *, hidden_size: int = 24, lookback: int = 12):
        super().__init__()
        if min(feature_count, hidden_size, lookback) < 1:
            raise ValueError("feature_count, hidden_size and lookback must be positive")
        self.feature_count = feature_count
        self.hidden_size = hidden_size
        self.lookback = lookback
        self.register_buffer("feature_mean", torch.zeros(feature_count))
        self.register_buffer("feature_scale", torch.ones(feature_count))
        self.register_buffer("target_scale", torch.ones(_HORIZONS))
        self.register_buffer("trained_horizons", torch.ones(_HORIZONS, dtype=torch.bool))
        self.encoder = nn.Sequential(
            nn.Linear(feature_count * 2, hidden_size), nn.LayerNorm(hidden_size), nn.SiLU(),
        )
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lag_bias = nn.Parameter(torch.linspace(-1.0, 0.0, lookback))
        self.temporal = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size), nn.SiLU(), nn.Linear(hidden_size, _HORIZONS),
        )

    def get_config(self) -> dict[str, int]:
        """Return the constructor arguments needed to reload a state dict."""
        return {
            "feature_count": self.feature_count,
            "hidden_size": self.hidden_size,
            "lookback": self.lookback,
        }

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Return normalized horizon scores for windows [batch, history, asset, feature]."""
        available = torch.isfinite(windows)
        present = available.any(dim=-1)
        observed = torch.where(available, windows, self.feature_mean)
        normalized = ((observed - self.feature_mean) / self.feature_scale).clamp(-8, 8)
        encoded = self.encoder(torch.cat((normalized, available.to(normalized.dtype)), dim=-1))
        current = encoded[:, -1]

        # Attend over each asset's past up to and including the decision bar.
        query = self.query(current).unsqueeze(1)
        keys = self.key(encoded)
        attention = (query * keys).sum(dim=-1) / self.hidden_size ** 0.5
        attention = attention + self.lag_bias.view(1, -1, 1)
        weights = attention.masked_fill(~present, -1e4).softmax(dim=1) * present
        temporal = (weights.unsqueeze(-1) * encoded).sum(dim=1)
        individual = self.temporal(torch.cat((current, temporal), dim=-1))

        # Share information about today's market with asset-permutation-invariant pooling.
        active = present[:, -1, :, None]
        count = active.sum(dim=1, keepdim=True).clamp_min(1)
        mean = (individual * active).sum(dim=1, keepdim=True) / count
        relative = individual - mean
        variance = (relative.square() * active).sum(dim=1, keepdim=True) / count
        market = self.context(torch.cat((mean, (variance + 1e-6).sqrt()), dim=-1))
        return self.head(torch.cat((individual, relative, market.expand_as(individual)), dim=-1))


def _moments(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calculate per-channel moments from valid fitted observations only."""
    numbers = np.where(valid, values, 0).astype(np.float64)
    count = valid.sum(axis=(0, 1)).clip(min=1)
    mean = numbers.sum(axis=(0, 1)) / count
    variance = (numbers ** 2).sum(axis=(0, 1)) / count - mean ** 2
    deviation = np.sqrt(np.maximum(variance, 0))
    return mean.astype(np.float32), np.where(deviation > 1e-7, deviation, 1.0).astype(np.float32)


def _windows(
    x: np.ndarray,
    dates: np.ndarray,
    lookback: int,
    *,
    history_mask: np.ndarray | None = None,
) -> torch.Tensor:
    history = dates[:, None] + np.arange(1 - lookback, 1)
    indices = history.clip(min=0)
    available = history >= 0
    if history_mask is not None:
        available &= history_mask[indices]
    return torch.from_numpy(np.where(available[..., None, None], x[indices], np.nan))


def _masked_loss(predicted: torch.Tensor, target: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(target) & present[..., None]
    target = torch.where(valid, target.clamp(-6, 6), 0.0)
    error = F.smooth_l1_loss(predicted, target, reduction="none")
    point_loss = (error * valid).sum() / valid.sum().clamp_min(1)

    # Relative returns add a cross-sectional objective while preserving absolute direction.
    counts = valid.sum(dim=1, keepdim=True).clamp_min(1)
    predicted_relative = predicted - (predicted * valid).sum(dim=1, keepdim=True) / counts
    target_relative = target - target.sum(dim=1, keepdim=True) / counts
    pairs = valid & (counts > 1)
    relative_error = F.smooth_l1_loss(predicted_relative, target_relative, reduction="none")
    relative_loss = (relative_error * pairs).sum() / pairs.sum().clamp_min(1)
    return 0.7 * point_loss + 0.3 * relative_loss


def fit_network(
    x: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    *,
    seed: int = 11,
    epochs: int = 4,
) -> CrossSectionalNetwork:
    """Fit on explicitly allowed dates, ignoring unavailable assets and targets."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=bool)
    if x.ndim != 3 or not all(x.shape):
        raise ValueError("x must have shape [dates, assets, features]")
    if y.shape != (*x.shape[:2], _HORIZONS) or train_mask.shape != (len(x),):
        raise ValueError("expected y [dates, assets, 3] and train_mask [dates]")
    if epochs < 1:
        raise ValueError("epochs must be positive")

    train_x = x[train_mask]
    train_y = y[train_mask]
    feature_valid = np.isfinite(train_x)
    target_valid = np.isfinite(train_y) & feature_valid.any(axis=-1, keepdims=True)
    usable_dates = np.flatnonzero(train_mask)[target_valid.any(axis=(1, 2))]
    if not len(usable_dates):
        raise ValueError("no supervised observations on the training dates")
    feature_mean, feature_scale = _moments(train_x, feature_valid)
    _, target_scale = _moments(train_y, target_valid)

    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = CrossSectionalNetwork(x.shape[2])
    model.feature_mean.copy_(torch.from_numpy(feature_mean))
    model.feature_scale.copy_(torch.from_numpy(feature_scale))
    model.target_scale.copy_(torch.from_numpy(target_scale))
    model.trained_horizons.copy_(torch.from_numpy(target_valid.any(axis=(0, 1))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    for _ in range(epochs):
        count = min(len(usable_dates), _MAX_DATES_PER_EPOCH)
        dates = rng.choice(usable_dates, size=count, replace=False)
        for i in range(0, count, _BATCH_DATES):
            batch_dates = dates[i : i + _BATCH_DATES]
            windows = _windows(x, batch_dates, model.lookback, history_mask=train_mask)
            targets = torch.from_numpy(y[batch_dates]) / model.target_scale
            present = torch.isfinite(windows[:, -1]).any(dim=-1)
            loss = _masked_loss(model(windows), targets, present)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict_network(model: CrossSectionalNetwork, x: np.ndarray) -> np.ndarray:
    """Score each asset using only its decision date and earlier observations."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != model.feature_count:
        raise ValueError("x must have shape [dates, assets, fitted features]")
    output = np.empty(x.shape[:2], dtype=np.float32)
    device = model.feature_mean.device
    for i in range(0, len(x), _BATCH_DATES):
        dates = np.arange(i, min(i + _BATCH_DATES, len(x)))
        windows = _windows(x, dates, model.lookback).to(device)
        visible = torch.isfinite(windows[:, -1]).any(dim=-1)
        horizons = model.trained_horizons
        score = (model(windows) * horizons).sum(dim=-1) / horizons.sum().clamp_min(1)
        output[dates] = score.masked_fill(~visible, torch.nan).cpu().numpy()
    return output
