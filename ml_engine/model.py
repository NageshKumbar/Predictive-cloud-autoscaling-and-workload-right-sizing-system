"""PatchTST multi-horizon quantile forecaster (pure PyTorch).

Tensor contract (see common.contracts):
    input  x : (batch_size, seq_len=60, num_features=7)       standardised feature space
    output y : (batch_size, num_horizons=2, num_targets=3, num_quantiles=2)
               horizons  = [t+5 min, t+10 min]
               targets   = [rps, memory_pressure_pct, queue_depth]
               quantiles = [P50, P90]

Architecture
    RevIN (per-instance normalisation, learnable positive affine)
      -> channel-independent patching (patch_len=12, stride=6, end-replication padding -> 10 patches)
      -> linear patch embedding (d_model=64) + learnable positional encoding
      -> shared Transformer encoder (2 layers, 4 heads, d_ff=128, dropout=0.1, GELU, pre-norm)
      -> cross-channel flatten head (lets rps forecasts use queue/memory/calendar context)
      -> monotone quantile parameterisation (P90 = P50 + softplus(delta), so P90 >= P50 always)
      -> RevIN de-normalisation of the target channels.

Loss: pinball (quantile) loss at q=0.5 and q=0.9 + Huber loss on the P50 prediction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from common.contracts import HORIZONS_MIN, NUM_FEATURES, QUANTILES, SEQ_LEN, TARGET_INDICES


@dataclass
class PatchTSTConfig:
    seq_len: int = SEQ_LEN
    num_features: int = NUM_FEATURES
    patch_len: int = 12
    stride: int = 6
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    head_hidden: int = 256
    target_indices: list[int] = field(default_factory=lambda: list(TARGET_INDICES))
    num_horizons: int = len(HORIZONS_MIN)
    quantiles: list[float] = field(default_factory=lambda: list(QUANTILES))
    revin_eps: float = 1e-5
    revin_min_std: float = 0.25  # floor (in standardised units) so flat windows don't explode

    @property
    def num_patches(self) -> int:
        # End padding of `stride` steps (PatchTST "end" padding) then unfold.
        return (self.seq_len + self.stride - self.patch_len) // self.stride + 1

    @property
    def num_targets(self) -> int:
        return len(self.target_indices)

    @property
    def num_quantiles(self) -> int:
        return len(self.quantiles)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PatchTSTConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class RevIN(nn.Module):
    """Reversible Instance Normalisation (Kim et al., ICLR 2022).

    Normalises each channel of each sample by its own look-back mean/std, removing level
    shifts between windows; the forecast is mapped back with the same statistics. The affine
    scale is parameterised as exp(log_gamma) so it is strictly positive, which keeps the
    quantile ordering intact through de-normalisation.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, min_std: float = 0.0) -> None:
        super().__init__()
        self.eps = eps
        self.min_std = min_std
        self.log_gamma = nn.Parameter(torch.zeros(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self._mean: torch.Tensor | None = None
        self._std: torch.Tensor | None = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        self._mean = x.mean(dim=1, keepdim=True).detach()
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        self._std = std.clamp_min(self.min_std).detach()
        x = (x - self._mean) / self._std
        return x * torch.exp(self.log_gamma) + self.beta

    def denormalize_targets(
        self, location: torch.Tensor, spread: torch.Tensor, target_indices: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map (B, H, T) location and non-negative spread terms back to standardised feature space."""
        if self._mean is None or self._std is None:
            raise RuntimeError("RevIN.normalize must be called before denormalize_targets")
        idx = torch.as_tensor(target_indices, device=location.device)
        gamma = torch.exp(self.log_gamma[idx])  # (T,)
        beta = self.beta[idx]
        mean = self._mean[:, :, idx]  # (B, 1, T)
        std = self._std[:, :, idx]
        loc = (location - beta) / gamma * std + mean
        spr = spread / gamma.unsqueeze(-1) * std.unsqueeze(-1)
        return loc, spr


class PatchTST(nn.Module):
    def __init__(self, config: PatchTSTConfig | None = None) -> None:
        super().__init__()
        self.config = c = config or PatchTSTConfig()
        if c.d_model % c.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.revin = RevIN(c.num_features, eps=c.revin_eps, min_std=c.revin_min_std)
        self.pad = nn.ReplicationPad1d((0, c.stride))
        self.patch_embedding = nn.Linear(c.patch_len, c.d_model)
        self.positional_encoding = nn.Parameter(torch.empty(1, c.num_patches, c.d_model))
        nn.init.trunc_normal_(self.positional_encoding, std=0.02)
        self.embed_dropout = nn.Dropout(c.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=c.d_ff,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers, enable_nested_tensor=False)
        self.encoder_norm = nn.LayerNorm(c.d_model)
        flat_dim = c.num_features * c.num_patches * c.d_model
        out_dim = c.num_horizons * c.num_targets * c.num_quantiles
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(c.dropout),
            nn.Linear(flat_dim, c.head_hidden),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.head_hidden, out_dim),
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) -> (B, C, num_patches, patch_len)."""
        c = self.config
        x = x.permute(0, 2, 1)  # (B, C, L)
        x = self.pad(x)  # (B, C, L + stride)
        return x.unfold(dimension=-1, size=c.patch_len, step=c.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.config
        if x.dim() != 3 or x.shape[1] != c.seq_len or x.shape[2] != c.num_features:
            raise ValueError(
                f"expected input of shape (batch, {c.seq_len}, {c.num_features}), got {tuple(x.shape)}"
            )
        b = x.shape[0]
        z = self.revin.normalize(x)
        patches = self.patchify(z)  # (B, C, P, patch_len)
        tokens = self.patch_embedding(patches)  # (B, C, P, D)
        tokens = tokens.reshape(b * c.num_features, c.num_patches, c.d_model)
        tokens = self.embed_dropout(tokens + self.positional_encoding)
        enc = self.encoder_norm(self.encoder(tokens))  # (B*C, P, D) — channel-independent, shared weights
        enc = enc.reshape(b, c.num_features, c.num_patches, c.d_model)
        raw = self.head(enc).reshape(b, c.num_horizons, c.num_targets, c.num_quantiles)

        # Monotone quantiles: q0 = location, q_k = q_{k-1} + softplus(raw_k)
        location = raw[..., 0]
        if c.num_quantiles > 1:
            increments = F.softplus(raw[..., 1:])
            spread = torch.cumsum(increments, dim=-1)
        else:
            spread = raw[..., 1:]
        loc, spr = self.revin.denormalize_targets(location, spread, c.target_indices)
        return torch.cat([loc.unsqueeze(-1), loc.unsqueeze(-1) + spr], dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class QuantileHuberLoss(nn.Module):
    """Pinball loss over all quantiles + Huber loss on the median forecast.

    pinball_q(y, ŷ) = max(q·(y-ŷ), (q-1)·(y-ŷ)) — minimised exactly at the q-th conditional quantile.
    The Huber term on P50 stabilises early training and penalises large median errors smoothly.
    """

    def __init__(self, quantiles: list[float] | None = None, huber_weight: float = 0.5, huber_delta: float = 1.0):
        super().__init__()
        qs = quantiles or list(QUANTILES)
        self.register_buffer("quantiles", torch.tensor(qs, dtype=torch.float32))
        self.huber_weight = huber_weight
        self.huber_delta = huber_delta
        self.median_index = qs.index(0.5) if 0.5 in qs else 0

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred: (B, H, T, Q); target: (B, H, T)
        err = target.unsqueeze(-1) - pred
        q = self.quantiles.view(1, 1, 1, -1)
        pinball = torch.maximum(q * err, (q - 1.0) * err).mean()
        huber = F.huber_loss(pred[..., self.median_index], target, delta=self.huber_delta)
        return pinball + self.huber_weight * huber


def build_model(config_dict: dict | None = None) -> PatchTST:
    cfg = PatchTSTConfig.from_dict(config_dict) if config_dict else PatchTSTConfig()
    return PatchTST(cfg)
