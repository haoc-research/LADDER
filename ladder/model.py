"""Trained detector (paper Sec. 4.4) and the variants used in the ablations.

The paper's model is `gated_aug` (CNNGatedFusion trained with augmentation) on the `shape192`
features: 308,548 parameters. The other architectures are kept for the 15-configuration check of
Sec. 3.3 and the ablations of Table 3c.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import N_REGION, SEQ_DIM


class MultiScalePool(nn.Module):
    """(B, C, T) -> (B, 6C): global mean, 4 local means, global max."""

    def forward(self, x):
        return torch.cat([F.adaptive_avg_pool1d(x, 1).squeeze(-1),
                          F.adaptive_avg_pool1d(x, 4).flatten(1),
                          F.adaptive_max_pool1d(x, 1).squeeze(-1)], dim=1)


def _temporal_branch():
    return nn.Sequential(
        nn.Conv1d(SEQ_DIM, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
        nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
        nn.Conv1d(128, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU(),
        MultiScalePool())


def _temporal_proj():
    return nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Dropout(0.3))


def _region_branch():
    return nn.Sequential(nn.Linear(N_REGION, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())


def _stat_branch(d):
    return nn.Sequential(nn.Linear(d, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.3),
                         nn.Linear(128, 64), nn.GELU())


def _head(d_in):
    return nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(0.2),
                         nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))


class CNN264(nn.Module):
    """Sequence + region inputs, no stat branch."""

    def __init__(self, stat_dim=0):
        super().__init__()
        self.temporal, self.temporal_proj = _temporal_branch(), _temporal_proj()
        self.region_branch = _region_branch()
        self.head = _head(128 + 32)

    def forward(self, seq, region, stat=None):
        x = self.temporal_proj(self.temporal(seq.permute(0, 2, 1)))
        return self.head(torch.cat([x, self.region_branch(region)], 1)).squeeze(-1)


class CNNStatFusion(nn.Module):
    """Sequence + region + stat, concatenated."""

    def __init__(self, stat_dim):
        super().__init__()
        self.temporal, self.temporal_proj = _temporal_branch(), _temporal_proj()
        self.region_branch = _region_branch()
        self.stat_branch = _stat_branch(stat_dim)
        self.head = _head(128 + 32 + 64)

    def forward(self, seq, region, stat):
        x = self.temporal_proj(self.temporal(seq.permute(0, 2, 1)))
        return self.head(torch.cat([x, self.region_branch(region), self.stat_branch(stat)],
                                   1)).squeeze(-1)


class CNNGatedFusion(nn.Module):
    """Three branches weighted by a softmax gate, Eq. 5 (the LADDER detector)."""

    def __init__(self, stat_dim):
        super().__init__()
        self.temporal, self.temporal_proj = _temporal_branch(), _temporal_proj()
        self.region_branch = _region_branch()
        self.stat_branch = _stat_branch(stat_dim)
        self.gate = nn.Sequential(nn.Linear(224, 64), nn.GELU(), nn.Linear(64, 3),
                                  nn.Softmax(dim=-1))
        self.head = _head(224)

    def forward(self, seq, region, stat):
        return self.forward_with_gates(seq, region, stat)[0]

    def forward_with_gates(self, seq, region, stat):
        h_t = self.temporal_proj(self.temporal(seq.permute(0, 2, 1)))
        h_r = self.region_branch(region)
        h_s = self.stat_branch(stat)
        g = self.gate(torch.cat([h_t, h_r, h_s], 1))
        fused = torch.cat([h_t * g[:, 0:1], h_r * g[:, 1:2], h_s * g[:, 2:3]], 1)
        return self.head(fused).squeeze(-1), g


class MLPStat(nn.Module):
    """Stat features only (Table 3c, 'network on s only')."""

    def __init__(self, stat_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(stat_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, seq, region, stat):
        return self.net(stat).squeeze(-1)


class PriorAnchor(nn.Module):
    """logit = base(...) + softplus(alpha) * z(p): the prior score with a learned, non-negative
    weight (Table 3c, 'learned weight on p'). alpha is learned on the training split only."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, seq, region, stat, prior=None):
        out = self.base(seq, region, stat)
        return out if prior is None else out + F.softplus(self.alpha) * prior


# name -> (class, train with augmentation)
MODELS = {
    "cnn264": (CNN264, False),
    "cnnstat": (CNNStatFusion, False),
    "gated": (CNNGatedFusion, False),
    "gated_aug": (CNNGatedFusion, True),
    "mlp256": (MLPStat, False),
}


def build_model(arch: str, stat_dim: int, anchor: bool = False) -> nn.Module:
    net = MODELS[arch][0](stat_dim)
    return PriorAnchor(net) if anchor else net


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -- augmentation (each with probability 0.5) ------------------------
def augment_seq(seq: torch.Tensor, scale=(0.85, 1.15), noise=0.02) -> torch.Tensor:
    """Drop one frame and interpolate it, scale the amplitude, add Gaussian noise."""
    seq = seq.clone()
    if torch.rand(1) < 0.5:
        T = seq.shape[0]
        d = torch.randint(1, T - 1, (1,)).item()
        interp = (seq[d - 1] + seq[d + 1]) / 2
        seq = torch.cat([seq[:d], interp.unsqueeze(0), seq[d + 1:]], dim=0)
    if torch.rand(1) < 0.5:
        seq = seq * torch.empty(1).uniform_(scale[0], scale[1])
    if torch.rand(1) < 0.5:
        seq = seq + torch.randn_like(seq) * noise
    return seq
