from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class NCAPerception3D(nn.Module):
    def __init__(self, hidden_channels: int):
        super().__init__()
        c = hidden_channels

        sobel_x = torch.zeros(3, 3, 3)
        sobel_x[0, 1, 1] = -1
        sobel_x[2, 1, 1] = 1

        sobel_y = torch.zeros(3, 3, 3)
        sobel_y[1, 0, 1] = -1
        sobel_y[1, 2, 1] = 1

        sobel_z = torch.zeros(3, 3, 3)
        sobel_z[1, 1, 0] = -1
        sobel_z[1, 1, 2] = 1

        identity = torch.zeros(3, 3, 3)
        identity[1, 1, 1] = 1.0

        w = torch.zeros(4 * c, 1, 3, 3, 3)
        for i in range(c):
            w[i * 4 + 0, 0] = identity
            w[i * 4 + 1, 0] = sobel_x
            w[i * 4 + 2, 0] = sobel_y
            w[i * 4 + 3, 0] = sobel_z

        self.register_buffer("weight", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv3d(x, self.weight, padding=1, groups=x.shape[1])


class NCAUpdateRule(nn.Module):
    def __init__(self, perception_channels: int, hidden_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(perception_channels, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_channels, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, perception: torch.Tensor) -> torch.Tensor:
        return self.net(perception)


class BraTSNCA3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        hidden_channels: int = 32,
        hidden_dim: int = 128,
        fire_rate: float = 0.5,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_classes = num_classes
        self.fire_rate = float(fire_rate)
        self.use_checkpoint = bool(use_checkpoint)

        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, hidden_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(hidden_channels),
            nn.GELU(),
        )
        self.perception = NCAPerception3D(hidden_channels)
        self.update = NCAUpdateRule(4 * hidden_channels, hidden_channels, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Conv3d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, num_classes, kernel_size=1),
        )

    def nca_step(self, state: torch.Tensor, training: bool = True) -> torch.Tensor:
        perception = self.perception(state)
        delta = self.update(perception)
        if training:
            mask = (torch.rand_like(state[:, :1]) < self.fire_rate).to(state.dtype)
            delta = delta * mask
        return state + delta

    def _checkpointed_step(self, state: torch.Tensor) -> torch.Tensor:
        def custom_forward(s: torch.Tensor) -> torch.Tensor:
            return self.nca_step(s, training=True)
        return checkpoint(custom_forward, state, use_reentrant=False, preserve_rng_state=True)

    def forward(self, x: torch.Tensor, steps: int, training: bool = True) -> torch.Tensor:
        state = self.encoder(x)
        for _ in range(int(steps)):
            if training and self.use_checkpoint and state.requires_grad:
                state = self._checkpointed_step(state)
            else:
                state = self.nca_step(state, training=training)
        return self.decoder(state)
