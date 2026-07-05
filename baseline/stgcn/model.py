"""PyTorch ST-GCN with multimodal gaze + object fusion (Phase D)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.stgcn.graph import NUM_NODES, build_adjacency


class GraphConv(nn.Module):
    """Spatial graph convolution: A @ X @ W."""

    def __init__(self, in_ch: int, out_ch: int, adj: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("adj", adj)
        self.linear = nn.Linear(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        b, t, v, c = x.shape
        x_flat = x.reshape(b * t, v, c)
        agg = torch.matmul(self.adj.unsqueeze(0), x_flat)
        out = self.linear(agg)
        return out.reshape(b, t, v, -1)


class STGCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, adj: torch.Tensor, temporal_kernel: int = 9) -> None:
        super().__init__()
        pad = temporal_kernel // 2
        self.gcn = GraphConv(in_ch, out_ch, adj)
        self.tcn = nn.Conv2d(out_ch, out_ch, (temporal_kernel, 1), padding=(pad, 0))
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C)
        res = x.permute(0, 3, 1, 2)  # B,C,T,V
        x = self.gcn(x)
        x = x.permute(0, 3, 1, 2)  # B,C,T,V
        x = self.tcn(x)
        x = self.bn(x)
        x = self.relu(x + self.residual(res))
        return x.permute(0, 2, 3, 1)  # B,T,V,C


class STGCNClassifier(nn.Module):
    """
    ST-GCN backbone + optional gaze/object fusion for cheat-window classification.

    Input shapes (batch):
      skeleton: (B, T, V, 3)  — x,y,visibility per joint
      gaze:     (B, T, 2)     — yaw_deg, pitch_deg (optional)
      objects:  (B, T, 3)     — phone, paper, laptop scores (optional)
    """

    def __init__(
        self,
        num_classes: int = 2,
        num_nodes: int = NUM_NODES,
        hidden: int = 64,
        use_gaze: bool = True,
        use_objects: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.use_gaze = use_gaze
        self.use_objects = use_objects
        adj = torch.tensor(build_adjacency(), dtype=torch.float32)
        self.block1 = STGCNBlock(3, hidden, adj)
        self.block2 = STGCNBlock(hidden, hidden * 2, adj)

        fusion_in = hidden * 2
        if use_gaze:
            fusion_in += hidden
        if use_objects:
            fusion_in += hidden

        self.gaze_proj = nn.Linear(2, hidden) if use_gaze else None
        self.obj_proj = nn.Linear(3, hidden) if use_objects else None
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(fusion_in, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(
        self,
        skeleton: torch.Tensor,
        gaze: Optional[torch.Tensor] = None,
        objects: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.block1(skeleton)
        x = self.block2(x)
        skel_feat = x.mean(dim=(1, 2))  # (B, hidden*2)

        parts = [skel_feat]
        if self.use_gaze and gaze is not None:
            g = self.gaze_proj(gaze).mean(dim=1)
            parts.append(g)
        if self.use_objects and objects is not None:
            o = self.obj_proj(objects).mean(dim=1)
            parts.append(o)

        fused = torch.cat(parts, dim=-1)
        fused = self.dropout(fused)
        return self.head(fused)

    @classmethod
    def ablation_config(cls, mode: str, **kwargs):
        """Factory for ablation modes: skeleton | skeleton_gaze | full."""
        modes = {
            "skeleton": {"use_gaze": False, "use_objects": False},
            "skeleton_gaze": {"use_gaze": True, "use_objects": False},
            "full": {"use_gaze": True, "use_objects": True},
        }
        if mode not in modes:
            raise ValueError(f"Unknown ablation mode: {mode}")
        return cls(**modes[mode], **kwargs)
