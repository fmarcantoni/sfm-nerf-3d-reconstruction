"""
Author: Filippo Marcantoni (fmarcantoni@wpi.edu), Prahladh Raja (pnamboorkrishnam@wpi.edu) (Group 10)
Course: RBE/CS 549 - Computer Vision (Prof. Nitin Sanket)
Institution: Worcester Polytechnic Institute

NeRFModel.py
------------
Implementation of the NeRF architecture (Mildenhall et al., 2020).

Architecture:
  - Positional encoding γ(p) = (sin(2⁰πp), cos(2⁰πp), …, sin(2^{L-1}πp), cos(2^{L-1}πp)) 
  - Position encoding dim : 3 + 3 × 2 × L = 63  (L=10)
  - Direction encoding dim : 3 + 3 × 2 × L = 27  (L=4)
  - 8 FC-ReLU layers (256 channels) process γ(x).
  - Skip connection concatenates γ(x) at the input of layer 5 (DeepSDF).
  - ONE linear layer outputs σ (1) and feature (256) jointly; then split.
    ReLU applied to σ to enforce σ ≥ 0 (Appendix A).
  - [feature(256) || γ(d)(27)] → FC-ReLU(128) → FC-Sigmoid(3) → RGB.
"""

import torch
import torch.nn as nn


class NeRFmodel(nn.Module):
    """
    Vanilla NeRF MLP.

    Parameters
    ----------
    embed_pos_L : int
        Frequency bands for γ(x). Paper uses L=10 → dim = 3+3×2×10 = 63.
    embed_direction_L : int
        Frequency bands for γ(d). Paper uses L=4  → dim = 3+3×2×4  = 27.
    """

    def __init__(self, embed_pos_L: int = 10, embed_direction_L: int = 4):
        super().__init__()

        self.embed_pos_L = embed_pos_L
        self.embed_direction_L = embed_direction_L

        # ── Encoded input dimensions ──
        pos_dim = 3 + 3 * 2 * embed_pos_L        # 63 when L=10
        dir_dim = 3 + 3 * 2 * embed_direction_L  # 27 when L=4
        # pos_dim = 3   # raw (x, y, z)
        # dir_dim = 3   # raw (dx, dy, dz)

        def fc_relu(in_dim: int, out_dim: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True))

        # ── Layers 1–4 ────────────────────────────────────────────────────────
        self.mlp1 = nn.Sequential(
            fc_relu(pos_dim, 256),
            fc_relu(256, 256),
            fc_relu(256, 256),
            fc_relu(256, 256),
        )

        # ── Layers 5–8 with skip at layer 5 (DeepSDF architecture) ──
        self.mlp2 = nn.Sequential(
            fc_relu(256 + pos_dim, 256),   # layer 5 — receives skip input
            fc_relu(256, 256),              # layer 6
            fc_relu(256, 256),              # layer 7
            nn.Linear(256, 256 + 1),        # layer 8 — raw (feature || σ), no activation
        )

        # ── Colour MLP (view-dependent) ──────────────────────────────
        # [feature(256) || γ(d)(24)] → FC-ReLU(128) → FC-Sigmoid(3)
        self.color_mlp = nn.Sequential(
            nn.Linear(256 + dir_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
            nn.Sigmoid(),   # RGB ∈ [0, 1]
        )

    # ──────────────────────────────────────────────────────────────────────────
    def position_encoding(self, x: torch.Tensor, L: int) -> torch.Tensor:
        """
        Fourier positional encoding

            γ(p) = (sin(2⁰πp), cos(2⁰πp), …, sin(2^{L-1}πp), cos(2^{L-1}πp))

        Parameters
        ----------
        x : Tensor (…, C)
        L : int     number of frequency bands

        Returns
        -------
        Tensor (…, C × 2 × L)
        """
        out = [x]
        for i in range(L):
            freq = (2.0 ** i) * torch.pi
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, dim=-1)

    # ──────────────────────────────────────────────────────────────────────────
    def forward(self, pos: torch.Tensor, direction: torch.Tensor):
        """
        Forward pass.

        Parameters
        ----------
        pos       : Tensor (N, 3)  3D sample positions
        direction : Tensor (N, 3)  Unit viewing directions

        Returns
        -------
        color   : Tensor (N, 3)   RGB ∈ [0, 1]
        density : Tensor (N, 1)   Volume density σ ≥ 0
        """
        pos_embed = self.position_encoding(pos, self.embed_pos_L)        # (N, 60)
        dir_embed = self.position_encoding(direction, self.embed_direction_L)  # (N, 24)

        # ── Position MLP with skip at layer 5 ───────────────────────
        h = self.mlp1(pos_embed)                            # layers 1–4  → (N, 256)
        x = self.mlp2(torch.cat([h, pos_embed], dim=-1))    # layers 5–8  → (N, 257)

        # ── Split σ and feature───────────────────
        density = torch.relu(x[..., :1])    # (N, 1),   σ ≥ 0
        feature = x[..., 1:]               # (N, 256),  no activation (orange arrow)

        # ── Colour MLP (view-dependent) ───────────────────────────────────────
        color = self.color_mlp(torch.cat([feature, dir_embed], dim=-1))  # (N, 3)

        return color, density