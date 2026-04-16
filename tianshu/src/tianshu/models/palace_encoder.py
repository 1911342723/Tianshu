"""宫位编码器：把 StarEmbedding 的主星/辅星/宫 identity 融合成宫向量。

这一层对应"每宫先做局部感知"，不涉及宫间的消息传递。
"""
from __future__ import annotations

import torch
from torch import nn

from tianshu.models.star_embedding import StarEmbedding


class PalaceEncoder(nn.Module):
    """把 (主星融合 + 辅星融合 + 宫identity + flags) 融成 hidden_dim 向量。"""

    def __init__(
        self,
        star_emb: StarEmbedding,
        hidden_dim: int = 64,
        flags_dim: int = 4,
        stem_dim: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.star_emb = star_emb
        in_dim = star_emb.dim * 3 + flags_dim + stem_dim  # main + aux + identity + flags + stem
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_dim = hidden_dim

    def forward(
        self,
        main_presence: torch.Tensor,    # (B, 12, 14)
        main_brightness: torch.Tensor,  # (B, 12, 14)
        main_sihua: torch.Tensor,       # (B, 12, 14, 4)
        aux_presence: torch.Tensor,     # (B, 12, 14)
        flags: torch.Tensor,            # (B, 12, 4)
        stem_onehot: torch.Tensor,      # (B, 12, 10)
    ) -> torch.Tensor:
        """Returns (B, 12, hidden_dim)."""
        B = main_presence.size(0)
        device = main_presence.device
        main_vec = self.star_emb.encode_main_stars(
            main_presence, main_brightness, main_sihua
        )  # (B, 12, dim)
        aux_vec = self.star_emb.encode_aux_stars(aux_presence)  # (B, 12, dim)
        ident = self.star_emb.palace_identities(B, device)      # (B, 12, dim)

        h = torch.cat([main_vec, aux_vec, ident, flags, stem_onehot], dim=-1)
        return self.proj(h)
