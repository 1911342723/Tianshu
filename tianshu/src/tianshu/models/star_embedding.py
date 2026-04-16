"""星曜嵌入：把 14 主星当作 prototype，每颗学一个可优化的 embedding。

这是"符号→向量"的入口。四化被编码为对主星 embedding 的调制向量：
  - 禄 = "增强" 调制（+）
  - 权 = "扩张" 调制
  - 科 = "精细化" 调制
  - 忌 = "收缩/反向" 调制（类似 negation）

这种设计让星曜间的相似性成为**可学习**的（从数据中发现"紫微和武曲谁更像"）。
"""
from __future__ import annotations

import torch
from torch import nn


class StarEmbedding(nn.Module):
    """14 主星 + 14 辅星 + 4 四化方向 的统一嵌入表。"""

    def __init__(
        self,
        num_main_stars: int = 14,
        num_aux_stars: int = 14,
        dim: int = 32,
    ) -> None:
        super().__init__()
        self.dim = dim
        # 主星 prototype（每颗星一个向量）
        self.main_star_emb = nn.Embedding(num_main_stars, dim)
        # 辅星 prototype
        self.aux_star_emb = nn.Embedding(num_aux_stars, dim)
        # 四化方向向量（被加到星嵌入上，像 positional embedding 那样）
        self.sihua_emb = nn.Embedding(4, dim)  # 禄/权/科/忌
        # 宫位 identity（让每个宫知道自己是谁）
        self.palace_id_emb = nn.Embedding(12, dim)

        nn.init.normal_(self.main_star_emb.weight, std=0.1)
        nn.init.normal_(self.aux_star_emb.weight, std=0.1)
        nn.init.normal_(self.sihua_emb.weight, std=0.05)
        nn.init.normal_(self.palace_id_emb.weight, std=0.05)

    def encode_main_stars(
        self,
        main_presence: torch.Tensor,      # (B, 12, 14) 是否在此宫
        main_brightness: torch.Tensor,    # (B, 12, 14) 庙旺打分 0-1
        main_sihua: torch.Tensor,         # (B, 12, 14, 4) 该星的四化（每种 0/1）
    ) -> torch.Tensor:
        """
        Returns:
            (B, 12, dim) 每宫的主星融合向量
        """
        device = main_presence.device
        # (14, dim)
        all_idx = torch.arange(14, device=device)
        star_vecs = self.main_star_emb(all_idx)  # (14, dim)

        # 四化调制 (B, 12, 14, dim)
        sihua_idx = torch.arange(4, device=device)
        sihua_vecs = self.sihua_emb(sihua_idx)   # (4, dim)
        # (B, 12, 14, 4) @ (4, dim) -> (B, 12, 14, dim)
        sihua_contrib = main_sihua @ sihua_vecs

        # 亮度做 scale，四化做 additive bias
        # (B, 12, 14, dim) = (1,1,14,dim) * (B,12,14,1) + (B,12,14,dim)
        per_star = star_vecs[None, None, :, :] * main_brightness.unsqueeze(-1) + sihua_contrib

        # presence 做 mask
        per_star = per_star * main_presence.unsqueeze(-1)

        # sum over stars -> (B, 12, dim)
        return per_star.sum(dim=2)

    def encode_aux_stars(
        self,
        aux_presence: torch.Tensor,   # (B, 12, 14)
    ) -> torch.Tensor:
        device = aux_presence.device
        all_idx = torch.arange(14, device=device)
        aux_vecs = self.aux_star_emb(all_idx)  # (14, dim)
        per = aux_vecs[None, None, :, :] * aux_presence.unsqueeze(-1)
        return per.sum(dim=2)

    def palace_identities(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """(B, 12, dim) 每宫的 identity embedding。"""
        palace_idx = torch.arange(12, device=device)
        ident = self.palace_id_emb(palace_idx)  # (12, dim)
        return ident[None, :, :].expand(batch_size, -1, -1)
