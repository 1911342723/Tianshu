"""TianShuModel —— Phase 1 端到端模型。

Pipeline:
    星曜嵌入 → 宫编码 (B, 12, Dp)
    → flatten (B*12, Dp) → GAT → (B*12, H)
    → reshape (B, 12, H)        # 按地支顺序
    → gather by palace_branch_idx → (B, 12, H)  # 按宫名顺序
    → 12 个 domain-head（每个对应一个宫名）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from tianshu.models.gat import EdgeAwareGAT
from tianshu.models.palace_encoder import PalaceEncoder
from tianshu.models.star_embedding import StarEmbedding
from tianshu.ziwei.schema import PalaceName


@dataclass
class TianShuConfig:
    star_dim: int = 32
    palace_hidden: int = 64
    gnn_hidden: int = 128
    gnn_layers: int = 2
    gnn_heads: int = 4
    num_domains: int = 12   # 12 宫 = 12 domain
    labels_per_domain: int = 8
    dropout: float = 0.1
    edge_attr_dim: int = 9


@dataclass
class TianShuBatch:
    """Batched 输入。"""
    main_presence: torch.Tensor       # (B, 12, 14)
    main_brightness: torch.Tensor     # (B, 12, 14)
    main_sihua: torch.Tensor          # (B, 12, 14, 4)
    aux_presence: torch.Tensor        # (B, 12, 14)
    flags: torch.Tensor               # (B, 12, 4)
    stem_onehot: torch.Tensor         # (B, 12, 10)
    palace_branch_idx: torch.Tensor   # (B, 12) long —— 宫名序 -> 地支序
    edge_index: torch.Tensor          # (2, E_total) —— block-diag 全局索引
    edge_attr: torch.Tensor           # (E_total, edge_attr_dim)
    gender: Optional[torch.Tensor] = None

    @property
    def batch_size(self) -> int:
        return self.main_presence.size(0)

    def to(self, device: torch.device | str) -> "TianShuBatch":
        return TianShuBatch(
            main_presence=self.main_presence.to(device),
            main_brightness=self.main_brightness.to(device),
            main_sihua=self.main_sihua.to(device),
            aux_presence=self.aux_presence.to(device),
            flags=self.flags.to(device),
            stem_onehot=self.stem_onehot.to(device),
            palace_branch_idx=self.palace_branch_idx.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            gender=self.gender.to(device) if self.gender is not None else None,
        )


class DomainHead(nn.Module):
    """单 domain（宫名）的多标签分类头。

    输入：该宫节点 hidden + 命宫 hidden（全局 context）
    """
    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, palace_h: torch.Tensor, ming_h: torch.Tensor) -> torch.Tensor:
        x = torch.cat([palace_h, ming_h], dim=-1)
        return self.net(x)


class TianShuModel(nn.Module):
    """端到端主模型。"""

    def __init__(self, cfg: TianShuConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.star_emb = StarEmbedding(
            num_main_stars=14, num_aux_stars=14, dim=cfg.star_dim
        )
        self.palace_encoder = PalaceEncoder(
            star_emb=self.star_emb,
            hidden_dim=cfg.palace_hidden,
            dropout=cfg.dropout,
        )
        self.gnn = EdgeAwareGAT(
            in_dim=cfg.palace_hidden,
            hidden_dim=cfg.gnn_hidden,
            edge_attr_dim=cfg.edge_attr_dim,
            num_layers=cfg.gnn_layers,
            num_heads=cfg.gnn_heads,
            dropout=cfg.dropout,
        )

        self.heads = nn.ModuleList([
            DomainHead(cfg.gnn_hidden, cfg.labels_per_domain, cfg.dropout)
            for _ in range(cfg.num_domains)
        ])

        # 命宫在 PalaceName 枚举中的位置（用于取 ming_h）
        self._ming_name_idx = list(PalaceName).index(PalaceName.MING)

    def encode_by_branch(self, batch: TianShuBatch) -> torch.Tensor:
        """返回 (B, 12, gnn_hidden)，节点按地支顺序。"""
        palace_vecs = self.palace_encoder(
            batch.main_presence,
            batch.main_brightness,
            batch.main_sihua,
            batch.aux_presence,
            batch.flags,
            batch.stem_onehot,
        )  # (B, 12, palace_hidden)
        B = palace_vecs.size(0)
        x_flat = palace_vecs.reshape(B * 12, -1)
        h_flat = self.gnn(x_flat, batch.edge_index, batch.edge_attr)
        return h_flat.reshape(B, 12, -1)

    def encode_by_palace(self, batch: TianShuBatch) -> torch.Tensor:
        """返回 (B, 12, gnn_hidden)，节点按 PalaceName 顺序（命宫=0...）。"""
        node_h = self.encode_by_branch(batch)
        H = node_h.size(-1)
        # gather: palace_branch_idx[b, name_idx] = branch_idx in [0..11]
        idx = batch.palace_branch_idx.unsqueeze(-1).expand(-1, -1, H)
        return node_h.gather(1, idx)

    def forward(self, batch: TianShuBatch) -> dict[str, torch.Tensor]:
        h_by_palace = self.encode_by_palace(batch)  # (B, 12, H)
        ming_h = h_by_palace[:, self._ming_name_idx]  # (B, H)

        outputs: dict[str, torch.Tensor] = {}
        for d_idx, head in enumerate(self.heads):
            pal_h = h_by_palace[:, d_idx]
            outputs[f"domain_{d_idx}"] = head(pal_h, ming_h)

        # (B, 12, L) 堆叠便于统一计算 loss
        outputs["logits"] = torch.stack(
            [outputs[f"domain_{d}"] for d in range(self.cfg.num_domains)],
            dim=1,
        )
        outputs["node_h"] = h_by_palace
        return outputs


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
